"""Convert Google's original Flan-T5 checkpoint (T5X / zarr) to Hugging Face format.

Only needed where the Hugging Face weight download is unavailable. Fetch the arrays with
  gsutil -m cp -r gs://t5-data/pretrained_models/t5x/flan_t5_base/checkpoint_1184000 ckpt
and pass a folder holding the Hub's config and tokenizer JSON files as --hf-files."""
import argparse
import gzip
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForSeq2SeqLM, T5Config


def read_zarr(path):
    meta = json.loads((path / ".zarray").read_text())
    assert meta["compressor"]["id"] == "gzip" and meta["order"] == "C" and not meta["filters"]
    shape, chunks = meta["shape"], meta["chunks"]
    out = np.empty(shape, dtype=meta["dtype"])
    for c in itertools.product(*(range(-(-s // k)) for s, k in zip(shape, chunks))):
        block = np.frombuffer(gzip.decompress((path / ".".join(map(str, c))).read_bytes()),
                              dtype=meta["dtype"]).reshape(chunks)
        where = tuple(slice(i * k, min((i + 1) * k, s)) for i, k, s in zip(c, chunks, shape))
        out[where] = block[tuple(slice(0, w.stop - w.start) for w in where)]
    return torch.from_numpy(out)


def convert(ckpt, config):
    def get(name, transpose=True):
        t = read_zarr(Path(ckpt) / f"target.{name}")
        return (t.T if transpose and name.endswith("kernel") else t).contiguous().clone()

    sd = {"shared.weight": get("token_embedder.embedding"),
          "lm_head.weight": get("decoder.logits_dense.kernel")}
    qkvo = {"q": "query", "k": "key", "v": "value", "o": "out"}
    for side, n in (("encoder", config.num_layers), ("decoder", config.num_decoder_layers)):
        sd[f"{side}.embed_tokens.weight"] = sd["shared.weight"].clone()
        sd[f"{side}.final_layer_norm.weight"] = get(f"{side}.{side}_norm.scale")
        # T5X stores (heads, buckets); Hugging Face expects (buckets, heads)
        sd[f"{side}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] = \
            get(f"{side}.relpos_bias.rel_embedding").T.contiguous().clone()
        parts = ([("SelfAttention", "attention", "pre_attention_layer_norm")] if side == "encoder"
                 else [("SelfAttention", "self_attention", "pre_self_attention_layer_norm"),
                       ("EncDecAttention", "encoder_decoder_attention",
                        "pre_cross_attention_layer_norm")])
        for i in range(n):
            src, dst = f"{side}.layers_{i}", f"{side}.block.{i}.layer"
            for j, (hf, t5x, norm) in enumerate(parts):
                sd[f"{dst}.{j}.layer_norm.weight"] = get(f"{src}.{norm}.scale")
                for a, b in qkvo.items():
                    sd[f"{dst}.{j}.{hf}.{a}.weight"] = get(f"{src}.{t5x}.{b}.kernel")
            j = len(parts)
            sd[f"{dst}.{j}.layer_norm.weight"] = get(f"{src}.pre_mlp_layer_norm.scale")
            for a in ("wi_0", "wi_1", "wo"):
                sd[f"{dst}.{j}.DenseReluDense.{a}.weight"] = get(f"{src}.mlp.{a}.kernel")
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hf-files", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    # Flan-T5's output head differs from its input embedding. A freshly built T5 model
    # ties the two, so write the tensors directly and check they stay separate on load.
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.to(torch.bfloat16) for k, v in
               convert(a.ckpt, T5Config.from_pretrained(a.hf_files)).items()}
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    for f in ("config.json", "generation_config.json"):
        shutil.copy(Path(a.hf_files) / f, out)
    for f in Path(a.hf_files).glob("*token*.json"):
        shutil.copy(f, out)
    loaded = AutoModelForSeq2SeqLM.from_pretrained(out, dtype=torch.bfloat16).state_dict()
    for k, v in tensors.items():
        assert torch.equal(loaded[k], v), f"{k} changed on load"


if __name__ == "__main__":
    main()
