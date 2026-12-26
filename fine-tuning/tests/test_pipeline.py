"""Fast tests on a tiny randomly initialised model, so no download is needed."""
import json

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from intent_lora import evaluate, merge, train
from intent_lora.data import load_labels, load_splits, normalise
from intent_lora.modeling import load_model, load_tokenizer
from intent_lora.predict import predict


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny"))
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator([r["text"] for r in load_splits()["train"]] + load_labels() * 5,
                          trainers.BpeTrainer(vocab_size=1000, special_tokens=["<pad>", "</s>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="</s>",
                                  pad_token="<pad>")
    tok.save_pretrained(path)
    torch.manual_seed(0)
    T5ForConditionalGeneration(T5Config(
        vocab_size=len(tok), d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4,
        feed_forward_proj="gated-gelu", tie_word_embeddings=False,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def adapter(tiny, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("adapter"))
    train.main(["--model", tiny, "--out", out, "--max-steps", "4", "--epochs", "1"])
    return out


def test_splits_do_not_leak():
    s = load_splits()
    keys = {k: {normalise(r["text"]) for r in s[k]} for k in ("train", "val", "test")}
    assert not keys["train"] & keys["test"]
    assert not keys["val"] & keys["test"]
    assert not keys["train"] & keys["val"]
    assert len(s["test"]) == 3080
    assert {r["label"] for r in s["test"]} == set(load_labels())
    assert len(load_labels()) == 77


def test_constrained_output_is_always_a_label(tiny):
    labels = load_labels()
    out = predict(load_model(tiny), load_tokenizer(tiny), ["hi", "my card is lost", "?" * 50], labels)
    assert set(out) <= set(labels)


def test_batching_does_not_change_predictions(tiny):
    m, tok, labels = load_model(tiny, dtype=torch.float32), load_tokenizer(tiny), load_labels()
    texts = [r["text"] for r in load_splits()["test"][:12]]
    assert predict(m, tok, texts, labels, batch_size=1) == predict(m, tok, texts, labels, batch_size=12)


def test_train_saves_adapter_only(adapter):
    info = json.load(open(f"{adapter}/training.json"))
    assert info["trainable_params"] < info["total_params"]
    assert json.load(open(f"{adapter}/adapter_config.json"))["r"] == 16


def test_interrupted_training_resumes_to_the_same_adapter(tiny, tmp_path, monkeypatch):
    from safetensors.torch import load_file
    small = {k: v[:48] if isinstance(v, list) else v for k, v in load_splits().items()}
    monkeypatch.setattr(train, "load_splits", lambda *_: small)
    accs = iter([0.1, 0.2, 0.3] * 3)  # make every epoch the best so the last one is saved
    n = len(small["val"])

    def fake_predict(m, t, texts, labels):
        k = round(next(accs) * n)
        return [r["label"] if i < k else "" for i, r in enumerate(small["val"])]
    monkeypatch.setattr(train, "predict", fake_predict)
    args = ["--model", tiny, "--epochs", "3", "--batch-size", "16", "--out"]
    train.main(args + [str(tmp_path / "full")])
    real_save, calls = torch.save, []

    def crash_after_two(obj, path):
        real_save(obj, path)
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
    monkeypatch.setattr(torch, "save", crash_after_two)
    with pytest.raises(KeyboardInterrupt):
        train.main(args + [str(tmp_path / "cut")])
    monkeypatch.setattr(torch, "save", real_save)
    accs = iter([0.3])
    train.main(args + [str(tmp_path / "cut")])
    a, b = (load_file(tmp_path / d / "adapter_model.safetensors") for d in ("full", "cut"))
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_evaluate_writes_results(tiny, adapter, tmp_path):
    evaluate.main(["--name", "x", "--model", tiny, "--adapter", adapter, "--limit", "20",
                   "--results", str(tmp_path)])
    r = json.load(open(tmp_path / "x.json"))
    assert r["n"] == 20 and r["valid_label_rate"] == 1.0


def test_score():
    r = evaluate.score(["a", "a", "b"], ["a", "b", "zzz"], ["a", "b"])
    assert r["accuracy"] == pytest.approx(1 / 3)
    assert r["valid_label_rate"] == pytest.approx(2 / 3)
    assert r["macro_f1"] == pytest.approx((2 / 3 + 0) / 2)


def test_service(tiny, adapter, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from intent_lora.serve import app
    merge.main(["--model", tiny, "--adapter", adapter, "--out", str(tmp_path)])
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    with TestClient(app) as c:
        assert c.get("/health").json() == {"status": "ok"}
        assert c.post("/route", json={"message": "where is my card"}).json()["intent"] in load_labels()
        assert c.post("/route", json={"message": ""}).status_code == 422
