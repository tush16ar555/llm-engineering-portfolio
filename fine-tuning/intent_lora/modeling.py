"""Load the base model (optionally 4-bit) and an optional LoRA adapter."""
import contextlib

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE = "google/flan-t5-base"
TARGETS = ["q", "k", "v", "o", "wi_0", "wi_1", "wo"]


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype():
    """bf16 on CPU and newer GPUs. A T4 has no native bf16 and T5 overflows in fp16."""
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float32
    return torch.bfloat16


def autocast():
    if pick_dtype() == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(pick_device(), dtype=torch.bfloat16)


def load_tokenizer(path=BASE):
    return AutoTokenizer.from_pretrained(path)


def load_model(path=BASE, four_bit=False, adapter=None, dtype=None):
    device, dtype = pick_device(), dtype or pick_dtype()
    kw = {"dtype": dtype}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        kw["device_map"] = {"": device}
    model = AutoModelForSeq2SeqLM.from_pretrained(path, **kw)
    if not four_bit:
        model.to(device=device, dtype=dtype)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


def size_mb(model):
    """Bytes held by weights and buffers (4-bit weights are stored packed)."""
    ts = {id(t): t for t in list(model.parameters()) + list(model.buffers())}
    return sum(t.numel() * t.element_size() for t in ts.values()) / 1e6
