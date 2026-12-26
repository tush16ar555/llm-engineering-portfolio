"""Fine-tune with LoRA (default) or QLoRA (--four-bit). Runs on CPU or one GPU."""
import argparse
import json
import math
import random
import resource
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .data import DATA, load_labels, load_splits
from .modeling import BASE, TARGETS, autocast, load_model, load_tokenizer, pick_device, size_mb
from .predict import predict
from .prompts import answer_ids, prompt_ids


def make_batches(rows, batch_size, rng):
    """Shuffle, then sort by length inside windows so batches carry little padding."""
    order = list(range(len(rows)))
    rng.shuffle(order)
    window = batch_size * 20
    batches = []
    for s in range(0, len(order), window):
        chunk = sorted(order[s:s + window], key=lambda i: len(rows[i][0]))
        batches += [chunk[k:k + batch_size] for k in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(rows, pad, device):
    width, lwidth = max(len(i) for i, _ in rows), max(len(l) for _, l in rows)
    ids = [i + [pad] * (width - len(i)) for i, _ in rows]
    lab = [l + [-100] * (lwidth - len(l)) for _, l in rows]
    att = [[1] * len(i) + [0] * (width - len(i)) for i, _ in rows]
    return tuple(torch.tensor(x, device=device) for x in (ids, lab, att))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--four-bit", action="store_true", help="QLoRA: 4-bit NF4 base")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="extra LoRA dropout; T5 already applies its own 0.1")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device, out = pick_device(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tok, labels, splits = load_tokenizer(a.model), load_labels(a.data), load_splits(a.data)
    model = load_model(a.model, four_bit=a.four_bit)
    base_mb = size_mb(model)
    if a.four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=TARGETS,
        task_type="SEQ_2_SEQ_LM"), autocast_adapter_dtype=True)
    trainable, total = model.get_nb_trainable_parameters()

    rows = []
    for r in splits["train"]:
        rows.append((prompt_ids(tok, r["text"], "short", labels), answer_ids(tok, r["label"])))
    steps_per_epoch = math.ceil(len(rows) / a.batch_size)
    total_steps = a.max_steps or steps_per_epoch * a.epochs
    warmup = max(1, total_steps // 20)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(1, s / total_steps)))))

    log, best, step, t0, train_s = [], -1.0, 0, time.time(), 0.0
    val, start, state = splits["val"], 1, out / "resume.pt"
    if state.exists():  # an interrupted run continues from its last finished epoch
        st = torch.load(state, weights_only=False)
        model.load_state_dict(st["lora"], strict=False)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        rng.setstate(st["rng"]); torch.set_rng_state(st["torch_rng"])
        log, best, step, train_s, start = (st[k] for k in ("log", "best", "step", "train_s", "next"))
    for epoch in range(start, a.epochs + 1):
        model.train()
        running, te = [], time.time()
        for b in make_batches(rows, a.batch_size, rng):
            ids, lab, att = collate([rows[i] for i in b], tok.pad_token_id, device)
            with autocast():
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            running.append(loss.item()); step += 1
            if step % 50 == 0:
                print(f"step {step}/{total_steps} loss {sum(running[-50:]) / 50:.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)
            if step >= total_steps:
                break
        train_s += time.time() - te
        model.eval()
        with autocast():
            pred = predict(model, tok, [r["text"] for r in val], labels)
        acc = sum(p == r["label"] for p, r in zip(pred, val)) / len(val)
        log.append({"epoch": epoch, "step": step, "train_loss": sum(running) / len(running),
                    "val_accuracy": acc})
        print(log[-1], flush=True)
        if acc > best:  # keep the adapter that is best on validation, never on test
            best = acc
            model.save_pretrained(out)
            tok.save_pretrained(out)
        torch.save({"lora": {n: p for n, p in model.named_parameters() if p.requires_grad},
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.getstate(),
                    "torch_rng": torch.get_rng_state(), "log": log, "best": best, "step": step,
                    "train_s": train_s, "next": epoch + 1}, state)
        if step >= total_steps:
            break
    info = {"args": vars(a), "device": device, "train_rows": len(rows), "val_rows": len(val),
            "dropped_duplicates": splits["dropped_duplicates"], "trainable_params": trainable,
            "total_params": total, "base_weights_mb": base_mb, "train_seconds": train_s,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "best_val_accuracy": best, "epochs": log}
    if device == "cuda":
        info["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 1e6
    (out / "training.json").write_text(json.dumps(info, indent=2))
    state.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
