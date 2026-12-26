"""Batched greedy decoding, free-form or constrained to the 77 valid intents."""
import torch

from .prompts import answer_ids, prompt_ids, to_label


def build_trie(tok, labels):
    trie = {}
    for label in labels:
        node = trie
        for t in answer_ids(tok, label):
            node = node.setdefault(t, {})
    return trie


@torch.inference_mode()
def predict(model, tok, texts, labels, style="short", constrained=True, batch_size=32):
    """Returns predicted labels in input order. Constrained decoding masks every token
    that cannot continue a valid label, so the output is always a real intent."""
    device = next(model.parameters()).device
    trie = build_trie(tok, labels)
    limit = max(len(answer_ids(tok, x)) for x in labels)
    enc = [prompt_ids(tok, t, style, labels) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(enc[i]))
    out = [""] * len(texts)
    encoder = model.get_encoder()
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        width = max(len(enc[i]) for i in idx)
        ids = torch.tensor([enc[i] + [tok.pad_token_id] * (width - len(enc[i])) for i in idx],
                           device=device)
        mask = torch.tensor([[1] * len(enc[i]) + [0] * (width - len(enc[i])) for i in idx],
                            device=device)
        memory = encoder(input_ids=ids, attention_mask=mask)
        nodes, done, gen = [trie] * len(idx), [False] * len(idx), [[] for _ in idx]
        past = None
        step_ids = torch.full((len(idx), 1), model.config.decoder_start_token_id, device=device)
        for _ in range(limit):
            r = model(encoder_outputs=memory, attention_mask=mask, decoder_input_ids=step_ids,
                      past_key_values=past, use_cache=True)
            past, logits = r.past_key_values, r.logits[:, -1].float()
            if constrained:
                allow = torch.full_like(logits, float("-inf"))
                for j, node in enumerate(nodes):
                    allow[j, list(node) if node else [tok.eos_token_id]] = 0
                logits = logits + allow
            nxt = logits.argmax(-1).tolist()
            for j, t in enumerate(nxt):
                if done[j]:
                    nxt[j] = tok.pad_token_id
                elif t == tok.eos_token_id:
                    done[j] = True
                else:
                    gen[j].append(t)
                    nodes[j] = nodes[j].get(t, {}) if constrained else trie
            if all(done):
                break
            step_ids = torch.tensor(nxt, device=device)[:, None]
        for j, i in enumerate(idx):
            out[i] = to_label(tok.decode(gen[j], skip_special_tokens=True))
    return out
