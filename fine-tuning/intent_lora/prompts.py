"""Two prompts. `short` is what the fine-tuned model uses. `list` also spells out all
77 allowed intents, which an untuned model needs to have a fair chance."""


def readable(label):
    return label.replace("_", " ")


def prompt_text(text, style, labels):
    head = "Which intent does this bank customer message express?"
    if style == "short":
        return f"{head} Message: {text} Intent:"
    if style == "list":
        return (f"{head} Message: {text} OPTIONS: "
                + "; ".join(readable(x) for x in labels) + ". Intent:")
    raise ValueError(f"unknown prompt style: {style}")


def prompt_ids(tok, text, style, labels):
    return tok(prompt_text(text, style, labels))["input_ids"]


def answer_ids(tok, label):
    ids = tok(readable(label))["input_ids"]
    return ids if ids[-1] == tok.eos_token_id else ids + [tok.eos_token_id]


def to_label(text):
    """Map generated text back to the label spelling (it may not be a valid label)."""
    return "_".join(text.lower().split())
