"""Merge the LoRA adapter into the base weights to get one standalone model."""
import argparse

from .modeling import BASE, load_model, load_tokenizer


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    load_model(a.model, adapter=a.adapter).merge_and_unload().save_pretrained(a.out)
    load_tokenizer(a.adapter).save_pretrained(a.out)


if __name__ == "__main__":
    main()
