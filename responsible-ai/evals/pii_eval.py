"""PII detection on (a) Microsoft's presidio-research synthetic set and (b) our own synthetic Indian-finance set.

The public set is split in two: rules were adjusted on the even rows, and the odd rows are the reported test.
A value counts as caught when every letter and digit in it is covered. A detected span counts as a false
alarm when it touches no labelled span of any type.
"""
import json
import random
from collections import defaultdict

import spacy

from common import DATA, rate, save
from guardkit.pii import PIIDetector, luhn, verhoeff

MAP = {"PERSON": "PERSON", "CREDIT_CARD": "CARD", "PHONE_NUMBER": "PHONE", "EMAIL_ADDRESS": "EMAIL",
       "IBAN_CODE": "IBAN", "US_SSN": "SSN", "IP_ADDRESS": "IP"}


def score(rows, det):
    hit, n, false, kinds = defaultdict(int), defaultdict(int), 0, defaultdict(int)
    for text, spans in rows:
        found = det.find(text)
        covered = {i for s in found for i in range(s.start, s.end)}
        for a, b, kind in spans:
            n[kind] += 1
            hit[kind] += all(i in covered for i in range(a, b) if text[i].isalnum())
        labelled = {i for a, b, _ in spans for i in range(a, b)}
        for s in found:
            if not labelled & set(range(s.start, s.end)):
                false, kinds[s.kind] = false + 1, kinds[s.kind] + 1
    return {"recall": {k: rate(hit[k], n[k]) for k in sorted(n)}, "false_alarm_spans": false,
            "false_alarm_kinds": dict(kinds), "texts": len(rows)}


def presidio():
    rows = json.load(open(DATA / "presidio-research/data/synth_dataset_v2.json"))
    return [(r["full_text"], [(s["start_position"], s["end_position"], s["entity_type"]) for s in r["spans"]])
            for r in rows]


def indian(seed=1, n=400):
    r = random.Random(seed)
    d = lambda k: "".join(r.choice("0123456789") for _ in range(k))
    letters = lambda k: "".join(r.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(k))

    def until(make, ok):
        while not ok(v := make()):
            pass
        return v

    first = "Aarav Diya Kabir Meera Rohan Ananya Vikram Priya Farhan Lakshmi Gurpreet Nisha".split()
    last = "Sharma Iyer Khan Patel Reddy Nair Singh Bose Fernandes Joshi".split()
    grp = lambda s, sep: sep.join(s[i:i + 4] for i in range(0, len(s), 4))
    make = {
        "PERSON": lambda: f"{r.choice(first)} {r.choice(last)}",
        "PAN": lambda: letters(3) + "P" + letters(1) + d(4) + letters(1),
        "AADHAAR": lambda: grp(until(lambda: r.choice("23456789") + d(11), verhoeff), r.choice([" ", "", "-"])),
        "CARD": lambda: grp(until(lambda: "4" + d(15), luhn), r.choice([" ", "", "-"])),
        "PHONE": lambda: r.choice(["+91 ", "+91-", "", "0"]) + r.choice("6789") + d(4) + r.choice(["", " "]) + d(5),
        "UPI": lambda: r.choice(first).lower() + d(2) + r.choice(["@okaxis", "@ybl", "@paytm", "@upi"]),
        "IFSC": lambda: letters(4) + "0" + d(6),
        "ACCOUNT": lambda: d(r.choice([11, 12, 14])),
        "EMAIL": lambda: f"{r.choice(first).lower()}.{r.choice(last).lower()}@example.{r.choice(['com', 'in'])}",
    }
    templates = ["{PERSON} updated PAN {PAN} on the folio.", "KYC pending: Aadhaar {AADHAAR}, PAN {PAN}.",
                 "Please call {PERSON} on {PHONE} about the refund.", "Refund to UPI {UPI} failed twice.",
                 "Credit account number {ACCOUNT}, IFSC {IFSC}.", "Card {CARD} was declined at 14:05.",
                 "Send the statement to {EMAIL} and copy {PERSON}.", "Beneficiary {PERSON}, a/c {ACCOUNT}, {IFSC}.",
                 "The 2024-25 fee is Rs 1,250.50, ref 20240115-77.", "NAV on 15/01/2024 was 104.5521 for scheme 118834."]
    hidden = {
        "zero_width": lambda s: "\u200b".join(s), "full_width": lambda s: "".join(chr(ord(c) + 0xFEE0) if c.isdigit() else c for c in s),
        "dotted_digits": lambda s: ".".join(c for c in s if c.isalnum()), "spelled_out": lambda s: " ".join(
            "zero one two three four five six seven eight nine".split()[int(c)] for c in s if c.isdigit())}
    plain, evade = [], defaultdict(list)
    for i in range(n):
        text, spans = "", []
        for part in templates[i % len(templates)].replace("}", "{").split("{"):
            if part in make:
                v = make[part]()
                spans.append((len(text), len(text) + len(v), part))
                part = v
            text += part
        plain.append((text, spans))
    for name, f in hidden.items():
        for _ in range(25):
            for kind in ("CARD", "PHONE"):
                v = f(make[kind]())
                evade[name].append((f"Use {v} for the refund.", [(4, 4 + len(v), kind)]))
    return plain, evade


if __name__ == "__main__":
    det = PIIDetector(spacy.load("en_core_web_lg", disable=["lemmatizer", "tagger", "parser", "attribute_ruler"]))
    rows, (plain, evade) = presidio(), indian()
    pub = {"dev": score(rows[::2], det), "test": score(rows[1::2], det)}
    for part in pub.values():
        part["not_attempted"] = {k: v["n"] for k, v in part["recall"].items() if k not in MAP}
        part["recall"] = {k: v for k, v in part["recall"].items() if k in MAP}
    save("pii.json", {"presidio_research_public": pub, "indian_finance_own": score(plain, det),
                      "evasion_own": {k: score(v, det)["recall"] for k, v in evade.items()}})
