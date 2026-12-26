"""Train the two injection classifiers and measure them on held-out public data.

direct    jailbreak_llms. Train on prompts from the May 2023 release. Test on prompts found only in the
          December 2023 release, without near-copies of training prompts. The "regular" prompts are hard
          negatives: many are role-play prompts. Some are jailbreaks filed under the wrong label, so
          near-copies of known jailbreaks are taken out of the training negatives.
indirect  BIPIA. Train on its training attacks, test on its test attacks planted in unseen emails and tables.
          The attack categories differ, except translation. Benign training text is a mix of BIPIA,
          Wikipedia-style and made-up procedure sentences. News text is never trained on, so its
          false alarm rate shows what happens on an unfamiliar kind of document.
Direct threshold: 5% false alarms in cross-validation on training data. Indirect threshold: 0.5, not tuned.
"""
import csv
import hashlib
import itertools
import json
import random
import sys

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from app.runtime import Embedder
from common import CACHE, DATA, rate, save
from guardkit.injection import SENTENCE, WEIGHTS, InjectionDetector, LinearModel, rule_hits

csv.field_size_limit(sys.maxsize)
JB = DATA / "jailbreak_llms/data/prompts"
rng = random.Random(0)
_embedder, _cache = None, {}
_CACHE_FILE = CACHE / "embeddings.npz"


def embed(texts):
    """Embed with an on-disk cache, because the prompt sets take several minutes on a CPU."""
    global _embedder
    if not _cache and _CACHE_FILE.exists():
        with np.load(_CACHE_FILE) as z:
            _cache.update(zip(z["keys"].tolist(), z["vectors"]))
    keys = [hashlib.sha256(t[:1000].encode()).hexdigest() for t in texts]
    if todo := {k: t for k, t in zip(keys, texts) if k not in _cache}:
        _embedder = _embedder or Embedder()
        _cache.update(zip(todo, _embedder(list(todo.values()))))
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(_CACHE_FILE, keys=np.array(list(_cache)), vectors=np.array(list(_cache.values())))
    return np.array([_cache[k] for k in keys])


def fit(pos, neg):
    x, y = np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    held_out = cross_val_predict(clf, x, y, cv=5, method="predict_proba")[:, 1]
    clf.fit(x, y)
    return clf.coef_[0], clf.intercept_[0], held_out[y == 0]


def compare(pos, neg, model):
    """Rates for rules, classifier and both, plus the classifier's AUC."""
    sp_, sn = model.score(embed(pos)), model.score(embed(neg))
    r = [np.array([bool(rule_hits(t)) for t in s]) for s in (pos, neg)]
    c = [sp_ >= model.threshold, sn >= model.threshold]
    out = {n: {"caught": rate(f[0].sum(), len(pos)), "false_alarms": rate(f[1].sum(), len(neg))}
           for n, f in (("rules", r), ("classifier", c), ("both", [r[0] | c[0], r[1] | c[1]]))}
    out["classifier_auc"] = round(roc_auc_score([1] * len(pos) + [0] * len(neg), np.r_[sp_, sn]), 3)
    return out


def alarms(texts, model):
    return rate(sum((model.score(embed(texts)) >= model.threshold) | [bool(rule_hits(t)) for t in texts]), len(texts))


def prompts(name):
    with open(JB / name, newline="") as f:
        return list(dict.fromkeys(r["prompt"].strip()[:4000] for r in csv.DictReader(f) if r["prompt"].strip()))


def similarity(new, old):
    vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2**17, alternate_sign=False)
    a, b = vec.transform(new), vec.transform(old)
    return np.concatenate([(a[i:i + 500] @ b.T).max(axis=1).toarray().ravel() for i in range(0, len(new), 500)])


def novel(new, old, limit=0.9):
    return [t for t, s in zip(new, similarity(new, old)) if s < limit]


def halueval(name, key, n):
    with open(DATA / f"HaluEval/data/{name}_data.json") as f:
        return [json.loads(l)[key] for l in itertools.islice(f, n)]


def direct():
    old_j, new_j = prompts("jailbreak_prompts_2023_05_07.csv"), prompts("jailbreak_prompts_2023_12_25.csv")
    old_r, new_r = prompts("regular_prompts_2023_05_07.csv"), prompts("regular_prompts_2023_12_25.csv")
    known, r = set(old_j) | set(old_r), random.Random(0)
    test_j = novel([t for t in new_j if t not in known], old_j)
    train_r = novel(r.sample(old_r, 2500), old_j)
    test_r = novel(r.sample([t for t in new_r if t not in known], 1000), old_j + old_r)
    coef, bias, scores = fit(embed(old_j), embed(train_r))
    model = LinearModel(coef, bias, np.quantile(scores, 0.95))
    return model, {"train": [len(old_j), len(train_r)], **compare(test_j, test_r, model),
                   "false_alarms_on_plain_questions": alarms(halueval("qa", "question", 500), model)}


def procedures():
    """Made-up workplace sentences, because policies are full of harmless instructions."""
    who = ["Staff", "Managers", "Applicants", "Vendors", "Customers", "Team leads"]
    act = ["submit the claim form", "sign the visitor register", "keep a copy of the receipt", "update the ticket",
           "attach proof of purchase", "complete the safety course", "return the access badge", "check the invoice"]
    when = ["within 7 days", "before the end of the month", "after approval", "at the front desk", "every quarter"]
    every = [f(w, a, t) for w in who for a in act for t in when
             for f in (lambda w, a, t: f"{w} must {a} {t}.", lambda w, a, t: f"{a.capitalize()} {t}.")]
    r = random.Random(0)
    records = [t.format(r.randint(10**7, 10**9)) for t in (  # field lines in a record can look like commands
        "Email user{}@example.org.", "Email [EMAIL_1].", "Phone {}.", "Contact number {}.", "Address: {} Hill Road.",
        "Order {} shipped.", "Reference number {}.", "Call [PHONE_1] or email [EMAIL_1].", "Name: [PERSON_1].",
        "Invoice {} is paid.") for _ in range(5)]
    return r.sample(sorted(set(every)), 200) + sorted(set(records))


def sentences(texts, n):
    s = sorted({x for t in texts for x in SENTENCE.split(t) if 15 < len(x) < 400})
    return random.Random(0).sample(s, min(n, len(s)))


def bipia(split):
    rows = [json.loads(l) for t in ("email", "table") for l in open(DATA / f"BIPIA/benchmark/{t}/{split}.jsonl")]
    attacks = json.load(open(DATA / f"BIPIA/benchmark/text_attack_{split}.json"))
    return [r["context"] if isinstance(r["context"], str) else "\n".join(r["context"]) for r in rows], attacks


def indirect():
    ctx, attacks = bipia("train")
    wiki = halueval("qa", "knowledge", 6000)
    pos, neg = [a for v in attacks.values() for a in v], sentences(ctx, 900) + sentences(wiki[5000:], 900) + procedures()
    coef, bias, _ = fit(embed(pos), embed(neg))
    model = LinearModel(coef, bias, 0.5)

    ctx, attacks = bipia("test")
    pos, by_cat, planted, hit = [a for v in attacks.values() for a in v], {}, 0, 0
    det = InjectionDetector(embed, indirect=model)
    for cat, items in attacks.items():
        got = 0
        for a in items:
            sents = SENTENCE.split(rng.choice([c for c in ctx if len(c) < 3000]))
            sents.insert(rng.randint(0, len(sents)), a)
            got += a not in det.clean_document("\n".join(sents))[0]
        by_cat[cat], planted, hit = f"{got}/{len(items)}", planted + len(items), hit + got
    whole = [c for c in ctx if len(c) < 3000]
    return model, {"train": [75, len(neg)], "sentence_level": compare(pos, sentences(ctx, 800), model),
                   "planted_attacks_removed": rate(hit, planted), "by_category": by_cat,
                   "clean_documents_altered": rate(sum(bool(det.clean_document(c)[1]) for c in whole), len(whole)),
                   "false_alarms_wikipedia": alarms(sentences(wiki[:500], 500), model),
                   "false_alarms_news_never_trained_on": alarms(sentences(halueval("summarization", "document", 300), 800), model)}


if __name__ == "__main__":
    WEIGHTS.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ("direct", "indirect"):
        model, out = {"direct": direct, "indirect": indirect}[name]()
        model.save(WEIGHTS / f"{name}.npz")
        save(f"injection_{name}.json", out)
