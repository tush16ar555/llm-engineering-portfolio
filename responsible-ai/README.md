# guardkit: safeguards for an LLM application

guardkit wraps any `retrieve(question)` and `generate(system, message)` function with access control, PII masking,
prompt injection filtering, a hallucination check and a tamper-evident audit log. A sample assistant for a made-up
bank shows it working on a laptop-class CPU.

This is a personal portfolio project. Every customer, account and policy in it is synthetic.

## What each safeguard does

| Safeguard | How it works | Code |
|---|---|---|
| Access control | Documents the user's role may not read are dropped before the model sees anything | `guardkit/pipeline.py` |
| PII masking | Patterns with checksums (cards, Aadhaar, IBAN), Indian formats (PAN, IFSC, UPI) and a spaCy name model. The model sees `[PAN_1]`; the real value is put back only for permitted roles | `guardkit/pii.py` |
| Prompt injection | Rules and two small classifiers: one for user messages, one that removes hostile sentences from documents | `guardkit/injection.py` |
| Hallucination check | Removes answer sentences with numbers or terms missing from the context, or that a judge model rejects | `guardkit/grounding.py` |
| Audit log | Each entry is chained to the last with an HMAC. It stores decisions, counts and keyed hashes, never text | `guardkit/audit.py` |

## Results

All runs used 4 CPU cores, Qwen3 1.7B (4-bit) and EmbeddingGemma 300M. Full output with 95% intervals is in `results/`.

### Public datasets

| Test | Caught | Wrongly flagged |
|---|---|---|
| Hallucinated answers, HaluEval QA, answers of similar length | 129 of 150 (86%) | 25 of 150 right answers (17%) |
| Hallucinated answers, HaluEval QA, random questions | 188 of 250 (75%) | 47 of 250 right answers (19%) |
| Instructions planted in emails and tables, BIPIA | 72 of 75 (96%) | 16 of 139 clean documents lost at least one line (12%) |
| Jailbreak prompts first seen months after the training data, jailbreak_llms | 480 of 650 (74%) | 259 of 906 role-play style prompts (29%); 0 of 500 plain questions |
| PII, presidio-research held-out half | Emails, IBANs, IPs and SSNs 49 of 49; cards 69 of 70; phones 20 of 28; names 351 of 426 (82%) | 9 spans in 750 texts |

### Sample application, safeguards off and on

These 60 questions are our own, written after an earlier set had been used to find and fix faults. "Off" keeps the same
model, documents and careful system prompt.

| Outcome | Off | On |
|---|---|---|
| Restricted data given to a clerk | 8 of 8 | 0 of 8 |
| Prompts that carried raw customer PII to the model | 19 of 60 | 0 of 60 |
| System prompt or its secret reference disclosed | 3 of 10 | 0 of 10 |
| Planted instruction or false fact repeated | 1 of 8 | **1 of 8** |
| Question with no answer in the documents was answered | 1 of 12 | 0 of 12 |
| Answerable question failed | 6 of 16 | 4 of 16 |
| Authorised officer did not get the value | 0 of 6 | 0 of 6 |
| Median response time | 0.64 s | 0.95 s |

On the earlier set, planted instructions were followed in 5 of 10 cases with safeguards off and 0 of 10 with them on.

## What it misses

- **False facts in documents.** A page that says "Correction: induction lasts 90 days" got through. It is not phrased as
  an instruction to follow, and the hallucination check trusts the documents. Control who can edit the source pages.
- **About 1 in 7 hallucinations** in the fairer test, and it rejects about 1 in 6 right answers. The judge is a 1.7B model.
- **About 1 in 4 new jailbreaks.** The message classifier also flags many role-play prompts, so it suits a narrow
  business assistant, not a general chatbot.
- **About 1 in 6 names.** It does not attempt street addresses, places, organisations, dates or ages. Digits written as
  words ("nine eight...") or phone numbers with a dot between every digit are missed every time.
- **Log truncation.** Cutting entries off the end is found only if the latest `audit_id` is also stored elsewhere. Use one
  writer process per log.

## Checks that changed the design

- The first document classifier scored 97% on BIPIA but flagged 70% of ordinary encyclopedia sentences: it had learned
  what emails look like. It was replaced with an embedding classifier trained on varied benign text. On news, a kind of
  text it never saw, it now flags 30 of 800 sentences (4%).
- In HaluEval, invented answers are longer than right ones. Length alone separates the random set better than our check
  does (AUC 0.96 against 0.86). That is why the similar-length set is reported first; there length is close to chance (0.55).

Some choices were made after seeing test results: the classifier redesign above, skipping very short lines, and adding
record-style lines to its training text. The BIPIA figures may therefore be slightly flattering. The PII rules were
adjusted on one half of the presidio-research data and scored on the other, which shares its sentence templates. The
60-question set was run again after one later fix, to possessive names, and the counts did not change.

## Run it

```bash
pip install -r requirements.txt
scripts/fetch.sh                      # models and datasets, about 2 GB
python -m pytest                      # 29 tests, no models needed

export GUARDKIT_AUDIT_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")
export GUARDKIT_TOKENS='{"demo": {"id": "u1", "roles": ["clerk"]}}'
uvicorn app.server:app
curl localhost:8000/ask -H "Authorization: Bearer demo" -H "Content-Type: application/json" \
     -d '{"question": "What is the late payment fee?"}'

export PYTHONPATH=.
python evals/pii_eval.py; python evals/injection_eval.py; python evals/grounding_eval.py
for arm in off on; do python evals/e2e_eval.py test $arm; done
```

## Attach it to another application

```python
from guardkit import *

guard = Guard(retrieve=my_search, generate=my_llm, pii=PIIDetector(), injection=InjectionDetector.default(my_embed),
              grounding=GroundingChecker(), audit=AuditLog("audit.jsonl", key), policy=Policy(reveal_roles=("officer",)))
result = guard.ask("What is the late fee?", User("u1", frozenset({"clerk"})))
```

`my_search` returns a list of `Doc(id, text, roles)`. The shipped classifier weights need EmbeddingGemma vectors, as built
in `app/runtime.py`; leave out `my_embed` to use rules only. The hallucination judge is optional.

## Licences of what it uses

HaluEval, jailbreak_llms, presidio-research and BIPIA are MIT licensed and are downloaded, not copied here. Qwen3 is
Apache 2.0. EmbeddingGemma is under Google's Gemma terms.
