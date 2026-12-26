# LLM evaluation and monitoring

A small framework that tests an LLM application before release and watches it afterwards. It answers three questions:
is this version good enough to ship, can the automatic scores be trusted, and how soon would we notice a fault?

This is a personal portfolio project. The company, articles, questions and traffic are synthetic, the faults are
injected, and nothing here was deployed for an employer. Open `dashboard.html` for the results.

## What it does

| Part | File | Purpose |
|---|---|---|
| Tracing | `evalwatch/tracing.py` | OpenTelemetry spans with the GenAI attribute names, stored in SQLite. Question and answer text is left out by default, and emails, card and phone numbers are redacted if it is turned on. |
| Evaluators | `evalwatch/evaluators.py` | Reference-fact check, retrieval rank, refusal detection, number check, word overlap, and an LLM judge that reads the probability of "Yes" against "No". |
| Release gate | `evalwatch/gate.py` | Compares a candidate with the baseline question by question. Exits with an error, so it can stop a CI pipeline. |
| Monitor | `evalwatch/monitor.py`, `config/rules.yaml` | Rolling-window rules that open and close alerts, plus Prometheus metrics. |
| Sample app | `sample_app/` | A retrieval-based billing assistant and an HTTP service with the monitor attached. |

To attach it to another application, wrap its calls in `Tracer.span(...)` and pass `Monitor.observe(...)` one dictionary
per request. The evaluators take plain strings.

## Results

Measured on 26 December 2026 on a 4-core CPU with no GPU. App: SmolLM2 1.7B. Judge: Qwen3 1.7B. Search: nomic-embed-text v1.5.

**Release gate, 64 questions.** 48 have an answer in the articles and 16 do not.

| Release | Correct | Right article in top 3 | Gate |
|---|---|---|---|
| Baseline | 69% (95% interval 56 to 80) | 100% | reference |
| Smaller model (SmolLM2 360M) | 52% | 100% | blocked |
| Broken search index | 23% | 10% | blocked |

The baseline's main weakness is making things up: it declined only 3 of the 16 questions it could not answer.

**Evaluators.** They were scored on 56 held-out labelled answers, with cut-offs chosen on a separate 56, then compared with
the reference-fact check on 181 real model answers.

| Evaluator | F1, held-out labels | F1, real answers | Kappa, real answers |
|---|---|---|---|
| LLM judge (Qwen3 1.7B) | 0.85 (0.78 to 0.93) | 0.88 | 0.69 |
| Word overlap | 0.90 (0.82 to 0.98) | 0.80 | 0.52 |
| Number check | 0.58 (0.40 to 0.71) | 0.30 | 0.16 |
| LLM judge (SmolLM2 1.7B) | 0.73 | not run | not run |

Plain word overlap matched the judge on the hand-written answers, but the judge did better on real ones. SmolLM2 was no use
as a judge: its kappa was 0, because it flagged everything.

**Monitoring.** 200 simulated runs per fault, each with 200 normal requests and then up to 200 with the fault.

| Fault | Runs detected | Median requests to first alert |
|---|---|---|
| Prompt change that makes answers long | 100% | 10 |
| 15% of calls fail | 100% | 20 |
| Model swapped for a smaller one | 100% | 20 |
| Provider twice as slow | 100% | 25 |
| 40% of questions off topic | 100% | 30 |
| Search index broken | 100% | 35 |
| Search index broken for 30% of requests | 22% | 122, when detected |

A false alarm occurred in 0.7% (11) of the 1,600 clean 200-request stretches.

**Live run.** 120 questions over HTTP. The index was broken at request 35, the critical alert opened at request 65, and it closed
at request 80, five requests after the index was restored. There was one false latency warning, because the judge shares the CPU.

**Overhead.** Tracing adds a median of 0.08 ms per request. The judge takes about 1.2 s per answer, so it runs on a background
thread for half of the answers.

## Limits

- The questions, articles and labels were written by an AI assistant for this project, and no second person reviewed the
  labels. Faithful answers stay close to the article wording, which flatters the word-overlap check.
- The simulation replays 336 recorded model answers. Normal traffic before and after the fault comes from the same pool, so
  real false alarm rates will be higher. Latency and error faults are arithmetic on recorded values; the others were recorded
  with the fault in place.
- The model swap was caught because the smaller model is faster. A swap at the same speed would depend on the judged quality
  score, which needs far more traffic to show a drop of this size.
- Alert thresholds were adjusted on separate simulation seeds, not on different data.

## Run it

```bash
pip install -r requirements.txt
bash scripts/fetch_models.sh                 # 2.8 GB, from Docker Hub's ai/ models
python -m pytest -q tests                    # 20 tests, no model needed
cd scripts
python build_dataset.py
for c in normal model_swap bad_index verbose off_topic; do python run_app.py $c; done
python validate_evaluators.py qwen3-1.7b,smollm2-1.7b 4
python score_responses.py qwen3-1.7b 4 normal model_swap bad_index verbose off_topic
python check_on_real_answers.py && python evaluate_releases.py && python simulate_monitoring.py && python measure_overhead.py
(cd .. && ALLOW_FAULTS=1 python -m sample_app.server) &   # wait for http://127.0.0.1:8080/healthz
python live_demo.py 35 40 45
python build_dashboard.py
```

The recorded results are in `results/`, so the release gate, simulation and dashboard steps run without the models.
