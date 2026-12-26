# Billing assistant API

An HTTP service that connects language models to a billing system of record. Staff ask a question in
plain English; the service looks up the real figures in PostgreSQL and answers with them.

**Personal portfolio project. The customers, invoices and amounts are invented. It has not been used in production
and is not work done for an employer.**

```
question ─▶ API key, rate limit, quota ─▶ model picks one of 7 tools ─▶ fixed SQL, one tenant only
                                          (JSON-schema constrained)            │
         answer + raw figures ◀─ number and month check ◀─ model words the answer ◀┘
```

## What it does

| Need | How |
|---|---|
| Keep the model away from the database | It can only fill in typed arguments for 7 tools. It never writes SQL. |
| Keep tenants apart | The tenant comes from the API key, never from the model, and PostgreSQL row-level security enforces it. |
| No unapproved changes | A request to open a ticket returns a proposal. Nothing is written until `POST /v1/actions/{id}/confirm`, and confirming twice has one effect. |
| Wrong figures | An answer with a number or month that is not in the data is replaced by a plain template. The raw data is always returned. |
| Invented customers | A customer or invoice the person did not mention is refused. |
| Model choice | Local model, any OpenAI-compatible host, or Claude, tried in the order you set. |
| Outages | Failover, a circuit breaker per provider, and template answers if the model is lost after the lookup. |
| Overload | Bounded concurrency and queue, then an immediate 503 with `Retry-After`. Per-key rate limit and daily token quota in Redis. |
| Speed | The tool choice and wording are cached, the lookup never is, so a cached reply still has live figures. |
| Batches | `POST /v1/jobs` with idempotency keys. Workers share a PostgreSQL queue; a crashed worker's item is picked up again. |
| Operations | Health and readiness checks, Prometheus metrics, an audit row for each authenticated question and executed change. |

## Measured results

Measured on 26 December 2026 on one 4-core machine with no GPU. Raw output is in `results/`.

**With a real model** (Qwen3 1.7B, 4-bit, llama.cpp on the CPU)

| | |
|---|---|
| Right tool, 40 unseen questions | 38 of 40 |
| Right tool and every checked argument | 34 of 40 |
| New question, median of 8, one at a time | 6.2 s: 2.6 s choosing the tool, 2 ms in the database, 3.4 s wording the answer |
| Same question streamed, median of 4 | figures after 2.3 s, first word after 2.5 s |
| Repeated question, median of 8 | 3.5 ms, with the lookup still run live |
| Model server killed during traffic, simulated fallback on | 12 of 12 requests answered: 4 by the model, 8 by the stand-in. One caught mid-call waited for the full 45 s timeout. |

An earlier unseen set of 40 scored 33 and 29. Its misses led to prompt and code changes, so a second set was written
afterwards and is the one reported above. The questions were written by the same author as the service, so treat the
score as indicative. Reading the answers also showed the model reversing the direction of invoice changes while keeping
the figures right, so code now words those. Rerunning the final code gave the same 38 and 34; the model worded 10 answers and 2 of those were replaced by the check. Of the 8 kept, reading them by hand found 2 with a wording error
(one gave the plan name as the account position, one called the ledger date a payment date).

**Around the model** (simulated model with a fixed delay, containers behind nginx, load generator on the same 4 cores)

| | |
|---|---|
| Throughput with no model delay, 16 connections | 391, 804 and 1,017 requests/s with 1, 2 and 3 replicas (99th percentile 54, 37 and 32 ms) |
| 3 replicas, 0.5 s per model call, 18 questions/s (75% of capacity) | 270 of 270 answered, 95th percentile 1.01 s, of which 1.0 s is the simulated model |
| Same, 96 questions/s (4 times capacity) | 24 per second still answered, 95th percentile 2.0 s; the rest refused in about 5 ms |
| 1 of 3 replicas killed at 12 questions/s | 212 of 216 answered; the 4 lost were in progress on that replica |
| 1 of 3 replicas stopped normally at 12 questions/s | 167 of 168 answered |

41 automated tests pass.

## Run it

Needs Docker and a GGUF model served by [llama.cpp](https://github.com/ggml-org/llama.cpp):

```bash
llama-server -m qwen3-1.7b-q4_K_M.gguf --host 0.0.0.0 --port 8081 -c 8192 -np 2   # any host the containers can reach
cp .env.example .env            # set the two passwords
docker compose up -d --build --scale api=3
curl -s localhost:8080/v1/assist -H 'Authorization: Bearer demo-tenant1-full' \
  -H 'Content-Type: application/json' -d '{"question":"How much does Kestrel Foods owe us?"}'
```

No model to hand? `PROVIDERS=simulated` uses a keyword stand-in. It is not a language model, and every reply it
touches says `"simulated": true`. For hosted models set `PROVIDERS=anthropic,local` (or `openai`) and the key in `.env`.
Each `up` reseeds the synthetic data. The API keys in `db/seed.py` are public demo values for that data only.

| Endpoint | |
|---|---|
| `POST /v1/assist` | Answer one question |
| `POST /v1/assist/stream` | The same as server-sent events: `data`, `delta`…, `done`. `done` is authoritative. |
| `POST /v1/actions/{id}/confirm` | Carry out a proposed change |
| `POST /v1/jobs`, `GET /v1/jobs/{id}` | Up to 100 questions in the background |
| `/healthz`, `/readyz`, `/metrics`, `/docs` | Operations and OpenAPI. `/metrics` is not exposed through the gateway. |

## Test and measure

```bash
pip install -r requirements-dev.txt
export TEST_ADMIN_DATABASE_URL=postgresql://postgres@127.0.0.1:5432/billing_test    # this database is wiped
export TEST_DATABASE_URL=postgresql://api_app@127.0.0.1:5432/billing_test
pytest
python -m bench.routing --out results/routing.json     # real model, 40 questions
python -m bench.latency --out results/latency.json     # real model, one request at a time
python -m bench.load --rate 60 --seconds 20            # open-loop load
wrk -t2 -c32 -d15s -s bench/unique.lua http://127.0.0.1:8080
```

Tests use a real PostgreSQL and Redis, and a scripted stand-in for the model hosts.

## Limits

- The Claude and OpenAI-compatible hosted paths are tested against a local fake of their APIs, not the live services:
  no provider keys were available.
- The figure check catches wrong numbers and months. It does not catch a right number described wrongly, so callers that
  need certainty should use the `data` field.
- The model-concurrency cap is per replica. Set it to the model server's slots divided by the number of replicas.
- Everything was measured on one 4-core machine that also ran the load generator, databases and, where used, the model.
- Compose on one host is not high availability: PostgreSQL, Redis and the gateway are single instances.
