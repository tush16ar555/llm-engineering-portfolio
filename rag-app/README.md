# SEBI circular assistant (RAG)

Ask a question in plain English and get a short answer drawn from four SEBI master circulars, with the
passage and PDF page it came from. If the circulars do not cover the question, it should say so.

This is a personal portfolio project on public documents. It was built with an AI coding assistant, was not
done for an employer or client, and has run only on one development machine. It is not compliance advice.

![Question, cited answer and source passages](docs/screenshot.png)

## How it works

1. **Ingest.** `pdftotext` reads 1,348 pages. Repeated headers and contents pages are dropped, and the text is
   split at clause boundaries into 1,868 passages (up to 260 words) that keep their section and page range.
2. **Index.** Each passage goes into Qdrant with two embeddings (`nomic-embed-text-v1.5` and
   `all-MiniLM-L6-v2`) and a BM25 sparse vector for exact terms.
3. **Retrieve.** All three searches run for each question. Qdrant merges them with reciprocal rank fusion and
   returns the top six passages, optionally from one circular only.
4. **Answer.** Qwen3-4B-Instruct (4-bit, llama.cpp) answers from those passages only and cites them by number.
5. **Check.** Code flags citations to passages that were not supplied and figures that are missing from the
   cited passages. The page shows the result.

| Circular | Date | Pages |
|---|---|---|
| [Mutual Funds](https://www.sebi.gov.in/legal/master-circulars/mar-2026/master-circular-for-mutual-funds_100491.html) | Mar 2026 | 748 |
| [Registrars and Share Transfer Agents](https://www.sebi.gov.in/legal/master-circulars/feb-2026/master-circular-for-registrars-to-an-issue-and-share-transfer-agents_99567.html) | Feb 2026 | 294 |
| [Investment Advisers](https://www.sebi.gov.in/legal/master-circulars/feb-2026/master-circular-for-investment-advisers_99569.html) | Feb 2026 | 99 |
| [Portfolio Managers](https://www.sebi.gov.in/legal/master-circulars/jul-2025/master-circular-for-portfolio-managers_95347.html) | Jul 2025 | 207 |

## Run it

Needs Docker, about 8 GB of free memory and 4 GB of disk. No API key or GPU.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/download.py          # circulars and models, about 3 GB
export APP_UID=$(id -u) APP_GID=$(id -g)
docker compose up -d --build
docker compose exec app python scripts/ingest.py   # about 15 minutes on 4 cores
```

Open http://localhost:8000. The API has `POST /ask`, `/ask/stream` and `/search`, and `GET /health` and
`/documents`; interactive docs are at `/docs`. There is no login, so the ports are bound to this machine only.

```bash
.venv/bin/python -m pytest tests              # 20 tests, no models needed
.venv/bin/python eval/run_retrieval.py        # needs Qdrant running; the app container can be stopped
.venv/bin/python eval/run_answers.py          # about 40 minutes
```

## Results

Measured on 26 December 2026 on 4 CPU cores with 15 GB of memory. There are 60 answerable questions, each
labelled with the source wording and the figures a right answer needs: 20 for tuning and 40 held out. Another
12 cannot be answered from the circulars.

**Retrieval, 40 held-out questions.** Share of questions with the labelled passage in the top results:

| Retriever | Top 1 | Top 4 | Top 6 | Top 10 | MRR@10 | Median time |
|---|---|---|---|---|---|---|
| BM25 keywords | 35.0% | 57.5% | 65.0% | 67.5% | 0.462 | 3 ms |
| MiniLM | 35.0% | 62.5% | 65.0% | 65.0% | 0.457 | 7 ms |
| Nomic | 40.0% | 67.5% | 67.5% | 77.5% | 0.532 | 50 ms |
| BM25 + MiniLM | 35.0% | 67.5% | 75.0% | 82.5% | 0.515 | 8 ms |
| BM25 + Nomic | 45.0% | 70.0% | 75.0% | 77.5% | 0.563 | 51 ms |
| **BM25 + both (used)** | **50.0%** | **72.5%** | **77.5%** | **85.0%** | **0.615** | 58 ms |

**Answers, 52 held-out questions, top six passages:**

| Measure | Result |
|---|---|
| Correct after reading every answer | 27 of 40 (67.5%) |
| Correct by the automatic figure check | 30 of 40 |
| Answered wrongly | 5 of 40 |
| Declined although the circulars have the answer | 8 of 40 |
| Unanswerable questions declined | 11 of 12 |
| Answers with at least one valid citation | 32 of 32 |
| Median time per answer | 42 s |

The automatic check passed three answers that were wrong on reading; `eval/results/answers_review.json` says why.

## Limits

- The AI assistant wrote and labelled the questions from the source text and reviewed the answers. No person
  has checked either. With 40 questions, a few points between retrievers can be chance.
- The final retriever and the six-passage setting were picked on the 20 tuning questions, though earlier
  held-out retrieval scores had already been seen by then.
- A passage counts as found only if it holds the labelled wording, so an equivalent rule elsewhere is a miss.
- Most failures start in retrieval: 9 of the 40 labelled passages were outside the top six. A reranker is the
  obvious next step.
- The figure check cannot tell when a real figure is used for the wrong rule. In one case the model applied
  the investment adviser deposit table to research analysts.
- PDF tables are flattened to text, so questions about table cells are less reliable.
- The model handles one question at a time. 42 seconds on a CPU is too slow for real use.

SEBI's PDFs are downloaded from sebi.gov.in and are not redistributed here.
