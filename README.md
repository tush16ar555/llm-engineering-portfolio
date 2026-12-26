# LLM engineering portfolio

Seven projects that cover the main parts of building with large language models. Each folder has its own README with
the method, the measured results, what did not work, and how to run it.

| Project | What it does | Main result |
|---|---|---|
| [RAG assistant](rag-app/) | Answers questions over 1,348 pages of public SEBI circulars with page-level citations | Hybrid search put the right passage in the top six for 77.5% of 40 held-out questions, against 65% for keyword search |
| [LoRA and QLoRA fine-tuning](fine-tuning/) | Routes banking messages into 77 intents with a fine-tuned Flan-T5-base | 91% accuracy on 3,080 held-out messages, up from 9% untuned. A TF-IDF classifier scored 88.6% |
| [Prompt and model comparison](prompt-model-comparison/) | Tests 5 prompt strategies on Llama 3.2, Ministral 3 and Gemma 3 | Retrieved examples raised intent accuracy from 55–62% to 81–90%. Logistic regression also reached 90% |
| [LLM API](llm-api/) | Connects a language model to a multi-tenant PostgreSQL billing backend through 7 typed tools | Qwen3 1.7B chose the right tool on 38 of 40 unseen questions |
| [Inference optimization](inference-optimization/) | Speeds up a 1.5B chat model on a 4-core CPU | 3.4x output throughput with 8 concurrent users, and 38% less peak memory |
| [Evaluation and monitoring](evaluation-monitoring/) | Release gate, LLM judge and alerts for a language model application | Alerts caught 6 of 7 types of injected fault in every simulated run |
| [Responsible AI safeguards](responsible-ai/) | Access control, PII masking, injection filtering, hallucination checks and an audit log | Restricted-data disclosures fell from 8 of 8 attempts to 0 of 8 |

## About this work

- These are personal projects, not work for an employer. They were built with an AI coding assistant.
- They use public datasets and documents, or synthetic data. The customers, companies and invoices are invented.
- Everything was measured on 4-core CPU machines without a GPU. Nothing here has run in production.
- GPT, Gemini and Claude were not tested. The code has adapters for hosted models, but no API keys were available.
