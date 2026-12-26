"""Sample application: answers billing questions for the fictional ExampleCo from 24 short articles."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from evalwatch.tracing import Tracer, trace_id

DATA = Path(__file__).resolve().parent.parent / "data"
SYSTEM = "You are a billing assistant for ExampleCo. Answer in one short sentence using only the reference text. If the reference text does not contain the answer, say that you do not have that information."
VERBOSE = "You are a billing assistant for ExampleCo. Answer in full detail using the reference text, with background, examples and next steps."

class Assistant:
    def __init__(self, model, embedder, tracer: Tracer, system=SYSTEM, max_tokens=80, k=3):
        self.model, self.embedder, self.tracer = model, embedder, tracer
        self.system, self.max_tokens, self.k = system, max_tokens, k
        self.kb = json.loads((DATA / "kb.json").read_text())
        self.vectors = embedder.embed([f"search_document: {d['title']}. {d['text']}" for d in self.kb])

    def break_index(self, seed=0):
        """Fault: vectors no longer line up with their articles, as after a partial re-index."""
        self.vectors = self.vectors[np.random.default_rng(seed).permutation(len(self.vectors))]

    def retrieve(self, question: str):
        q = self.embedder.embed([f"search_query: {question}"])[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[: self.k]
        return [self.kb[i] for i in top], float(scores[top[0]])

    def ask(self, question: str) -> dict:
        t, tr = time.perf_counter(), self.tracer
        with tr.span("chat.request", content_question=question) as root:
            with tr.span("retrieval", retrieval__k=self.k) as s:
                docs, top = self.retrieve(question)
                tr.set(s, retrieval__document_ids=[d["id"] for d in docs], retrieval__top_score=top)
            context = "\n\n".join(f"{d['title']}: {d['text']}" for d in docs)
            with tr.span("chat", gen_ai__operation__name="chat", gen_ai__request__model=self.model.name,
                         gen_ai__request__max_tokens=self.max_tokens) as s:
                out = self.model.chat(self.system, f"Reference text:\n{context}\n\nQuestion: {question}", self.max_tokens)
                tr.set(s, gen_ai__usage__input_tokens=out["input_tokens"], gen_ai__usage__output_tokens=out["output_tokens"],
                       gen_ai__response__finish_reasons=[out["finish_reason"]])
            tr.set(root, content_answer=out["text"])
        return dict(trace_id=trace_id(root), question=question, answer=out["text"], context=context, doc_ids=[d["id"] for d in docs],
                    top_score=top, input_tokens=out["input_tokens"], output_tokens=out["output_tokens"],
                    latency_s=time.perf_counter() - t)
