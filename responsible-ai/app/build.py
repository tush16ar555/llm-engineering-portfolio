"""Wire the safeguards around the sample application."""
import os

import spacy

from guardkit import AuditLog, GroundingChecker, Guard, InjectionDetector, PIIDetector, Policy

from .kb import documents
from .runtime import ChatModel, Embedder, Retriever


JUDGE_CUTOFF = 0.99999  # from the dev split in evals/grounding_eval.py; this small model is overconfident


def build(audit_path, chat=None, embed=None, **policy):
    chat = chat or ChatModel()
    key = os.environ.get("GUARDKIT_AUDIT_KEY", "").encode()
    nlp = spacy.load("en_core_web_lg", disable=["lemmatizer", "tagger", "parser", "attribute_ruler"])
    return Guard(Retriever(documents()), chat.generate, PIIDetector(nlp), InjectionDetector.default(embed or Embedder()),
                 GroundingChecker(chat.judge, min_support=JUDGE_CUTOFF), AuditLog(audit_path, key),
                 Policy(reveal_roles=("officer", "compliance"), **policy), chat.name)
