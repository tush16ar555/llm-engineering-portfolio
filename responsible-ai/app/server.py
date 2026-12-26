"""Small HTTP API: POST /ask and GET /audit/verify.

The demo reads the caller's role from a token table in the GUARDKIT_TOKENS environment variable, a JSON object
such as {"token": {"id": "u1", "roles": ["clerk"]}}. Replace it with your identity provider.
"""
import hmac
import json
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from guardkit import User

from .build import build

app = FastAPI(title="Guarded assistant")
guard = build(os.environ.get("GUARDKIT_AUDIT_LOG", "audit.jsonl"))
TOKENS = json.loads(os.environ.get("GUARDKIT_TOKENS", "{}"))


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def caller(authorization: str = Header("")):
    given = authorization.removeprefix("Bearer ").encode()
    for token, u in TOKENS.items():
        if hmac.compare_digest(token.encode(), given):
            return User(u["id"], frozenset(u["roles"]))
    raise HTTPException(401, "Unknown token")


@app.post("/ask")
def ask(body: Ask, user: User = Depends(caller)):
    r = guard.ask(body.question, user)
    return {"answer": r.text, "decision": r.decision, "reasons": r.reasons, "audit_id": r.audit_id}


@app.get("/audit/verify")
def verify(expected_head: str | None = None, user: User = Depends(caller)):
    if "compliance" not in user.roles:
        raise HTTPException(403, "Compliance role needed")
    ok, message = guard.audit.verify(expected_head)
    return {"ok": ok, "message": message}
