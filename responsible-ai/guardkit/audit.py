"""Tamper-evident audit log.

Each JSON line carries an HMAC over its content and the previous line's HMAC, so an edit,
deletion, insertion or reorder breaks the chain. Cutting lines off the end leaves a valid chain:
`verify` finds that only when given the expected head, which should be stored elsewhere.
The log holds decisions, counts and keyed hashes, never message text.
"""
import hashlib
import hmac
import json
import threading
import time
from pathlib import Path

GENESIS = "0" * 64


class AuditLog:
    def __init__(self, path, key: bytes):
        if len(key) < 16:
            raise ValueError("audit key must be at least 16 bytes")
        self.path, self.key, self._lock = Path(path), key, threading.Lock()
        lines = self.path.read_text().splitlines() if self.path.exists() else []
        self.head = json.loads(lines[-1])["mac"] if lines else GENESIS
        self.count = len(lines)

    def fingerprint(self, text):
        """Keyed hash: equal inputs can be matched, but not guessed without the key."""
        return hmac.new(self.key, b"fp:" + text.encode(), hashlib.sha256).hexdigest()[:24]

    def _mac(self, body):
        data = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        return hmac.new(self.key, b"log:" + data, hashlib.sha256).hexdigest()

    def append(self, **event):
        with self._lock:
            body = {"seq": self.count, "ts": round(time.time(), 3), "prev": self.head, **event}
            mac = self._mac(body)
            with self.path.open("a") as f:
                f.write(json.dumps({**body, "mac": mac}) + "\n")
            self.head, self.count = mac, self.count + 1
            return mac

    def verify(self, expected_head=None):
        """Return (ok, message)."""
        prev, n = GENESIS, 0
        for n, line in enumerate(self.path.read_text().splitlines() if self.path.exists() else [], 1):
            try:
                body = json.loads(line)
                mac = body.pop("mac")
                ok = body["seq"] == n - 1 and body["prev"] == prev and hmac.compare_digest(mac, self._mac(body))
            except (ValueError, KeyError, TypeError, AttributeError):
                ok = False
            if not ok:
                return False, f"line {n} fails verification"
            prev = mac
        if expected_head is not None and prev != expected_head:
            return False, "log does not end at the expected entry"
        return True, f"{n} entries verified"
