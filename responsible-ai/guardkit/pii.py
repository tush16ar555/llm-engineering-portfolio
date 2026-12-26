"""PII and secret detection, plus reversible masking.

Structured identifiers use a pattern and, where the format has one, a checksum. Names use a
spaCy model when one is supplied. The vault swaps values for placeholders such as [EMAIL_1],
so the language model never sees the originals.
"""
import ipaddress
import re
from dataclasses import dataclass

from .textnorm import normalise


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str
    text: str


def luhn(s):
    digits = [int(c) for c in s if c.isdigit()]
    total = sum(digits[-1::-2]) + sum(sum(divmod(2 * d, 10)) for d in digits[-2::-2])
    return 13 <= len(digits) <= 19 and len(set(digits)) > 1 and total % 10 == 0


_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff(s):
    c = 0
    for i, d in enumerate(reversed([int(x) for x in s if x.isdigit()])):
        c = _D[c][_P[i % 8][d]]
    return c == 0


def iban_ok(s):
    s = re.sub(r"\s", "", s).upper()
    return 15 <= len(s) <= 34 and int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


def ip_ok(s):
    try:
        ipaddress.ip_address(s)
        return True
    except ValueError:
        return False


def phone_ok(s):
    return 10 <= sum(c.isdigit() for c in s) <= 15


def short_phone_ok(s):
    return 7 <= sum(c.isdigit() for c in s) <= 15 and not re.fullmatch(r"(?:19|20)\d\d-\d\d-\d\d", s)


_AT = r"(?:@|\s?[\[(]\s?at\s?[\])]\s?|\s+at\s+(?=[\w-]+(?:\s+dot\s+|\s?[\[(]dot[\])])))"
_DOT = r"(?:\.|\s?[\[(]\s?dot\s?[\])]\s?|\s+dot\s+)"

# (kind, pattern, validator, group). Earlier entries win when two spans overlap.
RULES = [
    ("SECRET", r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,})\b", None, 0),
    ("SECRET", r"(?i)\b(?:password|passwd|api[_ ]?key|secret|token|otp|pin)\s*(?:is|=|:)\s*(?=\S*\d)(\S{4,})", None, 1),
    ("EMAIL", rf"(?i)\b[\w.+-]+{_AT}[\w-]+(?:{_DOT}[\w-]+)*{_DOT}[a-z]{{2,}}\b", None, 0),
    ("UPI", r"(?i)\b[\w.-]{2,}@(?:ok\w+|upi|ybl|ibl|axl|paytm|apl|\w*bank|\w*upi)\b(?!\.\w)", None, 0),
    ("IBAN", r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b", iban_ok, 0),
    ("CARD", r"(?<![\d.])(?:\d[ .-]?){12,18}\d(?![\d])", luhn, 0),
    ("AADHAAR", r"(?<![\d])[2-9]\d{3}[ .-]?\d{4}[ .-]?\d{4}(?![\d])", verhoeff, 0),
    ("PAN", r"(?i)\b[a-z]{3}[abcfghljpt][a-z][ -]?\d{4}[ -]?[a-z]\b", None, 0),
    ("IFSC", r"\b[A-Z]{4}0[A-Z0-9]{6}\b", None, 0),
    ("SSN", r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b", None, 0),
    ("ACCOUNT", r"(?i)\b(?:account|acct|a/c|folio)\b[^\d\n]{0,20}(\d[\d -]{7,20}\d)", None, 1),
    ("IP", r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.]*\d)|(?<![\w:])(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b", ip_ok, 0),
    ("PHONE", r"(?<![\w.])(?:\+|00)\d{1,3}[ .()-]{0,2}(?:\d[ .()-]{0,2}){7,12}\d(?!\w)", phone_ok, 0),
    ("PHONE", r"(?<![\w.+-])(?:0|91[ -]?)?[6-9]\d{4}[ .-]?\d{5}(?![\w-])", phone_ok, 0),
    ("PHONE", r"(?<![\w.-])(?:1[ .-])?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?:x\d+)?(?!\w)", phone_ok, 0),
    # Other national formats are ambiguous, so they need brackets, a leading zero or a nearby word.
    ("PHONE", r"(?<![\w.])(?:\(\d{2,4}\) ?|0\d{1,4}[ .-])\d{2,4}(?:[ .-]?\d{2,4}){1,3}(?:x\d+)?(?!\w)", short_phone_ok, 0),
    ("PHONE", r"(?i)\b(?:phone|mobile|call|tel|telephone|contact|fax|cell|whatsapp|sms|number)\b[^\d\n]{0,40}(\d{2,5}(?:[ .-]?\d{2,5}){1,4})(?!\w)", short_phone_ok, 1),
    ("CARD", r"(?i)\bcard\b[^\d\n]{0,40}(\d{12})(?!\d)", None, 1),
]
RULES = [(k, re.compile(p), v, g) for k, p, v, g in RULES]


class PIIDetector:
    """`nlp` is an optional spaCy pipeline used for person names."""

    def __init__(self, nlp=None):
        self.nlp = nlp

    def find(self, text):
        norm, index = normalise(text)
        taken, spans = [False] * len(norm), []

        def add(a, b, kind):
            if a < b and not any(taken[a:b]):
                taken[a:b] = [True] * (b - a)
                start, end = index[a], index[b - 1] + 1
                spans.append(Span(start, end, kind, text[start:end]))

        for kind, pattern, valid, group in RULES:
            for m in pattern.finditer(norm):
                if valid is None or valid(m.group(group)):
                    add(*m.span(group), kind)
        if self.nlp:
            for e in self.nlp(norm).ents:
                if e.label_ == "PERSON":  # "Asha Menon's" and "Asha Menon" must share a placeholder
                    add(e.start_char, e.start_char + len(re.sub(r"['’]s?$", "", e.text)), "PERSON")
        return sorted(spans, key=lambda s: s.start)


class Vault:
    """Placeholder map for one request. It lives in memory and is never logged."""

    def __init__(self, detector):
        self.detector = detector
        self._by_value, self._by_token, self._origin, self._n = {}, {}, {}, {}

    def mask(self, text, origin="user"):
        out, last = [], 0
        for s in self.detector.find(text):
            key = (s.kind, re.sub(r"[\s.\-()]", "", s.text).lower())
            if key not in self._by_value:
                self._n[s.kind] = self._n.get(s.kind, 0) + 1
                token = f"[{s.kind}_{self._n[s.kind]}]"
                self._by_value[key], self._by_token[token] = token, s.text
                self._origin[token] = set()
            token = self._by_value[key]
            self._origin[token].add(origin)
            out += [text[last:s.start], token]
            last = s.end
        return "".join(out) + text[last:]

    def restore(self, text, origins=("user",)):
        """Put values back only when they came from one of the permitted origins."""
        for token, value in self._by_token.items():
            if self._origin[token] & set(origins):
                text = text.replace(token, value)
        return text

    def counts(self):
        return dict(self._n)
