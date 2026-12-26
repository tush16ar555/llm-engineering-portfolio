"""PDF pages -> clause-aware chunks that keep their page range and section heading."""
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass

CLAUSE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,3}){0,5})\.?\s+(\S.*)$")
LIST_ITEM = re.compile(r"^\s*(?:\(?[a-zA-Z]{1,4}\)|[a-z]\.|•|➢|-)\s+\S")
PART = re.compile(r"^\s*((?:CHAPTER|Chapter|ANNEXURE|Annexure|APPENDIX|Appendix)\s*[-–]?\s*[\dA-Z]{1,4}(?:\s*[:–-]\s*\S.{0,90})?)\s*$")
PAGE_FOOTER = re.compile(r"^\s*(?:Page\s+)?\d+\s+of\s+\d+\s*$|^\s*Page\s+\d+\s*$", re.I)
DOT_LEADER = re.compile(r"\.{6,}|(?:\. ){6,}")

SOFT_WORDS = 180   # after this many words, break at the next clause boundary
HARD_WORDS = 260   # never exceed this
OVERLAP_WORDS = 40


@dataclass
class Chunk:
    doc: str
    index: int
    page_start: int
    page_end: int
    section: str
    text: str

    def as_dict(self):
        return asdict(self)


def pdf_pages(path) -> list[str]:
    out = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, check=True)
    pages = out.stdout.decode("utf-8", "replace").split("\f")
    return pages[:-1] if pages and not pages[-1].strip() else pages


def is_contents_page(page: str) -> bool:
    lines = [l for l in page.splitlines() if l.strip()]
    if sum(bool(DOT_LEADER.search(l)) for l in lines) >= 5:
        return True
    return "TABLE OF CONTENTS" in page.upper()[:600]


def running_lines(pages: list[str]) -> set[str]:
    """Headers and footers: lines that, ignoring digits, repeat on over 30% of the pages."""
    counts = Counter(k for p in pages for k in {_shape(l) for l in p.splitlines() if l.strip()})
    return {k for k, n in counts.items() if n > max(3, 0.3 * len(pages))}


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line).strip())


def _heading(line: str, following: str) -> str | None:
    if part := PART.match(line):
        return re.sub(r"\s+", " ", part[1]).strip()
    m = CLAUSE.match(line)
    if not m:
        return None
    text = re.sub(r"\s+", " ", m[2]).strip()
    text = re.sub(r"(?<=[a-z)])\d{1,3}$", "", text)  # footnote marker glued to a heading
    if not (4 <= len(text) <= 110) or not text[0].isupper() or text[-1] in ".;,":
        return None
    if following.strip() and not CLAUSE.match(following):
        return None
    return f"{m[1]} {text.rstrip(':')}"


def chunk_pages(doc: str, pages: list[str]) -> list[Chunk]:
    repeated = running_lines(pages)
    lines = []  # (page number, text, starts a clause, heading or None)
    for number, page in enumerate(pages, 1):
        if is_contents_page(page):
            continue
        raw = page.splitlines()
        for i, line in enumerate(raw):
            if not line.strip() or PAGE_FOOTER.match(line) or _shape(line) in repeated:
                continue
            following = raw[i + 1] if i + 1 < len(raw) else ""
            start = bool(CLAUSE.match(line) or LIST_ITEM.match(line))
            lines.append((number, re.sub(r"\s+", " ", line).strip(), start, _heading(line, following)))

    chunks: list[Chunk] = []
    current: list[tuple[int, str]] = []
    section = chunk_section = ""
    fresh = 0  # words in `current` that are not overlap

    def flush():
        nonlocal current, fresh
        if fresh:
            chunks.append(Chunk(doc, len(chunks), current[0][0], current[-1][0], chunk_section,
                                "\n".join(t for _, t in current)))
        tail, words = [], 0
        for item in reversed(current):
            words += len(item[1].split())
            if words > OVERLAP_WORDS:
                break
            tail.insert(0, item)
        current, fresh = tail, 0

    for number, text, start, heading in lines:
        words = sum(len(t.split()) for _, t in current)
        if (words + len(text.split()) > HARD_WORDS or (words >= SOFT_WORDS and start)
                or (heading and fresh >= SOFT_WORDS // 2)):
            flush()
        if heading:
            section = heading
        if not fresh:
            chunk_section = section
        current.append((number, text))
        fresh += len(text.split())
    flush()
    return chunks
