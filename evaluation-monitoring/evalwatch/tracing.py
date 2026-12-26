"""OpenTelemetry tracing for LLM applications, stored in SQLite.

Spans use the OpenTelemetry GenAI attribute names, so the same instrumentation can be sent to any
OTLP backend by adding a second span processor. Text is not stored unless capture_content is on,
and is redacted when it is.
"""
from __future__ import annotations
import json, re, sqlite3, threading
from contextlib import contextmanager
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

SCHEMA = """
CREATE TABLE IF NOT EXISTS spans(trace_id TEXT, span_id TEXT PRIMARY KEY, parent_id TEXT, name TEXT,
  start_ns INTEGER, duration_ms REAL, status TEXT, attributes TEXT);
CREATE INDEX IF NOT EXISTS spans_trace ON spans(trace_id);
CREATE TABLE IF NOT EXISTS evaluations(trace_id TEXT, evaluator TEXT, score REAL, passed INTEGER,
  PRIMARY KEY(trace_id, evaluator));
CREATE TABLE IF NOT EXISTS alerts(rule TEXT, severity TEXT, opened_at INTEGER, closed_at INTEGER, value REAL, reference REAL);
"""
_REDACT = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"), (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[card]"),
           (re.compile(r"\+?\d[\d -]{8,}\d"), "[phone]")]

def redact(text: str) -> str:
    for pattern, label in _REDACT:
        text = pattern.sub(label, text)
    return text

class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def write(self, sql: str, rows: list[tuple]):
        with self.lock, self.db:
            self.db.executemany(sql, rows)

    def query(self, sql: str, args=()) -> list[tuple]:
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def add_evaluation(self, trace_id: str, evaluator: str, score: float, passed: bool | None = None):
        self.write("INSERT OR REPLACE INTO evaluations VALUES(?,?,?,?)",
                   [(trace_id, evaluator, score, None if passed is None else int(passed))])

class SQLiteSpanExporter(SpanExporter):
    def __init__(self, store: Store):
        self.store = store

    def export(self, spans):
        self.store.write("INSERT OR REPLACE INTO spans VALUES(?,?,?,?,?,?,?,?)", [
            (format(s.context.trace_id, "032x"), format(s.context.span_id, "016x"),
             format(s.parent.span_id, "016x") if s.parent else None, s.name, s.start_time,
             (s.end_time - s.start_time) / 1e6, s.status.status_code.name, json.dumps(dict(s.attributes))) for s in spans])
        return SpanExportResult.SUCCESS

class Tracer:
    def __init__(self, store: Store, service: str, capture_content: bool = False):
        self.capture_content = capture_content
        self.provider = TracerProvider()
        self.provider.add_span_processor(BatchSpanProcessor(SQLiteSpanExporter(store)))
        self._tracer = self.provider.get_tracer(service)

    @contextmanager
    def span(self, name: str, **attributes):
        with self._tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False) as s:
            self.set(s, **attributes)
            try:
                yield s
            except Exception as e:
                s.set_attribute("error.type", type(e).__name__)
                s.set_status(Status(StatusCode.ERROR))
                raise

    def set(self, span, **attributes):
        for k, v in attributes.items():
            if k.startswith("content_"):
                if not self.capture_content:
                    continue
                v = redact(str(v))
            span.set_attribute(k.replace("__", "."), v)

    def flush(self):
        self.provider.force_flush()

def trace_id(span) -> str:
    return format(span.get_span_context().trace_id, "032x")
