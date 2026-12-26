from prometheus_client import Counter, Gauge, Histogram

SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 45)
REQUESTS = Counter("api_requests_total", "Requests", ["route", "status"])
REQUEST_SECONDS = Histogram("api_request_seconds", "Request duration", ["route"], buckets=SECONDS)
LLM_SECONDS = Histogram("llm_call_seconds", "Successful model call duration", ["provider"], buckets=SECONDS)
LLM_INFLIGHT = Gauge("llm_inflight", "Model calls in flight")
FAILOVERS = Counter("llm_provider_errors_total", "Provider errors that triggered failover", ["provider"])
BREAKER_OPEN = Gauge("llm_breaker_open", "1 while a provider's circuit is open", ["provider"])
CACHE = Counter("llm_cache_total", "Cache lookups", ["stage", "result"])
UNGROUNDED = Counter("answers_replaced_total", "Model answers replaced by the template")
