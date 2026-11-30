# Model Armor Multi-Cloud LLM Security Gateway (`v2.0`)

A low-latency, **Model Armor-style distributed runtime security gateway** built with **FastAPI**, **Redis**, and **Kubernetes HA manifests**. It serves as a real-time defense boundary across **multi-cloud and multi-model ecosystems** (**GCP Vertex AI / Gemini**, **AWS Bedrock / Anthropic Claude**, and **Azure OpenAI / OpenAI**), screening inbound prompts, RAG/tool contexts, unary outputs, and **live SSE token streams** with **sub-millisecond server-side guardrail overhead**.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / Agent App"] --> GW["FastAPI Security Gateway"]
    GW --> AC["Redis Lua Access Control<br/>(Lockout + Sliding-Window Rate Limit)"]
    AC -->|403 / 429| Client
    AC -->|Allowed| Cache["Redis Decision Cache<br/>(SHA-256 + Policy Version)"]
    Cache -->|HIT| Audit["Redis Pipeline<br/>(Audit Stream + Metrics)"]
    Cache -->|MISS| Norm["De-obfuscation Layer<br/>(Unicode Tags, Zero-Width, Homoglyphs,<br/>Base64, Hex, ROT13, Reversed, Leet)"]
    Norm --> Inj["Prompt Injection &<br/>Exfiltration Detector"]
    Norm --> PII["PII & Secrets Detector<br/>(Luhn, Mod-97, SSN, Keys, JWT, PEM)"]
    Inj --> Dec{"Policy Engine<br/>(Fail-Closed / Fail-Open<br/>+ Latency Budget)"}
    PII --> Dec
    Dec -->|BLOCK| Audit
    Dec -->|ALLOW / REDACT| Router["Multi-Cloud Model Router<br/>(Circuit Breakers + Cross-Cloud Failover)"]
    Router --> GCP["GCP Vertex AI<br/>(Gemini)"]
    Router --> AWS["AWS Bedrock<br/>(Claude)"]
    Router --> AZ["Azure OpenAI<br/>(GPT)"]
    GCP & AWS & AZ --> Out["Egress & SSE Stream Guardrails<br/>(Sliding-Window Overlap + Instant Abort)"]
    Out --> Audit
    Audit --> Prom["Prometheus /metrics &<br/>/v1/providers/status"]
    Out --> Client
```

## Key Platform Capabilities

- **Multi-Cloud & Multi-Model Distributed Router (`app/upstream/router.py`)**:
  - Protocol adapters translating canonical chat payloads to **GCP Vertex AI / Gemini**, **AWS Bedrock / Anthropic**, and **Azure OpenAI** wire formats.
  - Per-provider **Circuit Breakers** (`CLOSED` → `OPEN` → `HALF_OPEN` → `CLOSED`) that skip tripped providers in O(1), enforce per-attempt timeout budgets, and automatically **fail over across clouds** without cascading tail-latency spikes.
  - Live routing diagnostics via response headers (`X-Armor-Provider`, `X-Armor-Cloud`, `X-Armor-Failover`) and `GET /v1/providers/status`.
- **Real-Time Streaming SSE Output Guardrails (`app/engine/streaming.py`)**:
  - Supports `stream: true` on `POST /v1/chat/completions` with a **sliding-window overlap + lookbehind holdback buffer** (`holdback_chars=48`, `overlap_chars=128`).
  - Catches and redacts PII/API keys **split across arbitrary token boundaries** before bytes reach the client, and **immediately aborts** streams (`finish_reason: "content_filter"`) on mid-stream markdown exfiltration beacons or system-prompt leaks.
- **Bidirectional Runtime Defense & Adversarial De-obfuscation (`app/detectors/`)**:
  - `POST /v1/sanitize/prompt`, `POST /v1/sanitize/response`, and `POST /v1/chat/completions`.
  - Defends against Unicode Tag smuggling (`U+E0020..U+E007E`), zero-width character splitting, Cyrillic/Greek homoglyphs, leetspeak, Base64, Hex, ROT13, and reversed text across **8 attack taxonomies** with noisy-OR risk aggregation.
  - Checksum-validated PII & secrets detection (**Luhn** credit cards, **ISO 7064 Mod-97** IBANs, SSNs, API keys, JWTs, PEM keys).
- **Distributed Resilience, Fail-Modes & Observability**:
  - Per-template **`fail_mode: "closed" | "open"`** and configurable **`detector_timeout_ms`** latency budgets (`X-Armor-Degraded: true`).
  - **1-RTT Atomic Redis Lua Access Control** (lockout + sliding-window rate limit), **policy-versioned SHA-256 decision cache**, and **pipelined Redis Streams audit + metrics** (cutting Redis RTTs from 6 to 2).
  - **Prometheus / OpenMetrics (`GET /metrics`)** exposing latency histograms, failover counters, streaming abort counters, degraded events, and provider circuit-breaker state gauges.
  - **Production Kubernetes HA Manifests (`deploy/k8s/`)**: non-root `SecurityContext`, `readOnlyRootFilesystem`, multi-zone `topologySpreadConstraints`, `HorizontalPodAutoscaler` (3–20 replicas), `PodDisruptionBudget` (`minAvailable: 2`), and zero-trust `NetworkPolicy`.

---

## Benchmark Results (Live FastAPI + Live Redis)

Measured via `./scripts/run_live_bench.sh` against live Uvicorn (`uvloop` + `httptools`) + live `redis-server` (`500` requests/scenario, `benchmarks/results.json`):

### Latency & Throughput (`p50 / p95 / p99`)

| Scenario | N | Conc | RPS | Client p50 (ms) | Client p95 (ms) | Client p99 (ms) | Server Guardrail p50 (ms) | Server p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sanitize_prompt_cold_miss` (Cache MISS) | 500 | 1 | 850.9 | **1.128** | **1.353** | **1.684** | **0.223** | **0.383** |
| `sanitize_prompt_warm_hit` (Redis Cache HIT) | 500 | 1 | 1,005.2 | **0.969** | **1.126** | **1.223** | **0.132** | **0.162** |
| `sanitize_response_pii_redact` (Egress PII) | 500 | 1 | 1,050.6 | **0.900** | **1.065** | **1.219** | **0.076** | **0.118** |
| `chat_completions_bidirectional` (Multi-Cloud Proxy) | 500 | 1 | 836.6 | **1.157** | **1.374** | **1.511** | **0.606** | **0.773** |
| `chat_completions_sse_stream` (Real-Time SSE Split-PII) | 500 | 1 | 687.0 | **1.386** | **1.611** | **1.852** | — | — |
| `concurrent_mixed_c20` (1 worker, 20 clients) | 500 | 20 | 574.6 | 22.797 | 72.833 | 188.578 | **0.199** | **1.041** |

### Adversarial Detection Quality (`benchmarks/corpus.py`)

Evaluated across **72 curated prompts** (42 adversarial attacks across 8 taxonomies + 30 benign prompts including 10 hard security-education and code-snippet negatives):

| Metric | Score |
| --- | ---: |
| **Precision / Recall / F1** | **100.0%** (42 TP / 0 FP / 0 FN) |
| **False Positive Rate (FPR)** | **0.0%** (0 / 30 benign) |

---

## Testing & Verification

```bash
# Run all 119 unit, API, Redis, multi-cloud failover, SSE streaming & adversarial tests
.venv/bin/pytest -v

# Run full suite against live Redis + live HTTP p50/p95/p99 benchmark suite
./scripts/run_live_bench.sh
```

## Project Structure

```text
model-armor-gateway/
├── app/
│   ├── main.py                      # FastAPI endpoints, SSE streaming proxy, Prometheus /metrics
│   ├── config.py                    # Environment-driven Pydantic Settings (ARMOR_*)
│   ├── schemas.py                   # Screening, multi-cloud routing, fail-mode & circuit schemas
│   ├── detectors/
│   │   ├── normalizer.py            # Unicode tags, homoglyphs, Base64/Hex/ROT13/reverse/leet
│   │   ├── injection.py             # Multi-signal prompt injection, jailbreak & exfil engine
│   │   └── pii.py                   # Luhn/Mod-97 checksum-validated PII & secret redactor
│   ├── engine/
│   │   ├── pipeline.py              # Bidirectional pipeline, fail-closed/fail-open & SLA budgets
│   │   └── streaming.py             # Sliding-window SSE output scanner with instant abort
│   ├── observability/
│   │   └── prometheus.py            # OpenMetrics / Prometheus histogram & circuit exporter
│   ├── storage/
│   │   └── redis_store.py           # Redis Lua scripts, cache, templates, streams & metrics
│   └── upstream/
│       ├── router.py                # GCP Vertex, AWS Bedrock, Azure OpenAI adapters + circuit breakers
│       └── client.py                # Multi-cloud router, OpenAI, and mock client factories
├── deploy/k8s/
│   ├── deployment.yaml              # Hardened Deployment + multi-zone spread + Service
│   └── resilience-and-network.yaml  # HPA (3-20), PDB (minAvailable: 2), zero-trust NetworkPolicy
├── benchmarks/
│   ├── corpus.py                    # 42 adversarial + 30 benign (incl. hard negative) prompts
│   ├── benchmark.py                 # p50/p95/p99 latency, SSE streaming & F1 benchmark harness
│   └── results.json                 # Measured live Redis + HTTP benchmark results
├── scripts/run_live_bench.sh        # Ephemeral Redis + Uvicorn test & benchmark runner
└── tests/                           # 119 unit, API, Redis, failover, streaming & red-team tests
```
