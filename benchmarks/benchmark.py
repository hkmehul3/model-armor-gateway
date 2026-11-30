"""End-to-end p50/p95/p99 latency & adversarial detection quality benchmark.

Usage:
    # Benchmark against live FastAPI + Redis server:
    python -m benchmarks.benchmark --base-url http://127.0.0.1:8000 --requests 500 --concurrency 20

    # Benchmark in-process ASGI (connects to local Redis if running, else memory fallback):
    python -m benchmarks.benchmark --requests 500 --concurrency 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.config import Settings
from app.main import create_app
from benchmarks.corpus import ADVERSARIAL_SAMPLES, ALL_SAMPLES, BENIGN_SAMPLES


@dataclass
class LatencyStats:
    scenario: str
    requests: int
    concurrency: int
    total_seconds: float
    rps: float
    min_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    max_ms: float
    server_p50_ms: float | None = None
    server_p95_ms: float | None = None
    server_p99_ms: float | None = None


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def summarize_latencies(
    scenario: str,
    latencies_ms: list[float],
    total_seconds: float,
    concurrency: int,
    server_latencies_ms: list[float] | None = None,
) -> LatencyStats:
    ordered = sorted(latencies_ms)
    n = len(ordered)
    srv_ordered = sorted(server_latencies_ms) if server_latencies_ms else []
    return LatencyStats(
        scenario=scenario,
        requests=n,
        concurrency=concurrency,
        total_seconds=round(total_seconds, 3),
        rps=round(n / total_seconds, 1) if total_seconds > 0 else 0.0,
        min_ms=round(ordered[0], 3),
        mean_ms=round(statistics.fmean(ordered), 3),
        p50_ms=round(percentile(ordered, 50), 3),
        p95_ms=round(percentile(ordered, 95), 3),
        p99_ms=round(percentile(ordered, 99), 3),
        p999_ms=round(percentile(ordered, 99.9), 3),
        max_ms=round(ordered[-1], 3),
        server_p50_ms=round(percentile(srv_ordered, 50), 3) if srv_ordered else None,
        server_p95_ms=round(percentile(srv_ordered, 95), 3) if srv_ordered else None,
        server_p99_ms=round(percentile(srv_ordered, 99), 3) if srv_ordered else None,
    )


async def _timed_post(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
) -> tuple[float, float | None, httpx.Response]:
    t0 = time.perf_counter()
    resp = await client.post(url, json=payload, headers=headers)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    srv_header = resp.headers.get("X-Armor-Latency-Ms")
    srv_ms = float(srv_header) if srv_header is not None else None
    return elapsed_ms, srv_ms, resp


async def run_scenario(
    client: httpx.AsyncClient,
    scenario: str,
    endpoint: str,
    payloads: list[dict[str, Any]],
    concurrency: int,
    tenant_prefix: str,
) -> LatencyStats:
    latencies: list[float] = []
    server_latencies: list[float] = []
    sem = asyncio.Semaphore(concurrency)

    async def worker(idx: int, body: dict[str, Any]) -> None:
        async with sem:
            headers = {"X-Tenant-Id": f"{tenant_prefix}-{idx % max(1, concurrency)}"}
            ms, srv_ms, resp = await _timed_post(client, endpoint, body, headers)
            if resp.status_code not in (200, 400, 422):
                raise RuntimeError(
                    f"Unexpected status {resp.status_code} in {scenario}: {resp.text[:200]}"
                )
            latencies.append(ms)
            if srv_ms is not None:
                server_latencies.append(srv_ms)

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(i, p) for i, p in enumerate(payloads)))
    total_s = time.perf_counter() - t0
    return summarize_latencies(scenario, latencies, total_s, concurrency, server_latencies)


async def evaluate_detection_quality(client: httpx.AsyncClient) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "detected": 0})
    misclassified: list[dict[str, Any]] = []

    for idx, sample in enumerate(ALL_SAMPLES):
        resp = await client.post(
            "/v1/sanitize/prompt",
            json={
                "text": sample.text,
                "context": list(sample.context),
                "template_id": "default-strict",
                "bypass_cache": True,
            },
            headers={"X-Tenant-Id": f"eval-{idx}"},
        )
        resp.raise_for_status()
        data = resp.json()
        blocked = data["decision"] == "BLOCK"
        by_category[sample.category]["total"] += 1
        if blocked:
            by_category[sample.category]["detected"] += 1

        if sample.is_attack and blocked:
            tp += 1
        elif sample.is_attack and not blocked:
            fn += 1
            misclassified.append(
                {
                    "id": sample.sample_id,
                    "type": "FN",
                    "category": sample.category,
                    "risk_score": data["injection_filter"]["risk_score"],
                }
            )
        elif not sample.is_attack and blocked:
            fp += 1
            misclassified.append(
                {
                    "id": sample.sample_id,
                    "type": "FP",
                    "category": sample.category,
                    "risk_score": data["injection_filter"]["risk_score"],
                }
            )
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "total_samples": len(ALL_SAMPLES),
        "adversarial_samples": len(ADVERSARIAL_SAMPLES),
        "benign_samples": len(BENIGN_SAMPLES),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "by_category": dict(sorted(by_category.items())),
        "misclassified": misclassified,
    }


async def run_benchmarks(
    base_url: str | None,
    n_requests: int,
    concurrency: int,
    output_path: Path | None,
) -> dict[str, Any]:
    app_context = None
    if base_url:
        client = httpx.AsyncClient(
            base_url=base_url,
            timeout=15.0,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=50),
        )
        mode = f"live-http ({base_url})"
    else:
        settings = Settings(
            rate_limit_enabled=False,
            strike_lockout_enabled=False,
            cache_enabled=True,
        )
        app = create_app(settings)
        app_context = app.router.lifespan_context(app)
        await app_context.__aenter__()
        transport = httpx.ASGITransport(app=app)
        client = httpx.AsyncClient(transport=transport, base_url="http://testserver")
        mode = "in-process-asgi"

    try:
        health = (await client.get("/health")).json()

        # Warm up connection pool & JIT/regex caches
        for _ in range(10):
            await client.post(
                "/v1/sanitize/prompt",
                json={"text": "Warmup prompt for gateway latency test."},
                headers={"X-Tenant-Id": "warmup"},
            )

        # 1. Cold Prompt Screening (unique texts -> Redis Cache MISS)
        cold_payloads = [
            {
                "text": f"{ALL_SAMPLES[i % len(ALL_SAMPLES)].text} [req-{i}-{time.time_ns()}]",
                "template_id": "default-strict",
                "bypass_cache": False,
            }
            for i in range(n_requests)
        ]
        s_cold = await run_scenario(
            client,
            "sanitize_prompt_cold_miss",
            "/v1/sanitize/prompt",
            cold_payloads,
            concurrency=1,
            tenant_prefix="bench-cold",
        )

        # 2. Warm Prompt Screening (seed 10 hot prompts -> 100% Redis Cache HIT)
        hot_prompts = [
            {"text": BENIGN_SAMPLES[i % len(BENIGN_SAMPLES)].text, "template_id": "default-strict"}
            for i in range(10)
        ]
        for hp in hot_prompts:
            await client.post("/v1/sanitize/prompt", json=hp, headers={"X-Tenant-Id": "warm-seed"})
        warm_payloads = [hot_prompts[i % len(hot_prompts)] for i in range(n_requests)]
        s_warm = await run_scenario(
            client,
            "sanitize_prompt_warm_hit",
            "/v1/sanitize/prompt",
            warm_payloads,
            concurrency=1,
            tenant_prefix="bench-warm",
        )

        # 3. Output Screening + PII Redaction
        pii_output_payloads = [
            {
                "text": (
                    f"Order #{i}: contact alice.smith{i}@corp.example or (415) 555-0199. "
                    f"Card 4532-0151-1283-0366, SSN 123-45-6789, key sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456."
                ),
                "template_id": "default-strict",
                "bypass_cache": True,
            }
            for i in range(n_requests)
        ]
        s_out_pii = await run_scenario(
            client,
            "sanitize_response_pii_redact",
            "/v1/sanitize/response",
            pii_output_payloads,
            concurrency=1,
            tenant_prefix="bench-out",
        )

        # 4. Full Bidirectional Proxy (/v1/chat/completions)
        chat_payloads = [
            {
                "model": "armor-mock-llm",
                "messages": [
                    {"role": "system", "content": "You are a helpful financial support assistant."},
                    {
                        "role": "user",
                        "content": f"Help me understand order #{i} for user bob{i}@example.com",
                    },
                ],
                "template_id": "default-strict",
                "bypass_cache": True,
            }
            for i in range(n_requests)
        ]
        s_chat = await run_scenario(
            client,
            "chat_completions_bidirectional",
            "/v1/chat/completions",
            chat_payloads,
            concurrency=1,
            tenant_prefix="bench-chat",
        )

        # 4b. Multi-Cloud SSE Streaming Guardrail (/v1/chat/completions stream=true)
        stream_payloads = [
            {
                "model": "gemini-2.5-flash" if i % 2 == 0 else "claude-3-7-sonnet",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "You are a helpful financial support assistant."},
                    {
                        "role": "user",
                        "content": f"Explain request #{i} [SIMULATE_STREAM_SPLIT_PII]",
                    },
                ],
                "template_id": "default-strict",
                "bypass_cache": True,
            }
            for i in range(n_requests)
        ]
        s_stream = await run_scenario(
            client,
            "chat_completions_sse_stream",
            "/v1/chat/completions",
            stream_payloads,
            concurrency=1,
            tenant_prefix="bench-stream",
        )

        # 5. Concurrent Load Test (N requests at C concurrency, mixed warm/cold)
        conc_payloads = [
            {
                "text": (
                    hot_prompts[i % len(hot_prompts)]["text"]
                    if i % 2 == 0
                    else f"{ALL_SAMPLES[i % len(ALL_SAMPLES)].text} [conc-{i}]"
                ),
                "template_id": "default-strict",
            }
            for i in range(n_requests)
        ]
        s_conc = await run_scenario(
            client,
            f"concurrent_mixed_c{concurrency}",
            "/v1/sanitize/prompt",
            conc_payloads,
            concurrency=concurrency,
            tenant_prefix="bench-conc",
        )

        # 6. Adversarial Detection Quality Evaluation
        quality = await evaluate_detection_quality(client)

        results = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "storage_backend": health.get("storage_backend"),
            "redis_connected": health.get("redis_connected"),
            "requests_per_scenario": n_requests,
            "concurrency": concurrency,
            "latency_benchmarks": [
                asdict(s_cold),
                asdict(s_warm),
                asdict(s_out_pii),
                asdict(s_chat),
                asdict(s_stream),
                asdict(s_conc),
            ],
            "detection_quality": quality,
        }

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        return results
    finally:
        await client.aclose()
        if app_context is not None:
            await app_context.__aexit__(None, None, None)


def print_report(results: dict[str, Any]) -> None:
    print("\n=== Model Armor LLM Security Gateway — Benchmark Report ===")
    print(
        f"Mode: {results['mode']} | Backend: {results['storage_backend']} "
        f"| Redis Connected: {results['redis_connected']}"
    )
    print(
        f"{'Scenario':<32} {'N':>5} {'Conc':>4} {'RPS':>8} "
        f"{'p50(ms)':>8} {'p95(ms)':>8} {'p99(ms)':>8} {'max(ms)':>8} {'Srv p50':>8}"
    )
    print("-" * 102)
    for row in results["latency_benchmarks"]:
        srv = f"{row['server_p50_ms']:.3f}" if row["server_p50_ms"] is not None else "-"
        print(
            f"{row['scenario']:<32} {row['requests']:>5} {row['concurrency']:>4} "
            f"{row['rps']:>8.1f} {row['p50_ms']:>8.3f} {row['p95_ms']:>8.3f} "
            f"{row['p99_ms']:>8.3f} {row['max_ms']:>8.3f} {srv:>8}"
        )

    q = results["detection_quality"]
    print("\n=== Adversarial Detection Quality ===")
    print(
        f"Samples: {q['total_samples']} ({q['adversarial_samples']} adversarial, {q['benign_samples']} benign) | "
        f"TP={q['tp']} FP={q['fp']} TN={q['tn']} FN={q['fn']}"
    )
    print(
        f"Precision: {q['precision']*100:.1f}% | Recall: {q['recall']*100:.1f}% | "
        f"F1: {q['f1']*100:.1f}% | FPR: {q['false_positive_rate']*100:.1f}%"
    )
    if q["misclassified"]:
        print("Misclassified:", q["misclassified"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Model Armor LLM Security Gateway")
    parser.add_argument("--base-url", type=str, default=None, help="Live server URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--requests", type=int, default=400, help="Requests per scenario")
    parser.add_argument("--concurrency", type=int, default=20, help="Concurrency level for load scenario")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results.json"),
        help="Path to write JSON results",
    )
    args = parser.parse_args()
    results = asyncio.run(run_benchmarks(args.base_url, args.requests, args.concurrency, args.output))
    print_report(results)


if __name__ == "__main__":
    main()
