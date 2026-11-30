"""Zero-dependency Prometheus / OpenMetrics exposition registry for Model Armor."""

from __future__ import annotations

import collections
from typing import Iterable

from app.schemas import ProviderCircuitStatus

LATENCY_BUCKETS_MS: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0)

_CIRCUIT_STATE_CODE: dict[str, int] = {
    "closed": 0,
    "half_open": 1,
    "open": 2,
}


class PrometheusRegistry:
    """In-process Prometheus metrics collector for latency histograms and platform counters."""

    def __init__(self) -> None:
        self._decisions: dict[tuple[str, str], int] = collections.defaultdict(int)
        self._cache: dict[str, int] = collections.defaultdict(int)
        self._failovers: dict[tuple[str, str], int] = collections.defaultdict(int)
        self._streaming_requests: int = 0
        self._streaming_aborts: int = 0
        self._degraded_events: dict[str, int] = collections.defaultdict(int)
        # Histogram buckets per direction: bucket_counts, sum, count
        self._hist_buckets: dict[str, list[int]] = {}
        self._hist_sum: dict[str, float] = collections.defaultdict(float)
        self._hist_count: dict[str, int] = collections.defaultdict(int)

    def observe_screening(
        self,
        *,
        direction: str,
        decision: str,
        latency_ms: float,
        cache_hit: bool,
        degraded: bool = False,
    ) -> None:
        self._decisions[(direction, decision.lower())] += 1
        self._cache["hit" if cache_hit else "miss"] += 1
        if degraded:
            self._degraded_events[decision.lower()] += 1

        if direction not in self._hist_buckets:
            self._hist_buckets[direction] = [0] * (len(LATENCY_BUCKETS_MS) + 1)
        buckets = self._hist_buckets[direction]
        for idx, upper in enumerate(LATENCY_BUCKETS_MS):
            if latency_ms <= upper:
                buckets[idx] += 1
        buckets[-1] += 1
        self._hist_sum[direction] += latency_ms
        self._hist_count[direction] += 1

    def observe_failover(self, selected_provider: str, cloud: str) -> None:
        self._failovers[(selected_provider, cloud)] += 1

    def observe_stream(self, aborted: bool) -> None:
        self._streaming_requests += 1
        if aborted:
            self._streaming_aborts += 1

    def render(self, provider_statuses: Iterable[ProviderCircuitStatus] = ()) -> str:
        lines: list[str] = [
            "# HELP armor_screening_requests_total Total Model Armor screening requests by direction and decision.",
            "# TYPE armor_screening_requests_total counter",
        ]
        for (direction, decision), count in sorted(self._decisions.items()):
            lines.append(
                f'armor_screening_requests_total{{direction="{direction}",decision="{decision}"}} {count}'
            )

        lines.extend(
            [
                "# HELP armor_decision_cache_total Decision cache lookups partitioned by hit/miss.",
                "# TYPE armor_decision_cache_total counter",
            ]
        )
        for status, count in sorted(self._cache.items()):
            lines.append(f'armor_decision_cache_total{{result="{status}"}} {count}')

        lines.extend(
            [
                "# HELP armor_multicloud_failover_total Requests served via cross-cloud failover.",
                "# TYPE armor_multicloud_failover_total counter",
            ]
        )
        for (provider, cloud), count in sorted(self._failovers.items()):
            lines.append(
                f'armor_multicloud_failover_total{{provider="{provider}",cloud="{cloud}"}} {count}'
            )

        lines.extend(
            [
                "# HELP armor_streaming_requests_total Total SSE streaming requests inspected.",
                "# TYPE armor_streaming_requests_total counter",
                f"armor_streaming_requests_total {self._streaming_requests}",
                "# HELP armor_streaming_aborts_total SSE streams terminated mid-flight by output guardrails.",
                "# TYPE armor_streaming_aborts_total counter",
                f"armor_streaming_aborts_total {self._streaming_aborts}",
            ]
        )

        lines.extend(
            [
                "# HELP armor_degraded_events_total Screening events handled via fail-open or fail-closed fallback.",
                "# TYPE armor_degraded_events_total counter",
            ]
        )
        for outcome, count in sorted(self._degraded_events.items()):
            lines.append(f'armor_degraded_events_total{{outcome="{outcome}"}} {count}')

        lines.extend(
            [
                "# HELP armor_provider_circuit_state Provider circuit breaker state (0=closed, 1=half_open, 2=open).",
                "# TYPE armor_provider_circuit_state gauge",
            ]
        )
        for st in provider_statuses:
            code = _CIRCUIT_STATE_CODE.get(st.state, 0)
            lines.append(
                f'armor_provider_circuit_state{{provider="{st.provider}",cloud="{st.cloud}"}} {code}'
            )

        lines.extend(
            [
                "# HELP armor_screening_duration_ms Screening latency histogram in milliseconds.",
                "# TYPE armor_screening_duration_ms histogram",
            ]
        )
        for direction, buckets in sorted(self._hist_buckets.items()):
            for idx, upper in enumerate(LATENCY_BUCKETS_MS):
                lines.append(
                    f'armor_screening_duration_ms_bucket{{direction="{direction}",le="{upper}"}} {buckets[idx]}'
                )
            lines.append(
                f'armor_screening_duration_ms_bucket{{direction="{direction}",le="+Inf"}} {buckets[-1]}'
            )
            lines.append(
                f'armor_screening_duration_ms_sum{{direction="{direction}"}} {self._hist_sum[direction]:.3f}'
            )
            lines.append(
                f'armor_screening_duration_ms_count{{direction="{direction}"}} {self._hist_count[direction]}'
            )

        return "\n".join(lines) + "\n"
