"""Thread-safe Prometheus text exposition metrics registry."""

from __future__ import annotations

import threading
from collections import defaultdict


def _escape(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_escape(v)}"' for k, v in labels)
    return "{" + inner + "}"


class MetricsRegistry:
    """In-memory Prometheus metrics collector for agent serving, gating, and circuit breaker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = defaultdict(dict)
        self._gauges: dict[str, dict[tuple[tuple[str, str], ...], float]] = defaultdict(dict)

    def inc(self, name: str, amount: float = 1.0, **labels: str) -> None:
        key = tuple(sorted((k, str(v)) for k, v in labels.items()))
        with self._lock:
            self._counters[name][key] = self._counters[name].get(key, 0.0) + float(amount)

    def set_gauge(self, name: str, value: float, **labels: str) -> None:
        key = tuple(sorted((k, str(v)) for k, v in labels.items()))
        with self._lock:
            self._gauges[name][key] = float(value)

    def render_prometheus(self) -> str:
        help_meta = {
            "harness_requests_total": ("counter", "Total agent requests routed through the data plane."),
            "harness_p0_errors_total": ("counter", "Total P0 safety/evidence errors observed."),
            "harness_guardrail_interventions_total": ("counter", "Total guardrail middleware interventions."),
            "harness_tokens_total": ("counter", "Total LLM tokens consumed by kind."),
            "harness_cached_tokens_total": ("counter", "Total LLM cached prompt tokens saved via prefix caching."),
            "harness_request_duration_ms_sum": ("counter", "Cumulative request latency in milliseconds."),
            "harness_request_duration_ms_count": ("counter", "Count of latency observations."),
            "harness_evolution_jobs_total": ("counter", "Total Harness RSI evolution jobs by strategy and status."),
            "harness_circuit_breaker_trips_total": ("counter", "Total canary auto-rollback circuit breaker trips."),
            "harness_canary_weight": ("gauge", "Current canary traffic weight percentage (0-100)."),
            "harness_active_regression_cases": ("gauge", "Active regression suite cases protecting releases."),
        }
        lines: list[str] = []
        with self._lock:
            for metric_name, (mtype, desc) in help_meta.items():
                lines.append(f"# HELP {metric_name} {desc}")
                lines.append(f"# TYPE {metric_name} {mtype}")
                store = self._counters if mtype == "counter" else self._gauges
                series = store.get(metric_name, {})
                if not series:
                    lines.append(f"{metric_name} 0")
                else:
                    for labels, val in sorted(series.items()):
                        lbl = _fmt_labels(labels)
                        if float(val).is_integer():
                            lines.append(f"{metric_name}{lbl} {int(val)}")
                        else:
                            lines.append(f"{metric_name}{lbl} {val:.6f}")
        return "\n".join(lines) + "\n"
