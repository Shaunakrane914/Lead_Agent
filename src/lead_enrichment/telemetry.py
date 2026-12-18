from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime

from lead_enrichment.models import CompanyIntelligence, RunMetadata, RunReport


@dataclass
class Attempt:
    prompt_tokens: int
    retry: bool
    fallback: bool
    success: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost: float | None = None


@dataclass
class Usage:
    """Per-domain counters shared by child tasks, including cancelled attempts."""

    attempts: list[Attempt] = field(default_factory=list)
    search_attempts: int = 0
    cache_hits: int = 0

    @property
    def tokens(self) -> int:
        return sum(
            (a.input_tokens if a.input_tokens is not None else a.prompt_tokens)
            + (a.output_tokens or 0)
            for a in self.attempts
        )


active_usage: ContextVar[Usage | None] = ContextVar("active_usage", default=None)


def build_run_report(
    results: list[CompanyIntelligence],
    replay_mode: str = "off",
    wall_time_s: float | None = None,
) -> RunReport:
    """Aggregate per-domain intelligence and telemetry into a RunReport."""
    succeeded = sum(1 for r in results if r.status == "success")
    partial = sum(1 for r in results if r.status == "partial")
    failed = sum(1 for r in results if r.status == "failed")

    total_llm_calls = sum(r.telemetry.llm_calls for r in results)
    total_search_calls = sum(r.telemetry.search_calls for r in results)

    in_vals = [r.telemetry.input_tokens for r in results if r.telemetry.input_tokens is not None]
    out_vals = [r.telemetry.output_tokens for r in results if r.telemetry.output_tokens is not None]
    cost_vals = [
        r.telemetry.estimated_cost_usd
        for r in results
        if r.telemetry.estimated_cost_usd is not None
    ]

    savings_vals = [
        r.telemetry.token_savings_pct for r in results if r.telemetry.raw_html_tokens > 0
    ]
    avg_savings = round(sum(savings_vals) / len(savings_vals), 2) if savings_vals else 0.0
    total_duration = round(sum(r.telemetry.duration_s for r in results), 3)

    metadata = RunMetadata(
        generated_at=datetime.now(UTC).isoformat(),
        replay_mode=replay_mode,
        total_domains=len(results),
        succeeded=succeeded,
        partial=partial,
        failed=failed,
        total_llm_calls=total_llm_calls,
        total_llm_attempts=sum(r.telemetry.llm_attempts for r in results),
        total_llm_failures=sum(r.telemetry.llm_failures for r in results),
        total_llm_cache_hits=sum(r.telemetry.llm_cache_hits for r in results),
        total_search_attempts=sum(r.telemetry.search_attempts for r in results),
        usage_incomplete=any(r.telemetry.usage_incomplete for r in results),
        wall_time_s=wall_time_s,
        total_search_calls=total_search_calls,
        total_input_tokens=sum(in_vals) if in_vals else None,
        total_output_tokens=sum(out_vals) if out_vals else None,
        total_estimated_cost_usd=round(sum(cost_vals), 8) if cost_vals else None,
        avg_token_savings_pct=avg_savings,
        total_duration_s=total_duration,
    )
    return RunReport(run_metadata=metadata, results=results)
