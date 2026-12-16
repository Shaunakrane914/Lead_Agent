from __future__ import annotations

from datetime import datetime, timezone

from lead_enrichment.models import CompanyIntelligence, RunMetadata, RunReport


def build_run_report(
    results: list[CompanyIntelligence],
    replay_mode: str = "off",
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
        generated_at=datetime.now(timezone.utc).isoformat(),
        replay_mode=replay_mode,
        total_domains=len(results),
        succeeded=succeeded,
        partial=partial,
        failed=failed,
        total_llm_calls=total_llm_calls,
        total_search_calls=total_search_calls,
        total_input_tokens=sum(in_vals) if in_vals else None,
        total_output_tokens=sum(out_vals) if out_vals else None,
        total_estimated_cost_usd=round(sum(cost_vals), 8) if cost_vals else None,
        avg_token_savings_pct=avg_savings,
        total_duration_s=total_duration,
    )
    return RunReport(run_metadata=metadata, results=results)
