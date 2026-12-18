from __future__ import annotations

import csv
import html
from pathlib import Path
from urllib.parse import urlparse

from lead_enrichment.models import CompanyIntelligence, RunReport


def _csv_safe(value: object) -> str:
    """Neutralize spreadsheet formula-injection prefixes in exported CSV text cells."""
    text = str(value if value is not None else "")
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


def _safe_http_url(url: str | None) -> str:
    """Restrict HTML report anchor hrefs to http/https schemes."""
    if not url:
        return "#"
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() in ("http", "https"):
        return url.strip()
    return "#"


def export_json(report: RunReport, path: Path) -> Path:
    """Write the complete RunReport to a formatted JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path


def export_csv(report: RunReport, path: Path) -> Path:
    """Write one flat row per domain to CSV for spreadsheet review."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "domain",
        "status",
        "company_name",
        "company_overview",
        "target_audience_icp",
        "contact_emails",
        "leadership_summary",
        "confidence_score",
        "completeness_score",
        "reliability_score",
        "total_tokens",
        "token_savings_pct",
        "estimated_cost_usd",
        "llm_attempts",
        "llm_calls",
        "llm_failures",
        "llm_cache_hits",
        "estimated_prompt_tokens",
        "usage_incomplete",
        "search_attempts",
        "search_calls",
        "duration_s",
        "errors",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in report.results:
            emails = " | ".join(c.email for c in item.contact_points)
            leaders = " | ".join(
                f"{m.name} ({m.role})"
                + ("" if m.verified else " [unverified]")
                + (f" [{m.linkedin_url}]" if m.linkedin_url else "")
                for m in item.leadership
            )
            in_tok = item.telemetry.input_tokens
            out_tok = item.telemetry.output_tokens
            total_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else ""
            writer.writerow(
                {
                    "domain": _csv_safe(item.domain),
                    "status": _csv_safe(item.status),
                    "company_name": _csv_safe(item.company_name or ""),
                    "company_overview": _csv_safe(item.company_overview or ""),
                    "target_audience_icp": _csv_safe(item.target_audience_icp or ""),
                    "contact_emails": _csv_safe(emails),
                    "leadership_summary": _csv_safe(leaders),
                    "confidence_score": item.confidence_score,
                    "completeness_score": item.confidence_breakdown.completeness_score,
                    "reliability_score": item.confidence_breakdown.reliability_score,
                    "total_tokens": total_tok,
                    "token_savings_pct": item.telemetry.token_savings_pct,
                    "estimated_cost_usd": (
                        f"{item.telemetry.estimated_cost_usd:.6f}"
                        if item.telemetry.estimated_cost_usd is not None
                        else ""
                    ),
                    "llm_attempts": item.telemetry.llm_attempts,
                    "llm_calls": item.telemetry.llm_calls,
                    "llm_failures": item.telemetry.llm_failures,
                    "llm_cache_hits": item.telemetry.llm_cache_hits,
                    "estimated_prompt_tokens": item.telemetry.estimated_prompt_tokens,
                    "usage_incomplete": item.telemetry.usage_incomplete,
                    "search_attempts": item.telemetry.search_attempts,
                    "search_calls": item.telemetry.search_calls,
                    "duration_s": item.telemetry.duration_s,
                    "errors": _csv_safe(" | ".join(item.errors)),
                }
            )
    return path


def _esc(value: object) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _render_domain_card(item: CompanyIntelligence) -> str:
    contacts_html = (
        "".join(
            f"<li><code>{_esc(c.email)}</code> ({_esc(c.label)}) — "
            f"<a href='{_esc(_safe_http_url(c.source_url))}'>source</a></li>"
            for c in item.contact_points
        )
        or "<li><em>None verified</em></li>"
    )

    leaders_html = (
        "".join(
            f"<li><strong>{_esc(m.name)}</strong> — {_esc(m.role)} "
            + (
                f"(<a href='{_esc(_safe_http_url(m.linkedin_url))}'>LinkedIn</a>, via {_esc(m.discovery_method)})"
                if m.linkedin_url
                else f"(no LinkedIn URL, via {_esc(m.discovery_method)})"
            )
            + ("" if m.verified else " [unverified]")
            + "</li>"
            for m in item.leadership
        )
        or "<li><em>None verified</em></li>"
    )

    prov_rows = (
        "".join(
            f"<tr><td>{_esc(p.field_name)}</td><td>{'Verified' if p.verified else 'Unverified'} "
            f"({_esc(p.verification_method)})</td><td>{_esc(p.supporting_excerpt[:180])}</td></tr>"
            for p in item.provenance
        )
        or "<tr><td colspan='3'><em>No provenance records</em></td></tr>"
    )

    t = item.telemetry
    cost_str = f"${t.estimated_cost_usd:.6f}" if t.estimated_cost_usd is not None else "N/A"
    tok_str = (
        f"{t.input_tokens} in / {t.output_tokens} out"
        if t.input_tokens is not None and t.output_tokens is not None
        else "N/A"
    )
    badge_class = f"badge-{item.status}"

    return f"""
    <section class="card">
      <div class="card-header">
        <div>
          <h2>{_esc(item.company_name or item.domain)} <span class="domain">({_esc(item.domain)})</span></h2>
        </div>
        <span class="badge {badge_class}">{_esc(item.status.upper())} | Score: {item.confidence_score:.2f}</span>
      </div>
      <p><strong>Overview:</strong> {_esc(item.company_overview or "Not available")}</p>
      <p><strong>Target ICP:</strong> {_esc(item.target_audience_icp or "Not available")}</p>
      <div class="grid-2">
        <div><h3>Contacts</h3><ul>{contacts_html}</ul></div>
        <div><h3>Leadership</h3><ul>{leaders_html}</ul></div>
      </div>
      <div class="metrics">
        <span>Completeness: <strong>{item.confidence_breakdown.completeness_score:.2f}</strong></span>
        <span>Reliability: <strong>{item.confidence_breakdown.reliability_score:.2f}</strong></span>
        <span>Pages: <strong>{t.pages_succeeded}/{t.pages_attempted}</strong> (dedup: {t.pages_deduplicated})</span>
        <span>DOM reduction (est.): <strong>{t.token_savings_pct:.1f}%</strong></span>
        <span>LLM Tokens: <strong>{_esc(tok_str)}</strong></span>
        <span>Est. Cost: <strong>{_esc(cost_str)}</strong></span>
        <span>Search Calls: <strong>{t.search_calls}</strong></span>
        <span>LLM attempts / failures / cache hits: <strong>{t.llm_attempts} / {t.llm_failures} / {t.llm_cache_hits}</strong></span>
        <span>Prompt tokens (est.): <strong>{t.estimated_prompt_tokens}</strong></span>
        <span>Usage: <strong>{"Incomplete" if t.usage_incomplete else "Replay" if t.llm_cache_hits else "Reported" if t.llm_calls else "N/A"}</strong></span>
        <span>Latency: <strong>{t.duration_s:.2f}s</strong></span>
      </div>
      <details>
        <summary>Provenance &amp; Warnings ({len(item.provenance)} evidence items, {len(item.errors)} errors)</summary>
        <table>
          <thead><tr><th>Field</th><th>Status</th><th>Supporting Excerpt</th></tr></thead>
          <tbody>{prov_rows}</tbody>
        </table>
      </details>
    </section>
    """


def export_html_report(report: RunReport, path: Path) -> Path:
    """Write a self-contained XSS-safe HTML execution report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = report.run_metadata
    total_cost = (
        f"${meta.total_estimated_cost_usd:.6f}"
        if meta.total_estimated_cost_usd is not None
        else "N/A"
    )
    cards = "\n".join(_render_domain_card(item) for item in report.results)

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Lead Enrichment Execution Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2rem auto; max-width: 1080px; padding: 0 1rem; background: #0f172a; color: #e2e8f0; }}
    h1, h2, h3 {{ color: #f8fafc; margin-top: 0; }}
    a {{ color: #38bdf8; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 1rem; margin: 1.5rem 0; }}
    .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 1rem; }}
    .kpi .label {{ font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; }}
    .kpi .val {{ font-size: 1.4rem; font-weight: 700; margin-top: 0.25rem; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 1.25rem; margin-bottom: 1.25rem; }}
    .card-header {{ display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; margin-bottom: 0.75rem; }}
    .domain {{ font-size: 0.95rem; color: #94a3b8; font-weight: 400; }}
    .badge {{ padding: 0.3rem 0.7rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600; }}
    .badge-success {{ background: #064e3b; color: #6ee7b7; }}
    .badge-partial {{ background: #78350f; color: #fcd34d; }}
    .badge-failed {{ background: #7f1d1d; color: #fca5a5; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; }}
    .metrics {{ display: flex; flex-wrap: wrap; gap: 1rem; padding: 0.75rem; background: #0f172a; border-radius: 8px; font-size: 0.85rem; margin: 0.75rem 0; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.5rem; font-size: 0.85rem; }}
    th, td {{ border: 1px solid #334155; padding: 0.45rem 0.6rem; text-align: left; }}
    th {{ background: #0f172a; }}
  </style>
</head>
<body>
  <h1>Autonomous Lead Enrichment — Execution Report</h1>
  <p>Generated: {_esc(meta.generated_at)} | Replay mode: <code>{_esc(meta.replay_mode)}</code></p>
  <div class="kpis">
    <div class="kpi"><div class="label">Domains</div><div class="val">{meta.total_domains} ({meta.succeeded} ok / {meta.partial} partial / {meta.failed} fail)</div></div>
    <div class="kpi"><div class="label">Avg DOM reduction (est.)</div><div class="val">{meta.avg_token_savings_pct:.1f}%</div></div>
    <div class="kpi"><div class="label">LLM / Search attempts</div><div class="val">{meta.total_llm_attempts} / {meta.total_search_attempts}</div></div>
    <div class="kpi"><div class="label">Total Est. Cost</div><div class="val">{_esc(total_cost)}</div></div>
  </div>
  {cards}
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")
    return path
