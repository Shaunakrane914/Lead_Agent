from __future__ import annotations

import html
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Ensure fresh-clone / Streamlit Community Cloud launches work without `pip install -e .`
_REPO_ROOT = Path(__file__).resolve().parent
for _path_candidate in (_REPO_ROOT, _REPO_ROOT / "src"):
    _path_str = str(_path_candidate)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from eval.benchmark import evaluate_results, load_ground_truth  # noqa: E402
from lead_enrichment.config import Settings  # noqa: E402
from lead_enrichment.frontend_helpers import (  # noqa: E402
    GROUND_TRUTH_PATH,
    FrontendRunBundle,
    check_live_rate_limit,
    default_demo_domains,
    execute_enrichment_session,
    parse_combined_inputs,
    summarize_field_verification,
    verify_live_access_token,
)
from lead_enrichment.models import CompanyIntelligence, PipelineEvent  # noqa: E402

st.set_page_config(
    page_title="Lead Intelligence Engine",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="auto",
)

# Restrained B2B intelligence styling: neutral slate borders, compact spacing, crisp typography.
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 3.2rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
      }
      .app-header {
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.75rem;
        margin-bottom: 1rem;
      }
      .app-title {
        font-size: 1.45rem;
        font-weight: 600;
        color: #0F172A;
        margin: 0;
        letter-spacing: -0.01em;
      }
      .app-subtitle {
        font-size: 0.88rem;
        color: #475569;
        margin-top: 0.2rem;
      }
      .pill {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid transparent;
        letter-spacing: 0.02em;
      }
      .pill-demo {
        background: #EFF6FF;
        color: #1E40AF;
        border-color: #BFDBFE;
      }
      .pill-live {
        background: #FEF3C7;
        color: #92400E;
        border-color: #FDE68A;
      }
      .pill-success {
        background: #ECFDF5;
        color: #065F46;
        border-color: #A7F3D0;
      }
      .pill-partial {
        background: #FFFBEB;
        color: #92400E;
        border-color: #FDE68A;
      }
      .pill-failed {
        background: #FEF2F2;
        color: #991B1B;
        border-color: #FECACA;
      }
      .section-panel {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
      }
      .field-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #64748B;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
      }
      .excerpt-box {
        background: #F8FAFC;
        border-left: 3px solid #94A3B8;
        padding: 0.55rem 0.8rem;
        font-size: 0.86rem;
        color: #1E293B;
        white-space: pre-wrap;
        word-break: break-word;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    if "domain_text" not in st.session_state:
        st.session_state["domain_text"] = "\n".join(default_demo_domains())
    if "live_unlocked" not in st.session_state:
        st.session_state["live_unlocked"] = False
    if "last_live_run_ts" not in st.session_state:
        st.session_state["last_live_run_ts"] = None
    if "live_runs_count" not in st.session_state:
        st.session_state["live_runs_count"] = 0
    if "run_bundle" not in st.session_state:
        st.session_state["run_bundle"] = None


def _status_pill(status: str) -> str:
    safe_status = status.lower()
    css_cls = {
        "success": "pill-success",
        "partial": "pill-partial",
        "failed": "pill-failed",
    }.get(safe_status, "pill-demo")
    return f'<span class="pill {css_cls}">{safe_status.upper()}</span>'


def _render_sidebar(server_settings: Settings) -> dict[str, Any]:
    with st.sidebar:
        st.subheader("Execution Configuration")
        mode_choice = st.radio(
            "Execution Mode",
            options=["Public Demo Mode (Offline Replay)", "Live Mode (Restricted)"],
            index=0,
            help="Public Demo Mode replays committed offline fixtures with zero API keys. Live Mode requires access authentication.",
        )
        wants_live = mode_choice.startswith("Live Mode")

        live_authorized = False
        if wants_live:
            if not (server_settings.app_live_access_key or "").strip():
                st.warning(
                    "Live Mode is disabled on this deployment (`APP_LIVE_ACCESS_KEY` is not set). "
                    "Switch to Public Demo Mode to run the full pipeline offline."
                )
            else:
                access_key_input = st.text_input(
                    "Live Access Passphrase",
                    type="password",
                    help="Required to unlock live Playwright crawling and LLM API calls.",
                )
                if access_key_input:
                    ok, msg = verify_live_access_token(access_key_input, server_settings)
                    st.session_state["live_unlocked"] = ok
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)
                elif st.session_state.get("live_unlocked"):
                    st.session_state["live_unlocked"] = bool(
                        server_settings.gemini_api_key or server_settings.groq_api_key
                    )
                live_authorized = bool(st.session_state.get("live_unlocked"))
                st.caption(
                    f"Limits: max {server_settings.app_max_domains_per_run} domains/run, "
                    f"{int(server_settings.app_rate_limit_cooldown_s)}s cooldown, max 5 live runs/session."
                )
        else:
            st.info(
                "Offline Replay executes the genuine LangGraph graph against committed HTML, LLM, and search fixtures (`postman.com`, `supabase.com`, `vapi.ai`)."
            )

        st.divider()
        st.subheader("Execution Budgets")
        max_pages = st.slider(
            "Max pages per domain",
            min_value=1,
            max_value=min(8, server_settings.max_pages_per_domain + 2),
            value=min(6, server_settings.max_pages_per_domain),
        )
        max_search = st.slider(
            "Max search calls per domain",
            min_value=0,
            max_value=min(6, max(4, server_settings.max_search_calls)),
            value=min(4, server_settings.max_search_calls),
        )
        max_concurrency = st.slider(
            "Max concurrent domains",
            min_value=1,
            max_value=min(3, server_settings.max_concurrency),
            value=min(3, server_settings.max_concurrency),
        )
        domain_timeout = st.slider(
            "Per-domain timeout (s)",
            min_value=15,
            max_value=120,
            value=int(min(120, server_settings.domain_timeout_s)),
            step=5,
        )
        enable_search_fallback = st.checkbox(
            "Enable DuckDuckGo search fallback",
            value=server_settings.enable_search_fallback,
        )

    return {
        "wants_live": wants_live,
        "live_authorized": live_authorized,
        "max_pages": max_pages,
        "max_search": max_search,
        "max_concurrency": max_concurrency,
        "domain_timeout": float(domain_timeout),
        "enable_search_fallback": enable_search_fallback,
    }


def _render_domain_input_section(wants_live: bool, server_settings: Settings) -> tuple[list[str], bool]:
    st.subheader("1. Target Domains")

    preset_cols = st.columns([2.2, 1.1, 1.1, 1.1, 1.0])
    if preset_cols[0].button("Load Mandatory 3", width="stretch"):
        st.session_state["domain_text"] = "\n".join(default_demo_domains())
    if preset_cols[1].button("postman.com", width="stretch"):
        st.session_state["domain_text"] = "postman.com"
    if preset_cols[2].button("supabase.com", width="stretch"):
        st.session_state["domain_text"] = "supabase.com"
    if preset_cols[3].button("vapi.ai", width="stretch"):
        st.session_state["domain_text"] = "vapi.ai"
    if preset_cols[4].button("Clear", width="stretch"):
        st.session_state["domain_text"] = ""

    in_col, up_col = st.columns([2.0, 1.0])
    with in_col:
        domain_text = st.text_area(
            "Single or bulk domains (one per line or comma-separated)",
            key="domain_text",
            height=110,
            placeholder="postman.com\nsupabase.com\nvapi.ai",
        )
    with up_col:
        uploaded = st.file_uploader(
            "Upload CSV or TXT domain list",
            type=["csv", "txt"],
            help="CSV with a 'domain'/'url' column or single column, or plain TXT list.",
        )

    parsed = parse_combined_inputs(
        text_input=domain_text,
        uploaded_filename=uploaded.name if uploaded is not None else None,
        uploaded_bytes=uploaded.getvalue() if uploaded is not None else None,
    )

    for warn in parsed.parse_warnings:
        st.warning(warn)

    val_cols = st.columns(4)
    val_cols[0].metric("Valid Domains", len(parsed.valid_domains))
    val_cols[1].metric("Duplicates Removed", len(parsed.duplicates))
    val_cols[2].metric("Invalid Syntax", len(parsed.invalid_entries))
    val_cols[3].metric("Blocked (SSRF)", len(parsed.blocked_entries))

    if parsed.duplicates:
        st.caption(f"Deduplicated: {', '.join(parsed.duplicates[:10])}")
    if parsed.invalid_entries:
        st.warning(f"Ignored invalid entries: {', '.join(parsed.invalid_entries[:8])}")
    if parsed.blocked_entries:
        st.error(f"Blocked unsafe/private network targets: {', '.join(parsed.blocked_entries[:8])}")

    if not wants_live and parsed.valid_domains:
        unsupported = [d for d in parsed.valid_domains if d not in set(default_demo_domains())]
        if unsupported:
            st.info(
                "Note: Public Demo Mode only has committed offline fixtures for "
                "`postman.com`, `supabase.com`, and `vapi.ai`. "
                f"Domains without replay fixtures ({', '.join(unsupported)}) will report clean cache-miss failures."
            )

    domain_cap = server_settings.app_max_domains_per_run if wants_live else 12
    over_cap = len(parsed.valid_domains) > domain_cap
    if over_cap:
        st.error(
            f"Requested {len(parsed.valid_domains)} domains exceeds safe limit of {domain_cap} "
            f"for {'Live Mode' if wants_live else 'Demo Mode'}."
        )

    return parsed.valid_domains, not over_cap


def _render_company_workspace(item: CompanyIntelligence, is_demo: bool) -> None:
    mode_tag = "Replayed Fixture Result" if is_demo else "Live Extracted Result"
    safe_name = html.escape(item.company_name or item.domain)
    safe_domain = html.escape(item.domain)
    st.markdown(
        f"""
        <div class="section-panel">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
            <div>
              <strong style="font-size:1.15rem;color:#0F172A;">{safe_name}</strong>
              <span style="color:#64748B;margin-left:0.4rem;">{safe_domain}</span>
            </div>
            <div>
              <span class="pill {'pill-demo' if is_demo else 'pill-live'}">{mode_tag}</span>
              {_status_pill(item.status)}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    score_cols = st.columns(4)
    score_cols[0].metric("Completeness", f"{item.confidence_breakdown.completeness_score:.2f}")
    score_cols[1].metric("Evidence Reliability", f"{item.confidence_breakdown.reliability_score:.2f}")
    score_cols[2].metric(
        "Overall Confidence",
        f"{item.confidence_score:.2f}",
        help="Deterministic formula: 0.55 * completeness + 0.45 * reliability",
    )
    score_cols[3].metric(
        "Pages Crawled",
        f"{item.telemetry.pages_succeeded}/{item.telemetry.pages_attempted}",
    )

    ov_col, icp_col = st.columns(2)
    with ov_col:
        st.markdown('<div class="field-label">Company Overview</div>', unsafe_allow_html=True)
        st.write(item.company_overview or "Not available")
    with icp_col:
        st.markdown('<div class="field-label">Target Audience / ICP</div>', unsafe_allow_html=True)
        st.write(item.target_audience_icp or "Not available")

    c_col, l_col = st.columns(2)
    with c_col:
        st.markdown('<div class="field-label">Public Contacts</div>', unsafe_allow_html=True)
        if item.contact_points:
            contact_df = pd.DataFrame(
                [
                    {
                        "Email": c.email,
                        "Type": c.label,
                        "Verified": "Yes" if c.verified else "No",
                        "Source URL": c.source_url,
                    }
                    for c in item.contact_points
                ]
            )
            st.dataframe(contact_df, width="stretch", hide_index=True)
        else:
            st.caption("No verified public contact emails found.")

    with l_col:
        st.markdown('<div class="field-label">Leadership & Founders</div>', unsafe_allow_html=True)
        if item.leadership:
            leader_df = pd.DataFrame(
                [
                    {
                        "Name": m.name,
                        "Role": m.role,
                        "LinkedIn": m.linkedin_url or "—",
                        "Discovery": m.discovery_method,
                        "Verified": "Yes" if m.verified else "Unverified",
                    }
                    for m in item.leadership
                ]
            )
            st.dataframe(
                leader_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "LinkedIn": st.column_config.LinkColumn("LinkedIn"),
                },
            )
        else:
            st.caption("No leadership records extracted.")

    verified_fields, unverified_fields, missing_fields = summarize_field_verification(item)
    vf1, vf2, vf3 = st.columns(3)
    with vf1:
        st.markdown('<div class="field-label">Verified Fields</div>', unsafe_allow_html=True)
        st.write(", ".join(verified_fields) if verified_fields else "None")
    with vf2:
        st.markdown('<div class="field-label">Unverified Fields</div>', unsafe_allow_html=True)
        st.write(", ".join(unverified_fields) if unverified_fields else "None")
    with vf3:
        st.markdown('<div class="field-label">Missing Fields</div>', unsafe_allow_html=True)
        st.write(", ".join(missing_fields) if missing_fields else "None")

    if item.telemetry.warnings or item.errors:
        with st.expander(
            f"Warnings & Sanitized Errors ({len(item.telemetry.warnings)} warnings, {len(item.errors)} errors)"
        ):
            for w in item.telemetry.warnings:
                st.warning(w)
            for err in item.errors:
                st.error(err)

    st.markdown('<div class="field-label">Source Provenance Inspector</div>', unsafe_allow_html=True)
    if item.provenance:
        prov_labels = [
            f"[{p.field_name}] {p.value_summary[:55]} — {'Verified' if p.verified else 'Unverified'}"
            for p in item.provenance
        ]
        selected_idx = st.selectbox(
            "Inspect supporting evidence for claim",
            options=list(range(len(item.provenance))),
            format_func=lambda idx: prov_labels[idx],
            key=f"prov_sel_{item.domain}",
        )
        chosen = item.provenance[selected_idx]
        p_meta1, p_meta2, p_meta3 = st.columns([1.2, 1.4, 2.4])
        p_meta1.write(f"**Verified:** {'Yes' if chosen.verified else 'No'}")
        p_meta2.write(f"**Method:** `{chosen.verification_method}`")
        p_meta3.write(f"**Source:** {chosen.source_url}")
        safe_excerpt = html.escape(chosen.supporting_excerpt or "No supporting excerpt captured.")
        st.markdown(
            f'<div class="excerpt-box">{safe_excerpt}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("No provenance items recorded for this domain.")

    if item.discovered_urls:
        with st.expander(f"Crawled Pages ({len(item.discovered_urls)})"):
            for url in item.discovered_urls:
                st.write(f"- {url}")


def _render_engineering_analytics(bundle: FrontendRunBundle) -> None:
    report = bundle.report
    meta = report.run_metadata
    is_demo = bundle.mode == "demo_replay"

    if is_demo:
        st.info(
            "Offline fixtures exercise the pipeline without billable requests. "
            "Cache hits are recorded separately. Live token counts and costs are unavailable."
        )
    else:
        st.info(
            "DOM reduction compares estimated HTML and Markdown sizes. Estimated prompt tokens "
            "include instructions, metadata and repeated attempts. Provider usage and estimated "
            "cost cover reported responses only and exclude search fees."
        )
        if meta.usage_incomplete:
            st.warning("Some provider attempts lack usage or pricing. Totals are incomplete.")

    total_n = max(1, meta.total_domains)
    kpi = st.columns(6)
    kpi[0].metric("Success Rate", f"{(meta.succeeded / total_n) * 100:.0f}%")
    kpi[1].metric("Partial Rate", f"{(meta.partial / total_n) * 100:.0f}%")
    kpi[2].metric("Failure Rate", f"{(meta.failed / total_n) * 100:.0f}%")
    kpi[3].metric("Avg Est. DOM Savings", f"{meta.avg_token_savings_pct:.1f}%")
    kpi[4].metric(
        "Reported LLM Tokens",
        f"{(meta.total_input_tokens or 0) + (meta.total_output_tokens or 0):,}"
        if meta.total_input_tokens is not None and meta.total_output_tokens is not None
        else "N/A",
    )
    kpi[5].metric(
        "Est. LLM Cost",
        f"${meta.total_estimated_cost_usd:.5f}"
        if meta.total_estimated_cost_usd is not None
        else "N/A",
    )

    rows = []
    for item in report.results:
        t = item.telemetry
        rows.append(
            {
                "Domain": item.domain,
                "Status": item.status,
                "Duration (s)": t.duration_s,
                "Pages (OK / Att.)": f"{t.pages_succeeded}/{t.pages_attempted}",
                "Dedup": t.pages_deduplicated,
                "Raw DOM Tokens (est.)": t.raw_html_tokens,
                "Clean MD Tokens (est.)": t.cleaned_markdown_tokens,
                "DOM reduction % (est.)": t.token_savings_pct,
                "Provider": t.llm_provider_used or "None",
                "LLM attempts": t.llm_attempts,
                "LLM successful": t.llm_calls,
                "LLM failures": t.llm_failures,
                "LLM cache hits": t.llm_cache_hits,
                "Search attempts": t.search_attempts,
                "Prompt tokens (est.)": t.estimated_prompt_tokens,
                "Input Tokens": t.input_tokens if t.input_tokens is not None else "N/A",
                "Output Tokens": t.output_tokens if t.output_tokens is not None else "N/A",
                "Est. Cost (USD)": (
                    f"${t.estimated_cost_usd:.6f}" if t.estimated_cost_usd is not None else "N/A"
                ),
                "Search queries": t.search_calls,
                "Retries": t.retries,
                "Budget Exhausted": "Yes" if t.budget_exhausted else "No",
            }
        )
    telemetry_df = pd.DataFrame(rows)
    st.dataframe(telemetry_df, width="stretch", hide_index=True)

    chart_df = pd.DataFrame(
        [
            {
                "Domain": r.domain,
                "DOM reduction % (est.)": r.telemetry.token_savings_pct,
                "Duration (s)": r.telemetry.duration_s,
            }
            for r in report.results
        ]
    )
    if not chart_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Estimated DOM Token Reduction (%)")
            savings_chart = (
                alt.Chart(chart_df)
                .mark_bar(color="#0F4C81", cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    x=alt.X("DOM reduction % (est.):Q", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Domain:N", sort="-x"),
                    tooltip=["Domain", "DOM reduction % (est.)"],
                )
                .properties(height=max(140, 42 * len(chart_df)))
            )
            st.altair_chart(savings_chart, width="stretch")
        with c2:
            st.caption("Per-Domain Pipeline Duration (s)")
            dur_chart = (
                alt.Chart(chart_df)
                .mark_bar(color="#334155", cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    x=alt.X("Duration (s):Q"),
                    y=alt.Y("Domain:N", sort="-x"),
                    tooltip=["Domain", "Duration (s)"],
                )
                .properties(height=max(140, 42 * len(chart_df)))
            )
            st.altair_chart(dur_chart, width="stretch")


def _render_exports_and_eval(bundle: FrontendRunBundle) -> None:
    st.subheader("Export Session Deliverables")
    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button(
        "Download output.json",
        data=bundle.json_bytes,
        file_name="output.json",
        mime="application/json",
        width="stretch",
    )
    dl2.download_button(
        "Download output.csv",
        data=bundle.csv_bytes,
        file_name="output.csv",
        mime="text/csv",
        width="stretch",
    )
    dl3.download_button(
        "Download report.html",
        data=bundle.html_bytes,
        file_name="report.html",
        mime="text/html",
        width="stretch",
    )

    st.divider()
    st.subheader("Weighted Benchmark Evaluation")
    st.warning(
        "**Methodology Disclaimer:** The Weighted Benchmark Score evaluates supported ground-truth domains "
        "using deterministic heuristics (overview/ICP keyword recall, leader precision & recall, verified "
        "provenance ratio, LinkedIn slug/identity validity, and official email domain checks). It is **NOT** "
        "equivalent to independently verified human factual accuracy and cannot detect nuanced factual errors "
        "outside benchmark fixtures."
    )

    if not GROUND_TRUTH_PATH.exists():
        st.info("`eval/ground_truth.json` not found in workspace.")
        return

    gt = load_ground_truth(GROUND_TRUTH_PATH)
    summary = evaluate_results(
        bundle.report.results,
        gt,
        requested_domains=bundle.requested_domains,
    )
    if summary.evaluated_domains == 0:
        st.caption(
            "None of the current domains exist in `eval/ground_truth.json` "
            f"(supported domains: {', '.join(gt.keys())})."
        )
        return

    b_cols = st.columns(5)
    b_cols[0].metric("Weighted Benchmark", f"{summary.weighted_benchmark_score * 100:.2f}%")
    b_cols[1].metric("Leadership Recall", f"{summary.avg_leadership_recall * 100:.1f}%")
    b_cols[2].metric("Leadership Precision", f"{summary.avg_leadership_precision * 100:.1f}%")
    b_cols[3].metric("LinkedIn Validity", f"{summary.avg_linkedin_validity * 100:.1f}%")
    b_cols[4].metric("Unique Completion", f"{summary.input_to_output_completion_rate * 100:.1f}%")

    eval_rows = [
        {
            "Domain": d.domain,
            "Status": d.status,
            "Benchmark Score": f"{d.domain_benchmark_score:.4f}",
            "Overview Kw": f"{d.overview_keyword_score:.2f}",
            "ICP Kw": f"{d.icp_keyword_score:.2f}",
            "Lead Recall": f"{d.leadership_recall:.2f}",
            "Lead Precision": f"{d.leadership_precision:.2f}",
            "LinkedIn Validity": f"{d.linkedin_validity_rate:.2f}",
            "Contact Validity": f"{d.contact_domain_validity:.2f}",
            "Provenance Validity": f"{d.provenance_validity_rate:.2f}",
        }
        for d in summary.domain_results
    ]
    st.dataframe(pd.DataFrame(eval_rows), width="stretch", hide_index=True)


def main() -> None:
    _init_session_state()
    server_settings = Settings()

    st.markdown(
        """
        <div class="app-header">
          <div class="app-title">Autonomous Lead Enrichment Engine</div>
          <div class="app-subtitle">
            LangGraph Conditional Orchestrator &middot; Playwright DOM Cleaner &middot; Provenance &amp; Deterministic Confidence
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cfg = _render_sidebar(server_settings)
    valid_domains, within_cap = _render_domain_input_section(cfg["wants_live"], server_settings)

    can_run_mode = (not cfg["wants_live"]) or cfg["live_authorized"]
    run_label = (
        "Run Live Enrichment" if cfg["wants_live"] else "Run Public Demo (Offline Replay)"
    )
    run_disabled = (not valid_domains) or (not within_cap) or (not can_run_mode)

    if st.button(run_label, type="primary", disabled=run_disabled):
        if cfg["wants_live"]:
            allowed, rl_msg = check_live_rate_limit(
                last_live_ts=st.session_state.get("last_live_run_ts"),
                live_runs_in_session=int(st.session_state.get("live_runs_count", 0)),
                now_ts=time.monotonic(),
                cooldown_s=server_settings.app_rate_limit_cooldown_s,
            )
            if not allowed:
                st.error(rl_msg or "Rate limit exceeded.")
                st.stop()

        status_label = (
            "Executing live Playwright + LangGraph pipeline..."
            if cfg["wants_live"]
            else "Executing LangGraph pipeline on offline replay fixtures..."
        )
        script_tid = threading.get_ident()
        live_lines: list[str] = []

        with st.status(status_label, expanded=True) as status_box:
            event_placeholder = st.empty()

            def _on_event(evt: PipelineEvent) -> None:
                line = f"`[{evt.timestamp_s:5.2f}s]` **{evt.domain}** &middot; `{evt.node}` — {evt.summary}"
                live_lines.append(line)
                if threading.get_ident() == script_tid:
                    event_placeholder.markdown("  \n".join(live_lines[-14:]))

            bundle = execute_enrichment_session(
                domains=valid_domains,
                live_mode=cfg["wants_live"],
                max_pages_per_domain=cfg["max_pages"],
                max_search_calls=cfg["max_search"],
                max_concurrency=cfg["max_concurrency"],
                domain_timeout_s=cfg["domain_timeout"],
                enable_search_fallback=cfg["enable_search_fallback"],
                base_settings=server_settings,
                on_event=_on_event,
            )
            st.session_state["run_bundle"] = bundle
            if cfg["wants_live"]:
                st.session_state["last_live_run_ts"] = time.monotonic()
                st.session_state["live_runs_count"] = int(
                    st.session_state.get("live_runs_count", 0)
                ) + 1
            meta = bundle.report.run_metadata
            status_box.update(
                label=(
                    f"Completed {meta.total_domains} domain(s): "
                    f"{meta.succeeded} succeeded, {meta.partial} partial, {meta.failed} failed"
                ),
                state="complete" if meta.failed == 0 else "error",
                expanded=False,
            )

    bundle: FrontendRunBundle | None = st.session_state.get("run_bundle")
    if bundle is None:
        st.caption(
            "Select targets above and click **Run Public Demo (Offline Replay)** to inspect real "
            "LangGraph orchestration, verified provenance excerpts, confidence calibration, and telemetry."
        )
        return

    tab_intel, tab_monitor, tab_analytics, tab_export = st.tabs(
        [
            "Company Intelligence",
            "Pipeline Execution Trace",
            "Engineering Analytics",
            "Exports & Evaluation",
        ]
    )

    with tab_intel:
        if not bundle.report.results:
            st.warning("No results produced.")
        else:
            selected_domain = st.selectbox(
                "Select enriched company",
                options=[r.domain for r in bundle.report.results],
                format_func=lambda d: next(
                    (
                        f"{r.company_name or r.domain} ({r.domain}) — {r.status.upper()} | {r.confidence_score:.2f}"
                        for r in bundle.report.results
                        if r.domain == d
                    ),
                    d,
                ),
            )
            chosen_item = next(
                r for r in bundle.report.results if r.domain == selected_domain
            )
            _render_company_workspace(chosen_item, is_demo=(bundle.mode == "demo_replay"))

    with tab_monitor:
        st.caption("Chronological LangGraph state transitions emitted by the real execution graph.")
        if bundle.events:
            trace_df = pd.DataFrame(
                [
                    {
                        "Time (s)": e.timestamp_s,
                        "Domain": e.domain,
                        "Node": e.node,
                        "Outcome": e.status,
                        "Event": e.summary,
                    }
                    for e in bundle.events
                ]
            )
            st.dataframe(trace_df, width="stretch", hide_index=True)
        else:
            st.caption("No node transition events captured.")

    with tab_analytics:
        _render_engineering_analytics(bundle)

    with tab_export:
        _render_exports_and_eval(bundle)


if __name__ == "__main__":
    main()
