from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from lead_enrichment.cleaner import CleanedPage, clean_html, deduplicate_pages
from lead_enrichment.config import Settings, normalize_domain, sanitize_error_message
from lead_enrichment.crawler import PlaywrightCrawler
from lead_enrichment.discovery import (
    LinkCandidate,
    expand_frontier,
    extract_internal_candidates,
    select_initial_targets,
    select_targeted_next_pages,
)
from lead_enrichment.llm import ExtractedIntelDraft, LLMCallMetrics, LLMClient, TokenBudgetExceeded
from lead_enrichment.models import (
    CompanyIntelligence,
    DomainTelemetry,
    LeadershipMember,
    PipelineEvent,
)
from lead_enrichment.search import SearchEnricher, SearchSnippet, has_executive_leader
from lead_enrichment.telemetry import Usage, active_usage
from lead_enrichment.verifier import retain_grounded_fields, verify_and_score


class AgentState(TypedDict):
    domain: str
    normalized_url: str
    started_at: float
    home_succeeded: bool
    visited_urls: list[str]
    candidate_links: list[LinkCandidate]
    pages: list[CleanedPage]
    pages_attempted: int
    pages_succeeded: int
    pages_deduplicated: int
    raw_html_tokens: int
    cleaned_markdown_tokens: int
    draft: ExtractedIntelDraft | None
    search_leaders: list[LeadershipMember]
    search_snippets: list[SearchSnippet]
    llm_metrics: list[LLMCallMetrics]
    search_calls: int
    crawl_retries: int
    expansion_hops: int
    budget_exhausted: bool
    warnings: list[str]
    errors: list[str]
    result: CompanyIntelligence | None


def _search_is_available(settings: Settings, search: SearchEnricher) -> bool:
    if settings.max_search_calls <= 0:
        return False
    return bool(
        settings.tavily_api_key
        or settings.enable_search_fallback
        or search._tavily_caller is not None
        or search._ddg_caller is not None
    )


def _compute_missing_fields(
    draft: ExtractedIntelDraft | None, pages: list[CleanedPage]
) -> list[str]:
    if draft is None:
        return ["company_overview", "target_audience_icp", "contact_points", "leadership"]
    missing: list[str] = []
    if not (draft.company_overview and draft.company_overview.strip()):
        missing.append("company_overview")
    if not (draft.target_audience_icp and draft.target_audience_icp.strip()):
        missing.append("target_audience_icp")
    has_any_email = any(p.emails for p in pages)
    if not has_any_email:
        missing.append("contact_points")
    if not any(
        m.name.casefold() in (p.markdown + str(p.json_ld_objects)).casefold()
        for m in draft.leadership
        for p in pages
    ):
        missing.append("leadership")
    return missing


def _aggregate_telemetry(state: AgentState) -> DomainTelemetry:
    duration_s = round(max(0.0, time.perf_counter() - state["started_at"]), 3)
    raw_tok = state["raw_html_tokens"]
    clean_tok = state["cleaned_markdown_tokens"]
    savings_pct = round(100.0 * (1.0 - (clean_tok / raw_tok)), 2) if raw_tok > 0 else 0.0

    metrics_list = state["llm_metrics"]
    usage = active_usage.get() or Usage()
    attempts = usage.attempts
    in_vals = [a.input_tokens for a in attempts if a.input_tokens is not None]
    out_vals = [a.output_tokens for a in attempts if a.output_tokens is not None]
    cost_vals = [a.cost for a in attempts if a.cost is not None]
    llm_retries = sum(a.retry for a in attempts)
    providers = [m.provider for m in metrics_list]

    return DomainTelemetry(
        duration_s=duration_s,
        pages_attempted=state["pages_attempted"],
        pages_succeeded=state["pages_succeeded"],
        pages_deduplicated=state["pages_deduplicated"],
        raw_html_tokens=raw_tok,
        cleaned_markdown_tokens=clean_tok,
        token_savings_pct=max(0.0, savings_pct),
        llm_calls=sum(a.success for a in attempts),
        llm_attempts=len(attempts),
        llm_failures=sum(not a.success for a in attempts),
        llm_fallback_used=any(a.fallback for a in attempts),
        llm_cache_hits=usage.cache_hits,
        search_attempts=usage.search_attempts,
        estimated_prompt_tokens=sum(a.prompt_tokens for a in attempts),
        usage_incomplete=any(a.cost is None for a in attempts),
        llm_provider_used=providers[-1] if providers else None,
        input_tokens=sum(in_vals) if in_vals else None,
        output_tokens=sum(out_vals) if out_vals else None,
        estimated_cost_usd=round(sum(cost_vals), 8) if cost_vals else None,
        search_calls=state["search_calls"],
        retries=state["crawl_retries"] + llm_retries,
        budget_exhausted=state["budget_exhausted"],
        warnings=list(state["warnings"]),
    )


def _total_tokens_used() -> int:
    usage = active_usage.get()
    return usage.tokens if usage is not None else 0


def build_enrichment_graph(
    settings: Settings,
    crawler: PlaywrightCrawler,
    llm: LLMClient,
    search: SearchEnricher,
    on_event: Callable[[PipelineEvent], None] | None = None,
) -> Any:
    """Compile the conditional per-domain LangGraph enrichment state machine."""

    secrets = settings.active_secrets()

    def _emit(
        state: AgentState,
        node: str,
        summary: str,
        status: str = "info",
    ) -> None:
        if on_event is None:
            return
        elapsed = round(max(0.0, time.perf_counter() - state["started_at"]), 3)
        on_event(
            PipelineEvent(
                domain=state["domain"],
                node=node,
                summary=summary,
                status=status,  # type: ignore[arg-type]
                timestamp_s=elapsed,
            )
        )

    async def crawl_home(state: AgentState) -> dict[str, Any]:
        url = state["normalized_url"]
        _emit(state, "crawl_home", f"Retrieving homepage {url}")
        res = await crawler.fetch_page(state["domain"], url)
        attempted = 1
        retries = res.retries
        visited_urls = [url]

        # If bare apex domain fails with a network/TLS/timeout error, try https://www.<domain> once
        if (
            settings.max_pages_per_domain > 1
            and res.error_type in ("network", "timeout")
            and not state["domain"].startswith("www.")
        ):
            www_url = f"https://www.{state['domain']}"
            res_msg = f"Apex failed ({res.error_type}); retrying {www_url}"
            _emit(state, "crawl_home", res_msg, "partial")
            www_res = await crawler.fetch_page(state["domain"], www_url)
            attempted += 1
            retries += www_res.retries
            visited_urls.append(www_url)
            if www_res.error_type is None:
                res = www_res

        warnings = list(state["warnings"])
        errors = list(state["errors"])

        if res.error_type is not None:
            safe_err = sanitize_error_message(res.error_message or res.url, secrets)
            errors.append(f"Homepage {res.error_type}: {safe_err}")
            _emit(state, "crawl_home", f"Homepage {res.error_type}: {safe_err}", "failed")
            return {
                "home_succeeded": False,
                "visited_urls": visited_urls,
                "pages_attempted": attempted,
                "crawl_retries": retries,
                "errors": errors,
            }

        cleaned = clean_html(res.final_url or res.url, res.html)
        if cleaned.injection_flags:
            warnings.append(f"Sanitized injection indicators on {cleaned.url}")
        candidates = (
            extract_internal_candidates(res.final_url or res.url, res.html)
            if settings.max_crawl_depth
            and normalize_domain(res.final_url or res.url) == state["domain"]
            else []
        )
        if res.final_url:
            visited_urls.append(res.final_url)
        _emit(
            state,
            "dom_preprocess",
            (
                f"Cleaned homepage DOM ({cleaned.raw_html_tokens:,} -> "
                f"{cleaned.cleaned_tokens:,} est. tokens); discovered {len(candidates)} candidate links"
            ),
            "ok",
        )
        return {
            "home_succeeded": True,
            "visited_urls": visited_urls,
            "candidate_links": candidates,
            "pages": [cleaned],
            "pages_attempted": attempted,
            "pages_succeeded": 1,
            "raw_html_tokens": cleaned.raw_html_tokens,
            "cleaned_markdown_tokens": cleaned.cleaned_tokens,
            "crawl_retries": retries,
            "warnings": warnings,
        }

    def route_after_home(state: AgentState) -> str:
        if state["home_succeeded"]:
            return "plan_and_crawl_initial"
        if _search_is_available(settings, search):
            return "enrich_via_search"
        return "finalize_failed"

    async def plan_and_crawl_initial(state: AgentState) -> dict[str, Any]:
        remaining_pages = max(0, settings.max_pages_per_domain - state["pages_attempted"])
        # Reserve up to 2 subpages for initial discovery so targeted expansion has budget
        initial_limit = min(2, remaining_pages)
        targets = select_initial_targets(state["candidate_links"], max_links=initial_limit)
        if not targets:
            _emit(state, "plan_and_crawl_initial", "No initial subpages selected", "info")
            return {}

        _emit(
            state,
            "plan_and_crawl_initial",
            f"Crawling {len(targets)} initial discovered subpage(s)",
        )
        return await crawl_targets(state, targets)

    async def crawl_targets(state: AgentState, targets: list[str]) -> dict[str, Any]:
        fetched = await crawler.fetch_many(state["domain"], targets)
        candidates = state["candidate_links"]
        all_pages = list(state["pages"])
        visited = list(state["visited_urls"])
        warnings = list(state["warnings"])
        errors = list(state["errors"])
        raw_tok = state["raw_html_tokens"]
        succeeded = state["pages_succeeded"]
        retries = state["crawl_retries"]

        for res in fetched:
            visited.append(res.url)
            if res.final_url:
                visited.append(res.final_url)
            retries += res.retries
            if res.error_type is not None:
                safe_err = sanitize_error_message(res.error_message or res.error_type, secrets)
                errors.append(f"{res.url} -> {res.error_type}: {safe_err}")
                continue
            succeeded += 1
            candidates = expand_frontier(
                candidates,
                res.url,
                res.final_url or res.url,
                res.html,
                state["domain"],
                settings.max_crawl_depth,
            )
            cleaned = clean_html(res.final_url or res.url, res.html)
            raw_tok += cleaned.raw_html_tokens
            if cleaned.injection_flags:
                warnings.append(f"Sanitized injection indicators on {cleaned.url}")
            all_pages.append(cleaned)

        unique_pages, dropped = deduplicate_pages(all_pages)
        clean_tok = sum(p.cleaned_tokens for p in unique_pages)
        _emit(
            state,
            "dom_preprocess",
            f"Preprocessed {succeeded} page(s); kept {len(unique_pages)} unique ({dropped} deduplicated)",
            "ok",
        )
        return {
            "visited_urls": visited,
            "pages": unique_pages,
            "candidate_links": candidates,
            "pages_attempted": state["pages_attempted"] + len(fetched),
            "pages_succeeded": succeeded,
            "pages_deduplicated": state["pages_deduplicated"] + dropped,
            "raw_html_tokens": raw_tok,
            "cleaned_markdown_tokens": clean_tok,
            "crawl_retries": retries,
            "warnings": warnings,
            "errors": errors,
        }

    def grounded_leaders(state: AgentState) -> list[LeadershipMember]:
        # Route on evidence, never on an LLM's unverified role or proposed URL.
        if not state["draft"] or not state["draft"].leadership:
            return []
        provisional = verify_and_score(
            state["domain"],
            state["normalized_url"],
            state["pages"],
            state["draft"],
            [],
            [],
            DomainTelemetry(),
            [],
            state["home_succeeded"],
        )
        return [member for member in provisional.leadership if member.verified]

    def needs_profiles(leaders: list[LeadershipMember]) -> bool:
        return not has_executive_leader(leaders) or any(not m.linkedin_url for m in leaders)

    async def extract_intel(state: AgentState) -> dict[str, Any]:
        if _total_tokens_used() >= settings.max_tokens_per_domain:
            _emit(state, "extract_intel", "Token budget exhausted before LLM extraction", "partial")
            return {"budget_exhausted": True}

        errors = list(state["errors"])
        metrics_list = list(state["llm_metrics"])
        try:
            draft, metrics = await llm.extract_intelligence(state["domain"], state["pages"])
            draft = retain_grounded_fields(state["draft"], draft, state["pages"])
            metrics_list.append(metrics)
            exhausted = _total_tokens_used() >= settings.max_tokens_per_domain
            if not metrics.from_cache and (
                metrics.provider != "gemini" or metrics.model != settings.gemini_model
            ):
                _emit(
                    state,
                    "provider_fallback",
                    f"Using fallback LLM {metrics.provider}:{metrics.model} (retries: {metrics.retries})",
                    "partial",
                )
            _emit(
                state,
                "extract_intel",
                f"Structured extraction via {metrics.provider}:{metrics.model}"
                + (" [replay cache]" if metrics.from_cache else ""),
                "ok",
            )
            return {
                "draft": draft,
                "llm_metrics": metrics_list,
                "budget_exhausted": exhausted,
            }
        except Exception as exc:
            safe_exc = sanitize_error_message(exc, secrets)
            errors.append(f"LLM extraction failed: {safe_exc}")
            _emit(state, "extract_intel", f"LLM extraction failed: {safe_exc}", "failed")
            return {
                "errors": errors,
                "budget_exhausted": isinstance(exc, TokenBudgetExceeded)
                or _total_tokens_used() >= settings.max_tokens_per_domain,
            }

    def route_after_extract(state: AgentState) -> str:
        if state["budget_exhausted"]:
            return "verify_and_score"

        draft = state["draft"]
        missing = _compute_missing_fields(draft, state["pages"])
        remaining_pages = settings.max_pages_per_domain - state["pages_attempted"]

        if (
            missing
            and remaining_pages > 0
            and state["expansion_hops"] < settings.max_pages_per_domain
        ):
            next_urls = select_targeted_next_pages(
                state["candidate_links"],
                visited_urls=set(state["visited_urls"]),
                missing_fields=missing,
                max_links=min(2, remaining_pages),
            )
            if next_urls:
                return "select_next_pages_and_crawl"

        needs_search = needs_profiles(grounded_leaders(state))
        if (
            needs_search
            and _search_is_available(settings, search)
            and state["search_calls"] < settings.max_search_calls
        ):
            return "enrich_via_search"

        return "verify_and_score"

    async def select_next_pages_and_crawl(state: AgentState) -> dict[str, Any]:
        missing = _compute_missing_fields(state["draft"], state["pages"])
        remaining_pages = max(0, settings.max_pages_per_domain - state["pages_attempted"])
        next_urls = select_targeted_next_pages(
            state["candidate_links"],
            visited_urls=set(state["visited_urls"]),
            missing_fields=missing,
            max_links=min(2, remaining_pages),
        )
        if not next_urls:
            return {"expansion_hops": state["expansion_hops"] + 1}

        _emit(
            state,
            "select_next_pages_and_crawl",
            f"Targeted navigation for missing fields ({', '.join(missing)}): {len(next_urls)} page(s)",
        )
        updates = await crawl_targets(state, next_urls)
        updates["expansion_hops"] = state["expansion_hops"] + 1
        return updates

    async def enrich_via_search(state: AgentState) -> dict[str, Any]:
        remaining_calls = max(0, settings.max_search_calls - state["search_calls"])
        if remaining_calls <= 0:
            return {"budget_exhausted": True}

        draft = state["draft"]
        warnings = list(state["warnings"])
        metrics_list = list(state["llm_metrics"])

        if not state["home_succeeded"]:
            _emit(
                state,
                "enrich_via_search",
                "Homepage unavailable; running search recovery",
                "partial",
            )
            res = await search.enrich_blocked_domain(state["domain"], remaining_calls)
            warnings.extend(res.warnings)
            metrics_list.extend(res.llm_metrics)
            if any("fallback" in w.lower() for w in res.warnings):
                _emit(
                    state,
                    "provider_fallback",
                    "Search fell back to secondary search provider",
                    "partial",
                )
            if res.fallback_overview or res.fallback_icp or res.fallback_company_name:
                draft = ExtractedIntelDraft(
                    company_name=res.fallback_company_name,
                    company_overview=res.fallback_overview,
                    target_audience_icp=res.fallback_icp,
                    provenance=res.fallback_provenance,
                )
            _emit(
                state,
                "enrich_via_search",
                f"Search recovery completed ({res.search_calls} call(s), {len(res.leaders)} leader(s))",
                "ok" if res.leaders or res.fallback_overview else "partial",
            )
            return {
                "draft": draft,
                "search_leaders": res.leaders,
                "search_snippets": res.snippets,
                "search_calls": state["search_calls"] + res.search_calls,
                "llm_metrics": metrics_list,
                "warnings": warnings,
            }

        existing = grounded_leaders(state)
        company_name = draft.company_name if draft else None
        _emit(state, "enrich_via_search", "Searching external sources for founder/LinkedIn gaps")
        res = await search.enrich_leadership(
            state["domain"],
            company_name,
            existing,
            max_calls=remaining_calls,
        )
        warnings.extend(res.warnings)
        metrics_list.extend(res.llm_metrics)
        if any("fallback" in w.lower() for w in res.warnings):
            _emit(state, "provider_fallback", "Search fell back to DuckDuckGo", "partial")
        _emit(
            state,
            "enrich_via_search",
            f"Leadership search finished ({res.search_calls} call(s), {len(res.leaders)} total leader(s))",
            "ok",
        )
        return {
            "search_leaders": res.leaders,
            "search_snippets": res.snippets,
            "search_calls": state["search_calls"] + res.search_calls,
            "llm_metrics": metrics_list,
            "warnings": warnings,
        }

    def finalize_verified(state: AgentState) -> dict[str, Any]:
        budget_exhausted = (
            state["budget_exhausted"] or _total_tokens_used() >= settings.max_tokens_per_domain
        )
        draft = state["draft"]
        missing = _compute_missing_fields(draft, state["pages"])
        if missing and state["pages_attempted"] >= settings.max_pages_per_domain:
            unvisited_for_missing = select_targeted_next_pages(
                state["candidate_links"],
                visited_urls=set(state["visited_urls"]),
                missing_fields=missing,
                max_links=1,
            )
            if unvisited_for_missing:
                budget_exhausted = True

        effective_state: AgentState = {**state, "budget_exhausted": budget_exhausted}
        telemetry = _aggregate_telemetry(effective_state)
        intel = verify_and_score(
            domain=state["domain"],
            normalized_url=state["normalized_url"],
            pages=state["pages"],
            draft=draft,
            search_leaders=state["search_leaders"],
            search_snippets=state["search_snippets"],
            telemetry=telemetry,
            errors=list(state["errors"]),
            home_succeeded=state["home_succeeded"],
        )
        if (
            state["search_calls"] >= settings.max_search_calls
            and _search_is_available(settings, search)
            and needs_profiles([m for m in intel.leadership if m.verified])
        ):
            intel.telemetry.budget_exhausted = budget_exhausted = True
        verified_prov = sum(1 for p in intel.provenance if p.verified)
        _emit(
            state,
            "verify_and_score",
            f"Verified {verified_prov}/{len(intel.provenance)} provenance item(s); confidence {intel.confidence_score:.2f}",
            "ok"
            if intel.status == "success"
            else ("partial" if intel.status == "partial" else "failed"),
        )
        _emit(
            state,
            "complete",
            f"Finished with status '{intel.status}' (score {intel.confidence_score:.2f})",
            "ok"
            if intel.status == "success"
            else ("partial" if intel.status == "partial" else "failed"),
        )
        return {"budget_exhausted": budget_exhausted, "result": intel}

    graph = StateGraph(AgentState)
    graph.add_node("crawl_home", crawl_home)
    graph.add_node("plan_and_crawl_initial", plan_and_crawl_initial)
    graph.add_node("extract_intel", extract_intel)
    graph.add_node("select_next_pages_and_crawl", select_next_pages_and_crawl)
    graph.add_node("enrich_via_search", enrich_via_search)
    graph.add_node("verify_and_score", finalize_verified)
    graph.add_node("finalize_failed", finalize_verified)

    graph.set_entry_point("crawl_home")
    graph.add_conditional_edges(
        "crawl_home",
        route_after_home,
        {
            "plan_and_crawl_initial": "plan_and_crawl_initial",
            "enrich_via_search": "enrich_via_search",
            "finalize_failed": "finalize_failed",
        },
    )
    graph.add_edge("plan_and_crawl_initial", "extract_intel")
    graph.add_conditional_edges(
        "extract_intel",
        route_after_extract,
        {
            "select_next_pages_and_crawl": "select_next_pages_and_crawl",
            "enrich_via_search": "enrich_via_search",
            "verify_and_score": "verify_and_score",
        },
    )
    graph.add_edge("select_next_pages_and_crawl", "extract_intel")
    graph.add_edge("enrich_via_search", "verify_and_score")
    graph.add_edge("verify_and_score", END)
    graph.add_edge("finalize_failed", END)

    return graph.compile()


async def enrich_domain(
    domain: str,
    settings: Settings,
    crawler: PlaywrightCrawler,
    llm: LLMClient,
    search: SearchEnricher,
    on_event: Callable[[PipelineEvent], None] | None = None,
) -> CompanyIntelligence:
    """Run the LangGraph enrichment workflow for a single domain with hard timeout isolation."""
    token = active_usage.set(Usage())
    try:
        return await _run_domain(domain, settings, crawler, llm, search, on_event)
    finally:
        active_usage.reset(token)


async def _run_domain(
    domain: str,
    settings: Settings,
    crawler: PlaywrightCrawler,
    llm: LLMClient,
    search: SearchEnricher,
    on_event: Callable[[PipelineEvent], None] | None,
) -> CompanyIntelligence:
    norm_domain = normalize_domain(domain)
    normalized_url = f"https://{norm_domain}"
    started = time.perf_counter()
    secrets = settings.active_secrets()

    initial_state: AgentState = {
        "domain": norm_domain,
        "normalized_url": normalized_url,
        "started_at": started,
        "home_succeeded": False,
        "visited_urls": [],
        "candidate_links": [],
        "pages": [],
        "pages_attempted": 0,
        "pages_succeeded": 0,
        "pages_deduplicated": 0,
        "raw_html_tokens": 0,
        "cleaned_markdown_tokens": 0,
        "draft": None,
        "search_leaders": [],
        "search_snippets": [],
        "llm_metrics": [],
        "search_calls": 0,
        "crawl_retries": 0,
        "expansion_hops": 0,
        "budget_exhausted": False,
        "warnings": [],
        "errors": [],
        "result": None,
    }

    compiled = build_enrichment_graph(settings, crawler, llm, search, on_event=on_event)
    latest_state: AgentState = dict(initial_state)  # type: ignore[assignment]

    async def _run_stream() -> CompanyIntelligence | None:
        async for state_snapshot in compiled.astream(
            initial_state,
            config={"recursion_limit": 2 * settings.max_pages_per_domain + 8},
            stream_mode="values",
        ):
            latest_state.update(state_snapshot)
        return latest_state.get("result")

    try:
        result = await asyncio.wait_for(_run_stream(), timeout=settings.domain_timeout_s)
        if result is not None:
            return result
    except TimeoutError:
        timeout_state: AgentState = {
            **latest_state,
            "budget_exhausted": True,
            "warnings": [*latest_state["warnings"], "Domain execution timeout exceeded"],
            "errors": [
                *latest_state["errors"],
                f"Domain exceeded timeout of {settings.domain_timeout_s}s",
            ],
        }
        telemetry = _aggregate_telemetry(timeout_state)
        if on_event is not None:
            on_event(
                PipelineEvent(
                    domain=norm_domain,
                    node="complete",
                    summary=f"Timeout exceeded ({settings.domain_timeout_s}s); preserved partial state",
                    status="partial",
                    timestamp_s=round(time.perf_counter() - started, 3),
                )
            )
        return verify_and_score(
            domain=timeout_state["domain"],
            normalized_url=timeout_state["normalized_url"],
            pages=timeout_state["pages"],
            draft=timeout_state["draft"],
            search_leaders=timeout_state["search_leaders"],
            search_snippets=timeout_state["search_snippets"],
            telemetry=telemetry,
            errors=list(timeout_state["errors"]),
            home_succeeded=timeout_state["home_succeeded"],
        )
    except Exception as exc:
        duration_s = round(time.perf_counter() - started, 3)
        safe_exc = sanitize_error_message(exc, secrets)
        if on_event is not None:
            on_event(
                PipelineEvent(
                    domain=norm_domain,
                    node="complete",
                    summary=f"Unhandled error: {safe_exc}",
                    status="failed",
                    timestamp_s=duration_s,
                )
            )
        return CompanyIntelligence(
            domain=norm_domain,
            normalized_url=normalized_url,
            status="failed",
            telemetry=_aggregate_telemetry(latest_state),
            errors=[f"Unhandled domain pipeline error: {safe_exc}"],
        )

    duration_s = round(time.perf_counter() - started, 3)
    return CompanyIntelligence(
        domain=norm_domain,
        normalized_url=normalized_url,
        status="failed",
        telemetry=DomainTelemetry(duration_s=duration_s),
        errors=["Pipeline terminated without producing a result"],
    )
