from __future__ import annotations

import asyncio
import concurrent.futures
import csv
import hmac
import io
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lead_enrichment.cli import DEFAULT_DOMAINS, run_batch
from lead_enrichment.config import (
    ReplayMode,
    Settings,
    is_safe_public_hostname,
    normalize_domain,
    sanitize_error_message,
)
from lead_enrichment.models import CompanyIntelligence, PipelineEvent, RunReport

FIXTURE_REPLAY_DIR = Path("tests/fixtures/replay")
GROUND_TRUTH_PATH = Path("eval/ground_truth.json")


@dataclass(frozen=True)
class DomainParseSummary:
    """Validated domain parsing outcome highlighting duplicates, invalid rows, and unsafe targets."""

    valid_domains: list[str]
    duplicates: list[str]
    invalid_entries: list[str]
    blocked_entries: list[str]
    parse_warnings: list[str]


@dataclass
class FrontendRunBundle:
    """In-memory session-isolated outputs produced by a single frontend execution."""

    run_id: str
    mode: str
    requested_domains: list[str]
    report: RunReport
    events: list[PipelineEvent]
    json_bytes: bytes
    csv_bytes: bytes
    html_bytes: bytes


def _is_plausible_domain_token(host: str) -> bool:
    if not host or len(host) > 253:
        return False
    # Allow public IP literals or standard dot-separated hostnames with alphanumeric labels.
    if "." not in host:
        return False
    labels = host.split(".")
    if len(labels[-1]) < 2:
        return False
    for label in labels:
        if not label or len(label) > 63:
            return False
        if label.startswith("-") or label.endswith("-"):
            return False
        if not all(ch.isalnum() or ch == "-" for ch in label):
            return False
    return True


def validate_raw_domain_tokens(raw_tokens: list[str]) -> DomainParseSummary:
    """Normalize, validate, deduplicate, and classify raw domain entries against SSRF and syntax errors."""
    valid: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    invalid: list[str] = []
    blocked: list[str] = []

    for token in raw_tokens:
        raw = token.strip()
        if not raw or raw.startswith("#"):
            continue
        norm = normalize_domain(raw)
        if not norm:
            invalid.append(raw)
            continue
        if not is_safe_public_hostname(norm):
            blocked.append(raw)
            continue
        if not _is_plausible_domain_token(norm):
            invalid.append(raw)
            continue
        if norm in seen:
            duplicates.append(norm)
            continue
        seen.add(norm)
        valid.append(norm)

    return DomainParseSummary(
        valid_domains=valid,
        duplicates=duplicates,
        invalid_entries=invalid,
        blocked_entries=blocked,
        parse_warnings=[],
    )


def parse_uploaded_domains(
    filename: str,
    payload_bytes: bytes,
    max_bytes: int = 512_000,
) -> tuple[list[str], list[str]]:
    """Safely decode an uploaded CSV or TXT domain file, handling malformed input cleanly."""
    if len(payload_bytes) > max_bytes:
        return [], [f"Uploaded file '{filename}' exceeds size limit ({max_bytes // 1024} KB)."]
    if b"\x00" in payload_bytes:
        return [], [f"Uploaded file '{filename}' appears to be binary rather than CSV/TXT."]

    try:
        text = payload_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return [], [f"Uploaded file '{filename}' is not valid UTF-8 text."]

    tokens: list[str] = []
    warnings: list[str] = []
    lower_name = filename.lower()

    if lower_name.endswith(".csv"):
        try:
            reader = csv.reader(io.StringIO(text))
            rows = list(reader)
        except csv.Error as exc:
            return [], [f"Malformed CSV in '{filename}': {sanitize_error_message(exc)}"]
        if not rows:
            return [], [f"Uploaded CSV '{filename}' is empty."]
        header = [col.strip().lower() for col in rows[0]]
        if "domain" in header:
            idx = header.index("domain")
            start = 1
        elif "url" in header:
            idx = header.index("url")
            start = 1
        else:
            idx = 0
            start = 0
        for row in rows[start:]:
            if not row:
                continue
            if len(row) <= idx:
                warnings.append("Skipped malformed CSV row missing domain column.")
                continue
            val = row[idx].strip()
            if val:
                tokens.append(val)
    elif lower_name.endswith(".txt"):
        for line in text.splitlines():
            for part in line.replace(";", ",").split(","):
                stripped = part.strip()
                if stripped and not stripped.startswith("#"):
                    tokens.append(stripped)
    else:
        return [], [f"Unsupported file extension for '{filename}'. Upload .csv or .txt only."]

    return tokens, warnings


def parse_combined_inputs(
    text_input: str,
    uploaded_filename: str | None = None,
    uploaded_bytes: bytes | None = None,
) -> DomainParseSummary:
    """Parse manual domain text plus optional CSV/TXT file upload into validated domain targets."""
    raw_tokens: list[str] = []
    warnings: list[str] = []

    if text_input.strip():
        for line in text_input.splitlines():
            for part in line.replace(";", ",").split(","):
                cleaned = part.strip()
                if cleaned:
                    raw_tokens.append(cleaned)

    if uploaded_filename and uploaded_bytes is not None:
        file_tokens, file_warnings = parse_uploaded_domains(uploaded_filename, uploaded_bytes)
        raw_tokens.extend(file_tokens)
        warnings.extend(file_warnings)

    parsed = validate_raw_domain_tokens(raw_tokens)
    return DomainParseSummary(
        valid_domains=parsed.valid_domains,
        duplicates=parsed.duplicates,
        invalid_entries=parsed.invalid_entries,
        blocked_entries=parsed.blocked_entries,
        parse_warnings=warnings,
    )


def verify_live_access_token(candidate: str, settings: Settings) -> tuple[bool, str]:
    """Authenticate restricted live mode requests without exposing credentials to clients."""
    configured = (settings.app_live_access_key or "").strip()
    if not configured:
        return (
            False,
            "Live crawling is restricted on this instance (APP_LIVE_ACCESS_KEY is not configured). "
            "Use Public Demo Mode for full offline pipeline replay.",
        )
    if not candidate or not hmac.compare_digest(candidate.strip(), configured):
        return False, "Invalid live access key."
    has_provider = bool(settings.gemini_api_key or settings.groq_api_key)
    if not has_provider:
        return False, "Server lacks configured LLM credentials (GEMINI_API_KEY / GROQ_API_KEY)."
    return True, "Live mode unlocked."


def check_live_rate_limit(
    *,
    last_live_ts: float | None,
    live_runs_in_session: int,
    now_ts: float,
    cooldown_s: float,
    max_runs_per_session: int = 5,
) -> tuple[bool, str | None]:
    """Enforce per-session cooldown and run caps on live crawling."""
    if live_runs_in_session >= max_runs_per_session:
        return (
            False,
            f"Session limit reached ({max_runs_per_session} live runs). Switch to Public Demo Mode or refresh session later.",
        )
    if last_live_ts is not None and cooldown_s > 0:
        elapsed = now_ts - last_live_ts
        if elapsed < cooldown_s:
            remaining = int(max(1.0, cooldown_s - elapsed))
            return False, f"Rate limit active. Wait {remaining}s before triggering another live crawl."
    return True, None


def run_async_isolated(coro: Any) -> Any:
    """Execute async coroutines safely from synchronous Streamlit handler threads."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro)).result()


def execute_enrichment_session(
    *,
    domains: list[str],
    live_mode: bool,
    max_pages_per_domain: int,
    max_search_calls: int,
    max_concurrency: int,
    domain_timeout_s: float,
    enable_search_fallback: bool,
    base_settings: Settings | None = None,
    on_event: Callable[[PipelineEvent], None] | None = None,
) -> FrontendRunBundle:
    """Run the actual LangGraph pipeline into an isolated temporary directory and return downloadable bytes."""
    cfg = base_settings or Settings()
    replay_mode = ReplayMode.OFF if live_mode else ReplayMode.FULL
    cache_dir = Path(".cache") if live_mode else FIXTURE_REPLAY_DIR

    run_settings = cfg.model_copy(
        update={
            "replay_mode": replay_mode,
            "cache_dir": cache_dir,
            "save_cache": False,
            "max_pages_per_domain": max_pages_per_domain,
            "max_search_calls": max_search_calls,
            "max_concurrency": max_concurrency,
            "domain_timeout_s": domain_timeout_s,
            "enable_search_fallback": enable_search_fallback,
        }
    )

    events: list[PipelineEvent] = []

    def _capture(evt: PipelineEvent) -> None:
        events.append(evt)
        if on_event is not None:
            on_event(evt)

    with tempfile.TemporaryDirectory(prefix="lead_enrich_ui_") as tmp_dir:
        out_path = Path(tmp_dir)
        report = run_async_isolated(
            run_batch(
                domains=domains,
                settings=run_settings,
                output_dir=out_path,
                write_html=True,
                show_dashboard=False,
                on_event=_capture,
            )
        )
        json_bytes = (out_path / "output.json").read_bytes()
        csv_bytes = (out_path / "output.csv").read_bytes()
        html_bytes = (out_path / "report.html").read_bytes()

    return FrontendRunBundle(
        run_id=uuid.uuid4().hex[:10],
        mode="live" if live_mode else "demo_replay",
        requested_domains=list(domains),
        report=report,
        events=events,
        json_bytes=json_bytes,
        csv_bytes=csv_bytes,
        html_bytes=html_bytes,
    )


def summarize_field_verification(item: CompanyIntelligence) -> tuple[list[str], list[str], list[str]]:
    """Classify extracted fields into verified, unverified, and missing buckets for the UI."""
    verified: list[str] = []
    unverified: list[str] = []
    missing: list[str] = []

    prov_by_field: dict[str, list[bool]] = {}
    for p in item.provenance:
        prov_by_field.setdefault(p.field_name, []).append(p.verified)

    if item.company_overview and item.company_overview.strip():
        if any(prov_by_field.get("company_overview", [])):
            verified.append("Company overview")
        else:
            unverified.append("Company overview (uncorroborated excerpt)")
    else:
        missing.append("Company overview")

    if item.target_audience_icp and item.target_audience_icp.strip():
        if any(prov_by_field.get("target_audience_icp", [])):
            verified.append("Target audience / ICP")
        else:
            unverified.append("Target audience / ICP (uncorroborated excerpt)")
    else:
        missing.append("Target audience / ICP")

    if item.contact_points:
        if all(c.verified for c in item.contact_points):
            verified.append(f"Public contacts ({len(item.contact_points)})")
        else:
            unverified.append("Some public contacts")
    else:
        missing.append("Public contact emails")

    if item.leadership:
        verified_cnt = sum(1 for m in item.leadership if m.verified)
        if verified_cnt == len(item.leadership):
            verified.append(f"Leadership ({verified_cnt})")
        elif verified_cnt > 0:
            verified.append(f"Leadership ({verified_cnt}/{len(item.leadership)})")
            unverified.append(f"Uncorroborated leader roles ({len(item.leadership) - verified_cnt})")
        else:
            unverified.append("Leadership roles uncorroborated")
    else:
        missing.append("Leadership members")

    return verified, unverified, missing


def default_demo_domains() -> list[str]:
    return list(DEFAULT_DOMAINS)
