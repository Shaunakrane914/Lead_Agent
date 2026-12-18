from __future__ import annotations

import argparse
import asyncio
import csv
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from lead_enrichment.config import ReplayMode, Settings, deduplicate_domains
from lead_enrichment.crawler import CrawlPageResult, PlaywrightCrawler
from lead_enrichment.exporters import export_csv, export_html_report, export_json
from lead_enrichment.graph import enrich_domain
from lead_enrichment.llm import LLMClient, ProviderCaller
from lead_enrichment.models import CompanyIntelligence, PipelineEvent, RunReport
from lead_enrichment.search import SearchCaller, SearchEnricher
from lead_enrichment.telemetry import build_run_report

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]


def parse_domains_args(
    cli_domains: Sequence[str],
    input_file: Path | None,
) -> list[str]:
    """Read, normalize, and deduplicate target domains from CLI args or file."""
    raw: list[str] = list(cli_domains)
    if input_file is not None and input_file.exists():
        if input_file.suffix.lower() == ".csv":
            with input_file.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                rows = list(reader)
            if rows:
                header = [c.strip().lower() for c in rows[0]]
                idx = header.index("domain") if "domain" in header else 0
                start = 1 if "domain" in header else 0
                for row in rows[start:]:
                    if row and len(row) > idx:
                        raw.append(row[idx])
        else:
            for line in input_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    raw.append(stripped)

    if not raw:
        raw = list(DEFAULT_DOMAINS)
    return deduplicate_domains(raw)


def _render_summary_table(console: Console, report: RunReport) -> None:
    table = Table(title="Lead Enrichment Summary")
    table.add_column("Domain", style="cyan")
    table.add_column("Status")
    table.add_column("Confidence", justify="right")
    table.add_column("Contacts", justify="right")
    table.add_column("Leaders", justify="right")
    table.add_column("DOM reduction", justify="right")
    table.add_column("LLM Tokens", justify="right")
    table.add_column("Est. Cost", justify="right")

    for r in report.results:
        t = r.telemetry
        tok = (
            f"{t.input_tokens + t.output_tokens:,}"
            if t.input_tokens is not None and t.output_tokens is not None
            else "N/A"
        )
        cost = f"${t.estimated_cost_usd:.5f}" if t.estimated_cost_usd is not None else "N/A"
        table.add_row(
            r.domain,
            r.status,
            f"{r.confidence_score:.2f}",
            str(len(r.contact_points)),
            str(len(r.leadership)),
            f"{t.token_savings_pct:.1f}%",
            tok,
            cost,
        )
    console.print(table)


async def run_batch(
    domains: Sequence[str],
    settings: Settings,
    output_dir: Path = Path("output"),
    write_html: bool = True,
    show_dashboard: bool = True,
    fetcher_override: Callable[[str], Awaitable[CrawlPageResult]] | None = None,
    gemini_caller: ProviderCaller | None = None,
    groq_caller: ProviderCaller | None = None,
    tavily_caller: SearchCaller | None = None,
    ddg_caller: SearchCaller | None = None,
    on_event: Callable[[PipelineEvent], None] | None = None,
) -> RunReport:
    """Execute parallel bounded domain enrichment and write JSON/CSV/HTML deliverables."""
    started = time.perf_counter()
    normalized_domains = deduplicate_domains(list(domains))
    semaphore = asyncio.Semaphore(settings.max_concurrency)
    console = Console()

    llm_client = LLMClient(settings, gemini_caller=gemini_caller, groq_caller=groq_caller)
    search_enricher = SearchEnricher(
        settings,
        llm_client=llm_client,
        tavily_caller=tavily_caller,
        ddg_caller=ddg_caller,
    )

    results_by_index: list[CompanyIntelligence | None] = [None] * len(normalized_domains)

    async with PlaywrightCrawler(settings, fetcher_override=fetcher_override) as crawler:
        if show_dashboard:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task_ids = {
                    dom: progress.add_task(f"[cyan]{dom}[/cyan] queued", total=1)
                    for dom in normalized_domains
                }

                async def _worker(idx: int, dom: str) -> None:
                    async with semaphore:
                        progress.update(
                            task_ids[dom], description=f"[yellow]{dom}[/yellow] enriching..."
                        )
                        res = await enrich_domain(
                            dom,
                            settings,
                            crawler,
                            llm_client,
                            search_enricher,
                            on_event=on_event,
                        )
                        results_by_index[idx] = res
                        progress.update(
                            task_ids[dom],
                            completed=1,
                            description=f"[green]{dom}[/green] {res.status} (score {res.confidence_score:.2f})",
                        )

                await asyncio.gather(*(_worker(i, d) for i, d in enumerate(normalized_domains)))
        else:

            async def _quiet_worker(idx: int, dom: str) -> None:
                async with semaphore:
                    results_by_index[idx] = await enrich_domain(
                        dom,
                        settings,
                        crawler,
                        llm_client,
                        search_enricher,
                        on_event=on_event,
                    )

            await asyncio.gather(*(_quiet_worker(i, d) for i, d in enumerate(normalized_domains)))

    final_results = [r for r in results_by_index if r is not None]
    report = build_run_report(
        final_results,
        replay_mode=settings.replay_mode.value,
        wall_time_s=round(time.perf_counter() - started, 3),
    )

    export_json(report, output_dir / "output.json")
    export_csv(report, output_dir / "output.csv")
    if write_html:
        export_html_report(report, output_dir / "report.html")

    if show_dashboard:
        _render_summary_table(console, report)

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lead-enrich",
        description="Autonomous Lead Enrichment Agent (LangGraph + Playwright + Gemini + Tavily)",
    )
    parser.add_argument(
        "domains",
        nargs="*",
        help="Target company domains (defaults to postman.com, supabase.com, vapi.ai)",
    )
    parser.add_argument(
        "--input-file", type=Path, default=None, help="Path to .txt or .csv domain list"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Output directory")
    parser.add_argument(
        "--concurrency", type=int, default=None, help="Max concurrent domain workers"
    )
    parser.add_argument(
        "--replay-mode",
        choices=[m.value for m in ReplayMode],
        default=None,
        help="Offline replay mode: off | html | full",
    )
    parser.add_argument(
        "--save-cache", action="store_true", help="Save HTML, LLM, and search snapshots"
    )
    parser.add_argument("--cache-dir", type=Path, default=None, help="Snapshot cache directory")
    parser.add_argument(
        "--no-search", action="store_true", help="Disable Tavily/DuckDuckGo enrichment"
    )
    parser.add_argument("--no-html-report", action="store_true", help="Skip HTML report generation")
    parser.add_argument("--quiet", action="store_true", help="Disable live Rich dashboard")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    settings = Settings()
    updates: dict[str, object] = {}
    if args.concurrency is not None:
        updates["max_concurrency"] = args.concurrency
    if args.replay_mode is not None:
        updates["replay_mode"] = ReplayMode(args.replay_mode)
    if args.save_cache:
        updates["save_cache"] = True
    if args.cache_dir is not None:
        updates["cache_dir"] = args.cache_dir
    if args.no_search:
        updates["max_search_calls"] = 0
        updates["enable_search_fallback"] = False
    if updates:
        settings = Settings.model_validate({**settings.model_dump(), **updates})

    domains = parse_domains_args(args.domains, args.input_file)
    asyncio.run(
        run_batch(
            domains=domains,
            settings=settings,
            output_dir=args.output_dir,
            write_html=not args.no_html_report,
            show_dashboard=not args.quiet,
        )
    )
    return 0
