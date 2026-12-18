import asyncio
from pathlib import Path

from lead_enrichment.cli import parse_domains_args, run_batch
from lead_enrichment.config import Settings
from lead_enrichment.crawler import CrawlPageResult
from lead_enrichment.llm import ProviderResponse


def test_parse_domains_args_from_cli_and_file(tmp_path: Path) -> None:
    input_file = tmp_path / "domains.txt"
    input_file.write_text(
        "https://www.postman.com\nsupabase.com\n# comment\nvapi.ai\n", encoding="utf-8"
    )
    domains = parse_domains_args([], input_file)
    assert domains == ["postman.com", "supabase.com", "vapi.ai"]


def test_run_batch_isolates_domain_failures_and_exports_outputs(tmp_path: Path) -> None:
    async def fetcher(url: str) -> CrawlPageResult:
        if "badsite" in url:
            raise RuntimeError("DNS lookup failed")
        return CrawlPageResult(
            url=url,
            final_url=url,
            status_code=200,
            html=(
                "<html><body><main><h1>GoodCo</h1>"
                "<p>GoodCo builds telemetry SDKs for Python engineers.</p>"
                "<a href='mailto:hi@goodco.ai'>hi@goodco.ai</a>"
                "</main></body></html>"
            ),
        )

    async def gemini_mock(sys_p: str, usr_p: str) -> ProviderResponse:
        return ProviderResponse(
            raw_text=(
                '{"company_name": "GoodCo", '
                '"company_overview": "GoodCo builds telemetry SDKs. It serves Python engineers.", '
                '"target_audience_icp": "Python engineers", '
                '"contact_points": [{"email": "hi@goodco.ai", "label": "general", "source_url": "https://goodco.ai", "supporting_excerpt": "hi@goodco.ai"}], '
                '"leadership": [], '
                '"provenance": [{"field_name": "company_overview", "value_summary": "Telemetry SDKs", "source_url": "https://goodco.ai", "supporting_excerpt": "GoodCo builds telemetry SDKs for Python engineers."},'
                '{"field_name":"target_audience_icp","value_summary":"Engineers","source_url":"https://goodco.ai","supporting_excerpt":"Python engineers"}]}'
            ),
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=200,
            output_tokens=80,
        )

    settings = Settings(
        _env_file=None,
        gemini_api_key="k",
        enable_search_fallback=False,
        max_search_calls=0,
        cache_dir=tmp_path / "cache",
    )
    out_dir = tmp_path / "output"
    report = asyncio.run(
        run_batch(
            domains=["goodco.ai", "badsite.invalid"],
            settings=settings,
            output_dir=out_dir,
            fetcher_override=fetcher,
            gemini_caller=gemini_mock,
            show_dashboard=False,
        )
    )

    assert len(report.results) == 2
    by_domain = {r.domain: r for r in report.results}
    assert by_domain["goodco.ai"].status in ("success", "partial")
    assert by_domain["badsite.invalid"].status == "failed"
    assert (out_dir / "output.json").exists()
    assert (out_dir / "output.csv").exists()
    assert (out_dir / "report.html").exists()
