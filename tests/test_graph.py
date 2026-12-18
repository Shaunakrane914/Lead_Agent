import asyncio
from pathlib import Path

from lead_enrichment.config import Settings
from lead_enrichment.crawler import CrawlPageResult, PlaywrightCrawler
from lead_enrichment.graph import enrich_domain
from lead_enrichment.llm import LLMClient, ProviderResponse
from lead_enrichment.search import SearchEnricher, SearchSnippet


def test_graph_blocked_homepage_routes_to_search_fallback_partial(tmp_path: Path) -> None:
    async def blocked_fetcher(url: str) -> CrawlPageResult:
        return CrawlPageResult(
            url=url,
            final_url=url,
            status_code=403,
            html="Forbidden",
            error_type="blocked",
            error_message="HTTP 403",
        )

    async def tavily_mock(query: str) -> list[SearchSnippet]:
        return [
            SearchSnippet(
                title="Acme AI | Developer Platform",
                url="https://acme.ai",
                content="Acme AI builds workflow APIs for engineering teams.",
                provider="tavily",
            ),
            SearchSnippet(
                title="Jane Doe - CEO - Acme AI | LinkedIn",
                url="https://www.linkedin.com/in/jane-doe-acme/",
                content="CEO at Acme AI.",
                provider="tavily",
            ),
        ]

    async def gemini_mock(sys_p: str, usr_p: str) -> ProviderResponse:
        return ProviderResponse(
            raw_text=(
                '{"company_name": "Acme AI", '
                '"company_overview": "Acme AI builds workflow APIs. It serves engineers.", '
                '"target_audience_icp": "Engineering teams", '
                '"contact_points": [], "leadership": [], "provenance": ['
                '{"field_name":"company_overview","value_summary":"API tools","source_url":"https://acme.ai","supporting_excerpt":"Acme builds"},'
                '{"field_name":"target_audience_icp","value_summary":"Developers","source_url":"https://acme.ai","supporting_excerpt":"engineering teams"}]}'
            ),
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=120,
            output_tokens=40,
        )

    settings = Settings(
        _env_file=None,
        gemini_api_key="k",
        tavily_api_key="t",
        enable_search_fallback=True,
        cache_dir=tmp_path,
    )
    crawler = PlaywrightCrawler(settings, fetcher_override=blocked_fetcher)
    llm = LLMClient(settings, gemini_caller=gemini_mock)
    search = SearchEnricher(settings, llm_client=llm, tavily_caller=tavily_mock)

    res = asyncio.run(enrich_domain("acme.ai", settings, crawler, llm, search))
    assert res.status == "partial"
    assert res.company_name == "Acme AI"
    assert len(res.leadership) == 1
    assert res.telemetry.search_calls >= 1


def test_graph_blocked_homepage_without_search_fails_cleanly(tmp_path: Path) -> None:
    async def blocked_fetcher(url: str) -> CrawlPageResult:
        return CrawlPageResult(
            url=url,
            final_url=url,
            status_code=403,
            html="Forbidden",
            error_type="blocked",
            error_message="HTTP 403",
        )

    settings = Settings(
        _env_file=None,
        enable_search_fallback=False,
        tavily_api_key=None,
        max_search_calls=0,
        cache_dir=tmp_path,
    )
    crawler = PlaywrightCrawler(settings, fetcher_override=blocked_fetcher)
    llm = LLMClient(settings)
    search = SearchEnricher(settings, llm_client=llm)

    res = asyncio.run(enrich_domain("acme.ai", settings, crawler, llm, search))
    assert res.status == "failed"
    assert res.confidence_score == 0.0
    assert len(res.errors) >= 1


def test_graph_conditional_targeted_expansion_and_linkedin_enrichment(tmp_path: Path) -> None:
    visited: list[str] = []

    async def site_fetcher(url: str) -> CrawlPageResult:
        visited.append(url)
        if url.rstrip("/") == "https://acme.ai":
            return CrawlPageResult(
                url=url,
                final_url=url,
                status_code=200,
                html=(
                    "<html><body>"
                    "<a href='/pricing'>Pricing</a>"
                    "<a href='/team'>Team</a>"
                    "<a href='/contact'>Contact</a>"
                    "<main><h1>Acme AI</h1><p>Acme AI automates API testing for developers.</p></main>"
                    "</body></html>"
                ),
            )
        if "/pricing" in url:
            return CrawlPageResult(
                url=url,
                final_url=url,
                status_code=200,
                html="<html><body><main><p>Built for DevOps and QA engineers at startups.</p></main></body></html>",
            )
        if "/contact" in url:
            return CrawlPageResult(
                url=url,
                final_url=url,
                status_code=200,
                html="<html><body><main><a href='mailto:hello@acme.ai'>Email</a></main></body></html>",
            )
        if "/team" in url:
            return CrawlPageResult(
                url=url,
                final_url=url,
                status_code=200,
                html="<html><body><main><p>Founded by Alice Chen (CEO) and Bob Patel (CTO).</p></main></body></html>",
            )
        return CrawlPageResult(
            url=url, final_url=url, status_code=404, html="", error_type="not_found"
        )

    async def gemini_mock(sys_p: str, usr_p: str) -> ProviderResponse:
        if "Alice Chen" in usr_p:
            return ProviderResponse(
                raw_text=(
                    '{"company_name": "Acme AI", '
                    '"company_overview": "Acme AI automates API testing. It helps teams ship reliable APIs.", '
                    '"target_audience_icp": "DevOps and QA engineers", '
                    '"contact_points": [{"email": "hello@acme.ai", "label": "general", "source_url": "https://acme.ai/contact", "supporting_excerpt": "hello@acme.ai"}], '
                    '"leadership": [{"name": "Alice Chen", "role": "CEO", "linkedin_url": null, "source_url": "https://acme.ai/team", "supporting_excerpt": "Founded by Alice Chen (CEO)"}], '
                    '"provenance": ['
                    '{"field_name": "company_overview", "value_summary": "API testing", "source_url": "https://acme.ai", "supporting_excerpt": "Acme AI automates API testing for developers."},'
                    '{"field_name": "target_audience_icp", "value_summary": "DevOps", "source_url": "https://acme.ai/pricing", "supporting_excerpt": "Built for DevOps and QA engineers at startups."}'
                    "]}"
                ),
                provider="gemini",
                model="gemini-2.5-flash",
                input_tokens=400,
                output_tokens=150,
            )
        return ProviderResponse(
            raw_text=(
                '{"company_name": "Acme AI", '
                '"company_overview": "Acme AI automates API testing. It helps teams ship reliable APIs.", '
                '"target_audience_icp": "DevOps and QA engineers", '
                '"contact_points": [{"email": "hello@acme.ai", "label": "general", "source_url": "https://acme.ai/contact", "supporting_excerpt": "hello@acme.ai"}], '
                '"leadership": [], '
                '"provenance": ['
                '{"field_name": "company_overview", "value_summary": "API testing", "source_url": "https://acme.ai", "supporting_excerpt": "Acme AI automates API testing for developers."},'
                '{"field_name":"target_audience_icp","value_summary":"Engineers","source_url":"https://acme.ai/pricing","supporting_excerpt":"Built for DevOps and QA engineers at startups."}'
                "]}"
            ),
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=300,
            output_tokens=100,
        )

    async def tavily_mock(query: str) -> list[SearchSnippet]:
        return [
            SearchSnippet(
                title="Alice Chen - CEO - Acme AI | LinkedIn",
                url="https://www.linkedin.com/in/alice-chen-acme/",
                content="CEO at Acme AI.",
                provider="tavily",
            )
        ]

    settings = Settings(
        _env_file=None,
        gemini_api_key="k",
        tavily_api_key="t",
        max_pages_per_domain=6,
        cache_dir=tmp_path,
    )
    crawler = PlaywrightCrawler(settings, fetcher_override=site_fetcher)
    llm = LLMClient(settings, gemini_caller=gemini_mock)
    search = SearchEnricher(settings, llm_client=llm, tavily_caller=tavily_mock)

    res = asyncio.run(enrich_domain("acme.ai", settings, crawler, llm, search))
    assert any("/team" in u for u in visited)
    assert res.status == "success"
    assert res.telemetry.llm_calls == 2
    assert res.telemetry.input_tokens == 700
    assert res.telemetry.search_calls == 1
    assert res.leadership[0].name == "Alice Chen"
    assert res.leadership[0].linkedin_url == "https://www.linkedin.com/in/alice-chen-acme/"
    assert res.confidence_score >= 0.85


def test_graph_budget_exhaustion_stops_gracefully(tmp_path: Path) -> None:
    async def site_fetcher(url: str) -> CrawlPageResult:
        return CrawlPageResult(
            url=url,
            final_url=url,
            status_code=200,
            html="<html><body><a href='/team'>Team</a><main><p>Acme builds tools.</p></main></body></html>",
        )

    async def heavy_gemini(sys_p: str, usr_p: str) -> ProviderResponse:
        return ProviderResponse(
            raw_text=(
                '{"company_name": "Acme", "company_overview": "Acme builds tools. For devs.", '
                '"target_audience_icp": "Developers", "contact_points": [], "leadership": [], "provenance": ['
                '{"field_name":"company_overview","value_summary":"API tools","source_url":"https://acme.ai","supporting_excerpt":"Acme builds"},'
                '{"field_name":"target_audience_icp","value_summary":"Developers","source_url":"https://acme.ai","supporting_excerpt":"engineering teams"}]}'
            ),
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=1500,
            output_tokens=500,
        )

    settings = Settings(
        _env_file=None,
        gemini_api_key="k",
        max_tokens_per_domain=1000,
        cache_dir=tmp_path,
    )
    crawler = PlaywrightCrawler(settings, fetcher_override=site_fetcher)
    llm = LLMClient(settings, gemini_caller=heavy_gemini)
    search = SearchEnricher(settings, llm_client=llm)

    res = asyncio.run(enrich_domain("acme.ai", settings, crawler, llm, search))
    assert res.telemetry.budget_exhausted is True
    assert res.telemetry.llm_calls == 1
    assert res.company_name == "Acme"


def test_graph_timeout_mid_run_preserves_partial_state_and_telemetry(tmp_path: Path) -> None:
    async def fast_fetcher(url: str) -> CrawlPageResult:
        return CrawlPageResult(
            url=url,
            final_url=url,
            status_code=200,
            html="<html><body><main><p>Acme builds APIs for engineers.</p></main></body></html>",
        )

    async def gemini_mock(sys_p: str, usr_p: str) -> ProviderResponse:
        return ProviderResponse(
            raw_text=(
                '{"company_name": "Acme", "company_overview": "Acme builds APIs. For engineers.", '
                '"target_audience_icp": "Engineers", "contact_points": [], "leadership": [], '
                '"provenance": [{"field_name": "company_overview", "value_summary": "APIs", '
                '"source_url": "https://acme.ai", "supporting_excerpt": "Acme builds APIs for engineers."},'
                '{"field_name":"target_audience_icp","value_summary":"Engineers","source_url":"https://acme.ai","supporting_excerpt":"Acme builds APIs for engineers."}]}'
            ),
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=210,
            output_tokens=70,
        )

    async def slow_tavily(query: str) -> list[SearchSnippet]:
        await asyncio.sleep(0.8)
        return []

    base_settings = Settings(
        _env_file=None,
        gemini_api_key="k",
        tavily_api_key="t",
        max_pages_per_domain=4,
        max_search_calls=2,
        cache_dir=tmp_path,
    )
    settings = base_settings.model_copy(update={"domain_timeout_s": 0.25})
    crawler = PlaywrightCrawler(settings, fetcher_override=fast_fetcher)
    llm = LLMClient(settings, gemini_caller=gemini_mock)
    search = SearchEnricher(settings, llm_client=llm, tavily_caller=slow_tavily)

    res = asyncio.run(enrich_domain("acme.ai", settings, crawler, llm, search))
    assert res.telemetry.budget_exhausted is True
    assert res.company_name == "Acme"
    assert res.telemetry.pages_succeeded >= 1
    assert res.telemetry.input_tokens == 210
    assert res.status in ("partial", "success")


def test_graph_page_and_search_budget_exhaustion_sets_flag(tmp_path: Path) -> None:
    async def site_fetcher(url: str) -> CrawlPageResult:
        return CrawlPageResult(
            url=url,
            final_url=url,
            status_code=200,
            html="<html><body><a href='/team'>Team</a><main><p>Acme builds APIs.</p></main></body></html>",
        )

    async def gemini_no_leaders(sys_p: str, usr_p: str) -> ProviderResponse:
        return ProviderResponse(
            raw_text=(
                '{"company_name": "Acme", "company_overview": "Acme builds APIs. Fast.", '
                '"target_audience_icp": "Developers", "contact_points": [], "leadership": [], "provenance": ['
                '{"field_name":"company_overview","value_summary":"API tools","source_url":"https://acme.ai","supporting_excerpt":"Acme builds"},'
                '{"field_name":"target_audience_icp","value_summary":"Developers","source_url":"https://acme.ai","supporting_excerpt":"engineering teams"}]}'
            ),
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=100,
            output_tokens=40,
        )

    settings = Settings(
        _env_file=None,
        gemini_api_key="k",
        max_pages_per_domain=1,
        max_search_calls=0,
        enable_search_fallback=False,
        cache_dir=tmp_path,
    )
    crawler = PlaywrightCrawler(settings, fetcher_override=site_fetcher)
    llm = LLMClient(settings, gemini_caller=gemini_no_leaders)
    search = SearchEnricher(settings, llm_client=llm)

    res = asyncio.run(enrich_domain("acme.ai", settings, crawler, llm, search))
    assert res.telemetry.budget_exhausted is True


def test_graph_falls_back_to_www_when_apex_network_fails(tmp_path: Path) -> None:
    async def apex_fails_www_works(url: str) -> CrawlPageResult:
        if url.startswith("https://acme.ai"):
            return CrawlPageResult(
                url=url,
                final_url=url,
                status_code=None,
                html="",
                error_type="network",
                error_message="TLS handshake failed",
            )
        return CrawlPageResult(
            url=url,
            final_url=url,
            status_code=200,
            html="<html><body><main><p>Acme builds APIs for developers.</p></main></body></html>",
        )

    async def gemini_mock(sys_p: str, usr_p: str) -> ProviderResponse:
        return ProviderResponse(
            raw_text=(
                '{"company_name": "Acme", "company_overview": "Acme builds APIs. Fast.", '
                '"target_audience_icp": "Developers", "contact_points": [], "leadership": [], '
                '"provenance": [{"field_name": "company_overview", "value_summary": "APIs", '
                '"source_url": "https://www.acme.ai", "supporting_excerpt": "Acme builds APIs for developers."},'
                '{"field_name":"target_audience_icp","value_summary":"Engineers","source_url":"https://www.acme.ai","supporting_excerpt":"Acme builds APIs for developers."}]}'
            ),
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=150,
            output_tokens=50,
        )

    settings = Settings(
        _env_file=None,
        gemini_api_key="k",
        enable_search_fallback=False,
        max_search_calls=0,
        cache_dir=tmp_path,
    )
    crawler = PlaywrightCrawler(settings, fetcher_override=apex_fails_www_works)
    llm = LLMClient(settings, gemini_caller=gemini_mock)
    search = SearchEnricher(settings, llm_client=llm)

    res = asyncio.run(enrich_domain("acme.ai", settings, crawler, llm, search))
    assert res.status in ("partial", "success")
    assert res.company_name == "Acme"
    assert res.telemetry.pages_succeeded >= 1
