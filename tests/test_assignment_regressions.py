"""Cross-stage regressions uncovered by the assignment review and live verification."""

import asyncio
import json
from pathlib import Path

import pytest

from eval.benchmark import _leader_matches, validate_linkedin_identity
from lead_enrichment.cleaner import clean_html, deduplicate_pages
from lead_enrichment.cli import run_batch
from lead_enrichment.config import Settings
from lead_enrichment.crawler import CrawlPageResult
from lead_enrichment.discovery import extract_internal_candidates
from lead_enrichment.llm import (
    RESPONSE_SCHEMA,
    ExtractedIntelDraft,
    ProviderResponse,
    _build_pages_prompt,
    parse_json_payload,
)
from lead_enrichment.models import DomainTelemetry, LeadershipMember
from lead_enrichment.search import SearchSnippet, resolve_abbreviation, validate_linkedin_candidate
from lead_enrichment.verifier import retain_grounded_fields, verify_and_score


def draft() -> dict:
    return {
        "company_name": "Acme",
        "company_overview": "Acme builds APIs. It serves engineers.",
        "target_audience_icp": "Engineers",
        "leadership": [],
        "contact_points": [],
        "provenance": [
            {
                "field_name": k,
                "source_url": "https://acme.ai",
                "supporting_excerpt": "Acme builds APIs for engineers.",
                "value_summary": "Acme APIs",
            }
            for k in ("company_overview", "target_audience_icp")
        ],
    }


def response(data: dict) -> ProviderResponse:
    return ProviderResponse(
        provider="gemini",
        model="gemini-2.5-flash",
        raw_text=json.dumps(data),
        input_tokens=130,
        output_tokens=25,
    )


async def home(url: str) -> CrawlPageResult:
    return CrawlPageResult(
        url=url, status_code=200, html="<main><p>Acme builds APIs for engineers.</p></main>"
    )


def test_hallucinated_ceo_cannot_return_through_empty_search(tmp_path: Path) -> None:
    async def model(*args):
        data = draft()
        data["leadership"] = [
            dict(
                name="Fictional Person",
                role="CEO",
                source_url="https://acme.ai",
                linkedin_url=None,
                supporting_excerpt="CEO Fictional Person",
            )
        ]
        return response(data)

    async def no_hits(query):
        return []

    report = asyncio.run(
        run_batch(
            ["acme.ai"],
            Settings(_env_file=None),
            tmp_path,
            show_dashboard=False,
            fetcher_override=home,
            gemini_caller=model,
            tavily_caller=no_hits,
        )
    )
    result = report.results[0]
    assert result.telemetry.search_attempts > 0
    assert not result.leadership
    assert "Fictional Person" not in (tmp_path / "output.csv").read_text()
    assert any("Dropped ungrounded" in w for w in result.telemetry.warnings)


def test_verified_flag_without_matching_evidence_is_ignored() -> None:
    ghost = LeadershipMember(
        name="Alex Smith",
        role="CEO",
        source_url="https://acme.ai",
        linkedin_url="https://linkedin.com/in/alexsmith",
        verified=True,
        discovery_method="tavily",
    )
    result = verify_and_score(
        "acme.ai", "https://acme.ai", [], None, [ghost], [], DomainTelemetry(), [], False
    )
    assert not result.leadership and result.status == "failed"


@pytest.mark.parametrize(("depth", "limit", "count"), [(3, 6, 4), (1, 6, 2), (3, 3, 3), (0, 6, 1)])
def test_nested_navigation_and_pagination_are_bounded(
    tmp_path: Path, depth: int, limit: int, count: int
) -> None:
    visited = []

    async def fetch(url):
        pages = {
            "": '<a href="/about">About</a>',
            "/about": '<a href="/team">Our team</a>',
            "/team": '<a rel="next" href="?page=2&utm_source=test">Next</a>',
            "/team?page=2": '<a href="/team">Team</a><footer>privacy@acme.ai</footer>',
        }
        visited.append(url)
        return CrawlPageResult(
            url=url,
            status_code=200,
            html="<p>Acme builds APIs for engineers.</p>"
            + pages[url.removeprefix("https://acme.ai")],
        )

    async def model(*args):
        return response(draft())

    settings = Settings(
        _env_file=None, max_crawl_depth=depth, max_pages_per_domain=limit, max_search_calls=0
    )
    result = asyncio.run(
        run_batch(
            ["acme.ai"],
            settings,
            tmp_path,
            show_dashboard=False,
            fetcher_override=fetch,
            gemini_caller=model,
        )
    ).results[0]
    assert len(visited) == count == len(set(visited))
    if count == 4:
        assert visited[-1].endswith("/team?page=2")
        assert result.contact_points[0].label == "security"
        assert result.contact_points[0].source_url == visited[-1]


def test_canonicalization_keeps_pagination_only() -> None:
    links = extract_internal_candidates(
        "https://acme.ai/team",
        '<a href="?page=1#top">First</a><a href="?page=2&ref=x">Next</a><a href="https://[">Broken</a>',
    )
    assert {link.url for link in links} == {
        "https://acme.ai/team?page=1",
        "https://acme.ai/team?page=2",
    }


def test_empty_and_duplicate_prose_keep_signal_sources() -> None:
    p = "<p>Acme builds APIs.</p>"
    pages = [
        clean_html("https://acme.ai", p),
        clean_html(
            "https://acme.ai/help", p + '<footer><a href="mailto:help@acme.ai">Email</a></footer>'
        ),
        clean_html(
            "https://acme.ai/contact",
            '<footer>info@acme.ai<a href="https://linkedin.com/in/test">Test</a></footer>'
            '<script type="application/ld+json">{"email":"press@acme.ai"}</script>',
        ),
    ]
    unique, _ = deduplicate_pages(pages)
    assert [p.markdown for p in unique] == ["Acme builds APIs.", "", ""]
    assert unique[2].linkedin_urls and unique[2].json_ld_objects
    item = verify_and_score(
        "acme.ai", "https://acme.ai", unique, None, [], [], DomainTelemetry(), [], True
    )
    assert {c.email: c.source_url for c in item.contact_points} == {
        "help@acme.ai": "https://acme.ai/help",
        "info@acme.ai": "https://acme.ai/contact",
        "press@acme.ai": "https://acme.ai/contact",
    }


@pytest.mark.parametrize(
    "patch",
    [
        {"provenance": []},
        {"unexpected": False},
        {"company_overview": "One sentence."},
        {"company_overview": "One. Two. Three."},
        {"target_audience_icp": " "},
        {
            "contact_points": [
                dict(
                    email="bad",
                    label="other",
                    source_url="https://acme.ai",
                    supporting_excerpt="bad",
                )
            ]
        },
        {
            "leadership": [
                dict(
                    name="Alex Smith",
                    role="CEO",
                    linkedin_url="https://linkedin.com.invalid/in/alex",
                    source_url="https://acme.ai",
                    supporting_excerpt="Alex Smith CEO",
                )
            ]
        },
        {
            "contact_points": [
                dict(
                    email="ok@acme.ai",
                    label="general",
                    source_url="file:///invalid",
                    supporting_excerpt="ok@acme.ai",
                )
            ]
        },
    ],
)
def test_provider_contract_rejects_semantic_and_schema_errors(patch: dict) -> None:
    with pytest.raises(ValueError):
        parse_json_payload(json.dumps({**draft(), **patch}))


def test_required_schema_and_balanced_prompt() -> None:
    assert set(RESPONSE_SCHEMA["required"]) == set(draft())
    assert RESPONSE_SCHEMA["additionalProperties"] is False
    with pytest.raises(ValueError):
        parse_json_payload("{}")
    pages = [
        clean_html("https://acme.ai", "<p>" + "x" * 10000 + "</p>"),
        clean_html("https://acme.ai/about", "<p>Leadership team</p>"),
    ]
    prompt = _build_pages_prompt("acme.ai", pages, 700)
    assert len(prompt) <= 700 and "Leadership team" in prompt


def test_attempts_include_invalid_and_failed_responses(tmp_path: Path) -> None:
    count = 0

    async def model(system, user):
        nonlocal count
        count += 1
        if count == 1:
            return response({})
        assert "Correct the prior" in system
        if count == 2:
            raise RuntimeError("temporarily unavailable")
        return response(draft())

    settings = Settings(_env_file=None, max_search_calls=0, gemini_fallback_models=[])
    report = asyncio.run(
        run_batch(
            ["acme.ai"],
            settings,
            tmp_path,
            show_dashboard=False,
            fetcher_override=home,
            gemini_caller=model,
        )
    )
    t = report.results[0].telemetry
    assert (t.llm_attempts, t.llm_failures, t.llm_calls, t.retries) == (3, 2, 1, 2)
    assert t.input_tokens == 260 and t.output_tokens == 50 and t.usage_incomplete
    assert t.estimated_prompt_tokens > t.cleaned_markdown_tokens
    assert report.run_metadata.total_llm_attempts == 3


def test_no_success_still_records_failures_per_domain(tmp_path: Path) -> None:
    async def rate_limit(*args):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    settings = Settings(_env_file=None, max_search_calls=0, gemini_fallback_models=[])
    report = asyncio.run(
        run_batch(
            ["acme.ai", "test.com"],
            settings,
            tmp_path,
            show_dashboard=False,
            fetcher_override=home,
            gemini_caller=rate_limit,
        )
    )
    assert all(r.telemetry.llm_attempts == r.telemetry.llm_failures == 1 for r in report.results)
    assert report.run_metadata.total_llm_calls == 0 and report.run_metadata.total_llm_attempts == 2


def test_retain_only_supported_fields_on_second_pass() -> None:
    pages = [clean_html("https://acme.ai", "<p>Acme builds APIs for engineers.</p>")]
    first = ExtractedIntelDraft.model_validate(draft())
    second = first.model_copy(deep=True)
    second.target_audience_icp = "Hospitals"
    second.provenance[1].supporting_excerpt = "Invented evidence about hospitals"
    result = retain_grounded_fields(first, second, pages)
    assert result.target_audience_icp == "Engineers" and result.provenance == first.provenance


@pytest.mark.parametrize(
    "content",
    [
        "Founder @ Other Inc. Uses Acme APIs.",
        "Current role: React, Acme, PHP Co-founder & CTO",
        "## Experience\n- Founder at Acme (Jan 2019 to Feb 2021)",
        "## Recent Activity\n- CEO at Acme",
    ],
)
def test_tool_users_and_former_employees_are_not_company_leaders(content: str) -> None:
    s = SearchSnippet(title="Jane Smith", url="https://linkedin.com/in/janesmith", content=content)
    assert not validate_linkedin_candidate(s, "Acme", "acme.ai")


def test_name_resolution_needs_independent_evidence() -> None:
    url = "https://www.linkedin.com/in/janesmith/"
    assert not _leader_matches("Jane S", "Jane Smith")
    assert not _leader_matches("Jane", "Jane Smith")
    assert not _leader_matches("", "Jane Smith")
    member = LeadershipMember(
        name="Jane Smith",
        role="CEO",
        verified=True,
        source_url="https://acme.ai",
        supporting_excerpt="Jane Smith CEO",
        linkedin_url="https://linkedin.com/in/jane-other",
    )
    assert not validate_linkedin_identity(member, ["Jane Smith"])
    source = SearchSnippet(url="https://acme.ai/about", content="Jane Smith, CEO @ Acme")
    assert resolve_abbreviation("Jane S", url, "acme.ai", []) is None
    assert resolve_abbreviation("Jane S", url, "other.ai", [source]) is None
    assert resolve_abbreviation("Jane S", url, "acme.ai", [source])[0] == "Jane Smith"


def test_strict_contract_accepts_explicit_nulls_and_rejects_empty_result() -> None:
    partial = {**draft(), "company_overview": None, "target_audience_icp": None, "provenance": []}
    assert parse_json_payload(json.dumps(partial)).company_name == "Acme"
    with pytest.raises(ValueError):
        parse_json_payload(json.dumps({**partial, "company_name": None}))


def test_offline_cache_cannot_supply_missing_response_keys(tmp_path: Path) -> None:
    from lead_enrichment.llm import LLMClient

    cfg = Settings(_env_file=None, replay_mode="full", cache_dir=tmp_path)
    client = LLMClient(cfg)
    path = client._cache_path("acme.ai", "pages", _build_pages_prompt("acme.ai", []))
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {"draft": {"company_name": "Acme"}, "metrics": {"model": "test", "provider": "mock"}}
        )
    )
    with pytest.raises(ValueError):
        asyncio.run(client.extract_intelligence("acme.ai", []))


def test_search_profile_cannot_claim_a_different_person_or_employer() -> None:
    snip = SearchSnippet(
        title="Jane Smith - CEO - Acme | LinkedIn",
        url="https://linkedin.com/in/janesmith",
        content="Co-founder and CEO at Acme.",
    )
    assert not validate_linkedin_candidate(snip, "Acme", "acme.ai", "Jane Doe")
    assert not validate_linkedin_candidate(snip, "Example", "example.com", "Jane Smith")
    assert not validate_linkedin_candidate(
        snip.model_copy(update={"url": "https://linkedin.com.invalid/in/janesmith"}),
        "Acme",
        "acme.ai",
    )


def test_navigation_renders_delayed_javascript_without_network() -> None:
    """Run the actual Chromium code path when Playwright browsers are installed."""
    from playwright.async_api import async_playwright

    from lead_enrichment.crawler import PlaywrightCrawler

    async def check():
        async with async_playwright() as pw:
            if not Path(pw.chromium.executable_path).is_file():
                pytest.skip("Install Playwright Chromium to run browser integration")
        async with PlaywrightCrawler(
            Settings(_env_file=None), dns_resolver=lambda host, port: ["93.184.216.34"]
        ) as crawler:
            context = await crawler._ensure_context()

            async def serve(route):
                await route.fulfill(
                    status=200,
                    content_type="text/html",
                    body="""<main></main><script>setTimeout(() => {
                    document.querySelector('main').innerHTML='<p>Built for API teams</p><a href="/team">Team</a>';
                    }, 80)</script>""",
                )

            await context.route("**/*", serve)
            result = await crawler.fetch_page("example.com", "https://example.com")
            assert result.status_code == 200 and not result.error_type
            assert clean_html(result.url, result.html).markdown == "Built for API teams"
            assert (
                extract_internal_candidates(result.url, result.html)[0].url
                == "https://example.com/team"
            )

    asyncio.run(check())


def test_groq_schema_compatibility_uses_local_validation(tmp_path: Path) -> None:
    from lead_enrichment.llm import LLMClient

    calls = []

    async def groq(system, user):
        calls.append(client._groq_json_only)
        if len(calls) == 1:
            raise RuntimeError(
                "Error code: 400 - {'error': 'response_format json_schema not supported "
                + "x" * 250
                + "'}"
            )
        if len(calls) == 2:
            return response({})
        return response(draft())

    client = LLMClient(Settings(_env_file=None, cache_dir=tmp_path), groq_caller=groq)
    data, metrics = asyncio.run(client.extract_intelligence("acme.ai", []))
    assert calls == [False, True, True]
    assert data.company_name == "Acme" and metrics.retries == 2


def test_cache_write_failure_does_not_repeat_chargeable_call(tmp_path: Path) -> None:
    from lead_enrichment.llm import LLMClient

    path = tmp_path / "cache"
    path.write_text("Not a directory")
    calls = 0

    async def gemini(system, user):
        nonlocal calls
        calls += 1
        return response(draft())

    client = LLMClient(
        Settings(_env_file=None, save_cache=True, cache_dir=path), gemini_caller=gemini
    )
    result, _ = asyncio.run(client.extract_intelligence("acme.ai", []))
    assert result.company_name == "Acme" and calls == 1
