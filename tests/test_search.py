import asyncio
from pathlib import Path

from lead_enrichment.config import ReplayMode, Settings
from lead_enrichment.models import LeadershipMember
from lead_enrichment.search import (
    SearchEnricher,
    SearchSnippet,
    parse_linkedin_title,
    validate_linkedin_candidate,
)


def test_validate_linkedin_candidate_rejects_namesake_and_company_pages() -> None:
    valid = SearchSnippet(
        title="Abhinav Asthana - Co-founder and CEO - Postman | LinkedIn",
        url="https://www.linkedin.com/in/abhinav-asthana-123/?trk=public",
        content="Co-founder and CEO at Postman. Building the API platform.",
        provider="tavily",
    )
    wrong_company = SearchSnippet(
        title="John Smith - Owner - Smith Bakery | LinkedIn",
        url="https://www.linkedin.com/in/john-smith-bakery/",
        content="Artisan sourdough baker in Portland.",
        provider="tavily",
    )
    company_page = SearchSnippet(
        title="Postman | LinkedIn",
        url="https://www.linkedin.com/company/postman-platform/",
        content="API platform",
        provider="tavily",
    )

    assert validate_linkedin_candidate(valid, "Postman", "postman.com", "Abhinav Asthana") is True
    assert validate_linkedin_candidate(wrong_company, "Vapi", "vapi.ai", "John Smith") is False
    assert validate_linkedin_candidate(company_page, "Postman", "postman.com") is False


def test_validate_linkedin_candidate_ignores_generic_words_and_substrings() -> None:
    apple_match = SearchSnippet(
        title="Jane Doe - VP - Apple | LinkedIn",
        url="https://www.linkedin.com/in/jane-doe-apple/",
        content="VP at Apple Inc including product leadership.",
        provider="tavily",
    )
    assert validate_linkedin_candidate(apple_match, "Acme App", "acme.io", "Jane Doe") is False
    google_sw = SearchSnippet(
        title="Bob Lee - Software Engineer - Google | LinkedIn",
        url="https://www.linkedin.com/in/bob-lee-google/",
        content="Senior software engineer building cloud tools.",
        provider="tavily",
    )
    assert validate_linkedin_candidate(google_sw, "Acme Software", "acme.dev", "Bob Lee") is False


def test_search_rejects_namesake_even_when_llm_snippet_fallback_runs(tmp_path: Path) -> None:
    from lead_enrichment.llm import LLMClient, ProviderResponse

    async def namesake_tavily(query: str) -> list[SearchSnippet]:
        return [
            SearchSnippet(
                title="John Smith - Owner - Smith Bakery | LinkedIn",
                url="https://www.linkedin.com/in/john-smith-bakery/",
                content="Artisan baker in Portland.",
                provider="tavily",
            )
        ]

    async def leaky_gemini(sys_p: str, usr_p: str) -> ProviderResponse:
        # Even if LLM tried to echo a namesake, enrich_leadership must never send unvalidated snippets or accept them
        return ProviderResponse(
            raw_text=(
                '{"company_name": "Vapi", "leadership": [{"name": "John Smith", '
                '"role": "Owner", "linkedin_url": "https://www.linkedin.com/in/john-smith-bakery/", '
                '"source_url": "https://www.linkedin.com/in/john-smith-bakery/", '
                '"supporting_excerpt": "Artisan baker"}], "contact_points": [], "provenance": []}'
            ),
            provider="gemini",
            model="gemini-2.5-flash",
        )

    settings = Settings(_env_file=None, gemini_api_key="k", tavily_api_key="t", cache_dir=tmp_path)
    llm = LLMClient(settings, gemini_caller=leaky_gemini)
    enricher = SearchEnricher(settings, llm_client=llm, tavily_caller=namesake_tavily)
    res = asyncio.run(enricher.enrich_leadership("vapi.ai", "Vapi", [], max_calls=2))
    assert res.leaders == []
    assert res.snippets == []

    generic_false_positive = SearchSnippet(
        title="Jane Doe - Founder - Apple | LinkedIn",
        url="https://www.linkedin.com/in/jane-doe-apple/",
        content="Building consumer hardware at Apple including devices.",
        provider="tavily",
    )
    assert validate_linkedin_candidate(generic_false_positive, "Acme App", "acme-app.dev", "Jane Doe") is False


def test_search_llm_fallback_does_not_accept_rejected_namesake(tmp_path: Path) -> None:
    from lead_enrichment.llm import LLMClient, ProviderResponse

    async def namesake_tavily(query: str) -> list[SearchSnippet]:
        return [
            SearchSnippet(
                title="John Smith - Owner - Smith Bakery | LinkedIn",
                url="https://www.linkedin.com/in/john-smith-bakery/",
                content="Baker in Oregon.",
                provider="tavily",
            )
        ]

    async def leaky_gemini(sys_p: str, usr_p: str) -> ProviderResponse:
        return ProviderResponse(
            raw_text=(
                '{"company_name": "Vapi", "leadership": ['
                '{"name": "John Smith", "role": "Owner", "linkedin_url": "https://www.linkedin.com/in/john-smith-bakery/", '
                '"source_url": "https://www.linkedin.com/in/john-smith-bakery/", "supporting_excerpt": "Owner"}'
                "]}"
            ),
            provider="gemini",
            model="gemini-2.5-flash",
        )

    settings = Settings(_env_file=None, gemini_api_key="k", tavily_api_key="t", cache_dir=tmp_path)
    llm = LLMClient(settings, gemini_caller=leaky_gemini)
    enricher = SearchEnricher(settings, llm_client=llm, tavily_caller=namesake_tavily)
    res = asyncio.run(enricher.enrich_leadership("vapi.ai", "Vapi", [], max_calls=2))
    assert res.leaders == []


def test_parse_linkedin_title() -> None:
    name, role = parse_linkedin_title("Paul Copplestone - CEO - Supabase | LinkedIn")
    assert name == "Paul Copplestone"
    assert role == "CEO"


def test_search_falls_back_to_ddg_on_tavily_rate_limit_and_replays_cache(tmp_path: Path) -> None:
    tavily_calls = 0
    ddg_calls = 0

    async def failing_tavily(query: str) -> list[SearchSnippet]:
        nonlocal tavily_calls
        tavily_calls += 1
        raise RuntimeError("HTTP 429 rate limit")

    async def working_ddg(query: str) -> list[SearchSnippet]:
        nonlocal ddg_calls
        ddg_calls += 1
        return [
            SearchSnippet(
                title="Jane Doe - Founder & CEO - Acme | LinkedIn",
                url="https://www.linkedin.com/in/jane-doe-acme/",
                content="Founder & CEO at Acme (acme.ai).",
                provider="duckduckgo",
            )
        ]

    settings = Settings(
        _env_file=None,
        tavily_api_key="fake-tavily",
        enable_search_fallback=True,
        cache_dir=tmp_path,
        save_cache=True,
    )
    enricher = SearchEnricher(settings, tavily_caller=failing_tavily, ddg_caller=working_ddg)
    existing = [
        LeadershipMember(
            name="Jane Doe",
            role="CEO",
            linkedin_url=None,
            source_url="https://acme.ai/about",
            discovery_method="website",
            verified=True,
        )
    ]
    res = asyncio.run(enricher.enrich_leadership("acme.ai", "Acme", existing, max_calls=2))
    assert tavily_calls == 1
    assert ddg_calls == 1
    assert len(res.leaders) == 1
    assert res.leaders[0].linkedin_url == "https://www.linkedin.com/in/jane-doe-acme/"
    assert res.leaders[0].discovery_method == "duckduckgo"
    assert any("duckduckgo" in w.lower() for w in res.warnings)

    # Full replay must reuse cached search results without calling Tavily/DDG
    replay_settings = Settings(_env_file=None, cache_dir=tmp_path, replay_mode=ReplayMode.FULL)
    replay_enricher = SearchEnricher(replay_settings)
    replayed = asyncio.run(replay_enricher.enrich_leadership("acme.ai", "Acme", existing, max_calls=2))
    assert replayed.leaders[0].linkedin_url == "https://www.linkedin.com/in/jane-doe-acme/"
