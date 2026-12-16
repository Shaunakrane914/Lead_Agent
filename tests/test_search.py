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


def test_parse_linkedin_title() -> None:
    name, role = parse_linkedin_title("Paul Copplestone - CEO - Supabase | LinkedIn")
    assert name == "Paul Copplestone"
    assert role == "CEO"
    url_name, url_role = parse_linkedin_title("https://www.linkedin.com/in/paulcopplestone")
    assert url_name is None and url_role is None


def test_search_extracts_name_from_content_heading_and_filters_activity_noise(tmp_path: Path) -> None:
    async def real_tavily_style(query: str) -> list[SearchSnippet]:
        return [
            SearchSnippet(
                title="https://www.linkedin.com/in/nikhilro",
                url="https://www.linkedin.com/in/nikhilro",
                content="# Nikhil Gupta\n## Experience\n- Founder, CTO at Vapi (YC W21) (Jan 2023 to present)",
                provider="tavily",
            ),
            SearchSnippet(
                title="https://www.linkedin.com/in/kishorkumar-patel-268301282",
                url="https://www.linkedin.com/in/kishorkumar-patel-268301282",
                content="# Kishorkumar Patel\nHeadline: Chief Executive Officer at Vapi\nLocation: Vapi, Gujarat, India\n## Experience\n- Chief Executive Officer at Vapi",
                provider="tavily",
            ),
            SearchSnippet(
                title="https://www.linkedin.com/in/ha774n",
                url="https://www.linkedin.com/in/ha774n",
                content="# Hassan A\n## Recent Activity\n- Liked By: The leading voice AI platform runs 0.1% of the world's call minutes. Nikhil Gupta, Vapi's CTO...",
                provider="tavily",
            ),
        ]

    settings = Settings(_env_file=None, tavily_api_key="t", cache_dir=tmp_path)
    enricher = SearchEnricher(settings, tavily_caller=real_tavily_style)
    res = asyncio.run(enricher.enrich_leadership("vapi.ai", "Vapi", [], max_calls=2))
    names = [m.name for m in res.leaders]
    assert "Nikhil Gupta" in names
    assert all(not n.startswith("http") for n in names)
    assert "Hassan A" not in names
    assert "Kishorkumar Patel" not in names


def test_search_rejects_former_employee_and_non_leader_and_runs_founder_search_when_only_counsel_found(
    tmp_path: Path,
) -> None:
    async def tavily_mixed(query: str) -> list[SearchSnippet]:
        if "Tracy Lane" in query:
            return [
                SearchSnippet(
                    title="https://www.linkedin.com/in/tracy-lane-5baa7023",
                    url="https://www.linkedin.com/in/tracy-lane-5baa7023",
                    content="# Tracy Lane\nHeadline: General Counsel at Supabase",
                    provider="tavily",
                )
            ]
        return [
            SearchSnippet(
                title="https://www.linkedin.com/in/paulcopplestone",
                url="https://www.linkedin.com/in/paulcopplestone",
                content="# Paul Copplestone\nHeadline: CEO @ supabase.com\nCurrent role: CEO & Co-Founder\n## Experience\n- CEO & Co-Founder at Supabase (Jan 2020 to present)",
                provider="tavily",
            ),
            SearchSnippet(
                title="https://www.linkedin.com/in/former-dev",
                url="https://www.linkedin.com/in/former-dev",
                content="# Former Dev\n## Experience\n- Software Engineer at Surge AI (Jun 2026 to present)\n- Software Engineer at Supabase (Dec 2024 to Jun 2025)",
                provider="tavily",
            ),
        ]

    settings = Settings(_env_file=None, tavily_api_key="t", cache_dir=tmp_path)
    enricher = SearchEnricher(settings, tavily_caller=tavily_mixed)
    existing = [
        LeadershipMember(
            name="Tracy Lane",
            role="General Counsel",
            linkedin_url=None,
            source_url="https://supabase.com/contact-us",
            discovery_method="website",
            verified=True,
        )
    ]
    res = asyncio.run(enricher.enrich_leadership("supabase.com", "Supabase", existing, max_calls=3))
    names = [m.name for m in res.leaders]
    assert "Tracy Lane" in names
    assert "Paul Copplestone" in names
    assert "Former Dev" not in names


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
