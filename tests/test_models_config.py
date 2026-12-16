import pytest
from pydantic import ValidationError

from lead_enrichment.config import (
    ReplayMode,
    Settings,
    deduplicate_domains,
    estimate_cost_usd,
    normalize_domain,
)
from lead_enrichment.models import (
    CompanyIntelligence,
    ConfidenceBreakdown,
    ContactPoint,
    DomainTelemetry,
    FieldProvenance,
    LeadershipMember,
)


def test_normalize_and_deduplicate_domains() -> None:
    raw = [
        "https://www.Postman.com/pricing?ref=1",
        "postman.com/",
        "HTTP://supabase.com",
        "vapi.ai",
        "  ",
    ]
    assert normalize_domain(raw[0]) == "postman.com"
    assert normalize_domain(raw[2]) == "supabase.com"
    assert normalize_domain("https://user:pass@www.postman.com:8443/docs") == "postman.com"
    assert deduplicate_domains(raw) == ["postman.com", "supabase.com", "vapi.ai"]


def test_is_safe_public_hostname_blocks_private_and_loopback_ips() -> None:
    from lead_enrichment.config import is_safe_public_hostname

    assert is_safe_public_hostname("postman.com") is True
    assert is_safe_public_hostname("localhost") is False
    assert is_safe_public_hostname("127.0.0.1") is False
    assert is_safe_public_hostname("169.254.169.254") is False
    assert is_safe_public_hostname("10.0.0.1") is False
    assert is_safe_public_hostname("192.168.1.5") is False


def test_telemetry_allows_none_tokens_without_fabrication() -> None:
    telemetry = DomainTelemetry(duration_s=1.25)
    assert telemetry.input_tokens is None
    assert telemetry.output_tokens is None
    assert telemetry.estimated_cost_usd is None
    assert telemetry.budget_exhausted is False


def test_estimate_cost_usd_returns_none_when_tokens_missing() -> None:
    assert estimate_cost_usd("gemini-3.8-flash", None, 100) is None
    assert estimate_cost_usd("gemini-3.8-flash", 100, None) is None
    cost = estimate_cost_usd("gemini-3.8-flash", 1_000_000, 1_000_000)
    assert cost == 4.5


def test_settings_defaults_and_replay_enum() -> None:
    settings = Settings(_env_file=None)
    assert settings.max_concurrency == 3
    assert settings.max_pages_per_domain == 6
    assert settings.max_extract_retries == 2
    assert settings.max_search_calls == 4
    assert settings.max_tokens_per_domain == 60_000
    assert settings.domain_timeout_s == 120.0
    assert settings.replay_mode == ReplayMode.OFF


def test_company_intelligence_confidence_bounds() -> None:
    breakdown = ConfidenceBreakdown(
        completeness_score=0.8,
        reliability_score=0.9,
        final_score=0.845,
    )
    intel = CompanyIntelligence(
        domain="acme.ai",
        normalized_url="https://acme.ai",
        status="success",
        company_name="Acme",
        company_overview="Acme builds APIs. It serves developers.",
        target_audience_icp="Backend developers",
        contact_points=[
            ContactPoint(
                email="hello@acme.ai",
                label="general",
                source_url="https://acme.ai/contact",
                supporting_excerpt="Contact us at hello@acme.ai",
                verified=True,
            )
        ],
        leadership=[
            LeadershipMember(
                name="Jane Doe",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/janedoe",
                source_url="https://acme.ai/about",
                supporting_excerpt="Jane Doe, CEO",
                discovery_method="website",
                verified=True,
            )
        ],
        provenance=[
            FieldProvenance(
                field_name="company_overview",
                value_summary="Acme builds APIs.",
                source_url="https://acme.ai",
                supporting_excerpt="Acme builds APIs for backend teams.",
                verified=True,
                verification_method="exact_substring",
            )
        ],
        confidence_score=0.845,
        confidence_breakdown=breakdown,
        telemetry=DomainTelemetry(duration_s=2.0),
    )
    assert intel.confidence_score == 0.845

    with pytest.raises(ValidationError):
        CompanyIntelligence(
            domain="acme.ai",
            normalized_url="https://acme.ai",
            status="success",
            confidence_score=1.5,
            confidence_breakdown=breakdown,
            telemetry=DomainTelemetry(duration_s=1.0),
        )
