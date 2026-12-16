from lead_enrichment.cleaner import clean_html
from lead_enrichment.llm import ExtractedContactDraft, ExtractedIntelDraft, ExtractedLeaderDraft
from lead_enrichment.models import DomainTelemetry, FieldProvenance
from lead_enrichment.verifier import verify_and_score


def test_verifier_drops_hallucinated_email_and_clears_unverified_linkedin() -> None:
    page = clean_html(
        "https://acme.ai",
        (
            "<html><body><main><h1>Acme</h1>"
            "<p>Acme builds billing APIs for SaaS startups. Jane Doe is CEO.</p>"
            "<a href='mailto:support@acme.ai'>Support</a>"
            "</main></body></html>"
        ),
    )
    draft = ExtractedIntelDraft(
        company_name="Acme",
        company_overview="Acme builds billing APIs. It serves SaaS startups.",
        target_audience_icp="SaaS startups",
        contact_points=[
            ExtractedContactDraft(
                email="support@acme.ai",
                label="support",
                source_url="https://acme.ai",
                supporting_excerpt="support@acme.ai",
            ),
            ExtractedContactDraft(
                email="hallucinated@acme.ai",
                label="sales",
                source_url="https://acme.ai",
                supporting_excerpt="sales@acme.ai",
            ),
        ],
        leadership=[
            ExtractedLeaderDraft(
                name="Jane Doe",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/fake-jane/",
                source_url="https://acme.ai",
                supporting_excerpt="Jane Doe is CEO.",
            ),
            ExtractedLeaderDraft(
                name="Ghost Person",
                role="CTO",
                linkedin_url="https://www.linkedin.com/in/ghost/",
                source_url="https://acme.ai",
                supporting_excerpt="Ghost Person is CTO.",
            ),
        ],
        provenance=[
            FieldProvenance(
                field_name="company_overview",
                value_summary="Acme builds billing APIs.",
                source_url="https://acme.ai",
                supporting_excerpt="Acme builds billing APIs for SaaS startups.",
                verified=False,
                verification_method="pending",
            ),
            FieldProvenance(
                field_name="target_audience_icp",
                value_summary="SaaS startups",
                source_url="https://acme.ai",
                supporting_excerpt="Invented excerpt not on page",
                verified=False,
                verification_method="pending",
            ),
        ],
    )
    telemetry = DomainTelemetry(duration_s=1.0)
    res = verify_and_score(
        domain="acme.ai",
        normalized_url="https://acme.ai",
        pages=[page],
        draft=draft,
        search_leaders=[],
        search_snippets=[],
        telemetry=telemetry,
        errors=[],
        home_succeeded=True,
    )

    assert [c.email for c in res.contact_points] == ["support@acme.ai"]
    assert len(res.leadership) == 1
    assert res.leadership[0].name == "Jane Doe"
    assert res.leadership[0].linkedin_url is None
    assert res.provenance[0].verified is True
    assert res.provenance[1].verified is False
    assert res.confidence_breakdown.completeness_score > 0.0
    assert res.confidence_breakdown.reliability_score < 1.0
    assert res.confidence_score == round(
        0.55 * res.confidence_breakdown.completeness_score
        + 0.45 * res.confidence_breakdown.reliability_score,
        4,
    )


def test_verifier_recovers_deterministic_emails_when_llm_fails() -> None:
    page = clean_html(
        "https://acme.ai/contact",
        "<html><body><main><a href='mailto:hello@acme.ai'>Email</a></main></body></html>",
    )
    res = verify_and_score(
        domain="acme.ai",
        normalized_url="https://acme.ai",
        pages=[page],
        draft=None,
        search_leaders=[],
        search_snippets=[],
        telemetry=DomainTelemetry(duration_s=1.0),
        errors=["LLM quota exceeded"],
        home_succeeded=True,
    )
    assert res.status == "partial"
    assert [c.email for c in res.contact_points] == ["hello@acme.ai"]
    assert res.confidence_breakdown.completeness_score < 0.3


def test_verifier_marks_failed_when_nothing_recovered() -> None:
    res = verify_and_score(
        domain="acme.ai",
        normalized_url="https://acme.ai",
        pages=[],
        draft=None,
        search_leaders=[],
        search_snippets=[],
        telemetry=DomainTelemetry(duration_s=0.5),
        errors=["Blocked 403"],
        home_succeeded=False,
    )
    assert res.status == "failed"
    assert res.confidence_score == 0.0


def test_verifier_rejects_unverified_search_leader_not_in_corpus() -> None:
    from lead_enrichment.models import LeadershipMember

    page = clean_html("https://vapi.ai", "<html><body><main><p>Vapi builds voice AI.</p></main></body></html>")
    unverified_search_leader = LeadershipMember(
        name="John Smith",
        role="Owner",
        linkedin_url="https://www.linkedin.com/in/john-smith-bakery/",
        source_url="https://www.linkedin.com/in/john-smith-bakery/",
        supporting_excerpt="Artisan baker at Smith Bakery",
        discovery_method="tavily",
        verified=False,
    )
    res = verify_and_score(
        domain="vapi.ai",
        normalized_url="https://vapi.ai",
        pages=[page],
        draft=None,
        search_leaders=[unverified_search_leader],
        search_snippets=[],
        telemetry=DomainTelemetry(duration_s=0.5),
        errors=[],
        home_succeeded=True,
    )
    assert res.leadership == []


def test_verifier_accepts_leaders_and_provenance_from_json_ld() -> None:
    page = clean_html(
        "https://postman.com",
        (
            "<html><head>"
            '<script type="application/ld+json">'
            '{"@type":"Organization","name":"Postman","founder":[{"@type":"Person","name":"Abhinav Asthana"}]}'
            "</script></head>"
            "<body><main><p>Postman is an API platform for developers.</p></main></body></html>"
        ),
    )
    draft = ExtractedIntelDraft(
        company_name="Postman",
        company_overview="Postman is an API platform. Teams collaborate on APIs.",
        target_audience_icp="Developers",
        leadership=[
            ExtractedLeaderDraft(
                name="Abhinav Asthana",
                role="Founder",
                source_url="https://postman.com",
                supporting_excerpt='"name": "Abhinav Asthana"',
            )
        ],
        provenance=[
            FieldProvenance(
                field_name="leadership",
                value_summary="Abhinav Asthana",
                source_url="https://postman.com",
                supporting_excerpt='"founder": [{"@type": "Person", "name": "Abhinav Asthana"}]',
                verified=False,
                verification_method="pending",
            )
        ],
    )
    res = verify_and_score(
        domain="postman.com",
        normalized_url="https://postman.com",
        pages=[page],
        draft=draft,
        search_leaders=[],
        search_snippets=[],
        telemetry=DomainTelemetry(duration_s=1.0),
        errors=[],
        home_succeeded=True,
    )
    assert len(res.leadership) == 1
    assert res.leadership[0].name == "Abhinav Asthana"
    assert res.provenance[0].verified is True
    assert not any("Abhinav Asthana" in w for w in res.telemetry.warnings)


def test_verifier_calibrates_confidence_below_one_without_executive_or_when_errors_occur() -> None:
    page = clean_html(
        "https://acme.ai",
        (
            "<html><body><main>"
            "<p>Acme builds developer tools for API testing.</p>"
            "<p>Built for engineering teams.</p>"
            "<p>Tracy Lane, General Counsel</p>"
            "<a href='mailto:legal@acme.ai'>legal@acme.ai</a>"
            "<a href='https://www.linkedin.com/in/tracy-lane/'>LinkedIn</a>"
            "</main></body></html>"
        ),
    )
    draft = ExtractedIntelDraft(
        company_name="Acme",
        company_overview="Acme builds developer tools. It helps engineering teams.",
        target_audience_icp="Engineering teams",
        contact_points=[
            ExtractedContactDraft(
                email="legal@acme.ai",
                label="other",
                source_url="https://acme.ai",
                supporting_excerpt="legal@acme.ai",
            )
        ],
        leadership=[
            ExtractedLeaderDraft(
                name="Tracy Lane",
                role="General Counsel",
                linkedin_url="https://www.linkedin.com/in/tracy-lane/",
                source_url="https://acme.ai",
                supporting_excerpt="Tracy Lane, General Counsel",
            )
        ],
        provenance=[
            FieldProvenance(
                field_name="company_overview",
                value_summary="Developer tools",
                source_url="https://acme.ai",
                supporting_excerpt="Acme builds developer tools for API testing.",
                verified=False,
                verification_method="pending",
            )
        ],
    )
    res = verify_and_score(
        domain="acme.ai",
        normalized_url="https://acme.ai",
        pages=[page, page.model_copy(update={"url": "https://acme.ai/pricing"}), page.model_copy(update={"url": "https://acme.ai/about"})],
        draft=draft,
        search_leaders=[],
        search_snippets=[],
        telemetry=DomainTelemetry(duration_s=1.0),
        errors=["Gemini 429 fallback to Groq"],
        home_succeeded=True,
    )
    # Without an executive/founder and with fallback errors, confidence must NOT inflate to 1.0
    assert res.confidence_score < 0.92
    assert res.confidence_breakdown.completeness_score < 1.0
    assert res.confidence_breakdown.reliability_score < 1.0


def test_verifier_enforces_source_specific_provenance_and_role_corroboration() -> None:
    home = clean_html(
        "https://acme.ai",
        "<html><body><main><p>Acme builds APIs. Jane Doe is mentioned in passing.</p></main></body></html>",
    )
    pricing = clean_html(
        "https://acme.ai/pricing",
        "<html><body><main><p>Simple transparent pricing for teams.</p></main></body></html>",
    )
    draft = ExtractedIntelDraft(
        company_name="Acme",
        company_overview="Acme builds APIs. Simple.",
        target_audience_icp="Teams",
        leadership=[
            ExtractedLeaderDraft(
                name="Jane Doe",
                role="Chief Executive Officer",
                source_url="https://acme.ai",
                supporting_excerpt="Jane Doe is mentioned in passing.",
            )
        ],
        provenance=[
            # Excerpt exists on home, NOT on cited pricing page -> must NOT verify!
            FieldProvenance(
                field_name="company_overview",
                value_summary="Acme builds APIs.",
                source_url="https://acme.ai/pricing",
                supporting_excerpt="Acme builds APIs.",
                verified=False,
                verification_method="pending",
            )
        ],
    )
    res = verify_and_score(
        domain="acme.ai",
        normalized_url="https://acme.ai",
        pages=[home, pricing],
        draft=draft,
        search_leaders=[],
        search_snippets=[],
        telemetry=DomainTelemetry(duration_s=1.0),
        errors=[],
        home_succeeded=True,
    )
    assert res.provenance[0].verified is False
    assert res.provenance[0].verification_method == "source_url_mismatch"
    assert res.leadership[0].verified is False


def test_verifier_requires_name_and_role_cooccurrence_in_evidence() -> None:
    team_page = clean_html(
        "https://acme.ai/team",
        (
            "<html><body><main>"
            "<p>Jane Doe presented at our annual customer summit in Chicago last autumn.</p>"
            "<p>" + ("Platform release notes and architecture milestones. " * 12) + "</p>"
            "<p>John Smith serves as Chief Executive Officer at Acme.</p>"
            "</main></body></html>"
        ),
    )
    draft = ExtractedIntelDraft(
        company_name="Acme",
        company_overview="Acme builds software platforms.",
        target_audience_icp="Engineering teams",
        leadership=[
            ExtractedLeaderDraft(
                name="Jane Doe",
                role="Chief Executive Officer",
                source_url="https://acme.ai/team",
                supporting_excerpt="Jane Doe presented at our annual customer summit",
            ),
            ExtractedLeaderDraft(
                name="John Smith",
                role="Chief Executive Officer",
                source_url="https://acme.ai/team",
                supporting_excerpt="John Smith serves as Chief Executive Officer at Acme.",
            ),
        ],
    )
    res = verify_and_score(
        domain="acme.ai",
        normalized_url="https://acme.ai",
        pages=[team_page],
        draft=draft,
        search_leaders=[],
        search_snippets=[],
        telemetry=DomainTelemetry(duration_s=1.0),
        errors=[],
        home_succeeded=True,
    )
    by_name = {m.name: m for m in res.leadership}
    assert by_name["Jane Doe"].verified is False
    assert by_name["John Smith"].verified is True
