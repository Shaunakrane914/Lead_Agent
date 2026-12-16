from pathlib import Path

from eval.benchmark import evaluate_results, load_ground_truth
from lead_enrichment.models import (
    CompanyIntelligence,
    ConfidenceBreakdown,
    ContactPoint,
    DomainTelemetry,
    FieldProvenance,
    LeadershipMember,
)


def test_ground_truth_covers_mandatory_plus_five_diverse_domains() -> None:
    gt = load_ground_truth(Path("eval/ground_truth.json"))
    assert {"postman.com", "supabase.com", "vapi.ai"}.issubset(gt.keys())
    assert len(gt) >= 8


def test_evaluate_results_distinguishes_accurate_vs_inaccurate_facts() -> None:
    gt = load_ground_truth(Path("eval/ground_truth.json"))
    accurate = CompanyIntelligence(
        domain="postman.com",
        normalized_url="https://postman.com",
        status="success",
        company_name="Postman",
        company_overview="Postman is an API platform for building and testing APIs. It streamlines collaboration across engineering teams.",
        target_audience_icp="Developers, QA engineers, and enterprise API teams",
        contact_points=[
            ContactPoint(
                email="help@postman.com",
                label="support",
                source_url="https://postman.com/contact",
                supporting_excerpt="help@postman.com",
                verified=True,
            )
        ],
        leadership=[
            LeadershipMember(
                name="Abhinav Asthana",
                role="Co-founder & CEO",
                linkedin_url="https://www.linkedin.com/in/abhinavasthana/",
                source_url="https://postman.com/company",
                supporting_excerpt="Abhinav Asthana, Co-founder & CEO",
                discovery_method="website",
                verified=True,
            )
        ],
        provenance=[
            FieldProvenance(
                field_name="company_overview",
                value_summary="API platform",
                source_url="https://postman.com",
                supporting_excerpt="Postman is an API platform",
                verified=True,
                verification_method="exact_substring",
            )
        ],
        confidence_score=0.9,
        confidence_breakdown=ConfidenceBreakdown(
            completeness_score=1.0,
            reliability_score=0.78,
            final_score=0.9,
        ),
        telemetry=DomainTelemetry(duration_s=1.0),
    )

    inaccurate = CompanyIntelligence(
        domain="postman.com",
        normalized_url="https://postman.com",
        status="success",
        company_name="Postman",
        company_overview="Postman delivers physical paper letters via bicycle couriers.",
        target_audience_icp="Residential homeowners",
        contact_points=[],
        leadership=[
            LeadershipMember(
                name="Wrong Person",
                role="CEO",
                linkedin_url=None,
                source_url="https://postman.com",
                verified=True,
            )
        ],
        provenance=[],
        confidence_score=0.8,
        telemetry=DomainTelemetry(duration_s=1.0),
    )

    good_summary = evaluate_results(
        [accurate], {"postman.com": gt["postman.com"]}, expected_input_domains=2
    )
    bad_summary = evaluate_results([inaccurate], {"postman.com": gt["postman.com"]})
    assert good_summary.weighted_benchmark_score > 0.70
    assert bad_summary.weighted_benchmark_score < 0.35
    assert good_summary.avg_leadership_precision == 1.0
    assert bad_summary.avg_leadership_precision == 0.0
    assert good_summary.input_to_output_completion_rate == 0.5
    assert good_summary.successful_enrichment_rate == 1.0
    assert bad_summary.avg_contact_validity == 0.0
    assert good_summary.total_duration_s == 1.0


def test_evaluate_results_separates_failure_rate_and_missing_contacts() -> None:
    gt = load_ground_truth(Path("eval/ground_truth.json"))
    failed_item = CompanyIntelligence(
        domain="postman.com",
        normalized_url="https://postman.com",
        status="failed",
        confidence_score=0.0,
        telemetry=DomainTelemetry(duration_s=0.2),
        errors=["Unhandled domain pipeline error: crash"],
    )
    summary = evaluate_results([failed_item], {"postman.com": gt["postman.com"]})
    assert summary.successful_enrichment_rate == 0.0
    assert summary.failure_rate == 1.0
    assert summary.unhandled_exception_rate == 1.0
