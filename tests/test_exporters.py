import csv
import json
from pathlib import Path

from lead_enrichment.exporters import export_csv, export_html_report, export_json
from lead_enrichment.models import (
    CompanyIntelligence,
    ConfidenceBreakdown,
    ContactPoint,
    DomainTelemetry,
    FieldProvenance,
    LeadershipMember,
)
from lead_enrichment.telemetry import build_run_report


def _sample_results() -> list[CompanyIntelligence]:
    return [
        CompanyIntelligence(
            domain="acme.ai",
            normalized_url="https://acme.ai",
            status="success",
            company_name="Acme <script>alert(1)</script>",
            company_overview="Acme builds APIs. Teams ship faster.",
            target_audience_icp="Backend developers",
            contact_points=[
                ContactPoint(
                    email="hello@acme.ai",
                    label="general",
                    source_url="https://acme.ai/contact",
                    supporting_excerpt="hello@acme.ai",
                    verified=True,
                )
            ],
            leadership=[
                LeadershipMember(
                    name="Jane Doe",
                    role="CEO",
                    linkedin_url="https://www.linkedin.com/in/janedoe/",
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
                    supporting_excerpt="Acme builds APIs.",
                    verified=True,
                    verification_method="exact_substring",
                )
            ],
            confidence_score=0.92,
            confidence_breakdown=ConfidenceBreakdown(
                completeness_score=1.0,
                reliability_score=0.8222,
                final_score=0.92,
            ),
            telemetry=DomainTelemetry(
                duration_s=2.4,
                pages_attempted=3,
                pages_succeeded=3,
                raw_html_tokens=4000,
                cleaned_markdown_tokens=400,
                token_savings_pct=90.0,
                llm_calls=1,
                llm_provider_used="gemini",
                input_tokens=500,
                output_tokens=150,
                estimated_cost_usd=0.000525,
                search_calls=0,
            ),
        ),
        CompanyIntelligence(
            domain="broken.test",
            normalized_url="https://broken.test",
            status="failed",
            confidence_score=0.0,
            telemetry=DomainTelemetry(duration_s=0.4),
            errors=["Homepage timeout"],
        ),
    ]


def test_exporters_write_valid_json_csv_and_escaped_html(tmp_path: Path) -> None:
    report = build_run_report(_sample_results(), replay_mode="off")
    assert report.run_metadata.total_domains == 2
    assert report.run_metadata.succeeded == 1
    assert report.run_metadata.failed == 1
    assert report.run_metadata.total_input_tokens == 500
    assert report.run_metadata.total_output_tokens == 150

    json_path = export_json(report, tmp_path / "output.json")
    csv_path = export_csv(report, tmp_path / "output.csv")
    html_path = export_html_report(report, tmp_path / "report.html")

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["run_metadata"]["total_domains"] == 2
    assert len(parsed["results"]) == 2

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["domain"] == "acme.ai"
    assert "hello@acme.ai" in rows[0]["contact_emails"]
    assert "Jane Doe" in rows[0]["leadership_summary"]

    html_text = html_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "acme.ai" in html_text
    assert "broken.test" in html_text


def test_exporters_block_javascript_href_and_csv_formula_injection(tmp_path: Path) -> None:
    evil = CompanyIntelligence(
        domain="evil.test",
        normalized_url="https://evil.test",
        status="partial",
        company_name="=CMD('calc')",
        company_overview="+1+1",
        target_audience_icp="@SUM(A1:A2)",
        contact_points=[
            ContactPoint(
                email="hi@evil.test",
                label="general",
                source_url="javascript:alert(1)",
                supporting_excerpt="hi@evil.test",
                verified=True,
            )
        ],
        confidence_score=0.4,
        telemetry=DomainTelemetry(duration_s=0.5),
    )
    report = build_run_report([evil], replay_mode="off")
    csv_path = export_csv(report, tmp_path / "out.csv")
    html_path = export_html_report(report, tmp_path / "rep.html")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["company_name"].startswith("'=")
    assert row["company_overview"].startswith("'+")
    assert row["target_audience_icp"].startswith("'@")

    html_text = html_path.read_text(encoding="utf-8")
    assert "javascript:alert(1)" not in html_text
