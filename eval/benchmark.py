from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lead_enrichment.models import CompanyIntelligence, RunReport


class DomainEvalResult(BaseModel):
    domain: str
    status: str
    overview_keyword_score: float
    icp_keyword_score: float
    leadership_recall: float
    leadership_precision: float
    linkedin_validity_rate: float
    provenance_validity_rate: float
    contact_domain_validity: float
    confidence_score: float
    duration_s: float
    estimated_cost_usd: float | None = None
    domain_accuracy: float


class EvaluationSummary(BaseModel):
    evaluated_domains: int
    overall_accuracy: float
    avg_overview_score: float
    avg_icp_score: float
    avg_leadership_recall: float
    avg_leadership_precision: float
    avg_provenance_validity: float
    resilience_rate: float
    total_duration_s: float = 0.0
    total_llm_calls: int = 0
    total_search_calls: int = 0
    total_estimated_cost_usd: float | None = None
    provider_fallback_domains: int = 0
    domain_results: list[DomainEvalResult] = Field(default_factory=list)


def load_ground_truth(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _keyword_recall(text: str | None, keywords: list[str]) -> float:
    if not text or not keywords:
        return 0.0
    lowered = text.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lowered)
    return round(min(1.0, hits / max(1, min(3, len(keywords)))), 4)


def _leader_matches(extracted_name: str, known_name: str) -> bool:
    ext = extracted_name.lower().strip()
    kn = known_name.lower().strip()
    if kn in ext or ext in kn:
        return True
    # Handle abbreviated last names like "Jordan D" vs "Jordan Dearsley"
    ext_parts = ext.split()
    kn_parts = kn.split()
    return (
        len(ext_parts) >= 2
        and len(kn_parts) >= 2
        and ext_parts[0] == kn_parts[0]
        and kn_parts[1].startswith(ext_parts[1])
    )


def evaluate_results(
    results: list[CompanyIntelligence],
    ground_truth: dict[str, dict[str, Any]],
) -> EvaluationSummary:
    """Measure factual accuracy, precision/recall, evidence validity, cost, and resilience."""
    domain_evals: list[DomainEvalResult] = []
    matched_items: list[CompanyIntelligence] = []

    for item in results:
        ref = ground_truth.get(item.domain)
        if ref is None:
            continue
        matched_items.append(item)

        ov_score = _keyword_recall(item.company_overview, ref.get("overview_keywords", []))
        icp_score = _keyword_recall(item.target_audience_icp, ref.get("icp_keywords", []))

        known_leaders = ref.get("known_leaders", [])
        extracted_names = [m.name for m in item.leadership]
        if known_leaders:
            recall_hits = sum(
                1 for k in known_leaders if any(_leader_matches(name, k) for name in extracted_names)
            )
            lead_recall = round(recall_hits / len(known_leaders), 4)
            if extracted_names:
                prec_hits = sum(
                    1 for name in extracted_names if any(_leader_matches(name, k) for k in known_leaders)
                )
                lead_precision = round(prec_hits / len(extracted_names), 4)
            else:
                lead_precision = 0.0
        else:
            lead_recall = 1.0 if item.leadership else 0.0
            lead_precision = 1.0 if item.leadership else 0.0

        li_members = [m for m in item.leadership if m.linkedin_url]
        li_validity = (
            round(
                sum(1 for m in li_members if "linkedin.com/in/" in (m.linkedin_url or "").lower())
                / len(li_members),
                4,
            )
            if li_members
            else 0.0
        )

        prov_validity = (
            round(sum(1 for p in item.provenance if p.verified) / len(item.provenance), 4)
            if item.provenance
            else 0.0
        )

        allowed_domains = [d.lower() for d in ref.get("expected_email_domains", [item.domain])]
        if item.contact_points:
            valid_emails = sum(
                1
                for c in item.contact_points
                if any(c.email.lower().endswith(f"@{d}") for d in allowed_domains)
            )
            contact_validity = round(valid_emails / len(item.contact_points), 4)
        else:
            contact_validity = 0.0

        lead_f1_like = 0.5 * lead_recall + 0.5 * lead_precision
        domain_acc = round(
            0.30 * ov_score
            + 0.20 * icp_score
            + 0.20 * lead_f1_like
            + 0.15 * prov_validity
            + 0.15 * max(li_validity, contact_validity),
            4,
        )

        domain_evals.append(
            DomainEvalResult(
                domain=item.domain,
                status=item.status,
                overview_keyword_score=ov_score,
                icp_keyword_score=icp_score,
                leadership_recall=lead_recall,
                leadership_precision=lead_precision,
                linkedin_validity_rate=li_validity,
                provenance_validity_rate=prov_validity,
                contact_domain_validity=contact_validity,
                confidence_score=item.confidence_score,
                duration_s=item.telemetry.duration_s,
                estimated_cost_usd=item.telemetry.estimated_cost_usd,
                domain_accuracy=domain_acc,
            )
        )

    n = len(domain_evals)
    if n == 0:
        return EvaluationSummary(
            evaluated_domains=0,
            overall_accuracy=0.0,
            avg_overview_score=0.0,
            avg_icp_score=0.0,
            avg_leadership_recall=0.0,
            avg_leadership_precision=0.0,
            avg_provenance_validity=0.0,
            resilience_rate=0.0,
        )

    resilience = sum(1 for r in results if r.status in ("success", "partial", "failed")) / len(results)
    cost_vals = [
        r.telemetry.estimated_cost_usd
        for r in matched_items
        if r.telemetry.estimated_cost_usd is not None
    ]
    return EvaluationSummary(
        evaluated_domains=n,
        overall_accuracy=round(sum(d.domain_accuracy for d in domain_evals) / n, 4),
        avg_overview_score=round(sum(d.overview_keyword_score for d in domain_evals) / n, 4),
        avg_icp_score=round(sum(d.icp_keyword_score for d in domain_evals) / n, 4),
        avg_leadership_recall=round(sum(d.leadership_recall for d in domain_evals) / n, 4),
        avg_leadership_precision=round(sum(d.leadership_precision for d in domain_evals) / n, 4),
        avg_provenance_validity=round(sum(d.provenance_validity_rate for d in domain_evals) / n, 4),
        resilience_rate=round(resilience, 4),
        total_duration_s=round(sum(r.telemetry.duration_s for r in matched_items), 3),
        total_llm_calls=sum(r.telemetry.llm_calls for r in matched_items),
        total_search_calls=sum(r.telemetry.search_calls for r in matched_items),
        total_estimated_cost_usd=round(sum(cost_vals), 8) if cost_vals else None,
        provider_fallback_domains=sum(
            1 for r in matched_items if r.telemetry.llm_provider_used == "groq"
        ),
        domain_results=domain_evals,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate lead enrichment JSON output against ground truth")
    parser.add_argument("--input", type=Path, default=Path("output/output.json"))
    parser.add_argument("--ground-truth", type=Path, default=Path("eval/ground_truth.json"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = RunReport.model_validate_json(args.input.read_text(encoding="utf-8"))
    gt = load_ground_truth(args.ground_truth)
    summary = evaluate_results(report.results, gt)
    payload = summary.model_dump_json(indent=2)
    print(payload)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
