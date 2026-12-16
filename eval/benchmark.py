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
    linkedin_validity_rate: float
    provenance_validity_rate: float
    contact_domain_validity: float
    confidence_score: float
    domain_accuracy: float


class EvaluationSummary(BaseModel):
    evaluated_domains: int
    overall_accuracy: float
    avg_overview_score: float
    avg_icp_score: float
    avg_leadership_recall: float
    avg_provenance_validity: float
    resilience_rate: float
    domain_results: list[DomainEvalResult] = Field(default_factory=list)


def load_ground_truth(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _keyword_recall(text: str | None, keywords: list[str]) -> float:
    if not text or not keywords:
        return 0.0
    lowered = text.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lowered)
    return round(min(1.0, hits / max(1, min(3, len(keywords)))), 4)


def evaluate_results(
    results: list[CompanyIntelligence],
    ground_truth: dict[str, dict[str, Any]],
) -> EvaluationSummary:
    """Measure factual accuracy, evidence validity, leadership recall, and resilience."""
    domain_evals: list[DomainEvalResult] = []

    for item in results:
        ref = ground_truth.get(item.domain)
        if ref is None:
            continue

        ov_score = _keyword_recall(item.company_overview, ref.get("overview_keywords", []))
        icp_score = _keyword_recall(item.target_audience_icp, ref.get("icp_keywords", []))

        known_leaders = [k.lower() for k in ref.get("known_leaders", [])]
        extracted_names = [m.name.lower() for m in item.leadership]
        if known_leaders:
            hits = sum(
                1 for k in known_leaders if any(k in name or name in k for name in extracted_names)
            )
            lead_recall = round(hits / len(known_leaders), 4)
        else:
            lead_recall = 1.0 if item.leadership else 0.0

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

        domain_acc = round(
            0.30 * ov_score
            + 0.20 * icp_score
            + 0.20 * lead_recall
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
                linkedin_validity_rate=li_validity,
                provenance_validity_rate=prov_validity,
                contact_domain_validity=contact_validity,
                confidence_score=item.confidence_score,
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
            avg_provenance_validity=0.0,
            resilience_rate=0.0,
        )

    resilience = sum(1 for r in results if r.status in ("success", "partial", "failed")) / len(results)
    return EvaluationSummary(
        evaluated_domains=n,
        overall_accuracy=round(sum(d.domain_accuracy for d in domain_evals) / n, 4),
        avg_overview_score=round(sum(d.overview_keyword_score for d in domain_evals) / n, 4),
        avg_icp_score=round(sum(d.icp_keyword_score for d in domain_evals) / n, 4),
        avg_leadership_recall=round(sum(d.leadership_recall for d in domain_evals) / n, 4),
        avg_provenance_validity=round(sum(d.provenance_validity_rate for d in domain_evals) / n, 4),
        resilience_rate=round(resilience, 4),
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
