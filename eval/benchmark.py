from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from lead_enrichment.config import deduplicate_domains, normalize_domain
from lead_enrichment.models import (
    CompanyIntelligence,
    FieldProvenance,
    LeadershipMember,
    RunReport,
)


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
    domain_benchmark_score: float


class EvaluationSummary(BaseModel):
    evaluated_domains: int
    weighted_benchmark_score: float
    avg_overview_score: float
    avg_icp_score: float
    avg_leadership_recall: float
    avg_leadership_precision: float
    avg_linkedin_validity: float
    avg_contact_validity: float
    avg_provenance_validity: float
    input_to_output_completion_rate: float
    successful_enrichment_rate: float
    partial_recovery_rate: float
    failure_rate: float
    unhandled_exception_rate: float
    total_duration_s: float = 0.0
    total_llm_calls: int = 0
    total_search_calls: int = 0
    total_estimated_cost_usd: float | None = None
    provider_fallback_domains: int = 0
    total_llm_attempts: int = 0
    total_llm_failures: int = 0
    total_search_attempts: int = 0
    usage_incomplete: bool = False
    domain_results: list[DomainEvalResult] = Field(default_factory=list)


def load_ground_truth(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _keyword_recall(text: str | None, keywords: list[str]) -> float:
    if not text or not keywords:
        return 0.0
    words = re.findall(r"[a-z0-9]+", text.casefold())

    def present(phrase: str) -> bool:
        terms = re.findall(r"[a-z0-9]+", phrase.casefold())
        return bool(terms) and any(
            all(
                word == term or (len(term) >= 3 and word.startswith(term))
                for word, term in zip(words[i:], terms, strict=False)
            )
            for i in range(len(words) - len(terms) + 1)
        )

    return round(sum(present(kw) for kw in keywords) / len(keywords), 4)


def _leader_matches(extracted_name: str, known_name: str) -> bool:
    """Require the complete reference name. An initial is an unresolved identity."""
    ext = re.findall(r"[^\W_]+", extracted_name.casefold())
    ref = re.findall(r"[^\W_]+", known_name.casefold())
    return len(ref) >= 2 and ext == ref


def validate_linkedin_identity(
    member: LeadershipMember,
    known_leaders: list[str],
    provenance: list[FieldProvenance] | None = None,
) -> bool:
    """Validate LinkedIn /in/ profile URL, known-leader match, and handle/evidence identity."""
    if not member.verified or not member.linkedin_url:
        return False
    parsed = urlparse(member.linkedin_url.strip())
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if host != "linkedin.com" and not host.endswith(".linkedin.com"):
        return False
    path_parts = [p for p in parsed.path.split("/") if p]
    if len(path_parts) != 2 or path_parts[0].lower() != "in":
        return False
    handle = path_parts[1].lower()
    if not handle or handle in ("dir", "pub", "company"):
        return False

    matches_person = (
        any(_leader_matches(member.name, k) for k in known_leaders) if known_leaders else True
    )
    if not matches_person:
        return False

    name_tokens = [t for t in re.findall(r"[a-z0-9]+", member.name.lower()) if len(t) >= 2]
    slug_compact = re.sub(r"[^a-z0-9]", "", handle)
    if not name_tokens or not slug_compact:
        return False

    if len(name_tokens) >= 2 and all(tok in slug_compact for tok in name_tokens):
        return True

    # Alias handles require a matching profile URL and explicit name evidence.
    sources = [(member.source_url, member.supporting_excerpt)]
    sources += [
        (p.source_url, p.supporting_excerpt)
        for p in provenance or []
        if p.field_name == "leadership" and p.verified
    ]
    return any(
        src.rstrip("/").casefold() == member.linkedin_url.rstrip("/").casefold()
        and all(re.search(rf"\b{re.escape(tok)}\b", text.casefold()) for tok in name_tokens)
        for src, text in sources
    )


def evaluate_results(
    results: list[CompanyIntelligence],
    ground_truth: dict[str, dict[str, Any]],
    expected_input_domains: int | None = None,
    requested_domains: Sequence[str] | None = None,
) -> EvaluationSummary:
    """Measure weighted benchmark scores, separated LinkedIn/contact validity, and true resilience rates."""
    domain_evals: list[DomainEvalResult] = []
    matched_items: list[CompanyIntelligence] = []
    seen_eval_domains: set[str] = set()

    for item in results:
        norm_dom = normalize_domain(item.domain) or item.domain
        if norm_dom in seen_eval_domains:
            continue
        ref = ground_truth.get(norm_dom)
        if ref is None:
            continue
        seen_eval_domains.add(norm_dom)
        matched_items.append(item)

        ov_score = _keyword_recall(item.company_overview, ref.get("overview_keywords", []))
        icp_score = _keyword_recall(item.target_audience_icp, ref.get("icp_keywords", []))

        known_leaders = ref.get("known_leaders", [])
        extracted_names = [m.name for m in item.leadership if m.verified]
        if known_leaders:
            recall_hits = sum(
                1
                for k in known_leaders
                if any(_leader_matches(name, k) for name in extracted_names)
            )
            lead_recall = round(recall_hits / len(known_leaders), 4)
            if extracted_names:
                prec_hits = sum(
                    1
                    for name in extracted_names
                    if any(_leader_matches(name, k) for k in known_leaders)
                )
                lead_precision = round(prec_hits / len(item.leadership), 4)
            else:
                lead_precision = 0.0
        else:
            lead_recall = 1.0 if item.leadership else 0.0
            lead_precision = 1.0 if item.leadership else 0.0

        li_members = [m for m in item.leadership if m.linkedin_url]
        if li_members:
            valid_li = sum(
                1
                for m in li_members
                if validate_linkedin_identity(m, known_leaders, provenance=item.provenance)
            )
            li_validity = round(valid_li / len(li_members), 4)
        else:
            li_validity = 0.0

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
        domain_score = round(
            0.25 * ov_score
            + 0.20 * icp_score
            + 0.20 * lead_f1_like
            + 0.15 * prov_validity
            + 0.10 * li_validity
            + 0.10 * contact_validity,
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
                domain_benchmark_score=domain_score,
            )
        )

    n = len(domain_evals)
    total_out = len(results)
    unique_output_domains = {
        normalize_domain(r.domain) for r in results if normalize_domain(r.domain)
    }
    if requested_domains is not None:
        unique_requested = set(deduplicate_domains(list(requested_domains)))
        completion_rate = (
            round(len(unique_output_domains & unique_requested) / len(unique_requested), 4)
            if unique_requested
            else 0.0
        )
    else:
        expected_total = (
            expected_input_domains
            if expected_input_domains and expected_input_domains > 0
            else max(1, len(unique_output_domains))
        )
        completion_rate = round(min(1.0, len(unique_output_domains) / expected_total), 4)

    if n == 0 or total_out == 0:
        return EvaluationSummary(
            evaluated_domains=0,
            weighted_benchmark_score=0.0,
            avg_overview_score=0.0,
            avg_icp_score=0.0,
            avg_leadership_recall=0.0,
            avg_leadership_precision=0.0,
            avg_linkedin_validity=0.0,
            avg_contact_validity=0.0,
            avg_provenance_validity=0.0,
            input_to_output_completion_rate=0.0,
            successful_enrichment_rate=0.0,
            partial_recovery_rate=0.0,
            failure_rate=0.0,
            unhandled_exception_rate=0.0,
        )

    cost_vals = [
        r.telemetry.estimated_cost_usd
        for r in matched_items
        if r.telemetry.estimated_cost_usd is not None
    ]
    return EvaluationSummary(
        evaluated_domains=n,
        weighted_benchmark_score=round(sum(d.domain_benchmark_score for d in domain_evals) / n, 4),
        avg_overview_score=round(sum(d.overview_keyword_score for d in domain_evals) / n, 4),
        avg_icp_score=round(sum(d.icp_keyword_score for d in domain_evals) / n, 4),
        avg_leadership_recall=round(sum(d.leadership_recall for d in domain_evals) / n, 4),
        avg_leadership_precision=round(sum(d.leadership_precision for d in domain_evals) / n, 4),
        avg_linkedin_validity=round(sum(d.linkedin_validity_rate for d in domain_evals) / n, 4),
        avg_contact_validity=round(sum(d.contact_domain_validity for d in domain_evals) / n, 4),
        avg_provenance_validity=round(sum(d.provenance_validity_rate for d in domain_evals) / n, 4),
        input_to_output_completion_rate=completion_rate,
        successful_enrichment_rate=round(
            sum(1 for r in results if r.status == "success") / total_out, 4
        ),
        partial_recovery_rate=round(
            sum(1 for r in results if r.status == "partial") / total_out, 4
        ),
        failure_rate=round(sum(1 for r in results if r.status == "failed") / total_out, 4),
        unhandled_exception_rate=round(
            sum(1 for r in results if any("unhandled" in e.lower() for e in r.errors)) / total_out,
            4,
        ),
        total_duration_s=round(sum(r.telemetry.duration_s for r in matched_items), 3),
        total_llm_calls=sum(r.telemetry.llm_calls for r in matched_items),
        total_search_calls=sum(r.telemetry.search_calls for r in matched_items),
        total_estimated_cost_usd=round(sum(cost_vals), 8) if cost_vals else None,
        total_llm_attempts=sum(r.telemetry.llm_attempts for r in matched_items),
        total_llm_failures=sum(r.telemetry.llm_failures for r in matched_items),
        total_search_attempts=sum(r.telemetry.search_attempts for r in matched_items),
        usage_incomplete=any(r.telemetry.usage_incomplete for r in matched_items),
        provider_fallback_domains=sum(r.telemetry.llm_fallback_used for r in matched_items),
        domain_results=domain_evals,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate lead enrichment JSON output against ground truth"
    )
    parser.add_argument("--input", type=Path, default=Path("output/output.json"))
    parser.add_argument("--ground-truth", type=Path, default=Path("eval/ground_truth.json"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--domains", nargs="+", help="Expected company domains for completion checks"
    )
    parser.add_argument(
        "--require-success", action="store_true", help="Fail on missing or unsuccessful domains"
    )
    args = parser.parse_args()

    report = RunReport.model_validate_json(args.input.read_text(encoding="utf-8"))
    gt = load_ground_truth(args.ground_truth)
    summary = evaluate_results(
        report.results,
        gt,
        expected_input_domains=report.run_metadata.total_domains,
        requested_domains=args.domains,
    )
    payload = summary.model_dump_json(indent=2)
    print(payload)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    if args.require_success and (
        summary.input_to_output_completion_rate != 1.0 or summary.successful_enrichment_rate != 1.0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
