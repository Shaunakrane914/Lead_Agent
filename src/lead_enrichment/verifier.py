from __future__ import annotations

import json
import re
from typing import Any, Literal
from urllib.parse import urlparse, urlunparse

from lead_enrichment.cleaner import CleanedPage
from lead_enrichment.llm import ExtractedIntelDraft
from lead_enrichment.models import (
    CompanyIntelligence,
    ConfidenceBreakdown,
    ContactPoint,
    DomainTelemetry,
    FieldProvenance,
    LeadershipMember,
)
from lead_enrichment.search import SearchSnippet


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _norm_linkedin(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host != "linkedin.com" and not host.endswith(".linkedin.com"):
        return None
    path_lower = parsed.path.lower()
    if not path_lower.startswith("/in/"):
        return None
    handle = path_lower[4:].strip("/")
    if not handle or "/" in handle or handle in ("dir", "pub"):
        return None
    return urlunparse(("https", "www.linkedin.com", f"/in/{handle}/", "", "", ""))


def _infer_email_label(email: str) -> Literal["general", "sales", "support", "press", "security", "other"]:
    local = email.split("@", 1)[0].lower()
    if any(k in local for k in ("support", "help", "care")):
        return "support"
    if any(k in local for k in ("sales", "bizdev", "enterprise", "partners")):
        return "sales"
    if any(k in local for k in ("press", "media", "pr")):
        return "press"
    if any(k in local for k in ("security", "abuse", "privacy", "legal")):
        return "security"
    if any(k in local for k in ("hello", "hi", "info", "contact", "team")):
        return "general"
    return "other"


def _excerpt_matches_corpus(excerpt: str, corpus_texts: list[str]) -> tuple[bool, str]:
    norm_excerpt = _norm_ws(excerpt)
    if len(norm_excerpt) < 4:
        return False, "empty_excerpt"

    for text in corpus_texts:
        if norm_excerpt in text:
            return True, "exact_substring"

    excerpt_words = [w for w in re.findall(r"[a-z0-9]+", norm_excerpt) if len(w) >= 2]
    if len(excerpt_words) >= 3:
        excerpt_set = set(excerpt_words)
        for text in corpus_texts:
            text_words = set(re.findall(r"[a-z0-9]+", text))
            overlap = len(excerpt_set & text_words) / len(excerpt_set)
            if overlap >= 0.75:
                return True, "token_overlap"

    return False, "unverified"


def _name_tokens(name: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) >= 2]


def _name_in_corpus(name: str, corpus_texts: list[str]) -> bool:
    tokens = _name_tokens(name)
    if not tokens:
        return False
    return any(all(re.search(rf"\b{re.escape(tok)}\b", text) for tok in tokens) for text in corpus_texts)


def _json_ld_associates_name_role(
    name: str,
    role: str,
    ld_objects: list[dict[str, Any]],
) -> bool:
    """Verify whether JSON-LD structures link the exact person name with the role/key."""
    tokens = _name_tokens(name)
    if not tokens:
        return False

    def _matches_person_obj(obj: Any, inherited_role: str = "") -> bool:
        if isinstance(obj, list):
            return any(_matches_person_obj(item, inherited_role) for item in obj)
        if not isinstance(obj, dict):
            return False

        obj_name = str(obj.get("name", "")).lower()
        name_hit = bool(obj_name and all(re.search(rf"\b{re.escape(tok)}\b", obj_name) for tok in tokens))
        job_parts = " ".join(
            str(obj.get(k, ""))
            for k in ("jobTitle", "roleName", "title", "description")
            if obj.get(k)
        )
        combined_role_text = _norm_ws(f"{inherited_role} {job_parts}")
        if name_hit and combined_role_text and _role_corroborated_in_text(role, combined_role_text):
            return True

        role_keys = ("founder", "founders", "ceo", "cto", "coo", "cfo", "president", "director", "employee", "member")
        for key, val in obj.items():
            next_role = f"{inherited_role} {key}".strip() if key.lower() in role_keys else inherited_role
            if _matches_person_obj(val, next_role):
                return True
        return False

    return any(_matches_person_obj(obj) for obj in ld_objects)


def _name_windows_in_text(name: str, text: str, radius: int = 180) -> list[str]:
    tokens = _name_tokens(name)
    if not tokens or not text:
        return []
    if not all(re.search(rf"\b{re.escape(tok)}\b", text) for tok in tokens):
        return []
    first_pat = re.compile(rf"\b{re.escape(tokens[0])}\b")
    windows: list[str] = []
    for match in first_pat.finditer(text):
        start = max(0, match.start() - radius)
        end = min(len(text), match.end() + radius)
        win = text[start:end]
        if all(re.search(rf"\b{re.escape(tok)}\b", win) for tok in tokens):
            windows.append(win)
    return windows


def _name_and_role_associated(
    name: str,
    role: str,
    cited_chunks: list[str] | None,
    supporting_excerpt: str,
    cited_ld_objects: list[dict[str, Any]],
) -> bool:
    """Require name and role to co-occur within the same block, proximity window, excerpt, or JSON-LD entity."""
    if not cited_chunks and not cited_ld_objects:
        return False

    if cited_ld_objects and _json_ld_associates_name_role(name, role, cited_ld_objects):
        return True

    chunks = cited_chunks or []
    # Check verified excerpt first when it actually appears in the cited page's corpus.
    if supporting_excerpt.strip():
        norm_ex = _norm_ws(supporting_excerpt)
        matched, _ = _excerpt_matches_corpus(norm_ex, chunks)
        if matched and len(norm_ex) <= 400:
            for win in _name_windows_in_text(name, norm_ex, radius=200):
                if _role_corroborated_in_text(role, win):
                    return True

    candidate_blocks = list(chunks)
    # Handle heading + adjacent sub-block pairs (e.g. "### Jane Doe" followed by "CEO").
    for idx in range(len(chunks) - 1):
        combined = f"{chunks[idx]} {chunks[idx + 1]}"
        if len(combined) <= 260:
            candidate_blocks.append(combined)

    for block in candidate_blocks:
        for win in _name_windows_in_text(name, block, radius=180):
            if _role_corroborated_in_text(role, win):
                return True

    return False


def _role_corroborated_in_text(role: str, text: str) -> bool:
    """Check whether a leadership role or equivalent title appears in the source text."""
    role_low = role.lower()
    synonyms = {
        "ceo": ("ceo", "chief executive"),
        "chief executive officer": ("ceo", "chief executive"),
        "cto": ("cto", "chief technology"),
        "chief technology officer": ("cto", "chief technology"),
        "coo": ("coo", "chief operating"),
        "cfo": ("cfo", "chief financial"),
        "co-founder": ("co-founder", "cofounder", "founder"),
        "founder": ("founder", "co-founder", "cofounder"),
    }
    for key, alts in synonyms.items():
        if key in role_low and any(alt in text for alt in alts):
            return True

    role_tokens = [
        t
        for t in re.findall(r"[a-z0-9]+", role_low)
        if len(t) >= 2 and t not in ("of", "and", "the", "at", "in")
    ]
    if not role_tokens:
        return False
    return any(re.search(rf"\b{re.escape(tok)}\b", text) for tok in role_tokens)


def verify_and_score(
    domain: str,
    normalized_url: str,
    pages: list[CleanedPage],
    draft: ExtractedIntelDraft | None,
    search_leaders: list[LeadershipMember],
    search_snippets: list[SearchSnippet],
    telemetry: DomainTelemetry,
    errors: list[str],
    home_succeeded: bool,
) -> CompanyIntelligence:
    """Verify extracted entities/excerpts against crawled evidence and compute independent scores."""
    warnings = list(telemetry.warnings)
    corpus_by_url: dict[str, str] = {}
    chunks_by_url: dict[str, list[str]] = {}
    ld_by_url: dict[str, list[dict[str, Any]]] = {}
    emails_by_url: dict[str, set[str]] = {}
    all_corpus_texts: list[str] = []
    known_emails: dict[str, str] = {}
    known_linkedin_urls: set[str] = set()

    for page in pages:
        ld_blob = json.dumps(page.json_ld_objects[:5], ensure_ascii=False) if page.json_ld_objects else ""
        page_blob = _norm_ws(f"{page.title} {page.markdown} {' '.join(page.emails)} {ld_blob}")
        block_chunks = [
            _norm_ws(part)
            for part in [page.title, *page.markdown.split("\n\n")]
            if part and _norm_ws(part)
        ]
        if ld_blob:
            block_chunks.append(_norm_ws(ld_blob))
        canon_url = page.url.strip().rstrip("/")
        corpus_by_url[page.url] = page_blob
        corpus_by_url[canon_url] = page_blob
        chunks_by_url[page.url] = block_chunks
        chunks_by_url[canon_url] = block_chunks
        ld_by_url[page.url] = list(page.json_ld_objects)
        ld_by_url[canon_url] = list(page.json_ld_objects)
        emails_by_url[page.url] = {e.lower() for e in page.emails}
        emails_by_url[canon_url] = {e.lower() for e in page.emails}
        all_corpus_texts.append(page_blob)
        for email in page.emails:
            known_emails.setdefault(email.lower(), page.url)
        for li_url in page.linkedin_urls:
            norm_li = _norm_linkedin(li_url)
            if norm_li:
                known_linkedin_urls.add(norm_li)

    for snip in search_snippets:
        snip_blob = _norm_ws(f"{snip.title} {snip.content}")
        snip_chunks = [
            _norm_ws(part)
            for part in [snip.title, *snip.content.splitlines()]
            if part and _norm_ws(part)
        ]
        if snip_blob and len(snip_blob) <= 500:
            snip_chunks.append(snip_blob)
        canon_snip = snip.url.strip().rstrip("/")
        corpus_by_url[snip.url] = snip_blob
        corpus_by_url[canon_snip] = snip_blob
        chunks_by_url[snip.url] = snip_chunks
        chunks_by_url[canon_snip] = snip_chunks
        all_corpus_texts.append(snip_blob)
        norm_li = _norm_linkedin(snip.url)
        if norm_li:
            known_linkedin_urls.add(norm_li)

    proposed_entities = 0
    verified_entities = 0

    # 1. Verify ContactPoints + merge deterministic mailto/JSON-LD emails
    verified_contacts: list[ContactPoint] = []
    seen_emails: set[str] = set()
    if draft is not None:
        for c in draft.contact_points:
            proposed_entities += 1
            email_lower = c.email.strip().lower()
            if email_lower in known_emails:
                if email_lower not in seen_emails:
                    seen_emails.add(email_lower)
                    verified_contacts.append(
                        ContactPoint(
                            email=email_lower,
                            label=c.label,
                            source_url=c.source_url or known_emails[email_lower],
                            supporting_excerpt=c.supporting_excerpt or email_lower,
                            verified=True,
                        )
                    )
                verified_entities += 1
            else:
                warnings.append(f"Dropped ungrounded email: {c.email}")

    for email_lower, src_url in sorted(known_emails.items()):
        if email_lower not in seen_emails:
            seen_emails.add(email_lower)
            verified_contacts.append(
                ContactPoint(
                    email=email_lower,
                    label=_infer_email_label(email_lower),
                    source_url=src_url,
                    supporting_excerpt=email_lower,
                    verified=True,
                )
            )

    # 2. Verify LeadershipMembers + merge search-enriched LinkedIn profiles
    verified_leaders: list[LeadershipMember] = []
    leaders_by_key: dict[str, int] = {}

    if draft is not None:
        for m in draft.leadership:
            proposed_entities += 1
            if not _name_in_corpus(m.name, all_corpus_texts):
                warnings.append(f"Dropped ungrounded leader: {m.name}")
                continue
            norm_li = _norm_linkedin(m.linkedin_url)
            kept_li: str | None = None
            if norm_li and norm_li in known_linkedin_urls:
                kept_li = norm_li
            elif m.linkedin_url:
                warnings.append(f"Cleared unverified LinkedIn URL for {m.name}")

            source_key = m.source_url.strip().rstrip("/")
            cited_chunks = chunks_by_url.get(m.source_url) or chunks_by_url.get(source_key)
            cited_ld = ld_by_url.get(m.source_url) or ld_by_url.get(source_key) or []
            role_ok = _name_and_role_associated(
                m.name,
                m.role,
                cited_chunks=cited_chunks,
                supporting_excerpt=m.supporting_excerpt,
                cited_ld_objects=cited_ld,
            )
            if role_ok:
                verified_entities += 1
            else:
                warnings.append(f"Role uncorroborated at source for {m.name}: {m.role}")

            key = m.name.strip().lower()
            leaders_by_key[key] = len(verified_leaders)
            verified_leaders.append(
                LeadershipMember(
                    name=m.name.strip(),
                    role=m.role.strip(),
                    linkedin_url=kept_li,
                    source_url=m.source_url,
                    supporting_excerpt=m.supporting_excerpt,
                    discovery_method="website",
                    verified=role_ok,
                )
            )

    for s_leader in search_leaders:
        key = s_leader.name.strip().lower()
        norm_li = _norm_linkedin(s_leader.linkedin_url)
        kept_li = norm_li if (norm_li and norm_li in known_linkedin_urls) else None
        if key in leaders_by_key:
            idx = leaders_by_key[key]
            if not verified_leaders[idx].linkedin_url and kept_li:
                verified_leaders[idx] = verified_leaders[idx].model_copy(
                    update={
                        "linkedin_url": kept_li,
                        "discovery_method": s_leader.discovery_method,
                    }
                )
        elif s_leader.verified or _name_in_corpus(s_leader.name, all_corpus_texts):
            leaders_by_key[key] = len(verified_leaders)
            verified_leaders.append(
                s_leader.model_copy(update={"linkedin_url": kept_li, "verified": True})
            )
        else:
            warnings.append(f"Dropped unverified search leader: {s_leader.name}")

    # 3. Verify FieldProvenance excerpts strictly against the cited source_url
    verified_provenance: list[FieldProvenance] = []
    if draft is not None:
        for item in draft.provenance:
            src_key = item.source_url.strip().rstrip("/")
            cited_text = corpus_by_url.get(item.source_url) or corpus_by_url.get(src_key)
            if cited_text is None:
                verified_provenance.append(
                    item.model_copy(
                        update={"verified": False, "verification_method": "uncited_source_url"}
                    )
                )
                continue

            matched, method = _excerpt_matches_corpus(item.supporting_excerpt, [cited_text])
            if not matched and item.field_name == "contact_points":
                cited_emails = emails_by_url.get(item.source_url) or emails_by_url.get(src_key) or set()
                excerpt_low = item.supporting_excerpt.lower()
                if any(email in excerpt_low for email in cited_emails):
                    matched, method = True, "verified_email_match"
            if not matched:
                method = "source_url_mismatch"

            verified_provenance.append(
                item.model_copy(update={"verified": matched, "verification_method": method})
            )

    for leader in verified_leaders:
        if leader.discovery_method in ("tavily", "duckduckgo") and leader.linkedin_url:
            verified_provenance.append(
                FieldProvenance(
                    field_name="leadership",
                    value_summary=f"{leader.name} ({leader.role})",
                    source_url=leader.source_url,
                    supporting_excerpt=leader.supporting_excerpt or leader.name,
                    verified=True,
                    verification_method="search_corroborated",
                )
            )

    # 4. Deterministic Completeness vs Reliability Scoring
    company_name = draft.company_name if draft else None
    company_overview = draft.company_overview if draft else None
    target_icp = draft.target_audience_icp if draft else None

    completeness = 0.0
    if company_overview and company_overview.strip():
        completeness += 0.25
    if target_icp and target_icp.strip():
        completeness += 0.25
    if verified_contacts:
        has_primary_contact = any(
            c.label in ("general", "sales", "support", "press", "security")
            for c in verified_contacts
        )
        completeness += 0.20 if has_primary_contact else 0.12
    if verified_leaders:
        completeness += 0.10
        has_executive = any(
            any(
                kw in m.role.lower()
                for kw in ("founder", "co-founder", "cofounder", "ceo", "chief executive", "cto", "coo", "cfo", "president")
            )
            for m in verified_leaders
        )
        if has_executive:
            completeness += 0.10
        li_ratio = sum(1 for m in verified_leaders if m.linkedin_url) / len(verified_leaders)
        completeness += 0.10 * li_ratio
    completeness = round(min(1.0, completeness), 4)

    if verified_provenance:
        prov_ratio = sum(1 for p in verified_provenance if p.verified) / len(verified_provenance)
    else:
        prov_ratio = 0.5 if (verified_contacts or verified_leaders) else 0.0

    if proposed_entities > 0:
        entity_ratio = verified_entities / proposed_entities
    elif verified_contacts or verified_leaders:
        entity_ratio = 0.85
    else:
        entity_ratio = 0.0

    subpage_count = max(0, len(pages) - (1 if home_succeeded else 0))
    if home_succeeded:
        coverage_quality = 0.5 + 0.5 * min(1.0, subpage_count / 2.0)
    elif search_snippets:
        coverage_quality = 0.35
    else:
        coverage_quality = 0.0

    error_penalty = 0.05 if errors else 0.0
    reliability = round(
        max(0.0, min(1.0, 0.45 * prov_ratio + 0.35 * entity_ratio + 0.20 * coverage_quality - error_penalty)),
        4,
    )
    final_score = round(min(1.0, max(0.0, 0.55 * completeness + 0.45 * reliability)), 4)

    has_any_data = bool(
        (company_overview and company_overview.strip())
        or (target_icp and target_icp.strip())
        or verified_contacts
        or verified_leaders
    )
    if not has_any_data:
        status: Literal["success", "partial", "failed"] = "failed"
    elif (
        home_succeeded
        and draft is not None
        and company_overview
        and target_icp
        and final_score >= 0.65
    ):
        status = "success"
    else:
        status = "partial"

    final_telemetry = telemetry.model_copy(update={"warnings": warnings})
    return CompanyIntelligence(
        domain=domain,
        normalized_url=normalized_url,
        status=status,
        company_name=company_name,
        company_overview=company_overview,
        target_audience_icp=target_icp,
        contact_points=verified_contacts,
        leadership=verified_leaders,
        provenance=verified_provenance,
        confidence_score=final_score,
        confidence_breakdown=ConfidenceBreakdown(
            completeness_score=completeness,
            reliability_score=reliability,
            final_score=final_score,
        ),
        discovered_urls=[p.url for p in pages],
        telemetry=final_telemetry,
        errors=errors,
    )
