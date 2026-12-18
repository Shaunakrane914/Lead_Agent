from __future__ import annotations

import json
import re
from typing import Any, Literal

from lead_enrichment.cleaner import EMAIL_RE, CleanedPage
from lead_enrichment.llm import ExtractedIntelDraft
from lead_enrichment.models import (
    CompanyIntelligence,
    ConfidenceBreakdown,
    ContactPoint,
    DomainTelemetry,
    FieldProvenance,
    LeadershipMember,
)
from lead_enrichment.search import (
    SearchSnippet,
    abbreviated_name,
    affiliated_role,
    extract_profile_name_role,
    has_executive_leader,
    normalize_linkedin_profile_url,
    resolve_abbreviation,
    validate_linkedin_candidate,
)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _infer_email_label(
    email: str,
) -> Literal["general", "sales", "support", "press", "security", "other"]:
    local = set(re.split(r"[.+_-]", email.split("@", 1)[0].lower()))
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

    words = re.findall(r"\w+", norm_excerpt)
    if len(words) >= 4:
        phrase = " " + " ".join(words) + " "
        if any(phrase in " " + " ".join(re.findall(r"\w+", text)) + " " for text in corpus_texts):
            return True, "ordered_words"

    # Explicit ellipses may join ordered verbatim fragments. Bag-of-words
    # overlap alone can validate an invented quote with inverted meaning.
    fragments = [s.strip() for s in re.split(r"\.{3,}|…", norm_excerpt) if s.strip()]
    if len(fragments) > 1 and all(len(s) >= 4 for s in fragments):
        for text in corpus_texts:
            pos = 0
            for part in fragments:
                pos = text.find(part, pos)
                if pos < 0:
                    break
                pos += len(part)
            else:
                return True, "ordered_fragments"
    return False, "unverified"


def _name_tokens(name: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) >= 2]


def _name_in_corpus(name: str, corpus_texts: list[str]) -> bool:
    tokens = _name_tokens(name)
    if not tokens:
        return False
    return any(
        all(re.search(rf"\b{re.escape(tok)}\b", text) for tok in tokens) for text in corpus_texts
    )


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
        name_hit = bool(
            obj_name and all(re.search(rf"\b{re.escape(tok)}\b", obj_name) for tok in tokens)
        )
        job_parts = " ".join(
            str(obj.get(k, ""))
            for k in ("jobTitle", "roleName", "title", "description")
            if obj.get(k)
        )
        combined_role_text = _norm_ws(f"{inherited_role} {job_parts}")
        if name_hit and combined_role_text and _role_corroborated_in_text(role, combined_role_text):
            return True

        role_keys = (
            "founder",
            "founders",
            "ceo",
            "cto",
            "coo",
            "cfo",
            "president",
            "director",
            "employee",
            "member",
        )
        for key, val in obj.items():
            next_role = (
                f"{inherited_role} {key}".strip() if key.lower() in role_keys else inherited_role
            )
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
        if re.search(rf"\b{key}\b", role_low) and any(
            re.search(rf"\b{alt}\b", text) for alt in alts
        ):
            return True

    role_tokens = [
        t
        for t in re.findall(r"[a-z0-9]+", role_low)
        if len(t) >= 2 and t not in ("of", "and", "the", "at", "in")
    ]
    if not role_tokens:
        return False
    return all(re.search(rf"\b{re.escape(tok)}\b", text) for tok in role_tokens)


def retain_grounded_fields(
    previous: ExtractedIntelDraft | None, latest: ExtractedIntelDraft, pages: list[CleanedPage]
) -> ExtractedIntelDraft:
    """Keep the value and citations together if expansion loses grounded evidence."""
    if previous is None:
        return latest
    by_url = {p.url.rstrip("/"): _page_text(p) for p in pages}
    updates: dict[str, Any] = {}
    citations = list(latest.provenance)
    for field in ("company_overview", "target_audience_icp"):

        def grounded(draft: ExtractedIntelDraft, key: str = field) -> list[FieldProvenance]:
            return [
                p
                for p in draft.provenance
                if p.field_name == key
                and _excerpt_matches_corpus(
                    p.supporting_excerpt, [by_url.get(p.source_url.rstrip("/"), "")]
                )[0]
            ]

        old = grounded(previous)
        if (
            old
            and getattr(previous, field)
            and (not getattr(latest, field) or not grounded(latest))
        ):
            updates[field] = getattr(previous, field)
            citations = [p for p in citations if p.field_name != field] + old
    return latest.model_copy(update={**updates, "provenance": citations})


def _page_text(page: CleanedPage) -> str:
    ld = json.dumps(page.json_ld_objects, ensure_ascii=False) if page.json_ld_objects else ""
    return _norm_ws(f"{page.title} {page.markdown} {' '.join(page.emails)} {ld}")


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
    profiles_by_page: dict[str, set[str]] = {}

    for page in pages:
        ld_blob = (
            json.dumps(page.json_ld_objects[:5], ensure_ascii=False) if page.json_ld_objects else ""
        )
        page_blob = _page_text(page)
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
            norm_li = normalize_linkedin_profile_url(li_url)
            if norm_li:
                profiles_by_page.setdefault(canon_url, set()).add(norm_li)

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
                inferred = _infer_email_label(email_lower)
                if email_lower not in seen_emails:
                    seen_emails.add(email_lower)
                    verified_contacts.append(
                        ContactPoint(
                            email=email_lower,
                            label=inferred if inferred != "other" else c.label,
                            source_url=known_emails[email_lower],
                            supporting_excerpt=email_lower,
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
            if abbreviated_name(m.name) or not _name_in_corpus(m.name, all_corpus_texts):
                warnings.append(f"Dropped ungrounded leader: {m.name}")
                continue
            norm_li = normalize_linkedin_profile_url(m.linkedin_url)
            kept_li: str | None = None
            slug = re.sub(r"[^a-z0-9]", "", (norm_li or "").rstrip("/").split("/")[-1])
            tokens = _name_tokens(m.name)
            if (
                norm_li
                and norm_li in profiles_by_page.get(m.source_url.rstrip("/"), set())
                and len(tokens) >= 2
                and all(tok in slug for tok in tokens)
            ):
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

    search_evidence: list[FieldProvenance] = []
    for candidate in search_leaders:
        # An upstream flag or a name mentioned in unrelated text is never proof.
        profile = normalize_linkedin_profile_url(candidate.linkedin_url)
        snippet = next(
            (
                s
                for s in search_snippets
                if profile
                and normalize_linkedin_profile_url(s.url) == profile
                and validate_linkedin_candidate(
                    s, draft.company_name if draft else None, domain, candidate.name
                )
            ),
            None,
        )
        if snippet is None:
            warnings.append(f"Dropped unverified search leader: {candidate.name}")
            continue
        name, _ = extract_profile_name_role(snippet)
        affiliation = affiliated_role(snippet, draft.company_name if draft else None, domain)
        if affiliation is None:
            continue
        role, excerpt = affiliation
        if name and name.casefold() not in excerpt.casefold():
            # Include the verbatim profile heading for aliases whose handle is not their full name.
            heading = next(
                (
                    line
                    for line in [snippet.title, *snippet.content.splitlines()]
                    if name.casefold() in line.casefold()
                ),
                None,
            )
            if heading:
                excerpt = f"{heading}\n{excerpt}"
        if not name or not profile:
            continue
        if abbreviated_name(name):
            resolved = resolve_abbreviation(name, profile, domain, search_snippets)
            if not resolved:
                warnings.append(f"Unresolved abbreviated profile: {name}")
                continue
            name, source_url, name_excerpt = resolved
            search_evidence.append(
                FieldProvenance(
                    field_name="leadership",
                    value_summary=name,
                    source_url=source_url,
                    supporting_excerpt=name_excerpt,
                    verified=True,
                    verification_method="company_name_match",
                )
            )
        key = name.strip().lower()
        idx = leaders_by_key.get(key)
        current = verified_leaders[idx] if idx is not None else None
        if current is not None and current.verified:
            if current.linkedin_url:
                continue
            verified_leaders[idx] = current.model_copy(
                update={
                    "linkedin_url": profile,
                    "discovery_method": snippet.provider,
                }
            )
        else:
            leader = LeadershipMember(
                name=name,
                role=role,
                linkedin_url=profile,
                source_url=snippet.url,
                supporting_excerpt=excerpt,
                discovery_method=snippet.provider,
                verified=True,
            )
            if idx is None:
                leaders_by_key[key] = len(verified_leaders)
                verified_leaders.append(leader)
                proposed_entities += 1
            else:
                verified_leaders[idx] = leader
            verified_entities += 1
        search_evidence.append(
            FieldProvenance(
                field_name="leadership",
                value_summary=f"{name} (LinkedIn)",
                source_url=snippet.url,
                supporting_excerpt=excerpt,
                verified=True,
                verification_method="search_corroborated",
            )
        )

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
                cited_emails = (
                    emails_by_url.get(item.source_url) or emails_by_url.get(src_key) or set()
                )
                excerpt_low = item.supporting_excerpt.lower()
                if (
                    cited_emails
                    and set(EMAIL_RE.findall(excerpt_low))
                    and set(EMAIL_RE.findall(excerpt_low)) <= cited_emails
                ):
                    matched, method = True, "verified_email_match"
            if item.field_name == "leadership" and matched:
                matched = any(
                    m.verified
                    and m.name.casefold() in item.supporting_excerpt.casefold()
                    and m.source_url.rstrip("/") == src_key
                    for m in verified_leaders
                )
            if not matched:
                method = "source_url_mismatch"

            verified_provenance.append(
                item.model_copy(update={"verified": matched, "verification_method": method})
            )

    verified_provenance.extend(search_evidence)
    for contact in verified_contacts:
        verified_provenance.append(
            FieldProvenance(
                field_name="contact_points",
                value_summary=contact.email,
                source_url=contact.source_url,
                supporting_excerpt=contact.email,
                verified=True,
                verification_method="verified_email_match",
            )
        )

    # 4. Deterministic Completeness vs Reliability Scoring
    company_name = draft.company_name if draft else None
    company_overview = draft.company_overview if draft else None
    target_icp = draft.target_audience_icp if draft else None

    supported_fields = {p.field_name for p in verified_provenance if p.verified}
    supported_leaders = [m for m in verified_leaders if m.verified]
    completeness = 0.0
    if company_overview and company_overview.strip():
        completeness += 0.25 if "company_overview" in supported_fields else 0.10
    if target_icp and target_icp.strip():
        completeness += 0.25 if "target_audience_icp" in supported_fields else 0.10
    if verified_contacts:
        has_primary_contact = any(
            c.label in ("general", "sales", "support", "press", "security")
            for c in verified_contacts
        )
        completeness += 0.20 if has_primary_contact else 0.12
    if supported_leaders:
        completeness += 0.10
        if has_executive_leader(supported_leaders):
            completeness += 0.10
        li_ratio = sum(1 for m in supported_leaders if m.linkedin_url) / len(verified_leaders)
        completeness += 0.10 * li_ratio
    completeness = round(min(1.0, completeness), 4)

    if verified_provenance:
        # Weight fields equally so dozens of emails cannot mask an unsupported overview.
        groups = {p.field_name for p in verified_provenance}

        def evidence_weight(p: FieldProvenance) -> float:
            if not p.verified:
                return 0.0
            return {
                "ordered_words": 0.95,
                "ordered_fragments": 0.9,
                "search_corroborated": 0.85,
            }.get(p.verification_method, 1.0)

        prov_ratio = sum(
            sum(evidence_weight(p) for p in verified_provenance if p.field_name == field)
            / sum(p.field_name == field for p in verified_provenance)
            for field in groups
        ) / len(groups)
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
        max(
            0.0,
            min(
                1.0,
                0.45 * prov_ratio + 0.35 * entity_ratio + 0.20 * coverage_quality - error_penalty,
            ),
        ),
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
        and {"company_overview", "target_audience_icp"} <= supported_fields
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
