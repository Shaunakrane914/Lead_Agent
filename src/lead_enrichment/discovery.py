from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from lead_enrichment.config import normalize_domain

IGNORED_EXTENSIONS = (
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".zip",
    ".tar",
    ".gz",
    ".xml",
    ".json",
    ".css",
    ".js",
    ".mp4",
    ".mp3",
)

IGNORED_PATH_TOKENS = ("/login", "/signin", "/signup", "/register", "/oauth", "/auth")

CATEGORY_KEYWORDS: dict[str, tuple[tuple[str, float], ...]] = {
    "overview": (
        ("/about", 10.0),
        ("/company", 9.5),
        ("/who-we-are", 9.0),
        ("/story", 7.5),
        ("/mission", 7.0),
        ("about us", 6.0),
        ("company", 5.0),
    ),
    "leadership": (
        ("/team", 10.0),
        ("/leadership", 10.0),
        ("/founders", 9.5),
        ("/people", 8.5),
        ("/executives", 9.0),
        ("/careers", 4.5),
        ("leadership", 7.0),
        ("founders", 7.0),
        ("our team", 6.5),
    ),
    "contact": (
        ("/contact", 10.0),
        ("/contact-us", 10.0),
        ("/sales", 7.5),
        ("/support", 7.0),
        ("/security", 5.5),
        ("contact", 6.5),
        ("get in touch", 6.0),
    ),
    "icp": (
        ("/pricing", 9.5),
        ("/customers", 9.0),
        ("/solutions", 8.5),
        ("/use-cases", 8.5),
        ("/enterprise", 8.0),
        ("/platform", 7.0),
        ("/product", 7.0),
        ("pricing", 5.5),
        ("customers", 5.5),
        ("solutions", 5.0),
    ),
}

FIELD_TO_CATEGORIES: dict[str, tuple[str, ...]] = {
    "company_overview": ("overview", "icp"),
    "target_audience_icp": ("icp", "overview"),
    "contact_points": ("contact", "overview"),
    "leadership": ("leadership", "overview"),
}


class LinkCandidate(BaseModel):
    """Scored same-domain internal navigation candidate."""

    url: str
    anchor_text: str = ""
    categories: list[str] = Field(default_factory=list)
    score: float = 0.0
    depth: int = 1


def _canonicalize_url(raw_url: str) -> str:
    parsed = urlparse(raw_url)
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    # Keep navigational parameters only. Strip fragments and tracking IDs.
    params = [
        (k, v)
        for k, v in parse_qsl(parsed.query)
        if k.lower() in {"page", "p", "offset", "start", "cursor", "after", "paged", "page_number"}
        and 0 < len(v) <= 256
    ]
    return urlunparse(
        (parsed.scheme.lower(), parsed.netloc.lower(), path, "", urlencode(sorted(params)), "")
    )


def extract_internal_candidates(base_url: str, html: str) -> list[LinkCandidate]:
    """Extract, normalize, and score internal links into enrichment categories."""
    if not html or not html.strip():
        return []
    base_host = normalize_domain(base_url)
    soup = BeautifulSoup(html, "lxml")

    best_by_url: dict[str, LinkCandidate] = {}
    base_canon = _canonicalize_url(base_url)

    for anchor in soup.select("a[href], link[rel~=next][href]"):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        try:
            joined = urljoin(base_url, href)
            parsed = urlparse(joined)
            if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
                continue
        except ValueError:
            continue
        if parsed.scheme not in ("http", "https"):
            continue
        if normalize_domain(parsed.netloc) != base_host:
            continue

        path_lower = parsed.path.lower()
        if any(path_lower.endswith(ext) for ext in IGNORED_EXTENSIONS):
            continue
        if any(tok in path_lower for tok in IGNORED_PATH_TOKENS):
            continue

        canon = _canonicalize_url(joined)
        if canon == base_canon:
            continue

        anchor_text = anchor.get_text(" ", strip=True)
        haystack_path = path_lower
        haystack_text = anchor_text.lower()

        categories: list[str] = []
        score = 0.0
        for category, rules in CATEGORY_KEYWORDS.items():
            cat_score = 0.0
            for needle, weight in rules:
                if needle.startswith("/"):
                    if needle in haystack_path:
                        cat_score = max(cat_score, weight)
                elif needle in haystack_text:
                    cat_score = max(cat_score, weight)
            if cat_score > 0:
                categories.append(category)
                score += cat_score

        # Penalize deep blog/changelog paths when not matching high-signal categories
        depth = len([seg for seg in path_lower.split("/") if seg])
        if "/blog" in path_lower or "/changelog" in path_lower or "/news" in path_lower:
            score = max(0.5, score * 0.25)
        elif score == 0.0 and depth <= 2:
            score = 1.0

        if "next" in anchor.get("rel", []) or (parsed.query and urlparse(canon).query):
            if not categories:
                categories = [
                    cat
                    for cat, rules in CATEGORY_KEYWORDS.items()
                    if any(
                        k.startswith("/") and k in urlparse(base_url).path.lower() for k, _ in rules
                    )
                ]
            score = max(score, 8.0)
        candidate = LinkCandidate(
            url=canon,
            anchor_text=anchor_text[:120],
            categories=categories,
            score=round(score, 2),
        )
        prev = best_by_url.get(canon)
        if prev is None or candidate.score > prev.score:
            best_by_url[canon] = candidate

    ranked = sorted(best_by_url.values(), key=lambda c: (-c.score, len(c.url), c.url))
    return ranked


def expand_frontier(
    candidates: list[LinkCandidate],
    parent_url: str,
    final_url: str,
    html: str,
    domain: str,
    max_depth: int,
) -> list[LinkCandidate]:
    """Merge same-site child links, keeping the shortest known route and best score."""
    depth = next((c.depth for c in candidates if c.url == parent_url), 1)
    if depth >= max_depth or normalize_domain(final_url) != normalize_domain(domain):
        return candidates
    merged = {c.url: c for c in candidates}
    for child in extract_internal_candidates(final_url, html):
        old = merged.get(child.url)
        child.depth = depth + 1
        if old:
            child.depth = min(child.depth, old.depth)
            child.score = max(child.score, old.score)
            child.categories = sorted(set(child.categories + old.categories))
        merged[child.url] = child
    return list(merged.values())


def select_initial_targets(candidates: list[LinkCandidate], max_links: int = 3) -> list[str]:
    """Select diverse high-signal initial subpages instead of blindly crawling one bucket."""
    if max_links <= 0 or not candidates:
        return []

    selected: list[str] = []
    seen: set[str] = set()
    # First pass: one top candidate per core category for broad initial coverage
    for category in ("overview", "icp", "contact", "leadership"):
        if len(selected) >= max_links:
            break
        for cand in candidates:
            if cand.url not in seen and category in cand.categories:
                selected.append(cand.url)
                seen.add(cand.url)
                break

    # Fill any remaining slots with highest overall scores
    for cand in candidates:
        if len(selected) >= max_links:
            break
        if cand.url not in seen and cand.score >= 2.0:
            selected.append(cand.url)
            seen.add(cand.url)

    return selected


def select_targeted_next_pages(
    candidates: list[LinkCandidate],
    visited_urls: set[str],
    missing_fields: list[str],
    max_links: int = 2,
) -> list[str]:
    """Select unvisited pages tailored specifically to missing extraction fields."""
    if max_links <= 0 or not candidates:
        return []

    visited_canon = {_canonicalize_url(u) for u in visited_urls}
    target_categories: list[str] = []
    for field in missing_fields:
        for cat in FIELD_TO_CATEGORIES.get(field, ()):
            if cat not in target_categories:
                target_categories.append(cat)

    if not target_categories:
        target_categories = ["overview", "icp", "leadership", "contact"]

    unvisited = [c for c in candidates if _canonicalize_url(c.url) not in visited_canon]
    prioritized: list[tuple[float, LinkCandidate]] = []
    for cand in unvisited:
        matched_cats = sum(1 for cat in target_categories if cat in cand.categories)
        if matched_cats == 0:
            continue
        priority = cand.score + matched_cats * 10.0
        prioritized.append((priority, cand))

    prioritized.sort(key=lambda pair: (-pair[0], pair[1].url))
    return [cand.url for _, cand in prioritized[:max_links]]
