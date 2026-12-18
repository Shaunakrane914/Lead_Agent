from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any
from urllib.parse import urlparse, urlunparse

from bs4 import BeautifulSoup, Comment, Tag
from pydantic import BaseModel, Field

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
HIDDEN_STYLE_RE = re.compile(r"(display\s*:\s*none|visibility\s*:\s*hidden)", re.IGNORECASE)
INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions[^.\n]*[.\n]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"disregard\s+(?:all\s+|any\s+)?(?:previous|prior|above)[^.\n]*[.\n]?", re.IGNORECASE
    ),
    re.compile(r"(?:system|developer)\s+prompt\s*:[^\n]*", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\b[^\n.]*[.\n]?", re.IGNORECASE),
    re.compile(r"override\s+(?:system\s+)?instructions[^\n.]*[.\n]?", re.IGNORECASE),
]


class CleanedPage(BaseModel):
    """Token-optimized Markdown representation of a crawled page with captured signals."""

    url: str
    title: str = ""
    markdown: str = ""
    raw_html_tokens: int = 0
    cleaned_tokens: int = 0
    emails: list[str] = Field(default_factory=list)
    linkedin_urls: list[str] = Field(default_factory=list)
    json_ld_objects: list[dict[str, Any]] = Field(default_factory=list)
    content_hash: str = ""
    simhash: int = 0
    injection_flags: list[str] = Field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """Deterministic BPE-approximating token estimator for raw-vs-clean DOM savings."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _normalize_linkedin_url(raw_url: str) -> str | None:
    parsed = urlparse(raw_url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or not (
        host == "linkedin.com" or host.endswith(".linkedin.com")
    ):
        return None
    path = parsed.path
    if not ("/in/" in path or "/company/" in path):
        return None
    clean_path = path if path.endswith("/") else f"{path}/"
    return urlunparse(("https", "www.linkedin.com", clean_path, "", "", ""))


def _extract_json_ld_emails(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key.lower() == "email" and isinstance(val, str):
                for match in EMAIL_RE.findall(val):
                    out.add(match.lower())
            else:
                _extract_json_ld_emails(val, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_json_ld_emails(item, out)


def _strip_hidden_and_comments(soup: BeautifulSoup, injection_flags: list[str]) -> None:
    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        comment_text = str(comment)
        if any(p.search(comment_text) for p in INJECTION_PATTERNS):
            injection_flags.append("comment_injection_removed")
        comment.extract()

    for tag in list(soup.find_all(["script", "style", "svg", "iframe", "noscript", "template"])):
        tag.decompose()

    for tag in list(soup.find_all(True)):
        if not isinstance(tag, Tag) or tag.attrs is None:
            continue
        aria_hidden = str(tag.attrs.get("aria-hidden", "")).lower() == "true"
        has_hidden_attr = "hidden" in tag.attrs
        style = str(tag.attrs.get("style", ""))
        if aria_hidden or has_hidden_attr or HIDDEN_STYLE_RE.search(style):
            text_inside = tag.get_text(" ", strip=True)
            if any(p.search(text_inside) for p in INJECTION_PATTERNS):
                injection_flags.append("hidden_element_injection_removed")
            tag.decompose()


def _sanitize_text(text: str, injection_flags: list[str]) -> str:
    cleaned = ZERO_WIDTH_RE.sub("", text)
    for pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            injection_flags.append(f"text_injection_redacted:{pattern.pattern[:24]}")
            cleaned = pattern.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _compute_simhash(text: str) -> int:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not words:
        return 0
    shingles = [" ".join(words[i : i + 3]) for i in range(max(1, len(words) - 2))]
    v = [0] * 64
    for shingle in shingles:
        digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big")
        for bit in range(64):
            v[bit] += 1 if (h >> bit) & 1 else -1
    fingerprint = 0
    for bit, weight in enumerate(v):
        if weight > 0:
            fingerprint |= 1 << bit
    return fingerprint


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def clean_html(url: str, html: str) -> CleanedPage:
    """Prune boilerplate and injection payloads from HTML into compact deduplicated Markdown."""
    raw_tokens = estimate_tokens(html)
    if not html or not html.strip():
        return CleanedPage(url=url, raw_html_tokens=raw_tokens)

    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    json_ld_objects: list[dict[str, Any]] = []
    emails: set[str] = set()
    linkedin_urls: list[str] = []
    seen_li: set[str] = set()
    injection_flags: list[str] = []

    # 1. Capture JSON-LD before stripping scripts
    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw_json = script.string or script.get_text()
        if not raw_json or not raw_json.strip():
            continue
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                json_ld_objects.append(parsed)
                _extract_json_ld_emails(parsed, emails)
            elif isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        json_ld_objects.append(item)
                _extract_json_ld_emails(parsed, emails)
        except json.JSONDecodeError:
            continue

    # 2. Remove comments, scripts, styles, SVGs, and hidden nodes BEFORE harvesting anchors/emails
    _strip_hidden_and_comments(soup, injection_flags)

    # 3. Capture visible mailto: and LinkedIn anchors (including header/footer links before boilerplate pruning)
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if href.lower().startswith("mailto:"):
            addr = href[7:].split("?", 1)[0].strip().lower()
            if EMAIL_RE.fullmatch(addr):
                emails.add(addr)
        elif "linkedin.com" in href.lower():
            norm_li = _normalize_linkedin_url(href)
            if norm_li and norm_li not in seen_li:
                seen_li.add(norm_li)
                linkedin_urls.append(norm_li)

    # Preserve visible text addresses in contact cards and footers before pruning.
    for text_node in soup.find_all(string=EMAIL_RE):
        emails.update(
            addr.lower()
            for addr in EMAIL_RE.findall(_sanitize_text(str(text_node), injection_flags))
        )

    # 4. Prune navigation/footer boilerplate
    for tag in list(soup.find_all(["nav", "header", "footer", "aside"])):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines: list[str] = []
    seen_lines: set[str] = set()
    semantic = ["h1", "h2", "h3", "h4", "p", "li", "blockquote", "td", "th"]
    block_tags = [*semantic, "div", "span"]

    for elem in root.find_all(block_tags):
        if elem.name in {"div", "span"} and elem.find(block_tags):
            continue
        # Avoid double-emitting nested blocks (e.g. p inside li)
        if elem.find_parent(semantic) is not None and elem.name not in ("h1", "h2", "h3", "h4"):
            continue
        raw_text = elem.get_text(" ", strip=True)
        sanitized = _sanitize_text(raw_text, injection_flags)
        if not sanitized or len(sanitized) < 2:
            continue

        for match in EMAIL_RE.findall(sanitized):
            emails.add(match.lower())

        if elem.name in ("h1", "h2", "h3", "h4"):
            prefix = "#" * int(elem.name[1])
            rendered = f"{prefix} {sanitized}"
        elif elem.name == "li":
            rendered = f"- {sanitized}"
        else:
            rendered = sanitized

        norm_key = re.sub(r"\s+", " ", rendered.lower())
        if norm_key not in seen_lines:
            seen_lines.add(norm_key)
            lines.append(rendered)

    if not lines and root:
        fallback_text = _sanitize_text(root.get_text(" ", strip=True), injection_flags)
        if fallback_text:
            lines.append(fallback_text)
            for match in EMAIL_RE.findall(fallback_text):
                emails.add(match.lower())

    markdown = "\n\n".join(lines)
    cleaned_tokens = estimate_tokens(markdown)
    norm_text = re.sub(r"\s+", " ", markdown.lower()).strip()
    content_hash = hashlib.sha256(norm_text.encode("utf-8")).hexdigest() if norm_text else ""
    simhash = _compute_simhash(norm_text)

    return CleanedPage(
        url=url,
        title=_sanitize_text(title, injection_flags),
        markdown=markdown,
        raw_html_tokens=raw_tokens,
        cleaned_tokens=cleaned_tokens,
        emails=sorted(emails),
        linkedin_urls=linkedin_urls,
        json_ld_objects=json_ld_objects,
        content_hash=content_hash,
        simhash=simhash,
        injection_flags=injection_flags,
    )


def deduplicate_pages(
    pages: list[CleanedPage],
    threshold_bits: int = 6,
) -> tuple[list[CleanedPage], int]:
    """Deduplicate prose while keeping each signal's original source URL."""
    unique: list[CleanedPage] = []
    hashes: set[str] = set()
    fingerprints: list[int] = []
    dropped = 0
    for page in pages:
        long_text = len(page.markdown.split()) >= 8
        duplicate = page.content_hash in hashes or (
            long_text
            and any(_hamming_distance(page.simhash, h) <= threshold_bits for h in fingerprints)
        )
        if duplicate or not page.markdown.strip():
            if page.emails or page.linkedin_urls or page.json_ld_objects:
                unique.append(
                    page.model_copy(
                        update={
                            "markdown": "",
                            "cleaned_tokens": 0,
                            "content_hash": "",
                            "simhash": 0,
                        }
                    )
                )
            else:
                dropped += 1
            continue
        hashes.add(page.content_hash)
        if long_text:
            fingerprints.append(page.simhash)
        unique.append(page)
    return unique, dropped
