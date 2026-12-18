from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from lead_enrichment.config import ReplayMode, Settings, normalize_domain, sanitize_error_message
from lead_enrichment.models import FieldProvenance, LeadershipMember
from lead_enrichment.telemetry import active_usage

if TYPE_CHECKING:
    from lead_enrichment.llm import LLMCallMetrics, LLMClient


class SearchSnippet(BaseModel):
    """Normalized web search result item."""

    title: str = ""
    url: str = ""
    content: str = ""
    provider: Literal["tavily", "duckduckgo"] = "tavily"


class SearchEnrichmentResult(BaseModel):
    """Structured output returned by search enrichment nodes."""

    leaders: list[LeadershipMember] = Field(default_factory=list)
    fallback_company_name: str | None = None
    fallback_overview: str | None = None
    fallback_icp: str | None = None
    fallback_provenance: list[FieldProvenance] = Field(default_factory=list)
    snippets: list[SearchSnippet] = Field(default_factory=list)
    search_calls: int = 0
    llm_metrics: list[Any] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


SearchCaller = Callable[[str], Awaitable[list[SearchSnippet]]]


def normalize_linkedin_profile_url(raw_url: str | None) -> str | None:
    try:
        parsed = urlparse((raw_url or "").strip())
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https") or parsed.username or parsed.port is not None:
            return None
    except ValueError:
        return None
    if host != "linkedin.com" and not host.endswith(".linkedin.com"):
        return None
    match = re.fullmatch(r"/in/([\w%-]+)/?", parsed.path, re.I)
    if not match or match[1].lower() in {"dir", "pub"}:
        return None
    return f"https://www.linkedin.com/in/{match[1].lower()}/"


GENERIC_COMPANY_TOKENS = frozenset(
    {
        "inc",
        "llc",
        "ltd",
        "corp",
        "co",
        "ai",
        "io",
        "app",
        "api",
        "dev",
        "software",
        "data",
        "tech",
        "labs",
        "platform",
        "cloud",
        "group",
        "hq",
        "the",
        "and",
        "for",
    }
)


EXECUTIVE_ROLE_KEYWORDS = (
    "founder",
    "co-founder",
    "cofounder",
    "ceo",
    "chief executive",
    "cto",
    "coo",
    "cfo",
    "president",
)
LEADERSHIP_ACCEPT_KEYWORDS = (
    *EXECUTIVE_ROLE_KEYWORDS,
    "chief",
    "vp",
    "vice president",
    "head",
    "director",
    "general counsel",
    "partner",
)
NON_LEADER_ROLE_KEYWORDS = (
    "software engineer",
    "intern",
    "analyst",
    "recruiter",
    "account executive",
    "sales representative",
)


def has_executive_leader(leaders: list[LeadershipMember]) -> bool:
    return any(
        any(re.search(rf"\b{kw}\b", m.role.lower()) for kw in EXECUTIVE_ROLE_KEYWORDS)
        for m in leaders
    )


def affiliated_role(
    snippet: SearchSnippet,
    company_name: str | None,
    domain: str,
) -> tuple[str, str] | None:
    """Return an explicit leadership role and its supporting employer clause."""
    host = normalize_domain(domain)
    aliases = {host, host.split(".")[0], (company_name or "").strip().casefold()}
    aliases -= GENERIC_COMPANY_TOKENS | {""}
    if not aliases:
        return None
    company = "|".join(re.escape(label) for label in sorted(aliases, key=len, reverse=True))
    position = "|".join(re.escape(title) for title in LEADERSHIP_ACCEPT_KEYWORDS)
    profile = re.split(r"##\s*(?:recent\s+)?activity\b", snippet.content, maxsplit=1, flags=re.I)[0]
    # Prefer active dated employment over headlines. Exclude ended positions and tools lists.
    lines = profile.splitlines()
    dated = [line for line in lines if re.search(r"(?:to|[-–])\s*present\b", line, re.I)]
    current = [line for line in lines if line.startswith(("Headline:", "Current role:"))]
    for line in [*dated, snippet.title, *current, *lines]:
        if len(line) > 320 or re.search(
            r"\b(?:former|formerly|previously|ex-)\b|\bto\s+(?:[a-z]{3}\s+)?\d{4}\b", line, re.I
        ):
            continue
        clause = re.sub(r"^(?:Headline:|Current role:|-)\s*", "", line.strip())
        for match in re.finditer(
            rf"(?:\s+(?:at|of|@|[-–—])\s+|,\s+)(?:{company})(?![\w-])", clause, re.I
        ):
            role = re.split(r"\s+[-–—|]\s+", clause[: match.start()])[-1].strip()
            if (
                re.search(rf"\b(?:{position})\b", role, re.I)
                and len(role) <= 80
                and not re.search(r"\b(?:at|using|with|including)\b|@", role, re.I)
            ):
                return role, line.strip()
    return None


def validate_linkedin_candidate(
    snippet: SearchSnippet,
    company_name: str | None,
    domain: str,
    target_person: str | None = None,
) -> bool:
    """Validate that a LinkedIn result is a /in/ profile corroborating company and person."""
    if normalize_linkedin_profile_url(snippet.url) is None:
        return False

    norm_domain = normalize_domain(domain)
    domain_stem = norm_domain.split(".")[0] if norm_domain else ""

    # Reject geographic homonyms (e.g. Location: Vapi, Gujarat, India) when full domain is absent
    if domain_stem and re.search(
        rf"\blocation:\s*[^\n]*\b{re.escape(domain_stem)}\b",
        snippet.content,
        re.IGNORECASE,
    ):
        if norm_domain not in snippet.content.lower():
            return False

    if not affiliated_role(snippet, company_name, domain):
        return False

    if target_person:
        profile_name, _ = extract_profile_name_role(snippet)
        if not profile_name or not same_person(profile_name, target_person):
            return False

    return True


def abbreviated_name(name: str) -> bool:
    parts = name.strip().rstrip(".").split()
    return len(parts) == 2 and len(parts[1]) == 1


def resolve_abbreviation(
    name: str,
    profile: str,
    domain: str,
    snippets: list[SearchSnippet],
) -> tuple[str, str, str] | None:
    """Require an explicit first-party executive mention matching both name and profile."""
    if not abbreviated_name(name):
        return None
    first, initial = name.rstrip(".").split()
    handle = re.sub(r"[\W_]", "", profile.rstrip("/").split("/")[-1].casefold())
    pattern = re.compile(rf"\b({re.escape(first)}\s+{re.escape(initial)}[^\W\d_]{{1,50}})\b", re.I)
    for source in snippets:
        if normalize_domain(source.url) != domain:
            continue
        for line in source.content.splitlines():
            for match in pattern.finditer(line):
                full = match[1]
                if not handle.startswith(re.sub(r"[\W_]", "", full.casefold())):
                    continue
                adjacent = line[max(0, match.start() - 24) : match.end() + 65]
                if re.search(r"\b(?:CEO|CTO|founder|cofounder|president)\b", adjacent, re.I):
                    return full, source.url, adjacent.strip()
    return None


def same_person(left: str, right: str) -> bool:
    """Compare complete names without accepting initials as full surnames."""

    def parts(name: str) -> list[str]:
        return re.findall(r"[^\W_]+", name.casefold())

    return bool(parts(left)) and parts(left) == parts(right)


def parse_linkedin_title(title: str) -> tuple[str | None, str | None]:
    """Parse common LinkedIn search title formats into (name, role)."""
    cleaned = re.sub(r"\s*\|\s*LinkedIn\s*$", "", title, flags=re.IGNORECASE).strip()
    if (
        not cleaned
        or cleaned.lower().startswith(("http://", "https://", "www."))
        or "linkedin.com/" in cleaned.lower()
    ):
        return None, None
    parts = [p.strip() for p in re.split(r"\s+[-–—]\s+", cleaned) if p.strip()]
    name = parts[0] if parts else None
    role = parts[1] if len(parts) >= 2 else None
    if name and len(name.split()) > 5:
        return None, None
    return name, role


def extract_profile_name_role(snippet: SearchSnippet) -> tuple[str | None, str | None]:
    """Extract (name, role) from LinkedIn title, falling back to structured profile headings."""
    name, role = parse_linkedin_title(snippet.title)
    if name is None:
        heading_match = re.search(r"^#\s+([A-Za-z][^\n]{1,60})$", snippet.content, re.MULTILINE)
        if heading_match:
            candidate = heading_match.group(1).strip()
            if 1 <= len(candidate.split()) <= 5:
                name = candidate
    if role is None:
        for pat in (
            r"^Current role:\s*(.+)$",
            r"^Headline:\s*(.+)$",
            r"^-\s+([^\n(]{3,60}?)\s*\(",
            r"^-\s+([^\n]{3,60})$",
        ):
            match = re.search(pat, snippet.content, re.MULTILINE)
            if match:
                role = match.group(1).strip()[:80]
                break
    return name, role


class SearchEnricher:
    """Tavily-primary search enricher with DuckDuckGo fallback and offline cache."""

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMClient | None = None,
        tavily_caller: SearchCaller | None = None,
        ddg_caller: SearchCaller | None = None,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self._tavily_caller = tavily_caller
        self._ddg_caller = ddg_caller

    def _cache_path(self, domain: str, query: str) -> Path:
        norm_domain = normalize_domain(domain)
        digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        return self.settings.cache_dir / norm_domain / "search" / f"{digest}.json"

    async def _call_tavily(self, query: str) -> list[SearchSnippet]:
        if (usage := active_usage.get()) is not None:
            usage.search_attempts += 1
        if self._tavily_caller is not None:
            return await self._tavily_caller(query)
        if not self.settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is not configured")

        async with httpx.AsyncClient(timeout=self.settings.request_timeout_s) as client:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.settings.tavily_api_key,
                    "query": query,
                    "search_depth": "basic",
                    "max_results": 5,
                },
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Tavily HTTP {resp.status_code}")
            resp.raise_for_status()
            data = resp.json()

        results: list[SearchSnippet] = []
        for item in data.get("results", []):
            results.append(
                SearchSnippet(
                    title=str(item.get("title", "")),
                    url=str(item.get("url", "")),
                    content=str(item.get("content", "")),
                    provider="tavily",
                )
            )
        return results

    async def _call_ddg(self, query: str) -> list[SearchSnippet]:
        if (usage := active_usage.get()) is not None:
            usage.search_attempts += 1
        if self._ddg_caller is not None:
            return await self._ddg_caller(query)

        def _sync_ddg() -> list[SearchSnippet]:
            from duckduckgo_search import DDGS

            out: list[SearchSnippet] = []
            with DDGS() as ddgs:
                for item in ddgs.text(query, max_results=5):
                    out.append(
                        SearchSnippet(
                            title=str(item.get("title", "")),
                            url=str(item.get("href", item.get("url", ""))),
                            content=str(item.get("body", item.get("snippet", ""))),
                            provider="duckduckgo",
                        )
                    )
            return out

        return await asyncio.to_thread(_sync_ddg)

    async def _search_with_fallback(
        self,
        domain: str,
        query: str,
        warnings: list[str],
    ) -> list[SearchSnippet]:
        cache_path = self._cache_path(domain, query)
        if self.settings.replay_mode == ReplayMode.FULL:
            if not cache_path.exists():
                warnings.append(f"Offline search cache miss for query: {query[:60]}")
                return []
            raw = cache_path.read_text(encoding="utf-8")
            import json

            return [SearchSnippet.model_validate(item) for item in json.loads(raw)]

        snippets: list[SearchSnippet] = []
        tavily_configured = self._tavily_caller is not None or bool(self.settings.tavily_api_key)
        if tavily_configured:
            try:
                snippets = await self._call_tavily(query)
            except Exception as exc:
                safe_exc = sanitize_error_message(exc, self.settings.active_secrets())
                warnings.append(f"Tavily failed ({safe_exc}); checking DuckDuckGo fallback")
                if self.settings.enable_search_fallback:
                    try:
                        snippets = await self._call_ddg(query)
                        warnings.append("Used DuckDuckGo fallback after Tavily failure")
                    except Exception as ddg_exc:
                        safe_ddg = sanitize_error_message(ddg_exc, self.settings.active_secrets())
                        warnings.append(f"DuckDuckGo fallback failed: {safe_ddg}")
        elif self.settings.enable_search_fallback:
            try:
                snippets = await self._call_ddg(query)
                warnings.append("TAVILY_API_KEY unset; used DuckDuckGo fallback")
            except Exception as ddg_exc:
                safe_ddg = sanitize_error_message(ddg_exc, self.settings.active_secrets())
                warnings.append(f"DuckDuckGo search failed: {safe_ddg}")
        else:
            warnings.append("Search disabled/unconfigured (no TAVILY_API_KEY)")

        if self.settings.save_cache and snippets:
            import json

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps([s.model_dump() for s in snippets], indent=2),
                encoding="utf-8",
            )
        return snippets

    async def enrich_leadership(
        self,
        domain: str,
        company_name: str | None,
        existing_leaders: list[LeadershipMember],
        max_calls: int,
    ) -> SearchEnrichmentResult:
        """Enrich missing leadership members or missing LinkedIn URLs via search."""
        if max_calls <= 0:
            return SearchEnrichmentResult(warnings=["Search budget exhausted"])

        norm_domain = normalize_domain(domain)
        company_label = company_name or norm_domain.split(".")[0]
        warnings: list[str] = []
        all_snippets: list[SearchSnippet] = []
        llm_metrics: list[LLMCallMetrics] = []
        search_calls = 0

        updated_leaders: list[LeadershipMember] = [m.model_copy() for m in existing_leaders]

        # 1. Fill missing LinkedIn URLs for already-discovered leaders
        for idx, member in enumerate(updated_leaders):
            if member.linkedin_url or search_calls >= max_calls:
                continue
            query = f'"{member.name}" "{company_label}" site:linkedin.com/in'
            search_calls += 1
            snippets = await self._search_with_fallback(norm_domain, query, warnings)
            for snip in snippets:
                if validate_linkedin_candidate(snip, company_name, norm_domain, member.name):
                    all_snippets.append(snip)
                    norm_li = normalize_linkedin_profile_url(snip.url)
                    if norm_li:
                        updated_leaders[idx] = member.model_copy(
                            update={
                                "linkedin_url": norm_li,
                                "discovery_method": snip.provider,
                                "source_url": snip.url,
                                "supporting_excerpt": snip.content or snip.title,
                                "verified": True,
                            }
                        )
                        break

        # 2. Discover founders/executives if leadership is empty OR lacks executive/founder coverage
        if (
            not updated_leaders or not has_executive_leader(updated_leaders)
        ) and search_calls < max_calls:
            query = f'"{company_label}" "{norm_domain}" founder OR CEO OR CTO site:linkedin.com/in'
            search_calls += 1
            snippets = await self._search_with_fallback(norm_domain, query, warnings)
            validated_snippets = [
                s for s in snippets if validate_linkedin_candidate(s, company_name, norm_domain)
            ]
            all_snippets.extend(validated_snippets)
            seen_names: set[str] = {m.name.strip().lower() for m in updated_leaders}
            for snip in validated_snippets:
                name, role = extract_profile_name_role(snip)
                norm_li = normalize_linkedin_profile_url(snip.url)
                affiliation = affiliated_role(snip, company_name, domain)
                if affiliation:
                    role = affiliation[0]
                if role:
                    role_low = role.lower()
                    if any(ic in role_low for ic in NON_LEADER_ROLE_KEYWORDS) and not any(
                        lk in role_low for lk in LEADERSHIP_ACCEPT_KEYWORDS
                    ):
                        continue
                if name and role and norm_li and name.lower() not in seen_names:
                    seen_names.add(name.lower())
                    updated_leaders.append(
                        LeadershipMember(
                            name=name,
                            role=role,
                            linkedin_url=norm_li,
                            source_url=snip.url,
                            supporting_excerpt=snip.content or snip.title,
                            discovery_method=snip.provider,
                            verified=True,
                        )
                    )

            if not updated_leaders and validated_snippets and self.llm_client is not None:
                valid_li_urls = {
                    u
                    for u in (normalize_linkedin_profile_url(s.url) for s in validated_snippets)
                    if u is not None
                }
                try:
                    draft, metrics = await self.llm_client.extract_from_search_snippets(
                        norm_domain,
                        company_name,
                        [s.model_dump() for s in validated_snippets],
                    )
                    llm_metrics.append(metrics)
                    for item in draft.leadership:
                        norm_li = normalize_linkedin_profile_url(item.linkedin_url or "")
                        if norm_li not in valid_li_urls:
                            norm_li = None
                        updated_leaders.append(
                            LeadershipMember(
                                name=item.name,
                                role=item.role,
                                linkedin_url=norm_li,
                                source_url=item.source_url,
                                supporting_excerpt=item.supporting_excerpt,
                                discovery_method=validated_snippets[0].provider,
                                verified=norm_li is not None,
                            )
                        )
                except Exception as exc:
                    safe_exc = sanitize_error_message(exc, self.settings.active_secrets())
                    warnings.append(f"Search snippet LLM parse failed: {safe_exc}")

        for member in updated_leaders:
            if search_calls >= max_calls:
                break
            if member.linkedin_url and abbreviated_name(member.name):
                query = f'site:{norm_domain} "{member.name.split()[0]}" founder OR CEO'
                search_calls += 1
                sources = await self._search_with_fallback(norm_domain, query, warnings)
                all_snippets.extend(s for s in sources if normalize_domain(s.url) == norm_domain)

        return SearchEnrichmentResult(
            leaders=[m for m in updated_leaders if m.discovery_method != "website"],
            snippets=all_snippets,
            search_calls=search_calls,
            llm_metrics=llm_metrics,
            warnings=warnings,
        )

    async def enrich_blocked_domain(
        self,
        domain: str,
        max_calls: int,
    ) -> SearchEnrichmentResult:
        """Recover partial overview/ICP/leadership via search when website crawl is blocked."""
        if max_calls <= 0:
            return SearchEnrichmentResult(warnings=["Search budget exhausted"])

        norm_domain = normalize_domain(domain)
        warnings: list[str] = []
        all_snippets: list[SearchSnippet] = []
        llm_metrics: list[LLMCallMetrics] = []
        search_calls = 0

        overview_query = f'"{norm_domain}" company product overview customers'
        search_calls += 1
        overview_snips = await self._search_with_fallback(norm_domain, overview_query, warnings)
        all_snippets.extend(overview_snips)

        leaders: list[LeadershipMember] = []
        validated_li_urls: set[str] = set()
        if search_calls < max_calls:
            li_query = f'"{norm_domain}" founder OR CEO site:linkedin.com/in'
            search_calls += 1
            li_snips = await self._search_with_fallback(norm_domain, li_query, warnings)
            for snip in li_snips:
                if validate_linkedin_candidate(snip, None, norm_domain):
                    all_snippets.append(snip)
                    name, role = extract_profile_name_role(snip)
                    norm_li = normalize_linkedin_profile_url(snip.url)
                    if norm_li:
                        validated_li_urls.add(norm_li)
                    if name and role and norm_li:
                        leaders.append(
                            LeadershipMember(
                                name=name,
                                role=role,
                                linkedin_url=norm_li,
                                source_url=snip.url,
                                supporting_excerpt=snip.content or snip.title,
                                discovery_method=snip.provider,
                                verified=True,
                            )
                        )

        fallback_company_name: str | None = None
        fallback_overview: str | None = None
        fallback_icp: str | None = None
        fallback_provenance: list[FieldProvenance] = []

        if all_snippets and self.llm_client is not None:
            try:
                draft, metrics = await self.llm_client.extract_from_search_snippets(
                    norm_domain,
                    None,
                    [s.model_dump() for s in all_snippets],
                )
                llm_metrics.append(metrics)
                fallback_company_name = draft.company_name
                fallback_overview = draft.company_overview
                fallback_icp = draft.target_audience_icp
                fallback_provenance = draft.provenance
                if not leaders:
                    for item in draft.leadership:
                        norm_li = normalize_linkedin_profile_url(item.linkedin_url or "")
                        if norm_li not in validated_li_urls:
                            norm_li = None
                        leaders.append(
                            LeadershipMember(
                                name=item.name,
                                role=item.role,
                                linkedin_url=norm_li,
                                source_url=item.source_url,
                                supporting_excerpt=item.supporting_excerpt,
                                discovery_method=all_snippets[0].provider,
                                verified=False,
                            )
                        )
            except Exception as exc:
                safe_exc = sanitize_error_message(exc, self.settings.active_secrets())
                warnings.append(f"Blocked-domain search extraction failed: {safe_exc}")

        return SearchEnrichmentResult(
            leaders=leaders,
            fallback_company_name=fallback_company_name,
            fallback_overview=fallback_overview,
            fallback_icp=fallback_icp,
            fallback_provenance=fallback_provenance,
            snippets=all_snippets,
            search_calls=search_calls,
            llm_metrics=llm_metrics,
            warnings=warnings,
        )
