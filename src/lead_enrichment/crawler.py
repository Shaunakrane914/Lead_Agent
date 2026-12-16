from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from playwright.async_api import Error as PlaywrightError
from pydantic import BaseModel
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from lead_enrichment.config import ReplayMode, Settings
from lead_enrichment.security import (
    DnsResolver,
    UrlSafetyResult,
    is_unsafe_ip_literal,
    normalize_domain,
    sanitize_error_message,
    validate_public_url_async,
)

BOT_BLOCK_MARKERS = (
    "verify you are human",
    "checking your browser",
    "cf-turnstile",
    "attention required! | cloudflare",
    "access denied",
    "enable javascript and cookies to continue",
    "px-captcha",
)


class CrawlPageResult(BaseModel):
    """Normalized fetch outcome for a single URL."""

    url: str
    final_url: str = ""
    status_code: int | None = None
    html: str = ""
    error_type: Literal["not_found", "blocked", "timeout", "network", "cache_miss"] | None = None
    error_message: str | None = None
    from_cache: bool = False
    retries: int = 0
    fetched_at: str = ""


def classify_http_status(
    status_code: int | None,
    html: str,
) -> Literal["not_found", "blocked", "network"] | None:
    """Classify HTTP status codes and anti-bot challenge pages without attempting bypass."""
    if status_code in (404, 410):
        return "not_found"
    if status_code in (401, 403, 429):
        return "blocked"
    if status_code is not None and status_code >= 500:
        return "network"

    lowered = html[:8000].lower()
    if any(marker in lowered for marker in BOT_BLOCK_MARKERS):
        return "blocked"
    return None


class _TransientFetchError(Exception):
    """Internal exception triggering bounded exponential backoff."""


class PlaywrightCrawler:
    """Resilient async Playwright crawler with HTML snapshot caching and replay."""

    def __init__(
        self,
        settings: Settings,
        fetcher_override: Callable[[str], Awaitable[CrawlPageResult]] | None = None,
        dns_resolver: DnsResolver | None = None,
    ) -> None:
        self.settings = settings
        self._fetcher_override = fetcher_override
        self._dns_resolver = dns_resolver
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._browser_lock = asyncio.Lock()
        self._blocked_page_reasons: dict[int, str] = {}

    async def __aenter__(self) -> PlaywrightCrawler:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        had_browser = self._playwright is not None or self._browser is not None or self._context is not None
        if self._context is not None:
            await self._context.close()
            self._context = None
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None
        if had_browser:
            await asyncio.sleep(0.05)

    async def _ensure_context(self) -> Any:
        async with self._browser_lock:
            if self._context is not None:
                return self._context
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(headless=True)
            self._context = await self._browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                viewport={"width": 1280, "height": 800},
                locale="en-US",
            )

            async def _guard_and_filter_route(route: Any) -> None:
                req = route.request
                req_url = req.url
                safety = await validate_public_url_async(
                    req_url,
                    resolve_dns=True,
                    resolver=self._dns_resolver,
                )
                if not safety.safe:
                    frame = getattr(req, "frame", None)
                    page_obj = getattr(frame, "page", None) if frame is not None else None
                    if page_obj is not None and getattr(req, "is_navigation_request", lambda: False)():
                        self._blocked_page_reasons[id(page_obj)] = (
                            safety.reason or "Blocked unsafe browser navigation target"
                        )
                    await route.abort("blockedbyclient")
                    return
                if req.resource_type in ("image", "media", "font"):
                    await route.abort()
                else:
                    await route.continue_()

            await self._context.route("**/*", _guard_and_filter_route)
            return self._context

    def _cache_path(self, domain: str, url: str) -> Path:
        norm_domain = normalize_domain(domain)
        canon_url = url.strip().rstrip("/")
        digest = hashlib.sha256(canon_url.encode("utf-8")).hexdigest()[:16]
        return self.settings.cache_dir / norm_domain / "html" / f"{digest}.json"

    def load_cached_page(self, domain: str, url: str) -> CrawlPageResult | None:
        path = self._cache_path(domain, url)
        if not path.exists():
            return None
        loaded = CrawlPageResult.model_validate_json(path.read_text(encoding="utf-8"))
        return loaded.model_copy(update={"from_cache": True})

    def save_cached_page(self, domain: str, result: CrawlPageResult) -> Path:
        path = self._cache_path(domain, result.url)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = result.model_copy(
            update={
                "fetched_at": result.fetched_at or datetime.now(UTC).isoformat(),
            }
        )
        path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
        return path

    async def _check_url_safety(self, url: str) -> UrlSafetyResult:
        should_resolve = self._dns_resolver is not None or (
            self._fetcher_override is None and self.settings.replay_mode == ReplayMode.OFF
        )
        return await validate_public_url_async(
            url,
            resolve_dns=should_resolve,
            resolver=self._dns_resolver,
        )

    async def _live_fetch_once(self, url: str) -> CrawlPageResult:
        if self._fetcher_override is not None:
            res = await self._fetcher_override(url)
            final_check = await self._check_url_safety(res.final_url or res.url)
            if not final_check.safe:
                return CrawlPageResult(
                    url=url,
                    final_url=res.final_url or res.url,
                    status_code=res.status_code,
                    error_type="blocked",
                    error_message=final_check.reason or "Blocked unsafe redirect target",
                )
            return res

        context = await self._ensure_context()
        page = await context.new_page()
        page_key = id(page)
        try:
            timeout_ms = int(self.settings.request_timeout_s * 1000)
            response = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            blocked_reason = self._blocked_page_reasons.get(page_key)
            if blocked_reason:
                return CrawlPageResult(
                    url=url,
                    final_url=page.url or url,
                    status_code=response.status if response is not None else None,
                    error_type="blocked",
                    error_message=blocked_reason,
                )

            try:
                await page.wait_for_load_state("networkidle", timeout=3500)
            except Exception:
                pass

            if response is not None and hasattr(response, "server_addr"):
                try:
                    addr_info = await response.server_addr()
                    remote_ip = (addr_info or {}).get("ipAddress", "")
                    if remote_ip and is_unsafe_ip_literal(remote_ip):
                        return CrawlPageResult(
                            url=url,
                            final_url=page.url or url,
                            status_code=response.status,
                            error_type="blocked",
                            error_message="Blocked DNS-rebinding or private-IP remote connection",
                        )
                except Exception:
                    pass

            status_code = response.status if response is not None else None
            final_url = page.url or url
            final_safety = await validate_public_url_async(
                final_url,
                resolve_dns=True,
                resolver=self._dns_resolver,
            )
            if not final_safety.safe:
                return CrawlPageResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    error_type="blocked",
                    error_message=final_safety.reason or "Blocked unsafe redirect target",
                )

            html = await page.content()
            error_type = classify_http_status(status_code, html)
            error_msg = f"HTTP {status_code}" if error_type else None
            if error_type == "blocked":
                error_msg = f"Access blocked or challenge detected (HTTP {status_code})"

            return CrawlPageResult(
                url=url,
                final_url=final_url,
                status_code=status_code,
                html=html,
                error_type=error_type,
                error_message=error_msg,
                from_cache=False,
                fetched_at=datetime.now(UTC).isoformat(),
            )
        finally:
            self._blocked_page_reasons.pop(page_key, None)
            await page.close()

    async def fetch_page(self, domain: str, url: str) -> CrawlPageResult:
        """Fetch a URL using replay cache if configured, otherwise Playwright with backoff."""
        safety = await self._check_url_safety(url)
        if not safety.safe:
            return CrawlPageResult(
                url=url,
                final_url=url,
                error_type="blocked",
                error_message=safety.reason or "Blocked private or non-public target",
            )

        if self.settings.replay_mode in (ReplayMode.HTML, ReplayMode.FULL):
            cached = self.load_cached_page(domain, url)
            if cached is not None:
                return cached
            return CrawlPageResult(
                url=url,
                final_url=url,
                error_type="cache_miss",
                error_message=f"No cached HTML snapshot for {url}",
                from_cache=False,
            )

        attempts = 0
        last_error: Exception | None = None
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(3),
                wait=wait_exponential(multiplier=0.2, min=0.2, max=2.0),
                retry=retry_if_exception_type(
                    (TimeoutError, OSError, _TransientFetchError, PlaywrightError)
                ),
                reraise=True,
            ):
                with attempt:
                    attempts += 1
                    res = await self._live_fetch_once(url)
                    if res.error_type == "network":
                        raise _TransientFetchError(res.error_message or "Server error")
                    res = res.model_copy(update={"retries": attempts - 1})
                    if self.settings.save_cache and res.html:
                        self.save_cached_page(domain, res)
                    return res
        except TimeoutError as exc:
            last_error = exc
            return CrawlPageResult(
                url=url,
                final_url=url,
                error_type="timeout",
                error_message=sanitize_error_message(exc, self.settings.active_secrets())
                or "Page load timed out",
                retries=max(0, attempts - 1),
            )
        except Exception as exc:
            last_error = exc
            msg = sanitize_error_message(exc, self.settings.active_secrets()) or type(exc).__name__
            err_type: Literal["timeout", "network"] = (
                "timeout" if "timeout" in msg.lower() else "network"
            )
            return CrawlPageResult(
                url=url,
                final_url=url,
                error_type=err_type,
                error_message=msg,
                retries=max(0, attempts - 1),
            )

        return CrawlPageResult(
            url=url,
            final_url=url,
            error_type="network",
            error_message=sanitize_error_message(last_error, self.settings.active_secrets())
            if last_error
            else "Fetch failed",
            retries=max(0, attempts - 1),
        )

    async def fetch_many(self, domain: str, urls: list[str]) -> list[CrawlPageResult]:
        """Fetch multiple subpages for a domain concurrently (bounded)."""
        if not urls:
            return []
        sem = asyncio.Semaphore(min(3, len(urls)))

        async def _bounded(target_url: str) -> CrawlPageResult:
            async with sem:
                return await self.fetch_page(domain, target_url)

        return list(await asyncio.gather(*(_bounded(u) for u in urls)))
