import asyncio
from pathlib import Path

from lead_enrichment.config import ReplayMode, Settings
from lead_enrichment.crawler import CrawlPageResult, PlaywrightCrawler, classify_http_status


def test_classify_http_status() -> None:
    assert classify_http_status(200, "<html><body>Welcome to Acme</body></html>") is None
    assert classify_http_status(404, "Page Not Found") == "not_found"
    assert classify_http_status(403, "Forbidden") == "blocked"
    assert classify_http_status(429, "Too Many Requests") == "blocked"
    assert (
        classify_http_status(200, "<html>Just a moment... Cloudflare Turnstile verify you are human</html>")
        == "blocked"
    )


def test_crawler_html_cache_save_and_replay(tmp_path: Path) -> None:
    writer_settings = Settings(_env_file=None, cache_dir=tmp_path, save_cache=True)
    writer = PlaywrightCrawler(writer_settings)
    sample = CrawlPageResult(
        url="https://acme.ai",
        final_url="https://acme.ai/",
        status_code=200,
        html="<html><body><h1>Acme</h1></body></html>",
        error_type=None,
        from_cache=False,
    )
    writer.save_cached_page("acme.ai", sample)

    replay_settings = Settings(_env_file=None, cache_dir=tmp_path, replay_mode=ReplayMode.FULL)
    crawler = PlaywrightCrawler(replay_settings)

    async def _run() -> tuple[CrawlPageResult, CrawlPageResult]:
        async with crawler:
            hit = await crawler.fetch_page("acme.ai", "https://acme.ai")
            miss = await crawler.fetch_page("acme.ai", "https://acme.ai/missing")
            return hit, miss

    hit, miss = asyncio.run(_run())
    assert hit.from_cache is True
    assert hit.status_code == 200
    assert "Acme" in hit.html
    assert hit.error_type is None

    assert miss.error_type == "cache_miss"
    assert miss.from_cache is False


def test_crawler_retries_transient_errors_and_does_not_retry_404(tmp_path: Path) -> None:
    calls = 0

    async def flaky_fetcher(url: str) -> CrawlPageResult:
        nonlocal calls
        calls += 1
        if "notfound" in url:
            return CrawlPageResult(
                url=url,
                final_url=url,
                status_code=404,
                html="Not Found",
                error_type="not_found",
                error_message="HTTP 404",
            )
        if calls < 2:
            raise TimeoutError("timed out")
        return CrawlPageResult(url=url, final_url=url, status_code=200, html="<html>OK</html>")

    settings = Settings(_env_file=None, cache_dir=tmp_path)
    crawler = PlaywrightCrawler(settings, fetcher_override=flaky_fetcher)

    async def _run() -> tuple[CrawlPageResult, CrawlPageResult]:
        async with crawler:
            ok = await crawler.fetch_page("acme.ai", "https://acme.ai")
            missing = await crawler.fetch_page("acme.ai", "https://acme.ai/notfound")
            return ok, missing

    ok, missing = asyncio.run(_run())
    assert ok.status_code == 200
    assert calls == 3  # 2 attempts for https://acme.ai + 1 attempt (no retry) for 404
    assert missing.error_type == "not_found"


def test_crawler_retries_playwright_native_timeout_error(tmp_path: Path) -> None:
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    calls = 0

    async def pw_flaky_fetcher(url: str) -> CrawlPageResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise PlaywrightTimeoutError("Page.goto: Timeout 20000ms exceeded.")
        return CrawlPageResult(url=url, final_url=url, status_code=200, html="<html>OK</html>")

    settings = Settings(_env_file=None, cache_dir=tmp_path)
    crawler = PlaywrightCrawler(settings, fetcher_override=pw_flaky_fetcher)

    async def _run() -> CrawlPageResult:
        async with crawler:
            return await crawler.fetch_page("acme.ai", "https://acme.ai")

    res = asyncio.run(_run())
    assert res.status_code == 200
    assert res.retries == 1
    assert calls == 2


def test_crawler_blocks_private_network_ssrf_targets(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, cache_dir=tmp_path)
    crawler = PlaywrightCrawler(settings)

    async def _run() -> CrawlPageResult:
        async with crawler:
            return await crawler.fetch_page("127.0.0.1", "http://127.0.0.1:8080/admin")

    res = asyncio.run(_run())
    assert res.error_type == "blocked"
    assert "private" in (res.error_message or "").lower()
