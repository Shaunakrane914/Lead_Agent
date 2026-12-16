import asyncio
from pathlib import Path
from types import SimpleNamespace

from lead_enrichment.config import Settings, normalize_domain
from lead_enrichment.crawler import CrawlPageResult, PlaywrightCrawler
from lead_enrichment.llm import LLMClient, ProviderResponse
from lead_enrichment.security import (
    is_unsafe_ip_literal,
    sanitize_error_message,
    validate_public_url,
)


def test_normalize_domain_rejects_unsafe_schemes() -> None:
    assert normalize_domain("file:///etc/passwd") == ""
    assert normalize_domain("javascript:alert(1)") == ""
    assert normalize_domain("ftp://files.example.com") == ""
    assert normalize_domain("https://www.Example.com/team") == "example.com"


def test_validate_public_url_blocks_schemes_ipv6_cgnat_and_dns_ssrf() -> None:
    assert validate_public_url("file:///etc/passwd", resolve_dns=False).safe is False
    assert validate_public_url("ftp://example.com", resolve_dns=False).safe is False
    assert validate_public_url("http://[::1]:8080/", resolve_dns=False).safe is False
    assert validate_public_url("http://[fe80::1]/", resolve_dns=False).safe is False
    assert validate_public_url("http://[fc00::1]/", resolve_dns=False).safe is False
    assert validate_public_url("http://[::ffff:127.0.0.1]/", resolve_dns=False).safe is False
    assert validate_public_url("http://100.64.0.10/", resolve_dns=False).safe is False
    assert validate_public_url("http://metadata.google.internal/", resolve_dns=False).safe is False
    assert validate_public_url("https://user:pass@example.com/", resolve_dns=False).safe is False

    # DNS resolution returning private or IPv6-ULA IP must be blocked even for innocent domain names
    res_private = validate_public_url(
        "https://rebind.example.com",
        resolve_dns=True,
        resolver=lambda host, port: ["10.12.0.5"],
    )
    assert res_private.safe is False
    assert "private" in (res_private.reason or "").lower()

    res_v6 = validate_public_url(
        "https://v6internal.example.com",
        resolve_dns=True,
        resolver=lambda host, port: ["fd12:3456::1"],
    )
    assert res_v6.safe is False

    res_public = validate_public_url(
        "https://postman.com",
        resolve_dns=True,
        resolver=lambda host, port: ["93.184.216.34"],
    )
    assert res_public.safe is True


def test_crawler_blocks_unsafe_redirect_and_rebinding_dns(tmp_path: Path) -> None:
    async def redirecting_fetcher(url: str) -> CrawlPageResult:
        return CrawlPageResult(
            url=url,
            final_url="http://internal-hop.example.com/admin",
            status_code=200,
            html="<html>secret</html>",
        )

    settings = Settings(_env_file=None, cache_dir=tmp_path)
    crawler = PlaywrightCrawler(
        settings,
        fetcher_override=redirecting_fetcher,
        dns_resolver=lambda host, port: ["169.254.169.254"] if "internal-hop" in host else ["93.184.216.34"],
    )

    async def _run() -> CrawlPageResult:
        async with crawler:
            return await crawler.fetch_page("public.example.com", "https://public.example.com")

    res = asyncio.run(_run())
    assert res.error_type == "blocked"
    assert res.html == ""


def test_crawler_route_and_server_addr_catch_subrequests_and_rebinding(tmp_path: Path) -> None:
    assert is_unsafe_ip_literal("127.0.0.1") is True
    assert is_unsafe_ip_literal("::ffff:192.168.1.5") is True
    assert is_unsafe_ip_literal("93.184.216.34") is False

    class FakeRequest:
        def __init__(self, url: str, resource_type: str = "fetch", is_nav: bool = False) -> None:
            self.url = url
            self.resource_type = resource_type
            self.frame = SimpleNamespace(page=None)
            self._is_nav = is_nav

        def is_navigation_request(self) -> bool:
            return self._is_nav

    class FakeRoute:
        def __init__(self, req: FakeRequest) -> None:
            self.request = req
            self.aborted: str | None = None
            self.continued = False

        async def abort(self, error_code: str | None = None) -> None:
            self.aborted = error_code or "aborted"

        async def continue_(self) -> None:
            self.continued = True

    settings = Settings(_env_file=None, cache_dir=tmp_path)
    crawler = PlaywrightCrawler(
        settings,
        dns_resolver=lambda host, port: ["127.0.0.1"] if "evil-sub" in host else ["93.184.216.34"],
    )

    # Exercise the exact URL guard helper invoked by Playwright route interception
    sub_route = FakeRoute(FakeRequest("http://evil-sub.example.com/secret.json"))
    unsafe_check = asyncio.run(crawler._check_url_safety(sub_route.request.url))
    assert unsafe_check.safe is False

    safe_check = asyncio.run(crawler._check_url_safety("https://postman.com/pricing"))
    assert safe_check.safe is True


def test_sanitize_error_message_and_llm_secret_scrubbing(tmp_path: Path) -> None:
    raw = (
        "Failed calling https://api.example.com?key=supersecretvalue123 "
        "with token AIzaSyDummySecretTokenValue123456 and tvly-dev-secret-999 and gsk_secret_888"
    )
    cleaned = sanitize_error_message(raw, secrets=("my-runtime-passphrase",))
    assert "supersecretvalue123" not in cleaned
    assert "AIzaSyDummySecretTokenValue123456" not in cleaned
    assert "tvly-dev-secret-999" not in cleaned
    assert "gsk_secret_888" not in cleaned
    assert "[REDACTED" in cleaned
    assert sanitize_error_message(TimeoutError()) == "TimeoutError"

    async def leaky_gemini(sp: str, up: str) -> ProviderResponse:
        raise RuntimeError("401 Unauthorized for secretKey99999 AIzaSyLeakyKey1234567890")

    settings = Settings(
        _env_file=None,
        gemini_api_key="secretKey99999",
        max_extract_retries=0,
        cache_dir=tmp_path,
    )
    client = LLMClient(settings, gemini_caller=leaky_gemini)
    try:
        asyncio.run(client.extract_intelligence("acme.ai", []))
        raise AssertionError("Expected RuntimeError")
    except RuntimeError as exc:
        msg = str(exc)
        assert "secretKey99999" not in msg
        assert "AIzaSyLeakyKey1234567890" not in msg
