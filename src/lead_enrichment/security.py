from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from urllib.parse import urlparse

IpObj = ipaddress.IPv4Address | ipaddress.IPv6Address
DnsResolver = Callable[[str, int], list[str]]

CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
BENCHMARK_NETWORK = ipaddress.ip_network("198.18.0.0/15")
DOCUMENTATION_V4_NETWORKS = (
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
)
DOCUMENTATION_V6_NETWORKS = (
    ipaddress.ip_network("2001:db8::/32"),
    ipaddress.ip_network("100::/64"),
)

UNSAFE_HOST_EXACT = frozenset(
    {
        "localhost",
        "ip6-localhost",
        "ip6-loopback",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)
UNSAFE_HOST_SUFFIXES = (".local", ".internal", ".localhost", ".localdomain", ".home.arpa")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_-]{16,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"tvly-[0-9A-Za-z_-]{6,}"), "[REDACTED_TAVILY_KEY]"),
    (re.compile(r"gsk_[0-9A-Za-z_-]{6,}"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"\bsk-[0-9A-Za-z_-]{12,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bgh[pousr]_[0-9A-Za-z_]{12,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+=]+"), r"\1[REDACTED]"),
    (
        re.compile(r"(?i)([?&](?:api_?key|key|token|secret|access_token)=)[^&\s'\"]+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)((?:api_?key|access_?key|secret|password)\s*[:=]\s*[\"']?)[^\"'\s,}]+([\"']?)"
        ),
        r"\1[REDACTED]\2",
    ),
)


@dataclass(frozen=True)
class UrlSafetyResult:
    """Outcome of strict URL, scheme, hostname, and DNS/IP SSRF validation."""

    safe: bool
    normalized_host: str
    resolved_ips: list[str]
    reason: str | None = None


def is_unsafe_ip(ip_obj: IpObj) -> bool:
    """Return True if an IPv4/IPv6 address is private, loopback, link-local, CGNAT, or special-use."""
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return True

    if isinstance(ip_obj, ipaddress.IPv4Address):
        if ip_obj in CGNAT_NETWORK or ip_obj in BENCHMARK_NETWORK:
            return True
        if any(ip_obj in net for net in DOCUMENTATION_V4_NETWORKS):
            return True
        return False

    # Unwrap IPv4-mapped, 6to4, and Teredo IPv6 addresses to catch dual-stack SSRF bypasses.
    if ip_obj.ipv4_mapped is not None and is_unsafe_ip(ip_obj.ipv4_mapped):
        return True
    if ip_obj.sixtofour is not None and is_unsafe_ip(ip_obj.sixtofour):
        return True
    if ip_obj.teredo is not None:
        client_ip, server_ip = ip_obj.teredo
        if is_unsafe_ip(client_ip) or is_unsafe_ip(server_ip):
            return True
    if any(ip_obj in net for net in DOCUMENTATION_V6_NETWORKS):
        return True
    return False


def is_unsafe_ip_literal(value: str) -> bool:
    """Parse an IPv4/IPv6 literal (with optional zone ID/brackets) and check safety."""
    cleaned = value.strip().strip("[]").split("%", 1)[0]
    try:
        ip_obj = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    return is_unsafe_ip(ip_obj)


def normalize_domain(raw: str) -> str:
    """Normalize an HTTP/HTTPS domain or URL into a lowercase bare hostname without www."""
    cleaned = raw.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return ""
    if "://" in cleaned:
        scheme = cleaned.split("://", 1)[0].lower()
        if scheme not in ("http", "https"):
            return ""
    elif ":" in cleaned.split("/", 1)[0] and not cleaned.startswith("["):
        prefix = cleaned.split(":", 1)[0].lower()
        # Reject non-HTTP pseudo-schemes like javascript:, data:, file:
        if prefix in ("javascript", "data", "vbscript", "file", "ftp", "gopher"):
            return ""
        cleaned = f"https://{cleaned}"
    else:
        cleaned = f"https://{cleaned}"

    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return ""
    if parsed.scheme.lower() not in ("http", "https"):
        return ""
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    if not host or any(ch.isspace() for ch in host):
        return ""
    return host


def is_safe_public_hostname(host: str) -> bool:
    """Check static hostname/IP rules rejecting localhost, metadata hosts, and internal IP literals."""
    raw = host.strip()
    if not raw or any(ch.isspace() or ord(ch) < 32 for ch in raw):
        return False
    if "://" in raw:
        parsed = urlparse(raw)
        if parsed.scheme.lower() not in ("http", "https"):
            return False
        candidate = (parsed.hostname or "").strip().lower().rstrip(".")
    else:
        candidate = raw.strip("[]").split("%", 1)[0].lower().rstrip(".")
        if candidate.startswith("www."):
            candidate = candidate[4:]

    if not candidate or candidate in UNSAFE_HOST_EXACT:
        return False
    if any(candidate.endswith(suffix) for suffix in UNSAFE_HOST_SUFFIXES):
        return False

    try:
        ip_obj = ipaddress.ip_address(candidate)
    except ValueError:
        return True
    return not is_unsafe_ip(ip_obj)


def _default_dns_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM)
    ips: list[str] = []
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0]).split("%", 1)[0]
        if ip_str not in seen:
            seen.add(ip_str)
            ips.append(ip_str)
    return ips


def validate_public_url(
    url: str,
    *,
    resolve_dns: bool = True,
    resolver: DnsResolver | None = None,
) -> UrlSafetyResult:
    """Validate URL scheme, hostname, port, IPv4/IPv6 ranges, and DNS resolution against SSRF."""
    raw = url.strip()
    if not raw or any(ord(ch) < 32 for ch in raw):
        return UrlSafetyResult(False, "", [], "Blocked malformed or empty target URL")

    try:
        parsed = urlparse(raw)
    except ValueError:
        return UrlSafetyResult(False, "", [], "Blocked unparseable target URL")

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return UrlSafetyResult(False, "", [], f"Blocked unsafe URL scheme: {scheme or 'missing'}")

    if parsed.username or parsed.password:
        return UrlSafetyResult(False, "", [], "Blocked URL containing embedded credentials")

    host = (parsed.hostname or "").strip().strip("[]").split("%", 1)[0].lower().rstrip(".")
    if not is_safe_public_hostname(host):
        return UrlSafetyResult(
            False,
            host,
            [],
            f"Blocked private, loopback, metadata, or non-public host: {host or 'empty'}",
        )

    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        return UrlSafetyResult(False, host, [], f"Blocked URL with invalid port on {host}")

    # Literal IPs have already been validated by is_safe_public_hostname.
    try:
        ipaddress.ip_address(host)
        return UrlSafetyResult(True, host, [host], None)
    except ValueError:
        pass

    if not resolve_dns:
        return UrlSafetyResult(True, host, [], None)

    resolve_fn = resolver or _default_dns_resolver
    try:
        ips = resolve_fn(host, port)
    except OSError:
        return UrlSafetyResult(True, host, [], None)

    for ip_str in ips:
        cleaned_ip = ip_str.strip().strip("[]").split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(cleaned_ip)
        except ValueError:
            return UrlSafetyResult(False, host, ips, f"Blocked unparseable DNS target IP for {host}")
        if is_unsafe_ip(ip_obj):
            return UrlSafetyResult(
                False,
                host,
                ips,
                f"Blocked SSRF target {host}: resolves to private or non-public IP",
            )

    return UrlSafetyResult(True, host, ips, None)


async def validate_public_url_async(
    url: str,
    *,
    resolve_dns: bool = True,
    resolver: DnsResolver | None = None,
) -> UrlSafetyResult:
    """Async wrapper running DNS-aware SSRF validation off the event loop."""
    if not resolve_dns or resolver is not None:
        return validate_public_url(url, resolve_dns=resolve_dns, resolver=resolver)
    return await asyncio.to_thread(validate_public_url, url, resolve_dns=True, resolver=None)


def sanitize_error_message(
    raw: str | Exception,
    secrets: Sequence[str] = (),
    max_len: int = 240,
) -> str:
    """Strip credentials, API keys, and verbose provider quota internals from error messages."""
    text = str(raw) if raw is not None else ""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return type(raw).__name__ if isinstance(raw, Exception) else "Unknown error"

    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "[REDACTED]")

    for pattern, repl in _SECRET_PATTERNS:
        text = pattern.sub(repl, text)

    # Collapse huge vendor JSON quota walls into safe structured summaries.
    if "RESOURCE_EXHAUSTED" in text and "{'error':" in text:
        text = re.sub(
            r"429\s+RESOURCE_EXHAUSTED\.\s*\{'error':.*",
            "429 RESOURCE_EXHAUSTED (provider quota/rate limit reached)",
            text,
        )
    elif "{'error':" in text and len(text) > 180:
        prefix = text.split("{'error':", 1)[0].strip()
        text = f"{prefix} (provider error details redacted for brevity)".strip()

    if len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text
