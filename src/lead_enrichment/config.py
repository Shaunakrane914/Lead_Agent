from __future__ import annotations

import ipaddress
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ReplayMode(StrEnum):
    """Controls whether cached HTML or full offline artifacts are replayed."""

    OFF = "off"
    HTML = "html"
    FULL = "full"


# Documented USD pricing per 1M (input, output) tokens.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.7-flash": (0.50, 2.50),
    "gemini-3.6-flash": (0.50, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-4-argon": (0.50, 2.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "qwen/qwen3.8-27b": (0.80, 4.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "gpt-4o-mini": (0.15, 0.60),
}


def normalize_domain(raw: str) -> str:
    """Normalize a domain or URL into a lowercase bare hostname without www."""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"https://{cleaned}"
    parsed = urlparse(cleaned)
    host = (parsed.hostname or parsed.path.split("/")[0]).strip().lower()
    if host.startswith("www."):
        host = host[4:]
    return host.rstrip(".")


def is_safe_public_hostname(host: str) -> bool:
    """Reject localhost, loopback, link-local, and private network targets (SSRF protection)."""
    norm = normalize_domain(host)
    if not norm or norm in ("localhost", "ip6-localhost"):
        return False
    if norm.endswith((".local", ".internal", ".localhost")):
        return False
    try:
        ip = ipaddress.ip_address(norm)
    except ValueError:
        return True
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def deduplicate_domains(domains: list[str]) -> list[str]:
    """Normalize and deduplicate domains while preserving input order."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in domains:
        norm = normalize_domain(raw)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def estimate_cost_usd(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    """Estimate USD cost strictly from provider-reported token counts."""
    if input_tokens is None or output_tokens is None:
        return None
    rates = MODEL_PRICING_PER_1M.get(model)
    if rates is None:
        return None
    in_rate, out_rate = rates
    cost = (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys & Models
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.7-flash", "gemini-3.8-flash"]
    )
    groq_api_key: str | None = Field(default=None)
    groq_model: str = Field(default="qwen/qwen3.8-27b")
    tavily_api_key: str | None = Field(default=None)
    enable_search_fallback: bool = Field(default=True)

    # Execution Budgets
    max_concurrency: int = Field(default=3, ge=1, le=20)
    max_pages_per_domain: int = Field(default=6, ge=1, le=20)
    max_extract_retries: int = Field(default=2, ge=0, le=5)
    max_search_calls: int = Field(default=4, ge=0, le=15)
    max_tokens_per_domain: int = Field(default=60_000, ge=1_000)
    domain_timeout_s: float = Field(default=120.0, gt=0.05)
    request_timeout_s: float = Field(default=20.0, gt=0.05)

    # Cache & Replay
    replay_mode: ReplayMode = Field(default=ReplayMode.OFF)
    save_cache: bool = Field(default=False)
    cache_dir: Path = Field(default=Path(".cache"))
