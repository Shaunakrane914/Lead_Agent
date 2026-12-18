from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from lead_enrichment.security import (
    is_safe_public_hostname,
    normalize_domain,
    sanitize_error_message,
    validate_public_url,
    validate_public_url_async,
)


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


__all__ = [
    "MODEL_PRICING_PER_1M",
    "ReplayMode",
    "Settings",
    "deduplicate_domains",
    "estimate_cost_usd",
    "is_safe_public_hostname",
    "normalize_domain",
    "sanitize_error_message",
    "validate_public_url",
    "validate_public_url_async",
]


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
    max_crawl_depth: int = Field(default=3, ge=0, le=8)
    max_extract_retries: int = Field(default=2, ge=0, le=5)
    max_search_calls: int = Field(default=4, ge=0, le=15)
    max_tokens_per_domain: int = Field(default=60_000, ge=1_000)
    domain_timeout_s: float = Field(default=120.0, gt=0.05)
    request_timeout_s: float = Field(default=20.0, gt=0.05)

    # Cache & Replay
    replay_mode: ReplayMode = Field(default=ReplayMode.OFF)
    save_cache: bool = Field(default=False)
    cache_dir: Path = Field(default=Path(".cache"))

    # Frontend Live Access & Safety Limits
    app_live_access_key: str | None = Field(default=None)
    app_max_domains_per_run: int = Field(default=5, ge=1, le=20)
    app_rate_limit_cooldown_s: float = Field(default=15.0, ge=0.0)

    def active_secrets(self) -> tuple[str, ...]:
        """Return configured secret strings for scrubbing before logging or UI display."""
        return tuple(
            val
            for val in (
                self.gemini_api_key,
                self.groq_api_key,
                self.tavily_api_key,
                self.app_live_access_key,
            )
            if val
        )
