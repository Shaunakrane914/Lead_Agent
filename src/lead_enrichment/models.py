from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FieldProvenance(BaseModel):
    """Source attribution and verification state for an extracted field."""

    field_name: Literal[
        "company_overview",
        "target_audience_icp",
        "contact_points",
        "leadership",
    ]
    value_summary: str
    source_url: str
    supporting_excerpt: str
    verified: bool = False
    verification_method: str = "pending"


class ContactPoint(BaseModel):
    """Public or generic contact email discovered on the domain."""

    email: str
    label: Literal["general", "sales", "support", "press", "security", "other"] = "general"
    source_url: str
    supporting_excerpt: str = ""
    verified: bool = False


class LeadershipMember(BaseModel):
    """Executive, founder, or leadership team member with optional LinkedIn URL."""

    name: str
    role: str
    linkedin_url: str | None = None
    source_url: str
    supporting_excerpt: str = ""
    discovery_method: Literal["website", "tavily", "duckduckgo"] = "website"
    verified: bool = False


class ConfidenceBreakdown(BaseModel):
    """Deterministic separation of field completeness and evidence reliability."""

    completeness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    reliability_score: float = Field(default=0.0, ge=0.0, le=1.0)
    final_score: float = Field(default=0.0, ge=0.0, le=1.0)


class DomainTelemetry(BaseModel):
    """Per-domain performance, token savings, search, and API cost telemetry."""

    duration_s: float = 0.0
    pages_attempted: int = 0
    pages_succeeded: int = 0
    pages_deduplicated: int = 0
    raw_html_tokens: int = 0
    cleaned_markdown_tokens: int = 0
    token_savings_pct: float = 0.0
    llm_calls: int = 0
    llm_attempts: int = 0
    llm_failures: int = 0
    llm_cache_hits: int = 0
    llm_fallback_used: bool = False
    search_attempts: int = 0
    estimated_prompt_tokens: int = 0
    usage_incomplete: bool = False
    llm_provider_used: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    search_calls: int = 0
    retries: int = 0
    budget_exhausted: bool = False
    warnings: list[str] = Field(default_factory=list)


class CompanyIntelligence(BaseModel):
    """Final structured intelligence record exported per domain."""

    domain: str
    normalized_url: str
    status: Literal["success", "partial", "failed"]
    company_name: str | None = None
    company_overview: str | None = None
    target_audience_icp: str | None = None
    contact_points: list[ContactPoint] = Field(default_factory=list)
    leadership: list[LeadershipMember] = Field(default_factory=list)
    provenance: list[FieldProvenance] = Field(default_factory=list)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_breakdown: ConfidenceBreakdown = Field(default_factory=ConfidenceBreakdown)
    discovered_urls: list[str] = Field(default_factory=list)
    telemetry: DomainTelemetry = Field(default_factory=DomainTelemetry)
    errors: list[str] = Field(default_factory=list)


class RunMetadata(BaseModel):
    """Aggregate run-level metadata and cost/token summary."""

    generated_at: str
    replay_mode: str
    total_domains: int
    succeeded: int
    partial: int
    failed: int
    total_llm_calls: int
    total_llm_attempts: int = 0
    total_llm_failures: int = 0
    total_llm_cache_hits: int = 0
    total_search_attempts: int = 0
    usage_incomplete: bool = False
    wall_time_s: float | None = None
    total_search_calls: int
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    total_estimated_cost_usd: float | None = None
    avg_token_savings_pct: float = 0.0
    total_duration_s: float = 0.0


class RunReport(BaseModel):
    """Top-level JSON export payload."""

    run_metadata: RunMetadata
    results: list[CompanyIntelligence]


class PipelineEvent(BaseModel):
    """Genuine LangGraph node transition or execution event emitted during streaming."""

    domain: str
    node: str
    summary: str
    status: Literal["info", "ok", "partial", "failed"] = "info"
    timestamp_s: float = 0.0
