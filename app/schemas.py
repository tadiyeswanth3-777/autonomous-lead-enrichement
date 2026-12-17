"""Pydantic v2 schemas for structured LLM extraction, navigation, and final output."""

from __future__ import annotations

import re
from typing import Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
PLACEHOLDER_STRINGS = {"", "n/a", "na", "none", "null", "unknown", "not available", "unavailable"}


def _clean_optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned.lower() in PLACEHOLDER_STRINGS:
        return None
    return cleaned


def _validate_http_url(value: Optional[str]) -> Optional[str]:
    cleaned = _clean_optional_text(value)
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return cleaned


class ContactPoint(BaseModel):
    """A publicly discovered company contact email with its source URL."""

    model_config = ConfigDict(extra="ignore")

    email: str = Field(..., description="Publicly listed generic company email address.")
    source_url: Optional[str] = Field(
        default=None,
        description="URL of the page where this email address was found.",
    )

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned.lower().startswith("mailto:"):
            cleaned = cleaned[7:].split("?")[0].strip()
        cleaned = cleaned.lower()
        if not EMAIL_PATTERN.match(cleaned):
            raise ValueError(f"Invalid email format: {value!r}")
        return cleaned

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: Optional[str]) -> Optional[str]:
        return _validate_http_url(value)


class LeadershipMember(BaseModel):
    """A discovered executive, founder, or leadership team member."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(..., description="Full name of the leader or founder.")
    role: Optional[str] = Field(default=None, description="Job title or role at the company.")
    linkedin_url: Optional[str] = Field(
        default=None,
        description="Public LinkedIn profile URL if explicitly observed.",
    )
    source_url: Optional[str] = Field(
        default=None,
        description="Exact webpage or external search URL supporting this record.",
    )
    source_type: Literal["website", "external_search"] = Field(
        default="website",
        description="Whether found directly on the target website or via external search.",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in PLACEHOLDER_STRINGS:
            raise ValueError("Leadership member name cannot be empty or a placeholder.")
        return cleaned

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)

    @field_validator("linkedin_url")
    @classmethod
    def validate_linkedin_url(cls, value: Optional[str]) -> Optional[str]:
        url = _validate_http_url(value)
        if not url:
            return None
        parsed = urlparse(url)
        if "linkedin.com" not in parsed.netloc.lower():
            return None
        # Reject generic placeholder profile URLs.
        if parsed.path.rstrip("/").lower() in {"", "/in", "/company", "/in/example"}:
            return None
        return url

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: Optional[str]) -> Optional[str]:
        return _validate_http_url(value)


class LLMExtractionResult(BaseModel):
    """Structured intelligence payload returned by the LLM."""

    model_config = ConfigDict(extra="ignore")

    company_name: Optional[str] = Field(
        default=None,
        description="Official name of the company.",
    )
    company_overview: Optional[str] = Field(
        default=None,
        description="Concise two-sentence description of what the company does based only on evidence.",
    )
    target_audience: list[str] = Field(
        default_factory=list,
        description="Intended customers, buyer personas, or ideal customer profiles.",
    )
    contact_points: list[ContactPoint] = Field(
        default_factory=list,
        description="Publicly visible generic company contact email addresses.",
    )
    leadership: list[LeadershipMember] = Field(
        default_factory=list,
        description="Key leadership, founders, or executives strictly grounded in source content.",
    )
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0 reflecting evidence completeness.",
    )
    confidence_reasoning: Optional[str] = Field(
        default=None,
        description="Short justification for the assigned confidence score.",
    )

    @field_validator("company_name", "company_overview", "confidence_reasoning")
    @classmethod
    def normalize_optional_strings(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)

    @field_validator("target_audience")
    @classmethod
    def clean_target_audience(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in values:
            val = _clean_optional_text(item)
            if val and val.lower() not in seen:
                seen.add(val.lower())
                cleaned.append(val)
        return cleaned

    @field_validator("confidence_score", mode="before")
    @classmethod
    def clamp_confidence(cls, value: object) -> float:
        try:
            score = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.0
        return round(min(max(score, 0.0), 1.0), 2)


class NavigationDecision(BaseModel):
    """Structured response for optional LLM-guided link selection."""

    model_config = ConfigDict(extra="ignore")

    selected_urls: list[str] = Field(
        default_factory=list,
        description="Ordered list of candidate URLs most likely to fill missing intelligence.",
    )
    reasoning: Optional[str] = Field(
        default=None,
        description="Brief explanation of why these URLs were prioritized.",
    )


class TokenUsage(BaseModel):
    """LLM token consumption counters."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class CompanyEnrichmentResult(BaseModel):
    """Final per-domain JSON report written to output/output.json."""

    company_name: Optional[str] = None
    domain: str
    company_overview: Optional[str] = None
    target_audience: list[str] = Field(default_factory=list)
    contact_points: list[ContactPoint] = Field(default_factory=list)
    leadership: list[LeadershipMember] = Field(default_factory=list)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    pages_analyzed: list[str] = Field(default_factory=list)
    processing_status: Literal["success", "partial", "failed"] = "failed"
    errors: list[str] = Field(default_factory=list)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    model_name: Optional[str] = None
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    cost_is_estimated: bool = True
    pages_failed: int = Field(default=0, ge=0)
    processing_time_seconds: float = Field(default=0.0, ge=0.0)
