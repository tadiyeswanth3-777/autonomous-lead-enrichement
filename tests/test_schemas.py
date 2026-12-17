"""Tests for Pydantic schemas, validators, and missing-data handling."""

import pytest
from pydantic import ValidationError

from app.schemas import (
    CompanyEnrichmentResult,
    ContactPoint,
    LeadershipMember,
    LLMExtractionResult,
)


def test_contact_point_strips_mailto_and_lowercases() -> None:
    cp = ContactPoint(
        email="mailto:Support@Example.IO?subject=Hello",
        source_url="https://example.io/contact",
    )
    assert cp.email == "support@example.io"
    assert cp.source_url == "https://example.io/contact"


def test_contact_point_rejects_invalid_email() -> None:
    with pytest.raises(ValidationError):
        ContactPoint(email="not-an-email", source_url="https://example.io")


def test_leadership_member_normalizes_placeholders_and_invalid_linkedin() -> None:
    member = LeadershipMember(
        name="Jane Doe",
        role="N/A",
        linkedin_url="https://twitter.com/janedoe",
        source_url="https://example.io/team",
    )
    assert member.role is None
    assert member.linkedin_url is None
    assert member.source_type == "website"


def test_leadership_member_keeps_valid_linkedin_and_external_attribution() -> None:
    member = LeadershipMember(
        name="Alex Smith",
        role="CEO & Co-Founder",
        linkedin_url="https://www.linkedin.com/in/alexsmith",
        source_url="https://linkedin.com/in/alexsmith",
        source_type="external_search",
    )
    assert member.linkedin_url == "https://www.linkedin.com/in/alexsmith"
    assert member.source_type == "external_search"


def test_llm_extraction_result_handles_missing_data_and_clamps_confidence() -> None:
    result = LLMExtractionResult(
        company_name="null",
        company_overview="",
        target_audience=["Developers", "developers", "N/A", "Platform Teams"],
        contact_points=[],
        leadership=[],
        confidence_score=1.4,
    )
    assert result.company_name is None
    assert result.company_overview is None
    assert result.target_audience == ["Developers", "Platform Teams"]
    assert result.confidence_score == 1.0


def test_company_enrichment_result_defaults_to_safe_empty_structure() -> None:
    record = CompanyEnrichmentResult(domain="example.com")
    dumped = record.model_dump(mode="json")
    assert dumped["domain"] == "example.com"
    assert dumped["target_audience"] == []
    assert dumped["contact_points"] == []
    assert dumped["leadership"] == []
    assert dumped["confidence_score"] == 0.0
    assert dumped["processing_status"] == "failed"
    assert dumped["token_usage"] == {"input_tokens": 0, "output_tokens": 0}
