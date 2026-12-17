"""Tests for LLM structured extraction, invalid JSON retries, rate limits, and cost tracking."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from app.config import Settings
from app.cost_tracker import DomainCostMetrics
from app.llm_extractor import LLMExtractionError, LLMExtractor, MissingCredentialsError


def _make_settings(*, api_key: str | None = "test-key", model: str = "gemini-2.5-flash") -> Settings:
    return Settings(
        llm_provider="gemini",
        gemini_api_key=api_key,
        openai_api_key=None,
        model_name=model,
        tavily_api_key=None,
        enable_tavily_search=False,
        max_pages_per_domain=5,
        page_timeout_ms=10000,
        max_concurrent_domains=2,
        agentic_navigation=True,
        headless=True,
        max_content_chars_per_page=4000,
        max_total_chars_for_llm=20000,
        custom_input_cost_per_1m=None,
        custom_output_cost_per_1m=None,
        log_level="WARNING",
    )


@pytest.mark.asyncio
async def test_extractor_raises_on_missing_credentials() -> None:
    extractor = LLMExtractor(_make_settings(api_key=None))
    metrics = DomainCostMetrics(model_name="gemini-2.5-flash")

    with pytest.raises(MissingCredentialsError):
        await extractor.extract_intelligence(
            domain="example.com",
            context_text="=== SOURCE URL: https://example.com ===",
            metrics=metrics,
        )


@pytest.mark.asyncio
async def test_extractor_retries_and_repairs_invalid_json() -> None:
    extractor = LLMExtractor(_make_settings())
    metrics = DomainCostMetrics(model_name="gemini-2.5-flash")

    invalid_json = '{"company_name": "Acme", "contact_points": [{"email": "bad-email"}]}'
    valid_json = """```json
    {
      "company_name": "Acme Corp",
      "company_overview": "Acme Corp builds developer tools. Teams use Acme to automate APIs.",
      "target_audience": ["API developers"],
      "contact_points": [{"email": "hello@acme.com", "source_url": "https://acme.com/contact"}],
      "leadership": [],
      "confidence_score": 0.85
    }
    ```"""

    mock_gemini = AsyncMock(
        side_effect=[
            (invalid_json, None, 100, 30),
            (valid_json, None, 150, 60),
        ]
    )
    extractor._call_gemini = mock_gemini  # type: ignore[method-assign]

    result = await extractor.extract_intelligence(
        domain="acme.com",
        context_text="=== SOURCE URL: https://acme.com ===",
        metrics=metrics,
        max_parse_retries=2,
    )

    assert result.company_name == "Acme Corp"
    assert result.contact_points[0].email == "hello@acme.com"
    assert metrics.input_tokens == 250
    assert metrics.output_tokens == 90
    assert mock_gemini.await_count == 2


@pytest.mark.asyncio
async def test_extractor_raises_after_exhausting_parse_retries() -> None:
    extractor = LLMExtractor(_make_settings())
    metrics = DomainCostMetrics(model_name="gemini-2.5-flash")

    extractor._call_gemini = AsyncMock(  # type: ignore[method-assign]
        return_value=("not valid json at all", None, 50, 10)
    )

    with pytest.raises(LLMExtractionError):
        await extractor.extract_intelligence(
            domain="acme.com",
            context_text="sample",
            metrics=metrics,
            max_parse_retries=1,
        )
    assert metrics.llm_calls == 2


@pytest.mark.asyncio
async def test_extractor_retries_transient_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    extractor = LLMExtractor(_make_settings())
    metrics = DomainCostMetrics(model_name="gemini-2.5-flash")

    async def _fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("app.utils.asyncio.sleep", _fast_sleep)

    valid_json = (
        '{"company_name": "Acme", "company_overview": "Overview one. Overview two.", '
        '"target_audience": ["Developers"], "contact_points": [], "leadership": [], '
        '"confidence_score": 0.7}'
    )
    rate_limit_exc = RuntimeError("429 ResourceExhausted: rate limit exceeded")
    extractor._call_gemini = AsyncMock(  # type: ignore[method-assign]
        side_effect=[rate_limit_exc, (valid_json, None, 120, 40)]
    )

    result = await extractor.extract_intelligence(
        domain="acme.com",
        context_text="sample",
        metrics=metrics,
    )
    assert result.company_name == "Acme"
    assert metrics.input_tokens == 120
    assert metrics.output_tokens == 40


def test_cost_tracker_computes_estimated_cost_and_custom_overrides() -> None:
    metrics = DomainCostMetrics(model_name="gemini-2.5-flash")
    assert metrics.estimated_cost_usd == 0.0

    metrics.add_usage(1_000_000, 500_000, note="test")
    # Default gemini-2.5-flash pricing: $0.15/1M input + $0.60/1M output = 0.15 + 0.30 = 0.45
    assert metrics.estimated_cost_usd == 0.45

    custom = DomainCostMetrics(
        model_name="custom-model",
        custom_input_cost_per_1m=2.0,
        custom_output_cost_per_1m=4.0,
    )
    custom.add_usage(500_000, 250_000)
    assert custom.estimated_cost_usd == 2.0
