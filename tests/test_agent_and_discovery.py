"""Tests for URL normalization, domain validation, discovery deduplication, and fault isolation."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agent import LeadEnrichmentAgent
from app.browser import BrowserFetchResult
from app.config import Settings
from app.page_discovery import IntelligenceNeeds, PageDiscovery
from app.schemas import ContactPoint, LeadershipMember, LLMExtractionResult
from app.search import ExternalSearchSnippet
from app.utils import is_same_domain, normalize_domain_input, normalize_url


def test_domain_normalization_and_validation() -> None:
    domain, start_url = normalize_domain_input("https://www.supabase.com/pricing?ref=nav")
    assert domain == "supabase.com"
    assert start_url == "https://www.supabase.com"

    domain2, start_url2 = normalize_domain_input("vapi.ai")
    assert domain2 == "vapi.ai"
    assert start_url2 == "https://vapi.ai"

    with pytest.raises(ValueError):
        normalize_domain_input("not a valid domain")
    with pytest.raises(ValueError):
        normalize_domain_input("")


def test_url_normalization_and_same_domain_filtering() -> None:
    u1 = normalize_url("/about/?utm_source=x#team", base_url="https://postman.com/")
    u2 = normalize_url("https://postman.com/about", base_url="https://postman.com/")
    assert u1 == "https://postman.com/about"
    assert u1 == u2

    assert normalize_url("mailto:sales@postman.com", base_url="https://postman.com") is None
    assert normalize_url("javascript:void(0)", base_url="https://postman.com") is None

    assert is_same_domain("https://www.postman.com/company", "postman.com") is True
    assert is_same_domain("https://github.com/postmanlabs", "postman.com") is False


def test_page_discovery_deduplicates_and_prioritizes_intelligence_routes() -> None:
    html = """
    <html><body>
      <a href="/blog/2025/launch-post">Read our blog post</a>
      <a href="/privacy">Privacy Policy</a>
      <a href="/about/">About Us</a>
      <a href="/about#history">About Us</a>
      <a href="/team">Leadership Team</a>
      <a href="/contact">Contact</a>
      <a href="https://external.org/about">External About</a>
      <a href="/whitepaper.pdf">PDF</a>
    </body></html>
    """
    discovery = PageDiscovery("example.com")
    discovery.mark_visited("https://example.com")
    discovery.extract_and_register(html, base_url="https://example.com")

    urls = list(discovery.candidates.keys())
    assert "https://example.com/about" in urls
    assert "https://example.com/team" in urls
    assert "https://example.com/contact" in urls
    # Blog posts, privacy, external links, and PDFs should be excluded.
    assert all("blog" not in u and "privacy" not in u and "external.org" not in u and ".pdf" not in u for u in urls)

    ranked_leadership = discovery.rank_candidates(
        IntelligenceNeeds(
            need_overview=False,
            need_audience=False,
            need_contacts=False,
            need_leadership=True,
        )
    )
    assert ranked_leadership[0].url == "https://example.com/team"

    ranked_contacts = discovery.rank_candidates(
        IntelligenceNeeds(
            need_overview=False,
            need_audience=False,
            need_contacts=True,
            need_leadership=False,
        )
    )
    assert ranked_contacts[0].url == "https://example.com/contact"


@pytest.mark.asyncio
async def test_agent_isolates_domain_failures_and_grounds_extractions() -> None:
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="fake-key",
        openai_api_key=None,
        model_name="gemini-2.5-flash",
        tavily_api_key=None,
        enable_tavily_search=False,
        max_pages_per_domain=3,
        page_timeout_ms=5000,
        max_concurrent_domains=2,
        agentic_navigation=False,
        headless=True,
        max_content_chars_per_page=4000,
        max_total_chars_for_llm=15000,
        custom_input_cost_per_1m=None,
        custom_output_cost_per_1m=None,
        log_level="WARNING",
    )

    mock_browser = MagicMock()
    mock_context = AsyncMock()
    mock_browser.create_context = AsyncMock(return_value=mock_context)

    async def _fake_fetch(_ctx: object, url: str, **_kwargs: object) -> BrowserFetchResult:
        if "failing.example" in url:
            return BrowserFetchResult(
                requested_url=url,
                final_url=url,
                status_code=None,
                title="",
                html="",
                success=False,
                error="Browser navigation error: net::ERR_NAME_NOT_RESOLVED",
                is_retryable=False,
            )
        if url.rstrip("/") == "https://good.example":
            return BrowserFetchResult(
                requested_url=url,
                final_url="https://good.example",
                status_code=200,
                title="Good Example",
                html="""
                <html><body><main>
                  <h1>Good Example Platform</h1>
                  <p>Good Example provides cloud API testing tools for engineering teams.</p>
                  <a href="/about">About Us</a>
                </main></body></html>
                """,
                success=True,
            )
        return BrowserFetchResult(
            requested_url=url,
            final_url="https://good.example/about",
            status_code=200,
            title="About Good Example",
            html="""
            <html><body><main>
              <h1>Leadership</h1>
              <p>Founded by Jane Founder, CEO of Good Example.</p>
              <a href="mailto:hello@good.example">Email Us</a>
            </main></body></html>
            """,
            success=True,
        )

    mock_browser.fetch_page = AsyncMock(side_effect=_fake_fetch)

    mock_extractor = MagicMock()
    # Include one hallucinated email and one fabricated LinkedIn URL to test grounding filter!
    mock_extractor.extract_intelligence = AsyncMock(
        return_value=LLMExtractionResult(
            company_name="Good Example",
            company_overview=(
                "Good Example provides cloud API testing tools. "
                "Engineering teams use it to validate APIs faster."
            ),
            target_audience=["Engineering teams"],
            contact_points=[
                ContactPoint(email="hello@good.example", source_url="https://good.example/about"),
                ContactPoint(email="fake@good.example", source_url="https://good.example/about"),
            ],
            leadership=[
                LeadershipMember(
                    name="Jane Founder",
                    role="CEO",
                    linkedin_url="https://www.linkedin.com/in/fabricated-profile",
                    source_url="https://good.example/about",
                )
            ],
            confidence_score=0.95,
        )
    )

    agent = LeadEnrichmentAgent(
        settings,
        browser_manager=mock_browser,
        llm_extractor=mock_extractor,
    )
    results = await agent.run(["invalid domain", "https://failing.example", "https://good.example"])

    assert len(results) == 3
    assert results[0].processing_status == "failed"
    assert results[1].processing_status == "failed"
    assert results[2].processing_status == "success"
    assert results[2].company_name == "Good Example"
    assert [c.email for c in results[2].contact_points] == ["hello@good.example"]
    # Fabricated LinkedIn URL must be stripped while real name remains grounded.
    assert len(results[2].leadership) == 1
    assert results[2].leadership[0].name == "Jane Founder"
    assert results[2].leadership[0].linkedin_url is None


def test_external_search_attribution_enforced() -> None:
    extraction = LLMExtractionResult(
        company_name="Good Example",
        company_overview="Sentence one. Sentence two.",
        target_audience=["Developers"],
        contact_points=[],
        leadership=[
            LeadershipMember(
                name="John External",
                role="Co-Founder",
                linkedin_url="https://www.linkedin.com/in/johnexternal",
                source_url="https://news.ycombinator.com/item?id=123",
                source_type="website",  # Intentionally wrong; grounding must fix to external_search!
            )
        ],
        confidence_score=0.8,
    )
    snippets = [
        ExternalSearchSnippet(
            title="John External - Co-Founder",
            url="https://news.ycombinator.com/item?id=123",
            content="John External is Co-Founder at Good Example (https://www.linkedin.com/in/johnexternal).",
        )
    ]

    _, _, _, _, leaders, _ = LeadEnrichmentAgent._ground_extraction(
        domain="good.example",
        extraction=extraction,
        cleaned_pages=[],
        scraped_pages=[],
        external_snippets=snippets,
    )
    assert len(leaders) == 1
    assert leaders[0].source_type == "external_search"
    assert leaders[0].source_url == "https://news.ycombinator.com/item?id=123"


@pytest.mark.asyncio
async def test_agent_handles_missing_credentials_gracefully() -> None:
    from app.browser import BrowserManager

    settings = Settings(
        llm_provider="gemini",
        gemini_api_key=None,
        openai_api_key=None,
        model_name="gemini-2.5-flash",
        tavily_api_key=None,
        enable_tavily_search=False,
        max_pages_per_domain=2,
        page_timeout_ms=5000,
        max_concurrent_domains=1,
        agentic_navigation=False,
        headless=True,
        max_content_chars_per_page=4000,
        max_total_chars_for_llm=15000,
        custom_input_cost_per_1m=None,
        custom_output_cost_per_1m=None,
        log_level="WARNING",
    )
    mock_browser = MagicMock()
    mock_browser.create_context = AsyncMock(return_value=AsyncMock())
    mock_browser.fetch_page = AsyncMock(
        return_value=BrowserFetchResult(
            requested_url="https://acme.io",
            final_url="https://acme.io",
            status_code=200,
            title="Acme IO | Home",
            html='<html><body><main><h1>Acme IO</h1><a href="mailto:hello@acme.io">Email</a></main></body></html>',
            success=True,
        )
    )

    agent = LeadEnrichmentAgent(settings, browser_manager=mock_browser)
    results = await agent.run(["https://acme.io"])

    assert len(results) == 1
    res = results[0]
    assert res.processing_status == "partial"
    assert res.pages_analyzed == ["https://acme.io"]
    assert [c.email for c in res.contact_points] == ["hello@acme.io"]
    assert res.confidence_score == 0.0
    assert res.token_usage.input_tokens == 0
    assert any("GEMINI_API_KEY" in err for err in res.errors)

    # Verify anti-bot detection identifies interstitial gates without false positives on normal pages.
    assert BrowserManager._detect_antibot_block(403, "Just a moment...", "<html></html>", "") is not None
    assert (
        BrowserManager._detect_antibot_block(
            200,
            "Postman | API Platform",
            "<html><body>" + ("API docs " * 400) + "</body></html>",
            "API docs " * 400,
        )
        is None
    )

