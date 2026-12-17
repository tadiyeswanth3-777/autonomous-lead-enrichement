"""Optional Tavily web search integration for public founder/leadership attribution."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


@dataclass
class ExternalSearchSnippet:
    """Single external search result strictly attributed to its source URL."""

    title: str
    url: str
    content: str


class TavilySearchClient:
    """Queries Tavily for publicly indexed founder/leadership signals."""

    def __init__(self, api_key: str, *, timeout_seconds: float = 15.0) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    async def search_leadership(
        self, domain: str, company_name: Optional[str] = None, max_results: int = 5
    ) -> list[ExternalSearchSnippet]:
        """Search public web indexes for company founders, executives, and LinkedIn profiles."""
        target = company_name.strip() if company_name else domain
        query = f'"{target}" ({domain}) founders CEO leadership team LinkedIn'
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(TAVILY_SEARCH_URL, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "Tavily search HTTP %s for %s: %s",
                exc.response.status_code,
                domain,
                exc,
            )
            return []
        except Exception as exc:
            logger.warning("Tavily search failed for %s: %s", domain, exc)
            return []

        snippets: list[ExternalSearchSnippet] = []
        for item in data.get("results", []):
            url = str(item.get("url", "")).strip()
            title = str(item.get("title", "")).strip()
            content = " ".join(str(item.get("content", "")).split())
            if url and content:
                snippets.append(
                    ExternalSearchSnippet(
                        title=title or url,
                        url=url,
                        content=content[:800],
                    )
                )
        return snippets


def format_external_search_context(snippets: list[ExternalSearchSnippet]) -> str:
    """Format Tavily snippets with explicit attribution boundaries for the LLM."""
    if not snippets:
        return ""

    lines = [
        "=== EXTERNAL SEARCH RESULTS (TAVILY - NOT DIRECTLY FROM TARGET WEBSITE) ===",
        "IMPORTANT: Any leadership member or URL taken from this section MUST use "
        'source_type="external_search" and its exact external URL below.',
    ]
    for idx, snippet in enumerate(snippets, start=1):
        lines.append(
            f"[External Result {idx}] Source URL: {snippet.url}\n"
            f"Title: {snippet.title}\n"
            f"Snippet: {snippet.content}\n"
        )
    return "\n".join(lines)
