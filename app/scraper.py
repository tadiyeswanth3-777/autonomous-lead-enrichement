"""Page scraping wrapper with transient retry and exponential backoff."""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Optional

from playwright.async_api import BrowserContext

from app.browser import BrowserFetchResult, BrowserManager

logger = logging.getLogger(__name__)


@dataclass
class ScrapedPage:
    """Normalized page scrape outcome returned to the agent."""

    requested_url: str
    final_url: str
    status_code: Optional[int]
    title: str
    html: str
    success: bool
    error: Optional[str] = None
    is_blocked: bool = False


class PageScraper:
    """Scrapes pages via `BrowserManager` and retries transient navigation failures."""

    def __init__(
        self,
        browser_manager: BrowserManager,
        *,
        max_retries: int = 2,
        base_delay: float = 1.0,
    ) -> None:
        self.browser_manager = browser_manager
        self.max_retries = max_retries
        self.base_delay = base_delay

    async def scrape(
        self, context: BrowserContext, url: str, *, timeout_ms: Optional[int] = None
    ) -> ScrapedPage:
        """Fetch a single URL, retrying only transient network/timeout errors."""
        attempt = 0
        last_result: Optional[BrowserFetchResult] = None

        while attempt <= self.max_retries:
            result = await self.browser_manager.fetch_page(
                context, url, timeout_ms=timeout_ms
            )
            last_result = result
            if result.success or not result.is_retryable or attempt >= self.max_retries:
                break

            attempt += 1
            delay = self.base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 0.4)
            logger.warning(
                "Transient error on %s (%s). Retrying attempt %d/%d in %.2fs...",
                url,
                result.error,
                attempt,
                self.max_retries,
                delay,
            )
            await asyncio.sleep(delay)

        assert last_result is not None
        return ScrapedPage(
            requested_url=last_result.requested_url,
            final_url=last_result.final_url,
            status_code=last_result.status_code,
            title=last_result.title,
            html=last_result.html,
            success=last_result.success,
            error=last_result.error,
            is_blocked=last_result.is_blocked,
        )
