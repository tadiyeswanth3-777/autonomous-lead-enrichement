"""Playwright headless browser manager with anti-bot detection and JS render support."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from playwright.async_api import (
    Browser,
    BrowserContext,
    Error as PlaywrightError,
    Playwright,
    Response,
    Route,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

BLOCKED_RESOURCE_TYPES = {"image", "media", "font"}

CHALLENGE_TITLE_MARKERS = (
    "just a moment",
    "attention required",
    "access denied",
    "security check",
    "robot or human",
)

CHALLENGE_BODY_MARKERS = (
    "verify you are human",
    "enable javascript and cookies to continue",
    "checking your browser before accessing",
    "cf-browser-verification",
    "challenge-platform",
    "please complete the security check",
)


@dataclass
class BrowserFetchResult:
    """Raw output from fetching a single URL with Playwright."""

    requested_url: str
    final_url: str
    status_code: Optional[int]
    title: str
    html: str
    success: bool
    error: Optional[str] = None
    is_blocked: bool = False
    is_retryable: bool = False


class BrowserManager:
    """Manages a shared Playwright Chromium browser and isolated per-domain contexts."""

    def __init__(self, *, headless: bool = True, timeout_ms: int = 30000) -> None:
        self.headless = headless
        self.timeout_ms = timeout_ms
        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None

    async def __aenter__(self) -> "BrowserManager":
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def start(self) -> None:
        """Launch Playwright and Chromium browser."""
        if self._browser is not None:
            return
        logger.info("Initializing headless Chromium browser (headless=%s)...", self.headless)
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.headless,
            args=[
                "--disable-dev-shm-usage",
                "--no-sandbox",
            ],
        )

    async def close(self) -> None:
        """Cleanly shut down browser and Playwright runtime."""
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.debug("Error closing browser: %s", exc)
            self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.debug("Error stopping Playwright: %s", exc)
            self._playwright = None

    async def create_context(self) -> BrowserContext:
        """Create an isolated browser context for a single domain crawl."""
        if self._browser is None:
            await self.start()
        assert self._browser is not None
        context = await self._browser.new_context(
            user_agent=DEFAULT_USER_AGENT,
            viewport={"width": 1440, "height": 900},
            locale="en-US",
            java_script_enabled=True,
        )
        context.set_default_timeout(self.timeout_ms)
        context.set_default_navigation_timeout(self.timeout_ms)

        async def _abort_heavy_assets(route: Route) -> None:
            try:
                if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
                    await route.abort()
                else:
                    await route.continue_()
            except PlaywrightError:
                # Context or page may close while background assets are in flight.
                pass

        await context.route("**/*", _abort_heavy_assets)
        return context

    @staticmethod
    def _detect_antibot_block(
        status_code: Optional[int], title: str, html: str, body_text: str
    ) -> Optional[str]:
        """Detect anti-bot/CAPTCHA gates passively without attempting to bypass them."""
        lower_title = title.strip().lower()
        lower_text = body_text.strip().lower()
        lower_html = html[:20000].lower()

        if any(marker in lower_title for marker in CHALLENGE_TITLE_MARKERS):
            return f"Anti-bot or access challenge detected in title ('{title}')"

        if status_code in {403, 429} and len(lower_text) < 2000:
            return f"HTTP {status_code} access restriction or rate limit page"

        # Match explicit challenge markup or verification text only on sparse/interstitial pages.
        if len(lower_text) < 2500:
            for marker in CHALLENGE_BODY_MARKERS:
                if marker in lower_text or marker in lower_html:
                    return f"Anti-bot verification gate detected ('{marker}')"
            if "captcha" in lower_title or 'id="challenge-form"' in lower_html:
                return "CAPTCHA or challenge gate detected"

        return None

    async def fetch_page(
        self, context: BrowserContext, url: str, *, timeout_ms: Optional[int] = None
    ) -> BrowserFetchResult:
        """Navigate to `url`, wait for JS hydration, and return rendered HTML or error info."""
        effective_timeout = timeout_ms or self.timeout_ms
        page = await context.new_page()
        try:
            response: Optional[Response] = await page.goto(
                url, wait_until="domcontentloaded", timeout=effective_timeout
            )

            # Give client-side JS frameworks time to finish hydration without blocking on analytics.
            try:
                await page.wait_for_load_state(
                    "networkidle", timeout=min(effective_timeout, 5000)
                )
            except PlaywrightTimeoutError:
                logger.debug("networkidle timed out on %s; continuing with DOM content", url)

            await page.wait_for_timeout(450)
            body_text = await page.evaluate(
                "() => (document.body ? document.body.innerText || '' : '')"
            )
            if len(body_text.strip()) < 100:
                await page.wait_for_timeout(1200)
                body_text = await page.evaluate(
                    "() => (document.body ? document.body.innerText || '' : '')"
                )

            final_url = page.url or url
            status_code = response.status if response else None
            title = (await page.title()) or ""
            html = await page.content()

            block_reason = self._detect_antibot_block(status_code, title, html, body_text)
            if block_reason:
                logger.warning("Blocked on %s: %s", final_url, block_reason)
                return BrowserFetchResult(
                    requested_url=url,
                    final_url=final_url,
                    status_code=status_code,
                    title=title,
                    html=html,
                    success=False,
                    error=block_reason,
                    is_blocked=True,
                    is_retryable=False,
                )

            if status_code is not None and status_code >= 400:
                retryable = status_code in {408, 425, 429, 500, 502, 503, 504}
                return BrowserFetchResult(
                    requested_url=url,
                    final_url=final_url,
                    status_code=status_code,
                    title=title,
                    html="",
                    success=False,
                    error=f"HTTP {status_code} error at {final_url}",
                    is_blocked=status_code == 403,
                    is_retryable=retryable,
                )

            if not html.strip() or not body_text.strip():
                return BrowserFetchResult(
                    requested_url=url,
                    final_url=final_url,
                    status_code=status_code,
                    title=title,
                    html=html,
                    success=False,
                    error=f"Empty or unrendered page at {final_url}",
                    is_retryable=False,
                )

            return BrowserFetchResult(
                requested_url=url,
                final_url=final_url,
                status_code=status_code,
                title=title,
                html=html,
                success=True,
            )

        except PlaywrightTimeoutError as exc:
            return BrowserFetchResult(
                requested_url=url,
                final_url=url,
                status_code=None,
                title="",
                html="",
                success=False,
                error=f"Navigation timeout after {effective_timeout}ms: {exc}",
                is_retryable=True,
            )
        except PlaywrightError as exc:
            msg = str(exc)
            permanent_markers = (
                "ERR_NAME_NOT_RESOLVED",
                "ERR_INVALID_URL",
                "ERR_ABORTED",
                "ERR_CERT_",
            )
            is_permanent = any(marker in msg for marker in permanent_markers)
            return BrowserFetchResult(
                requested_url=url,
                final_url=url,
                status_code=None,
                title="",
                html="",
                success=False,
                error=f"Browser navigation error: {msg.splitlines()[0]}",
                is_retryable=not is_permanent,
            )
        except Exception as exc:
            return BrowserFetchResult(
                requested_url=url,
                final_url=url,
                status_code=None,
                title="",
                html="",
                success=False,
                error=f"Unexpected browser error: {exc}",
                is_retryable=False,
            )
        finally:
            try:
                await page.close()
            except Exception:
                pass
