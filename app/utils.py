"""Shared utilities for URL normalization, domain validation, retries, and logging."""

from __future__ import annotations

import asyncio
import logging
import random
import re
from typing import Awaitable, Callable, Iterable, Optional, TypeVar
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

T = TypeVar("T")

DOMAIN_LABEL_RE = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$"
)
EMAIL_EXTRACT_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b"
)
TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
}
IGNORED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "domain.com",
    "yourdomain.com",
    "company.com",
    "sentry.io",
    "wixpress.com",
}
IGNORED_EMAIL_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js"}


def setup_logging(level: str = "INFO") -> None:
    """Configure consistent application-wide logging."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        root_logger.setLevel(numeric_level)


def strip_www(hostname: str) -> str:
    """Remove a leading `www.` prefix from a lowercase hostname."""
    host = hostname.strip().lower()
    return host[4:] if host.startswith("www.") else host


def normalize_domain_input(raw_input: str) -> tuple[str, str]:
    """Validate and normalize a domain or URL input into `(canonical_domain, start_url)`.

    Raises:
        ValueError: If the input is empty, malformed, or lacks a valid domain name.
    """
    candidate = raw_input.strip()
    if not candidate:
        raise ValueError("Domain input cannot be empty.")
    if any(ch.isspace() for ch in candidate):
        raise ValueError(f"Invalid domain '{raw_input}': whitespace is not allowed.")

    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme in '{raw_input}'.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    canonical_domain = strip_www(hostname)

    if not canonical_domain or not DOMAIN_LABEL_RE.match(canonical_domain):
        raise ValueError(f"Invalid domain name '{raw_input}'.")

    scheme = parsed.scheme.lower()
    start_url = f"{scheme}://{hostname}"
    return canonical_domain, start_url


def normalize_url(url: str, base_url: Optional[str] = None) -> Optional[str]:
    """Resolve and canonicalize an HTTP(S) URL for deduplication.

    Returns `None` for non-HTTP links (`mailto:`, `tel:`, `javascript:`, anchors).
    """
    raw = url.strip()
    if not raw or raw.startswith("#"):
        return None

    lowered = raw.lower()
    if lowered.startswith(("mailto:", "tel:", "javascript:", "data:", "sms:")):
        return None

    resolved = urljoin(base_url, raw) if base_url else raw
    parsed = urlparse(resolved)

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        return None

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        return None

    # Preserve non-default ports if explicitly present.
    port = parsed.port
    netloc = hostname
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{hostname}:{port}"

    # Normalize path: collapse duplicate slashes and strip trailing slash except root.
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/":
        path = path.rstrip("/") or "/"

    # Filter common tracking query params while preserving meaningful query strings.
    filtered_query_items = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS
    ]
    query = urlencode(sorted(filtered_query_items)) if filtered_query_items else ""

    return urlunparse((scheme, netloc, path, "", query, ""))


def is_same_domain(
    url: str,
    target_domain: str,
    *,
    allow_subdomains: bool = False,
) -> bool:
    """Return True if `url` belongs to `target_domain` (treating `www.` as equivalent)."""
    parsed = urlparse(url)
    host = strip_www((parsed.hostname or "").lower().rstrip("."))
    target = strip_www(target_domain.lower().rstrip("."))
    if not host or not target:
        return False
    if host == target:
        return True
    if allow_subdomains and host.endswith(f".{target}"):
        return True
    return False


def is_valid_public_email(email: str) -> bool:
    """Filter out placeholder emails, asset filenames (`icon@2x.png`), and noise."""
    cleaned = email.strip().lower()
    if "@" not in cleaned:
        return False
    local, domain = cleaned.rsplit("@", 1)
    if not local or len(local) > 64 or domain in IGNORED_EMAIL_DOMAINS:
        return False
    if any(cleaned.endswith(ext) for ext in IGNORED_EMAIL_EXTENSIONS):
        return False
    # Filter hex-hash-like sentry/tracking IDs (e.g. 32+ hex chars in local part).
    if re.fullmatch(r"[0-9a-f]{24,}", local):
        return False
    return True


def extract_emails_from_text(text: str) -> list[str]:
    """Extract unique, plausible email addresses from text in order of appearance."""
    seen: set[str] = set()
    results: list[str] = []
    for match in EMAIL_EXTRACT_RE.findall(text):
        email = match.lower()
        if email not in seen and is_valid_public_email(email):
            seen.add(email)
            results.append(email)
    return results


def deduplicate_preserve_order(items: Iterable[str]) -> list[str]:
    """Deduplicate strings while preserving first-seen order."""
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


async def async_retry_with_backoff(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    should_retry: Optional[Callable[[BaseException], bool]] = None,
    logger: Optional[logging.Logger] = None,
    operation_name: str = "operation",
) -> T:
    """Execute an async callable with exponential backoff and jitter."""
    attempt = 0
    while True:
        try:
            return await operation()
        except retry_on as exc:
            attempt += 1
            if should_retry is not None and not should_retry(exc):
                raise
            if attempt > max_retries:
                raise
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            jitter = random.uniform(0.0, delay * 0.25)
            wait_seconds = round(delay + jitter, 2)
            if logger:
                logger.warning(
                    "%s failed (attempt %d/%d): %s. Retrying in %.2fs...",
                    operation_name,
                    attempt,
                    max_retries,
                    exc,
                    wait_seconds,
                )
            await asyncio.sleep(wait_seconds)
