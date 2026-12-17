"""Internal link discovery, prioritization, deduplication, and gap-driven ranking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from app.utils import is_same_domain, normalize_url

logger = logging.getLogger(__name__)

# Priority URL path patterns (higher weight = stronger company intelligence signal).
HIGH_PRIORITY_PATH_WEIGHTS: dict[str, int] = {
    "leadership": 120,
    "team": 115,
    "founders": 115,
    "executives": 115,
    "people": 105,
    "about": 105,
    "about-us": 105,
    "who-we-are": 100,
    "company": 100,
    "our-story": 95,
    "mission": 85,
    "contact": 95,
    "contact-us": 95,
    "get-in-touch": 90,
    "pricing": 75,
    "plans": 65,
    "careers": 70,
    "jobs": 60,
    "enterprise": 60,
    "customers": 55,
    "solutions": 50,
    "platform": 45,
    "product": 45,
    "security": 35,
    "press": 45,
    "newsroom": 40,
}

ANCHOR_KEYWORD_WEIGHTS: dict[str, int] = {
    "leadership": 45,
    "founders": 45,
    "team": 40,
    "about us": 40,
    "about": 30,
    "company": 35,
    "contact": 35,
    "get in touch": 30,
    "pricing": 25,
    "careers": 25,
    "who we are": 35,
    "enterprise": 20,
    "customers": 20,
}

EXCLUDED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".zip",
    ".tar",
    ".gz",
    ".xml",
    ".json",
    ".css",
    ".js",
    ".mp4",
    ".mp3",
    ".woff",
    ".woff2",
}

NOISE_PATH_PREFIXES = (
    "/blog/",
    "/posts/",
    "/articles/",
    "/changelog/",
    "/release-notes/",
    "/docs/",
    "/documentation/",
    "/api-reference/",
    "/reference/",
    "/guides/",
    "/tutorials/",
    "/legal/",
    "/privacy",
    "/terms",
    "/cookie",
    "/gdpr",
    "/login",
    "/signin",
    "/sign-in",
    "/signup",
    "/sign-up",
    "/register",
    "/auth/",
    "/status",
    "/download",
    "/cdn-cgi/",
)


@dataclass
class DiscoveredLink:
    """Metadata and priority scoring for a discovered internal URL."""

    url: str
    anchor_text: str = ""
    base_score: int = 0
    matched_tags: set[str] = field(default_factory=set)


@dataclass
class IntelligenceNeeds:
    """Tracks which intelligence categories are still missing during an agent run."""

    need_overview: bool = True
    need_audience: bool = True
    need_contacts: bool = True
    need_leadership: bool = True


class PageDiscovery:
    """Discovers, deduplicates, filters, and prioritizes same-domain URLs."""

    def __init__(self, target_domain: str) -> None:
        self.target_domain = target_domain
        self.visited_urls: set[str] = set()
        self.candidates: dict[str, DiscoveredLink] = {}

    def mark_visited(self, url: str) -> None:
        """Record a normalized URL (and redirect targets) as already visited."""
        normalized = normalize_url(url)
        if normalized:
            self.visited_urls.add(normalized)
            self.candidates.pop(normalized, None)

    def _is_excluded_path(self, path: str) -> bool:
        lower_path = path.lower()
        if any(lower_path.endswith(ext) for ext in EXCLUDED_EXTENSIONS):
            return True
        if any(lower_path.startswith(prefix) for prefix in NOISE_PATH_PREFIXES):
            return True
        # Skip deep job-posting or pagination paths while keeping `/careers` or `/jobs`.
        segments = [seg for seg in lower_path.split("/") if seg]
        if len(segments) >= 3:
            return True
        if len(segments) == 2 and segments[0] in {"careers", "jobs"}:
            return True
        return False

    def _score_link(self, url: str, anchor_text: str) -> tuple[int, set[str]]:
        parsed = urlparse(url)
        path = parsed.path.lower()
        segments = [seg for seg in path.split("/") if seg]
        score = 0
        tags: set[str] = set()

        for seg in segments:
            if seg in HIGH_PRIORITY_PATH_WEIGHTS:
                score += HIGH_PRIORITY_PATH_WEIGHTS[seg]
                tags.add(seg)
            else:
                for keyword, weight in HIGH_PRIORITY_PATH_WEIGHTS.items():
                    if keyword in seg:
                        score += int(weight * 0.75)
                        tags.add(keyword)
                        break

        lower_anchor = " ".join(anchor_text.lower().split())
        # Match longer multi-word keywords first and skip redundant shorter substrings.
        matched_anchor_phrases: list[str] = []
        for keyword, weight in sorted(
            ANCHOR_KEYWORD_WEIGHTS.items(), key=lambda item: -len(item[0])
        ):
            if keyword in lower_anchor and not any(
                keyword in longer for longer in matched_anchor_phrases
            ):
                score += weight
                tags.add(keyword.replace(" ", "-"))
                matched_anchor_phrases.append(keyword)

        if parsed.query:
            score -= 25

        # Slight preference for concise top-level pages (`/about` over `/company/overview`).
        if len(segments) == 1:
            score += 15
        elif len(segments) == 0:
            score -= 50

        return score, tags

    def extract_and_register(self, html: str, base_url: str) -> list[DiscoveredLink]:
        """Parse `html` for internal links, filter noise, deduplicate, and score."""
        try:
            soup = BeautifulSoup(html, "lxml")
        except Exception:
            soup = BeautifulSoup(html, "html.parser")

        newly_added: list[DiscoveredLink] = []
        for anchor in soup.find_all("a", href=True):
            href = str(anchor.get("href", "")).strip()
            normalized = normalize_url(href, base_url=base_url)
            if not normalized:
                continue
            if not is_same_domain(normalized, self.target_domain):
                continue
            if normalized in self.visited_urls:
                continue

            parsed = urlparse(normalized)
            if self._is_excluded_path(parsed.path):
                continue

            raw_text = anchor.get_text(" ", strip=True) or str(anchor.get("aria-label", "")).strip()
            anchor_text = " ".join(raw_text.split())[:120]
            score, tags = self._score_link(normalized, anchor_text)

            # Skip low-signal mystery pages that have neither priority URL keywords nor relevant anchor.
            if score <= 15:
                continue

            existing = self.candidates.get(normalized)
            if existing is None:
                link = DiscoveredLink(
                    url=normalized,
                    anchor_text=anchor_text,
                    base_score=score,
                    matched_tags=tags,
                )
                self.candidates[normalized] = link
                newly_added.append(link)
            else:
                if score > existing.base_score:
                    existing.base_score = score
                existing.matched_tags.update(tags)
                if not existing.anchor_text and anchor_text:
                    existing.anchor_text = anchor_text

        return newly_added

    def rank_candidates(self, needs: IntelligenceNeeds, limit: int = 10) -> list[DiscoveredLink]:
        """Dynamically rank candidate URLs according to remaining intelligence gaps."""
        scored: list[tuple[int, DiscoveredLink]] = []
        for link in self.candidates.values():
            if link.url in self.visited_urls:
                continue

            dynamic_score = link.base_score
            tags_and_url = f"{link.url.lower()} {' '.join(link.matched_tags)}"

            if needs.need_leadership:
                if any(k in tags_and_url for k in ("team", "leadership", "founder", "people")):
                    dynamic_score += 100
                elif any(k in tags_and_url for k in ("about", "company")):
                    dynamic_score += 40
            if needs.need_contacts:
                if any(k in tags_and_url for k in ("contact", "get-in-touch", "support")):
                    dynamic_score += 100
                elif "about" in tags_and_url:
                    dynamic_score += 30
            if (needs.need_overview or needs.need_audience) and any(
                k in tags_and_url
                for k in ("about", "company", "pricing", "enterprise", "customers", "solutions", "product")
            ):
                dynamic_score += 65

            scored.append((dynamic_score, link))

        scored.sort(key=lambda item: (-item[0], len(item[1].url), item[1].url))
        return [item[1] for item in scored[:limit]]
