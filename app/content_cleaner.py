"""HTML cleaning, deterministic signal extraction, and Markdown conversion for LLMs."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag

from app.utils import deduplicate_preserve_order, extract_emails_from_text, is_valid_public_email

logger = logging.getLogger(__name__)

BOILERPLATE_TAGS = ("script", "style", "noscript", "svg", "iframe", "canvas", "template")
CHROME_TAGS = ("nav", "footer", "aside")
NOISE_CLASS_OR_ID_RE = re.compile(
    r"(?:cookie|consent|gdpr|banner|popup|modal|newsletter-popup|breadcrumb|social-share)",
    re.IGNORECASE,
)


@dataclass
class CleanedPageContent:
    """Structured clean text and deterministic signals extracted from one webpage."""

    url: str
    title: str = ""
    site_name: str = ""
    meta_description: str = ""
    markdown_content: str = ""
    discovered_emails: list[str] = field(default_factory=list)
    discovered_linkedin_urls: list[str] = field(default_factory=list)
    json_ld_facts: list[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return len(self.markdown_content)


class ContentCleaner:
    """Transforms raw HTML into clean, deduplicated Markdown organized by source URL."""

    def __init__(self, *, max_chars_per_page: int = 6000) -> None:
        self.max_chars_per_page = max_chars_per_page

    @staticmethod
    def _parse_soup(html: str) -> BeautifulSoup:
        try:
            return BeautifulSoup(html, "lxml")
        except Exception:
            return BeautifulSoup(html, "html.parser")

    @staticmethod
    def _extract_json_ld(soup: BeautifulSoup) -> list[str]:
        """Extract concise factual statements from schema.org JSON-LD blocks."""
        facts: list[str] = []

        def _walk_json(node: Any) -> None:
            if isinstance(node, list):
                for item in node:
                    _walk_json(item)
                return
            if not isinstance(node, dict):
                return

            if "@graph" in node:
                _walk_json(node["@graph"])

            node_type = str(node.get("@type", "")).lower()
            interesting_types = {"organization", "corporation", "softwareapplication", "person", "website"}
            if any(t in node_type for t in interesting_types):
                name = node.get("name")
                desc = node.get("description")
                email = node.get("email")
                if isinstance(name, str) and name.strip():
                    facts.append(f"Schema Name ({node.get('@type')}): {name.strip()}")
                if isinstance(desc, str) and desc.strip():
                    facts.append(f"Schema Description: {' '.join(desc.split())[:400]}")
                if isinstance(email, str) and is_valid_public_email(email):
                    facts.append(f"Schema Email: {email.strip().lower()}")

                for key in ("founder", "founders", "employee", "member"):
                    people = node.get(key)
                    if isinstance(people, dict):
                        people = [people]
                    if isinstance(people, list):
                        for person in people:
                            if isinstance(person, dict) and person.get("name"):
                                role = person.get("jobTitle") or key
                                same_as = person.get("sameAs")
                                extra = f" ({role})" if role else ""
                                if isinstance(same_as, str) and "linkedin.com" in same_as.lower():
                                    extra += f" [LinkedIn: {same_as}]"
                                facts.append(f"Schema Person: {person['name']}{extra}")

                same_as = node.get("sameAs")
                if isinstance(same_as, list):
                    for link in same_as:
                        if isinstance(link, str) and "linkedin.com" in link.lower():
                            facts.append(f"Schema LinkedIn: {link}")

        for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
            raw = script.string or script.get_text()
            if not raw or not raw.strip():
                continue
            try:
                parsed = json.loads(raw)
                _walk_json(parsed)
            except (json.JSONDecodeError, TypeError):
                continue

        return deduplicate_preserve_order(facts)

    @staticmethod
    def _extract_contact_signals(soup: BeautifulSoup) -> tuple[list[str], list[str]]:
        """Extract `mailto:`/text emails and LinkedIn URLs before stripping nav/footer."""
        emails: list[str] = []
        linkedin_urls: list[str] = []

        for anchor in soup.find_all("a", href=True):
            href = str(anchor.get("href", "")).strip()
            lower_href = href.lower()
            if lower_href.startswith("mailto:"):
                candidate = href[7:].split("?")[0].strip().lower()
                if is_valid_public_email(candidate):
                    emails.append(candidate)
            elif "linkedin.com/" in lower_href:
                parsed = urlparse(href)
                if parsed.scheme in {"http", "https"} and (
                    "/in/" in parsed.path.lower() or "/company/" in parsed.path.lower()
                ):
                    clean_li = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
                    label = " ".join(anchor.get_text(" ", strip=True).split())
                    if label and label.lower() not in {"linkedin", "follow us"}:
                        linkedin_urls.append(f"{label}: {clean_li}")
                    else:
                        linkedin_urls.append(clean_li)

        full_text = soup.get_text(" ", strip=True)
        emails.extend(extract_emails_from_text(full_text))

        return deduplicate_preserve_order(emails), deduplicate_preserve_order(linkedin_urls)

    @staticmethod
    def _strip_noise_elements(soup: BeautifulSoup, *, strip_chrome: bool = True) -> None:
        for tag in soup.find_all(BOILERPLATE_TAGS):
            tag.decompose()

        if strip_chrome:
            for tag in soup.find_all(CHROME_TAGS):
                tag.decompose()

        for tag in list(soup.find_all(True)):
            if not isinstance(tag, Tag) or tag.attrs is None:
                continue
            tag_id = str(tag.get("id", ""))
            raw_classes = tag.get("class") or []
            class_str = " ".join(raw_classes) if isinstance(raw_classes, list) else str(raw_classes)
            role = str(tag.get("role", ""))
            if (
                NOISE_CLASS_OR_ID_RE.search(tag_id)
                or NOISE_CLASS_OR_ID_RE.search(class_str)
                or role.lower() in {"navigation", "banner"}
            ):
                # Do not delete the entire body or main wrapper if it carries a generic class.
                if tag.name not in {"html", "body", "main"}:
                    tag.decompose()

    @staticmethod
    def _to_markdown_lines(root: Tag) -> list[str]:
        """Convert headings, paragraphs, and list items to clean deduplicated Markdown."""
        lines: list[str] = []
        seen_normalized: set[str] = set()

        def _add_line(line: str) -> None:
            compact = " ".join(line.split())
            if not compact or len(compact) < 2:
                return
            norm_key = compact.lower()
            if norm_key in seen_normalized:
                return
            seen_normalized.add(norm_key)
            lines.append(compact)

        elements = root.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "figcaption"])
        if elements:
            for el in elements:
                # Skip nested <p> inside <li> already captured or empty containers.
                text = " ".join(el.get_text(" ", strip=True).split())
                if not text or len(text) < 3:
                    continue
                if el.name == "h1":
                    _add_line(f"# {text}")
                elif el.name == "h2":
                    _add_line(f"## {text}")
                elif el.name in {"h3", "h4"}:
                    _add_line(f"### {text}")
                elif el.name == "li":
                    _add_line(f"- {text}")
                else:
                    _add_line(text)
        else:
            # Fallback for div-heavy layouts without semantic p/h tags.
            for block in root.get_text("\n", strip=True).splitlines():
                _add_line(block)

        # If semantic tags captured very little, supplement with remaining block text.
        if sum(len(l) for l in lines) < 200:
            for block in root.get_text("\n", strip=True).splitlines():
                _add_line(block)

        return lines

    def _truncate_lines(self, lines: list[str]) -> str:
        joined_parts: list[str] = []
        current_len = 0
        for line in lines:
            addition = len(line) + 1
            if current_len + addition > self.max_chars_per_page:
                remaining = self.max_chars_per_page - current_len
                if remaining > 80 and not joined_parts:
                    joined_parts.append(line[: remaining - 3] + "...")
                break
            joined_parts.append(line)
            current_len += addition
        return "\n".join(joined_parts)

    def clean(self, html: str, url: str) -> CleanedPageContent:
        """Clean raw HTML for a single URL and preserve verifiable metadata/signals."""
        if not html or not html.strip():
            return CleanedPageContent(url=url)

        soup = self._parse_soup(html)
        title = " ".join((soup.title.get_text(" ", strip=True) if soup.title else "").split())

        site_name = ""
        site_name_tag = soup.find("meta", attrs={"property": "og:site_name"})
        if site_name_tag and site_name_tag.get("content"):
            site_name = " ".join(str(site_name_tag["content"]).split())

        meta_desc = ""
        meta_tag = soup.find("meta", attrs={"name": "description"}) or soup.find(
            "meta", attrs={"property": "og:description"}
        )
        if meta_tag and meta_tag.get("content"):
            meta_desc = " ".join(str(meta_tag["content"]).split())

        # Extract JSON-LD, emails, and LinkedIn URLs BEFORE stripping scripts and footers.
        json_ld_facts = self._extract_json_ld(soup)
        emails, linkedin_urls = self._extract_contact_signals(soup)

        # Strip scripts, styles, nav, footer, and noise from a working copy.
        cleaned_soup = self._parse_soup(html)
        self._strip_noise_elements(cleaned_soup, strip_chrome=True)
        root: Tag = cleaned_soup.find("main") or cleaned_soup.body or cleaned_soup
        lines = self._to_markdown_lines(root)

        # Fallback: if stripping nav/footer left almost nothing (e.g., minimal contact page),
        # retry stripping only scripts/styles/svgs.
        if sum(len(l) for l in lines) < 80:
            fallback_soup = self._parse_soup(html)
            self._strip_noise_elements(fallback_soup, strip_chrome=False)
            fallback_root: Tag = fallback_soup.body or fallback_soup
            lines = self._to_markdown_lines(fallback_root)

        markdown = self._truncate_lines(lines)

        return CleanedPageContent(
            url=url,
            title=title,
            site_name=site_name,
            meta_description=meta_desc,
            markdown_content=markdown,
            discovered_emails=emails,
            discovered_linkedin_urls=linkedin_urls,
            json_ld_facts=json_ld_facts,
        )


def format_pages_for_llm(
    pages: list[CleanedPageContent],
    *,
    max_total_chars: int = 28000,
    external_search_context: str = "",
) -> str:
    """Format cleaned per-page content and verified signals into a bounded LLM prompt."""
    sections: list[str] = []
    remaining_budget = max_total_chars

    if external_search_context:
        reserve = min(len(external_search_context) + 100, int(max_total_chars * 0.25))
        remaining_budget -= reserve

    for page in pages:
        header_lines = [f"=== SOURCE URL: {page.url} ==="]
        if page.title:
            header_lines.append(f"Title: {page.title}")
        if page.meta_description:
            header_lines.append(f"Meta Description: {page.meta_description}")
        if page.discovered_emails:
            header_lines.append(
                f"Emails Found on Page: {', '.join(page.discovered_emails)}"
            )
        if page.discovered_linkedin_urls:
            header_lines.append(
                f"LinkedIn Links Found on Page: {', '.join(page.discovered_linkedin_urls[:10])}"
            )
        if page.json_ld_facts:
            header_lines.append("Structured Metadata:\n" + "\n".join(f"- {f}" for f in page.json_ld_facts[:10]))

        header = "\n".join(header_lines)
        body = page.markdown_content.strip()
        block = f"{header}\n\nContent:\n{body}\n"

        if len(block) > remaining_budget:
            if remaining_budget > 400:
                sections.append(block[: remaining_budget - 20] + "\n...[truncated]")
            break

        sections.append(block)
        remaining_budget -= len(block)

    if external_search_context:
        sections.append(external_search_context)

    return "\n".join(sections)
