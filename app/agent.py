"""Autonomous Lead Enrichment Agent orchestrating crawling, discovery, cleaning, and LLM analysis."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Optional
from urllib.parse import urlparse

from app.browser import BrowserManager
from app.config import Settings
from app.content_cleaner import CleanedPageContent, ContentCleaner, format_pages_for_llm
from app.cost_tracker import DomainCostMetrics
from app.llm_extractor import LLMExtractionError, LLMExtractor, MissingCredentialsError
from app.page_discovery import IntelligenceNeeds, PageDiscovery
from app.schemas import CompanyEnrichmentResult, ContactPoint, LeadershipMember, LLMExtractionResult
from app.scraper import PageScraper, ScrapedPage
from app.search import ExternalSearchSnippet, TavilySearchClient, format_external_search_context
from app.utils import (
    deduplicate_preserve_order,
    is_same_domain,
    normalize_domain_input,
    normalize_url,
)

logger = logging.getLogger(__name__)

LEADERSHIP_HINT_RE = re.compile(
    r"\b(?:ceo|chief executive|cto|coo|cfo|founder|co-founder|cofounder|president|vp |vice president)\b",
    re.IGNORECASE,
)


class LeadEnrichmentAgent:
    """End-to-end autonomous agent for enriching company domains into structured JSON."""

    def __init__(
        self,
        settings: Settings,
        *,
        browser_manager: Optional[BrowserManager] = None,
        llm_extractor: Optional[LLMExtractor] = None,
        tavily_client: Optional[TavilySearchClient] = None,
    ) -> None:
        self.settings = settings
        self._external_browser_manager = browser_manager
        self.llm_extractor = llm_extractor or LLMExtractor(settings)
        self.cleaner = ContentCleaner(
            max_chars_per_page=settings.max_content_chars_per_page
        )
        self.tavily_client = tavily_client or (
            TavilySearchClient(settings.tavily_api_key)
            if settings.tavily_available and settings.tavily_api_key
            else None
        )

    @staticmethod
    def _update_intelligence_needs(
        cleaned_pages: list[CleanedPageContent], needs: IntelligenceNeeds
    ) -> None:
        """Heuristically detect which intelligence gaps remain satisfied across scraped pages."""
        total_chars = sum(p.char_count for p in cleaned_pages)
        if total_chars >= 1200:
            needs.need_overview = False
        if total_chars >= 2000:
            needs.need_audience = False

        if any(p.discovered_emails for p in cleaned_pages):
            needs.need_contacts = False

        # Only consider leadership satisfied if structured Person/LinkedIn signals appear OR
        # leadership titles were observed on an about/company/team/leadership page.
        has_structured_leader = any(
            "/in/" in li.lower() for p in cleaned_pages for li in p.discovered_linkedin_urls
        ) or any(
            fact.startswith("Schema Person:") for p in cleaned_pages for fact in p.json_ld_facts
        )
        about_or_team_has_leader = any(
            any(seg in p.url.lower() for seg in ("about", "company", "team", "leadership", "founder"))
            and bool(LEADERSHIP_HINT_RE.search(p.markdown_content))
            for p in cleaned_pages
        )
        if has_structured_leader or about_or_team_has_leader:
            needs.need_leadership = False

    @staticmethod
    def _should_stop_crawling(
        needs: IntelligenceNeeds,
        pages_count: int,
        max_pages: int,
        has_high_priority_candidates: bool = False,
    ) -> bool:
        """Stop early once core fields are covered and no tier-1 intelligence routes remain."""
        if pages_count >= max_pages:
            return True
        if has_high_priority_candidates:
            return False
        if (
            pages_count >= 6
            and not needs.need_overview
            and not needs.need_audience
            and not needs.need_contacts
            and not needs.need_leadership
        ):
            return True
        return False

    @staticmethod
    def _build_evidence_corpus(
        cleaned_pages: list[CleanedPageContent],
        scraped_pages: list[ScrapedPage],
        external_snippets: list[ExternalSearchSnippet],
    ) -> tuple[str, set[str], set[str]]:
        """Assemble ground-truth corpus text and valid URL sets for hallucination checks."""
        website_urls = {p.url for p in cleaned_pages}
        external_urls = {s.url for s in external_snippets}

        corpus_parts = []
        for page in cleaned_pages:
            corpus_parts.append(page.markdown_content)
            corpus_parts.extend(page.discovered_emails)
            corpus_parts.extend(page.discovered_linkedin_urls)
            corpus_parts.extend(page.json_ld_facts)
        for sp in scraped_pages:
            if sp.success:
                corpus_parts.append(sp.html)
        for snippet in external_snippets:
            corpus_parts.append(f"{snippet.title} {snippet.content} {snippet.url}")

        return "\n".join(corpus_parts).lower(), website_urls, external_urls

    @staticmethod
    def _ground_extraction(
        *,
        domain: str,
        extraction: LLMExtractionResult,
        cleaned_pages: list[CleanedPageContent],
        scraped_pages: list[ScrapedPage],
        external_snippets: list[ExternalSearchSnippet],
    ) -> tuple[
        Optional[str],
        Optional[str],
        list[str],
        list[ContactPoint],
        list[LeadershipMember],
        float,
    ]:
        """Cross-check LLM outputs against scraped evidence and prevent hallucinations."""
        corpus_lower, website_urls, external_urls = LeadEnrichmentAgent._build_evidence_corpus(
            cleaned_pages, scraped_pages, external_snippets
        )
        default_source = cleaned_pages[0].url if cleaned_pages else None

        # 1. Ground and merge contact points (deterministic mailto/regex + LLM validated).
        grounded_contacts: list[ContactPoint] = []
        seen_emails: set[str] = set()

        for contact in extraction.contact_points:
            email_lower = contact.email.lower()
            if email_lower not in corpus_lower:
                logger.warning("Dropping ungrounded LLM email '%s' for %s", email_lower, domain)
                continue
            source = contact.source_url
            if source not in website_urls and source not in external_urls:
                source = default_source
            if email_lower not in seen_emails:
                seen_emails.add(email_lower)
                grounded_contacts.append(ContactPoint(email=email_lower, source_url=source))

        # Supplement with deterministic emails extracted directly from crawled HTML pages.
        for page in cleaned_pages:
            for email in page.discovered_emails:
                if email not in seen_emails:
                    seen_emails.add(email)
                    grounded_contacts.append(ContactPoint(email=email, source_url=page.url))

        # 2. Ground leadership members (verify LinkedIn URLs and source attribution).
        grounded_leadership: list[LeadershipMember] = []
        seen_leaders: set[str] = set()

        for member in extraction.leadership:
            name_key = " ".join(member.name.lower().split())
            if not name_key or name_key in seen_leaders:
                continue

            # Ensure person's name actually appears in scraped pages or external snippets.
            if name_key not in corpus_lower:
                # Check surname + first name separately for minor spacing/middle-initial cases.
                tokens = [t for t in name_key.split() if len(t) > 2]
                if not tokens or not all(tok in corpus_lower for tok in tokens):
                    logger.warning(
                        "Dropping ungrounded leadership name '%s' for %s",
                        member.name,
                        domain,
                    )
                    continue

            linkedin_url = member.linkedin_url
            if linkedin_url:
                li_path = urlparse(linkedin_url).path.rstrip("/").lower()
                if linkedin_url.lower() not in corpus_lower and (not li_path or li_path not in corpus_lower):
                    logger.warning(
                        "Stripping unverified LinkedIn URL '%s' for %s on %s",
                        linkedin_url,
                        member.name,
                        domain,
                    )
                    linkedin_url = None

            source_url = member.source_url
            source_type = member.source_type
            if source_url in external_urls or (
                source_url and not is_same_domain(source_url, domain) and source_url not in website_urls
            ):
                source_type = "external_search"
            elif source_url in website_urls:
                source_type = "website"
            else:
                # Resolve source attribution from where the name actually appeared.
                matched_site = next(
                    (
                        p.url
                        for p in cleaned_pages
                        if name_key in p.markdown_content.lower()
                        or name_key in " ".join(p.json_ld_facts).lower()
                    ),
                    None,
                )
                matched_ext = next(
                    (s.url for s in external_snippets if name_key in s.content.lower() or name_key in s.title.lower()),
                    None,
                )
                if matched_site:
                    source_url = matched_site
                    source_type = "website"
                elif matched_ext:
                    source_url = matched_ext
                    source_type = "external_search"
                else:
                    source_url = default_source
                    source_type = "website"

            seen_leaders.add(name_key)
            grounded_leadership.append(
                LeadershipMember(
                    name=member.name,
                    role=member.role,
                    linkedin_url=linkedin_url,
                    source_url=source_url,
                    source_type=source_type,
                )
            )

        # 3. Compute calibrated confidence score reflecting actual evidence completeness.
        if not cleaned_pages:
            confidence = 0.0
        else:
            evidence_ceiling = 0.25  # Base credit for reachable website
            if extraction.company_overview:
                evidence_ceiling += 0.25
            if extraction.target_audience:
                evidence_ceiling += 0.15
            if grounded_contacts:
                evidence_ceiling += 0.15
            if grounded_leadership:
                website_leaders = any(m.source_type == "website" for m in grounded_leadership)
                evidence_ceiling += 0.15 if website_leaders else 0.10
            if len(cleaned_pages) >= 2:
                evidence_ceiling += 0.05

            evidence_ceiling = min(round(evidence_ceiling, 2), 1.0)
            llm_conf = extraction.confidence_score
            confidence = round(min(llm_conf, evidence_ceiling), 2) if llm_conf > 0 else round(evidence_ceiling * 0.8, 2)

        return (
            extraction.company_name,
            extraction.company_overview,
            extraction.target_audience,
            grounded_contacts,
            grounded_leadership,
            confidence,
        )

    @staticmethod
    def _fallback_company_name(domain: str, cleaned_pages: list[CleanedPageContent]) -> str:
        """Derive a clean fallback company name from og:site_name, JSON-LD, title, or domain."""
        if cleaned_pages:
            home = cleaned_pages[0]
            if home.site_name and len(home.site_name) <= 40:
                return home.site_name
            for fact in home.json_ld_facts:
                if fact.startswith("Schema Name (Organization):"):
                    org_name = fact.split(":", 1)[1].strip()
                    if org_name and len(org_name) <= 40:
                        return org_name
            if home.title:
                first_segment = re.split(r"[|\-–—:]", home.title)[0].strip()
                if first_segment and len(first_segment) <= 24:
                    return first_segment
        return domain.split(".")[0].capitalize()

    async def _crawl_domain(
        self,
        *,
        domain: str,
        start_url: str,
        scraper: PageScraper,
        browser_manager: BrowserManager,
        metrics: DomainCostMetrics,
        errors: list[str],
    ) -> tuple[list[CleanedPageContent], list[ScrapedPage]]:
        """Crawl homepage, discover priority pages, and execute the adaptive navigation loop."""
        discovery = PageDiscovery(target_domain=domain)
        cleaned_pages: list[CleanedPageContent] = []
        scraped_pages: list[ScrapedPage] = []
        needs = IntelligenceNeeds()

        context = await browser_manager.create_context()
        try:
            # Step 1: Crawl homepage (handle http->https or www redirects cleanly).
            logger.info("[%s] Crawling homepage: %s", domain, start_url)
            discovery.mark_visited(start_url)
            homepage = await scraper.scrape(context, start_url)
            scraped_pages.append(homepage)

            if homepage.final_url:
                discovery.mark_visited(homepage.final_url)

            if not homepage.success:
                metrics.pages_failed += 1
                err_msg = homepage.error or f"Failed to load homepage {start_url}"
                errors.append(err_msg)
                logger.warning("[%s] Homepage failed: %s", domain, err_msg)
                return cleaned_pages, scraped_pages

            metrics.pages_processed += 1
            cleaned_home = self.cleaner.clean(homepage.html, homepage.final_url)
            cleaned_pages.append(cleaned_home)

            # Extract internal links using final redirected URL as base.
            base_url = normalize_url(homepage.final_url) or start_url
            discovery.extract_and_register(homepage.html, base_url=base_url)
            self._update_intelligence_needs(cleaned_pages, needs)

            # Step 2: Autonomous agentic navigation loop over discovered priority pages.
            use_llm_nav = bool(
                self.settings.agentic_navigation and self.settings.active_api_key
            )
            while True:
                has_tier1 = any(
                    c.base_score >= 95 for c in discovery.candidates.values()
                )
                if self._should_stop_crawling(
                    needs,
                    len(cleaned_pages),
                    self.settings.max_pages_per_domain,
                    has_high_priority_candidates=has_tier1,
                ):
                    break
                ranked_candidates = discovery.rank_candidates(needs, limit=12)
                if not ranked_candidates:
                    logger.info("[%s] No more relevant internal URLs to inspect.", domain)
                    break

                selected_urls: list[str] = []
                # Optionally ask the LLM which top 1-2 discovered URLs best fill current gaps.
                if use_llm_nav and len(cleaned_pages) in {1, 3} and len(ranked_candidates) > 1:
                    selected_urls = await self.llm_extractor.select_next_urls(
                        domain=domain,
                        candidates=ranked_candidates,
                        needs=needs,
                        metrics=metrics,
                        max_select=2,
                    )

                next_url = selected_urls[0] if selected_urls else ranked_candidates[0].url
                discovery.mark_visited(next_url)

                logger.info(
                    "[%s] Inspecting page (%d/%d): %s",
                    domain,
                    len(cleaned_pages) + 1,
                    self.settings.max_pages_per_domain,
                    next_url,
                )
                page_result = await scraper.scrape(context, next_url)
                scraped_pages.append(page_result)
                if page_result.final_url:
                    discovery.mark_visited(page_result.final_url)

                if not page_result.success:
                    metrics.pages_failed += 1
                    err_msg = page_result.error or f"Failed to scrape {next_url}"
                    errors.append(err_msg)
                    logger.warning("[%s] Skipping failed page %s: %s", domain, next_url, err_msg)
                    continue

                # Avoid duplicate content if redirect landed on an already-processed URL.
                if any(p.url == page_result.final_url for p in cleaned_pages):
                    continue

                metrics.pages_processed += 1
                cleaned = self.cleaner.clean(page_result.html, page_result.final_url)
                if cleaned.markdown_content or cleaned.discovered_emails or cleaned.json_ld_facts:
                    cleaned_pages.append(cleaned)
                    discovery.extract_and_register(page_result.html, base_url=page_result.final_url)
                    self._update_intelligence_needs(cleaned_pages, needs)
        finally:
            await context.close()

        return cleaned_pages, scraped_pages

    async def enrich_domain(
        self, raw_domain: str, browser_manager: BrowserManager
    ) -> CompanyEnrichmentResult:
        """Run the full autonomous enrichment workflow for a single domain with fault isolation."""
        start_time = time.perf_counter()
        errors: list[str] = []

        try:
            domain, start_url = normalize_domain_input(raw_domain)
        except ValueError as exc:
            elapsed = round(time.perf_counter() - start_time, 2)
            logger.error("Invalid domain input '%s': %s", raw_domain, exc)
            return CompanyEnrichmentResult(
                domain=raw_domain.strip() or raw_domain,
                processing_status="failed",
                errors=[str(exc)],
                model_name=self.settings.model_name,
                processing_time_seconds=elapsed,
            )

        metrics = DomainCostMetrics(
            model_name=self.settings.model_name,
            custom_input_cost_per_1m=self.settings.custom_input_cost_per_1m,
            custom_output_cost_per_1m=self.settings.custom_output_cost_per_1m,
        )
        scraper = PageScraper(browser_manager, max_retries=2, base_delay=1.0)

        try:
            cleaned_pages, scraped_pages = await self._crawl_domain(
                domain=domain,
                start_url=start_url,
                scraper=scraper,
                browser_manager=browser_manager,
                metrics=metrics,
                errors=errors,
            )

            pages_analyzed = deduplicate_preserve_order(p.url for p in cleaned_pages)
            if not cleaned_pages:
                elapsed = round(time.perf_counter() - start_time, 2)
                return CompanyEnrichmentResult(
                    domain=domain,
                    pages_analyzed=[],
                    processing_status="failed",
                    errors=errors or [f"No analyzable pages retrieved for {domain}."],
                    token_usage=metrics.token_usage,
                    model_name=self.settings.model_name,
                    estimated_cost_usd=metrics.estimated_cost_usd,
                    cost_is_estimated=True,
                    pages_failed=metrics.pages_failed,
                    processing_time_seconds=elapsed,
                )

            # Optional Tavily search if leadership evidence wasn't found directly on-site.
            needs = IntelligenceNeeds()
            self._update_intelligence_needs(cleaned_pages, needs)
            external_snippets: list[ExternalSearchSnippet] = []
            if self.tavily_client is not None and needs.need_leadership:
                fallback_name = self._fallback_company_name(domain, cleaned_pages)
                logger.info("[%s] Querying Tavily for public leadership attribution...", domain)
                external_snippets = await self.tavily_client.search_leadership(
                    domain=domain, company_name=fallback_name
                )

            external_context = format_external_search_context(external_snippets)
            llm_context = format_pages_for_llm(
                cleaned_pages,
                max_total_chars=self.settings.max_total_chars_for_llm,
                external_search_context=external_context,
            )

            # Deterministic verified emails collected directly from HTML even if LLM is skipped/fails.
            deterministic_contacts = [
                ContactPoint(email=email, source_url=page.url)
                for page in cleaned_pages
                for email in page.discovered_emails
            ]
            # Deduplicate deterministic contacts preserving first source_url.
            seen_det_emails: set[str] = set()
            unique_det_contacts: list[ContactPoint] = []
            for c in deterministic_contacts:
                if c.email not in seen_det_emails:
                    seen_det_emails.add(c.email)
                    unique_det_contacts.append(c)

            try:
                extraction = await self.llm_extractor.extract_intelligence(
                    domain=domain,
                    context_text=llm_context,
                    metrics=metrics,
                )
            except (MissingCredentialsError, LLMExtractionError, Exception) as exc:
                errors.append(f"LLM extraction unavailable: {exc}")
                logger.error("[%s] LLM extraction failed: %s", domain, exc)
                elapsed = round(time.perf_counter() - start_time, 2)
                return CompanyEnrichmentResult(
                    company_name=self._fallback_company_name(domain, cleaned_pages),
                    domain=domain,
                    contact_points=unique_det_contacts,
                    confidence_score=0.0,
                    pages_analyzed=pages_analyzed,
                    processing_status="partial",
                    errors=errors,
                    token_usage=metrics.token_usage,
                    model_name=self.settings.model_name,
                    estimated_cost_usd=metrics.estimated_cost_usd,
                    cost_is_estimated=True,
                    pages_failed=metrics.pages_failed,
                    processing_time_seconds=elapsed,
                )

            (
                company_name,
                company_overview,
                target_audience,
                grounded_contacts,
                grounded_leadership,
                confidence_score,
            ) = self._ground_extraction(
                domain=domain,
                extraction=extraction,
                cleaned_pages=cleaned_pages,
                scraped_pages=scraped_pages,
                external_snippets=external_snippets,
            )

            status = "success" if (company_overview and metrics.pages_failed == 0) else "partial"
            if company_overview and len(pages_analyzed) >= 1 and errors:
                # Non-fatal secondary page failures (e.g., 404 on one subpage) still yield success
                # when primary company intelligence was successfully extracted.
                status = "success" if confidence_score >= 0.4 else "partial"

            elapsed = round(time.perf_counter() - start_time, 2)
            return CompanyEnrichmentResult(
                company_name=company_name or self._fallback_company_name(domain, cleaned_pages),
                domain=domain,
                company_overview=company_overview,
                target_audience=target_audience,
                contact_points=grounded_contacts,
                leadership=grounded_leadership,
                confidence_score=confidence_score,
                pages_analyzed=pages_analyzed,
                processing_status=status,
                errors=errors,
                token_usage=metrics.token_usage,
                model_name=self.settings.model_name,
                estimated_cost_usd=metrics.estimated_cost_usd,
                cost_is_estimated=True,
                pages_failed=metrics.pages_failed,
                processing_time_seconds=elapsed,
            )

        except Exception as exc:
            elapsed = round(time.perf_counter() - start_time, 2)
            logger.exception("[%s] Unexpected domain pipeline failure: %s", domain, exc)
            return CompanyEnrichmentResult(
                domain=domain,
                processing_status="failed",
                errors=errors + [f"Unhandled pipeline error: {exc}"],
                token_usage=metrics.token_usage,
                model_name=self.settings.model_name,
                estimated_cost_usd=metrics.estimated_cost_usd,
                cost_is_estimated=True,
                pages_failed=metrics.pages_failed,
                processing_time_seconds=elapsed,
            )

    async def run(self, domains: list[str]) -> list[CompanyEnrichmentResult]:
        """Enrich multiple domains concurrently with strict per-domain fault isolation."""
        if not domains:
            return []

        semaphore = asyncio.Semaphore(self.settings.max_concurrent_domains)

        async def _run_single(raw_domain: str, mgr: BrowserManager) -> CompanyEnrichmentResult:
            async with semaphore:
                return await self.enrich_domain(raw_domain, mgr)

        if self._external_browser_manager is not None:
            tasks = [_run_single(d, self._external_browser_manager) for d in domains]
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
        else:
            async with BrowserManager(
                headless=self.settings.headless,
                timeout_ms=self.settings.page_timeout_ms,
            ) as mgr:
                tasks = [_run_single(d, mgr) for d in domains]
                raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        final_results: list[CompanyEnrichmentResult] = []
        for idx, item in enumerate(raw_results):
            if isinstance(item, CompanyEnrichmentResult):
                final_results.append(item)
            else:
                logger.error("Domain '%s' raised unhandled exception: %s", domains[idx], item)
                final_results.append(
                    CompanyEnrichmentResult(
                        domain=domains[idx],
                        processing_status="failed",
                        errors=[f"Unhandled task failure: {item}"],
                        model_name=self.settings.model_name,
                    )
                )
        return final_results
