"""LLM structured intelligence extraction supporting Gemini and OpenAI with retry/repair."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from pydantic import ValidationError

from app.config import Settings
from app.cost_tracker import DomainCostMetrics
from app.page_discovery import DiscoveredLink, IntelligenceNeeds
from app.schemas import LLMExtractionResult, NavigationDecision
from app.utils import async_retry_with_backoff

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a strict, evidence-based B2B Lead Intelligence Analyst.
Your task is to extract structured business intelligence about a company strictly from the provided scraped website text (and optional explicitly labeled external search snippets).

CRITICAL RULES:
1. NEVER invent, guess, or extrapolate company facts, email addresses, leadership names, job titles, or LinkedIn URLs.
2. If information is missing or uncertain, return null for scalar fields and [] (empty array) for lists.
3. For `company_overview`, write a concise, factual TWO-SENTENCE description of what the company builds/offers and its core value proposition.
4. For `target_audience`, list specific ideal customer profiles / user personas evidenced in the text (e.g., "API developers", "Enterprise engineering teams").
5. For `contact_points`, include only publicly listed generic company email addresses (e.g., support@, hello@, sales@, contact@, security@) observed in the provided text, paired with the exact `source_url` where they appeared.
6. For `leadership`, extract ONLY real named leaders/founders/executives explicitly stated in the source content.
   - Include `linkedin_url` ONLY if that exact LinkedIn URL appears in the provided text. Never construct a LinkedIn URL from a person's name.
   - Set `source_type` to "website" when sourced from a `SOURCE URL:` website page, or "external_search" when sourced from `EXTERNAL SEARCH RESULTS (TAVILY)`.
7. For `confidence_score` (0.0 to 1.0), score honestly based on completeness, specificity, and source quality.
8. Return ONLY valid JSON matching the required schema."""


class MissingCredentialsError(RuntimeError):
    """Raised when no API key is configured for the chosen LLM provider."""


class LLMExtractionError(RuntimeError):
    """Raised when LLM extraction fails after retries and repair attempts."""


def _strip_markdown_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` fences and isolate JSON object boundaries."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _is_retryable_api_error(exc: BaseException) -> bool:
    """Identify transient rate-limit (429) or 5xx API failures."""
    if isinstance(exc, (MissingCredentialsError, ValueError)):
        return False
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and status_code in {408, 429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    transient_markers = (
        "rate limit",
        "resource_exhausted",
        "429",
        "quota",
        "timeout",
        "timed out",
        "temporarily unavailable",
        "overloaded",
        "503",
        "502",
        "connection",
    )
    return any(marker in msg for marker in transient_markers)


class LLMExtractor:
    """Provider-agnostic structured intelligence extractor for Gemini and OpenAI."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._gemini_client: Any = None
        self._openai_client: Any = None

    def ensure_credentials(self) -> str:
        """Return active API key or raise `MissingCredentialsError`."""
        key = self.settings.active_api_key
        if not key:
            env_var = "GEMINI_API_KEY" if self.settings.llm_provider == "gemini" else "OPENAI_API_KEY"
            raise MissingCredentialsError(
                f"{env_var} is not configured. Set {env_var} in .env to run LLM extraction."
            )
        return key

    def _get_gemini_client(self) -> Any:
        if self._gemini_client is None:
            from google import genai

            api_key = self.ensure_credentials()
            self._gemini_client = genai.Client(api_key=api_key)
        return self._gemini_client

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            from openai import AsyncOpenAI

            api_key = self.ensure_credentials()
            self._openai_client = AsyncOpenAI(api_key=api_key)
        return self._openai_client

    async def _call_gemini(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[Any],
    ) -> tuple[str, Optional[Any], int, int]:
        from google.genai import types

        client = self._get_gemini_client()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.1,
        )
        response = await client.aio.models.generate_content(
            model=self.settings.model_name,
            contents=user_prompt,
            config=config,
        )
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        raw_text = getattr(response, "text", None) or ""
        parsed = getattr(response, "parsed", None)
        return raw_text, parsed, input_tokens, output_tokens

    async def _call_openai(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[Any],
    ) -> tuple[str, Optional[Any], int, int]:
        client = self._get_openai_client()
        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ]
        try:
            completions_api = getattr(client.chat.completions, "parse", None) or client.beta.chat.completions.parse
            response = await completions_api(
                model=self.settings.model_name,
                messages=messages,
                response_format=response_schema,
                temperature=0.1,
            )
            choice = response.choices[0].message
            raw_text = choice.content or ""
            parsed = getattr(choice, "parsed", None)
        except Exception as exc:
            # Fallback to JSON object mode if a specific OpenAI-compatible model rejects parse().
            if "response_format" in str(exc).lower() or "json_schema" in str(exc).lower():
                schema_hint = json.dumps(response_schema.model_json_schema(), indent=2)
                fallback_messages = [
                    {
                        "role": "system",
                        "content": f"{system_instruction}\n\nJSON Schema:\n{schema_hint}",
                    },
                    {"role": "user", "content": user_prompt},
                ]
                response = await client.chat.completions.create(
                    model=self.settings.model_name,
                    messages=fallback_messages,
                    response_format={"type": "json_object"},
                    temperature=0.1,
                )
                raw_text = response.choices[0].message.content or ""
                parsed = None
            else:
                raise

        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return raw_text, parsed, input_tokens, output_tokens

    async def _invoke_provider(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[Any],
        metrics: Optional[DomainCostMetrics] = None,
        operation_name: str = "llm_call",
    ) -> tuple[str, Optional[Any]]:
        async def _call() -> tuple[str, Optional[Any], int, int]:
            if self.settings.llm_provider == "gemini":
                return await self._call_gemini(
                    system_instruction=system_instruction,
                    user_prompt=user_prompt,
                    response_schema=response_schema,
                )
            return await self._call_openai(
                system_instruction=system_instruction,
                user_prompt=user_prompt,
                response_schema=response_schema,
            )

        raw_text, parsed, in_tokens, out_tokens = await async_retry_with_backoff(
            _call,
            max_retries=3,
            base_delay=1.5,
            max_delay=15.0,
            should_retry=_is_retryable_api_error,
            logger=logger,
            operation_name=operation_name,
        )
        if metrics is not None:
            metrics.add_usage(in_tokens, out_tokens, note=operation_name)
        return raw_text, parsed

    @staticmethod
    def _validate_schema(
        raw_text: str, parsed: Optional[Any], schema_cls: type[Any]
    ) -> Any:
        if parsed is not None:
            if isinstance(parsed, schema_cls):
                return parsed
            return schema_cls.model_validate(parsed)

        json_candidate = _strip_markdown_fences(raw_text)
        if not json_candidate:
            raise ValueError("LLM returned an empty response.")
        return schema_cls.model_validate_json(json_candidate)

    async def extract_intelligence(
        self,
        *,
        domain: str,
        context_text: str,
        metrics: DomainCostMetrics,
        max_parse_retries: int = 2,
    ) -> LLMExtractionResult:
        """Extract and Pydantic-validate company intelligence with JSON repair retries."""
        self.ensure_credentials()

        base_prompt = (
            f"Analyze the following website content for domain '{domain}' and extract "
            "the structured business intelligence.\n\n"
            f"{context_text}"
        )

        prompt = base_prompt
        last_error: Optional[Exception] = None
        last_raw = ""

        for attempt in range(max_parse_retries + 1):
            raw_text, parsed = await self._invoke_provider(
                system_instruction=SYSTEM_PROMPT,
                user_prompt=prompt,
                response_schema=LLMExtractionResult,
                metrics=metrics,
                operation_name=f"extract_intelligence({domain})#{attempt + 1}",
            )
            last_raw = raw_text
            try:
                return self._validate_schema(raw_text, parsed, LLMExtractionResult)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Invalid structured output for %s (attempt %d/%d): %s",
                    domain,
                    attempt + 1,
                    max_parse_retries + 1,
                    exc,
                )
                if attempt >= max_parse_retries:
                    break
                prompt = (
                    "Your previous response did not satisfy the required JSON schema.\n"
                    f"Validation error: {exc}\n\n"
                    f"Previous invalid output:\n{last_raw[:2500]}\n\n"
                    "Return ONLY corrected valid JSON conforming strictly to the schema. "
                    "Do NOT fabricate any new facts."
                )

        raise LLMExtractionError(
            f"Failed to obtain valid structured JSON for {domain} after "
            f"{max_parse_retries + 1} attempts: {last_error}"
        )

    async def select_next_urls(
        self,
        *,
        domain: str,
        candidates: list[DiscoveredLink],
        needs: IntelligenceNeeds,
        metrics: DomainCostMetrics,
        max_select: int = 3,
    ) -> list[str]:
        """Optional agentic LLM step to pick the most informative discovered links next."""
        if not candidates:
            return []
        self.ensure_credentials()

        missing_parts = []
        if needs.need_overview:
            missing_parts.append("company overview")
        if needs.need_audience:
            missing_parts.append("target audience / ideal customer profile")
        if needs.need_contacts:
            missing_parts.append("public generic contact email")
        if needs.need_leadership:
            missing_parts.append("founders / leadership team")

        candidate_lines = "\n".join(
            f"- URL: {c.url} | Anchor: {c.anchor_text or '(none)'} | Heuristic Score: {c.base_score}"
            for c in candidates[:15]
        )
        prompt = (
            f"Domain: {domain}\n"
            f"Still missing or weak intelligence: {', '.join(missing_parts) or 'general verification'}\n"
            f"Choose up to {max_select} URLs from the candidates below that are most likely "
            "to contain the missing company intelligence.\n\n"
            f"Candidates:\n{candidate_lines}"
        )

        try:
            raw_text, parsed = await self._invoke_provider(
                system_instruction=(
                    "You are a web navigation planner. Select ONLY from the provided candidate URLs. "
                    "Return JSON matching the schema."
                ),
                user_prompt=prompt,
                response_schema=NavigationDecision,
                metrics=metrics,
                operation_name=f"select_next_urls({domain})",
            )
            decision = self._validate_schema(raw_text, parsed, NavigationDecision)
            allowed = {c.url for c in candidates}
            return [u for u in decision.selected_urls if u in allowed][:max_select]
        except Exception as exc:
            logger.debug("LLM navigation fallback for %s: %s", domain, exc)
            return []
