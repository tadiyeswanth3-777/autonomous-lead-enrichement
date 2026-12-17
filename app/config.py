"""Configuration management loaded cleanly from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, Optional

from dotenv import load_dotenv

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
}


def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: Optional[str], default: int, minimum: int = 1) -> int:
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value.strip())
        return max(parsed, minimum)
    except ValueError:
        return default


def _parse_optional_float(value: Optional[str]) -> Optional[float]:
    if value is None or not value.strip():
        return None
    try:
        return float(value.strip())
    except ValueError:
        return None


@dataclass(frozen=True)
class Settings:
    """Application settings resolved from environment and .env files."""

    llm_provider: Literal["gemini", "openai"]
    gemini_api_key: Optional[str]
    openai_api_key: Optional[str]
    model_name: str
    tavily_api_key: Optional[str]
    enable_tavily_search: bool
    max_pages_per_domain: int
    page_timeout_ms: int
    max_concurrent_domains: int
    agentic_navigation: bool
    headless: bool
    max_content_chars_per_page: int
    max_total_chars_for_llm: int
    custom_input_cost_per_1m: Optional[float]
    custom_output_cost_per_1m: Optional[float]
    log_level: str

    @property
    def active_api_key(self) -> Optional[str]:
        """Return the API key corresponding to the selected LLM provider."""
        raw = self.gemini_api_key if self.llm_provider == "gemini" else self.openai_api_key
        if not raw:
            return None
        # Treat placeholder values from .env.example as unset.
        if raw.startswith("your_") and raw.endswith("_here"):
            return None
        return raw

    @property
    def tavily_available(self) -> bool:
        """Whether Tavily external search is enabled and configured."""
        return bool(
            self.enable_tavily_search
            and self.tavily_api_key
            and not self.tavily_api_key.startswith("your_")
        )


def load_settings(
    *,
    llm_provider: Optional[str] = None,
    model_name: Optional[str] = None,
    max_pages_per_domain: Optional[int] = None,
    max_concurrent_domains: Optional[int] = None,
    enable_tavily_search: Optional[bool] = None,
) -> Settings:
    """Load settings from `.env` and environment variables with optional overrides."""
    load_dotenv(override=False)

    raw_provider = (llm_provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    if raw_provider not in {"gemini", "openai"}:
        raise ValueError(f"Unsupported LLM_PROVIDER '{raw_provider}'. Use 'gemini' or 'openai'.")
    provider: Literal["gemini", "openai"] = raw_provider  # type: ignore[assignment]

    env_model = os.getenv("MODEL_NAME", "").strip()
    resolved_model = (model_name or env_model or DEFAULT_MODELS[provider]).strip()

    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip() or None
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip() or None
    tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip() or None

    return Settings(
        llm_provider=provider,
        gemini_api_key=gemini_key,
        openai_api_key=openai_key,
        model_name=resolved_model,
        tavily_api_key=tavily_key,
        enable_tavily_search=(
            enable_tavily_search
            if enable_tavily_search is not None
            else _parse_bool(os.getenv("ENABLE_TAVILY_SEARCH"), True)
        ),
        max_pages_per_domain=(
            max(max_pages_per_domain, 1)
            if max_pages_per_domain is not None
            else _parse_int(os.getenv("MAX_PAGES_PER_DOMAIN"), 8, minimum=1)
        ),
        page_timeout_ms=_parse_int(os.getenv("PAGE_TIMEOUT"), 30000, minimum=2000),
        max_concurrent_domains=(
            max(max_concurrent_domains, 1)
            if max_concurrent_domains is not None
            else _parse_int(os.getenv("MAX_CONCURRENT_DOMAINS"), 3, minimum=1)
        ),
        agentic_navigation=_parse_bool(os.getenv("AGENTIC_NAVIGATION"), True),
        headless=_parse_bool(os.getenv("HEADLESS"), True),
        max_content_chars_per_page=_parse_int(os.getenv("MAX_CONTENT_CHARS_PER_PAGE"), 6000, minimum=500),
        max_total_chars_for_llm=_parse_int(os.getenv("MAX_TOTAL_CHARS_FOR_LLM"), 28000, minimum=2000),
        custom_input_cost_per_1m=_parse_optional_float(os.getenv("CUSTOM_INPUT_COST_PER_1M")),
        custom_output_cost_per_1m=_parse_optional_float(os.getenv("CUSTOM_OUTPUT_COST_PER_1M")),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )
