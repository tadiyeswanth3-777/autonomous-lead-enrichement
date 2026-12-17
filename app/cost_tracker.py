"""Token usage and configurable API cost tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.schemas import TokenUsage

# Estimated USD cost per 1,000,000 tokens (configurable and clearly labeled as estimates).
# Users can override via CUSTOM_INPUT_COST_PER_1M / CUSTOM_OUTPUT_COST_PER_1M in `.env`.
DEFAULT_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Google Gemini models
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
    # OpenAI models
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
}


@dataclass
class DomainCostMetrics:
    """Tracks token usage, page stats, and estimated cost for a single domain."""

    model_name: str
    custom_input_cost_per_1m: Optional[float] = None
    custom_output_cost_per_1m: Optional[float] = None
    input_tokens: int = 0
    output_tokens: int = 0
    pages_processed: int = 0
    pages_failed: int = 0
    llm_calls: int = 0
    call_notes: list[str] = field(default_factory=list)

    def add_usage(self, input_tokens: int, output_tokens: int, note: str = "") -> None:
        """Accumulate observed provider token counts (never fabricates counts)."""
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        self.llm_calls += 1
        if note:
            self.call_notes.append(note)

    def resolve_pricing(self) -> Optional[tuple[float, float]]:
        """Return `(input_per_1m, output_per_1m)` USD pricing or None if unknown."""
        if (
            self.custom_input_cost_per_1m is not None
            and self.custom_output_cost_per_1m is not None
        ):
            return (self.custom_input_cost_per_1m, self.custom_output_cost_per_1m)

        normalized = self.model_name.strip().lower()
        if normalized in DEFAULT_MODEL_PRICING_PER_1M:
            return DEFAULT_MODEL_PRICING_PER_1M[normalized]

        # Match versioned model suffixes like "gpt-4o-mini-2024-07-18" or "models/gemini-2.5-flash".
        stripped = normalized.removeprefix("models/")
        for known_name, prices in DEFAULT_MODEL_PRICING_PER_1M.items():
            if stripped == known_name or stripped.startswith(f"{known_name}-"):
                return prices
        return None

    @property
    def estimated_cost_usd(self) -> float:
        """Compute estimated USD cost from actual token counts and configured pricing."""
        if self.input_tokens == 0 and self.output_tokens == 0:
            return 0.0
        pricing = self.resolve_pricing()
        if pricing is None:
            return 0.0
        in_price, out_price = pricing
        cost = (self.input_tokens / 1_000_000.0) * in_price + (
            self.output_tokens / 1_000_000.0
        ) * out_price
        return round(cost, 6)

    @property
    def token_usage(self) -> TokenUsage:
        return TokenUsage(input_tokens=self.input_tokens, output_tokens=self.output_tokens)
