"""CLI entry point for the Autonomous Lead Enrichment Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from app.agent import LeadEnrichmentAgent
from app.config import load_settings
from app.schemas import CompanyEnrichmentResult
from app.utils import setup_logging

DEFAULT_DOMAINS = [
    "https://postman.com",
    "https://supabase.com",
    "https://vapi.ai",
]


def _load_domains_from_file(file_path: Path) -> list[str]:
    content = file_path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    if file_path.suffix.lower() == ".json":
        data = json.loads(content)
        if not isinstance(data, list):
            raise ValueError(f"JSON input file {file_path} must contain a JSON array of domains.")
        return [str(item).strip() for item in data if str(item).strip()]
    return [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Lead Enrichment Agent — Extract structured B2B intelligence from company domains."
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        help="One or more target company domains or URLs (defaults to Postman, Supabase, Vapi).",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        help="Optional .txt (one domain per line) or .json (array of domains) input file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/output.json"),
        help="Output JSON file path (default: output/output.json).",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai"],
        help="Override LLM_PROVIDER from environment.",
    )
    parser.add_argument(
        "--model",
        help="Override MODEL_NAME from environment.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        help="Override MAX_PAGES_PER_DOMAIN from environment.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        help="Override MAX_CONCURRENT_DOMAINS from environment.",
    )
    parser.add_argument(
        "--no-tavily",
        action="store_true",
        help="Disable optional Tavily external search enrichment.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override LOG_LEVEL from environment.",
    )
    return parser.parse_args(argv)


def _print_summary(results: list[CompanyEnrichmentResult], output_path: Path) -> None:
    print("\n" + "=" * 88)
    print("LEAD ENRICHMENT EXECUTION SUMMARY")
    print("=" * 88)
    total_in = 0
    total_out = 0
    total_cost = 0.0

    for item in results:
        total_in += item.token_usage.input_tokens
        total_out += item.token_usage.output_tokens
        total_cost += item.estimated_cost_usd
        print(
            f"- {item.domain:<20} | status={item.processing_status:<7} | "
            f"pages={len(item.pages_analyzed):<2} (failed={item.pages_failed}) | "
            f"contacts={len(item.contact_points):<2} | leaders={len(item.leadership):<2} | "
            f"conf={item.confidence_score:.2f} | "
            f"tokens={item.token_usage.input_tokens}/{item.token_usage.output_tokens} | "
            f"est_cost=${item.estimated_cost_usd:.6f} | time={item.processing_time_seconds:.2f}s"
        )
        if item.errors:
            for err in item.errors:
                print(f"    ! {err}")

    print("-" * 88)
    print(
        f"Total Domains: {len(results)} | Total Tokens (in/out): {total_in}/{total_out} | "
        f"Total Estimated Cost: ${total_cost:.6f}"
    )
    print(f"Results written to: {output_path.resolve()}")
    print("=" * 88 + "\n")


async def async_main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    settings = load_settings(
        llm_provider=args.provider,
        model_name=args.model,
        max_pages_per_domain=args.max_pages,
        max_concurrent_domains=args.concurrency,
        enable_tavily_search=False if args.no_tavily else None,
    )
    setup_logging(args.log_level or settings.log_level)
    logger = logging.getLogger("main")

    domains: list[str] = []
    if args.domains:
        domains.extend(args.domains)
    if args.input_file:
        domains.extend(_load_domains_from_file(args.input_file))
    if not domains:
        domains = list(DEFAULT_DOMAINS)

    if not settings.active_api_key:
        env_var = "GEMINI_API_KEY" if settings.llm_provider == "gemini" else "OPENAI_API_KEY"
        logger.warning(
            "%s is not set. Browser crawling and content cleaning will still run, "
            "but LLM intelligence extraction will be skipped cleanly with partial status.",
            env_var,
        )

    logger.info(
        "Starting enrichment for %d domain(s) | provider=%s | model=%s | max_pages=%d | concurrency=%d",
        len(domains),
        settings.llm_provider,
        settings.model_name,
        settings.max_pages_per_domain,
        settings.max_concurrent_domains,
    )

    agent = LeadEnrichmentAgent(settings)
    results = await agent.run(domains)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = [item.model_dump(mode="json") for item in results]
    args.output.write_text(
        json.dumps(serialized, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    _print_summary(results, args.output)
    return 0


def main() -> None:
    try:
        exit_code = asyncio.run(async_main())
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        exit_code = 130
    except Exception as exc:
        print(f"Fatal configuration error: {exc}", file=sys.stderr)
        exit_code = 1
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
