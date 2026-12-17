"""Optional Streamlit dashboard for inspecting Lead Enrichment Agent results."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import streamlit as st

from app.agent import LeadEnrichmentAgent
from app.config import load_settings

OUTPUT_PATH = Path("output/output.json")


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def main() -> None:
    st.set_page_config(
        page_title="Autonomous Lead Enrichment Agent",
        page_icon="🔎",
        layout="wide",
    )
    st.title("Autonomous Lead Enrichment Agent Dashboard")
    st.caption(
        "Inspect structured B2B intelligence extracted via Playwright, BeautifulSoup4, "
        "and Gemini/OpenAI."
    )

    with st.sidebar:
        st.header("Run New Enrichment")
        raw_domains = st.text_area(
            "Target domains (one per line)",
            value="https://postman.com\nhttps://supabase.com\nhttps://vapi.ai",
            height=110,
        )
        max_pages = st.slider("Max pages per domain", min_value=1, max_value=15, value=8)
        run_clicked = st.button("Run Agent", type="primary", use_container_width=True)

        if run_clicked:
            domains = [d.strip() for d in raw_domains.splitlines() if d.strip()]
            if not domains:
                st.warning("Enter at least one valid domain.")
            else:
                with st.spinner("Crawling websites and running enrichment..."):
                    settings = load_settings(max_pages_per_domain=max_pages)
                    agent = LeadEnrichmentAgent(settings)
                    results = asyncio.run(agent.run(domains))
                    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
                    OUTPUT_PATH.write_text(
                        json.dumps(
                            [r.model_dump(mode="json") for r in results],
                            indent=2,
                            ensure_ascii=False,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                st.success("Enrichment run completed!")

    records = load_results(OUTPUT_PATH)
    if not records:
        st.info(
            "No enrichment results found at `output/output.json`. "
            "Run `python main.py` or click **Run Agent** in the sidebar."
        )
        return

    # Top-level metrics
    total_companies = len(records)
    avg_conf = sum(float(r.get("confidence_score", 0.0)) for r in records) / total_companies
    total_tokens = sum(
        int(r.get("token_usage", {}).get("input_tokens", 0))
        + int(r.get("token_usage", {}).get("output_tokens", 0))
        for r in records
    )
    total_cost = sum(float(r.get("estimated_cost_usd", 0.0)) for r in records)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Companies Processed", total_companies)
    col2.metric("Avg Confidence Score", f"{avg_conf:.2f}")
    col3.metric("Total LLM Tokens", f"{total_tokens:,}")
    col4.metric("Est. API Cost (USD)", f"${total_cost:.6f}")

    st.divider()

    domain_options = [f"{r.get('company_name') or r['domain']} ({r['domain']})" for r in records]
    selected_idx = st.selectbox(
        "Select Company Record",
        range(len(records)),
        format_func=lambda idx: domain_options[idx],
    )
    record = records[selected_idx]

    left, right = st.columns([2, 1])
    with left:
        st.subheader(record.get("company_name") or record["domain"])
        st.write(f"**Domain:** `{record['domain']}` | **Status:** `{record['processing_status']}`")
        st.markdown("**Company Overview**")
        st.write(record.get("company_overview") or "_Not available_")

        st.markdown("**Target Audience / Ideal Customer Profile**")
        audience = record.get("target_audience") or []
        if audience:
            st.write(", ".join(f"`{item}`" for item in audience))
        else:
            st.write("_Not available_")

        st.markdown("**Key Leadership / Team**")
        leadership = record.get("leadership") or []
        if leadership:
            st.dataframe(leadership, use_container_width=True, hide_index=True)
        else:
            st.write("_No verified leadership members extracted._")

    with right:
        st.metric("Confidence Score", f"{record.get('confidence_score', 0.0):.2f}")
        st.metric("Processing Time", f"{record.get('processing_time_seconds', 0.0):.2f}s")
        st.metric("Pages Analyzed", len(record.get("pages_analyzed") or []))
        st.metric("Pages Failed", record.get("pages_failed", 0))

        st.markdown("**Contact Points**")
        contacts = record.get("contact_points") or []
        if contacts:
            for c in contacts:
                st.write(f"- `{c['email']}` ([source]({c['source_url']}))" if c.get("source_url") else f"- `{c['email']}`")
        else:
            st.write("_No public generic emails found._")

    with st.expander("Analyzed Source URLs", expanded=False):
        for url in record.get("pages_analyzed") or []:
            st.write(f"- {url}")

    if record.get("errors"):
        with st.expander("Execution Warnings & Errors", expanded=True):
            for err in record["errors"]:
                st.error(err)

    with st.expander("Raw JSON Output", expanded=False):
        st.json(record)


if __name__ == "__main__":
    main()
