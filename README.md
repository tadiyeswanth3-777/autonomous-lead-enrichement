# Autonomous Lead Enrichment Agent

An autonomous Python AI agent that accepts a list of company domains, crawls public company pages with a headless Chromium browser, cleans and structures the extracted text, and uses an LLM (**Google Gemini** or **OpenAI**) with strict **Pydantic** validation to generate grounded B2B company intelligence.

---

## 1. Problem Statement

Sales, partnerships, and venture teams frequently receive raw lists of company domains (e.g., `postman.com`, `supabase.com`, `vapi.ai`) and spend hours manually opening multiple tabs (`/about`, `/team`, `/contact`, `/pricing`) to understand what each company builds, who it sells to, who leads it, and how to contact it.

Simple HTTP requests fail on modern JavaScript-rendered websites, raw HTML bloats LLM token budgets, and unconstrained LLM prompts frequently fabricate email addresses or LinkedIn URLs. This project solves all three challenges with an end-to-end, fault-isolated agentic pipeline.

---

## 2. Key Features

- **Autonomous Headless Browser Automation (`Playwright`)**: Normalizes domains, renders JavaScript-heavy SPAs, follows redirects, blocks unnecessary heavy media/font assets for speed, and enforces per-domain timeouts and page caps.
- **Intelligent Page Discovery & Adaptive Loop**: Discovers same-domain links, deduplicates normalized URLs, excludes noise (`/blog/...`, `/privacy`, `.pdf`), prioritizes high-signal routes (`/about`, `/company`, `/team`, `/leadership`, `/contact`, `/pricing`, `/careers`), and adapts navigation to remaining intelligence gaps.
- **Signal-Preserving Content Cleaning (`BeautifulSoup4`)**: Extracts `JSON-LD` schema metadata, `mailto:` addresses, and LinkedIn links *before* stripping `<script>`, `<style>`, `<svg>`, `<nav>`, `<footer>`, and cookie banners; converts content into deduplicated, token-bounded Markdown organized by source URL.
- **Strict Grounded LLM Intelligence (`Gemini` / `OpenAI` + `Pydantic v2`)**:
  - Switchable provider via `LLM_PROVIDER` (`gemini` or `openai`) without modifying scraper code.
  - Enforces strict JSON structured output with automatic malformed-JSON repair retries.
  - Cross-checks extracted emails, leadership names, and LinkedIn URLs against scraped evidence to eliminate hallucinations.
  - Computes calibrated confidence scores (`0.0` to `1.0`) based on evidence completeness and source reliability.
- **Fault Isolation & Passive Anti-Bot Respect**: Handles DNS failures, HTTP 404/403, navigation timeouts, empty pages, rate limits (429), and missing credentials per domain without crashing the batch. Never attempts to bypass CAPTCHAs or anti-bot walls.
- **Token & Estimated Cost Tracking**: Captures actual provider `input_tokens` and `output_tokens`, applies configurable USD pricing (`CUSTOM_INPUT_COST_PER_1M` / `CUSTOM_OUTPUT_COST_PER_1M`), and marks costs as estimates.
- **Bonus Capabilities Included**:
  - Optional **Tavily** search enrichment for public founder/leadership attribution (`source_type: "external_search"`).
  - Gap-driven **agentic navigation loop** with optional LLM link selection.
  - **Concurrent domain processing** bounded by `MAX_CONCURRENT_DOMAINS`.
  - Interactive **Streamlit dashboard** (`dashboard.py`) for browsing `output/output.json`.

---

## 3. System Architecture

```text
INPUT DOMAINS
      │
      ▼
DOMAIN VALIDATION & NORMALIZATION
      │
      ▼
HEADLESS BROWSER INITIALIZATION (Playwright Chromium, isolated context per domain)
      │
      ▼
HOMEPAGE CRAWLING & JS RENDERING
      │
      ▼
RELEVANT PAGE DISCOVERY (same-domain, deduplicated, scored /about /team /contact /pricing)
      │
      ▼
ADAPTIVE AGENTIC NAVIGATION LOOP (fills missing overview, audience, contacts, leadership)
      │
      ▼
CONTENT EXTRACTION & CLEANING (JSON-LD, mailto:, LinkedIn -> Markdown per source URL)
      │
      ├──► [Optional] TAVILY EXTERNAL SEARCH (strictly attributed as external_search)
      ▼
LLM INTELLIGENCE EXTRACTION (Gemini / OpenAI structured output + JSON repair retry)
      │
      ▼
PYDANTIC VALIDATION, GROUNDING CHECK & CONFIDENCE SCORING
      │
      ▼
TOKEN & ESTIMATED COST TRACKING
      │
      ▼
STRUCTURED JSON OUTPUT (output/output.json)
```

---

## 4. Technologies Used

- **Python 3.11+** (tested on Python 3.12)
- **Playwright** (async headless Chromium browser automation)
- **BeautifulSoup4 + lxml** (HTML parsing & boilerplate removal)
- **Pydantic v2** (strict JSON schema enforcement & data validation)
- **Google GenAI SDK (`google-genai`)** & **OpenAI SDK (`openai`)** (structured LLM extraction)
- **httpx** (async Tavily search integration)
- **python-dotenv** (environment configuration)
- **asyncio** (bounded concurrent domain orchestration)
- **pytest + pytest-asyncio** (unit & fault-isolation testing)
- **Streamlit** (optional visualization dashboard)

---

## 5. Folder Structure

```text
lead-enrichment-agent/
│
├── app/
│   ├── __init__.py
│   ├── agent.py              # Autonomous workflow, grounding & per-domain fault isolation
│   ├── browser.py            # Async Playwright manager & passive anti-bot detection
│   ├── config.py             # Environment settings loader (.env)
│   ├── content_cleaner.py    # HTML cleaning, JSON-LD/mailto extraction, Markdown formatting
│   ├── cost_tracker.py       # Token counting & configurable USD cost estimation
│   ├── llm_extractor.py      # Gemini/OpenAI structured extraction + JSON repair retries
│   ├── page_discovery.py     # URL deduplication, noise filtering & priority ranking
│   ├── schemas.py            # Pydantic v2 models & validators
│   ├── scraper.py            # Selective retry wrapper for transient browser errors
│   ├── search.py             # Optional Tavily external search with source attribution
│   └── utils.py              # Domain/URL normalization, email filtering, async backoff
│
├── output/
│   └── output.json           # Generated company intelligence output
│
├── tests/
│   ├── __init__.py
│   ├── test_agent_and_discovery.py
│   ├── test_content_cleaner.py
│   ├── test_extractor.py
│   └── test_schemas.py
│
├── dashboard.py              # Optional Streamlit dashboard
├── main.py                   # CLI entry point
├── pytest.ini
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 6. Prerequisites

- **Python 3.11 or higher** (`python3 --version`)
- **pip** and **venv**
- An API key for **Google Gemini** (`GEMINI_API_KEY`) or **OpenAI** (`OPENAI_API_KEY`)
- *(Optional)* A **Tavily API key** (`TAVILY_API_KEY`) for external founder/leadership search attribution

---

## 7. Installation Instructions

### 1. Clone the repository and create a virtual environment

```bash
git clone <your-repo-url>
cd lead-enrichment-agent
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Playwright Chromium browser

```bash
playwright install chromium
```

*(On minimal Linux servers, you may also need `playwright install-deps chromium`.)*

---

## 8. API Key & Environment Variable Setup

Copy the example environment file and add your API key:

```bash
cp .env.example .env
```

Edit `.env`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `gemini` | LLM backend to use: `gemini` or `openai` |
| `GEMINI_API_KEY` | *(empty)* | Google AI Studio API key (required when `LLM_PROVIDER=gemini`) |
| `OPENAI_API_KEY` | *(empty)* | OpenAI API key (required when `LLM_PROVIDER=openai`) |
| `MODEL_NAME` | `gemini-2.5-flash` | Model name (defaults to `gemini-2.5-flash` or `gpt-4o-mini`) |
| `TAVILY_API_KEY` | *(empty)* | Optional Tavily key for public leadership search fallback |
| `ENABLE_TAVILY_SEARCH` | `true` | Enable/disable Tavily lookup when `TAVILY_API_KEY` is present |
| `MAX_PAGES_PER_DOMAIN` | `8` | Maximum internal pages analyzed per domain |
| `PAGE_TIMEOUT` | `30000` | Playwright navigation timeout in milliseconds |
| `MAX_CONCURRENT_DOMAINS` | `3` | Maximum domains crawled concurrently |
| `AGENTIC_NAVIGATION` | `true` | Enables adaptive gap-driven page selection |
| `HEADLESS` | `true` | Run Chromium headless (`false` for visual debugging) |
| `MAX_CONTENT_CHARS_PER_PAGE` | `6000` | Per-page cleaned Markdown cap sent to LLM |
| `MAX_TOTAL_CHARS_FOR_LLM` | `28000` | Total prompt character budget across pages per domain |
| `CUSTOM_INPUT_COST_PER_1M` | *(unset)* | Optional USD override per 1M input tokens |
| `CUSTOM_OUTPUT_COST_PER_1M` | *(unset)* | Optional USD override per 1M output tokens |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

> **Security Note:** Never commit `.env` or API keys. `.gitignore` already excludes `.env` files.

---

## 9. Running the Agent

### Run on the three mandatory test domains (`postman.com`, `supabase.com`, `vapi.ai`)

```bash
.venv/bin/python main.py
```

### Run on custom domains or an input file

```bash
# Pass domains directly
.venv/bin/python main.py --domains https://postman.com https://supabase.com https://vapi.ai

# Switch provider/model from CLI without editing code
.venv/bin/python main.py --provider openai --model gpt-4o-mini --max-pages 6

# Load domains from a newline-delimited file or JSON array
.venv/bin/python main.py --input-file domains.txt --output output/output.json
```

### Run Unit Tests

```bash
.venv/bin/pytest -v
```

### Launch Optional Streamlit Dashboard

```bash
.venv/bin/streamlit run dashboard.py
```

---

## 10. Example Input & Output

### Example Input
`https://postman.com`, `https://supabase.com`, `https://vapi.ai`

### Output Schema (`output/output.json`)

```json
[
  {
    "company_name": "Example Company",
    "domain": "example.com",
    "company_overview": "Concise two-sentence description grounded strictly in crawled pages.",
    "target_audience": [
      "API developers",
      "Engineering teams"
    ],
    "contact_points": [
      {
        "email": "support@example.com",
        "source_url": "https://example.com/contact"
      }
    ],
    "leadership": [
      {
        "name": "Actual Discovered Name",
        "role": "CEO & Co-Founder",
        "linkedin_url": "https://www.linkedin.com/in/actual-profile",
        "source_url": "https://example.com/about",
        "source_type": "website"
      }
    ],
    "confidence_score": 0.9,
    "pages_analyzed": [
      "https://example.com",
      "https://example.com/about",
      "https://example.com/contact"
    ],
    "processing_status": "success",
    "errors": [],
    "token_usage": {
      "input_tokens": 3420,
      "output_tokens": 310
    },
    "model_name": "gemini-2.5-flash",
    "estimated_cost_usd": 0.000699,
    "cost_is_estimated": true,
    "pages_failed": 0,
    "processing_time_seconds": 8.42
  }
]
```

---

## 11. Error Handling Strategy

- **Per-Domain Fault Isolation**: Each domain runs inside an isolated Playwright `BrowserContext` and error boundary via `asyncio.gather(..., return_exceptions=True)`. If one domain fails (invalid hostname, DNS failure, timeout, HTTP 403/404), the remaining domains continue unaffected.
- **Transient vs. Permanent Errors**: `PageScraper` retries timeouts and 5xx/429 responses with exponential backoff + jitter, while immediately skipping permanent errors like HTTP 404 or DNS resolution errors.
- **Ethical Anti-Bot Respect**: `BrowserManager` detects Cloudflare/CAPTCHA gates and HTTP 403 restrictions passively, logs the restriction, and moves on without attempting to bypass protections.
- **LLM Resilience**: Handles API rate limits (`429`) via exponential backoff, repairs malformed JSON or Pydantic `ValidationError` outputs via corrective follow-up prompts, and falls back gracefully with `processing_status: "partial"` (preserving scraped URLs and deterministic `mailto:` contacts) if credentials are missing or API calls fail.

---

## 12. Cost Tracking Explanation

- Token counts (`input_tokens`, `output_tokens`) are read exclusively from the LLM SDK response metadata (`usage_metadata` for Gemini, `usage` for OpenAI) and never fabricated (`0` if an API call was skipped or metadata was absent).
- `estimated_cost_usd` uses a configurable lookup table in `app/cost_tracker.py` (with optional overrides via `CUSTOM_INPUT_COST_PER_1M` and `CUSTOM_OUTPUT_COST_PER_1M`) and is explicitly marked with `"cost_is_estimated": true`.

---

## 13. Limitations & Future Improvements

- **Anti-Bot Protected Pages**: Sites placing strict Cloudflare challenges on `/about` or `/team` are intentionally not bypassed, which can limit leadership discovery on protected domains unless optional Tavily search is enabled.
- **Dynamic Client-Side Contact Forms**: Websites that omit public email addresses in favor of interactive JavaScript contact forms will return `contact_points: []` rather than guessing `info@` or `hello@`.
- **Future Improvements**:
  - Add persistent response caching (SQLite/Redis) to avoid re-crawling domains within short intervals.
  - Add `robots.txt` parsing and crawl-delay compliance checks.
  - Export enrichment reports directly to CSV / CRM webhooks (HubSpot, Salesforce).
