"""Tests for HTML content cleaning, signal extraction, and Markdown formatting."""

from app.content_cleaner import ContentCleaner, format_pages_for_llm


SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Acme AI | Developer Platform</title>
  <meta name="description" content="Acme AI builds developer infrastructure.">
  <script type="application/ld+json">
  {
    "@context": "https://schema.org",
    "@type": "Organization",
    "name": "Acme AI",
    "founder": {
      "@type": "Person",
      "name": "Ada Lovelace",
      "jobTitle": "CEO",
      "sameAs": "https://www.linkedin.com/in/adalovelace"
    }
  }
  </script>
  <style>.hero { color: red; }</style>
</head>
<body>
  <nav>
    <a href="/pricing">Pricing</a>
    <a href="/docs">Docs</a>
  </nav>
  <div id="cookie-consent-banner">Accept all cookies</div>
  <main>
    <h1>Build APIs Faster</h1>
    <p>Acme AI helps engineering teams ship reliable voice and API workflows.</p>
    <p>Acme AI helps engineering teams ship reliable voice and API workflows.</p>
    <h2>Who We Serve</h2>
    <ul>
      <li>Backend engineering teams</li>
      <li>AI product startups</li>
    </ul>
    <svg><path d="M0 0 L10 10"></path></svg>
    <script>console.log("tracking noise");</script>
  </main>
  <footer>
    <a href="mailto:hello@acme.ai">Contact Us</a>
    <a href="https://www.linkedin.com/company/acme-ai">LinkedIn</a>
    <p>Copyright 2026 Acme AI</p>
  </footer>
</body>
</html>
"""


def test_content_cleaner_removes_noise_and_preserves_signals() -> None:
    cleaner = ContentCleaner(max_chars_per_page=4000)
    cleaned = cleaner.clean(SAMPLE_HTML, "https://acme.ai")

    assert cleaned.title == "Acme AI | Developer Platform"
    assert "Acme AI builds developer infrastructure." in cleaned.meta_description
    assert "hello@acme.ai" in cleaned.discovered_emails
    assert any("linkedin.com/company/acme-ai" in u for u in cleaned.discovered_linkedin_urls)
    assert any("Ada Lovelace" in fact for fact in cleaned.json_ld_facts)

    # Scripts, styles, SVG paths, nav, footer copyright, and cookie banners must be removed.
    md = cleaned.markdown_content
    assert "tracking noise" not in md
    assert "color: red" not in md
    assert "M0 0 L10 10" not in md
    assert "Accept all cookies" not in md
    assert "Copyright 2026 Acme AI" not in md

    # Headings, paragraphs, and list items should convert cleanly and deduplicate.
    assert "# Build APIs Faster" in md
    assert "## Who We Serve" in md
    assert "- Backend engineering teams" in md
    assert md.count("Acme AI helps engineering teams ship reliable voice and API workflows.") == 1


def test_content_cleaner_truncates_long_pages_and_formats_by_source_url() -> None:
    long_paragraphs = "".join(f"<p>Paragraph {i}: " + ("word " * 40) + "</p>" for i in range(40))
    html = f"<html><body><main><h1>Overview</h1>{long_paragraphs}</main></body></html>"

    cleaner = ContentCleaner(max_chars_per_page=500)
    cleaned = cleaner.clean(html, "https://acme.ai/about")
    assert len(cleaned.markdown_content) <= 500

    prompt_text = format_pages_for_llm([cleaned], max_total_chars=2000)
    assert "=== SOURCE URL: https://acme.ai/about ===" in prompt_text
    assert "# Overview" in prompt_text


def test_content_cleaner_handles_empty_html() -> None:
    cleaner = ContentCleaner()
    cleaned = cleaner.clean("", "https://acme.ai/empty")
    assert cleaned.markdown_content == ""
    assert cleaned.discovered_emails == []
