"""
Wikipedia Client
=================

Fetches Wikipedia page content for a given entity.
Uses Wikipedia's REST API for clean text extraction.
Falls back to the `wikipedia` Python package if the REST API fails.

No external LLM API is used — only Wikipedia's public API.
"""

import re
import json
import urllib.request
import urllib.parse
import urllib.error
import html


def _strip_html_tags(text: str) -> str:
    """Remove HTML tags from text."""
    clean = re.sub(r'<[^>]+>', ' ', text)
    clean = html.unescape(clean)
    clean = re.sub(r'\s+', ' ', clean)
    return clean.strip()


def _fetch_via_rest_api(title: str) -> dict:
    """
    Fetch Wikipedia page content via the REST API.
    Returns dict with 'title', 'url', 'text' keys.
    """
    encoded_title = urllib.parse.quote(title.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/html/{encoded_title}"

    req = urllib.request.Request(url, headers={
        "User-Agent": "WikipediaRAG/1.0 (Educational Project)",
        "Accept": "text/html"
    })

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            html_content = response.read().decode("utf-8")

        # Extract text from HTML
        text = _strip_html_tags(html_content)

        # Clean up common Wikipedia artifacts
        text = re.sub(r'\[edit\]', '', text)
        text = re.sub(r'\[\d+\]', '', text)  # Remove citation numbers
        text = re.sub(r'\s+', ' ', text)

        page_url = f"https://en.wikipedia.org/wiki/{encoded_title}"
        return {"title": title, "url": page_url, "text": text.strip()}

    except urllib.error.HTTPError as e:
        raise Exception(f"HTTP {e.code} fetching '{title}': {e.reason}")
    except urllib.error.URLError as e:
        raise Exception(f"URL error fetching '{title}': {e.reason}")


def _fetch_via_action_api(title: str) -> dict:
    """
    Fetch Wikipedia page content via the Action API (extracts plain text).
    This is a fallback if the REST API fails.
    """
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "explaintext": "true",
        "format": "json",
        "redirects": "1",
    }
    query_string = urllib.parse.urlencode(params)
    url = f"https://en.wikipedia.org/w/api.php?{query_string}"

    req = urllib.request.Request(url, headers={
        "User-Agent": "WikipediaRAG/1.0 (Educational Project)"
    })

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))

        pages = data.get("query", {}).get("pages", {})
        for page_id, page_data in pages.items():
            if page_id == "-1":
                raise Exception(f"Page not found: '{title}'")
            text = page_data.get("extract", "")
            resolved_title = page_data.get("title", title)
            encoded = urllib.parse.quote(resolved_title.replace(" ", "_"))
            page_url = f"https://en.wikipedia.org/wiki/{encoded}"
            return {"title": resolved_title, "url": page_url, "text": text.strip()}

        raise Exception(f"No content found for '{title}'")

    except urllib.error.HTTPError as e:
        raise Exception(f"HTTP {e.code} fetching '{title}': {e.reason}")
    except urllib.error.URLError as e:
        raise Exception(f"URL error fetching '{title}': {e.reason}")


def fetch_wikipedia_page(title: str) -> dict:
    """
    Fetch Wikipedia page content for a given entity title.

    Tries the Action API first (cleaner text), then falls back to REST API.

    Args:
        title: The Wikipedia page title (e.g., "Albert Einstein")

    Returns:
        dict with keys: 'title', 'url', 'text'

    Raises:
        Exception if both methods fail.
    """
    # Try Action API first (gives clean plaintext)
    try:
        result = _fetch_via_action_api(title)
        if result and len(result.get("text", "")) > 100:
            return result
    except Exception:
        pass

    # Fallback to REST API (HTML → stripped text)
    try:
        result = _fetch_via_rest_api(title)
        if result and len(result.get("text", "")) > 100:
            return result
    except Exception:
        pass

    raise Exception(f"Failed to fetch Wikipedia content for '{title}' using both APIs.")
