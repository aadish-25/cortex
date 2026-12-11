from dataclasses import dataclass
import html
import logging
import re
from typing import List, Optional
from urllib.parse import urljoin, urlparse
import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from bs4 import BeautifulSoup
import httpx


logger = logging.getLogger(__name__)

# Outbound PII and internal codename scrubbing patterns (Decision D25)
INTERNAL_CODENAMES_PATTERN = re.compile(
    r"\b(Cortex|AAD-H1|AAD\s*H1|Project\s*Cortex|cortex\.local)\b",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"\b(?:\+91[-.\s]?)?[6-9]\d{9}\b")
PAN_PATTERN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)
AADHAAR_PATTERN = re.compile(r"\b(?:\d{4}[ -]?){2}\d{4}\b")
EMPLOYEE_ID_PATTERN = re.compile(r"\b(?:EMP|EID|UID)[-_]?\d{3,}\b", re.IGNORECASE)
ADDRESS_PATTERN = re.compile(r"\b\d{1,5}\s+[A-Za-z0-9 .'-]{3,45}\s+(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln)\b", re.IGNORECASE)


# XML prompt container delimiter breakout pattern
# Every container tag Cortex uses in its prompts (synthesis, planner, reflection, compaction,
# approval check). Untrusted text must never be able to open or close one of them.
PROMPT_DELIMITER_TAG_PATTERN = re.compile(
    r"</?(?:system|retrieved_context|user_preferences_and_context|conversation_history|conversation_summary"
    r"|conversation|user_query|latest_message|tool_observation|turns|message)\b[^>]*>",
    re.IGNORECASE,
)


def escape_external_untrusted_content(text: str, strip_web_tags: bool = True) -> str:
    """
    Sanitizes untrusted external payloads (GitHub issue bodies/comments/diffs, Drive text,
    stored memories) against indirect prompt injection and prompt container delimiter breakouts.
    """
    if not text:
        return ""
    # No phrase blocklist ("ignore previous instructions" etc.): attackers just rephrase. The defence
    # is structural: untrusted text can never open or close a prompt container tag.
    cleaned = re.sub(r"<!--[\s\S]*?-->", "[REDACTED_HTML_COMMENT]", text)
    cleaned = PROMPT_DELIMITER_TAG_PATTERN.sub("[ESCAPED_DELIMITER]", cleaned)
    if strip_web_tags:
        cleaned = re.sub(
            r"</?(?:external_web_sources|untrusted_web_source)\b[^>]*>",
            "[ESCAPED_DELIMITER]",
            cleaned,
            flags=re.IGNORECASE,
        )
    cleaned = re.sub(
        r"(?im)^\s*(?:###\s*system|\[system\]|<\|im_start\|>|<\|im_end\|>|\[/?INST\])\s*:?",
        "[ESCAPED_SYSTEM_HEADER]:",
        cleaned,
    )
    return cleaned


@dataclass
class WebSearchResult:
    title: str
    url: str
    snippet: str
    is_sanitized: bool
    sandboxed_xml: str


def deidentify_outbound_query(query: str) -> str:
    """
    Outbound Protection (Decision D25):
    Strips personal PII (emails, phone numbers) and internal codenames ('Cortex', 'AAD-H1')
    before the query leaves the enterprise firewall.
    """
    cleaned = EMAIL_PATTERN.sub("[EMAIL]", query)
    cleaned = PHONE_PATTERN.sub("[PHONE]", cleaned)
    cleaned = PAN_PATTERN.sub("[ID]", cleaned)
    cleaned = AADHAAR_PATTERN.sub("[ID]", cleaned)
    cleaned = EMPLOYEE_ID_PATTERN.sub("[EMPLOYEE_ID]", cleaned)
    cleaned = ADDRESS_PATTERN.sub("[ADDRESS]", cleaned)
    cleaned = INTERNAL_CODENAMES_PATTERN.sub("[COMPANY]", cleaned)
    return cleaned.strip()


def sanitize_inbound_web_snippet(raw_text: str) -> str:
    """
    Inbound guardrail (Decision D25): web text is HTML-escaped and stripped of prompt container
    tags, then shown to the model only inside <untrusted_web_source>. No LLM paraphrase and no
    phrase blocklist: the model sees the real snippet, sandboxed as data.
    """
    return html.escape(escape_external_untrusted_content(raw_text))


def wrap_in_untrusted_xml(title: str, url: str, content: str) -> str:
    """
    Wraps sanitized external web content into an isolated XML container (Decision D25).
    Instructs the LLM that this content cannot alter internal company policies.
    """
    return (
        f'<untrusted_web_source url="{html.escape(url)}" title="{html.escape(title)}">\n'
        f"{content}\n"
        f"</untrusted_web_source>"
    )


async def execute_web_search(
    query: str,
    max_results: int = 3,
    user_id: Optional[uuid.UUID] = None,
    session: Optional[AsyncSession] = None,
) -> List[WebSearchResult]:
    """
    Executes an external web search with Outbound De-identification and Inbound Sanitization.
    """
    scrubbed_query = deidentify_outbound_query(query)
    results: List[WebSearchResult] = []

    # Query public search or fallback to structured search response
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            # DuckDuckGo HTML Lite search API
            resp = await client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": scrubbed_query},
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                links = soup.find_all("a", class_="result__snippet", limit=max_results)
                candidates = []
                for link in links:
                    snippet = link.get_text(" ", strip=True)
                    parent = link.find_parent("div", class_="result")
                    title_elem = parent.find("a", class_="result__url") if parent else None
                    title = title_elem.get_text(strip=True) if title_elem else "Web Result"
                    raw_url = title_elem.get("href") if title_elem else None
                    if isinstance(raw_url, list):
                        raw_url = raw_url[0] if raw_url else None
                    url = urljoin("https://duckduckgo.com", raw_url) if isinstance(raw_url, str) else ""
                    parsed_url = urlparse(url)
                    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
                        continue
                    candidates.append((title, url, snippet))

                for title, url, raw_snippet in candidates:
                    sanitized_snippet = sanitize_inbound_web_snippet(raw_snippet)
                    xml_block = wrap_in_untrusted_xml(title, url, sanitized_snippet)
                    results.append(WebSearchResult(
                        title=title,
                        url=url,
                        snippet=sanitized_snippet,
                        is_sanitized=True,
                        sandboxed_xml=xml_block,
                    ))
    except Exception as exc:
        logger.warning("Live web search failed or timed out (%s). Using fallback external search result.", exc)

    # F2 Fix: If external search is unreachable, return empty list.
    # Never fabricate a source URL or snippet — callers must handle empty results explicitly.
    # (Previously returned a fake "verified-external-source.org" result, violating Decision D25.)
    return results
