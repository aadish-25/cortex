from dataclasses import dataclass, field
import html
import logging
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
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
    r"|conversation|user_query|unanswered_questions|cortex_notes|latest_message|tool_observation|observation"
    r"|turns|message)\b[^>]*>",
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


# ==========================================
# Search providers
# ==========================================
# Each provider takes the de-identified query and returns (raw results, HTTP status). A raw result
# is (title, url, snippet); `_to_result` sanitises and sandboxes every one the same way, whichever
# provider it came from. Request URLs and raw httpx errors are never logged: SerpApi carries its key
# in the query string.

RawResult = Tuple[str, str, str]

STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_BLOCKED = "blocked"
STATUS_ERROR = "error"


@dataclass
class SearchAttempt:
    provider: str
    status: str
    result_count: int = 0
    http_status: Optional[int] = None


@dataclass
class WebSearchOutcome:
    results: List[WebSearchResult] = field(default_factory=list)
    provider: Optional[str] = None
    status: str = STATUS_EMPTY
    attempts: List[SearchAttempt] = field(default_factory=list)


class ProviderBlocked(Exception):
    """The provider answered but refused the request (rate limit, quota, bot check, bad key)."""

    def __init__(self, http_status: Optional[int]):
        super().__init__(f"blocked (HTTP {http_status})")
        self.http_status = http_status


def _http_url(url: Any) -> Optional[str]:
    if not isinstance(url, str):
        return None
    parsed = urlparse(url)
    return url if parsed.scheme in {"http", "https"} and parsed.netloc else None


def _join(*parts: Any) -> str:
    return " | ".join(str(p).strip() for p in parts if p not in (None, "", [], {}) and str(p).strip())


def parse_serpapi_payload(data: Dict[str, Any], max_results: int) -> List[RawResult]:
    """Answer box first (Google's direct answer), then shopping results with price and rating, then
    organic results. Every field SerpApi gives is kept as text so the answer has real details."""
    out: List[RawResult] = []
    box = data.get("answer_box") or {}
    if isinstance(box, dict):
        url = _http_url(box.get("link"))
        text = _join(box.get("answer"), box.get("snippet"), box.get("result"),
                     "; ".join(map(str, box.get("list") or [])) or None)
        if url and text:
            out.append((str(box.get("title") or "Answer"), url, text))
    for item in data.get("shopping_results") or []:
        url = _http_url(item.get("link") or item.get("product_link"))
        if not url:
            continue
        rating = f"rating {item['rating']}" + (f" ({item['reviews']} reviews)" if item.get("reviews") else "") if item.get("rating") else None
        text = _join(item.get("price"), rating, item.get("source"), item.get("delivery"),
                     ", ".join(map(str, item.get("extensions") or [])) or None)
        out.append((str(item.get("title") or "Product"), url, text))
    for item in data.get("organic_results") or []:
        url = _http_url(item.get("link"))
        if not url:
            continue
        rich = (item.get("rich_snippet") or {}).get("top") or {}
        extensions = ", ".join(map(str, rich.get("extensions") or [])) or None
        text = _join(item.get("snippet"), extensions, item.get("date"))
        out.append((str(item.get("title") or "Web Result"), url, text))
    return out[:max_results]


async def _search_serpapi(client: httpx.AsyncClient, query: str, max_results: int) -> Tuple[List[RawResult], int]:
    from backend.core.config import settings

    resp = await client.get(
        "https://serpapi.com/search.json",
        params={"engine": "google", "q": query, "num": max_results, "api_key": settings.SERPAPI_API_KEY},
    )
    if resp.status_code in (401, 403, 429):
        raise ProviderBlocked(resp.status_code)
    if resp.status_code != 200:
        return [], resp.status_code
    data = resp.json()
    if data.get("error") and not data.get("organic_results"):
        # SerpApi reports "no results" and quota or key problems the same way; only the first is empty.
        if "hasn't returned any results" in str(data["error"]):
            return [], resp.status_code
        raise ProviderBlocked(resp.status_code)
    return parse_serpapi_payload(data, max_results), resp.status_code


async def _search_tavily(client: httpx.AsyncClient, query: str, max_results: int) -> Tuple[List[RawResult], int]:
    from backend.core.config import settings

    resp = await client.post(
        "https://api.tavily.com/search",
        json={"query": query, "max_results": max_results, "include_answer": True},
        headers={"Authorization": f"Bearer {settings.TAVILY_API_KEY}"},
    )
    if resp.status_code in (401, 403, 429, 432, 433):
        raise ProviderBlocked(resp.status_code)
    if resp.status_code != 200:
        return [], resp.status_code
    data = resp.json()
    out: List[RawResult] = []
    for item in data.get("results") or []:
        url = _http_url(item.get("url"))
        if url and item.get("content"):
            out.append((str(item.get("title") or "Web Result"), url, str(item["content"])))
    return out[:max_results], resp.status_code


async def _search_duckduckgo(client: httpx.AsyncClient, query: str, max_results: int) -> Tuple[List[RawResult], int]:
    resp = await client.get(
        "https://html.duckduckgo.com/html/",
        params={"q": query},
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
    )
    if resp.status_code in (202, 403, 429):  # 202 is DuckDuckGo's bot-check page
        raise ProviderBlocked(resp.status_code)
    if resp.status_code != 200:
        return [], resp.status_code
    soup = BeautifulSoup(resp.text, "html.parser")
    out: List[RawResult] = []
    for link in soup.find_all("a", class_="result__snippet", limit=max_results):
        snippet = link.get_text(" ", strip=True)
        parent = link.find_parent("div", class_="result")
        title_elem = parent.find("a", class_="result__url") if parent else None
        title = title_elem.get_text(strip=True) if title_elem else "Web Result"
        raw_url = title_elem.get("href") if title_elem else None
        if isinstance(raw_url, list):
            raw_url = raw_url[0] if raw_url else None
        url = _http_url(urljoin("https://duckduckgo.com", raw_url) if isinstance(raw_url, str) else "")
        if url:
            out.append((title, url, snippet))
    return out, resp.status_code


ProviderFn = Callable[[httpx.AsyncClient, str, int], Awaitable[Tuple[List[RawResult], int]]]


def _providers() -> List[Tuple[str, ProviderFn]]:
    """Providers in order, skipping any whose key is not set. DuckDuckGo needs none."""
    from backend.core.config import settings

    chain: List[Tuple[str, ProviderFn]] = []
    if settings.SERPAPI_API_KEY:
        chain.append(("serpapi", _search_serpapi))
    if settings.TAVILY_API_KEY:
        chain.append(("tavily", _search_tavily))
    chain.append(("duckduckgo", _search_duckduckgo))
    return chain


def _to_result(raw: RawResult) -> WebSearchResult:
    title, url, raw_snippet = raw
    snippet = sanitize_inbound_web_snippet(raw_snippet)
    return WebSearchResult(
        title=title,
        url=url,
        snippet=snippet,
        is_sanitized=True,
        sandboxed_xml=wrap_in_untrusted_xml(title, url, snippet),
    )


def rebuild_web_result(title: str, url: str, snippet: str) -> Optional[WebSearchResult]:
    """A result saved with an earlier answer, sanitised and sandboxed again before reuse."""
    clean_url = _http_url(url)
    if not clean_url or not snippet:
        return None
    return _to_result((html.unescape(str(title or "Web Result")), clean_url, html.unescape(str(snippet))))


async def search_web(query: str, max_results: Optional[int] = None) -> WebSearchOutcome:
    """Tries each configured provider in order and stops at the first with results. Every attempt is
    recorded (provider, status, result count, HTTP status) for the debug trace."""
    from backend.core.config import settings

    limit = max_results or settings.WEB_SEARCH_MAX_RESULTS
    scrubbed_query = deidentify_outbound_query(query)
    outcome = WebSearchOutcome()
    async with httpx.AsyncClient(timeout=settings.WEB_SEARCH_TIMEOUT_S) as client:
        for name, fn in _providers():
            try:
                raw, http_status = await fn(client, scrubbed_query, limit)
            except ProviderBlocked as blocked:
                outcome.attempts.append(SearchAttempt(name, STATUS_BLOCKED, 0, blocked.http_status))
                logger.warning("Web search provider %s refused the request (HTTP %s).", name, blocked.http_status)
                continue
            except Exception as exc:
                outcome.attempts.append(SearchAttempt(name, STATUS_ERROR))
                logger.warning("Web search provider %s failed (%s).", name, type(exc).__name__)
                continue
            results = [_to_result(r) for r in raw]
            status = STATUS_OK if results else STATUS_EMPTY
            outcome.attempts.append(SearchAttempt(name, status, len(results), http_status))
            if results:
                outcome.results, outcome.provider, outcome.status = results, name, STATUS_OK
                return outcome
    # Nothing anywhere: the turn's status is the most telling attempt (a block or error beats empty).
    statuses = {a.status for a in outcome.attempts}
    if STATUS_EMPTY not in statuses:
        outcome.status = STATUS_BLOCKED if STATUS_BLOCKED in statuses else STATUS_ERROR
    return outcome


async def execute_web_search(
    query: str,
    max_results: int = 3,
    user_id: Optional[uuid.UUID] = None,
    session: Optional[AsyncSession] = None,
) -> List[WebSearchResult]:
    """Results only, for callers that do not need the attempts. Never fabricates a source: when every
    provider fails the list is empty (Decision D25)."""
    try:
        return (await search_web(query, max_results)).results
    except Exception as exc:
        logger.warning("Live web search failed (%s).", type(exc).__name__)
        return []
