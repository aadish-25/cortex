"""Document scope: which documents a conversation is about.

Search alone cannot tell "Northstar's API key rotation" from the platform manual's key rotation:
both are about API key rotation, and a product name is one word among many in the query. So the
scope is decided in code, not left to the router's rewrite:

1. Names. Every live document gets "name tokens": words of its title the corpus uses like a name
   (see _is_name). "northstar", "apex" or "meridian" name documents; "security" or "platform"
   appear everywhere and name nothing. Matching is typo-tolerant
   ("northstart"), so no prompt rule or hand-kept alias list is needed, and a new document gets
   its names on upload.
2. Stickiness. A document named in the current message wins. Otherwise the most recent user
   message in the last few turns that named one keeps it in scope, so "how often must keys be
   rotated" after three Northstar questions stays on Northstar. "all documents" clears it.
3. Follow-ups on an answer ("are these from different pages") are scoped to the documents that
   answer came from.

The scope narrows the search (Qdrant filter on document_id, together with the RBAC filter). When the
scoped search finds nothing HIGH, the executor searches everything, so a wrong scope costs one
search, never an answer. Only documents the user may read are matched, so the trace never names
a document the user cannot see.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import logging
import re
import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set

from qdrant_client import QdrantClient, models

from backend.core.config import settings
from backend.models.chat import ChatMessage, ChatRole
from backend.models.enums import ClearanceLevel, Role
from backend.models.user import User
from backend.services.retrieval.access_filter import allowed_clearance_levels

logger = logging.getLogger(__name__)

_DOC_HEADER_RE = re.compile(r"^\[Document:\s*(.+?)\s*\|")
_WORD_RE = re.compile(r"[a-z0-9]+")
_RAW_WORD_RE = re.compile(r"[A-Za-z0-9]+")
# Words that are never names, whatever their counts (years, filler words of titles).
_NEVER_NAMES = {
    "and", "the", "for", "with", "from", "into", "under", "over", "of", "to", "in", "on",
    "handbook", "manual", "policy", "policies", "guide", "playbook", "document", "documents",
}
_CLEAR_SCOPE_RE = re.compile(
    r"\b(all|any|every|other|across)\s+(the\s+)?(docs?|documents?|sources?|files?)\b", re.IGNORECASE
)
# How many earlier user messages keep a named document in scope.
STICKY_USER_TURNS = 3
_CATALOGUE_TTL_S = 600.0


@dataclass
class DocInfo:
    doc_id: str
    title: str
    department: str
    clearance_level: str


@dataclass
class Catalogue:
    docs: Dict[str, DocInfo] = field(default_factory=dict)
    # name token -> document ids it names
    names: Dict[str, Set[str]] = field(default_factory=dict)


@dataclass
class DocScope:
    doc_ids: List[str]
    titles: List[str]
    reason: str  # "named", "earlier_turn", "referenced_answer"

    @property
    def key(self) -> str:
        return ",".join(sorted(self.doc_ids))


_lock = threading.Lock()
_catalogue: Optional[Catalogue] = None
_built_at = 0.0


def invalidate_catalogue() -> None:
    """Rebuild on next use (called whenever document chunks are added, flipped live or removed)."""
    global _catalogue
    with _lock:
        _catalogue = None


def _words(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


def build_catalogue(client: QdrantClient) -> Catalogue:
    """One pass over the live chunks: titles, access fields and word statistics."""
    docs: Dict[str, DocInfo] = {}
    counts: Dict[str, Counter] = {}  # word -> {doc_id: occurrences}
    capitalised: Counter = Counter()
    seen: Counter = Counter()
    offset = None
    live = models.Filter(must=[models.FieldCondition(key="is_live", match=models.MatchValue(value=True))])
    while True:
        points, offset = client.scroll(
            collection_name=settings.QDRANT_COLLECTION,
            scroll_filter=live,
            limit=512,
            offset=offset,
            with_payload=["document_id", "stamped_content", "text", "department", "clearance_level", "citation"],
            with_vectors=False,
        )
        for p in points:
            pl = p.payload or {}
            doc_id = str(pl.get("document_id") or "")
            if not doc_id:
                continue
            if doc_id not in docs:
                m = _DOC_HEADER_RE.match(str(pl.get("stamped_content") or ""))
                title = m.group(1).strip() if m else str(pl.get("citation") or "").strip("[]").split(", Section:")[0]
                docs[doc_id] = DocInfo(doc_id, title, str(pl.get("department") or ""), str(pl.get("clearance_level") or ""))
            for raw in _RAW_WORD_RE.findall(str(pl.get("text") or "")):
                w = raw.lower()
                counts.setdefault(w, Counter())[doc_id] += 1
                seen[w] += 1
                if raw[0].isupper():
                    capitalised[w] += 1
        if offset is None:
            break

    title_words: Dict[str, Set[str]] = {}
    for doc_id, info in docs.items():
        for w in set(_words(info.title)):
            if len(w) >= 4 and not w.isdigit() and w not in _NEVER_NAMES:
                title_words.setdefault(w, set()).add(doc_id)
    names: Dict[str, Set[str]] = {}
    for w, titled in title_words.items():
        if _is_name(w, titled, counts.get(w, Counter()), capitalised[w], seen[w]):
            names[w] = titled
    return Catalogue(docs=docs, names=names)


def _is_name(word: str, titled: Set[str], per_doc: Counter, capitalised: int, seen: int) -> bool:
    """A title word names its document(s) when the corpus uses it like a name.

    - It titles at most two documents ("project" titles five: not a name).
    - And one of: (a) almost no other document uses it; (b) it is written capitalised, like a
      proper noun, and a fair share of its uses are in the titled documents (Apex, Orion, MedCore
      are mentioned across the corpus but are still names); (c) most of its uses are in the
      titled documents.
    Generic words (security, platform, leave) fail all three.
    """
    if len(titled) > 2:
        return False
    total = sum(per_doc.values())
    df = len(per_doc)
    if total == 0:
        return True  # in the title only: nothing else uses it
    concentration = sum(per_doc[d] for d in titled) / total
    cap_ratio = capitalised / seen if seen else 0.0
    return (
        df <= len(titled) + 1
        or (cap_ratio >= 0.85 and concentration >= 0.3)
        or concentration >= 0.65
    )


def get_catalogue(client: QdrantClient) -> Catalogue:
    global _catalogue, _built_at
    with _lock:
        if _catalogue is not None and time.monotonic() - _built_at < _CATALOGUE_TTL_S:
            return _catalogue
    cat = build_catalogue(client)
    with _lock:
        _catalogue, _built_at = cat, time.monotonic()
    logger.info("Document name catalogue: %d documents, %d name tokens", len(cat.docs), len(cat.names))
    return cat


def _can_read(user: User, info: DocInfo) -> bool:
    if user.role == Role.ADMIN:
        return True
    allowed = {lvl.value for lvl in allowed_clearance_levels(user)}
    if info.clearance_level not in allowed:
        return False
    return info.department == user.department or info.clearance_level == ClearanceLevel.PUBLIC.value


def _edit_distance_at_most(a: str, b: str, k: int) -> bool:
    if abs(len(a) - len(b)) > k:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > k:
            return False
        prev = cur
    return prev[-1] <= k


def _allowed_typos(word: str) -> int:
    if len(word) >= 8:
        return 2
    if len(word) >= 5:
        return 1
    return 0


def named_documents(text: str, catalogue: Catalogue, user: User) -> Set[str]:
    """Ids of readable documents the text names (typo-tolerant)."""
    words = _words(text)
    # Also try adjacent pairs joined, so "north star" finds "northstar".
    candidates = set(words) | {a + b for a, b in zip(words, words[1:])}
    found: Set[str] = set()
    for w in candidates:
        if len(w) < 4:
            continue
        for name, doc_ids in catalogue.names.items():
            if w == name or (_allowed_typos(name) and _edit_distance_at_most(w, name, _allowed_typos(name))):
                found |= doc_ids
    return {d for d in found if d in catalogue.docs and _can_read(user, catalogue.docs[d])}


def clears_scope(text: str) -> bool:
    return bool(_CLEAR_SCOPE_RE.search(text or ""))


def resolve_scope(
    client: QdrantClient,
    user: User,
    message: str,
    history: Sequence[ChatMessage],
    referenced_doc_ids: Iterable[str] = (),
) -> Optional[DocScope]:
    """The documents this turn should search first, or None for all of them."""
    if clears_scope(message):
        return None
    try:
        cat = get_catalogue(client)
    except Exception as exc:
        logger.warning("Document catalogue unavailable; searching all documents: %s", exc)
        return None

    def _scope(ids: Set[str], reason: str) -> DocScope:
        ordered = sorted(ids, key=lambda d: cat.docs[d].title.lower())
        return DocScope(doc_ids=ordered, titles=[cat.docs[d].title for d in ordered], reason=reason)

    now = named_documents(message, cat, user)
    if now:
        return _scope(now, "named")

    referenced = {d for d in referenced_doc_ids if d in cat.docs and _can_read(user, cat.docs[d])}
    if referenced:
        return _scope(referenced, "referenced_answer")

    earlier_users = [m for m in history if m.role == ChatRole.USER][-STICKY_USER_TURNS:]
    for m in reversed(earlier_users):
        if clears_scope(m.content):
            return None
        ids = named_documents(m.content, cat, user)
        if ids:
            return _scope(ids, "earlier_turn")
    return None


def scope_filter(base: models.Filter, scope: Optional[DocScope]) -> models.Filter:
    """The RBAC filter, narrowed to the scope's documents."""
    if not scope or not scope.doc_ids:
        return base
    return models.Filter(must=[
        base,
        models.FieldCondition(key="document_id", match=models.MatchAny(any=list(scope.doc_ids))),
    ])
