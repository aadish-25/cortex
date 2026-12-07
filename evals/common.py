"""Shared helpers for provenance, user/document resolution, and gold anchor matching across evals."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple

EVALS_DIR = Path(__file__).resolve().parent


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_corpus_map(collection_name: str) -> Dict[str, Any]:
    path = EVALS_DIR / f"corpus_map_{collection_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python evals/load_corpus.py --collection {collection_name}` first.")
    return json.loads(path.read_text(encoding="utf-8"))


async def load_eval_users() -> Dict[str, Any]:
    from sqlmodel import select
    from backend.db.database import async_session
    from backend.models.user import User

    async with async_session() as session:
        rows = (await session.execute(select(User))).scalars().all()
        return {u.username: u for u in rows}


def build_uuid_to_doc_id(corpus_map: Dict[str, Any]) -> Dict[str, str]:
    """Maps SQL/Qdrant Document UUID string -> canonical eval doc_id (e.g., 'ENG-CON-01')."""
    out: Dict[str, str] = {}
    for eval_doc_id, info in corpus_map.get("docs", {}).items():
        out[str(info["db_uuid"])] = eval_doc_id
    return out


def chunk_doc_id(chunk_or_payload: Any, uuid_to_eval_doc: Dict[str, str]) -> Optional[str]:
    """Extracts eval doc_id from a ScoredChunk, Qdrant ScoredPoint, or payload dict."""
    if isinstance(chunk_or_payload, dict):
        payload = chunk_or_payload
    elif hasattr(chunk_or_payload, "payload") and isinstance(chunk_or_payload.payload, dict):
        payload = chunk_or_payload.payload
    else:
        payload = {}

    doc_uuid = str(payload.get("document_id") or payload.get("doc_id") or "").strip()
    if doc_uuid in uuid_to_eval_doc:
        return uuid_to_eval_doc[doc_uuid]
    return doc_uuid or None


def chunk_text(chunk_or_payload: Any) -> str:
    if isinstance(chunk_or_payload, dict):
        return str(chunk_or_payload.get("text") or chunk_or_payload.get("stamped_content") or "")
    text = getattr(chunk_or_payload, "text", None)
    if text:
        return str(text)
    payload = getattr(chunk_or_payload, "payload", None) or {}
    return str(payload.get("text") or payload.get("stamped_content") or "")


def chunk_matches_gold(
    chunk_or_payload: Any,
    gold_doc_id: str,
    anchor: str,
    uuid_to_eval_doc: Dict[str, str],
) -> bool:
    """Strict gold-evidence check: exact gold_doc_id match AND normalized anchor substring match."""
    if chunk_doc_id(chunk_or_payload, uuid_to_eval_doc) != gold_doc_id:
        return False
    return normalize_ws(anchor) in normalize_ws(chunk_text(chunk_or_payload))


def is_authorized_payload(user: Any, payload: Dict[str, Any], clearance_ranks: Optional[Dict[str, int]] = None) -> bool:
    ranks = clearance_ranks or {"Public": 1, "Internal": 2, "Confidential": 3}
    role_val = getattr(user.role, "value", str(user.role))
    if role_val == "Admin":
        return True
    u_clr = getattr(user.clearance_level, "value", str(user.clearance_level))
    d_clr = str(payload.get("clearance_level") or "Confidential")
    d_dept = str(payload.get("department") or "")
    return ranks.get(d_clr, 99) <= ranks.get(u_clr, 0) and (d_dept == user.department or d_clr == "Public")


def get_git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "--short=7", "HEAD"], text=True).strip()
    except Exception:
        return "unknown0"


def get_active_reranker_id_safe() -> str:
    try:
        from backend.services.retrieval.reranker_service import get_active_reranker_model, get_reranker
        get_reranker()
        return get_active_reranker_model()
    except Exception:
        try:
            from backend.core.config import settings
            from backend.services.retrieval.reranker_service import get_reranker
            get_reranker()
            return f"{settings.RERANKER_MODEL} (baseline_fallback_to_MiniLM)"
        except Exception:
            return "Xenova/ms-marco-MiniLM-L-6-v2"


def build_provenance(
    repo_root: Path,
    git_ref: str,
    collection_name: str,
    llm_models_used: Optional[List[str]] = None,
    reranker_model_used: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "git_commit": get_git_commit(repo_root),
        "git_ref": git_ref,
        "reranker_model_used": reranker_model_used or get_active_reranker_id_safe(),
        "llm_models_used": llm_models_used or [],
        "qdrant_collection": collection_name,
        "db_schema": "cortex_eval",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
