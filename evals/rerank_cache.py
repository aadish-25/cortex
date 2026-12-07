"""
Deterministic SQLite cache for Cross-Encoder rerank passage scores during accuracy/ablation runs.
Keys strictly by `(active_reranker_model, query, sha256(passage))` so scores are bit-for-bit
identical to live ONNX inference. NEVER install this in latency benchmarks.
"""

import hashlib
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List

RERANK_CACHE_PATH = Path(__file__).resolve().parent / "cache" / "rerank_cache.sqlite"


def _init_db() -> sqlite3.Connection:
    RERANK_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(RERANK_CACHE_PATH))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS rerank_scores (
            cache_key TEXT PRIMARY KEY,
            model_id TEXT NOT NULL,
            score REAL NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _key(model_id: str, query: str, passage: str) -> str:
    h_q = hashlib.sha256(query.encode("utf-8")).hexdigest()
    h_p = hashlib.sha256(passage.encode("utf-8")).hexdigest()
    return f"{model_id}::{h_q}::{h_p}"


def install_cached_reranker() -> Dict[str, int]:
    """Monkeypatches `rerank_chunks` across retrieval modules for deterministic accuracy runs."""
    import backend.services.retrieval.crag_service as crag_mod
    import backend.services.retrieval.reranker_service as rr_mod
    import backend.services.retrieval.retrieval_service as ret_mod

    orig_rerank = rr_mod.rerank_chunks
    stats = {"hits": 0, "misses": 0}

    # Resolve actual loaded FastEmbed model (e.g. MiniLM fallback on baseline when primary isn't cached)
    if getattr(rr_mod, "_reranker_instance", None) is None:
        primary_m = rr_mod.settings.RERANKER_MODEL
        loaded_m = primary_m
        try:
            rr_mod._reranker_instance = rr_mod.TextCrossEncoder(
                model_name=primary_m,
                local_files_only=True,
                threads=4,
            )
        except Exception:
            loaded_m = "Xenova/ms-marco-MiniLM-L-6-v2"
            rr_mod._reranker_instance = rr_mod.TextCrossEncoder(
                model_name=loaded_m,
                local_files_only=True,
                threads=4,
            )
        if hasattr(rr_mod, "_active_reranker_model"):
            rr_mod._active_reranker_model = loaded_m

    def cached_rerank_chunks(
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ):
        if not candidates:
            return []

        enc = rr_mod.get_reranker()
        get_act = getattr(rr_mod, "get_active_reranker_model", None)
        model_id = get_act() if callable(get_act) else (getattr(enc, "model_name", None) or "Xenova/ms-marco-MiniLM-L-6-v2")

        keys = []
        passages = []
        for c in candidates:
            p = c.get("stamped_content") or c.get("text", "")
            passages.append(p)
            keys.append(_key(model_id, query, p))

        conn = _init_db()
        cached_map: Dict[str, float] = {}
        try:
            placeholders = ",".join("?" for _ in set(keys))
            if placeholders:
                rows = conn.execute(
                    f"SELECT cache_key, score FROM rerank_scores WHERE cache_key IN ({placeholders})",
                    tuple(set(keys)),
                ).fetchall()
                cached_map = {k: float(s) for k, s in rows}
        finally:
            conn.close()

        missing_pairs = [(idx, cand, keys[idx]) for idx, cand in enumerate(candidates) if keys[idx] not in cached_map]
        stats["hits"] += len(candidates) - len(missing_pairs)
        stats["misses"] += len(missing_pairs)

        if missing_pairs:
            # Evaluate missing passages via underlying FastEmbed TextCrossEncoder + _sigmoid identically
            missing_passages = [passages[idx] for idx, _, _ in missing_pairs]
            raw_logits = list(enc.rerank(query, missing_passages))
            to_insert = []
            now_t = time.time()
            for (idx, _, ck), logit in zip(missing_pairs, raw_logits):
                sc = float(rr_mod._sigmoid(float(logit)))
                cached_map[ck] = sc
                to_insert.append((ck, model_id, sc, now_t))
            conn = _init_db()
            try:
                conn.executemany(
                    "INSERT OR REPLACE INTO rerank_scores (cache_key, model_id, score, created_at) VALUES (?, ?, ?, ?)",
                    to_insert,
                )
                conn.commit()
            finally:
                conn.close()

        scored_list = []
        for c, ck in zip(candidates, keys):
            scored_list.append(
                rr_mod.ScoredChunk(
                    chunk_id=str(c.get("id", "")),
                    text=c.get("text", ""),
                    citation=c.get("citation", ""),
                    section=c.get("section", ""),
                    department=c.get("department", ""),
                    clearance_level=c.get("clearance_level", ""),
                    score=cached_map[ck],
                    payload=c,
                )
            )
        scored_list.sort(key=lambda x: x.score, reverse=True)
        return scored_list[:top_k]

    rr_mod.rerank_chunks = cached_rerank_chunks  # type: ignore[assignment]
    ret_mod.rerank_chunks = cached_rerank_chunks  # type: ignore[assignment]
    crag_mod.rerank_chunks = cached_rerank_chunks  # type: ignore[assignment]
    return stats
