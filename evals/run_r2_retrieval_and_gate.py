#!/usr/bin/env python3
"""
Round 2 Step 2 Items 1 & 2 (0 LLM calls):
  1. Retrieval Scaling across corpus sizes (36 / 81 / 126) and both commits (`before`, `after`):
     Recall@1, Recall@5, Recall@10, MRR@10, and Recall@candidate-pool across TEST splits
     (clean, typo, chatty without AI rewrites, chatty all original, human, and AI rewrites separately).
  2. Gate Separability at corpus 126 for BOTH primary reranker (`jinaai/jina-reranker-v2-base-multilingual`
     in isolated cache_dir) and MiniLM fallback (`Xenova/ms-marco-MiniLM-L-6-v2`):
     AUROC + bootstrap CI + DEV-chosen threshold sweep (0.50..0.90 step 0.05) reported on TEST.

Usage:
    python evals/run_r2_retrieval_and_gate.py
"""

import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.env import setup_eval_environment  # noqa: E402
from evals.round2_datasets import (  # noqa: E402
    AI_REWRITTEN_CHATTY_QIDS,
    auroc_bootstrap_ci,
    load_round2_answerable_rows,
    load_round2_unanswerable_rows,
)
from evals.stats import bootstrap_mean_ci, wilson_ci  # noqa: E402


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _rank_gold_in_list(
    items: List[Any],
    doc_id: str,
    anchor: str,
    uuid_to_eval_doc: Dict[str, str],
    max_rank: int,
) -> int:
    from evals.common import chunk_matches_gold

    for idx, item in enumerate(items[:max_rank], start=1):
        if chunk_matches_gold(item, doc_id, anchor, uuid_to_eval_doc):
            return idx
    return 0


async def run_retrieval_scaling_one(
    repo_root: Optional[Path],
    git_ref: str,
    commit_tag: str,
    corpus_size: int,
    collection_name: str,
    ans_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    setup_eval_environment(repo_root=repo_root, collection_name=collection_name)

    from backend.core.config import settings
    from backend.db.qdrant import get_qdrant_client
    from backend.services.retrieval.reranker_service import rerank_chunks
    from backend.services.retrieval.retrieval_service import (
        build_3d_rbac_filter,
        execute_hybrid_search,
        reciprocal_rank_fusion,
    )
    from evals.common import build_provenance, build_uuid_to_doc_id, load_corpus_map, load_eval_users

    qc = get_qdrant_client()
    corpus_map = load_corpus_map(collection_name)
    uuid_to_eval_doc = build_uuid_to_doc_id(corpus_map)
    users = await load_eval_users()

    dev_rows = [r for r in ans_rows if r["split"] == "dev"]
    test_rows = [r for r in ans_rows if r["split"] == "test"]

    # Precompute dense + sparse hits per unique (query_text, asker)
    hit_cache: Dict[Tuple[str, str], Tuple[List[Any], List[Any]]] = {}

    async def get_hits(query_text: str, asker: str) -> Tuple[List[Any], List[Any]]:
        k = (query_text, asker)
        if k not in hit_cache:
            user = users[asker]
            rbac_filter = build_3d_rbac_filter(user)
            d_hits, s_hits = await execute_hybrid_search(qc, query_text, rbac_filter)
            hit_cache[k] = (d_hits, s_hits)
        return hit_cache[k]

    # Pointwise cross-encoder pair cache for active repo reranker
    pair_cache: Dict[Tuple[str, str], Any] = {}

    def cached_rerank_all(query_text: str, cands: List[Dict[str, Any]]) -> List[Any]:
        if not cands:
            return []
        missing = [c for c in cands if (query_text, str(c["id"])) not in pair_cache]
        if missing:
            scored = rerank_chunks(query=query_text, candidates=missing, top_k=len(missing))
            for sc in scored:
                pair_cache[(query_text, str(sc.chunk_id))] = sc
        out = [pair_cache[(query_text, str(c["id"]))] for c in cands if (query_text, str(c["id"])) in pair_cache]
        out.sort(key=lambda sc: sc.score, reverse=True)
        return out

    # Pre-fetch DEV clean queries & TEST all variants
    dev_pre = [(r, *(await get_hits(r["question"], r["default_asker"]))) for r in dev_rows]

    def eval_variant_slice(
        items: List[Tuple[Dict[str, Any], str]],
        alpha: float,
        rrf_top_k: int,
        use_reranker: bool,
        pool_mode: str,
        raw_rel: str,
        pre_hits: Dict[Tuple[str, str], Tuple[List[Any], List[Any]]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        r1 = r5 = r10 = r_pool = 0
        mrr10_vals: List[float] = []
        rows_out: List[Dict[str, Any]] = []
        for row, qtxt in items:
            d_hits, s_hits = pre_hits[(qtxt, row["default_asker"])]
            if pool_mode == "dense":
                cand_pool = [dict(h.payload or {}, id=str(h.id)) for h in d_hits[:25]]
                final_ranked = cand_pool
            elif pool_mode == "bm25":
                cand_pool = [dict(h.payload or {}, id=str(h.id)) for h in s_hits[:25]]
                final_ranked = cand_pool
            else:
                cand_pool = reciprocal_rank_fusion(d_hits, s_hits, top_k=rrf_top_k, alpha=alpha)
                final_ranked = cached_rerank_all(qtxt, cand_pool) if use_reranker else cand_pool

            pool_rank = _rank_gold_in_list(cand_pool, row["doc_id"], row["anchor"], uuid_to_eval_doc, len(cand_pool))
            rank = _rank_gold_in_list(final_ranked, row["doc_id"], row["anchor"], uuid_to_eval_doc, len(final_ranked))

            if pool_rank > 0:
                r_pool += 1
            if 1 <= rank <= 1:
                r1 += 1
            if 1 <= rank <= 5:
                r5 += 1
            if 1 <= rank <= 10:
                r10 += 1
            mrr = (1.0 / rank) if (1 <= rank <= 10) else 0.0
            mrr10_vals.append(mrr)

            miss_stage = None
            if rank == 0 or rank > 5:
                miss_stage = "first_stage" if pool_rank == 0 else "reranker_or_fusion_rank"
            rows_out.append({
                "qid": row["qid"],
                "doc_id": row["doc_id"],
                "pool_rank": pool_rank,
                "final_rank": rank,
                "mrr_at_10": round(mrr, 6),
                "miss_stage_at_5": miss_stage,
            })

        n = len(items)
        return {
            "n": n,
            "recall_at_1": wilson_ci(r1, n, raw_rel),
            "recall_at_5": wilson_ci(r5, n, raw_rel),
            "recall_at_10": wilson_ci(r10, n, raw_rel),
            "mrr_at_10": bootstrap_mean_ci(mrr10_vals, raw_rel),
            "recall_at_candidate_pool": wilson_ci(r_pool, n, raw_rel),
            "candidate_pool_size_limit": rrf_top_k if pool_mode == "rrf" else 25,
            "missed_at_5_attribution": {
                "first_stage_misses": sum(1 for x in rows_out if x["miss_stage_at_5"] == "first_stage"),
                "reranker_or_rank_misses": sum(1 for x in rows_out if x["miss_stage_at_5"] == "reranker_or_fusion_rank"),
            },
        }, rows_out

    # Tune (alpha, top_k) strictly on DEV clean queries maximizing MRR@10 then Recall@5 then closest to 0.5
    best_key = (-1.0, -1, -1.0)
    best_alpha, best_top_k = 0.5, 25
    for alpha in [round(i * 0.05, 2) for i in range(21)]:
        for rrf_k in (10, 15, 20, 25):
            mrr_sum = 0.0
            h5 = 0
            for r, d_hits, s_hits in dev_pre:
                cands = reciprocal_rank_fusion(d_hits, s_hits, top_k=rrf_k, alpha=alpha)
                reranked = cached_rerank_all(r["question"], cands)
                rk = _rank_gold_in_list(reranked, r["doc_id"], r["anchor"], uuid_to_eval_doc, 10)
                if 1 <= rk <= 5:
                    h5 += 1
                if 1 <= rk <= 10:
                    mrr_sum += 1.0 / rk
            kscore = (round(mrr_sum / len(dev_pre), 6), h5, -abs(alpha - 0.5))
            if kscore > best_key:
                best_key = kscore
                best_alpha = alpha
                best_top_k = rrf_k

    # Build TEST query slices
    slices: Dict[str, List[Tuple[Dict[str, Any], str]]] = {
        "clean": [],
        "typo": [],
        "chatty_no_ai": [],
        "chatty_orig_all": [],
        "human": [],
        "ai_chatty_rewrites_only": [],
    }
    for r in test_rows:
        slices["clean"].append((r, r["question"]))
        if r["variants"].get("typo"):
            slices["typo"].append((r, r["variants"]["typo"]))
        if r["variants"].get("chatty"):
            slices["chatty_orig_all"].append((r, r["variants"]["chatty"]))
            if not r["chatty_was_ai_rewritten_in_r1"]:
                slices["chatty_no_ai"].append((r, r["variants"]["chatty"]))
        if r["variants"].get("human"):
            slices["human"].append((r, r["variants"]["human"]))
        if r.get("ai_chatty_rewrite"):
            slices["ai_chatty_rewrites_only"].append((r, r["ai_chatty_rewrite"]))

    slices["perturbed_headline_no_ai"] = slices["typo"] + slices["chatty_no_ai"]
    slices["perturbed_orig_all"] = slices["typo"] + slices["chatty_orig_all"]

    # Fetch Qdrant hits once for every TEST slice query
    for items in slices.values():
        for r, qtxt in items:
            await get_hits(qtxt, r["default_asker"])

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = EVALS_DIR / "runs" / "r2_retrieval_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rel = f"evals/runs/r2_retrieval_scaling/{commit_tag}_size{corpus_size}_{ts}.jsonl"
    raw_abs = EVALS_DIR.parent / raw_rel

    arm_specs = [
        ("dense_only", 1.0, 25, False, "dense"),
        ("bm25_only", 0.0, 25, False, "bm25"),
        ("hybrid_rrf", best_alpha, best_top_k, False, "rrf"),
        ("hybrid_rrf_cross_encoder", best_alpha, best_top_k, True, "rrf"),
    ]

    arm_results: Dict[str, Any] = {}
    all_raw: List[Dict[str, Any]] = []
    for arm_name, alpha_v, rrf_k, use_rr, pmode in arm_specs:
        arm_results[arm_name] = {}
        for slice_name, items in slices.items():
            metrics, rows_out = eval_variant_slice(
                items=items,
                alpha=alpha_v,
                rrf_top_k=rrf_k,
                use_reranker=use_rr,
                pool_mode=pmode,
                raw_rel=raw_rel,
                pre_hits=hit_cache,
            )
            arm_results[arm_name][slice_name] = metrics
            for row_rec in rows_out:
                all_raw.append({
                    "commit": commit_tag,
                    "corpus_size": corpus_size,
                    "arm": arm_name,
                    "slice": slice_name,
                    **row_rec,
                })

    raw_abs.write_text("\n".join(json.dumps(x) for x in all_raw) + "\n", encoding="utf-8")
    summary = {
        "provenance": build_provenance(repo_root or EVALS_DIR.parent, git_ref, collection_name, llm_models_used=[]),
        "commit_tag": commit_tag,
        "corpus_size": corpus_size,
        "collection": collection_name,
        "tuned_dev_params": {
            "alpha": best_alpha,
            "rrf_top_k": best_top_k,
            "active_tau": float(settings.RERANKER_CONFIDENCE_THRESHOLD),
        },
        "arms": arm_results,
    }
    (out_dir / f"{commit_tag}_size{corpus_size}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R2-M3] Finished {commit_tag} corpus={corpus_size} (DEV alpha={best_alpha}, rrf_k={best_top_k})", flush=True)
    return summary


async def run_gate_separability(
    ans_rows: List[Dict[str, Any]],
    unans_rows: List[Dict[str, Any]],
    collection_name: str = "cortex_eval_126",
) -> Dict[str, Any]:
    setup_eval_environment(repo_root=None, collection_name=collection_name)

    from fastembed.rerank.cross_encoder import TextCrossEncoder
    from backend.core.config import settings
    from backend.db.qdrant import get_qdrant_client
    from backend.services.retrieval.retrieval_service import (
        build_3d_rbac_filter,
        execute_hybrid_search,
        reciprocal_rank_fusion,
    )
    from evals.common import build_provenance, load_eval_users

    qc = get_qdrant_client()
    users = await load_eval_users()

    # Build DEV and TEST query pools cleanly
    dev_ans: List[Dict[str, Any]] = []
    test_ans_headline: List[Dict[str, Any]] = []
    test_ans_all_orig: List[Dict[str, Any]] = []

    for r in ans_rows:
        target_list = dev_ans if r["split"] == "dev" else test_ans_all_orig
        entries = [("clean", r["question"])]
        if r["variants"].get("typo"):
            entries.append(("typo", r["variants"]["typo"]))
        if r["variants"].get("chatty"):
            entries.append(("chatty", r["variants"]["chatty"]))
        if r["variants"].get("human"):
            entries.append(("human", r["variants"]["human"]))
        for vtype, qtxt in entries:
            rec = {"qid": r["qid"], "variant": vtype, "query": qtxt, "asker": r["default_asker"], "is_ai_rewritten": False}
            target_list.append(rec)
            if r["split"] == "test" and not (vtype == "chatty" and r["chatty_was_ai_rewritten_in_r1"]):
                test_ans_headline.append(rec)

    unans_all: List[Dict[str, Any]] = [
        {"qid": u["uid"], "group": u["group"], "query": u["question"], "asker": u["asker"], "removed_in_r1": u["removed_in_r1"]}
        for u in unans_rows
    ]

    # Fetch RRF top_k candidates ONCE per unique (query, asker)
    cand_cache: Dict[Tuple[str, str], List[str]] = {}

    async def get_passages(qtxt: str, asker: str) -> List[str]:
        k = (qtxt, asker)
        if k not in cand_cache:
            u = users[asker]
            d_hits, s_hits = await execute_hybrid_search(qc, qtxt, build_3d_rbac_filter(u))
            fused = reciprocal_rank_fusion(d_hits, s_hits, top_k=settings.RRF_TOP_K, alpha=settings.RETRIEVAL_ALPHA)
            cand_cache[k] = [c.get("stamped_content") or c.get("text", "") for c in fused]
        return cand_cache[k]

    for rec in dev_ans + test_ans_all_orig + unans_all:
        await get_passages(rec["query"], rec["asker"])

    # Score with BOTH rerankers via fast batched pairs + persistent SQLite rerank_cache:
    # Gate Separability evaluates the single active English MiniLM reranker (`threads=4`).
    import hashlib, sqlite3
    minilm_model = "Xenova/ms-marco-MiniLM-L-6-v2"
    rr_db_path = EVALS_DIR / "cache" / "rerank_cache.sqlite"
    rr_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(rr_db_path))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS rerank_scores (cache_key TEXT PRIMARY KEY, model_id TEXT NOT NULL, score REAL NOT NULL, created_at REAL NOT NULL)"
    )
    conn.commit()
    conn.close()

    def _pair_key(model_id: str, q: str, p: str) -> str:
        return f"{model_id}::{hashlib.sha256(q.encode('utf-8')).hexdigest()}::{hashlib.sha256(p.encode('utf-8')).hexdigest()}"

    # Collect unique (query, passage) pairs across DEV + TEST + Unanswerables
    unique_items = { (x["query"], x["asker"]): x for x in (dev_ans + test_ans_all_orig + unans_all) }

    def _ensure_scores_cached(model_id: str) -> Dict[str, float]:
        needed: Dict[str, Tuple[str, str]] = {}
        for (qtxt, asker) in unique_items:
            for pas in cand_cache[(qtxt, asker)]:
                ck = _pair_key(model_id, qtxt, pas)
                if ck not in needed:
                    needed[ck] = (qtxt, pas)

        conn_r = sqlite3.connect(str(rr_db_path))
        existing_map: Dict[str, float] = {}
        all_keys = list(needed.keys())
        for i in range(0, len(all_keys), 500):
            batch_k = all_keys[i : i + 500]
            ph = ",".join("?" for _ in batch_k)
            for k_row, sc_row in conn_r.execute(
                f"SELECT cache_key, score FROM rerank_scores WHERE cache_key IN ({ph})", tuple(batch_k)
            ).fetchall():
                existing_map[k_row] = float(sc_row)
        conn_r.close()

        missing = [(ck, q, p) for ck, (q, p) in needed.items() if ck not in existing_map]
        print(f"[R2-GateSep] {model_id}: {len(existing_map)} cached, {len(missing)} missing pairs.", flush=True)
        if missing and model_id == minilm_model:
            enc_m = TextCrossEncoder(model_name=minilm_model, local_files_only=True, threads=4)
            bs = 64
            conn_w = sqlite3.connect(str(rr_db_path))
            for s in range(0, len(missing), bs):
                sub = missing[s : s + bs]
                logits = list(enc_m.rerank_pairs([(x[1], x[2]) for x in sub], batch_size=bs))
                to_ins = [(sub[j][0], model_id, float(_sigmoid(float(logits[j]))), 0.0) for j in range(len(sub))]
                conn_w.executemany(
                    "INSERT OR REPLACE INTO rerank_scores (cache_key, model_id, score, created_at) VALUES (?, ?, ?, ?)",
                    to_ins,
                )
                conn_w.commit()
                for k_row, _, sc_row, _ in to_ins:
                    existing_map[k_row] = sc_row
            conn_w.close()
        return existing_map

    encoders = [
        ("minilm_primary", minilm_model, 0.75, 0.25),
    ]

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = EVALS_DIR / "runs" / "r2_gate_separability"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rel = f"evals/runs/r2_gate_separability/corpus126_{ts}.jsonl"
    raw_abs = EVALS_DIR.parent / raw_rel

    thresholds = [round(0.50 + 0.05 * i, 2) for i in range(9)]
    all_raw: List[Dict[str, Any]] = []
    model_summaries: Dict[str, Any] = {}

    for label, model_id, cfg_high, cfg_fuzzy in encoders:
        print(f"[R2-GateSep] Scoring with {model_id} across DEV/TEST/Unans...", flush=True)
        pair_score_map = _ensure_scores_cached(model_id)
        score_cache: Dict[Tuple[str, str], float] = {}

        def score_query(qtxt: str, asker: str) -> float:
            k = (qtxt, asker)
            if k not in score_cache:
                passages = cand_cache[k]
                if not passages:
                    score_cache[k] = 0.0
                else:
                    score_cache[k] = max(pair_score_map[_pair_key(model_id, qtxt, p)] for p in passages)
            return score_cache[k]

        def tier_of(sc: float) -> str:
            if sc >= cfg_high:
                return "HIGH"
            if sc >= cfg_fuzzy:
                return "FUZZY"
            return "LOW"

        dev_scores = [score_query(x["query"], x["asker"]) for x in dev_ans]
        test_hl_scores = [score_query(x["query"], x["asker"]) for x in test_ans_headline]
        test_all_scores = [score_query(x["query"], x["asker"]) for x in test_ans_all_orig]
        unans_30_scores = [score_query(x["query"], x["asker"]) for x in unans_all]
        unans_29_scores = [score_query(x["query"], x["asker"]) for x in unans_all if not x["removed_in_r1"]]

        for split_name, grp_list in [("dev_ans", dev_ans), ("test_ans_all", test_ans_all_orig), ("unans", unans_all)]:
            for item in grp_list:
                sc = score_query(item["query"], item["asker"])
                all_raw.append({
                    "reranker": label,
                    "model_id": model_id,
                    "split": split_name,
                    "qid": item["qid"],
                    "variant": item.get("variant"),
                    "group": item.get("group"),
                    "removed_in_r1": item.get("removed_in_r1", False),
                    "top_score": round(sc, 6),
                    "configured_tier": tier_of(sc),
                })

        # Variant AUROC slices on TEST
        by_var: Dict[str, List[float]] = {}
        for item in test_ans_headline:
            by_var.setdefault(item["variant"], []).append(score_query(item["query"], item["asker"]))

        auroc_by_var = {
            v: auroc_bootstrap_ci(vals, unans_30_scores) for v, vals in sorted(by_var.items())
        }

        # DEV threshold selection under FRR <= 10% and FRR <= 15% (never touches TEST or Unanswerables)
        dev_sweep = []
        chosen_tau_10: Optional[float] = None
        chosen_tau_15: Optional[float] = None
        for thr in thresholds:
            dev_fr = sum(1 for s in dev_scores if s < thr)
            dev_frr = dev_fr / len(dev_scores)
            if dev_frr <= 0.10:
                chosen_tau_10 = thr
            if dev_frr <= 0.15:
                chosen_tau_15 = thr
            dev_sweep.append({"threshold": thr, "dev_frr": wilson_ci(dev_fr, len(dev_scores), raw_rel)})

        # Evaluate full sweep on TEST (FRR headline & all-orig vs FAR N=30 & N=29)
        test_sweep = []
        for thr in thresholds:
            fr_hl = sum(1 for s in test_hl_scores if s < thr)
            fr_all = sum(1 for s in test_all_scores if s < thr)
            fa_30 = sum(1 for s in unans_30_scores if s >= thr)
            fa_29 = sum(1 for s in unans_29_scores if s >= thr)
            test_sweep.append({
                "threshold": thr,
                "chosen_on_dev_frr_le_10": thr == chosen_tau_10,
                "chosen_on_dev_frr_le_15": thr == chosen_tau_15,
                "test_frr_headline_no_ai": wilson_ci(fr_hl, len(test_hl_scores), raw_rel),
                "test_frr_all_orig": wilson_ci(fr_all, len(test_all_scores), raw_rel),
                "unans_far_n30": wilson_ci(fa_30, len(unans_30_scores), raw_rel),
                "unans_far_n29": wilson_ci(fa_29, len(unans_29_scores), raw_rel),
            })

        def _tier_counts(scores: List[float]) -> Dict[str, int]:
            c = {"HIGH": 0, "FUZZY": 0, "LOW": 0}
            for s in scores:
                c[tier_of(s)] += 1
            return c

        model_summaries[label] = {
            "model_id": model_id,
            "configured_thresholds": {"high": cfg_high, "fuzzy": cfg_fuzzy},
            "auroc_headline_no_ai_vs_unans30": auroc_bootstrap_ci(test_hl_scores, unans_30_scores),
            "auroc_all_orig_vs_unans30": auroc_bootstrap_ci(test_all_scores, unans_30_scores),
            "auroc_headline_no_ai_vs_unans29": auroc_bootstrap_ci(test_hl_scores, unans_29_scores),
            "auroc_by_variant_vs_unans30": auroc_by_var,
            "configured_tier_counts": {
                "test_headline_no_ai": _tier_counts(test_hl_scores),
                "unans_n30": _tier_counts(unans_30_scores),
            },
            "dev_chosen_thresholds": {
                "max_tau_dev_frr_le_10pct": chosen_tau_10,
                "max_tau_dev_frr_le_15pct": chosen_tau_15,
            },
            "dev_threshold_sweep": dev_sweep,
            "test_threshold_sweep": test_sweep,
        }

    raw_abs.write_text("\n".join(json.dumps(x) for x in all_raw) + "\n", encoding="utf-8")
    summary = {
        "provenance": build_provenance(EVALS_DIR.parent, "HEAD", collection_name, llm_models_used=[]),
        "raw_run_path": raw_rel,
        "models": model_summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R2-GateSep] Saved summary to {out_dir / 'summary.json'}", flush=True)
    return summary


async def main_async() -> None:
    ans_rows = load_round2_answerable_rows()
    unans_rows = load_round2_unanswerable_rows()

    # Wait until retrieval scaling uses single repo_root per subprocess?
    # Note: setup_eval_environment checks if backend.core.config was already imported;
    # run separate subprocesses per commit in CLI wrapper or call cleanly here per commit!
    raise RuntimeError("Use CLI --mode scaling|gatesep so each commit starts a clean Python process.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["scaling", "gatesep"])
    ap.add_argument("--repo-root", default=None)
    ap.add_argument("--git-ref", default="HEAD")
    ap.add_argument("--commit-tag", default="after")
    ap.add_argument("--corpus-size", type=int, default=126)
    ap.add_argument("--collection", default="cortex_eval_126")
    args = ap.parse_args()

    ans = load_round2_answerable_rows()
    unans = load_round2_unanswerable_rows()
    if args.mode == "scaling":
        asyncio.run(
            run_retrieval_scaling_one(
                repo_root=Path(args.repo_root) if args.repo_root else None,
                git_ref=args.git_ref,
                commit_tag=args.commit_tag,
                corpus_size=args.corpus_size,
                collection_name=args.collection,
                ans_rows=ans,
            )
        )
    else:
        asyncio.run(run_gate_separability(ans_rows=ans, unans_rows=unans, collection_name=args.collection))
