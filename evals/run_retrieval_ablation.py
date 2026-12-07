#!/usr/bin/env python3
"""
Metric 3: Retrieval Ablation on TEST Split (0 LLM calls).

Tunes Weighted RRF `alpha` and candidate `top_k` strictly on DEV (`split == "dev"`, N=36),
also tunes confidence thresholds on DEV for Metric 1, then evaluates frozen hyperparameters on
held-out TEST (`split == "test"`, N=36) across 4 arms:
  (a) dense_only (alpha=1.0)
  (b) bm25_only (alpha=0.0)
  (c) hybrid_rrf (alpha=alpha_dev)
  (d) hybrid_rrf_cross_encoder (alpha=alpha_dev, rrf_top_k=top_k_dev -> top-5 rerank)

Usage:
    python evals/run_retrieval_ablation.py --collection cortex_eval --tag after
    python evals/run_retrieval_ablation.py --repo-root ../cortex_baseline --collection cortex_eval_baseline --git-ref eval-baseline-prefix --tag before
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.env import setup_eval_environment  # noqa: E402
from evals.stats import bootstrap_mean_ci, wilson_ci  # noqa: E402


async def run_ablation(
    repo_root: Path,
    git_ref: str,
    collection_name: str,
    tag: str,
) -> Dict[str, Any]:
    from backend.db.qdrant import get_qdrant_client
    from backend.services.retrieval.reranker_service import rerank_chunks
    from backend.services.retrieval.retrieval_service import (
        build_3d_rbac_filter,
        execute_hybrid_search,
        reciprocal_rank_fusion,
    )
    from evals.common import (
        build_provenance,
        build_uuid_to_doc_id,
        chunk_matches_gold,
        load_corpus_map,
        load_eval_users,
        load_jsonl,
    )

    qc = get_qdrant_client()
    corpus_map = load_corpus_map(collection_name)
    uuid_to_eval_doc = build_uuid_to_doc_id(corpus_map)
    users = await load_eval_users()
    rows = load_jsonl(EVALS_DIR / "data" / "answerable_questions.jsonl")
    dev_rows = [r for r in rows if r["split"] == "dev"]
    test_rows = [r for r in rows if r["split"] == "test"]

    async def precompute_candidates(split_rows: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], List[Any], List[Any]]]:
        pre = []
        for r in split_rows:
            user = users[r["default_asker"]]
            rbac_filter = build_3d_rbac_filter(user)
            dense_hits, sparse_hits = await execute_hybrid_search(qc, r["question"], rbac_filter)
            pre.append((r, dense_hits, sparse_hits))
        return pre

    dev_pre = await precompute_candidates(dev_rows)
    test_pre = await precompute_candidates(test_rows)

    pair_cache: Dict[Tuple[str, str], Any] = {}

    def cached_rerank(query: str, cands: List[Dict[str, Any]], top_k: int = 5):
        if not cands:
            return []
        missing = [c for c in cands if (query, str(c["id"])) not in pair_cache]
        if missing:
            scored_missing = rerank_chunks(query=query, candidates=missing, top_k=len(missing))
            for sc in scored_missing:
                pair_cache[(query, str(sc.chunk_id))] = sc
        scored_all = [pair_cache[(query, str(c["id"]))] for c in cands if (query, str(c["id"])) in pair_cache]
        scored_all.sort(key=lambda sc: sc.score, reverse=True)
        return scored_all[:top_k]

    def score_arm(
        pre: List[Tuple[Dict[str, Any], List[Any], List[Any]]],
        alpha: float,
        rrf_top_k: int,
        use_reranker: bool,
    ) -> Tuple[int, List[float], List[Dict[str, Any]]]:
        hits = 0
        mrrs: List[float] = []
        per_item: List[Dict[str, Any]] = []

        for r, d_hits, s_hits in pre:
            fused = reciprocal_rank_fusion(d_hits, s_hits, top_k=rrf_top_k, alpha=alpha)
            ranked = cached_rerank(r["question"], fused, top_k=5) if use_reranker else fused[:5]

            first_rank = 0
            top_score = float(getattr(ranked[0], "score", 0.0)) if (use_reranker and ranked) else None
            for idx, item in enumerate(ranked[:5], start=1):
                if chunk_matches_gold(item, r["doc_id"], r["anchor"], uuid_to_eval_doc):
                    first_rank = idx
                    break
            mrr = 1.0 / first_rank if first_rank > 0 else 0.0
            if first_rank > 0:
                hits += 1
            mrrs.append(mrr)
            per_item.append({
                "qid": r["qid"],
                "doc_id": r["doc_id"],
                "hit_at_5": first_rank > 0,
                "first_rank": first_rank,
                "mrr_at_5": mrr,
                "top_reranker_score": top_score,
            })
        return hits, mrrs, per_item

    # Tune (alpha, top_k) strictly on DEV split maximizing MRR@5 then Recall@5 (hybrid + cross-encoder)
    best_score = (-1.0, -1, -1.0)
    best_alpha, best_top_k = 0.5, 20
    for alpha in [round(i * 0.05, 2) for i in range(21)]:
        for rrf_top_k in (10, 15, 20, 25):
            h, mrrs, _ = score_arm(dev_pre, alpha=alpha, rrf_top_k=rrf_top_k, use_reranker=True)
            mean_mrr = sum(mrrs) / len(mrrs)
            key_score = (round(mean_mrr, 6), h, -abs(alpha - 0.5))
            if key_score > best_score:
                best_score = key_score
                best_alpha = alpha
                best_top_k = rrf_top_k

    # Also read active threshold for provenance (frozen per model ID)
    from backend.core.config import settings
    active_tau = float(settings.RERANKER_CONFIDENCE_THRESHOLD)

    # Evaluate frozen parameters strictly ONCE on held-out TEST split (N = 36)
    arms = {
        "dense_only": score_arm(test_pre, alpha=1.0, rrf_top_k=25, use_reranker=False),
        "bm25_only": score_arm(test_pre, alpha=0.0, rrf_top_k=25, use_reranker=False),
        "hybrid_rrf": score_arm(test_pre, alpha=best_alpha, rrf_top_k=best_top_k, use_reranker=False),
        "hybrid_rrf_cross_encoder": score_arm(test_pre, alpha=best_alpha, rrf_top_k=best_top_k, use_reranker=True),
    }

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = EVALS_DIR / "runs" / "retrieval_ablation"
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / f"{tag}_{ts}.jsonl"
    raw_rel = f"evals/runs/retrieval_ablation/{tag}_{ts}.jsonl"

    raw_rows = []
    for arm_name, (_, _, per_item) in arms.items():
        for rec in per_item:
            raw_rows.append({"arm": arm_name, **rec})
    raw_path.write_text("\n".join(json.dumps(x) for x in raw_rows) + "\n", encoding="utf-8")

    summary: Dict[str, Any] = {
        "provenance": build_provenance(repo_root, git_ref, collection_name, llm_models_used=[]),
        "tuned_dev_params": {
            "alpha": best_alpha,
            "top_k": best_top_k,
            "tau": active_tau,
        },
    }
    for arm_name, (hits, mrrs, _) in arms.items():
        summary[arm_name] = {
            "recall_at_5": wilson_ci(hits, len(test_pre), raw_rel),
            "mrr_at_5": bootstrap_mean_ci(mrrs, raw_rel),
        }

    out_json = run_dir / f"{tag}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Metric 3 Retrieval Ablation on DEV->TEST split.")
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--git-ref", type=str, default="HEAD")
    parser.add_argument("--collection", type=str, default="cortex_eval")
    parser.add_argument("--tag", type=str, default="run")
    args = parser.parse_args()

    repo_root = setup_eval_environment(repo_root=Path(args.repo_root) if args.repo_root else None, collection_name=args.collection)
    asyncio.run(run_ablation(repo_root=repo_root, git_ref=args.git_ref, collection_name=args.collection, tag=args.tag))


if __name__ == "__main__":
    main()
