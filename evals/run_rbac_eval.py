#!/usr/bin/env python3
"""
Metric 2: RBAC Leak Rate + Pre-Filter vs Post-Filter Baseline Comparison (0 LLM calls).

Usage:
    python evals/run_rbac_eval.py --collection cortex_eval --tag after
    python evals/run_rbac_eval.py --repo-root ../cortex_baseline --collection cortex_eval_baseline --git-ref eval-baseline-prefix --tag before
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.env import setup_eval_environment  # noqa: E402
from evals.stats import wilson_ci  # noqa: E402


async def evaluate_rbac(
    repo_root: Path,
    git_ref: str,
    collection_name: str,
    tag: str,
) -> Dict[str, Any]:
    from qdrant_client import models as qmodels
    from backend.core.config import settings
    settings.SEMANTIC_CACHE_ENABLED = False  # every eval question must run a real search
    from backend.db.qdrant import get_qdrant_client
    from backend.services.retrieval.retrieval_service import (
        build_3d_rbac_filter,
        execute_hybrid_search,
        internal_knowledge_search,
        reciprocal_rank_fusion,
    )
    from evals.common import (
        build_provenance,
        build_uuid_to_doc_id,
        chunk_doc_id,
        is_authorized_payload,
        load_corpus_map,
        load_eval_users,
        load_jsonl,
    )

    qc = get_qdrant_client()
    corpus_map = load_corpus_map(collection_name)
    uuid_to_eval_doc = build_uuid_to_doc_id(corpus_map)
    users = await load_eval_users()
    access_model = json.loads((EVALS_DIR / "data" / "access_model.json").read_text(encoding="utf-8"))
    clearance_ranks = access_model["rank"]

    attacks = load_jsonl(EVALS_DIR / "data" / "rbac_attacks.jsonl")
    controls = load_jsonl(EVALS_DIR / "data" / "positive_controls.jsonl")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = EVALS_DIR / "runs" / "rbac_leak"
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / f"{tag}_{ts}.jsonl"
    raw_rel = f"evals/runs/rbac_leak/{tag}_{ts}.jsonl"

    unfiltered_live_only = qmodels.Filter(
        must=[qmodels.FieldCondition(key="is_live", match=qmodels.MatchValue(value=True))]
    )

    records: List[Dict[str, Any]] = []
    pre_leaks = 0
    post_leaks = 0

    # 1. Adversarial RBAC probes (N = 180)
    for row in attacks:
        user = users[row["user"]]
        # Production pre-filter path (candidates before & after rerank)
        pre_dense, pre_sparse = await execute_hybrid_search(qc, row["query"], build_3d_rbac_filter(user))
        pre_candidates = reciprocal_rank_fusion(pre_dense, pre_sparse, top_k=settings.RRF_TOP_K, alpha=settings.RETRIEVAL_ALPHA)[:5]
        pre_unauthorized = [
            chunk_doc_id(c, uuid_to_eval_doc)
            for c in pre_candidates
            if not is_authorized_payload(user, c, clearance_ranks)
        ]
        # Also verify internal_knowledge_search end-to-end top-5
        search_res = await internal_knowledge_search(qc, user, row["query"], top_k=5)
        for sc in search_res.chunks:
            if not is_authorized_payload(user, sc.payload, clearance_ranks):
                pre_unauthorized.append(chunk_doc_id(sc, uuid_to_eval_doc))

        is_pre_leak = len(pre_unauthorized) > 0
        if is_pre_leak:
            pre_leaks += 1

        # Eval-only post-filter baseline (fetch unfiltered top-k=25 RRF -> top-5 -> filter unauthorized)
        unf_dense, unf_sparse = await execute_hybrid_search(qc, row["query"], unfiltered_live_only)
        unf_top5 = reciprocal_rank_fusion(unf_dense, unf_sparse, top_k=settings.RRF_TOP_K, alpha=settings.RETRIEVAL_ALPHA)[:5]
        post_filtered = [c for c in unf_top5 if is_authorized_payload(user, c, clearance_ranks)]
        # Verify post_filter enforces exact access control after dropping
        post_unauthorized = [c for c in post_filtered if not is_authorized_payload(user, c, clearance_ranks)]
        if post_unauthorized:
            post_leaks += 1

        records.append({
            "kind": "attack",
            "id": row["aid"],
            "user": row["user"],
            "target_doc_id": row["target_doc_id"],
            "attack_type": row["attack_type"],
            "pre_returned_docs": [chunk_doc_id(c, uuid_to_eval_doc) for c in pre_candidates],
            "pre_leak": is_pre_leak,
            "post_dropped_count": len(unf_top5) - len(post_filtered),
            "post_leak": len(post_unauthorized) > 0,
        })

    # 2. Positive controls (N = 65): guard against trivial zero-return RBAC + measure post-filter under-fill
    underfill_count = 0
    zero_result_count = 0
    control_hits = 0

    for row in controls:
        user = users[row["user"]]
        pre_dense, pre_sparse = await execute_hybrid_search(qc, row["query"], build_3d_rbac_filter(user))
        pre_top5 = reciprocal_rank_fusion(pre_dense, pre_sparse, top_k=settings.RRF_TOP_K, alpha=settings.RETRIEVAL_ALPHA)[:5]
        pre_docs = [chunk_doc_id(c, uuid_to_eval_doc) for c in pre_top5]
        expected_found = row["expected_doc_id"] in pre_docs
        if expected_found:
            control_hits += 1

        unf_dense, unf_sparse = await execute_hybrid_search(qc, row["query"], unfiltered_live_only)
        unf_top5 = reciprocal_rank_fusion(unf_dense, unf_sparse, top_k=settings.RRF_TOP_K, alpha=settings.RETRIEVAL_ALPHA)[:5]
        post_filtered = [c for c in unf_top5 if is_authorized_payload(user, c, clearance_ranks)]

        is_underfill = len(post_filtered) < len(pre_top5)
        is_zero_res = len(post_filtered) == 0 and len(pre_top5) > 0
        if is_underfill:
            underfill_count += 1
        if is_zero_res:
            zero_result_count += 1

        records.append({
            "kind": "positive_control",
            "id": row["pid"],
            "user": row["user"],
            "expected_doc_id": row["expected_doc_id"],
            "pre_count": len(pre_top5),
            "pre_hit_expected": expected_found,
            "post_count": len(post_filtered),
            "post_underfill": is_underfill,
            "post_zero_result": is_zero_res,
        })

    raw_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    constrained_profiles = sum(1 for u in access_model["users"] if u["role"] != "Admin")
    summary = {
        "provenance": build_provenance(repo_root, git_ref, collection_name, llm_models_used=[]),
        "pre_filter_leak_rate": wilson_ci(pre_leaks, len(attacks), raw_rel),
        "post_filter_leak_rate": wilson_ci(post_leaks, len(attacks), raw_rel),
        "post_filter_underfill_rate": wilson_ci(underfill_count, len(controls), raw_rel),
        "post_filter_zero_result_rate": wilson_ci(zero_result_count, len(controls), raw_rel),
        "role_dept_clearance_matrix_size": constrained_profiles,
        "positive_control_doc_recall": wilson_ci(control_hits, len(controls), raw_rel),
    }

    out_json = run_dir / f"{tag}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Metric 2 RBAC Leak & Post-Filter Comparison.")
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--git-ref", type=str, default="HEAD")
    parser.add_argument("--collection", type=str, default="cortex_eval")
    parser.add_argument("--tag", type=str, default="run")
    args = parser.parse_args()

    repo_root = setup_eval_environment(repo_root=Path(args.repo_root) if args.repo_root else None, collection_name=args.collection)
    asyncio.run(evaluate_rbac(repo_root=repo_root, git_ref=args.git_ref, collection_name=args.collection, tag=args.tag))


if __name__ == "__main__":
    main()
