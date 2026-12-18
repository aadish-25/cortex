"""
tune_retrieval_params.py — Live Qdrant Bayesian Retrieval Hyperparameter Calibration.

Uses Optuna TPE on a strict DEV split (`split == "dev"`) to optimize Weighted RRF `alpha`,
fusion depth `top_k`, and confidence threshold `tau`, then evaluates frozen parameters once
on the held-out TEST split (`split == "test"`).

Enforces:
  1. 3D RBAC pre-filtering (`build_3d_rbac_filter`) per query's department & clearance.
  2. Query-mode sparse embeddings (`generate_sparse_query_embeddings` / `query_embed`).
  3. Gold chunk ID / verbatim passage span evaluation (`_chunk_is_gold`), never title/keyword guessing.
"""

import argparse
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from qdrant_client import QdrantClient

from backend.core.config import settings
from backend.db.qdrant import get_qdrant_client
from backend.models.enums import ClearanceLevel, Role
from backend.models.user import User
from backend.services.retrieval.reranker_service import rerank_chunks
from backend.services.retrieval.retrieval_service import build_3d_rbac_filter, reciprocal_rank_fusion
from backend.services.vector.embedding_service import (
    generate_dense_embeddings,
    generate_sparse_query_embeddings,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cortex.evals.tuning")


@dataclass
class BenchmarkItem:
    query: str
    department: str
    clearance_level: ClearanceLevel
    split: str
    expected_doc_title: str
    gold_chunk_spans: List[str]
    ground_truth_answer: str
    gold_chunk_ids: List[str] = field(default_factory=list)


# Small split dev/test calibration items grounded in verbatim spans from data/sample_documents/.
BENCHMARK_SUITE: List[BenchmarkItem] = [
    BenchmarkItem(
        query="What is the daily meal allowance and hotel ceiling for engineering offsite travel in Bengaluru?",
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
        split="dev",
        expected_doc_title="Engineering Department Travel and Technical Offsite Policy",
        gold_chunk_spans=["**Daily Meal Allowance:** **₹2,500 per day**"],
        ground_truth_answer="Engineering offsite travel provides ₹2,500/day meal allowance.",
    ),
    BenchmarkItem(
        query="What is the maximum hardware provisioning allowance for engineers and refresh cycle?",
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
        split="dev",
        expected_doc_title="Engineering Workstation",
        gold_chunk_spans=["**Workstation Allocation Ceiling:** Up to **₹1,50,000"],
        ground_truth_answer="Engineers receive up to ₹1,50,000 hardware provisioning.",
    ),
    BenchmarkItem(
        query="When are three competitive quotes or a formal RFP required for vendor procurement?",
        department="Finance",
        clearance_level=ClearanceLevel.INTERNAL,
        split="dev",
        expected_doc_title="Vendor Procurement",
        gold_chunk_spans=["exceeding ₹2,00,000 (Indian Rupees Two Lakhs)"],
        ground_truth_answer="Three quotes are required above ₹2,00,000.",
    ),
    BenchmarkItem(
        query="Within how many hours must a data breach be reported under India DPDP Act 2023?",
        department="HR",
        clearance_level=ClearanceLevel.INTERNAL,
        split="dev",
        expected_doc_title="Digital Personal Data Protection",
        gold_chunk_spans=["Within **72 hours** of detection"],
        ground_truth_answer="Mandatory DPBI breach notification within 72 hours.",
    ),
    BenchmarkItem(
        query="What error rate triggers an automated canary deployment rollback?",
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
        split="test",
        expected_doc_title="Deployment, Canary Release",
        gold_chunk_spans=["Error rate <0.5%, p99 latency <700ms"],
        ground_truth_answer="Canary stage checks error rate <0.5% and p99 latency <700ms.",
    ),
    BenchmarkItem(
        query="What is the Kafka throughput target for Project Apex?",
        department="Engineering",
        clearance_level=ClearanceLevel.CONFIDENTIAL,
        split="test",
        expected_doc_title="Project Apex",
        gold_chunk_spans=["**15,000 messages/second (TPS)**"],
        ground_truth_answer="Project Apex specifies 15,000 messages/second (TPS) Kafka throughput.",
    ),
    BenchmarkItem(
        query="How are variable pay multipliers determined by rating?",
        department="HR",
        clearance_level=ClearanceLevel.INTERNAL,
        split="test",
        expected_doc_title="Annual Performance Appraisal",
        gold_chunk_spans=["5 — Outstanding | OT | **1.5x**"],
        ground_truth_answer="Multipliers are 1.5x for Outstanding and 1.2x for Exceeds Expectations.",
    ),
    BenchmarkItem(
        query="How often are IAM access reviews mandated under SOC 2 and ISO 27001?",
        department="Engineering",
        clearance_level=ClearanceLevel.CONFIDENTIAL,
        split="test",
        expected_doc_title="SOC 2",
        gold_chunk_spans=["**formally recertified every 90 days (quarterly)**"],
        ground_truth_answer="IAM access recertification runs every 90 days.",
    ),
]


def get_split_items(split: str, items: Sequence[BenchmarkItem] = BENCHMARK_SUITE) -> List[BenchmarkItem]:
    """Returns benchmark items belonging to the requested split ('dev' or 'test')."""
    target = split.strip().lower()
    if target not in {"dev", "test"}:
        raise ValueError(f"Invalid split '{split}'; expected 'dev' or 'test'.")
    return [item for item in items if item.split == target]


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _chunk_is_gold(
    chunk_id: str,
    chunk_text: str,
    citation: str,
    item: BenchmarkItem,
    resolved_gold_ids: Optional[Set[str]] = None,
) -> bool:
    """
    Verifies chunk relevance strictly via explicit/resolved gold chunk IDs or
    exact verbatim passage spans inside chunk_text (never title-only or bag-of-keywords).
    """
    gold_ids = set(item.gold_chunk_ids or []) | (resolved_gold_ids or set())
    if gold_ids:
        return str(chunk_id) in gold_ids

    norm_text = _normalize_ws(chunk_text)
    if not norm_text:
        return False
    return any(_normalize_ws(span) in norm_text for span in item.gold_chunk_spans if span.strip())


def resolve_gold_chunk_ids(
    client: QdrantClient,
    items: Sequence[BenchmarkItem],
    collection_name: Optional[str] = None,
) -> Dict[str, Set[str]]:
    """Resolves actual Qdrant point IDs matching each benchmark item's verbatim gold span."""
    target_collection = collection_name or settings.QDRANT_COLLECTION
    all_points: List[Any] = []
    offset = None
    while True:
        res = client.scroll(
            collection_name=target_collection,
            limit=256,
            with_payload=["text", "citation", "department"],
            with_vectors=False,
            offset=offset,
        )
        points, next_offset = res if isinstance(res, tuple) else (res[0], res[1] if len(res) > 1 else None)
        all_points.extend(points)
        if not next_offset:
            break
        offset = next_offset

    resolved: Dict[str, Set[str]] = {}
    for item in items:
        matched_ids: Set[str] = set(item.gold_chunk_ids or [])
        if not matched_ids:
            for pt in all_points:
                payload = getattr(pt, "payload", None) or {}
                norm_text = _normalize_ws(str(payload.get("text") or ""))
                if any(_normalize_ws(span) in norm_text for span in item.gold_chunk_spans):
                    matched_ids.add(str(pt.id))
        if matched_ids:
            resolved[item.query] = matched_ids
    return resolved


def precompute_qdrant_candidates(
    client: QdrantClient,
    items: Sequence[BenchmarkItem] = BENCHMARK_SUITE,
    pool_limit: int = 40,
    collection_name: Optional[str] = None,
) -> List[Tuple[BenchmarkItem, List[Any], List[Any]]]:
    """
    Executes real Dense + BM25 query_embed Qdrant searches with 3D RBAC filtering
    per benchmark item's department & clearance.
    """
    target_collection = collection_name or settings.QDRANT_COLLECTION
    info = client.get_collection(target_collection)
    points_count = getattr(info, "points_count", 0) or 0
    if points_count == 0:
        raise RuntimeError(
            f"Qdrant collection '{target_collection}' contains 0 points. "
            "Run `python scripts/seed_documents.py` before running Optuna calibration."
        )

    item_list = list(items)
    queries = [item.query for item in item_list]
    dense_vecs = generate_dense_embeddings(queries)
    sparse_vecs = generate_sparse_query_embeddings(queries)

    cached: List[Tuple[BenchmarkItem, List[Any], List[Any]]] = []
    for idx, (item, q_dense, q_sparse) in enumerate(zip(item_list, dense_vecs, sparse_vecs)):
        scoped_user = User(
            job_title="Tester",
            name=f"Eval User {idx}",
            username=f"eval_tune_{idx}",
            email="aadishpcs@gmail.com",
            hashed_password="x",
            role=Role.EMPLOYEE,
            department=item.department,
            clearance_level=item.clearance_level,
        )
        rbac_filter = build_3d_rbac_filter(scoped_user)

        dense_hits = client.query_points(
            collection_name=target_collection,
            query=q_dense,
            using="dense",
            query_filter=rbac_filter,
            limit=pool_limit,
        ).points
        sparse_hits = client.query_points(
            collection_name=target_collection,
            query=q_sparse,
            using="bm25",
            query_filter=rbac_filter,
            limit=pool_limit,
        ).points
        cached.append((item, dense_hits, sparse_hits))

    return cached


def evaluate_benchmark(
    alpha: float,
    top_k: int,
    tau: float,
    precomputed: Sequence[Tuple[BenchmarkItem, List[Any], List[Any]]],
    final_k: int = 5,
    rerank_cache: Optional[Dict[Tuple[str, Tuple[str, ...]], List[Any]]] = None,
    resolved_gold_ids: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, float]:
    """Evaluates Weighted RRF + Cross-Encoder Reranking strictly against gold chunk IDs/spans."""
    total_recall = 0.0
    total_precision = 0.0
    total_mrr = 0.0
    hits_at_k = 0
    admitted_queries = 0

    for item, dense_hits, sparse_hits in precomputed:
        candidates = reciprocal_rank_fusion(
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            k=settings.RRF_K,
            top_k=top_k,
            alpha=alpha,
        )
        if not candidates:
            continue

        cand_key = (item.query, tuple(c.get("id", "") for c in candidates))
        if rerank_cache is not None and cand_key in rerank_cache:
            reranked = rerank_cache[cand_key][:final_k]
        else:
            scored = rerank_chunks(item.query, candidates, top_k=final_k)
            if rerank_cache is not None:
                rerank_cache[cand_key] = scored
            reranked = scored

        admitted = [c for c in reranked if float(c.score) >= tau]
        if not admitted:
            continue

        admitted_queries += 1
        gold_ids_for_item = (resolved_gold_ids or {}).get(item.query)
        gold_flags = [
            _chunk_is_gold(c.chunk_id, c.text, c.citation, item, resolved_gold_ids=gold_ids_for_item)
            for c in admitted
        ]
        relevant_chunks = sum(1 for flag in gold_flags if flag)
        precision = relevant_chunks / len(admitted)
        expected_gold_count = len(gold_ids_for_item) if gold_ids_for_item else max(1, len(item.gold_chunk_ids or [1]))
        recall = min(1.0, relevant_chunks / max(1, expected_gold_count))

        first_rel_rank = 0.0
        for idx, is_rel in enumerate(gold_flags, start=1):
            if is_rel:
                first_rel_rank = 1.0 / idx
                hits_at_k += 1
                break

        total_recall += recall
        total_precision += precision
        total_mrr += first_rel_rank

    n = max(1, len(precomputed))
    mean_recall = total_recall / n
    mean_precision = total_precision / n
    mean_mrr = total_mrr / n
    hit_at_k = hits_at_k / n

    if mean_recall + mean_precision > 0:
        f1_score = 2.0 * (mean_recall * mean_precision) / (mean_recall + mean_precision)
    else:
        f1_score = 0.0

    return {
        "f1_score": round(f1_score, 4),
        "hit_at_k": round(hit_at_k, 4),
        "mrr_at_k": round(mean_mrr, 4),
        "mean_recall": round(mean_recall, 4),
        "mean_precision": round(mean_precision, 4),
        "admitted_ratio": round(admitted_queries / n, 4),
        "n_queries": len(precomputed),
    }


def run_optuna_calibration(
    n_trials: int = 30,
    seed: int = 42,
    output_path: Optional[str] = None,
    qdrant_client: Optional[QdrantClient] = None,
) -> Dict[str, Any]:
    """Tunes hyperparameters on DEV split only and evaluates frozen best params on TEST split once."""
    client = qdrant_client or get_qdrant_client()
    dev_items = get_split_items("dev")
    test_items = get_split_items("test")

    resolved_gold = resolve_gold_chunk_ids(client, list(dev_items) + list(test_items))
    dev_precomputed = precompute_qdrant_candidates(client, dev_items)
    test_precomputed = precompute_qdrant_candidates(client, test_items)
    rerank_cache: Dict[Tuple[str, Tuple[str, ...]], List[Any]] = {}

    study_name = "cortex_live_qdrant_dev_calibration"
    sampler_used = "optuna_tpe"

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            study_name=study_name,
        )

        def objective(trial: "optuna.Trial") -> float:
            alpha = trial.suggest_float("alpha", 0.0, 1.0, step=0.05)
            top_k = trial.suggest_int("top_k", 10, 35, step=5)
            tau = trial.suggest_float("tau", 0.25, 0.85, step=0.05)

            res = evaluate_benchmark(
                alpha=alpha,
                top_k=top_k,
                tau=tau,
                precomputed=dev_precomputed,
                rerank_cache=rerank_cache,
                resolved_gold_ids=resolved_gold,
            )
            trial.set_user_attr("dev_metrics", res)
            return res["f1_score"]

        logger.info("Starting DEV-split Optuna calibration (%d dev queries, %d trials)...", len(dev_items), n_trials)
        study.optimize(objective, n_trials=n_trials)

        best_trial = study.best_trial
        best_alpha = round(float(best_trial.params["alpha"]), 3)
        best_top_k = int(best_trial.params["top_k"])
        best_tau = round(float(best_trial.params["tau"]), 3)
        dev_best_metrics = best_trial.user_attrs.get("dev_metrics", {})
    except ImportError:
        sampler_used = "deterministic_random_fallback"
        logger.warning(
            "optuna package is not installed; falling back to seeded random DEV-split calibration (%d trials).",
            n_trials,
        )
        rng = random.Random(seed)
        alpha_grid = [round(i * 0.05, 2) for i in range(21)]
        top_k_grid = [10, 15, 20, 25, 30, 35]
        tau_grid = [round(0.25 + i * 0.05, 2) for i in range(13)]

        best_alpha, best_top_k, best_tau = 0.65, 20, 0.45
        dev_best_metrics: Dict[str, Any] = {"f1_score": -1.0}
        for _ in range(max(1, n_trials)):
            alpha = rng.choice(alpha_grid)
            top_k = rng.choice(top_k_grid)
            tau = rng.choice(tau_grid)
            res = evaluate_benchmark(
                alpha=alpha,
                top_k=top_k,
                tau=tau,
                precomputed=dev_precomputed,
                rerank_cache=rerank_cache,
                resolved_gold_ids=resolved_gold,
            )
            if res["f1_score"] > dev_best_metrics.get("f1_score", -1.0):
                best_alpha, best_top_k, best_tau = alpha, top_k, tau
                dev_best_metrics = res

    # Freeze best DEV params and evaluate once on held-out TEST split
    test_metrics = evaluate_benchmark(
        alpha=best_alpha,
        top_k=best_top_k,
        tau=best_tau,
        precomputed=test_precomputed,
        rerank_cache=rerank_cache,
        resolved_gold_ids=resolved_gold,
    )

    result_payload = {
        "evaluation_mode": "live_qdrant_dev_test_split_rbac",
        "sampler": sampler_used,
        "warning": "Small 4-dev / 4-test calibration check; do not quote as full retrieval benchmark (use evals/).",
        "best_params": {
            "alpha": best_alpha,
            "top_k": best_top_k,
            "tau": best_tau,
        },
        "dev_best_metrics": dev_best_metrics,
        "test_holdout_metrics": test_metrics,
        "total_trials": n_trials,
        "study_name": study_name,
    }

    if output_path:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(result_payload, f, indent=2)
        logger.info("Saved live Qdrant DEV/TEST calibration telemetry to %s", out_file)

    return result_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Cortex retrieval hyperparameters on DEV split with RBAC and score on TEST.")
    parser.add_argument("--n-trials", type=int, default=30, help="Number of Optuna trials")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampler")
    parser.add_argument("--output", type=str, default="scripts/evals/calibration_results.json", help="Path to save results")
    args = parser.parse_args()

    results = run_optuna_calibration(n_trials=args.n_trials, seed=args.seed, output_path=args.output)
    print("\n" + "=" * 60)
    print("CORTEX LIVE QDRANT DEV/TEST RETRIEVAL CALIBRATION COMPLETE")
    print("=" * 60)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
