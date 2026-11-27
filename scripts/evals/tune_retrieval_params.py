"""
tune_retrieval_params.py — Live Qdrant Bayesian Retrieval Hyperparameter Calibration.

Uses Optuna TPE (Tree-structured Parzen Estimator) to optimize real Qdrant retrieval +
weighted RRF fusion + Cross-Encoder reranking over the seeded enterprise document corpus:
  1. alpha in [0.0, 1.0]: Dense vector rank weight vs (1 - alpha) sparse BM25 weight.
  2. top_k in [10, 35]: Candidate fusion depth fed to the neural cross-encoder.
  3. tau in [0.40, 0.85]: Cross-encoder sigmoid admission threshold.

Evaluates real Qdrant search hits (dense + bm25), weighted RRF, cross-encoder scores,
Hit@K, Recall@K, MRR@K, Precision@K, and harmonic mean F1. Requires a live Qdrant instance
with seeded documents (no synthetic math formulas).
"""

import argparse
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from qdrant_client import QdrantClient, models

from backend.core.config import settings
from backend.db.qdrant import get_qdrant_client
from backend.services.retrieval.reranker_service import rerank_chunks
from backend.services.retrieval.retrieval_service import reciprocal_rank_fusion
from backend.services.vector.embedding_service import (
    generate_dense_embeddings,
    generate_sparse_embeddings,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cortex.evals.tuning")


@dataclass
class BenchmarkItem:
    query: str
    department: str
    expected_doc_title: str
    expected_keywords: List[str]
    ground_truth_answer: str


# Standardized Enterprise Benchmark grounded in data/sample_documents/manifest.json
BENCHMARK_SUITE: List[BenchmarkItem] = [
    BenchmarkItem(
        query="What is the daily meal allowance and hotel ceiling for engineering offsite travel in Bengaluru?",
        department="Engineering",
        expected_doc_title="Engineering Department Travel and Technical Offsite Policy",
        expected_keywords=["2,500", "6,500", "hotel", "meal", "Bengaluru"],
        ground_truth_answer="Engineering offsite travel provides ₹2,500/day meal allowance and hotel reimbursement up to ₹6,500/night in Tier-1 cities.",
    ),
    BenchmarkItem(
        query="What is the maximum hardware provisioning allowance for engineers and refresh cycle?",
        department="Engineering",
        expected_doc_title="Engineering Workstation",
        expected_keywords=["1,50,000", "MacBook", "3-year", "stipend", "CrowdStrike"],
        ground_truth_answer="Engineers receive up to ₹1,50,000 hardware provisioning on a 3-year refresh cycle plus ₹5,000/month cloud stipend.",
    ),
    BenchmarkItem(
        query="What triggers an automated canary deployment rollback and what is the RCA deadline?",
        department="Engineering",
        expected_doc_title="Deployment Rollback",
        expected_keywords=["5xx", "800ms", "rollback", "24 hours", "Expand/Contract"],
        ground_truth_answer="Automated rollback triggers on >0.5% 5xx errors for 2 minutes or p99 >800ms; full RCA is required within 24 hours.",
    ),
    BenchmarkItem(
        query="What are the performance SLA targets and Kafka throughput for Project Apex?",
        department="Engineering",
        expected_doc_title="Project Apex",
        expected_keywords=["Kafka", "15,000", "99.99%", "RPO", "RTO"],
        ground_truth_answer="Project Apex specifies 15,000 TPS Kafka ingestion, 99.99% uptime SLA, RPO <1 minute, and RTO <15 minutes.",
    ),
    BenchmarkItem(
        query="When are three competitive quotes or a formal RFP required for vendor procurement?",
        department="Finance",
        expected_doc_title="Vendor Procurement",
        expected_keywords=["3-quote", "2,00,000", "RFP", "GSTIN", "CFO"],
        ground_truth_answer="Three quotes are required above ₹2,00,000 and a formal RFP above ₹10,00,000, with CFO signoff above ₹25,00,000.",
    ),
    BenchmarkItem(
        query="How are variable pay multipliers determined and when is the bonus disbursed?",
        department="HR",
        expected_doc_title="Annual Performance Appraisal",
        expected_keywords=["1.5x", "1.2x", "bell", "March", "PIP"],
        ground_truth_answer="Multipliers are 1.5x for Outstanding and 1.2x for Exceeds, disbursed with March payroll after review.",
    ),
    BenchmarkItem(
        query="Within how many hours must a data breach be reported under India DPDP Act 2023?",
        department="HR",
        expected_doc_title="DPDP Act 2023",
        expected_keywords=["72 hours", "DPBI", "DPO", "retention", "consent"],
        ground_truth_answer="Mandatory DPBI breach notification within 72 hours, alongside Data Principal consent and retention controls.",
    ),
    BenchmarkItem(
        query="How often are IAM access reviews and credential rotations mandated under SOC 2 and ISO 27001?",
        department="Engineering",
        expected_doc_title="SOC 2",
        expected_keywords=["90 days", "60 days", "FIDO2", "SEV-1", "access"],
        ground_truth_answer="IAM recertification runs every 90 days, passwords rotate every 60 days, and FIDO2/WebAuthn is mandatory for privileged access.",
    ),
]


def _chunk_matches_item(chunk_text: str, citation: str, item: BenchmarkItem) -> bool:
    """Checks whether a retrieved passage substantiates keywords or source title for a benchmark query."""
    haystack = f"{citation}\n{chunk_text}".lower()
    title_match = item.expected_doc_title.lower() in haystack
    kw_hits = sum(1 for kw in item.expected_keywords if kw.lower() in haystack)
    return title_match or kw_hits >= max(1, min(2, len(item.expected_keywords)))


def precompute_qdrant_candidates(
    client: QdrantClient,
    items: List[BenchmarkItem] = BENCHMARK_SUITE,
    pool_limit: int = 40,
    collection_name: Optional[str] = None,
) -> List[Tuple[BenchmarkItem, List[Any], List[Any]]]:
    """
    Executes real Dense and Sparse BM25 Qdrant searches for each benchmark query
    and caches raw ranked point lists so Optuna trials evaluate fusion and thresholding quickly.
    """
    target_collection = collection_name or settings.QDRANT_COLLECTION
    info = client.get_collection(target_collection)
    points_count = getattr(info, "points_count", 0) or 0
    if points_count == 0:
        raise RuntimeError(
            f"Qdrant collection '{target_collection}' contains 0 points. "
            "Run `python scripts/seed_documents.py` before running Optuna calibration."
        )

    queries = [item.query for item in items]
    dense_vecs = generate_dense_embeddings(queries)
    sparse_vecs = generate_sparse_embeddings(queries)
    live_filter = models.Filter(
        must=[models.FieldCondition(key="is_live", match=models.MatchValue(value=True))]
    )

    cached: List[Tuple[BenchmarkItem, List[Any], List[Any]]] = []
    for item, q_dense, q_sparse in zip(items, dense_vecs, sparse_vecs):
        dense_hits = client.query_points(
            collection_name=target_collection,
            query=q_dense,
            using="dense",
            query_filter=live_filter,
            limit=pool_limit,
        ).points
        sparse_hits = client.query_points(
            collection_name=target_collection,
            query=q_sparse,
            using="bm25",
            query_filter=live_filter,
            limit=pool_limit,
        ).points
        cached.append((item, dense_hits, sparse_hits))

    return cached


def evaluate_benchmark(
    alpha: float,
    top_k: int,
    tau: float,
    precomputed: List[Tuple[BenchmarkItem, List[Any], List[Any]]],
    final_k: int = 5,
    rerank_cache: Optional[Dict[Tuple[str, Tuple[str, ...]], List[Any]]] = None,
) -> Dict[str, float]:
    """
    Evaluates real Weighted RRF + Cross-Encoder Reranking over Qdrant hits.
    Returns F1, Hit@K, Keyword Recall, Precision, and MRR@K.
    """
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
        combined_text = "\n".join(f"{c.citation}\n{c.text}" for c in admitted).lower()
        kw_matched = sum(1 for kw in item.expected_keywords if kw.lower() in combined_text)
        kw_recall = kw_matched / max(1, len(item.expected_keywords))
        relevant_chunks = sum(1 for c in admitted if _chunk_matches_item(c.text, c.citation, item))
        precision = relevant_chunks / len(admitted)

        first_rel_rank = 0.0
        for idx, c in enumerate(admitted, start=1):
            if _chunk_matches_item(c.text, c.citation, item):
                first_rel_rank = 1.0 / idx
                hits_at_k += 1
                break

        total_recall += kw_recall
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
    }


def run_optuna_calibration(
    n_trials: int = 30,
    seed: int = 42,
    output_path: Optional[str] = None,
    qdrant_client: Optional[QdrantClient] = None,
) -> Dict[str, Any]:
    """Executes Optuna Bayesian optimization against real live Qdrant + Cross-Encoder."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    client = qdrant_client or get_qdrant_client()
    precomputed = precompute_qdrant_candidates(client, BENCHMARK_SUITE)
    rerank_cache: Dict[Tuple[str, Tuple[str, ...]], List[Any]] = {}

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name="cortex_live_qdrant_calibration",
    )

    def objective(trial: optuna.Trial) -> float:
        alpha = trial.suggest_float("alpha", 0.0, 1.0, step=0.05)
        top_k = trial.suggest_int("top_k", 10, 35, step=5)
        tau = trial.suggest_float("tau", 0.40, 0.85, step=0.05)

        res = evaluate_benchmark(
            alpha=alpha,
            top_k=top_k,
            tau=tau,
            precomputed=precomputed,
            rerank_cache=rerank_cache,
        )
        trial.set_user_attr("hit_at_k", res["hit_at_k"])
        trial.set_user_attr("mrr_at_k", res["mrr_at_k"])
        trial.set_user_attr("mean_recall", res["mean_recall"])
        trial.set_user_attr("mean_precision", res["mean_precision"])
        return res["f1_score"]

    logger.info("Starting live Qdrant Optuna calibration study (%d trials)...", n_trials)
    study.optimize(objective, n_trials=n_trials)

    best_trial = study.best_trial
    result_payload = {
        "evaluation_mode": "live_qdrant",
        "best_params": {
            "alpha": round(float(best_trial.params["alpha"]), 3),
            "top_k": int(best_trial.params["top_k"]),
            "tau": round(float(best_trial.params["tau"]), 3),
        },
        "best_f1_score": round(float(best_trial.value), 4),
        "hit_at_k": best_trial.user_attrs.get("hit_at_k"),
        "mrr_at_k": best_trial.user_attrs.get("mrr_at_k"),
        "mean_recall": best_trial.user_attrs.get("mean_recall"),
        "mean_precision": best_trial.user_attrs.get("mean_precision"),
        "total_trials": n_trials,
        "study_name": study.study_name,
    }

    if output_path:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(result_payload, f, indent=2)
        logger.info("Saved live Qdrant calibration telemetry to %s", out_file)

    return result_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Cortex retrieval hyperparameters against live Qdrant.")
    parser.add_argument("--n-trials", type=int, default=30, help="Number of Optuna trials")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampler")
    parser.add_argument("--output", type=str, default="scripts/evals/calibration_results.json", help="Path to save results")
    args = parser.parse_args()

    results = run_optuna_calibration(n_trials=args.n_trials, seed=args.seed, output_path=args.output)
    print("\n" + "=" * 60)
    print("CORTEX LIVE QDRANT RETRIEVAL CALIBRATION COMPLETE")
    print("=" * 60)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
