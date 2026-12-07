#!/usr/bin/env python3
"""
Metric 5: DAG Execution Latency (Layered-Parallel vs Forced-Sequential, N >= 25 x 3 repeats).

Uses multi_intent_queries.jsonl (core 25 queries where `needs_connector` is null).
Pre-warms disk-cached planner calls so remote API jitter does not obscure DAG concurrency,
then measures BOTH End-to-End orchestration latency and Non-LLM task-layer execution latency.

Usage:
    python evals/run_dag_latency.py --collection cortex_eval --tag after --repeats 3
    python evals/run_dag_latency.py --repo-root ../cortex_baseline --collection cortex_eval_baseline --git-ref eval-baseline-prefix --tag before --repeats 3
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.env import setup_eval_environment  # noqa: E402
from evals.llm_cache import install_cached_llm  # noqa: E402
from evals.stats import latency_summary  # noqa: E402


async def run_dag_latency(
    repo_root: Path,
    git_ref: str,
    collection_name: str,
    tag: str,
    repeats: int,
) -> Dict[str, Any]:
    from backend.db.database import async_session
    from backend.db.qdrant import get_qdrant_client
    import backend.services.orchestration.dag_orchestrator as dag_mod
    from evals.common import build_provenance, load_eval_users, load_jsonl

    tracker = install_cached_llm(preferred_provider="groq")
    qc = get_qdrant_client()
    users = await load_eval_users()

    raw_queries = [
        r for r in load_jsonl(EVALS_DIR / "data" / "multi_intent_queries.jsonl")
        if r.get("needs_connector") is None
    ]

    orig_topological_layers = dag_mod._topological_layers

    def forced_sequential_layers(tasks):
        layers = orig_topological_layers(tasks)
        return [[t] for layer in layers for t in layer]

    # Warm-up pass: cache planner/lookup/CRAG LLM responses once before timing repeats
    print(f"[DAG] Warming cache over {len(raw_queries)} queries...", flush=True)
    async with async_session() as session:
        for idx, row in enumerate(raw_queries, 1):
            print(f"[DAG] Warmup {idx}/{len(raw_queries)} ({row['mid']})", flush=True)
            await dag_mod.orchestrate_dag_execution(
                client=qc,
                session=session,
                user=users[row["asker"]],
                query=row["query"],
            )

    par_e2e_ms: List[float] = []
    seq_e2e_ms: List[float] = []
    par_non_llm_ms: List[float] = []
    seq_non_llm_ms: List[float] = []
    records: List[Dict[str, Any]] = []

    async def _run_arm(mode: str) -> None:
        if mode == "sequential":
            dag_mod._topological_layers = forced_sequential_layers
        else:
            dag_mod._topological_layers = orig_topological_layers

        try:
            async with async_session() as session:
                for rep in range(repeats):
                    print(f"[DAG] Mode={mode} Repeat={rep+1}/{repeats}", flush=True)
                    for row in raw_queries:
                        user = users[row["asker"]]
                        t0 = time.perf_counter()
                        res = await dag_mod.orchestrate_dag_execution(
                            client=qc,
                            session=session,
                            user=user,
                            query=row["query"],
                        )
                        e2e = (time.perf_counter() - t0) * 1000.0

                        # Extract layer/task wall-clock minus planner/synthesis join
                        trace = res.dag_trace or {}
                        total_trace = float(trace.get("total_latency_ms") or e2e)
                        node_details = trace.get("node_details") or {}
                        planner_lat = float((node_details.get("planner") or {}).get("latency_ms") or 0.0)
                        join_lat = float((node_details.get("synthesis") or {}).get("latency_ms") or 0.0)
                        non_llm = max(0.0, e2e - planner_lat - join_lat)

                        if mode == "parallel":
                            par_e2e_ms.append(e2e)
                            par_non_llm_ms.append(non_llm)
                        else:
                            seq_e2e_ms.append(e2e)
                            seq_non_llm_ms.append(non_llm)

                        records.append({
                            "mid": row["mid"],
                            "mode": mode,
                            "repeat": rep + 1,
                            "task_count": len(res.plan.tasks) if res.plan else 0,
                            "e2e_ms": round(e2e, 3),
                            "non_llm_ms": round(non_llm, 3),
                        })
        finally:
            dag_mod._topological_layers = orig_topological_layers

    await _run_arm("parallel")
    await _run_arm("sequential")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = EVALS_DIR / "runs" / "dag_latency"
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / f"{tag}_{ts}.jsonl"
    raw_rel = f"evals/runs/dag_latency/{tag}_{ts}.jsonl"
    raw_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    par_e2e_sum = latency_summary(par_e2e_ms, repeats=repeats, raw_run_path=raw_rel, n_queries=len(raw_queries))
    seq_e2e_sum = latency_summary(seq_e2e_ms, repeats=repeats, raw_run_path=raw_rel, n_queries=len(raw_queries))
    par_nl_sum = latency_summary(par_non_llm_ms, repeats=repeats, raw_run_path=raw_rel, n_queries=len(raw_queries))
    seq_nl_sum = latency_summary(seq_non_llm_ms, repeats=repeats, raw_run_path=raw_rel, n_queries=len(raw_queries))

    ratio = round(float(seq_nl_sum["p50_ms"]) / max(0.001, float(par_nl_sum["p50_ms"])), 4)
    summary = {
        "provenance": build_provenance(repo_root, git_ref, collection_name, llm_models_used=tracker.models_used),
        "layered_parallel_e2e": par_e2e_sum,
        "forced_sequential_e2e": seq_e2e_sum,
        "layered_parallel_non_llm": par_nl_sum,
        "forced_sequential_non_llm": seq_nl_sum,
        "speedup_p50_ratio": ratio,
    }
    (run_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Metric 5 DAG Execution Latency Benchmark.")
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--git-ref", type=str, default="HEAD")
    parser.add_argument("--collection", type=str, default="cortex_eval")
    parser.add_argument("--tag", type=str, default="run")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    repo_root = setup_eval_environment(repo_root=Path(args.repo_root) if args.repo_root else None, collection_name=args.collection)
    asyncio.run(run_dag_latency(repo_root=repo_root, git_ref=args.git_ref, collection_name=args.collection, tag=args.tag, repeats=args.repeats))


if __name__ == "__main__":
    main()
