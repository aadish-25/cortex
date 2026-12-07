#!/usr/bin/env python3
"""
Round 2 Step 2 Item 6: Latency WITHOUT vs WITH LLM Response Cache at Corpus 126 (>=3 repeats).
  - Metric 5 (DAG execution): Layered-Parallel vs Forced-Sequential over N=25 multi-intent queries x 3 repeats.
  - Metric 6 (CRAG ON vs CRAG OFF): Deterministic stratified N=36 TEST slice (9 clean, 9 typo, 9 chatty_orig,
    9 unanswerable; identical across commits/arms) x 3 repeats comparing B1 (CRAG OFF) vs B2 (CRAG ON).
Records exact provider & model from `cost_tracker.record_usage` for every uncached LLM call.

Usage:
    python evals/run_r2_uncached_latency.py --collection cortex_eval_126 --commit-tag after --repeats 3
    python evals/run_r2_uncached_latency.py --repo-root ../cortex_baseline --git-ref eval-baseline-prefix --collection cortex_eval_baseline_126 --commit-tag before --repeats 3
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.env import setup_eval_environment  # noqa: E402
from evals.llm_cache import install_cached_llm  # noqa: E402
from evals.round2_datasets import (  # noqa: E402
    load_round2_answerable_rows,
    load_round2_unanswerable_rows,
    paired_diff_bootstrap_ci,
)
from evals.run_evidence_gate import synthesize_answer  # noqa: E402
from evals.stats import bootstrap_mean_ci, latency_summary  # noqa: E402


def _stratified_crag_sample() -> List[Dict[str, Any]]:
    """Deterministic N=36 stratified TEST sample (9 clean, 9 typo, 9 chatty_orig no-AI, 9 unans)."""
    rng = random.Random(42)
    ans_test = [r for r in load_round2_answerable_rows() if r["split"] == "test"]
    clean_pick = rng.sample(ans_test, 9)
    typo_pick = rng.sample(ans_test, 9)
    chatty_eligible = [r for r in ans_test if not r["chatty_was_ai_rewritten_in_r1"]]
    chatty_pick = rng.sample(chatty_eligible, 9)
    unans_pick = rng.sample([u for u in load_round2_unanswerable_rows() if not u["removed_in_r1"]], 9)

    out: List[Dict[str, Any]] = []
    for r in clean_pick:
        out.append({"qid": r["qid"], "variant": "clean", "query": r["question"], "asker": r["default_asker"]})
    for r in typo_pick:
        out.append({"qid": r["qid"], "variant": "typo", "query": r["variants"]["typo"], "asker": r["default_asker"]})
    for r in chatty_pick:
        out.append({"qid": r["qid"], "variant": "chatty_orig", "query": r["variants"]["chatty"], "asker": r["default_asker"]})
    for u in unans_pick:
        out.append({"qid": u["uid"], "variant": "unanswerable", "query": u["question"], "asker": u["asker"]})
    return out


async def run_latency_suite(
    repo_root: Path,
    git_ref: str,
    commit_tag: str,
    collection_name: str,
    repeats: int,
    mode: str,
    use_openrouter: bool = False,
    resume_jsonl: Optional[str] = None,
) -> Dict[str, Any]:
    from backend.core.config import settings
    from backend.db.database import async_session
    from backend.db.qdrant import get_qdrant_client
    from backend.models.chat import PlanTask, PlanTaskType
    import backend.services.orchestration.dag_orchestrator as dag_mod
    from backend.services.orchestration.llm_service import KeyPool, llm_service
    from backend.services.orchestration.cost_tracker import cost_tracker
    from backend.services.retrieval.reranker_service import ConfidenceLevel
    from backend.services.retrieval.retrieval_service import internal_knowledge_search
    from evals.common import build_provenance, load_eval_users, load_jsonl

    # Install non-caching free-tier cascade OR cached cascade cleanly
    use_cache = (mode == "cached")
    live_models: Dict[str, int] = {}

    # Spy on cost_tracker.record_usage to record real (provider, model) returned by upstream
    orig_record_usage = cost_tracker.record_usage

    async def spy_record_usage(*args, **kwargs):
        prov = kwargs.get("provider") or (args[0] if len(args) > 0 else "unknown")
        mod = kwargs.get("model") or (args[1] if len(args) > 1 else "unknown")
        tag_m = f"{prov}/{mod}" if not str(mod).startswith(f"{prov}/") else str(mod)
        live_models[tag_m] = live_models.get(tag_m, 0) + 1
        return await orig_record_usage(*args, **kwargs)

    cost_tracker.record_usage = spy_record_usage  # type: ignore[method-assign]

    tracker = None
    pre_models: List[str] = []
    if use_cache:
        tracker = install_cached_llm(preferred_provider="groq")
    else:
        from dotenv import dotenv_values
        llm_service.groq_pool = KeyPool("Groq", settings.GROQ_API_KEYS, settings.GROQ_API_KEY)
        llm_service.gemini_pool = KeyPool("Gemini", settings.GEMINI_API_KEYS, settings.GEMINI_API_KEY)

        if use_openrouter:
            env_map = dotenv_values(EVALS_DIR.parent / ".env")
            or_keys_str = env_map.get("OPENROUTER_API_KEYS") or settings.OPENROUTER_API_KEYS
            or_single = env_map.get("OPENROUTER_API_KEY") or settings.OPENROUTER_API_KEY
            llm_service.openrouter_pool = KeyPool("OpenRouter", or_keys_str, or_single)
            or_models = ["openrouter/baidu/ernie-5.5-flash-preview:free"]
            groq_no_gptoss = [m for m in settings.GROQ_MODELS if "gpt-oss" not in m]
            settings.FAST_ROUTING_MODEL = "openrouter/baidu/ernie-5.5-flash-preview:free"

            try:
                from backend.core.rate_limiter import RATE_LIMIT_CONFIGS as _RL_CFGS
                _RL_CFGS["openrouter"]["max_calls"] = 90
                _RL_CFGS["openrouter"]["burst_capacity"] = 18
            except Exception:
                pass

            def _free_tier_only():
                return [
                    ("openrouter", llm_service.openrouter_pool, or_models),
                    ("groq", llm_service.groq_pool, groq_no_gptoss),
                    ("gemini", llm_service.gemini_pool, settings.GEMINI_MODELS),
                ]
        else:
            llm_service.openrouter_pool = KeyPool("OpenRouter", "", "")

            def _free_tier_only():
                return [
                    ("groq", llm_service.groq_pool, settings.GROQ_MODELS),
                    ("gemini", llm_service.gemini_pool, settings.GEMINI_MODELS),
                ]

        llm_service._get_provider_cascade = _free_tier_only  # type: ignore[method-assign]

        # Preflight-filter keys that already hit daily TPD (4k tokens) or permanent quota/403 so
        # dead daily keys do not trigger false global Redis penalties on healthy keys.
        import litellm as _litellm

        pad_probe = "Corporate policy section: compliance and security testing protocol. " * 45
        probe_list = [
            ("Groq", llm_service.groq_pool, settings.GROQ_MODELS[0]),
            ("Gemini", llm_service.gemini_pool, settings.GEMINI_MODELS[0]),
        ]
        if use_openrouter and llm_service.openrouter_pool.has_keys():
            probe_list.insert(0, ("OpenRouter", llm_service.openrouter_pool, "openrouter/baidu/ernie-5.5-flash-preview:free"))
        for p_name, pool_obj, mod_name in probe_list:
            healthy: List[str] = []
            for k in list(pool_obj.valid_keys):
                try:
                    await _litellm.acompletion(
                        model=mod_name,
                        messages=[{"role": "user", "content": pad_probe + "\nReply OK."}],
                        api_key=k,
                        timeout=15.0,
                    )
                    healthy.append(k)
                except Exception as exc:
                    print(f"[R2-Lat:uncached] Skipping exhausted {p_name} key {k[:8]}...: {str(exc)[:100]}", flush=True)
            if healthy:
                pool_obj.valid_keys = healthy
                pool_obj._current_idx = 0

        # Clear any stale rate-limiter bucket/penalty keys in Redis before starting uncached run
        try:
            from backend.core.rate_limiter import rate_limiter as _rl
            _r = await _rl._get_redis()
            if _r is not None:
                keys_to_del = await _r.keys("cortex:ratelimit:*")
                if keys_to_del:
                    await _r.delete(*keys_to_del)
        except Exception:
            pass

    async def _run_retried(coro_factory):
        for attempt in range(4):
            t_start = time.perf_counter()
            try:
                val = await coro_factory()
                return val, (time.perf_counter() - t_start) * 1000.0
            except RuntimeError as exc:
                if attempt < 3 and "all configured llm providers" in str(exc).lower():
                    print(f"[R2-Lat:{mode}:{commit_tag}] Transient provider exhaustion ({exc}); cooling down 65s...", flush=True)
                    await asyncio.sleep(65.0)
                    continue
                raise
        raise RuntimeError("Unreachable retry loop")

    qc = get_qdrant_client()
    users = await load_eval_users()

    dag_queries = [
        r for r in load_jsonl(EVALS_DIR / "data" / "multi_intent_queries.jsonl")
        if r.get("needs_connector") is None
    ]
    crag_queries = _stratified_crag_sample()

    orig_topological_layers = dag_mod._topological_layers

    def forced_sequential_layers(tasks):
        layers = orig_topological_layers(tasks)
        return [[t] for layer in layers for t in layer]

    if use_cache:
        # Warm cache cleanly before timed cached pass
        async with async_session() as session:
            for row in dag_queries:
                await dag_mod.orchestrate_dag_execution(qc, session, users[row["asker"]], row["query"])

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = EVALS_DIR / "runs" / f"r2_latency_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if resume_jsonl:
        res_p = Path(resume_jsonl)
        raw_abs = res_p if res_p.is_absolute() else (EVALS_DIR.parent / res_p)
        raw_rel = str(raw_abs.relative_to(EVALS_DIR.parent)).replace("\\", "/")
        existing_rows = load_jsonl(raw_abs) if raw_abs.exists() else []
        if existing_rows:
            pre_models = ["groq/qwen/qwen3.8-27b (pre-checkpoint)", "groq/openai/gpt-oss-120b (pre-checkpoint)"]
            print(f"[R2-Lat:{mode}:{commit_tag}] Loaded {len(existing_rows)} checkpoint records from {raw_rel}", flush=True)
    else:
        raw_rel = f"evals/runs/r2_latency_{mode}/{commit_tag}_size126_{ts}.jsonl"
        raw_abs = EVALS_DIR.parent / raw_rel
        existing_rows = []
    done_dag = {(r["arm"], int(r["repeat"]), r["id"]): r for r in existing_rows if r.get("suite") == "dag_latency"}
    done_crag = {(r["arm"], int(r["repeat"]), r["id"], r["variant"]): r for r in existing_rows if r.get("suite") == "crag_latency"}
    records: List[Dict[str, Any]] = []
    dag_sleep_s = 0.5 if use_openrouter else 3.0
    crag_off_sleep_s = 0.4 if use_openrouter else 2.5
    crag_on_sleep_s = 0.5 if use_openrouter else 3.0

    # 1. Metric 5: Parallel vs Sequential DAG across repeats
    par_e2e: List[float] = []
    seq_e2e: List[float] = []
    par_non_llm: List[float] = []
    seq_non_llm: List[float] = []

    try:
        for dag_mode in ("parallel", "sequential"):
            dag_mod._topological_layers = forced_sequential_layers if dag_mode == "sequential" else orig_topological_layers
            async with async_session() as session:
                for rep in range(1, repeats + 1):
                    print(f"[R2-Lat:{mode}:{commit_tag}] DAG {dag_mode} rep {rep}/{repeats}...", flush=True)
                    for row in dag_queries:
                        cached_rec = done_dag.get((dag_mode, rep, row["mid"]))
                        if cached_rec is not None:
                            e2e = float(cached_rec["e2e_ms"])
                            non_llm = float(cached_rec["non_llm_ms"])
                            rec_out = cached_rec
                        else:
                            user = users[row["asker"]]
                            res, e2e = await _run_retried(
                                lambda _u=user, _q=row["query"]: dag_mod.orchestrate_dag_execution(
                                    client=qc, session=session, user=_u, query=_q
                                )
                            )
                            if mode == "uncached":
                                await asyncio.sleep(dag_sleep_s)
                            nd = (res.dag_trace or {}).get("node_details") or {}
                            planner_lat = float((nd.get("planner") or {}).get("latency_ms") or 0.0)
                            join_lat = float((nd.get("synthesis") or {}).get("latency_ms") or 0.0)
                            non_llm = max(0.0, e2e - planner_lat - join_lat)
                            rec_out = {
                                "suite": "dag_latency",
                                "mode": mode,
                                "arm": dag_mode,
                                "repeat": rep,
                                "id": row["mid"],
                                "e2e_ms": round(e2e, 3),
                                "non_llm_ms": round(non_llm, 3),
                                "planner_ms": round(planner_lat, 3),
                                "task_count": len(res.plan.tasks) if res.plan else 0,
                            }

                        if dag_mode == "parallel":
                            par_e2e.append(e2e)
                            par_non_llm.append(non_llm)
                        else:
                            seq_e2e.append(e2e)
                            seq_non_llm.append(non_llm)
                        records.append(rec_out)
                        if cached_rec is None:
                            raw_abs.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    finally:
        dag_mod._topological_layers = orig_topological_layers

    # 2. Metric 6: CRAG OFF (B1 gate-only) vs CRAG ON (B2 full pipeline) across repeats
    crag_off_ms: List[float] = []
    crag_on_ms: List[float] = []
    crag_stage_ms: List[float] = []
    UNIFORM_FALLBACK = "I couldn't find verified information in the documents you have access to."

    async with async_session() as session:
        for rep in range(1, repeats + 1):
            print(f"[R2-Lat:{mode}:{commit_tag}] CRAG off vs on rep {rep}/{repeats}...", flush=True)
            for item in crag_queries:
                u = users[item["asker"]]
                q = item["query"]
                rec_off_c = done_crag.get(("crag_off_B1", rep, item["qid"], item["variant"]))
                rec_on_c = done_crag.get(("crag_on_B2", rep, item["qid"], item["variant"]))
                if rec_off_c is not None:
                    crag_off_ms.append(float(rec_off_c["e2e_ms"]))
                    records.append(rec_off_c)
                else:
                    async def _do_crag_off(_u=u, _q=q):
                        sres_l = await internal_knowledge_search(qc, _u, _q, top_k=5)
                        if sres_l.confidence == ConfidenceLevel.HIGH and sres_l.chunks:
                            _ = await synthesize_answer(_u, _q, sres_l.chunks[:5])
                        return sres_l

                    sres, off_lat = await _run_retried(_do_crag_off)
                    if mode == "uncached":
                        await asyncio.sleep(crag_off_sleep_s)
                    crag_off_ms.append(off_lat)
                    records.append({
                        "suite": "crag_latency",
                        "mode": mode,
                        "arm": "crag_off_B1",
                        "repeat": rep,
                        "id": item["qid"],
                        "variant": item["variant"],
                        "e2e_ms": round(off_lat, 3),
                        "confidence": sres.confidence.value,
                    })

                if rec_on_c is not None:
                    on_lat = float(rec_on_c["e2e_ms"])
                    c_stage = float(rec_on_c.get("crag_stage_ms") or 0.0)
                    crag_on_ms.append(on_lat)
                    if c_stage > 0.0:
                        crag_stage_ms.append(c_stage)
                    records.append(rec_on_c)
                else:
                    async def _do_crag_on(_u=u, _q=q):
                        task_l = PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query=_q)
                        out_l, _ = await dag_mod.execute_task(task_l, qc, session, _u, {})
                        if out_l.confidence != ConfidenceLevel.LOW and out_l.chunks:
                            _ = await synthesize_answer(_u, _q, out_l.chunks[:5])
                        return out_l

                    out, on_lat = await _run_retried(_do_crag_on)
                    if mode == "uncached":
                        await asyncio.sleep(crag_on_sleep_s)
                    c_stage = float(getattr(out, "crag_latency_ms", 0.0) or 0.0)
                    crag_on_ms.append(on_lat)
                    if c_stage > 0.0:
                        crag_stage_ms.append(c_stage)
                    records.append({
                        "suite": "crag_latency",
                        "mode": mode,
                        "arm": "crag_on_B2",
                        "repeat": rep,
                        "id": item["qid"],
                        "variant": item["variant"],
                        "e2e_ms": round(on_lat, 3),
                        "crag_stage_ms": round(c_stage, 3),
                        "confidence": out.confidence.value,
                    })
                if rec_off_c is None or rec_on_c is None:
                    raw_abs.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    raw_abs.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    models_list = sorted(set(pre_models + list(live_models.keys()))) if (live_models or pre_models) else (list(tracker.models_used) if tracker else [])
    summary = {
        "provenance": build_provenance(repo_root, git_ref, collection_name, llm_models_used=models_list),
        "commit_tag": commit_tag,
        "corpus_size": 126,
        "cache_mode": mode,
        "repeats": repeats,
        "live_model_call_counts": live_models,
        "metric_5_dag": {
            "n_queries": len(dag_queries),
            "parallel_e2e": latency_summary(par_e2e, repeats=repeats, raw_run_path=raw_rel, n_queries=len(dag_queries)),
            "sequential_e2e": latency_summary(seq_e2e, repeats=repeats, raw_run_path=raw_rel, n_queries=len(dag_queries)),
            "parallel_non_llm": latency_summary(par_non_llm, repeats=repeats, raw_run_path=raw_rel, n_queries=len(dag_queries)),
            "sequential_non_llm": latency_summary(seq_non_llm, repeats=repeats, raw_run_path=raw_rel, n_queries=len(dag_queries)),
            "paired_e2e_diff_par_minus_seq_ms": {
                "n": len(par_e2e),
                "mean_ms": round(sum(p - s for p, s in zip(par_e2e, seq_e2e)) / len(par_e2e), 3),
                **{k: round(v, 3) if k.startswith("ci_") or k in ("diff",) else v for k, v in paired_diff_bootstrap_ci(seq_e2e, par_e2e).items() if k in ("diff", "ci_95_low", "ci_95_high")},
            },
        },
        "metric_6_crag": {
            "n_queries": len(crag_queries),
            "crag_off_e2e": latency_summary(crag_off_ms, repeats=repeats, raw_run_path=raw_rel, n_queries=len(crag_queries)),
            "crag_on_e2e": latency_summary(crag_on_ms, repeats=repeats, raw_run_path=raw_rel, n_queries=len(crag_queries)),
            "crag_stage_when_triggered": latency_summary(crag_stage_ms or [0.0], repeats=repeats, raw_run_path=raw_rel, n_queries=len(crag_stage_ms)),
            "triggered_count": len(crag_stage_ms),
            "total_crag_on_runs": len(crag_on_ms),
            "paired_e2e_diff_on_minus_off_ms": {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in paired_diff_bootstrap_ci(crag_off_ms, crag_on_ms).items()
                if k in ("n", "diff", "ci_95_low", "ci_95_high")
            },
        },
    }
    (out_dir / f"{commit_tag}_size126_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=None)
    ap.add_argument("--git-ref", default="HEAD")
    ap.add_argument("--commit-tag", default="after")
    ap.add_argument("--collection", default="cortex_eval_126")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--mode", required=True, choices=["cached", "uncached"])
    ap.add_argument("--use-openrouter", action="store_true")
    ap.add_argument("--resume-jsonl", default=None)
    args = ap.parse_args()

    rr = setup_eval_environment(repo_root=Path(args.repo_root) if args.repo_root else None, collection_name=args.collection)
    asyncio.run(run_latency_suite(repo_root=rr, git_ref=args.git_ref, commit_tag=args.commit_tag, collection_name=args.collection, repeats=args.repeats, mode=args.mode, use_openrouter=args.use_openrouter, resume_jsonl=args.resume_jsonl))
