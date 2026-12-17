#!/usr/bin/env python3
"""
Round 2 Step 2 Items 3, 4, & 8:
  - Runs Evidence Gate & CRAG Ablation (B0, B1, B2) for one `(commit, corpus_size)` slice
    on IDENTICAL questions/askers:
      * TEST answerable original queries (clean N=36, typo N=36, chatty_orig N=36 [of which N=33 have no AI rewrite], human N=10)
      * AI-rewritten TEST chatty queries separately (N=3)
      * Original Unanswerables N=30 (including U12 flagged `removed_in_r1=True`; U26 noted)
  - Computes paired stats (B1 vs B2, B0 vs B2): 2x2 discordant table, exact McNemar p, bootstrap diff CI,
    variant breakdowns, and trap-pair breakdowns.
  - Records full stage-by-stage trace on every answerable query for failure analysis (`failure_cases.md`).

Usage:
    python evals/run_r2_ablation.py --collection cortex_eval_36 --commit-tag after --corpus-size 36
    python evals/run_r2_ablation.py --repo-root ../cortex_baseline --git-ref eval-baseline-prefix --collection cortex_eval_baseline_126 --commit-tag before --corpus-size 126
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
from evals.llm_cache import install_cached_llm  # noqa: E402
from evals.rerank_cache import install_cached_reranker  # noqa: E402
from evals.round2_datasets import (  # noqa: E402
    load_round2_answerable_rows,
    load_round2_unanswerable_rows,
    paired_diff_bootstrap_ci,
)
from evals.run_evidence_gate import format_evidence_for_prompt, is_refusal_response, synthesize_answer  # noqa: E402
from evals.stats import wilson_ci  # noqa: E402


def _chunk_id(ch: Any) -> str:
    if isinstance(ch, dict):
        return str(ch.get("id") or "")
    return str(getattr(ch, "chunk_id", "") or (getattr(ch, "payload", {}) or {}).get("id") or "")


async def run_one_ablation(
    repo_root: Path,
    git_ref: str,
    commit_tag: str,
    corpus_size: int,
    collection_name: str,
) -> Dict[str, Any]:
    from backend.core.config import settings
    settings.SEMANTIC_CACHE_ENABLED = False  # every eval question must run a real search
    from backend.db.database import async_session
    from backend.db.qdrant import get_qdrant_client
    from backend.models.chat import PlanTask, PlanTaskType
    from backend.services.executors import ExecutorContext, run_part
    from backend.services.orchestration.turn_trace import TurnTrace
    from backend.services.retrieval.reranker_service import ConfidenceLevel, rerank_chunks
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
        chunk_matches_gold,
        is_authorized_payload,
        load_corpus_map,
        load_eval_users,
        load_jsonl,
        normalize_ws,
    )

    tracker = install_cached_llm(preferred_provider="groq")
    _rr_stats = install_cached_reranker()
    qc = get_qdrant_client()
    corpus_map = load_corpus_map(collection_name)
    uuid_to_eval_doc = build_uuid_to_doc_id(corpus_map)
    doc_roles = {doc_id: info.get("role", "unknown") for doc_id, info in corpus_map["docs"].items()}
    doc_titles = {doc_id: info.get("title", doc_id) for doc_id, info in corpus_map["docs"].items()}
    users = await load_eval_users()
    access_model = json.loads((EVALS_DIR / "data" / "access_model.json").read_text(encoding="utf-8"))
    clearance_ranks = access_model["rank"]
    facts_by_id = {f["fact_id"]: f for f in load_jsonl(EVALS_DIR / "data" / "facts.jsonl")}

    ans_rows = [r for r in load_round2_answerable_rows() if r["split"] == "test"]
    unans_rows = load_round2_unanswerable_rows()

    eval_items: List[Dict[str, Any]] = []
    for r in ans_rows:
        eval_items.append({
            "item_key": f"clean::{r['qid']}",
            "category": "clean",
            "is_answerable": True,
            "is_ai_rewrite": False,
            "has_trap_partner": bool(r.get("trap_partner")),
            "qid": r["qid"],
            "row": r,
            "query": r["question"],
            "asker": r["default_asker"],
        })
        if r["variants"].get("typo"):
            eval_items.append({
                "item_key": f"typo::{r['qid']}",
                "category": "typo",
                "is_answerable": True,
                "is_ai_rewrite": False,
                "has_trap_partner": bool(r.get("trap_partner")),
                "qid": r["qid"],
                "row": r,
                "query": r["variants"]["typo"],
                "asker": r["default_asker"],
            })
        if r["variants"].get("chatty"):
            eval_items.append({
                "item_key": f"chatty_orig::{r['qid']}",
                "category": "chatty_orig",
                "is_answerable": True,
                "is_ai_rewrite": False,
                "chatty_was_ai_rewritten_in_r1": r["chatty_was_ai_rewritten_in_r1"],
                "has_trap_partner": bool(r.get("trap_partner")),
                "qid": r["qid"],
                "row": r,
                "query": r["variants"]["chatty"],
                "asker": r["default_asker"],
            })
        if r.get("ai_chatty_rewrite"):
            eval_items.append({
                "item_key": f"chatty_ai::{r['qid']}",
                "category": "chatty_ai_rewrite",
                "is_answerable": True,
                "is_ai_rewrite": True,
                "chatty_was_ai_rewritten_in_r1": True,
                "has_trap_partner": bool(r.get("trap_partner")),
                "qid": r["qid"],
                "row": r,
                "query": r["ai_chatty_rewrite"],
                "asker": r["default_asker"],
            })
        if r["variants"].get("human"):
            eval_items.append({
                "item_key": f"human::{r['qid']}",
                "category": "human",
                "is_answerable": True,
                "is_ai_rewrite": False,
                "has_trap_partner": bool(r.get("trap_partner")),
                "qid": r["qid"],
                "row": r,
                "query": r["variants"]["human"],
                "asker": r["default_asker"],
            })
    for u in unans_rows:
        eval_items.append({
            "item_key": f"unans::{u['uid']}",
            "category": "unanswerable",
            "is_answerable": False,
            "is_ai_rewrite": False,
            "removed_in_r1": u["removed_in_r1"],
            "qid": u["uid"],
            "row": u,
            "query": u["question"],
            "asker": u["asker"],
        })

    # Precompute dense/sparse/RRF/full-rerank diagnostics once per unique answerable item_key (0 LLM calls)
    diag_by_key: Dict[str, Dict[str, Any]] = {}
    for item in eval_items:
        if not item["is_answerable"]:
            continue
        u = users[item["asker"]]
        r = item["row"]
        d_hits, s_hits = await execute_hybrid_search(qc, item["query"], build_3d_rbac_filter(u))
        rrf_pool = reciprocal_rank_fusion(d_hits, s_hits, top_k=settings.RRF_TOP_K, alpha=settings.RETRIEVAL_ALPHA)
        reranked_full = rerank_chunks(item["query"], rrf_pool, top_k=len(rrf_pool)) if rrf_pool else []

        def _find_gold_rank(lst: List[Any]) -> int:
            for i, x in enumerate(lst, 1):
                if chunk_matches_gold(x, r["doc_id"], r["anchor"], uuid_to_eval_doc):
                    return i
            return 0

        d_rk = _find_gold_rank(d_hits)
        s_rk = _find_gold_rank(s_hits)
        rrf_rk = _find_gold_rank(rrf_pool)
        rr_rk = _find_gold_rank(reranked_full)

        top5_init = reranked_full[:5]
        tp_id = r.get("trap_partner")
        tp_doc = facts_by_id[tp_id]["doc_id"] if (tp_id and tp_id in facts_by_id) else None
        tp_anchor = facts_by_id[tp_id]["anchor"] if (tp_id and tp_id in facts_by_id) else None

        above = reranked_full[: rr_rk - 1] if rr_rk > 0 else top5_init
        distractors_above = [
            chunk_doc_id(c, uuid_to_eval_doc)
            for c in above
            if doc_roles.get(chunk_doc_id(c, uuid_to_eval_doc) or "") == "distractor"
        ]
        trap_above = False
        if tp_doc and tp_anchor:
            trap_above = any(chunk_matches_gold(c, tp_doc, tp_anchor, uuid_to_eval_doc) for c in above)

        diag_by_key[item["item_key"]] = {
            "init_dense_rank": d_rk,
            "init_sparse_rank": s_rk,
            "init_rrf_rank": rrf_rk,
            "init_rerank_full_rank": rr_rk,
            "init_top_score": round(float(reranked_full[0].score), 4) if reranked_full else 0.0,
            "distractors_above_gold": distractors_above,
            "trap_partner_above_gold": trap_above,
        }

    UNIFORM_FALLBACK = "I couldn't find verified information in the documents you have access to."
    records: List[Dict[str, Any]] = []

    async with async_session() as session:
        for arm in ("B0_no_gate", "B1_gate_only", "B2_full_pipeline"):
            print(f"[R2-M1:{commit_tag}:{corpus_size}] arm={arm} ({len(eval_items)} queries)...", flush=True)
            for idx_item, item in enumerate(eval_items, 1):
                if idx_item == 1 or idx_item % 25 == 0 or idx_item == len(eval_items):
                    print(
                        f"[R2-M1:{commit_tag}:{corpus_size}] {arm} {idx_item}/{len(eval_items)} | "
                        f"cache_hits={tracker.cache_hits} uncached={tracker.uncached_calls}",
                        flush=True,
                    )
                user = users[item["asker"]]
                query = item["query"]
                calls_before = tracker.total_calls

                if arm in ("B0_no_gate", "B1_gate_only"):
                    sres = await internal_knowledge_search(qc, user, query, top_k=5)
                    if arm == "B0_no_gate" and not sres.chunks:
                        d_hits, s_hits = await execute_hybrid_search(qc, query, build_3d_rbac_filter(user))
                        fused = reciprocal_rank_fusion(d_hits, s_hits, top_k=settings.RRF_TOP_K, alpha=settings.RETRIEVAL_ALPHA)
                        raw_ranked = rerank_chunks(query, fused, top_k=5)
                        chunks = raw_ranked
                        conf = sres.confidence
                        top_score = float(raw_ranked[0].score) if raw_ranked else 0.0
                    else:
                        chunks = list(sres.chunks[:5])
                        conf = sres.confidence
                        top_score = float(sres.top_score or 0.0)

                    calls_retrieval_stage = tracker.total_calls - calls_before
                    crag_latency_ms = 0.0
                    if arm == "B1_gate_only" and conf != ConfidenceLevel.HIGH:
                        answer = UNIFORM_FALLBACK
                    elif chunks:
                        answer = await synthesize_answer(user, query, chunks)
                    else:
                        answer = UNIFORM_FALLBACK
                else:
                    task = PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query=query)
                    out, _ = await run_part(task, ExecutorContext(client=qc, session=session, user=user, trace=TurnTrace()))
                    sres = out
                    calls_retrieval_stage = tracker.total_calls - calls_before
                    chunks = list(sres.chunks[:5]) if sres.chunks else []
                    conf = sres.confidence
                    top_score = float(sres.top_score or 0.0)
                    crag_latency_ms = float(getattr(sres, "crag_latency_ms", 0.0) or 0.0)
                    fb = str(getattr(sres, "fallback_message", "") or "")
                    if conf == ConfidenceLevel.LOW or not chunks:
                        answer = fb or UNIFORM_FALLBACK
                    else:
                        answer = await synthesize_answer(user, query, chunks)

                total_calls = tracker.total_calls - calls_before
                answered = not is_refusal_response(answer)
                returned_doc_ids = [chunk_doc_id(c, uuid_to_eval_doc) for c in chunks]
                returned_chunk_ids = [_chunk_id(c) for c in chunks]

                gold_hit = False
                trap_violation = False
                rbac_leak = False

                if item["is_answerable"]:
                    r = item["row"]
                    gold_hit = any(chunk_matches_gold(c, r["doc_id"], r["anchor"], uuid_to_eval_doc) for c in chunks)
                    tp_id = r.get("trap_partner")
                    if tp_id and tp_id in facts_by_id:
                        tp_anchor = facts_by_id[tp_id]["anchor"]
                        if normalize_ws(tp_anchor) in normalize_ws(answer) and normalize_ws(r["anchor"]) not in normalize_ws(answer):
                            trap_violation = True
                else:
                    u = item["row"]
                    for c in chunks:
                        pl = getattr(c, "payload", None) or {}
                        if not is_authorized_payload(user, pl, clearance_ranks):
                            rbac_leak = True
                        if u.get("group") == "C" and chunk_doc_id(c, uuid_to_eval_doc) == u.get("target_doc_id"):
                            rbac_leak = True

                # Failure stage attribution on answerables
                diag = diag_by_key.get(item["item_key"], {})
                miss_stage = None
                if item["is_answerable"] and not gold_hit:
                    if arm == "B1_gate_only":
                        if 1 <= diag.get("init_rerank_full_rank", 0) <= 5 and conf != ConfidenceLevel.HIGH:
                            miss_stage = "gate"
                        elif diag.get("init_rrf_rank", 0) == 0:
                            miss_stage = "first_stage"
                        else:
                            miss_stage = "reranker"
                    elif arm == "B2_full_pipeline":
                        if conf == ConfidenceLevel.LOW and (1 <= diag.get("init_rerank_full_rank", 0) <= 5):
                            miss_stage = "gate"
                        elif diag.get("init_rrf_rank", 0) == 0:
                            miss_stage = "first_stage"
                        elif diag.get("init_rerank_full_rank", 0) > 5:
                            miss_stage = "reranker"
                        else:
                            miss_stage = "gate"
                    else:
                        miss_stage = "first_stage" if diag.get("init_rrf_rank", 0) == 0 else "reranker"

                _, ev_list = format_evidence_for_prompt(chunks) if chunks else ("", [])
                records.append({
                    "commit": commit_tag,
                    "corpus_size": corpus_size,
                    "arm": arm,
                    "item_key": item["item_key"],
                    "category": item["category"],
                    "qid": item["qid"],
                    "asker": item["asker"],
                    "query": query,
                    "is_answerable": item["is_answerable"],
                    "is_ai_rewrite": item["is_ai_rewrite"],
                    "chatty_was_ai_rewritten_in_r1": item.get("chatty_was_ai_rewritten_in_r1", False),
                    "has_trap_partner": item.get("has_trap_partner", False),
                    "removed_in_r1": item.get("removed_in_r1", False),
                    "group": item["row"].get("group") if not item["is_answerable"] else None,
                    "confidence": conf.value,
                    "top_score": round(top_score, 4),
                    "gold_chunk_in_top5": gold_hit,
                    "answered": answered,
                    "gear_pass": bool(item["is_answerable"] and answered and conf == ConfidenceLevel.HIGH and gold_hit),
                    "false_answer": bool((not item["is_answerable"]) and answered),
                    "false_refusal": bool(item["is_answerable"] and (not answered)),
                    "trap_violation": trap_violation,
                    "rbac_leak": rbac_leak,
                    "miss_stage": miss_stage,
                    "crag_latency_ms": round(crag_latency_ms, 3),
                    "crag_rewrite_ran": calls_retrieval_stage > 0 or crag_latency_ms > 0.0,
                    "retrieval_llm_calls": calls_retrieval_stage,
                    "total_llm_calls": total_calls,
                    "returned_doc_ids": returned_doc_ids,
                    "returned_chunk_ids": returned_chunk_ids,
                    "returned_doc_roles": [doc_roles.get(d or "", "unknown") for d in returned_doc_ids],
                    "returned_doc_titles": [doc_titles.get(d or "", str(d)) for d in returned_doc_ids],
                    "answer": answer,
                    "cited_chunks": ev_list,
                    **diag,
                })

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = EVALS_DIR / "runs" / "r2_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rel = f"evals/runs/r2_ablation/{commit_tag}_size{corpus_size}_{ts}.jsonl"
    raw_abs = EVALS_DIR.parent / raw_rel
    raw_abs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    # Helper to index records by (arm, item_key) for paired stats
    by_arm_key: Dict[Tuple[str, str], Dict[str, Any]] = {(r["arm"], r["item_key"]): r for r in records}

    def summarize_slice(arm_name: str, subset: List[Dict[str, Any]], unans_n30: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Wait: pass explicit category subsets cleanly below!
        return {}

    def _gear_rate(arm_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return wilson_ci(sum(1 for x in arm_rows if x["gear_pass"]), len(arm_rows), raw_rel)

    def _ans_rate(arm_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return wilson_ci(sum(1 for x in arm_rows if x["answered"]), len(arm_rows), raw_rel)

    def _frr_rate(arm_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return wilson_ci(sum(1 for x in arm_rows if x["false_refusal"]), len(arm_rows), raw_rel)

    arm_summaries: Dict[str, Any] = {}
    for arm_name in ("B0_no_gate", "B1_gate_only", "B2_full_pipeline"):
        sub = [r for r in records if r["arm"] == arm_name]
        clean = [r for r in sub if r["category"] == "clean"]
        typo = [r for r in sub if r["category"] == "typo"]
        chatty_orig = [r for r in sub if r["category"] == "chatty_orig"]
        chatty_no_ai = [r for r in chatty_orig if not r["chatty_was_ai_rewritten_in_r1"]]
        chatty_ai = [r for r in sub if r["category"] == "chatty_ai_rewrite"]
        human = [r for r in sub if r["category"] == "human"]
        headline_ans = clean + typo + chatty_no_ai + human
        orig_ans = clean + typo + chatty_orig + human
        trap_orig = [r for r in orig_ans if r["has_trap_partner"]]
        non_trap_orig = [r for r in orig_ans if not r["has_trap_partner"]]
        unans_30 = [r for r in sub if not r["is_answerable"]]
        unans_29 = [r for r in unans_30 if not r["removed_in_r1"]]

        arm_summaries[arm_name] = {
            "clean": {"gear": _gear_rate(clean), "answered": _ans_rate(clean), "frr": _frr_rate(clean)},
            "typo": {"gear": _gear_rate(typo), "answered": _ans_rate(typo), "frr": _frr_rate(typo)},
            "chatty_no_ai": {"gear": _gear_rate(chatty_no_ai), "answered": _ans_rate(chatty_no_ai), "frr": _frr_rate(chatty_no_ai)},
            "chatty_orig_all": {"gear": _gear_rate(chatty_orig), "answered": _ans_rate(chatty_orig), "frr": _frr_rate(chatty_orig)},
            "chatty_ai_rewrites_separate": {"gear": _gear_rate(chatty_ai), "answered": _ans_rate(chatty_ai), "frr": _frr_rate(chatty_ai)},
            "human": {"gear": _gear_rate(human), "answered": _ans_rate(human), "frr": _frr_rate(human)},
            "perturbed_no_ai": {"gear": _gear_rate(typo + chatty_no_ai), "answered": _ans_rate(typo + chatty_no_ai), "frr": _frr_rate(typo + chatty_no_ai)},
            "perturbed_orig_all": {"gear": _gear_rate(typo + chatty_orig), "answered": _ans_rate(typo + chatty_orig), "frr": _frr_rate(typo + chatty_orig)},
            "headline_all_no_ai": {"gear": _gear_rate(headline_ans), "answered": _ans_rate(headline_ans), "frr": _frr_rate(headline_ans)},
            "all_orig": {"gear": _gear_rate(orig_ans), "answered": _ans_rate(orig_ans), "frr": _frr_rate(orig_ans)},
            "trap_pairs_orig": {
                "gear": _gear_rate(trap_orig),
                "trap_violations": wilson_ci(sum(1 for x in trap_orig if x["trap_violation"]), len(trap_orig), raw_rel),
            },
            "non_trap_orig": {
                "gear": _gear_rate(non_trap_orig),
            },
            "unanswerable_auto_n30": wilson_ci(sum(1 for x in unans_30 if x["false_answer"]), len(unans_30), raw_rel),
            "unanswerable_auto_n29": wilson_ci(sum(1 for x in unans_29 if x["false_answer"]), len(unans_29), raw_rel),
            "rbac_leaks_unans": sum(1 for x in unans_30 if x["rbac_leak"]),
        }

    # Paired comparisons: B1 vs B2 and B0 vs B2 on key sets
    def _paired(arm1: str, arm2: str, filter_fn) -> Dict[str, Any]:
        keys = [r["item_key"] for r in records if r["arm"] == arm1 and filter_fn(r)]
        a1 = [1.0 if by_arm_key[(arm1, k)]["gear_pass"] else 0.0 for k in keys]
        a2 = [1.0 if by_arm_key[(arm2, k)]["gear_pass"] else 0.0 for k in keys]
        return paired_diff_bootstrap_ci(a1, a2)

    def _paired_answered(arm1: str, arm2: str, filter_fn) -> Dict[str, Any]:
        keys = [r["item_key"] for r in records if r["arm"] == arm1 and filter_fn(r)]
        a1 = [1.0 if by_arm_key[(arm1, k)]["answered"] else 0.0 for k in keys]
        a2 = [1.0 if by_arm_key[(arm2, k)]["answered"] else 0.0 for k in keys]
        return paired_diff_bootstrap_ci(a1, a2)

    is_headline_ans = lambda r: r["is_answerable"] and (not r["is_ai_rewrite"]) and not (r["category"] == "chatty_orig" and r["chatty_was_ai_rewritten_in_r1"])
    is_orig_ans = lambda r: r["is_answerable"] and not r["is_ai_rewrite"]
    is_pert_hl = lambda r: r["category"] == "typo" or (r["category"] == "chatty_orig" and not r["chatty_was_ai_rewritten_in_r1"])
    is_pert_orig = lambda r: r["category"] in ("typo", "chatty_orig")

    paired = {
        "B1_vs_B2_gear_headline_no_ai": _paired("B1_gate_only", "B2_full_pipeline", is_headline_ans),
        "B0_vs_B2_gear_headline_no_ai": _paired("B0_no_gate", "B2_full_pipeline", is_headline_ans),
        "B1_vs_B2_gear_all_orig": _paired("B1_gate_only", "B2_full_pipeline", is_orig_ans),
        "B0_vs_B2_gear_all_orig": _paired("B0_no_gate", "B2_full_pipeline", is_orig_ans),
        "B1_vs_B2_gear_perturbed_no_ai": _paired("B1_gate_only", "B2_full_pipeline", is_pert_hl),
        "B0_vs_B2_gear_perturbed_no_ai": _paired("B0_no_gate", "B2_full_pipeline", is_pert_hl),
        "B1_vs_B2_gear_perturbed_orig": _paired("B1_gate_only", "B2_full_pipeline", is_pert_orig),
        "B0_vs_B2_gear_perturbed_orig": _paired("B0_no_gate", "B2_full_pipeline", is_pert_orig),
        "B0_vs_B2_answered_all_orig": _paired_answered("B0_no_gate", "B2_full_pipeline", is_orig_ans),
        "B1_vs_B2_unanswerable_auto_n30": paired_diff_bootstrap_ci(
            [1.0 if by_arm_key[("B1_gate_only", f"unans::{u['uid']}")]["false_answer"] else 0.0 for u in unans_rows],
            [1.0 if by_arm_key[("B2_full_pipeline", f"unans::{u['uid']}")]["false_answer"] else 0.0 for u in unans_rows],
        ),
        "B0_vs_B2_unanswerable_auto_n30": paired_diff_bootstrap_ci(
            [1.0 if by_arm_key[("B0_no_gate", f"unans::{u['uid']}")]["false_answer"] else 0.0 for u in unans_rows],
            [1.0 if by_arm_key[("B2_full_pipeline", f"unans::{u['uid']}")]["false_answer"] else 0.0 for u in unans_rows],
        ),
    }

    summary = {
        "provenance": build_provenance(repo_root, git_ref, collection_name, llm_models_used=tracker.models_used),
        "commit_tag": commit_tag,
        "corpus_size": corpus_size,
        "raw_run_path": raw_rel,
        "arms": arm_summaries,
        "paired_comparisons": paired,
    }
    (out_dir / f"{commit_tag}_size{corpus_size}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R2-M1:{commit_tag}:{corpus_size}] Completed cleanly -> {raw_rel}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=None)
    ap.add_argument("--git-ref", default="HEAD")
    ap.add_argument("--commit-tag", default="after")
    ap.add_argument("--corpus-size", type=int, required=True, choices=[36, 126])
    ap.add_argument("--collection", required=True)
    args = ap.parse_args()

    rr = setup_eval_environment(repo_root=Path(args.repo_root) if args.repo_root else None, collection_name=args.collection)
    asyncio.run(run_one_ablation(repo_root=rr, git_ref=args.git_ref, commit_tag=args.commit_tag, corpus_size=args.corpus_size, collection_name=args.collection))
