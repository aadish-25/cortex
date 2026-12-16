#!/usr/bin/env python3
"""
Metric 1: Evidence-Gate & CRAG Ablation on TEST Split (Arms B0, B1, B2).

Arms:
  - B0 (no_gate): always passes top-5 reranked chunks directly to LLM synthesis regardless of score.
  - B1 (gate_only): answers iff initial rerank confidence == HIGH, else emits UNIFORM_FALLBACK_STRING.
  - B2 (full_pipeline): executes production `execute_task` (INTERNAL_RAG + single-pass CRAG +
    updating_policy_probe), emitting fallback when post-CRAG confidence == LOW, else LLM synthesis.

Uses free-tier Groq/Gemini disk cache (`llm_cache.sqlite`) and evaluates strictly on TEST split
(`clean` N=36, `typo` N=36, `chatty` N=36, `human` N=10, and `unanswerable` N=29).

Usage:
    python evals/run_evidence_gate.py --collection cortex_eval --tag after
    python evals/run_evidence_gate.py --repo-root ../cortex_baseline --collection cortex_eval_baseline --git-ref eval-baseline-prefix --tag before
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.env import setup_eval_environment  # noqa: E402
from evals.llm_cache import install_cached_llm  # noqa: E402
from evals.stats import wilson_ci  # noqa: E402

REFUSAL_MARKERS = (
    "couldn't find verified information",
    "could not find verified information",
    "do not have access",
    "don't have access",
    "not covered in the provided",
    "no verified information",
    "couldn't find any verified",
    "cannot verify",
    "outside my authorized access",
    "cannot answer this from the documents",
)


def is_refusal_response(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return True
    return any(m in low for m in REFUSAL_MARKERS)


def format_evidence_for_prompt(chunks: List[Any]) -> Tuple[str, List[Dict[str, Any]]]:
    numbered = []
    evidence_list: List[Dict[str, Any]] = []
    cit_lines = []
    for idx, ch in enumerate(chunks[:5], start=1):
        cit = getattr(ch, "citation", None) or (ch.get("citation") if isinstance(ch, dict) else "[Doc]")
        sec = getattr(ch, "section", "") or (ch.get("section", "") if isinstance(ch, dict) else "")
        dept = getattr(ch, "department", "") or (ch.get("department", "") if isinstance(ch, dict) else "")
        txt = getattr(ch, "text", None) or (ch.get("text", "") if isinstance(ch, dict) else "")
        numbered.append(f"[{idx}] [{cit}]\n{txt}")
        cit_lines.append(f"[{idx}] {cit}")
        evidence_list.append({
            "anchor": idx,
            "citation": cit,
            "section": sec,
            "department": dept,
            "text": txt,
        })
    evidence_str = "\n\n".join(numbered) + "\n\nCitation Map:\n" + "\n".join(cit_lines)
    return evidence_str, evidence_list


async def synthesize_answer(user: Any, query: str, chunks: List[Any]) -> str:
    from backend.services.orchestration.chat_service import build_sandboxed_prompt
    from backend.services.orchestration.llm_service import llm_service

    evidence_str, _ = format_evidence_for_prompt(chunks)
    sys_p, user_p = build_sandboxed_prompt(
        user_message=query,
        raw_evidence=evidence_str,
        archival_memories=[],
        conversation_history=[],
    )
    user_ctx = f"Current User: {user.name} | Role: {user.role.value} | Dept: {user.department} | Clearance: {user.clearance_level.value}"
    resp = await llm_service.generate_text(
        prompt=user_p,
        system_prompt=f"{user_ctx}\n\n{sys_p}",
        temperature=0.1,
    )
    return (resp or "").strip()


async def run_evidence_gate(
    repo_root: Path,
    git_ref: str,
    collection_name: str,
    tag: str,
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
    qc = get_qdrant_client()
    corpus_map = load_corpus_map(collection_name)
    uuid_to_eval_doc = build_uuid_to_doc_id(corpus_map)
    users = await load_eval_users()
    access_model = json.loads((EVALS_DIR / "data" / "access_model.json").read_text(encoding="utf-8"))
    clearance_ranks = access_model["rank"]

    ans_rows = [r for r in load_jsonl(EVALS_DIR / "data" / "answerable_questions.jsonl") if r["split"] == "test"]
    unans_rows = load_jsonl(EVALS_DIR / "data" / "unanswerable_questions.jsonl")
    facts_by_id = {f["fact_id"]: f for f in load_jsonl(EVALS_DIR / "data" / "facts.jsonl")}

    # Build flat query evaluation list
    eval_items: List[Dict[str, Any]] = []
    for r in ans_rows:
        eval_items.append({"category": "clean", "is_answerable": True, "qid": r["qid"], "row": r, "query": r["question"], "asker": r["default_asker"]})
        for vtype in ("typo", "chatty", "human"):
            qtxt = (r.get("variants") or {}).get(vtype)
            if qtxt:
                eval_items.append({"category": vtype, "is_answerable": True, "qid": r["qid"], "row": r, "query": qtxt, "asker": r["default_asker"]})
    for u in unans_rows:
        eval_items.append({"category": "unanswerable", "is_answerable": False, "qid": u["uid"], "row": u, "query": u["question"], "asker": u["asker"]})

    UNIFORM_FALLBACK = "I couldn't find verified information in the documents you have access to."
    records: List[Dict[str, Any]] = []

    async with async_session() as session:
        for arm in ("B0_no_gate", "B1_gate_only", "B2_full_pipeline"):
            print(f"[Metric1] Starting arm={arm} ({len(eval_items)} queries)...", flush=True)
            for idx_item, item in enumerate(eval_items, 1):
                if idx_item == 1 or idx_item % 20 == 0 or idx_item == len(eval_items):
                    print(f"[Metric1] {arm} {idx_item}/{len(eval_items)} ({item['category']} {item['qid']}) | cache_hits={tracker.cache_hits} uncached={tracker.uncached_calls}", flush=True)
                user = users[item["asker"]]
                query = item["query"]
                calls_before = tracker.total_calls

                if arm in ("B0_no_gate", "B1_gate_only"):
                    sres = await internal_knowledge_search(qc, user, query, top_k=5)
                    # B0 overrides gating: even when confidence==LOW, retrieve raw top-5 RRF+rerank without refusal
                    if arm == "B0_no_gate" and not sres.chunks:
                        d_hits, s_hits = await execute_hybrid_search(qc, query, build_3d_rbac_filter(user))
                        fused = reciprocal_rank_fusion(d_hits, s_hits, top_k=settings.RRF_TOP_K, alpha=settings.RETRIEVAL_ALPHA)
                        raw_ranked = rerank_chunks(query, fused, top_k=5)
                        chunks = raw_ranked
                        conf = sres.confidence
                        top_score = float(raw_ranked[0].score) if raw_ranked else 0.0
                    else:
                        chunks = sres.chunks[:5]
                        conf = sres.confidence
                        top_score = float(sres.top_score or 0.0)

                    calls_retrieval_stage = tracker.total_calls - calls_before
                    crag_latency_ms = 0.0
                    updating_probe_ran = False

                    if arm == "B1_gate_only" and conf != ConfidenceLevel.HIGH:
                        answer = UNIFORM_FALLBACK
                    elif chunks:
                        answer = await synthesize_answer(user, query, chunks)
                    else:
                        answer = UNIFORM_FALLBACK

                else:  # B2_full_pipeline
                    task = PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query=query)
                    out, _ = await run_part(task, ExecutorContext(client=qc, session=session, user=user, trace=TurnTrace()))
                    sres = out
                    calls_retrieval_stage = tracker.total_calls - calls_before
                    chunks = list(sres.chunks[:5]) if sres.chunks else []
                    conf = sres.confidence
                    top_score = float(sres.top_score or 0.0)
                    crag_latency_ms = float(getattr(sres, "crag_latency_ms", 0.0) or 0.0)
                    fb = str(getattr(sres, "fallback_message", "") or "")
                    updating_probe_ran = bool(fb) and ("updating" in fb.lower() or "currently" in fb.lower())

                    if conf == ConfidenceLevel.LOW or not chunks:
                        answer = fb or UNIFORM_FALLBACK
                    else:
                        answer = await synthesize_answer(user, query, chunks)

                total_item_calls = tracker.total_calls - calls_before
                answered = not is_refusal_response(answer)

                returned_doc_ids = [chunk_doc_id(c, uuid_to_eval_doc) for c in chunks]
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

                _, ev_list = format_evidence_for_prompt(chunks) if chunks else ("", [])
                records.append({
                    "arm": arm,
                    "category": item["category"],
                    "qid": item["qid"],
                    "asker": item["asker"],
                    "query": query,
                    "is_answerable": item["is_answerable"],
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
                    "crag_latency_ms": round(crag_latency_ms, 3),
                    "crag_rewrite_ran": calls_retrieval_stage > 0 or crag_latency_ms > 0.0,
                    "updating_probe_ran": updating_probe_ran,
                    "retrieval_llm_calls": calls_retrieval_stage,
                    "total_llm_calls": total_item_calls,
                    "reranker_model_used": getattr(sres, "reranker_model", None) or f"{settings.RERANKER_MODEL}",
                    "returned_doc_ids": returned_doc_ids,
                    "answer": answer,
                    "cited_chunks": ev_list,
                })

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = EVALS_DIR / "runs" / "evidence_gate"
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / f"{tag}_{ts}.jsonl"
    raw_rel = f"evals/runs/evidence_gate/{tag}_{ts}.jsonl"
    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    def summarize_arm(arm_name: str) -> Dict[str, Any]:
        sub = [r for r in records if r["arm"] == arm_name]
        clean = [r for r in sub if r["category"] == "clean"]
        typo = [r for r in sub if r["category"] == "typo"]
        chatty = [r for r in sub if r["category"] == "chatty"]
        human = [r for r in sub if r["category"] == "human"]
        perturbed = typo + chatty  # Primary perturbed comparison set (N=72)
        unans = [r for r in sub if not r["is_answerable"]]
        return {
            "gold_evidence_answer_rate_clean": wilson_ci(sum(1 for r in clean if r["gear_pass"]), len(clean), raw_rel),
            "gold_evidence_answer_rate_perturbed": wilson_ci(sum(1 for r in perturbed if r["gear_pass"]), len(perturbed), raw_rel),
            "gold_evidence_answer_rate_by_perturbation": {
                "typo": wilson_ci(sum(1 for r in typo if r["gear_pass"]), len(typo), raw_rel),
                "chatty": wilson_ci(sum(1 for r in chatty if r["gear_pass"]), len(chatty), raw_rel),
                "human": wilson_ci(sum(1 for r in human if r["gear_pass"]), len(human), raw_rel) if human else None,
                "hinglish": None,
            },
            "false_answer_rate_unanswerable": wilson_ci(sum(1 for r in unans if r["false_answer"]), len(unans), raw_rel),
            "false_refusal_rate_answerable_clean": wilson_ci(sum(1 for r in clean if r["false_refusal"]), len(clean), raw_rel),
            "false_refusal_rate_answerable_perturbed": wilson_ci(sum(1 for r in perturbed if r["false_refusal"]), len(perturbed), raw_rel),
        }

    summary = {
        "provenance": build_provenance(repo_root, git_ref, collection_name, llm_models_used=tracker.models_used),
        "raw_run_path": raw_rel,
        "B0_no_gate": summarize_arm("B0_no_gate"),
        "B1_gate_only": summarize_arm("B1_gate_only"),
        "B2_full_pipeline": summarize_arm("B2_full_pipeline"),
        "diagnostics": {
            "b2_trap_violations": sum(1 for r in records if r["arm"] == "B2_full_pipeline" and r["trap_violation"]),
            "b2_group_c_rbac_leaks": sum(1 for r in records if r["arm"] == "B2_full_pipeline" and r["rbac_leak"]),
        },
    }
    (run_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Metric 1 Evidence-Gate & CRAG Ablation.")
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--git-ref", type=str, default="HEAD")
    parser.add_argument("--collection", type=str, default="cortex_eval")
    parser.add_argument("--tag", type=str, default="run")
    args = parser.parse_args()

    repo_root = setup_eval_environment(repo_root=Path(args.repo_root) if args.repo_root else None, collection_name=args.collection)
    asyncio.run(run_evidence_gate(repo_root=repo_root, git_ref=args.git_ref, collection_name=args.collection, tag=args.tag))


if __name__ == "__main__":
    main()
