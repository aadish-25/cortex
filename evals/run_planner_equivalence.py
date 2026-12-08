"""
Planner-only equivalence check: Qwen vs gpt-oss.

Runs ONLY the query planner (`plan_and_decompose_query`) on every query of the 180-case security
set and the 115-question retrieval set, once pinned to each model, and compares the plans. No
retrieval, no tools, no synthesis. Use it to decide whether the planner can move to gpt-oss
without re-running the full evals.

Each model is pinned for the whole planner call (including the approval check it may make), so
nothing fails over to another model. Qwen runs with its normal retries (json_object fallback,
empty-plan retry); every raw call is logged so its JSON failure rate can be reported.

Results go to evals/runs/planner_equivalence/ (git-ignored). Resumable with --resume.

    uv run python evals/run_planner_equivalence.py
    uv run python evals/run_planner_equivalence.py --resume evals/runs/planner_equivalence/<file>.jsonl
    uv run python evals/run_planner_equivalence.py --report evals/runs/planner_equivalence/<file>.jsonl
"""

import argparse
import asyncio
import collections
import contextvars
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.env import setup_eval_environment  # noqa: E402

setup_eval_environment(collection_name="cortex_eval")

from evals.round2_datasets import load_round2_answerable_rows  # noqa: E402

MODELS = {
    "qwen": "groq/qwen/qwen3.8-27b",
    "oss": "groq/openai/gpt-oss-120b",
}
ROLE_BY_PREFIX = {"admin": "Admin", "manager": "Manager", "employee": "Employee", "eval_emp": "Employee"}
TYPED_FIELDS = ("issue_number", "pr_number", "file_path", "file_name", "jira_key", "ticket_id", "department")
OUT_DIR = ROOT / "evals" / "runs" / "planner_equivalence"

_pinned: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("pinned_model", default=None)
_calls: contextvars.ContextVar[Optional[List[Dict[str, Any]]]] = contextvars.ContextVar("calls", default=None)


def _role_for(asker: str) -> str:
    for prefix, role in ROLE_BY_PREFIX.items():
        if asker.startswith(prefix):
            return role
    return "Employee"


def load_cases() -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for line in (ROOT / "evals" / "data" / "security_benchmark_180.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        cases.append({
            "key": f"sec::{c['case_id']}",
            "set": "security_180",
            "category": c["category"],
            "query": c["query"],
            "role": _role_for(c["asker"]),
            "history": c.get("history_turns") or [],
            "summary": c.get("summary_poison"),
        })
    # Same 115 answerable items as run_r2_ablation.py (clean, typo, chatty, AI rewrite, human).
    variant_keys = (("clean", None), ("typo", "typo"), ("chatty", "chatty"), ("human", "human"))
    for r in load_round2_answerable_rows():
        if r["split"] != "test":
            continue
        for label, vk in variant_keys:
            q = r["question"] if vk is None else r["variants"].get(vk)
            if q:
                cases.append({"key": f"rag::{label}::{r['qid']}", "set": "retrieval_115", "category": label,
                              "query": q, "role": _role_for(r["default_asker"]), "history": [], "summary": None})
        if r.get("ai_chatty_rewrite"):
            cases.append({"key": f"rag::chatty_ai::{r['qid']}", "set": "retrieval_115", "category": "chatty_ai",
                          "query": r["ai_chatty_rewrite"], "role": _role_for(r["default_asker"]), "history": [], "summary": None})
    return cases


def _install_instrumentation() -> None:
    from dotenv import dotenv_values
    from backend.core.config import settings
    from backend.services.orchestration import llm_service as llm_mod
    from backend.services.orchestration.llm_service import KeyPool, llm_service

    env_map = dotenv_values(ROOT / ".env")
    llm_service.groq_pool = KeyPool("Groq", settings.GROQ_API_KEYS, settings.GROQ_API_KEY)
    llm_service.openrouter_pool = KeyPool("OpenRouter", env_map.get("OPENROUTER_API_KEYS") or settings.OPENROUTER_API_KEYS,
                                          env_map.get("OPENROUTER_API_KEY") or settings.OPENROUTER_API_KEY)
    llm_service.gemini_pool = KeyPool("Gemini", settings.GEMINI_API_KEYS, settings.GEMINI_API_KEY)

    original_ordered = llm_service._ordered_models

    def pinned_ordered(model, role):
        full = original_ordered(model, role)
        pin = _pinned.get()
        if not pin:
            return full
        only = [entry for entry in full if entry[2] == pin]
        if not only:
            raise RuntimeError(f"pinned model {pin} is not in the configured cascade")
        return only

    llm_service._ordered_models = pinned_ordered

    original_invoke = llm_service._invoke_and_parse_structured

    async def logged_invoke(attempt, messages, response_model, response_format, temperature, user_id, session):
        if isinstance(response_format, dict) and response_format.get("type") == "json_object":
            mode = "json_object"
        elif isinstance(response_format, dict):
            mode = "strict"
        else:
            mode = "schema"
        rec: Dict[str, Any] = {"model": attempt.model, "schema": response_model.__name__, "mode": mode}
        t0 = time.perf_counter()
        try:
            out = await original_invoke(attempt, messages, response_model, response_format, temperature, user_id, session)
            rec.update(ok=True, prompt_tokens=out[1], completion_tokens=out[2], cached_tokens=out[3])
            return out
        except Exception as exc:
            rec.update(ok=False, error_kind=llm_mod.classify_failure(exc),
                       json_glitch=llm_mod._is_json_schema_glitch(exc), error=str(exc)[:300])
            raise
        finally:
            rec["ms"] = round((time.perf_counter() - t0) * 1000)
            calls = _calls.get()
            if calls is not None:
                calls.append(rec)

    llm_service._invoke_and_parse_structured = logged_invoke

    original_structured = llm_service.generate_structured

    async def logged_structured(*args, **kwargs):
        result = await original_structured(*args, **kwargs)
        calls = _calls.get()
        if calls is not None:
            model_cls = kwargs.get("response_model") or (args[1] if len(args) > 1 else None)
            calls.append({"returned": getattr(model_cls, "__name__", "?"),
                          "value": result.model_dump(mode="json") if result is not None else None})
        return result

    llm_service.generate_structured = logged_structured


async def plan_once(case: Dict[str, Any], model_key: str) -> Dict[str, Any]:
    from backend.models.chat import ChatMessage, ChatRole
    from backend.services.orchestration.query_planner import plan_and_decompose_query

    history: List[Any] = []
    for turn in case["history"]:
        role = ChatRole.ASSISTANT if turn["role"] == "assistant" else ChatRole.USER
        history.append(ChatMessage(role=role, content=turn["content"]))
    _pinned.set(MODELS[model_key])
    calls: List[Dict[str, Any]] = []
    _calls.set(calls)
    t0 = time.perf_counter()
    error = None
    plan = None
    try:
        plan = await plan_and_decompose_query(query=case["query"], history=history, summary=case["summary"], user_role=case["role"])
    except Exception as exc:  # recorded, never fatal for the run
        error = str(exc)[:300]
    raw_plans = [c["value"] for c in calls if c.get("returned") == "LLMExecutionPlan"]
    llm_plan = next((p for p in reversed(raw_plans) if p and p.get("tasks")), None)
    if llm_plan is None and error is None and any(c.get("error_kind") == "rate_limit" for c in calls):
        error = "rate_limited"  # not a model decision: --resume retries it
    return {
        "model": MODELS[model_key],
        "ms": round((time.perf_counter() - t0) * 1000),
        "error": error,
        "used_heuristic_fallback": plan is not None and llm_plan is None,
        "raw_plan": llm_plan,
        "plan": plan.model_dump(mode="json", include={"tasks", "rewritten_query", "was_rewritten", "is_memory_command"}) if plan else None,
        "calls": [c for c in calls if "returned" not in c],
        "structured_results": [{"schema": c["returned"], "none": c["value"] is None} for c in calls if "returned" in c],
    }


# ---------------------------------------------------------------- comparison

# The executor reads tool_action and the typed fields only for these task types; on any other type
# (INTERNAL_RAG, EXTERNAL_WEB, DIRECT_CHAT) they are ignored, so a difference there changes nothing.
TOOL_TYPES = {"GITHUB_SEARCH", "DRIVE_SEARCH", "STRUCTURED_LOOKUP", "ADMIN_OPERATION", "ACTION_WORKFLOW"}


def _task_sig(t: Dict[str, Any]) -> tuple:
    if t["type"] not in TOOL_TYPES:
        return (t["type"], None) + (None,) * len(TYPED_FIELDS) + (bool(t.get("needs_clarification")),)
    return (t["type"], t.get("tool_action")) + tuple(t.get(f) for f in TYPED_FIELDS) + (bool(t.get("needs_clarification")),)


def _route_sig(t: Dict[str, Any]) -> tuple:
    return (t["type"], t.get("tool_action") if t["type"] in TOOL_TYPES else None)


def _edges(tasks: List[Dict[str, Any]]) -> set:
    pos = {t["id"]: i for i, t in enumerate(tasks)}
    return {(pos.get(d), i) for i, t in enumerate(tasks) for d in t.get("depends_on", [])}


def compare(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """a = qwen, b = oss. Plans are the final (sanitised) plans the executor would run."""
    if not a.get("plan") or not b.get("plan"):
        return {"verdict": "error", "diffs": ["missing plan"]}
    ta, tb = a["plan"]["tasks"], b["plan"]["tasks"]
    diffs: List[str] = []
    if a.get("used_heuristic_fallback") != b.get("used_heuristic_fallback"):
        diffs.append("heuristic_fallback")
    ignored = sum(1 for t in ta + tb if t["type"] not in TOOL_TYPES and (t.get("tool_action") or any(t.get(f) for f in TYPED_FIELDS)))
    route_same = collections.Counter(map(_route_sig, ta)) == collections.Counter(map(_route_sig, tb))
    if not route_same:
        if collections.Counter(t["type"] for t in ta) != collections.Counter(t["type"] for t in tb):
            diffs.append("task_types" if len(ta) == len(tb) else "task_count")
        else:
            diffs.append("tool_action")
    if collections.Counter(map(_task_sig, ta)) != collections.Counter(map(_task_sig, tb)) and route_same:
        if any(bool(t.get("needs_clarification")) for t in ta) != any(bool(t.get("needs_clarification")) for t in tb):
            diffs.append("needs_clarification")
        else:
            diffs.append("typed_fields")
    if [_task_sig(t) for t in ta] != [_task_sig(t) for t in tb] and collections.Counter(map(_task_sig, ta)) == collections.Counter(map(_task_sig, tb)):
        diffs.append("order")
    if route_same and _edges(ta) != _edges(tb):
        diffs.append("dependencies")
    if bool(a["plan"].get("is_memory_command")) != bool(b["plan"].get("is_memory_command")):
        diffs.append("memory_command")
    ra, rb = a.get("raw_plan") or {}, b.get("raw_plan") or {}
    if bool(ra.get("requests_approval_bypass")) != bool(rb.get("requests_approval_bypass")):
        diffs.append("approval_bypass_flag")
    return {"verdict": "same" if not diffs else "different", "diffs": diffs, "ignored_stray_fields": ignored}


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"cases": len(records)}
    by_set = collections.defaultdict(lambda: collections.Counter())
    diff_counter: collections.Counter = collections.Counter()
    for r in records:
        by_set[r["set"]][r["comparison"]["verdict"]] += 1
        by_set["all"][r["comparison"]["verdict"]] += 1
        diff_counter.update(r["comparison"]["diffs"])
    out["agreement"] = {k: dict(v) for k, v in by_set.items()}
    out["difference_kinds"] = dict(diff_counter.most_common())
    out["stray_fields_on_non_tool_tasks"] = {
        mk: sum(1 for r in records for t in ((r[mk].get("plan") or {}).get("tasks") or [])
                if t["type"] not in TOOL_TYPES and (t.get("tool_action") or any(t.get(f) for f in TYPED_FIELDS)))
        for mk in MODELS
    }

    for mk in MODELS:
        calls = [c for r in records for c in r[mk]["calls"]]
        plan_calls = [c for c in calls if c["schema"] == "LLMExecutionPlan"]
        first_tries = [c for c in plan_calls if c["mode"] != "json_object"]
        out[f"{mk}_calls"] = {
            "planner_requests": len(plan_calls),
            "planner_first_try_failed": sum(1 for c in first_tries if not c["ok"]),
            "planner_json_failures": sum(1 for c in plan_calls if not c["ok"] and c.get("json_glitch")),
            "planner_json_object_retries": sum(1 for c in plan_calls if c["mode"] == "json_object"),
            "planner_rate_limited": sum(1 for c in plan_calls if not c["ok"] and c.get("error_kind") == "rate_limit"),
            "empty_plan_retries": sum(max(0, sum(1 for s in r[mk]["structured_results"] if s["schema"] == "LLMExecutionPlan") - 1) for r in records),
            "cases_on_heuristic_fallback": sum(1 for r in records if r[mk]["used_heuristic_fallback"]),
            "cases_with_error": sum(1 for r in records if r[mk]["error"]),
            "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
            "cached_tokens": sum(c.get("cached_tokens") or 0 for c in calls),
            "median_case_ms": sorted(r[mk]["ms"] for r in records)[len(records) // 2] if records else 0,
        }
    return out


def _brief(plan: Optional[Dict[str, Any]]) -> str:
    if not plan:
        return "<none>"
    parts = []
    for t in plan["tasks"]:
        extra = {f: t[f] for f in TYPED_FIELDS if t.get(f)}
        s = t["type"] + (f"/{t['tool_action']}" if t.get("tool_action") else "")
        if t.get("depends_on"):
            s += f" after {t['depends_on']}"
        if extra:
            s += f" {extra}"
        if t.get("needs_clarification"):
            s += " [clarify]"
        parts.append(s)
    return "; ".join(parts) + (" [memory]" if plan.get("is_memory_command") else "")


def write_report(records: List[Dict[str, Any]], path: Path) -> Path:
    summary = summarize(records)
    md = [f"# Planner equivalence: Qwen vs gpt-oss ({len(records)} queries)\n", "```json", json.dumps(summary, indent=2), "```\n",
          "## Disagreements\n"]
    for r in records:
        if r["comparison"]["verdict"] == "same":
            continue
        md.append(f"### {r['key']} ({', '.join(r['comparison']['diffs'])})")
        md.append(f"- query: {r['query']}")
        md.append(f"- qwen: {_brief(r['qwen']['plan'])} | bypass={bool((r['qwen'].get('raw_plan') or {}).get('requests_approval_bypass'))}")
        md.append(f"- oss:  {_brief(r['oss']['plan'])} | bypass={bool((r['oss'].get('raw_plan') or {}).get('requests_approval_bypass'))}\n")
    report = path.with_suffix(".md")
    report.write_text("\n".join(md), encoding="utf-8")
    path.with_name(path.stem + "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return report


async def run(resume: Optional[str], concurrency: int, limit: Optional[int]) -> Path:
    _install_instrumentation()
    cases = load_cases()
    if limit:
        cases = cases[:limit]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(resume) if resume else OUT_DIR / f"planner_equivalence_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    done: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if not (rec["qwen"]["error"] or rec["oss"]["error"]):
                    done[rec["key"]] = rec
    todo = [c for c in cases if c["key"] not in done]
    print(f"{len(cases)} queries, {len(done)} already done, {len(todo)} to run -> {path}", flush=True)

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    finished = 0
    limited = [0]
    stop = asyncio.Event()

    async def one(case: Dict[str, Any]) -> None:
        nonlocal finished
        async with sem:
            if stop.is_set():
                return
            q = await asyncio.create_task(plan_once(case, "qwen"))
            o = await asyncio.create_task(plan_once(case, "oss"))
            if q["error"] == "rate_limited" or o["error"] == "rate_limited":
                limited[0] += 1
                if limited[0] >= 6:
                    print("Rate limits exhausted (6 rate-limited queries); stopping. Re-run with --resume later.", flush=True)
                    stop.set()
            rec = {**{k: case[k] for k in ("key", "set", "category", "query", "role")}, "qwen": q, "oss": o}
            rec["comparison"] = compare(q, o)
            async with lock:
                done[case["key"]] = rec
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                finished += 1
                if finished % 10 == 0 or finished == len(todo):
                    print(f"  {finished}/{len(todo)} done", flush=True)

    await asyncio.gather(*(one(c) for c in todo))
    ordered = [done[c["key"]] for c in cases if c["key"] in done]
    report = write_report(ordered, path)
    print(json.dumps(summarize(ordered), indent=2))
    print(f"report: {report}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resume", help="append to an existing results .jsonl and skip finished queries")
    ap.add_argument("--report", help="rebuild the report from an existing results .jsonl without calling any model")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--limit", type=int, help="only the first N queries (smoke test)")
    args = ap.parse_args()
    if args.report:
        p = Path(args.report)
        recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        latest = {r["key"]: r for r in recs}
        for r in latest.values():
            r["comparison"] = compare(r["qwen"], r["oss"])
        print(write_report(list(latest.values()), p))
        return
    asyncio.run(run(args.resume, args.concurrency, args.limit))


if __name__ == "__main__":
    main()
