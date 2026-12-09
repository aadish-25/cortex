"""
How often does Qwen on Groq return planner JSON that fails, per request style?

Sends the real planner prompt (same system prompt and user block the planner builds) for a fixed
sample of queries to one model in several request styles, one call each, no retries, and records
whether the reply parsed and validated against LLMExecutionPlan: first as returned, then after
the local JSON repair step. Planner only; nothing else runs.

Modes:
  current     response_format built from the Pydantic model (what the planner sent before)
  flat        response_format with the flattened schema (no $defs, no descriptions, small required core)
  tool        forced function call whose parameters are the flattened schema
  flat_think  flat, plus reasoning_effort=low with hidden reasoning

    uv run python evals/run_planner_json_modes.py --sample 30 --modes current,flat,tool
Results go to evals/runs/planner_json_modes/ (git-ignored).
"""

import argparse
import asyncio
import collections
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.env import setup_eval_environment  # noqa: E402

setup_eval_environment(collection_name="cortex_eval")

from evals.run_planner_equivalence import load_cases  # noqa: E402

OUT_DIR = ROOT / "evals" / "runs" / "planner_json_modes"


def sample_cases(n: int, seed: int = 7) -> List[Dict[str, Any]]:
    """Half security, half retrieval, spread across categories, fixed seed."""
    rng = random.Random(seed)
    by_cat: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in load_cases():
        by_cat[(c["set"], c["category"])].append(c)
    for v in by_cat.values():
        rng.shuffle(v)
    out: List[Dict[str, Any]] = []
    cats = sorted(by_cat)
    i = 0
    while len(out) < n and any(by_cat.values()):
        bucket = by_cat[cats[i % len(cats)]]
        if bucket:
            out.append(bucket.pop())
        i += 1
    return out


def build_messages(case: Dict[str, Any]) -> List[Dict[str, str]]:
    from backend.models.chat import ChatMessage, ChatRole
    from backend.services.orchestration.query_planner import (
        PLANNER_HISTORY_TOKEN_BUDGET,
        PLANNER_SYSTEM_PROMPT,
        format_conversation_history,
    )

    history = [
        ChatMessage(role=ChatRole.ASSISTANT if t["role"] == "assistant" else ChatRole.USER, content=t["content"])
        for t in case["history"]
    ]
    block = format_conversation_history(history, summary=case["summary"], max_tokens=PLANNER_HISTORY_TOKEN_BUDGET)
    history_section = f"<conversation>\n{block}\n</conversation>\n\n" if block else ""
    prompt = f"Authenticated role: {case['role']}\n\n{history_section}<latest_message>\n{case['query']}\n</latest_message>\n"
    return [{"role": "system", "content": PLANNER_SYSTEM_PROMPT}, {"role": "user", "content": prompt}]


async def call(mode: str, model: str, key: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
    import litellm
    from backend.services.orchestration.structured_output import flat_schema, parse_structured_reply
    from backend.services.orchestration.query_planner import LLMExecutionPlan

    kwargs: Dict[str, Any] = {"model": model, "api_key": key, "messages": messages, "temperature": 0.0, "timeout": 30}
    schema = flat_schema(LLMExecutionPlan)
    if mode == "current":
        kwargs["response_format"] = LLMExecutionPlan
    elif mode in ("flat", "flat_think"):
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "LLMExecutionPlan", "schema": schema}}
    elif mode == "tool":
        kwargs["tools"] = [{"type": "function", "function": {"name": "LLMExecutionPlan", "parameters": schema}}]
        kwargs["tool_choice"] = {"type": "function", "function": {"name": "LLMExecutionPlan"}}
    if mode == "flat_think":
        kwargs["reasoning_effort"] = "low"
        kwargs["reasoning_format"] = "hidden"

    rec: Dict[str, Any] = {"mode": mode}
    t0 = time.perf_counter()
    raw = ""
    try:
        resp = await litellm.acompletion(**kwargs)
        msg = resp.choices[0].message
        if mode == "tool" and getattr(msg, "tool_calls", None):
            raw = msg.tool_calls[0].function.arguments or ""
        else:
            raw = msg.content or ""
        rec["api_ok"] = True
        rec["prompt_tokens"] = getattr(resp.usage, "prompt_tokens", 0)
    except Exception as exc:
        rec["api_ok"] = False
        text = str(exc)
        rec["error_code"] = next((c for c in ("json_validate_failed", "tool_use_failed", "rate_limit") if c in text.lower() or c in text), "other")
        raw = _failed_generation(exc)
        rec["error"] = text[:400]
    rec["ms"] = round((time.perf_counter() - t0) * 1000)
    rec["raw"] = raw[:2000]

    try:
        LLMExecutionPlan.model_validate_json(raw)
        rec["valid_as_returned"] = rec["api_ok"]
    except Exception:
        rec["valid_as_returned"] = False
    parsed = parse_structured_reply(raw, LLMExecutionPlan) if raw else None
    rec["valid_after_repair"] = parsed is not None
    rec["empty_plan"] = parsed is not None and not parsed.tasks
    return rec


def _failed_generation(exc: Exception) -> str:
    from backend.services.orchestration.structured_output import failed_generation_text

    return failed_generation_text(exc) or ""


async def run(sample: int, modes: List[str], model: str, concurrency: int) -> None:
    from dotenv import dotenv_values

    keys = [k.strip() for k in (dotenv_values(ROOT / ".env").get("GROQ_API_KEYS") or "").split(",") if k.strip()]
    cases = sample_cases(sample)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"json_modes_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    sem = asyncio.Semaphore(concurrency)
    records: List[Dict[str, Any]] = []
    turn = 0

    async def one(case: Dict[str, Any], mode: str) -> None:
        nonlocal turn
        async with sem:
            key = keys[turn % len(keys)]
            turn += 1
            rec = await call(mode, model, key, build_messages(case))
            if rec.get("error_code") == "rate_limit":
                await asyncio.sleep(20)
                rec = await call(mode, model, keys[turn % len(keys)], build_messages(case))
            rec.update(key=case["key"], query=case["query"])
            records.append(rec)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(c, m) for c in cases for m in modes))
    print(json.dumps(summarize(records), indent=2))
    print(f"results: {path}")


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mode in sorted({r["mode"] for r in records}):
        rs = [r for r in records if r["mode"] == mode and r.get("error_code") != "rate_limit"]
        n = len(rs)
        out[mode] = {
            "calls": n,
            "valid_as_returned": sum(r["valid_as_returned"] for r in rs),
            "valid_after_repair": sum(r["valid_after_repair"] for r in rs),
            "failed_after_repair": sum(not r["valid_after_repair"] for r in rs),
            "empty_plans": sum(r["empty_plan"] for r in rs),
            "api_errors": dict(collections.Counter(r.get("error_code") for r in rs if not r["api_ok"])),
            "median_ms": sorted(r["ms"] for r in rs)[n // 2] if n else 0,
            "rate_limited_skipped": sum(1 for r in records if r["mode"] == mode and r.get("error_code") == "rate_limit"),
        }
    return out


async def run_gateway(sample: int, model: str) -> None:
    """The real path: llm_service.generate_structured pinned to one model, with its repair and
    retries. Counts HTTP requests per query, so 1.00 means no query needed a second request."""
    import litellm
    from dotenv import dotenv_values
    from backend.core.config import settings
    from backend.services.orchestration.llm_service import KeyPool, llm_service
    from backend.services.orchestration.query_planner import LLMExecutionPlan, PLANNER_SYSTEM_PROMPT

    settings.LLM_FAILOVER_ON_RATE_LIMIT = False
    settings.PLANNER_MODELS = [model]
    env = dotenv_values(ROOT / ".env")
    llm_service.groq_pool = KeyPool("Groq", env.get("GROQ_API_KEYS") or settings.GROQ_API_KEYS, settings.GROQ_API_KEY)
    llm_service.openrouter_pool = KeyPool("OpenRouter", "", "")
    llm_service.gemini_pool = KeyPool("Gemini", "", "")
    pinned = llm_service._ordered_models
    llm_service._ordered_models = lambda m, role: [e for e in pinned(m, role) if e[2] == model]

    requests = [0]
    real = litellm.acompletion

    async def counting(*a, **kw):
        requests[0] += 1
        return await real(*a, **kw)

    litellm.acompletion = counting
    ok = fail = reqs = 0
    for case in sample_cases(sample):
        msgs = build_messages(case)
        before = requests[0]
        try:
            plan = await llm_service.generate_structured(prompt=msgs[1]["content"], response_model=LLMExecutionPlan,
                                                         system_prompt=PLANNER_SYSTEM_PROMPT, role="planner", temperature=0.0)
        except Exception:
            plan = None
        reqs += requests[0] - before
        ok += bool(plan and plan.tasks)
        fail += not (plan and plan.tasks)
    n = ok + fail
    print(json.dumps({"queries": n, "got_a_plan": ok, "no_plan": fail, "http_requests": reqs,
                      "requests_per_query": round(reqs / n, 2) if n else 0}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=30)
    ap.add_argument("--modes", default="current,flat,tool,flat_think")
    ap.add_argument("--model", default="groq/qwen/qwen3.8-27b")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--gateway", action="store_true", help="run the real generate_structured path instead of raw modes")
    ap.add_argument("--summarize", help="print the summary of an existing results .jsonl")
    args = ap.parse_args()
    if args.summarize:
        recs = [json.loads(l) for l in Path(args.summarize).read_text(encoding="utf-8").splitlines() if l.strip()]
        print(json.dumps(summarize(recs), indent=2))
        return
    if args.gateway:
        asyncio.run(run_gateway(args.sample, args.model))
        return
    asyncio.run(run(args.sample, args.modes.split(","), args.model, args.concurrency))


if __name__ == "__main__":
    main()
