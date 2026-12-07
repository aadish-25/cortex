#!/usr/bin/env python3
"""
Metric 8: Calibrated Cross-Provider Faithfulness Evaluation.

Runs ONLY after user hand-labels the 30 samples in `evals/labeling/faithfulness_sheet.md`
(switching PENDING -> SUPPORTED / UNSUPPORTED).
Uses Gemini (`preferred_provider="gemini"`) — strictly different provider from Groq generator.

Usage:
    python evals/run_faithfulness_judge.py --tag after
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List

from pydantic import BaseModel, Field

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.env import setup_eval_environment  # noqa: E402
from evals.llm_cache import install_cached_llm  # noqa: E402
from evals.stats import wilson_ci  # noqa: E402


class FaithfulnessVerdict(BaseModel):
    supported: bool = Field(description="True if every factual claim in the answer is directly supported by the cited chunks")
    reason: str = Field(description="Short factual justification citing chunk numbers")


def parse_human_sheet(sheet_path: Path) -> Dict[str, bool]:
    verdicts: Dict[str, bool] = {}
    current_id = ""
    for line in sheet_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^##\s+(F\d+)\s+", line)
        if m:
            current_id = m.group(1)
        elif line.startswith("- **Verdict:**") and current_id:
            val = line.split("**Verdict:**", 1)[1].strip().upper()
            if val == "SUPPORTED":
                verdicts[current_id] = True
            elif val == "UNSUPPORTED":
                verdicts[current_id] = False
            elif val == "PENDING":
                raise RuntimeError(f"Human label still PENDING on {current_id} in {sheet_path}!")
    return verdicts


def cohens_kappa(human: List[bool], judge: List[bool]) -> float:
    n = len(human)
    if n == 0:
        return 0.0
    tp = sum(1 for h, j in zip(human, judge) if h and j)
    tn = sum(1 for h, j in zip(human, judge) if not h and not j)
    fp = sum(1 for h, j in zip(human, judge) if not h and j)
    fn = sum(1 for h, j in zip(human, judge) if h and not j)
    po = (tp + tn) / n
    p_yes = ((tp + fp) / n) * ((tp + fn) / n)
    p_no = ((tn + fn) / n) * ((tn + fp) / n)
    pe = p_yes + p_no
    if abs(1.0 - pe) < 1e-9:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


async def judge_answer(query: str, answer: str, cited_chunks: List[Dict[str, Any]]) -> FaithfulnessVerdict:
    from backend.services.orchestration.llm_service import llm_service

    ev_text = "\n".join(f"[{c['anchor']}] {c['citation']}: {c['text']}" for c in cited_chunks)
    sys_p = (
        "You are a strict factual verification judge. Compare the assistant Answer strictly against "
        "the Cited Chunks. Return supported=true ONLY if every factual claim, number, condition, and "
        "entity in Answer is explicitly substantiated by Cited Chunks."
    )
    user_p = f"Question: {query}\n\nCited Chunks:\n{ev_text}\n\nAssistant Answer:\n{answer}"
    res = await llm_service.generate_structured(
        prompt=user_p,
        response_model=FaithfulnessVerdict,
        system_prompt=sys_p,
        temperature=0.0,
    )
    if res is None:
        raise RuntimeError(f"Gemini faithfulness judge returned null response for query: {query[:80]!r}")
    return res


async def run_judge(tag: str) -> Dict[str, Any]:
    from backend.core.config import settings
    from evals.common import build_provenance, load_jsonl

    settings.GEMINI_MODELS = [
        "gemini/gemini-flash-lite-latest",
        "gemini/gemini-3.1-flash-lite-preview",
        "gemini/gemini-2.5-flash",
    ]
    label_dir = EVALS_DIR / "labeling"
    sheet_path = label_dir / "faithfulness_sheet.md"
    samples_path = label_dir / "faithfulness_samples.json"
    human_map = parse_human_sheet(sheet_path)
    if len(human_map) < 30:
        raise RuntimeError(f"Expected >= 30 human labels, found {len(human_map)}")

    tracker = install_cached_llm(preferred_provider="gemini", strict_provider=True)
    cal_samples = json.loads(samples_path.read_text(encoding="utf-8"))

    # 1. Judge the 30 human-labeled samples
    human_bools: List[bool] = []
    judge_bools: List[bool] = []
    cal_records: List[Dict[str, Any]] = []
    for s in cal_samples:
        sid = s["sample_id"]
        verdict = await judge_answer(s["query"], s["answer"], s["cited_chunks"])
        h_val = human_map[sid]
        human_bools.append(h_val)
        judge_bools.append(verdict.supported)
        cal_records.append({
            "kind": "human_calibration",
            "sample_id": sid,
            "qid": s["qid"],
            "human_supported": h_val,
            "judge_supported": verdict.supported,
            "agree": h_val == verdict.supported,
            "reason": verdict.reason,
        })

    # 2. Score all B2 answered TEST items
    eg_summary = json.loads((EVALS_DIR / "runs" / "evidence_gate" / f"{tag}_summary.json").read_text(encoding="utf-8"))
    raw_rows = load_jsonl(EVALS_DIR.parent / eg_summary["raw_run_path"])
    b2_answered = [r for r in raw_rows if r["arm"] == "B2_full_pipeline" and r["answered"] and r.get("cited_chunks")]

    test_records: List[Dict[str, Any]] = []
    supported_cnt = 0
    for r in b2_answered:
        v = await judge_answer(r["query"], r["answer"], r["cited_chunks"])
        if v.supported:
            supported_cnt += 1
        test_records.append({
            "kind": "test_answered",
            "qid": r["qid"],
            "category": r["category"],
            "judge_supported": v.supported,
            "reason": v.reason,
        })

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = EVALS_DIR / "runs" / "faithfulness"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_raw = out_dir / f"{tag}_{ts}.jsonl"
    out_rel = f"evals/runs/faithfulness/{tag}_{ts}.jsonl"
    out_raw.write_text("\n".join(json.dumps(x) for x in (cal_records + test_records)) + "\n", encoding="utf-8")

    agree_k = sum(1 for h, j in zip(human_bools, judge_bools) if h == j)
    gen_models = eg_summary["provenance"].get("llm_models_used") or ["groq/qwen/qwen3.8-27b"]
    summary = {
        "provenance": build_provenance(EVALS_DIR.parent, "HEAD", "cortex_eval", llm_models_used=tracker.models_used),
        "generator_model": gen_models[0],
        "judge_model": ", ".join(tracker.models_used) if tracker.models_used else "gemini/gemini-flash-lite-latest",
        "human_labeled_n": len(human_map),
        "judge_vs_human_exact_agreement": wilson_ci(agree_k, len(human_map), out_rel),
        "judge_vs_human_cohens_kappa": cohens_kappa(human_bools, judge_bools),
        "claim_support_rate_test": wilson_ci(supported_cnt, len(b2_answered), out_rel),
    }
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Metric 8 Cross-Provider Calibrated Faithfulness Judge.")
    parser.add_argument("--tag", type=str, default="after")
    args = parser.parse_args()
    setup_eval_environment(collection_name="cortex_eval")
    asyncio.run(run_judge(args.tag))


if __name__ == "__main__":
    main()
