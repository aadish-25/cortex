#!/usr/bin/env python3
"""
Metric 6: CRAG Overhead Analysis (0 extra LLM calls).

Derived directly from Metric 1 `B2_full_pipeline` JSONL telemetry written by `run_evidence_gate.py`.

Usage:
    python evals/run_crag_overhead.py --tag after
    python evals/run_crag_overhead.py --tag before
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.common import load_jsonl  # noqa: E402
from evals.stats import latency_summary, wilson_ci  # noqa: E402


def compute_crag_overhead(tag: str) -> Dict[str, Any]:
    eg_dir = EVALS_DIR / "runs" / "evidence_gate"
    summary_path = eg_dir / f"{tag}_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}; run `run_evidence_gate.py --tag {tag}` first.")
    eg_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    eg_raw_rel = eg_summary["raw_run_path"]
    eg_raw = EVALS_DIR.parent / eg_raw_rel

    b2_rows = [r for r in load_jsonl(eg_raw) if r["arm"] == "B2_full_pipeline"]
    triggered = [r for r in b2_rows if r.get("crag_rewrite_ran") or float(r.get("crag_latency_ms") or 0.0) > 0.0]
    upgraded = [r for r in triggered if str(r.get("confidence") or "").upper() == "HIGH"]

    latencies = [float(r["crag_latency_ms"]) for r in triggered] or [0.0]
    extra_calls_list = [int(r.get("retrieval_llm_calls") or 0) for r in triggered]
    extra_calls_total = sum(extra_calls_list)
    extra_calls_mean = round(extra_calls_total / len(triggered), 4) if triggered else 0.0

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = EVALS_DIR / "runs" / "crag_overhead"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_raw = out_dir / f"{tag}_{ts}.jsonl"
    out_rel = f"evals/runs/crag_overhead/{tag}_{ts}.jsonl"
    out_raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in triggered) + "\n", encoding="utf-8")

    summary = {
        "provenance": eg_summary["provenance"],
        "triggered_fraction": wilson_ci(len(triggered), len(b2_rows), out_rel),
        "upgrade_to_high_rate": wilson_ci(len(upgraded), max(1, len(triggered)), out_rel),
        "extra_latency_on_crag_path": latency_summary(latencies, repeats=1, raw_run_path=out_rel, n_queries=max(1, len(triggered))),
        "extra_llm_calls_mean": extra_calls_mean,
        "extra_llm_calls_total": extra_calls_total,
    }
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Metric 6 CRAG Overhead from B2 telemetry.")
    parser.add_argument("--tag", type=str, required=True)
    args = parser.parse_args()
    compute_crag_overhead(args.tag)


if __name__ == "__main__":
    main()
