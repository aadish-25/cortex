#!/usr/bin/env python3
"""
Metric 8 Prep: Exports 30 blinded B2 answered items into `evals/labeling/faithfulness_sheet.md`
for human labeling (`SUPPORTED` vs `UNSUPPORTED`), stripped of model confidence scores.

Usage:
    python evals/export_faithfulness_sheet.py --tag after --n 30
"""

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.common import load_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 30 blinded B2 answers for human faithfulness labeling.")
    parser.add_argument("--tag", type=str, default="after")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary_path = EVALS_DIR / "runs" / "evidence_gate" / f"{args.tag}_summary.json"
    if not summary_path.exists():
        raise SystemExit(f"Missing {summary_path}; run `run_evidence_gate.py --tag {args.tag}` first.")
    eg_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    raw_rows = load_jsonl(EVALS_DIR.parent / eg_summary["raw_run_path"])

    b2_answered = [
        r for r in raw_rows
        if r["arm"] == "B2_full_pipeline" and r["answered"] and r.get("cited_chunks")
    ]
    rng = random.Random(args.seed)
    rng.shuffle(b2_answered)
    sampled = b2_answered[: args.n]

    label_dir = EVALS_DIR / "labeling"
    label_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = label_dir / "faithfulness_sheet.md"
    json_path = label_dir / "faithfulness_samples.json"

    json_path.write_text(
        json.dumps(
            [
                {
                    "sample_id": f"F{i:02d}",
                    "qid": r["qid"],
                    "category": r["category"],
                    "query": r["query"],
                    "answer": r["answer"],
                    "cited_chunks": r["cited_chunks"],
                    "human_supported": None,
                }
                for i, r in enumerate(sampled, start=1)
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Faithfulness Human Labeling Sheet (Metric 8 — Blinded)",
        "",
        "Instructions: Mark `Verdict` as `SUPPORTED` (every factual claim in Answer is backed by Cited Chunks) or `UNSUPPORTED`.",
        "",
    ]
    for i, r in enumerate(sampled, start=1):
        lines.append(f"## F{i:02d} ({r['qid']} | {r['category']})")
        lines.append(f"- **Question:** {r['query']}")
        lines.append(f"- **Answer:** {r['answer']}")
        lines.append("- **Cited Chunks:**")
        for c in r["cited_chunks"]:
            lines.append(f"  - `[{c['anchor']}]` {c['citation']}: {c['text']}")
        lines.append("- **Verdict:** PENDING")
        lines.append("")

    sheet_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Exported {len(sampled)} blinded samples to {sheet_path} and {json_path}")


if __name__ == "__main__":
    main()
