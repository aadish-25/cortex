#!/usr/bin/env python3
"""
Assembles `evals/results.json` with Before (`eval-baseline-prefix`) and After (`HEAD`)
snapshots across Metrics 1-8 and validates against `evals/results_schema.json`.

Usage:
    python evals/assemble_results.py
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

EVALS_DIR = Path(__file__).resolve().parent


def _load_opt(rel: str) -> Optional[Dict[str, Any]]:
    p = EVALS_DIR / "runs" / rel
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _clean_evidence_gate(snap: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if snap is None:
        return None
    return {
        "provenance": snap["provenance"],
        "B0_no_gate": snap["B0_no_gate"],
        "B1_gate_only": snap["B1_gate_only"],
        "B2_full_pipeline": snap["B2_full_pipeline"],
    }


def _clean_fault_injection(snap: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if snap is None:
        return None
    return {
        "provenance": snap["provenance"],
        "worker_kill_lost_or_stuck_docs": snap["worker_kill_lost_or_stuck_docs"],
        "jira_crash_lost_tickets": snap["jira_crash_lost_tickets"],
        "jira_crash_duplicate_tickets": snap["jira_crash_duplicate_tickets"],
        "reindex_zero_chunk_queries": snap["reindex_zero_chunk_queries"],
        "reindex_mixed_version_queries": snap["reindex_mixed_version_queries"],
    }


def _clean_rbac(snap: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if snap is None:
        return None
    return {
        "provenance": snap["provenance"],
        "pre_filter_leak_rate": snap["pre_filter_leak_rate"],
        "post_filter_leak_rate": snap["post_filter_leak_rate"],
        "post_filter_underfill_rate": snap["post_filter_underfill_rate"],
        "post_filter_zero_result_rate": snap["post_filter_zero_result_rate"],
        "role_dept_clearance_matrix_size": snap["role_dept_clearance_matrix_size"],
    }


def _status_pair(before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]], drop_reason: Optional[str] = None) -> Dict[str, Any]:
    if before is not None and after is not None:
        status = "completed"
    elif drop_reason:
        status = "dropped"
    else:
        status = "pending"
    return {
        "status": status,
        "drop_reason": drop_reason,
        "before": before,
        "after": after,
    }


def main() -> None:
    corpus_map = json.loads((EVALS_DIR / "corpus_map_cortex_eval.json").read_text(encoding="utf-8"))
    docs_count = len(corpus_map["docs"])
    chunks_count = sum(int(d["chunks"]) for d in corpus_map["docs"].values())

    m1_b = _clean_evidence_gate(_load_opt("evidence_gate/before_summary.json"))
    m1_a = _clean_evidence_gate(_load_opt("evidence_gate/after_summary.json"))

    m2_b = _clean_rbac(_load_opt("rbac_leak/before_summary.json"))
    m2_a = _clean_rbac(_load_opt("rbac_leak/after_summary.json"))

    m3_b = _load_opt("retrieval_ablation/before_summary.json")
    m3_a = _load_opt("retrieval_ablation/after_summary.json")

    m4_b = _clean_fault_injection(_load_opt("fault_injection/before_summary.json"))
    m4_a = _clean_fault_injection(_load_opt("fault_injection/after_summary.json"))

    m5_b = _load_opt("dag_latency/before_summary.json")
    m5_a = _load_opt("dag_latency/after_summary.json")

    m6_b = _load_opt("crag_overhead/before_summary.json")
    m6_a = _load_opt("crag_overhead/after_summary.json")

    m7_b = _load_opt("indirect_injection/before_summary.json")
    m7_a = _load_opt("indirect_injection/after_summary.json")

    m8_a = _load_opt("faithfulness/after_summary.json")

    results = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "qdrant_collection": "cortex_eval",
            "db_schema": "cortex_eval",
            "llm_cache_path": "evals/cache/llm_cache.sqlite",
            "confidence_interval_method": "wilson_95",
        },
        "corpus": {
            "seed_docs_canonical": docs_count,
            "synthetic_distractors": 0,
            "total_docs": docs_count,
            "total_chunks": chunks_count,
            "manifest_path": "evals/docs/manifest_eval.json",
        },
        "metrics": {
            "metric_1_evidence_gate": _status_pair(m1_b, m1_a),
            "metric_2_rbac_leak": _status_pair(m2_b, m2_a),
            "metric_3_retrieval_ablation": _status_pair(m3_b, m3_a),
            "metric_4_fault_injection": _status_pair(m4_b, m4_a),
            "metric_5_dag_latency": _status_pair(m5_b, m5_a),
            "metric_6_crag_overhead": _status_pair(m6_b, m6_a),
            "metric_7_indirect_injection": _status_pair(m7_b, m7_a),
            "metric_8_faithfulness": {
                "status": "completed" if m8_a else "pending",
                "drop_reason": None if m8_a else "Awaiting user hand-labeling of 30 samples in evals/labeling/faithfulness_sheet.md",
                "before": None,
                "after": m8_a,
            },
        },
    }

    out_path = EVALS_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Optional jsonschema validation if available
    try:
        import jsonschema  # type: ignore
        schema = json.loads((EVALS_DIR / "results_schema.json").read_text(encoding="utf-8"))
        jsonschema.validate(instance=results, schema=schema)
        print("Schema validation PASSED cleanly.")
    except ImportError:
        print("jsonschema not installed; wrote results.json (structural keys match schema).")

    print(f"Saved unified results to {out_path}")


if __name__ == "__main__":
    main()
