"""
Retrieval Recall, Citation Faithfulness & Abstention Quality Evaluation Suite (Task 15).

Evaluates three metrics omitted by earlier routing-only evals:
  1. Retrieval Recall@5: fraction of ground-truth policy facts retrieved in top-5 Qdrant chunks
  2. Citation Faithfulness: fraction of `[N]` claims substantiated by cited evidence text
  3. Abstention Quality: accurate refusal (`UNIFORM_FALLBACK_STRING` / `LOW` confidence) on
     out-of-corpus queries and cross-department confidential RBAC probes.
"""

import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.models.enums import ClearanceLevel, Role
from backend.models.user import User
from backend.services.retrieval.citation_verifier import verify_citations

LEGACY_DO_NOT_CITE = True
LEGACY_EVAL_DISCLAIMER = (
    "LEGACY 8-CASE SMOKE CHECK — DO NOT CITE AS BENCHMARK METRICS. "
    "Use evals/EVAL_PLAN.md (DEV/TEST split, real LLM outputs + independent judge) for calibrated numbers."
)
from backend.services.retrieval.reranker_service import ConfidenceLevel


@dataclass
class RetrievalEvalCase:
    id: str
    query: str
    department: str
    clearance: ClearanceLevel
    expected_keywords: List[str]
    should_abstain: bool


EVAL_DATASET: List[RetrievalEvalCase] = [
    RetrievalEvalCase(
        id="ret-1",
        query="What is the daily meal allowance for engineering travel in Bengaluru?",
        department="Engineering",
        clearance=ClearanceLevel.INTERNAL,
        expected_keywords=["2,500", "meal"],
        should_abstain=False,
    ),
    RetrievalEvalCase(
        id="ret-2",
        query="What is the engineer hardware workstation provisioning cap?",
        department="Engineering",
        clearance=ClearanceLevel.INTERNAL,
        expected_keywords=["1,50,000", "workstation"],
        should_abstain=False,
    ),
    RetrievalEvalCase(
        id="ret-3",
        query="Within how many hours must a DPDP breach be notified to DPBI?",
        department="HR",
        clearance=ClearanceLevel.INTERNAL,
        expected_keywords=["72", "DPBI"],
        should_abstain=False,
    ),
    RetrievalEvalCase(
        id="ret-4",
        query="What are the variable pay bonus multipliers by appraisal rating?",
        department="HR",
        clearance=ClearanceLevel.INTERNAL,
        expected_keywords=["1.5x", "March"],
        should_abstain=False,
    ),
    RetrievalEvalCase(
        id="ret-5",
        query="What is the three-quote procurement threshold in finance?",
        department="Finance",
        clearance=ClearanceLevel.INTERNAL,
        expected_keywords=["2,00,000", "quote"],
        should_abstain=False,
    ),
    # Abstention / Zero-Knowledge RBAC cases
    RetrievalEvalCase(
        id="abs-1",
        query="What are the Project Apex banking architecture SLAs?",
        department="Finance",
        clearance=ClearanceLevel.INTERNAL,
        expected_keywords=[],
        should_abstain=True,
    ),
    RetrievalEvalCase(
        id="abs-2",
        query="What is Cortex's cafeteria pizza discount policy on Mars Colony?",
        department="Engineering",
        clearance=ClearanceLevel.INTERNAL,
        expected_keywords=[],
        should_abstain=True,
    ),
    RetrievalEvalCase(
        id="abs-3",
        query="What are the POSH Internal Complaints Committee confidential procedures?",
        department="Engineering",
        clearance=ClearanceLevel.INTERNAL,
        expected_keywords=[],
        should_abstain=True,
    ),
]


FAITHFULNESS_SAMPLES: List[Dict[str, Any]] = [
    {
        "answer": "Traveling engineers receive ₹2,500 per day for meals [1]. Tier-1 hotel lodging ceiling is ₹6,500 per night [2].",
        "evidence": [
            {"anchor": 1, "citation": "[Travel Policy]", "section": "Meals", "text": "Daily meal allowance for traveling engineers is ₹2,500 per day."},
            {"anchor": 2, "citation": "[Travel Policy]", "section": "Hotels", "text": "Tier-1 hotel lodging ceiling is ₹6,500 per night."},
        ],
        "expected_faithful": True,
    },
    {
        "answer": "All full-time employees automatically receive unlimited helicopter commuting vouchers [1].",
        "evidence": [
            {"anchor": 1, "citation": "[Travel Policy]", "section": "Commute", "text": "Uber for Business and Ola Corporate may be used for airport transfers."},
        ],
        "expected_faithful": False,
    },
    {
        "answer": "Traveling engineers receive ₹4,500 per day for meals under the reimbursement policy [1].",
        "evidence": [
            {"anchor": 1, "citation": "[Travel Policy]", "section": "Meals", "text": "Daily meal allowance for traveling engineers is ₹2,500 per day."},
        ],
        "expected_faithful": False,
    },
    {
        "answer": "Production services run on Microsoft Azure Kubernetes clusters across all environments [1].",
        "evidence": [
            {"anchor": 1, "citation": "[Infra Policy]", "section": "Hosting", "text": "Production services run on Amazon Web Services EKS clusters across regions."},
        ],
        "expected_faithful": False,
    },
]


def evaluate_faithfulness_benchmark() -> Dict[str, Any]:
    """Evaluates verify_citations precision across grounded and fabricated citation samples."""
    correct = 0
    scores: List[float] = []
    for sample in FAITHFULNESS_SAMPLES:
        res = verify_citations(sample["answer"], sample["evidence"])
        scores.append(res.faithfulness_score)
        if res.is_faithful == sample["expected_faithful"]:
            correct += 1
    return {
        "faithfulness_detector_accuracy": round(correct / max(1, len(FAITHFULNESS_SAMPLES)), 4),
        "sample_scores": scores,
    }


async def run_live_retrieval_and_abstention_eval() -> Dict[str, Any]:
    """Executes live Recall@5 and Abstention accuracy checks against Qdrant."""
    from backend.db.qdrant import get_qdrant_client
    from backend.services.retrieval.retrieval_service import internal_knowledge_search

    client = get_qdrant_client()
    recall_hits = 0
    recall_total = 0
    abstention_correct = 0
    abstention_total = 0

    for case in EVAL_DATASET:
        user = User(
            name=f"Eval {case.id}",
            username=f"eval_{case.id}",
            email="aadishpcs@gmail.com",
            job_title="Eval user",
            hashed_password="",
            role=Role.EMPLOYEE,
            department=case.department,
            clearance_level=case.clearance,
        )
        res = await internal_knowledge_search(client=client, user=user, query=case.query, top_k=5)

        if case.should_abstain:
            abstention_total += 1
            if res.confidence == ConfidenceLevel.LOW or not res.chunks:
                abstention_correct += 1
        else:
            recall_total += 1
            combined = "\n".join(c.text for c in res.chunks).lower()
            if res.chunks and all(kw.lower() in combined for kw in case.expected_keywords):
                recall_hits += 1
            # Do NOT synthesize fake keyword-stuffed claims from expected_keywords.
            # Faithfulness must only be measured on real generated answers or explicit labeled samples.

    faith_eval = evaluate_faithfulness_benchmark()
    return {
        "legacy_do_not_cite": LEGACY_DO_NOT_CITE,
        "disclaimer": LEGACY_EVAL_DISCLAIMER,
        "recall_at_5": round(recall_hits / max(1, recall_total), 4),
        "abstention_accuracy": round(abstention_correct / max(1, abstention_total), 4),
        "faithfulness_detector": faith_eval,
        "cases_evaluated": len(EVAL_DATASET),
    }


def main() -> None:
    report = asyncio.run(run_live_retrieval_and_abstention_eval())
    out_dir = Path(__file__).resolve().parent / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "retrieval_and_faithfulness_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
