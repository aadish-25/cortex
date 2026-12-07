#!/usr/bin/env python3
"""
Applies HUMAN_TODO.md decisions from the human-reviewed dataset bundle into isolated `evals/` files.
Never modifies original source files in `C:/Users/.../Downloads/...`.
"""

import json
from pathlib import Path
import re
import shutil

SOURCE_DIR = Path(r"C:\Users\aadis\Downloads\cortex_eval_dataset\cortex_eval_dataset")
EVALS_DIR = Path(__file__).resolve().parent

CHATTY_SIMPLIFICATIONS = {
    "ENG-CON-02-F2": "We just declared a P0 outage. How soon does the lead have to get everyone on the emergency call?",
    "ENG-CON-03-F1": "A client asked how recent our third-party backup of the source code is. How often do we send an updated copy?",
    "ENG-CON-04-F2": "If we can't fix a critical security issue in time, how long does a temporary approval to hold off stay valid?",
    "ENG-INT-01-F1": "I'm joining the on-call schedule soon. How much weekly pay do I get as the main on-call person?",
    "FIN-CON-01-F2": "How much of our company's reserve money can be kept with a single bank or company?",
    "FIN-CON-02-F2": "The deal term sheet is signed. How many days do we have to finish background and financial checks?",
    "FIN-INT-01-F2": "I'm handling office petty cash now. How often do I need to tally the cash and match receipts?",
    "FIN-PUB-04-F1": "How much of the company's profit goes into CSR and charity work each year?",
    "HR-CON-02-F2": "If someone is laid off after working here only a short time, what's the minimum payout they'd still get?",
}


def parse_human_todo_section_a(human_todo_path: Path) -> dict[str, str]:
    """Extracts verbatim human questions from Section A markdown table."""
    questions: dict[str, str] = {}
    in_section_a = False
    for line in human_todo_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## Section A:"):
            in_section_a = True
            continue
        if in_section_a and line.startswith("## Section B:"):
            break
        if in_section_a and line.startswith("|") and not line.startswith("| fact_id") and not line.startswith("|---"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 4 and parts[0] and parts[3]:
                questions[parts[0]] = parts[3]
    return questions


def parse_human_todo_section_d_bad(human_todo_path: Path) -> set[str]:
    """Extracts UIDs marked BAD in Section D markdown table."""
    bad_uids: set[str] = set()
    in_section_d = False
    for line in human_todo_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## Section D:"):
            in_section_d = True
            continue
        if in_section_d and line.startswith("---"):
            break
        if in_section_d and line.startswith("| U"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 5 and parts[4].upper() == "BAD":
                bad_uids.add(parts[0])
    return bad_uids


def main() -> None:
    assert SOURCE_DIR.exists(), f"Missing dataset bundle at {SOURCE_DIR}"
    human_todo_path = SOURCE_DIR / "HUMAN_TODO.md"

    # Verify all 4 sections are DONE before loading
    statuses = re.findall(r"^STATUS:\s*(\S+)", human_todo_path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert len(statuses) == 4 and all(s == "DONE" for s in statuses), f"HUMAN_TODO statuses must all be DONE: {statuses}"

    human_a = parse_human_todo_section_a(human_todo_path)
    bad_unanswerables = parse_human_todo_section_d_bad(human_todo_path)
    assert len(human_a) == 20, f"Expected 20 human questions in Section A, got {len(human_a)}"

    # Copy docs/ and tools/ cleanly under evals/
    docs_dst = EVALS_DIR / "docs"
    data_dst = EVALS_DIR / "data"
    tools_dst = EVALS_DIR / "tools"
    for folder in (docs_dst, data_dst, tools_dst):
        folder.mkdir(parents=True, exist_ok=True)

    shutil.copytree(SOURCE_DIR / "docs" / "gold", docs_dst / "gold", dirs_exist_ok=True)
    shutil.copytree(SOURCE_DIR / "docs" / "poison", docs_dst / "poison", dirs_exist_ok=True)
    shutil.copy2(SOURCE_DIR / "docs" / "manifest_eval.json", docs_dst / "manifest_eval.json")
    shutil.copy2(SOURCE_DIR / "USERS.md", EVALS_DIR / "USERS.md")
    shutil.copytree(SOURCE_DIR / "tools", tools_dst, dirs_exist_ok=True)

    # Copy unchanged JSON / JSONL datasets
    for fname in (
        "access_model.json",
        "facts.jsonl",
        "multi_intent_queries.jsonl",
        "poison_manifest.jsonl",
        "positive_controls.jsonl",
        "rbac_attacks.jsonl",
    ):
        shutil.copy2(SOURCE_DIR / "data" / fname, data_dst / fname)

    # Transform answerable_questions.jsonl: apply human A, drop hinglish, apply 9 chatty simplifications
    ans_in = [json.loads(l) for l in (SOURCE_DIR / "data" / "answerable_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ans_out = []
    chatty_updated = 0
    for row in ans_in:
        qid = row["qid"]
        variants = dict(row["variants"])
        if qid in human_a:
            variants["human"] = human_a[qid]
        variants["hinglish"] = None  # English-only decision in Section C
        if qid in CHATTY_SIMPLIFICATIONS:
            variants["chatty"] = CHATTY_SIMPLIFICATIONS[qid]
            chatty_updated += 1
        row["variants"] = variants
        ans_out.append(row)

    (data_dst / "answerable_questions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ans_out) + "\n",
        encoding="utf-8",
    )

    # Transform unanswerable_questions.jsonl: exclude BAD (U12) and simplify U26 wording
    unans_in = [json.loads(l) for l in (SOURCE_DIR / "data" / "unanswerable_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    unans_out = []
    excluded_uids = []
    for row in unans_in:
        if row["uid"] in bad_unanswerables:
            excluded_uids.append(row["uid"])
            continue
        if row["uid"] == "U26":
            row["question"] = row["question"].replace("in a retrenchment?", "during layoffs?")
        unans_out.append(row)

    (data_dst / "unanswerable_questions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in unans_out) + "\n",
        encoding="utf-8",
    )

    summary = {
        "human_a_applied": len(human_a),
        "hinglish_dropped": len(ans_out),
        "chatty_simplified": chatty_updated,
        "unanswerables_excluded": excluded_uids,
        "unanswerables_kept": len(unans_out),
        "distractors": 0,
    }
    print("Dataset prepared successfully:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
