"""
Round 2 dataset builders, AI-modification tracking, and statistical test helpers.
Strictly separates original dataset queries from the 9 Round 1 AI chatty rewrites and U12 removal.
"""

import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evals.prepare_dataset import (
    CHATTY_SIMPLIFICATIONS,
    parse_human_todo_section_a,
)
from evals.stats import wilson_ci

SOURCE_BUNDLE_DIR = Path(r"C:\Users\aadis\Downloads\cortex_eval_dataset\cortex_eval_dataset")
EVALS_DIR = Path(__file__).resolve().parent
AI_REWRITTEN_CHATTY_QIDS = sorted(CHATTY_SIMPLIFICATIONS.keys())


def load_round2_answerable_rows() -> List[Dict[str, Any]]:
    """
    Loads canonical answerable questions from the ORIGINAL bundle + user's verbatim Section A
    `human` questions (no AI chatty simplifications applied to `variants['chatty']`), while
    attaching `ai_chatty_rewrite` separately where Round 1 simplified 9 rows.
    """
    orig_path = SOURCE_BUNDLE_DIR / "data" / "answerable_questions.jsonl"
    human_a = parse_human_todo_section_a(SOURCE_BUNDLE_DIR / "HUMAN_TODO.md")
    out: List[Dict[str, Any]] = []
    for line in orig_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["qid"]
        variants = dict(row["variants"])
        if qid in human_a:
            variants["human"] = human_a[qid]
        variants["hinglish"] = None
        row["variants"] = variants
        row["chatty_was_ai_rewritten_in_r1"] = qid in CHATTY_SIMPLIFICATIONS
        row["ai_chatty_rewrite"] = CHATTY_SIMPLIFICATIONS.get(qid)
        out.append(row)
    return out


def load_round2_unanswerable_rows() -> List[Dict[str, Any]]:
    """
    Loads all 30 original unanswerable questions (including U12, flagged with `removed_in_r1=True`),
    preserving user-requested U26 wording (`during layoffs?`) plus `original_question`.
    """
    orig_path = SOURCE_BUNDLE_DIR / "data" / "unanswerable_questions.jsonl"
    out: List[Dict[str, Any]] = []
    for line in orig_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        orig_q = row["question"]
        row["original_question"] = orig_q
        if row["uid"] == "U26":
            row["question"] = orig_q.replace("in a retrenchment?", "during layoffs?")
            row["wording_modified_by"] = "user"
        else:
            row["wording_modified_by"] = None
        row["removed_in_r1"] = row["uid"] == "U12"
        out.append(row)
    return out


def build_distractor_spotcheck(seed: int = 42, count: int = 9) -> Path:
    man_d = json.loads((EVALS_DIR / "docs" / "manifest_distractors.json").read_text(encoding="utf-8"))["documents"]
    picked = random.Random(seed).sample(man_d, count)
    lines = [
        f"# Distractor Spot-Check ({count} Randomly Selected Documents, seed={seed})",
        "",
        "Generated for manual skimming to check whether any distractor accidentally answers a dataset question.",
        "",
    ]
    for idx, d in enumerate(picked, 1):
        txt = (EVALS_DIR / d["path"]).read_text(encoding="utf-8").strip()
        lines.extend([
            f"## {idx}. {d['title']} (`{d['doc_id']}` | subset=`{d['subset']}`)",
            f"- **Department:** {d['department']}",
            f"- **Clearance:** {d['clearance_level']}",
            f"- **File:** `{d['path']}`",
            "",
            "```markdown",
            txt,
            "```",
            "",
        ])
    out_path = EVALS_DIR / "adjudication" / "distractor_spotcheck.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def mcnemar_exact(b_gained: int, c_lost: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b (arm2=1, arm1=0) and c (arm2=0, arm1=1)."""
    n = b_gained + c_lost
    if n <= 0:
        return 1.0
    k = min(b_gained, c_lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_diff_bootstrap_ci(
    arm1_vals: Sequence[float],
    arm2_vals: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI for difference (mean(arm2) - mean(arm1)) + discordant table & McNemar p if binary."""
    assert len(arm1_vals) == len(arm2_vals)
    n = len(arm1_vals)
    if n == 0:
        raise ValueError("Empty sequence for paired bootstrap")
    diffs = [float(b) - float(a) for a, b in zip(arm1_vals, arm2_vals)]
    obs_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot_diffs: List[float] = []
    for _ in range(n_resamples):
        boot_diffs.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    boot_diffs.sort()
    ci_low = boot_diffs[int(0.025 * (n_resamples - 1))]
    ci_high = boot_diffs[int(0.975 * (n_resamples - 1))]

    both_pass = sum(1 for a, b in zip(arm1_vals, arm2_vals) if bool(a) and bool(b))
    gained = sum(1 for a, b in zip(arm1_vals, arm2_vals) if (not bool(a)) and bool(b))
    lost = sum(1 for a, b in zip(arm1_vals, arm2_vals) if bool(a) and (not bool(b)))
    both_fail = sum(1 for a, b in zip(arm1_vals, arm2_vals) if (not bool(a)) and (not bool(b)))
    return {
        "n": n,
        "arm1_rate": round(sum(float(x) for x in arm1_vals) / n, 6),
        "arm2_rate": round(sum(float(x) for x in arm2_vals) / n, 6),
        "diff": round(obs_diff, 6),
        "ci_95_low": round(ci_low, 6),
        "ci_95_high": round(ci_high, 6),
        "discordant_2x2": {
            "both_pass": both_pass,
            "gained_arm2_only": gained,
            "lost_arm1_only": lost,
            "both_fail": both_fail,
        },
        "mcnemar_exact_p": mcnemar_exact(gained, lost),
    }


def _raw_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.0
    total = len(pos_scores) * len(neg_scores)
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def auroc_bootstrap_ci(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Computes exact empirical AUROC and stratified bootstrap 95% CI."""
    np_len = len(pos_scores)
    nn_len = len(neg_scores)
    if np_len == 0 or nn_len == 0:
        raise ValueError("Cannot compute AUROC without both positive and negative scores")
    obs = _raw_auroc(pos_scores, neg_scores)
    rng = random.Random(seed)
    vals: List[float] = []
    for _ in range(n_resamples):
        ps = [pos_scores[rng.randrange(np_len)] for _ in range(np_len)]
        ns = [neg_scores[rng.randrange(nn_len)] for _ in range(nn_len)]
        vals.append(_raw_auroc(ps, ns))
    vals.sort()
    return {
        "n_pos": np_len,
        "n_neg": nn_len,
        "auroc": round(obs, 6),
        "ci_95_low": round(vals[int(0.025 * (n_resamples - 1))], 6),
        "ci_95_high": round(vals[int(0.975 * (n_resamples - 1))], 6),
    }
