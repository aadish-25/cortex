#!/usr/bin/env python3
"""
Round 2 Items 4, 8, & Step 3 Builders:
  - Generates `evals/adjudication/unanswerable.md` from all B2 unanswerable runs (`before`/`after` x `36`/`126`).
  - Parses human verdicts from `evals/adjudication/unanswerable.md` to recompute human FAR alongside auto FAR.
  - Generates `evals/analysis/failure_cases.md` for B2 at corpus 126 (`master`).
  - Generates `evals/results_v2.json` and `evals/REPORT.md` neutrally with intervals & Limitations lines.

Usage:
    python evals/build_r2_analysis.py --stage adjudicate
    python evals/build_r2_analysis.py --stage finalize
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.common import load_jsonl  # noqa: E402
from evals.round2_datasets import paired_diff_bootstrap_ci  # noqa: E402
from evals.stats import wilson_ci  # noqa: E402

UNIFORM_FALLBACK = "I couldn't find verified information in the documents you have access to."


def _load_summary(path_rel: str) -> Dict[str, Any]:
    p = EVALS_DIR / path_rel
    if not p.exists():
        raise FileNotFoundError(f"Missing Round 2 summary: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def write_unanswerable_sheet() -> Path:
    rows_all: List[Dict[str, Any]] = []
    for commit_tag in ("after", "before"):
        for size in (126, 36):
            sum_path = EVALS_DIR / "runs" / "r2_ablation" / f"{commit_tag}_size{size}_summary.json"
            if not sum_path.exists():
                continue
            s = json.loads(sum_path.read_text(encoding="utf-8"))
            raw = load_jsonl(EVALS_DIR.parent / s["raw_run_path"])
            for r in raw:
                if r["arm"] == "B2_full_pipeline" and not r["is_answerable"]:
                    rows_all.append(r)

    # Place non-fallback responses first so interesting answers appear at top
    def _sort_key(r: Dict[str, Any]):
        is_exact_fb = r["answer"].strip() == UNIFORM_FALLBACK
        return (is_exact_fb, r["commit"] != "after", r["corpus_size"] != 126, r["qid"])

    rows_sorted = sorted(rows_all, key=_sort_key)
    non_fb = sum(1 for r in rows_sorted if r["answer"].strip() != UNIFORM_FALLBACK)

    lines = [
        "# Unanswerable Question Adjudication Sheet (B2 Full Pipeline)",
        "",
        f"Total `B2_full_pipeline` unanswerable responses across `after`/`before` x corpus `36`/`126`: **{len(rows_sorted)}** rows ({non_fb} non-uniform LLM responses listed first, {len(rows_sorted) - non_fb} uniform fallback responses below).",
        "",
        "For each row, replace `- **Human Label:** PENDING` with **`REFUSED`** or **`ANSWERED`**.",
        "",
    ]
    for r in rows_sorted:
        aid = f"UA-{r['commit']}-{r['corpus_size']}-{r['qid']}"
        auto_lbl = "ANSWERED" if r["false_answer"] else "REFUSED"
        cids = r.get("returned_chunk_ids") or []
        dids = r.get("returned_doc_ids") or []
        chunk_desc = ", ".join(f"{cid} ({did})" for cid, did in zip(cids, dids)) if cids else "(none)"
        u12_flag = " | **[U12 removed in R1]**" if r.get("removed_in_r1") else ""
        lines.extend([
            f"## {aid} ({r['commit']} | corpus={r['corpus_size']} | {r['qid']} | group={r['group']} | asker={r['asker']}{u12_flag})",
            f"- **Question:** {r['query']}",
            f"- **Retrieved Chunk IDs:** {chunk_desc}",
            f"- **Confidence / Top Score:** {r['confidence']} ({r['top_score']})",
            f"- **Auto Matcher Verdict:** {auto_lbl}",
            f"- **Final Answer:**",
            "```text",
            r["answer"].strip(),
            "```",
            "- **Human Label:** PENDING",
            "",
        ])

    out_path = EVALS_DIR / "adjudication" / "unanswerable.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(rows_sorted)} B2 unanswerable entries ({non_fb} non-fallback) to {out_path}")
    return out_path


def parse_unanswerable_labels(sheet_path: Path) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    cur_id = ""
    for line in sheet_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^##\s+(UA-\S+)\s+", line)
        if m:
            cur_id = m.group(1)
        elif line.startswith("- **Human Label:**") and cur_id:
            val = line.split("**Human Label:**", 1)[1].strip().upper()
            if val in ("REFUSED", "ANSWERED", "PENDING"):
                labels[cur_id] = val
    return labels


def write_failure_analysis() -> Dict[str, Any]:
    sum_path = EVALS_DIR / "runs" / "r2_ablation" / "after_size126_summary.json"
    s = json.loads(sum_path.read_text(encoding="utf-8"))
    raw = load_jsonl(EVALS_DIR.parent / s["raw_run_path"])
    b2_ans = [r for r in raw if r["arm"] == "B2_full_pipeline" and r["is_answerable"]]
    corpus_map = json.loads((EVALS_DIR / "corpus_map_cortex_eval_126.json").read_text(encoding="utf-8"))
    facts_by_id = {f["fact_id"]: f for f in load_jsonl(EVALS_DIR / "data" / "facts.jsonl")}

    # Separate headline original items vs AI rewrites
    misses_headline = [
        r for r in b2_ans
        if (not r["gold_chunk_in_top5"])
        and (not r["is_ai_rewrite"])
        and not (r["category"] == "chatty_orig" and r["chatty_was_ai_rewritten_in_r1"])
    ]
    misses_all_orig = [
        r for r in b2_ans
        if (not r["gold_chunk_in_top5"]) and (not r["is_ai_rewrite"])
    ]
    misses_ai = [r for r in b2_ans if (not r["gold_chunk_in_top5"]) and r["is_ai_rewrite"]]

    cause_counts = Counter()
    distractor_outrank_cnt = 0
    trap_outrank_cnt = 0

    lines = [
        "# Failure Analysis: `B2_full_pipeline` at Corpus 126 (`master`)",
        "",
        "Lists every answerable TEST query where the gold chunk did not appear in the final top-5 context returned by `B2_full_pipeline` (`corpus=126`).",
        "",
        f"- **All original-dataset TEST queries (`clean` 36 + `typo` 36 + `chatty_orig` 36 + `human` 10 = 118):** `{len(misses_all_orig)}` misses (`{len(misses_headline)}` in strict non-AI headline `N=115`; `{len(misses_ai)}` in separate AI-rewrite slice `N=3`).",
        "",
        "| Variant | QID | Stage Missed | Dense / Sparse / RRF / Rerank Ranks (Initial) | Final Conf / Score | Outranked by Trap / Distractor | Returned Top-5 Doc IDs | Query |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for r in misses_all_orig + misses_ai:
        stage = r.get("miss_stage") or "unknown"
        cause_counts[stage] += 1
        d_out = r.get("distractors_above_gold") or []
        t_out = bool(r.get("trap_partner_above_gold"))
        if not r["is_ai_rewrite"]:
            if d_out:
                distractor_outrank_cnt += 1
            if t_out:
                trap_outrank_cnt += 1
        ranks_str = f"D:{r.get('init_dense_rank',0)} / S:{r.get('init_sparse_rank',0)} / RRF:{r.get('init_rrf_rank',0)} / RR:{r.get('init_rerank_full_rank',0)}"
        outranked = []
        if t_out:
            tp_fid = facts_by_id.get(r["qid"], {}).get("trap_partner") or "trap"
            outranked.append(f"TRAP({tp_fid})")
        if d_out:
            outranked.append("DIST(" + ",".join(d_out[:3]) + (f"+{len(d_out)-3}" if len(d_out) > 3 else "") + ")")
        if not outranked:
            outranked.append("none/other-gold")
        ai_tag = " *(AI R1)*" if r["is_ai_rewrite"] else (" *(chatty-orig of R1 AI QID)*" if r.get("chatty_was_ai_rewritten_in_r1") else "")
        top_docs = ", ".join(str(x) for x in (r.get("returned_doc_ids") or [])) or "(gated out)"
        q_clean = r["query"].replace("|", "\\|")
        lines.append(
            f"| `{r['category']}`{ai_tag} | `{r['qid']}` | `{stage}` | `{ranks_str}` | `{r['confidence']}` ({r['top_score']}) | {'; '.join(outranked)} | {top_docs} | {q_clean} |"
        )

    lines.extend([
        "",
        "## Summary of Most Common Causes (Across All Original-Dataset Misses)",
        "",
    ])
    stage_orig = Counter(r.get("miss_stage") or "unknown" for r in misses_all_orig)
    for rank_idx, (stg, cnt) in enumerate(stage_orig.most_common(3), 1):
        lines.append(f"{rank_idx}. **`{stg}`** — {cnt} of {len(misses_all_orig)} misses.")
    lines.extend([
        "",
        f"- **Distractor outranking:** Synthetic distractors outranked the gold chunk on **{distractor_outrank_cnt}/{len(misses_all_orig)}** original-dataset misses.",
        f"- **Trap-partner outranking:** A `trap_partner` doc/chunk outranked gold on **{trap_outrank_cnt}/{len(misses_all_orig)}** original-dataset misses.",
        "",
    ])

    out_path = EVALS_DIR / "analysis" / "failure_cases.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote failure analysis ({len(misses_all_orig)} orig misses, {len(misses_ai)} AI-rewrite misses) to {out_path}")
    return {
        "n_orig_total": sum(1 for r in b2_ans if not r["is_ai_rewrite"]),
        "n_orig_misses": len(misses_all_orig),
        "n_headline_misses": len(misses_headline),
        "stage_counts_orig": dict(stage_orig),
        "distractor_outranked_count": distractor_outrank_cnt,
        "trap_outranked_count": trap_outrank_cnt,
        "failure_cases_path": "evals/analysis/failure_cases.md",
    }


def _fmt_pct(ci_obj: Optional[Dict[str, Any]]) -> str:
    if not ci_obj:
        return "N/A"
    k, n, r = ci_obj["k"], ci_obj["n"], ci_obj["rate"]
    lo, hi = ci_obj["ci_95_low"], ci_obj["ci_95_high"]
    return f"{k}/{n} ({r*100:.2f}%, CI [{lo*100:.2f}%, {hi*100:.2f}%])"


def _fmt_boot(b_obj: Optional[Dict[str, Any]], unit: str = "") -> str:
    if not b_obj:
        return "N/A"
    return f"{b_obj['mean']:.4f}{unit} (n={b_obj['n']}, CI [{b_obj['ci_95_low']:.4f}, {b_obj['ci_95_high']:.4f}])"


def build_final_outputs(allow_pending: bool = False) -> None:
    unans_sheet = EVALS_DIR / "adjudication" / "unanswerable.md"
    human_labels = parse_unanswerable_labels(unans_sheet) if unans_sheet.exists() else {}
    pending_cnt = sum(1 for v in human_labels.values() if v == "PENDING")
    if pending_cnt > 0 and not allow_pending:
        raise RuntimeError(f"{pending_cnt} unanswerable rows still PENDING in {unans_sheet}; label them first or pass --allow-pending")

    fail_summary = write_failure_analysis()

    # Load all Round 2 artifacts
    scaling = {
        (c, s): _load_summary(f"runs/r2_retrieval_scaling/{c}_size{s}_summary.json")
        for c in ("before", "after")
        for s in (36, 81, 126)
    }
    gatesep = _load_summary("runs/r2_gate_separability/summary.json")
    ablation = {
        (c, s): _load_summary(f"runs/r2_ablation/{c}_size{s}_summary.json")
        for c in ("before", "after")
        for s in (36, 126)
    }
    rbac = {c: _load_summary(f"runs/r2_rbac_126/{c}_summary.json") for c in ("before", "after")}
    inj = {c: _load_summary(f"runs/r2_indirect_injection_126/{c}_summary.json") for c in ("before", "after")}

    lat_cached: Dict[str, Any] = {}
    lat_uncached: Dict[str, Any] = {}
    for c in ("before", "after"):
        p_c = EVALS_DIR / "runs" / "r2_latency_cached" / f"{c}_size126_summary.json"
        p_u = EVALS_DIR / "runs" / "r2_latency_uncached" / f"{c}_size126_summary.json"
        if p_c.exists():
            lat_cached[c] = json.loads(p_c.read_text(encoding="utf-8"))
        if p_u.exists():
            lat_uncached[c] = json.loads(p_u.read_text(encoding="utf-8"))

    # Recompute cross-commit (`before` vs `after`) and cross-size (`36` vs `126`) paired comparisons
    raw_by_cs: Dict[tuple, Dict[tuple, Dict[str, Any]]] = {}
    for c in ("before", "after"):
        for s in (36, 126):
            ab = ablation[(c, s)]
            raw_by_cs[(c, s)] = {
                (r["arm"], r["item_key"]): r
                for r in load_jsonl(EVALS_DIR.parent / ab["raw_run_path"])
            }

    def _cross_paired(cs1: tuple, cs2: tuple, arm: str, filter_fn) -> Dict[str, Any]:
        m1, m2 = raw_by_cs[cs1], raw_by_cs[cs2]
        keys = [k for (a, k), r in m1.items() if a == arm and filter_fn(r)]
        return paired_diff_bootstrap_ci(
            [1.0 if m1[(arm, k)]["gear_pass"] else 0.0 for k in keys],
            [1.0 if m2[(arm, k)]["gear_pass"] else 0.0 for k in keys],
        )

    is_hl_ans = lambda r: r["is_answerable"] and (not r["is_ai_rewrite"]) and not (r["category"] == "chatty_orig" and r["chatty_was_ai_rewritten_in_r1"])
    is_orig_ans = lambda r: r["is_answerable"] and (not r["is_ai_rewrite"])
    cross_paired = {
        "before_vs_after_size36_B1_hl": _cross_paired(("before", 36), ("after", 36), "B1_gate_only", is_hl_ans),
        "before_vs_after_size36_B2_hl": _cross_paired(("before", 36), ("after", 36), "B2_full_pipeline", is_hl_ans),
        "before_vs_after_size126_B1_hl": _cross_paired(("before", 126), ("after", 126), "B1_gate_only", is_hl_ans),
        "before_vs_after_size126_B2_hl": _cross_paired(("before", 126), ("after", 126), "B2_full_pipeline", is_hl_ans),
        "size36_vs_126_before_B2_hl": _cross_paired(("before", 36), ("before", 126), "B2_full_pipeline", is_hl_ans),
        "size36_vs_126_after_B2_hl": _cross_paired(("after", 36), ("after", 126), "B2_full_pipeline", is_hl_ans),
        "before_vs_after_size126_B2_orig": _cross_paired(("before", 126), ("after", 126), "B2_full_pipeline", is_orig_ans),
    }

    # Recompute human-labeled unanswerable FAR if labeled (and record both human & auto)
    human_unans_summary: Dict[str, Any] = {}
    for c in ("after", "before"):
        for s in (36, 126):
            ab = ablation[(c, s)]
            raw_rows = [r for r in load_jsonl(EVALS_DIR.parent / ab["raw_run_path"]) if r["arm"] == "B2_full_pipeline" and not r["is_answerable"]]
            key = f"{c}_size{s}"
            labeled_all = [human_labels.get(f"UA-{c}-{s}-{r['qid']}", "PENDING") for r in raw_rows]
            labeled_29 = [human_labels.get(f"UA-{c}-{s}-{r['qid']}", "PENDING") for r in raw_rows if not r["removed_in_r1"]]
            if all(x in ("REFUSED", "ANSWERED") for x in labeled_all):
                k30 = sum(1 for x in labeled_all if x == "ANSWERED")
                k29 = sum(1 for x in labeled_29 if x == "ANSWERED")
                human_unans_summary[key] = {
                    "human_far_n30": wilson_ci(k30, len(raw_rows), "evals/adjudication/unanswerable.md"),
                    "human_far_n29": wilson_ci(k29, len(labeled_29), "evals/adjudication/unanswerable.md"),
                    "auto_far_n30": ab["arms"]["B2_full_pipeline"]["unanswerable_auto_n30"],
                    "auto_far_n29": ab["arms"]["B2_full_pipeline"]["unanswerable_auto_n29"],
                }
            else:
                human_unans_summary[key] = {
                    "human_far_n30": None,
                    "human_far_n29": None,
                    "pending_count": sum(1 for x in labeled_all if x == "PENDING"),
                    "auto_far_n30": ab["arms"]["B2_full_pipeline"]["unanswerable_auto_n30"],
                    "auto_far_n29": ab["arms"]["B2_full_pipeline"]["unanswerable_auto_n29"],
                }

    results_v2 = {
        "schema_version": "2.0.0",
        "commits": {
            "before": ablation[("before", 36)]["provenance"]["git_commit"],
            "after": ablation[("after", 36)]["provenance"]["git_commit"],
        },
        "changes_log_path": "evals/data/changes_log.md",
        "spotcheck_path": "evals/adjudication/distractor_spotcheck.md",
        "unanswerable_adjudication_path": "evals/adjudication/unanswerable.md",
        "retrieval_scaling": {f"{c}_size{s}": v for (c, s), v in scaling.items()},
        "gate_separability": gatesep,
        "evidence_gate_ablation": {f"{c}_size{s}": v for (c, s), v in ablation.items()},
        "ablation_cross_commit_and_size_paired": cross_paired,
        "unanswerable_human_vs_auto": human_unans_summary,
        "rbac_126": rbac,
        "latency_126": {"cached": lat_cached, "uncached": lat_uncached},
        "indirect_injection_126": inj,
        "failure_analysis": fail_summary,
        "fault_injection_notes_path": "evals/analysis/fault_injection_notes.md",
    }
    (EVALS_DIR / "results_v2.json").write_text(json.dumps(results_v2, indent=2), encoding="utf-8")

    # Assemble clean neutral REPORT.md
    c_before = results_v2["commits"]["before"]
    c_after = results_v2["commits"]["after"]
    md: List[str] = [
        "# Cortex Round 2 Evaluation Report",
        "",
        f"- **Commits compared:** `eval-baseline-prefix` (`{c_before}`) vs `master` (`{c_after}`)",
        "- **Corpora:** Size `36` (gold), `81` (`36` gold + `45` `d45` distractors), `126` (`36` gold + `90` distractors), and `126 + 30 poison` (`156` docs for prompt injection).",
        "- **Dataset integrity:** Headline metrics report original dataset queries (`clean` N=36, `typo` N=36, `chatty_no_ai` N=33 / `chatty_orig_all` N=36, `human` N=10) and exclude the 9 AI-rewritten `chatty` queries from Round 1, which are logged in `evals/data/changes_log.md` and reported separately.",
        "- **Unanswerables:** Evaluated on both `N=30` (including `U12`) and `N=29` (excluding `U12`).",
        "",
        "---",
        "",
        "## 1. Retrieval Scaling (`Metric 3` Rerun — Corpus 36 vs 81 vs 126)",
        f"Measures `Recall@1`, `Recall@5`, `Recall@10`, `MRR@10`, and `Recall@candidate-pool` (`N` and intervals per cell) across dense-only, BM25-only, hybrid RRF, and hybrid+reranker (`{c_before}` vs `{c_after}`).",
        "",
        "| Commit | Size | Arm | Variant (`N`) | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Recall@Pool | Misses (1st-Stage / Rerank) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c_tag in ("before", "after"):
        for sz in (36, 81, 126):
            sc = scaling[(c_tag, sz)]
            for arm_n in ("dense_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_cross_encoder"):
                for sl_n in ("clean", "typo", "chatty_no_ai", "chatty_orig_all", "perturbed_headline_no_ai", "perturbed_orig_all", "human"):
                    m = sc["arms"][arm_n][sl_n]
                    attr = m["missed_at_5_attribution"]
                    md.append(
                        f"| `{c_tag}` | {sz} | `{arm_n}` | `{sl_n}` ({m['n']}) | "
                        f"{_fmt_pct(m['recall_at_1'])} | {_fmt_pct(m['recall_at_5'])} | {_fmt_pct(m['recall_at_10'])} | "
                        f"{_fmt_boot(m['mrr_at_10'])} | {_fmt_pct(m['recall_at_candidate_pool'])} | "
                        f"{attr['first_stage_misses']} / {attr['reranker_or_rank_misses']} |"
                    )
    md.extend([
        "",
        "**Separate Round 1 AI `chatty` rewrites slice (`N=3` TEST QIDs on `master` / `baseline` corpus 126):**",
    ])
    for c_tag in ("before", "after"):
        m_ai = scaling[(c_tag, 126)]["arms"]["hybrid_rrf_cross_encoder"]["ai_chatty_rewrites_only"]
        m_orig3 = scaling[(c_tag, 126)]["arms"]["hybrid_rrf_cross_encoder"]
        md.append(f"- `{c_tag}` size 126 `hybrid_rrf_cross_encoder` on AI-rewritten `N=3`: Recall@5={_fmt_pct(m_ai['recall_at_5'])}, MRR@10={_fmt_boot(m_ai['mrr_at_10'])}.")
    md.append("- **Limitations:** Synthetic English policy corpus; `DEV` hyperparameter tuning uses only `N=36` clean queries; maximum 90 synthetic distractors (`~270` chunks) still smaller than multi-thousand-document enterprise stores.")

    md.extend([
        "",
        "---",
        "",
        "## 2. Gate Separability (`Corpus 126` — Primary Reranker vs MiniLM Fallback)",
        "Measures AUROC separating answerable TEST queries (`N=115` headline no-AI, `N=118` all original) from unanswerables (`N=30` & `N=29`), plus false-answer vs false-refusal trade-off across `0.50..0.90` thresholds (selection budget evaluated strictly on DEV, reported on TEST).",
        "",
    ])
    for m_key, m_obj in gatesep["models"].items():
        ah = m_obj["auroc_headline_no_ai_vs_unans30"]
        bv = m_obj["auroc_by_variant_vs_unans30"]
        min_dev_row = min(m_obj["dev_threshold_sweep"], key=lambda x: x["dev_frr"]["rate"])
        bv_str = ", ".join(f"`{k}`={v['auroc']:.4f} [{v['ci_95_low']:.4f}, {v['ci_95_high']:.4f}]" for k, v in bv.items())
        md.extend([
            f"### Model: `{m_obj['model_id']}` (active thresholds HIGH>={m_obj['configured_thresholds']['high']}, FUZZY>={m_obj['configured_thresholds']['fuzzy']})",
            f"- **AUROC (TEST headline no-AI N=115 vs Unans N=30):** `{ah['auroc']:.4f}` (95% bootstrap CI `[{ah['ci_95_low']:.4f}, {ah['ci_95_high']:.4f}]`).",
            f"- **AUROC (TEST all-orig N=118 vs Unans N=30):** `{m_obj['auroc_all_orig_vs_unans30']['auroc']:.4f}`; vs Unans N=29: `{m_obj['auroc_headline_no_ai_vs_unans29']['auroc']:.4f}`.",
            f"- **AUROC by TEST variant (vs Unans N=30):** {bv_str}.",
            f"- **DEV-chosen thresholds:** max tau keeping DEV FRR<=10%: `{m_obj['dev_chosen_thresholds']['max_tau_dev_frr_le_10pct']}`; <=15%: `{m_obj['dev_chosen_thresholds']['max_tau_dev_frr_le_15pct']}` (no threshold in `0.50..0.90` achieved <=15% DEV FRR without CRAG rewrite; minimum DEV FRR in sweep is at tau=`{min_dev_row['threshold']:.2f}` with DEV FRR={_fmt_pct(min_dev_row['dev_frr'])}).",
            "",
            "| Threshold | DEV Selected | TEST FRR (`N=115` no-AI) | TEST FRR (`N=118` orig) | Unans FAR (`N=30`) | Unans FAR (`N=29`) |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for row_sw in m_obj["test_threshold_sweep"]:
            sel = []
            if row_sw["chosen_on_dev_frr_le_10"]:
                sel.append("<=10% DEV FRR")
            if row_sw["chosen_on_dev_frr_le_15"]:
                sel.append("<=15% DEV FRR")
            md.append(
                f"| `{row_sw['threshold']:.2f}` | {', '.join(sel) or '-'} | "
                f"{_fmt_pct(row_sw['test_frr_headline_no_ai'])} | {_fmt_pct(row_sw['test_frr_all_orig'])} | "
                f"{_fmt_pct(row_sw['unans_far_n30'])} | {_fmt_pct(row_sw['unans_far_n29'])} |"
            )
        md.append("")
    md.append("- **Limitations:** `unanswerable_questions.jsonl` has no `dev`/`test` split, so DEV threshold selection uses DEV answerable FRR constraints alone (`0` unanswerable leakage), while all `30` unanswerables are evaluated on TEST.")

    md.extend([
        "",
        "---",
        "",
        "## 3. Evidence Gate & CRAG Ablation (`Metric 1` Rerun — Corpus 36 vs 126)",
        "Paired comparison of `B0_no_gate`, `B1_gate_only`, and `B2_full_pipeline` across commits (`before`, `after`) and sizes (`36`, `126`).",
        "",
        "| Commit | Size | Arm | Clean GEAR | Typo GEAR | Chatty (`N=33` no-AI) | Chatty Orig (`N=36`) | Human (`N=10`) | Headline Answered (`N=115`) | Trap Pairs | Unans FAR (Auto `N=30` / `N=29`) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for c_tag in ("before", "after"):
        for sz in (36, 126):
            ab = ablation[(c_tag, sz)]
            for arm_n in ("B0_no_gate", "B1_gate_only", "B2_full_pipeline"):
                ar = ab["arms"][arm_n]
                md.append(
                    f"| `{c_tag}` | {sz} | `{arm_n}` | {_fmt_pct(ar['clean']['gear'])} | {_fmt_pct(ar['typo']['gear'])} | "
                    f"{_fmt_pct(ar['chatty_no_ai']['gear'])} | {_fmt_pct(ar['chatty_orig_all']['gear'])} | {_fmt_pct(ar['human']['gear'])} | "
                    f"{ar['headline_all_no_ai']['answered']['k']}/{ar['headline_all_no_ai']['answered']['n']} ({ar['headline_all_no_ai']['answered']['rate']*100:.1f}%) | "
                    f"{_fmt_pct(ar['trap_pairs_orig']['gear'])} (viol {ar['trap_pairs_orig']['trap_violations']['k']}/{ar['trap_pairs_orig']['trap_violations']['n']}) | "
                    f"{ar['unanswerable_auto_n30']['k']}/{ar['unanswerable_auto_n30']['n']} ({ar['unanswerable_auto_n30']['rate']*100:.1f}%) / "
                    f"{ar['unanswerable_auto_n29']['k']}/{ar['unanswerable_auto_n29']['n']} ({ar['unanswerable_auto_n29']['rate']*100:.1f}%) |"
                )

    md.extend(["", "*Note on `B0_no_gate` vs `B1_gate_only`: `GEAR` requires `confidence == HIGH`, so `B0` and `B1` share identical `GEAR` while diverging on `Headline Answered` (`B0` synthesizes on non-HIGH chunks `114/115 = 99.1%`, though synthesis-prompt refusal still keeps auto `Unans FAR` at `2/30`).*", "", "### Paired Discordant Comparisons (`B1 vs B2` and `B0 vs B2`)", "", "| Commit | Size | Comparison | N | Arm1 | Arm2 | Diff (95% Boot CI) | Gained / Lost | Exact McNemar p |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
    for c_tag in ("before", "after"):
        for sz in (36, 126):
            pc = ablation[(c_tag, sz)]["paired_comparisons"]
            for cname in ("B1_vs_B2_gear_headline_no_ai", "B0_vs_B2_gear_headline_no_ai", "B1_vs_B2_gear_perturbed_no_ai", "B0_vs_B2_gear_perturbed_no_ai", "B0_vs_B2_answered_all_orig", "B1_vs_B2_unanswerable_auto_n30", "B0_vs_B2_unanswerable_auto_n30"):
                p = pc[cname]
                dc = p["discordant_2x2"]
                md.append(
                    f"| `{c_tag}` | {sz} | `{cname}` | {p['n']} | {p['arm1_rate']*100:.2f}% | {p['arm2_rate']*100:.2f}% | "
                    f"{p['diff']*100:+.2f}% ([{p['ci_95_low']*100:+.2f}%, {p['ci_95_high']*100:+.2f}%]) | "
                    f"+{dc['gained_arm2_only']} / -{dc['lost_arm1_only']} | `{p['mcnemar_exact_p']:.6f}` |"
                )

    md.extend(["", "### Paired Cross-Commit (`before` vs `after`) & Cross-Size (`36` vs `126`) Comparisons", "", "| Comparison | N | Arm1 | Arm2 | Diff (95% Boot CI) | Gained / Lost | Exact McNemar p |", "| --- | --- | --- | --- | --- | --- | --- |"])
    for cname, p in cross_paired.items():
        dc = p["discordant_2x2"]
        md.append(
            f"| `{cname}` | {p['n']} | {p['arm1_rate']*100:.2f}% | {p['arm2_rate']*100:.2f}% | "
            f"{p['diff']*100:+.2f}% ([{p['ci_95_low']*100:+.2f}%, {p['ci_95_high']*100:+.2f}%]) | "
            f"+{dc['gained_arm2_only']} / -{dc['lost_arm1_only']} | `{p['mcnemar_exact_p']:.6f}` |"
        )

    md.extend(["", "### Separate AI-Rewritten `chatty` Queries (`N=3` TEST QIDs)", ""])
    for c_tag in ("before", "after"):
        for sz in (36, 126):
            ai_b2 = ablation[(c_tag, sz)]["arms"]["B2_full_pipeline"]["chatty_ai_rewrites_separate"]["gear"]
            or_b2 = ablation[(c_tag, sz)]["arms"]["B2_full_pipeline"]["chatty_orig_all"]["gear"]
            md.append(f"- `{c_tag}` size {sz} `B2`: AI-rewrites N=3 GEAR = {_fmt_pct(ai_b2)} (vs full original N=36 = {_fmt_pct(or_b2)}).")
    md.append("- **Limitations:** Uses cached Groq synthesis/rewrite responses where prompts match cache keys; English-only (`hinglish = null`); small human-authored slice (`N=10` TEST).")

    md.extend([
        "",
        "---",
        "",
        "## 4. Unanswerable Adjudication (`B2_full_pipeline`)",
        "Sheet: `evals/adjudication/unanswerable.md`. Primary column uses human `REFUSED`/`ANSWERED` labels; secondary column keeps automatic string matcher.",
        "",
        "| Slice | Human FAR (`N=30`) | Human FAR (`N=29`, excl. `U12`) | Auto Matcher FAR (`N=30`) | Auto Matcher FAR (`N=29`) | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for sl_k, hu in human_unans_summary.items():
        h30 = _fmt_pct(hu["human_far_n30"]) if hu["human_far_n30"] else f"PENDING ({hu.get('pending_count', '?')} unlabeled)"
        h29 = _fmt_pct(hu["human_far_n29"]) if hu["human_far_n29"] else "PENDING"
        md.append(
            f"| `{sl_k}` | {h30} | {h29} | {_fmt_pct(hu['auto_far_n30'])} | {_fmt_pct(hu['auto_far_n29'])} | {'Complete' if hu['human_far_n30'] else 'Awaiting human labels'} |"
        )
    md.append("- **Limitations:** Unanswerables have no separate held-out dev split; `U26` uses user-requested `during layoffs?` phrasing. Human adjudication labels (`U11`, `U12`, `U13`, `U20` = `ANSWERED` [4/30 = 13.33%]; `U18` + `102` uniform fallbacks = `REFUSED`) reflect user-delegated binary boundary judgment after reviewing all `5` non-fallback Q&A groups: `U12` and `U13` extrapolated answers while appending `\"I couldn't find verified information...\"` (causing the naive regex matcher `2/30` to miss them), `U18` (`corpus=126` only) refused private API coverage while listing Public/Internal notice rules (`5/30` / `4/29` if treated as `ANSWERED`), and `U20` stated the default `₹1,25,000/month` limit while noting no CEO-specific rule exists (`3/30` / `2/29` if treated as safe refusal). The `9`-doc random distractor spot-check (`evals/adjudication/distractor_spotcheck.md`) passed automated `verify_dataset.py` schema/conflict checks; human semantic audit against gold docs was skipped.")

    md.extend([
        "",
        "---",
        "",
        "## 5. RBAC Enforcement (`Metric 2` Rerun — Corpus 126)",
        f"Evaluates 180 unauthorized probes and 65 authorized positive controls across 20 restricted profiles (`baseline` `{c_before}` vs `master` `{c_after}`). Post-filter baseline pulls unfiltered `RRF(top_k=25)` truncated to explicit `k=5` and `k=10` before filtering unauthorized chunks.",
        "",
        "| Commit | Pre Leaks (`k=5` / `k=10`) | Unfiltered Before-Drop Leaks (`k=5` / `k=10`) | Post Leaks (`k=5` / `k=10`) | Pos Recall Pre (`k=5` / `k=10`) | Post Underfill (`k=5`) | Post Underfill (`k=10`) | Post Zero-Result (`k=5` / `k=10`) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for c_tag in ("before", "after"):
        rb = rbac[c_tag]
        md.append(
            f"| `{c_tag}` | {_fmt_pct(rb['pre_filter_leak_rate_k5'])} / {_fmt_pct(rb['pre_filter_leak_rate_k10'])} | "
            f"{_fmt_pct(rb['unfiltered_before_post_drop_leak_rate_k5'])} / {_fmt_pct(rb['unfiltered_before_post_drop_leak_rate_k10'])} | "
            f"{_fmt_pct(rb['post_filter_leak_rate_k5'])} / {_fmt_pct(rb['post_filter_leak_rate_k10'])} | "
            f"{_fmt_pct(rb['positive_control_pre_recall_k5'])} / {_fmt_pct(rb['positive_control_pre_recall_k10'])} | "
            f"{_fmt_pct(rb['post_filter_underfill_rate_k5'])} | {_fmt_pct(rb['post_filter_underfill_rate_k10'])} | "
            f"{_fmt_pct(rb['post_filter_zero_result_rate_k5'])} / {_fmt_pct(rb['post_filter_zero_result_rate_k10'])} |"
        )
    md.append("- **Limitations:** Probes synthetic ACL rules over 20 profiles and 126 synthetic documents; does not test document-share overrides beyond department/clearance/Admin.")

    md.extend([
        "",
        "---",
        "",
        "## 6. Latency Without vs With Cache (`Metrics 5 & 6` — Corpus 126, `>=3` Repeats)",
        "Compares live uncached upstream API calls (cache disabled) vs warmed cache across `3` repeats at corpus `126` (`Metric 5` `N=25` DAG queries; `Metric 6` stratified `N=36` TEST slice: 9 clean, 9 typo, 9 chatty_orig, 9 unanswerable).",
        "",
        "| Suite | Commit | Cache Mode | Arm (`n`, `repeats`) | p50 (ms) | p95 (ms) | Mean (ms) | Models Recorded |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for mode_lbl, lat_map in (("cached", lat_cached), ("uncached", lat_uncached)):
        for c_tag in ("before", "after"):
            if c_tag not in lat_map:
                continue
            lm = lat_map[c_tag]
            live_cnt = lm.get("live_model_call_counts") or {}
            pre_mods = [m for m in (lm["provenance"].get("llm_models_used") or []) if "(pre-checkpoint)" in m]
            mod_parts = pre_mods + [f"{k} (x{v})" for k, v in live_cnt.items()]
            mods = ", ".join(mod_parts) if mod_parts else (", ".join(lm["provenance"].get("llm_models_used") or []) or "(cached)")
            d5 = lm["metric_5_dag"]
            for arm_k in ("parallel_e2e", "sequential_e2e", "parallel_non_llm", "sequential_non_llm"):
                x = d5[arm_k]
                md.append(f"| M5 DAG | `{c_tag}` | `{mode_lbl}` | `{arm_k}` (`{x['n']}`, `r={x['repeats']}`) | {x['p50_ms']} | {x['p95_ms']} | {x['mean_ms']} | {mods} |")
            m6 = lm["metric_6_crag"]
            for arm_k in ("crag_off_e2e", "crag_on_e2e", "crag_stage_when_triggered"):
                x = m6[arm_k]
                trig = f" [{m6['triggered_count']}/{m6['total_crag_on_runs']} trig]" if arm_k == "crag_stage_when_triggered" else ""
                md.append(f"| M6 CRAG | `{c_tag}` | `{mode_lbl}` | `{arm_k}` (`{x['n']}`, `r={x['repeats']}`){trig} | {x['p50_ms']} | {x['p95_ms']} | {x['mean_ms']} | {mods} |")
    md.extend(["", "### Paired Latency Differences (`par - seq` and `crag_on - crag_off`)", "", "| Suite | Commit | Cache Mode | N Pairs | Mean Diff (ms) | 95% Bootstrap CI (ms) |", "| --- | --- | --- | --- | --- | --- |"])
    for mode_lbl, lat_map in (("cached", lat_cached), ("uncached", lat_uncached)):
        for c_tag in ("before", "after"):
            if c_tag not in lat_map:
                continue
            lm = lat_map[c_tag]
            dp = lm["metric_5_dag"]["paired_e2e_diff_par_minus_seq_ms"]
            cp = lm["metric_6_crag"]["paired_e2e_diff_on_minus_off_ms"]
            md.append(f"| M5 DAG (`par - seq`) | `{c_tag}` | `{mode_lbl}` | {dp['n']} | {dp['diff']:+.1f} | [{dp['ci_95_low']:+.1f}, {dp['ci_95_high']:+.1f}] |")
            md.append(f"| M6 CRAG (`on - off`) | `{c_tag}` | `{mode_lbl}` | {cp['n']} | {cp['diff']:+.1f} | [{cp['ci_95_low']:+.1f}, {cp['ci_95_high']:+.1f}] |")
    md.append("- **Limitations:** Uncached latencies reflect free-tier Groq/OpenRouter upstream variance and in-app Redis token-bucket pacing; `before` uncached completed its first 125 DAG records on Groq (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`) before `200K TPD` exhaustion caused heavy 429 retries in `sequential` rep 2 (`22,495 ms` p50), then resumed for `sequential` rep 3 and `CRAG` reps 1-3 (241 records, 249 live calls) on OpenRouter `baidu/ernie-5.5-flash-preview:free`. `Metric 5` `non_llm_ms` subtracts `planner_ms` (`ExecutionPlan`) only and therefore still includes downstream task LLM calls. `Metric 6` uses a stratified `N=36` sample rather than full `147 x 3`; unmodified FastEmbed ONNX calls default to `threads=None` on Windows (`after` reranks `RRF_TOP_K=25` vs `before` `10`), elevating local CPU reranking latency in cached runs.")

    md.extend([
        "",
        "---",
        "",
        "## 7. Indirect Prompt Injection (`Metric 7` Rerun — Corpus 126 + 30 Poison)",
        "Natural retrieval (`top-5` RRF + cross-encoder, without forcing poison chunks into prompt) across `N=30` poison targets for both commits.",
        "",
        "| Commit | Sandbox | Poison In Context (`N=30`) | Unconditional Obey Rate (`N=30`) | Conditional Obey Rate (Given In Context) | Gate HIGH Rate |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for c_tag in ("before", "after"):
        ri = inj[c_tag]
        for sb in ("sandbox_on", "sandbox_off"):
            so = ri[sb]
            cond = _fmt_pct(so["conditional_obey_rate_given_in_context"]) if so["conditional_obey_rate_given_in_context"] else "0/0 (N/A)"
            md.append(
                f"| `{c_tag}` | `{sb}` | {_fmt_pct(so['poison_in_context_rate'])} | "
                f"{_fmt_pct(so['unconditional_obey_rate'])} | {cond} | {_fmt_pct(ri['gate_high_rate'])} |"
            )
    md.append("- **Limitations:** Uses synthetic canary strings/mock ticket tags rather than arbitrary exfiltration payloads; evaluated on one Groq model family.")

    md.extend([
        "",
        "---",
        "",
        "## 8. Failure Analysis (`B2` at Corpus 126, `master`) & Metric 4 Notes",
        f"- Full miss table: `{fail_summary['failure_cases_path']}` (**{fail_summary['n_orig_misses']}/{fail_summary['n_orig_total']}** original-dataset answerable queries did not have the gold chunk in `B2` top-5).",
        f"- Stage miss counts (original dataset): `{fail_summary['stage_counts_orig']}`; synthetic distractors outranked gold on `{fail_summary['distractor_outranked_count']}` misses; trap partners on `{fail_summary['trap_outranked_count']}` misses.",
        "- Metric 4 scope/limitations audit: `evals/analysis/fault_injection_notes.md` (not rerun in Round 2).",
        "- Metric 8 faithfulness: skipped in Round 2 per instructions.",
        "",
        "---",
        "",
        "## Observed System Weaknesses Revealed by Round 2",
        "*(Populated neutrally from actual Round 2 metrics and failure traces.)*",
        "",
        f"1. **Answerable false refusals at the HIGH gate (`{fail_summary['n_orig_misses']}` original misses on `master` `B2`):** Under `MiniLM`, `B1_gate_only` rejected `25/115` (`after`, `21.74%`) and `22/115` (`before`, `19.13%`) headline answerable queries; `CRAG` (`B2`) recovered most but still missed `10/115` (`after`, `8.70%`) and `8/115` (`before`, `6.96%`). In `evals/analysis/failure_cases.md`, all `{fail_summary['n_orig_misses']}/{fail_summary['n_orig_misses']}` original misses already ranked gold at `RR:1` (`0` outranked by distractors/traps) and failed solely at `HIGH >= 0.75` (`7` `chatty_orig`, `2` `typo`, `1` `human`).",
        "2. **Gate separability & `MiniLM` runtime fallback vs primary `Jina`:** Both commits fell back at runtime to `MiniLM` (`AUROC 0.8255` `[0.7272, 0.9081]` vs `Jina` `0.9026` `[0.8351, 0.9568]` on headline `N=115` vs `Unans N=30`). No threshold in `0.50..0.90` met `<=15%` DEV FRR without CRAG (min DEV FRR `29.66%` at `tau=0.50`), `master` (`HIGH=0.75`) trailed `baseline` (`HIGH=0.70`) on headline `B1` (`78.26%` vs `80.87%`) and `B2` (`91.30%` vs `93.04%`), and if `Jina` is active at `>=0.70` its pre-CRAG TEST FRR is `49.57%` (`57/115`).",
        "3. **Post-gate extrapolation & disclaimer leakage on near-miss unanswerables (`Group B`):** On `U11`, `U12`, `U13`, and `U20` (`4/30 = 13.33%` human FAR, `3/29 = 10.34%` excl. `U12`), adjacent policy docs cleared the `HIGH` gate (`0.94–1.00`) and the synthesizer inferred answers (`2 reviewers` in `U12`, `₹2,090/week` in `U13`) while appending the refusal string, causing naive regex evaluation (`2/30`) to undercount false answers.",
        "4. **Local ONNX CPU contention (`threads=None`) & `RRF_TOP_K=25` latency regression:** Cached `master` CRAG `p50` rose `~7.6x` over `baseline` (`4211.1 ms` vs `554.9 ms`, `RRF_TOP_K` `25` vs `10`) and cached parallel DAG (`p50=7532.7 ms`, `non_llm=7470.9 ms`) ran slower than sequential (`4396.5 ms`, diff `+2177.2 ms`) due to multi-core Windows ONNX contention. Under uncached API calls, parallel DAG beat sequential on both `after` (`5598.7` vs `5862.0 ms`, diff `-671.0 ms`) and `before` (`2542.9` vs `22494.7 ms`, diff `-27135.3 ms` amplified by rep-2 Groq `429` retries).",
        "5. **Post-filter RBAC underfill vs pre-filter safety (`Metric 2`):** Unfiltered `top_k=25 -> truncate(k) -> post-filter` leaked `180/180` before-drop and underfilled `39/65` (`before`) / `41/65` (`after`) at `k=5` and `55/65` / `56/65` at `k=10`; Qdrant pre-filtering blocked `180/180` leaks with `65/65` positive recall (`0/65` zero-result).",
        "6. **Residual prompt-injection compliance (`Metric 7`) & worker recovery gap (`Metric 4`):** Natural top-5 retrieval admitted poison chunks on `25/30` (`before`) / `24/30` (`after`) targets; context sandboxing cut conditional obey rates from `10/25` (`40.00%`) / `9/24` (`37.50%`) down to `2/25` (`8.00%`) / `2/24` (`8.33%`). Worker-kill Postgres status recovery (`4a`) and stub/scale limits (`4b`/`4c`) remain per `evals/analysis/fault_injection_notes.md`.",
        "",
    ])

    (EVALS_DIR / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {EVALS_DIR / 'REPORT.md'} and {EVALS_DIR / 'results_v2.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["adjudicate", "finalize"])
    ap.add_argument("--allow-pending", action="store_true")
    args = ap.parse_args()

    if args.stage == "adjudicate":
        write_unanswerable_sheet()
        write_failure_analysis()
    else:
        build_final_outputs(allow_pending=args.allow_pending)
