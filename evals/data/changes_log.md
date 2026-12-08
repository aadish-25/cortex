# Dataset Changes Log (`evals/data` vs Original Bundle)

Tracks every deviation between the original dataset bundle (`cortex_eval_dataset`) and `evals/`, plus Round 2 additions.

---

## 1. AI-Authored Modifications (Flagged — Excluded from Headline Metrics, Reported Separately)

### 1a. Nine Simplified `chatty` Query Rewrites (Round 1)
During Round 1 Section C simplification review, the assistant rewrote 9 `chatty` variants (6 in `DEV`, 3 in `TEST`):

| QID | Split | Original Dataset (`chatty`) | AI-Simplified Rewrite (`chatty`) |
| --- | --- | --- | --- |
| `ENG-CON-02-F2` | `dev` | We just declared a P0. How long does the commander have to get everyone on the bridge? | We just declared a P0 outage. How soon does the lead have to get everyone on the emergency call? |
| `ENG-CON-03-F1` | `test` | A client asked how fresh our escrowed source code is. How often do we update the deposit? | A client asked how recent our third-party backup of the source code is. How often do we send an updated copy? |
| `ENG-CON-04-F2` | `test` | If we can't fix a critical finding in time, how long does the CISO's risk acceptance last? | If we can't fix a critical security issue in time, how long does a temporary approval to hold off stay valid? |
| `ENG-INT-01-F1` | `dev` | I'm about to join the on-call rota. What's the weekly allowance for being primary? | I'm joining the on-call schedule soon. How much weekly pay do I get as the main on-call person? |
| `FIN-CON-01-F2` | `dev` | How much of the treasury portfolio can sit with one issuer? | How much of our company's reserve money can be kept with a single bank or company? |
| `FIN-CON-02-F2` | `dev` | Term sheet's signed. How long does the team have to finish diligence? | The deal term sheet is signed. How many days do we have to finish background and financial checks? |
| `FIN-INT-01-F2` | `dev` | As the new custodian, when am I supposed to reconcile the cash float? | I'm handling office petty cash now. How often do I need to tally the cash and match receipts? |
| `FIN-PUB-04-F1` | `test` | For a school project: how much of its profit does the company put into CSR? | How much of the company's profit goes into CSR and charity work each year? |
| `HR-CON-02-F2` | `dev` | What's the least severance anyone would get even with a short tenure? | If someone is laid off after working here only a short time, what's the minimum payout they'd still get? |

**Round 2 Handling:**
- Headline `chatty` / `perturbed` numbers use **only original dataset strings** (reported both on the `N=33` TEST subset dropping the 3 AI-touched TEST QIDs, and on the `N=36` TEST original dataset restoring the untouched original strings for `ENG-CON-03-F1`, `ENG-CON-04-F2`, `FIN-PUB-04-F1`).
- The 3 AI-rewritten `TEST` queries (and the full Round 1 `N=36` mixed set) are reported in a separate section.

---

## 2. Removals / Adjudications Flagged from Round 1

- **`U12` removed in `evals/data/unanswerable_questions.jsonl` (Round 1):**
  - **Original row:** `How many reviewers does a pull request need once it goes above 2,000 changed lines?` (Group `B`, absent term `2,000`).
  - **Reason flagged in Round 1:** `ENG-INT-02` specifies *"Pull requests above 800 changed lines require two approving reviewers"*, which overlaps logically with `>2,000` changed lines; marked `BAD` during `HUMAN_TODO.md` review.
  - **Round 2 Handling:** Metric 1 / Metric 2 / Unanswerable adjudication evaluate **both** `N=30` (including `U12`, full original bundle) and `N=29` (excluding `U12`, Round 1 set).

---

## 3. User-Directed Changes (Non-AI, Logged for Completeness)

- **`human` variant (`20` queries: `10` DEV, `10` TEST):** Entered verbatim from the user's `HUMAN_TODO.md` Section A questions.
- **`hinglish` dropped (`null` on all `72` rows):** User selected English-only evaluation in Round 1 Section C.
- **`U26` wording tweak:** User requested replacing `in a retrenchment?` with `during layoffs?` (`How much severance per completed year of service is paid during layoffs?`). Round 2 tracks `U26` under user wording and notes the original phrasing.

---

## 4. Round 2 Synthetic Distractor Patch

- Copied `docs/distractors/` (`90` synthetic documents: `45` `subset == "d45"`, `45` additional `subset == "d90"`), `docs/manifest_distractors.json`, and updated `tools/verify_dataset.py` from `cortex_distractors_patch`.
- Verified `python tools/verify_dataset.py .` in `evals/`: `docs=156 (gold=36 poison=30 distractor=90) facts=72 corpus_files=0 — ALL CHECKS PASSED`. Zero documents were modified.
