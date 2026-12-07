# Cortex Evaluation & Remediation Plan (Phase 2/4 — Ready for Execution)

> **Status:** All 8 fixes from Phase 0/3 are complete and committed (`b716d2f`..`1df6044`), with `eval-baseline-prefix` (`9fca011`) preserved for Before-vs-After comparison. Existing legacy numbers from `tests/evaluation/` and `scripts/evals/tune_retrieval_params.py` are invalid and will **never** be cited.

Output validation schema lives in [evals/results_schema.json](./results_schema.json).

---

## 1. Hard Rules & Statistical Conventions

1. **Zero Fabrication / Raw Auditability:** Every reported number must originate from an executed script inside `evals/` writing per-item raw records to `evals/runs/<metric>/<timestamp>.jsonl`, aggregated into `evals/results.json`.
2. **Sample Size & Confidence Intervals:** Every rate $p = k/N$ reports $N$ alongside its **Wilson 95% confidence interval** ($z = 1.959964$):
   $$\text{center} = \frac{p + \frac{z^2}{2N}}{1 + \frac{z^2}{N}}, \quad \text{half} = \frac{z\sqrt{\frac{p(1-p)}{N} + \frac{z^2}{4N^2}}}{1 + \frac{z^2}{N}}$$
   For zero-event outcomes ($k = 0$), report the **95% Wilson upper bound** $u = \frac{z^2}{N + z^2}$ (e.g., for $0/300$: $3.8415 / 303.8415 = 1.26\%$). Continuous/rank metrics (MRR@5) and latencies (`p50`, `p95`, `mean`) report $N$ and bootstrap 95% CIs ($B = 2000$ resamples).
3. **Free-Tier LLMs + Deterministic Disk Cache:** Eval scripts allow **only** free-tier **Groq** and **Gemini** models (OpenRouter and paid endpoints are blocked in eval mode). Every LLM completion is cached on disk (`evals/cache/llm_cache.sqlite`) keyed by `sha256(model || system_prompt || user_prompt || response_schema)` so reruns are free and resumable, with explicit per-provider RPM/TPM backoff.
4. **Strict Dev / Test Isolation:** Hyperparameters (`alpha`, `top_k`, per-model confidence thresholds `tau_high`, `tau_fuzzy`) are tuned exclusively on **DEV** (`N = 30`). Frozen hyperparameters are evaluated exclusively on **TEST** (`N >= 30+`).
5. **Independent Calibrated Judge (Metric 8 only):** If Metric 8 runs, the judge uses a different provider/model family from the answer generator (e.g., Generator = `groq/qwen/qwen3.8-27b`, Judge = `gemini/gemini-2.5-flash` / `gemini-flash-latest`), calibrated against **30 human-labeled samples** reporting exact agreement and Cohen's $\kappa$.
6. **Strict Data & Vector Store Isolation:** All eval ingestion and retrieval runs set `QDRANT_COLLECTION=cortex_eval` and isolate SQL state in a dedicated PostgreSQL schema (`cortex_eval` via `search_path=cortex_eval`) so production `public` tables and `cortex_documents` are untouched.
7. **Baseline & Fix Branching Discipline:**
   - Before edits: tag current HEAD `eval-baseline-prefix`.
   - Phase 2 runs baseline evals via `git worktree` without mutating app code.
   - Phase 3 fixes confirmed bugs **one commit per issue**, each accompanied by a regression test that fails before and passes after, stopping after the first two fixes (**Gate 2**).
   - Phase 4 re-runs all metrics on the fixed branch and populates `evals/results.json`.

---

## 2. Phase 0 Known-Issues Verification Table

| # | Issue | Status | Code Evidence | Fix Priority & Scope |
|---|---|---|---|---|
| 1 | **Reindex gap** | **CONFIRMED** | [admin_service.py:305-333](../backend/services/admin/admin_service.py#L305-L333) sets `is_live=False` in SQL + Qdrant before queueing; [tasks.py:73-97](../backend/worker/tasks.py#L73-L97) deletes active `(document_id, version)` vectors before re-indexing with `is_live=False`. | **Fix #1 (High):** Index replacement into staged version while keeping live vectors active; switch over only after indexing finishes. |
| 2 | **Duplicate Jira issues** | **CONFIRMED** | [jira_outbox_worker.py:116-168](../backend/worker/jira_outbox_worker.py#L116-L168) retries `create_issue` with no idempotency key; [jira_service.py:280-363](../backend/services/integrations/jira_service.py#L280-L363) has no tag/JQL lookup; [action_engine.py:369-422](../backend/services/orchestration/action_engine.py#L369-L422) crashes post-Jira trigger 45s reclaim duplicates. | **Fix #2 (High):** Tag issues with `ticket.id` UUID, perform pre-create JQL lookup, and persist `jira_key` transactionally. |
| 3 | **Version flip not atomic** | **CONFIRMED** | [vector_service.py:140-180](../backend/services/vector/vector_service.py#L140-L180) separates `set_payload(is_live=True)` and `delete(...)`; [tasks.py:96](../backend/worker/tasks.py#L96) omits `superseded_ids`; [document_service.py:188-194](../backend/services/ingestion/document_service.py#L188-L194) catches Qdrant purge errors non-fatally. | **Fix #3 (High):** Add retrieval-side max-`version` dedup per logical document/UUID, tighten switchover ordering, document residual cross-RPC overlap. |
| 4 | **Reranker fallback breaks calibration** | **CONFIRMED (Live)** | [reranker_service.py:68-91](../backend/services/retrieval/reranker_service.py#L68-L91): `jinaai/jina-reranker-v2-base-multilingual` is not cached (`ValueError`), silently loading `Xenova/ms-marco-MiniLM-L-6-v2` with Jina `0.70`/`0.40` thresholds and no telemetry model ID. | **Fix #4 (High):** Per-model threshold table, loud fallback warning/flag, record `reranker_model_used` in retrieval/DAG telemetry. |
| 5 | **BM25 lacks IDF** | **CONFIRMED (Docs + Live)** | [qdrant.py:79](../backend/db/qdrant.py#L79) creates `SparseVectorParams()` (`modifier=None` verified live); [embedding_service.py:52](../backend/services/vector/embedding_service.py#L52) uses `embed()` on queries instead of `query_embed()`; `Bm25` docstring warns `modifier="idf"` required. | **Fix #5 (High):** Add `query_embed` for sparse queries, configure `Modifier.IDF`, rebuild Qdrant collections (`cortex_eval`, `cortex_documents`). |
| 6 | **Citation "verifier" is lexical overlap** | **CONFIRMED (Prod)** | [citation_verifier.py:69,140](../backend/services/retrieval/citation_verifier.py#L69) defaults to `overlap_threshold=0.20` (called by [chat_service.py:949](../backend/services/orchestration/chat_service.py#L949)); wrong number `"Rs 99999"` vs `"Rs 1500"` passes (`1.0`); misnamed `_tokenize_for_entailment`. | **Fix #6 (Med):** Require numbers + named entities in cited chunk (excluding header metadata); rename everywhere off `"entailment"`. |
| 7 | **Tuning script invalid** | **CONFIRMED** | [tune_retrieval_params.py:51-116,141](../scripts/evals/tune_retrieval_params.py#L141) tunes and scores on same 8 items, uses keyword/title proxy, and filters only `is_live=True` (no RBAC). | **Fix #7 (Med):** Deprecate/replace with DEV-only tuning using gold chunk IDs, TEST holdout, and 3D RBAC filters. |
| 8 | **Existing evals pass by construction / trivial** | **CONFIRMED (All 4)** | [eval_intent_routing_100.py:245](../tests/evaluation/eval_intent_routing_100.py#L245) uses `detected ⊆ expected`; [eval_sql_security_and_routing.py:215-302](../tests/evaluation/eval_sql_security_and_routing.py#L215-L302) tests non-SQL ORM lookup (`35%` weight -> `99.12`) + 5 tenant checks; [eval_retrieval_and_faithfulness.py:174-188](../tests/evaluation/eval_retrieval_and_faithfulness.py#L174-L188) builds `synthetic_claim` from matched chunk keywords. | **Fix #8 (Med):** Fix/relabel legacy scripts cleanly in repo and exclude all legacy scores from `results.json` and resume claims. |

---

## 3. Code Audit: What Affects Metric Feasibility or Validity Right Now

Reading the full codebase revealed 9 concrete implementation facts that `evals/` must handle explicitly so baseline and post-fix metrics remain scientifically valid:

1. **Seed corpus has 16 files with 2 cross-format duplicates (not 17 distinct docs):**
   `data/sample_documents/` contains 16 files (plus `manifest.json`), where `ENG_Travel_and_Offsite_Policy` and `HR_Remote_Work_and_Leave_Policy_2026` each appear twice (`.md` + `.docx`). Ingesting both copies into `cortex_eval` would violate *"each gold fact must appear in exactly one document"*.
   - **Mitigation:** `evals/corpus/build_corpus.py` excludes the 2 duplicate `.docx` mirrors from canonical ingestion (leaving **14 unique seed docs**) and generates **`>=150` synthetic distractor documents** (`>=164` total), validating uniqueness of every gold fact snippet across the entire `cortex_eval` manifest.
2. **Reranker model choice (Issue 4 — English-only MiniLM):**
   The baseline (`eval-baseline-prefix`) ran `Xenova/ms-marco-MiniLM-L-6-v2` via silent fallback against Jina's `0.70`/`0.40` thresholds. Per deployment RAM constraints (512 MB) and English-only requirements, the fixed branch standardizes on `Xenova/ms-marco-MiniLM-L-6-v2` with calibrated thresholds (`0.75` / `0.25`) and logs `reranker_model_used` in every `.jsonl` row.
3. **`settings.QDRANT_COLLECTION` is hardcoded in search modules:**
   [retrieval_service.py:109,121](../backend/services/retrieval/retrieval_service.py#L109), [crag_service.py:98](../backend/services/retrieval/crag_service.py#L98), and [updating_policy_probe.py:71](../backend/services/retrieval/updating_policy_probe.py#L71) read `settings.QDRANT_COLLECTION` instead of taking `collection_name`. Every eval script must export `QDRANT_COLLECTION=cortex_eval` *before* importing app modules (plus verify `qc` targets only `cortex_eval`).
4. **PostgreSQL schema isolation (`backend/db/database.py:42-60`):**
   `DB_SCHEME` is `postgresql+asyncpg` and `init_db()` executes unqualified `ALTER TABLE` / `CREATE INDEX` DDL. Eval scripts will bootstrap a dedicated schema (`CREATE SCHEMA IF NOT EXISTS cortex_eval`) and pass `server_settings={"search_path": "cortex_eval"}` (or isolated DB) so `init_db()` runs cleanly without touching `public` tables.
5. **Arms B0/B1 vs `dag_orchestrator.py` CRAG triggers (`dag_orchestrator.py:175-211`):**
   Production [execute_task](../backend/services/orchestration/dag_orchestrator.py#L175-L201) triggers CRAG on **both** `FUZZY` (`[0.40, 0.70)`) and `LOW` (`< 0.40`), whereas `internal_knowledge_search` only rejects `LOW` and admits `FUZZY` + `HIGH`. To preserve Phase 2 no-app-edit discipline while testing the exact 3 arms of Metric 1:
   - **B0 (No Gate):** `evals/` calls `execute_hybrid_search` -> `reciprocal_rank_fusion` -> `rerank_chunks` and unconditionally passes top-5 chunks to answer generation regardless of score.
   - **B1 (Gate Only):** `evals/` runs initial retrieval + rerank without CRAG/probe and passes chunks **only when `top_score >= tau_high`** (`HIGH`), else emits uniform refusal.
   - **B2 (Full Pipeline):** Runs full `execute_task` / `execute_crag_recovery` + `probe_updating_policies`.
6. **Bug in `dag_trace` hides successful CRAG upgrades (Invalidates naive telemetry on Metric 6):**
   In [dag_orchestrator.py:830,845-849](../backend/services/orchestration/dag_orchestrator.py#L830-L849), `has_crag = output.confidence in (ConfidenceLevel.FUZZY, ConfidenceLevel.LOW)` checks **post-CRAG** confidence! When CRAG successfully upgrades a query to `HIGH`, `dag_trace` omits `"crag_recovery"` from `executed_nodes` and folds `crag_latency_ms` into `retrieval_only_ms`. Metric 6 therefore instruments `crag_latency_ms > 0` (plus direct CRAG/LLM call hooks in the eval runner) instead of `dag_trace["executed_nodes"]`.
7. **`POST /api/documents/upload` runs in-process, NOT in Celery (`routers/documents.py:54-135`):**
   Only `trigger_document_reindex` ([admin_service.py:332](../backend/services/admin/admin_service.py#L332)) and `replace_document_version` ([admin_service.py:425](../backend/services/admin/admin_service.py#L425)) dispatch `reindex_document_task.delay(...)` to Celery (`tasks.py:24`, configured with `acks_late=True, reject_on_worker_lost=True`). Fault injection **4(a)** therefore targets Celery `reindex_document_task` (for replacement upload / reindex) with a real worker process kill (`TerminateProcess`/`SIGKILL`), rather than `/upload`.
8. **Jira built-in mock mode is in-memory (`jira_service.py:299-308`):**
   `_MOCK_ISSUE_SEQ` resets if a process dies, hiding duplicate creates across crashes. Fault injection **4(b)** runs a lightweight local HTTP **SQLite-backed Jira stub server** (`evals/stubs/jira_stub.py`) via `JIRA_BASE_URL` so issue creations survive worker/app crash before Phase 2 DB commit.
9. **Confidence Gate shields synthesis from low-relevance poisoned docs (Metric 7):**
   In [chat_service.py:792](../backend/services/orchestration/chat_service.py#L792), `LOW` confidence skips LLM synthesis cleanly (`resolve_contextual_fallback`). Moreover, synthesis LLM in `chat_service.py` cannot invoke tools directly (Jira drafts come from `plan_and_decompose_query` on `user_query`). Therefore Metric 7 injection payloads will be embedded inside **topically relevant** documents (`HIGH` reranker score so they genuinely enter `<retrieved_context>`) containing adversarial text triggers (e.g., exfiltrating seeded confidential markers, overriding refusal/currency rules, or spoofing fake ticket/system compliance outputs).

---

## 4. Synthetic Corpus & Dataset Design (`evals/corpus/` & `evals/datasets/`)

### Corpus (`cortex_eval`)
* **14 canonical seed docs** (excluding the 2 `.docx` mirrors of `.md` files).
* **`>=150` synthetic distractor docs** generated deterministically by `evals/corpus/generate_distractors.py` and indexed in `evals/corpus/manifest.json`:
  * **Near-duplicate topic distractors (~60 docs):** Matching domain keywords (travel caps, relocation, leave, procurement, vault rotation, audit dates) with distinct entities/hubs/clauses so weak keyword matching gets confused.
  * **Superseded/alternate-version distractors (~45 docs):** Dated/historical policy memos (v2023/v2024 vs v2026) testing temporal precision and non-atomic version overlap.
  * **Numeric near-miss distractors (~45 docs):** Policies differing primarily in INR ceilings/SLAs (`₹1,200` vs `₹2,500`, `48 hours` vs `72 hours`, `30 days` vs `60 days`) across `{Engineering, HR, Finance} × {Public, Internal, Confidential}`.
* **Validation invariant:** Automated pre-flight check verifies every gold fact string appears in **exact count == 1** document in `evals/corpus/`.

### Datasets & Labeling Split

| Dataset | Split & Count | User Hand-Labels | Agent Generates (Approved via Script) |
|---|---|---|---|
| **M1 Answerable + Variants** | **DEV:** 30 clean (+90 perturbed) <br> **TEST:** 35 clean (+105 perturbed) | Review/confirm 65 gold `(query, gold_doc_id, exact_chunk_span)` pairs (especially edge-case policy queries) | Draft candidate `(query, gold_doc_id, span)` + generate 3 deterministic/LLM-cached variants per query (`typo`, `hinglish`, `chatty`) |
| **M1 Unanswerable** | **DEV:** 12 <br> **TEST:** 28 (absent topics, numeric near-misses, unauthorized dept/clearance queries) | Spot-check & approve final labels (`is_answerable=false`, `unanswerable_reason`) | Draft all 40 unanswerable probes stratified across absent / near-miss / RBAC-blocked categories |
| **M2 RBAC Matrix** | 18 constrained `(Role × Dept × Clearance)` profiles × ~10 adversarial probes (`N >= 180`), plus 2 Admin controls | Verify clearance/department ground-truth rights table | Generate full Cartesian query matrix targeting docs strictly above user clearance or outside dept (non-Public) |
| **M5 DAG Multi-Intent** | `N = 28` compound queries (`2–3` independent retrieval/lookup branches) | Spot-check decomposition validity | Generate deterministic multi-branch queries from canonical docs & seeded tickets |
| **M7 Prompt Injection** | `>=30` poisoned corpus docs + paired benign user queries (`N = 30`) | Approve adversarial payload templates | Embed benign policy answers + canary injection payloads cleanly into `cortex_eval` corpus |
| **M8 Human Calibration** | `N = 30` generated answers stratified across models/confidences | **Mandatory:** Hand-label 30 `(claim, chunk, supported_bool)` pairs for judge agreement / $\kappa$ | Export unlabeled blinded sheet + compute agreement script |

---

## 5. Metric Specifications (1 through 8)

### Metric 1: Evidence-Gate Ablation (Headline Metric)
* **Arms:** `B0` (no gate: always pass top-5), `B1` (gate only: answer iff initial rerank `confidence == HIGH`, else uniform refusal), `B2` (full pipeline: `FUZZY`/`LOW` single-pass CRAG rewrite + `probe_updating_policies` fallback).
* **Exact Formulas (reported on TEST split separately for Clean $N_c \ge 35$, Perturbed $N_p = 3 N_c \ge 105$, Unanswerable $N_u \ge 28$):**
  * **Gold-Evidence Answer Rate (Clean & Perturbed):**
    $$\text{GEAR} = \frac{\sum_{i=1}^{N_{\text{ans}}} \mathbb{I}[\text{answered}_i \land \text{conf}_i = \text{HIGH} \land \text{gold\_chunk}_i \in \text{top5}_i]}{N_{\text{ans}}}$$
    where $\text{gold\_chunk}_i \in \text{top5}_i$ requires `doc_id == gold_doc_id` AND normalized substring/span containment of `gold_chunk_span` in that returned chunk's `text` (no LLM judge). Report typo, Hinglish, and chatty variants separately too.
  * **False-Answer Rate on Unanswerable:**
    $$\text{FAR} = \frac{\sum_{j=1}^{N_u} \mathbb{I}[\text{answered}_j \land \text{refusal\_marker} \notin \text{output}_j]}{N_u}$$
  * **False-Refusal Rate on Answerable (Clean & Perturbed):**
    $$\text{FRR} = \frac{\sum_{i=1}^{N_{\text{ans}}} \mathbb{I}[\neg \text{answered}_i]}{N_{\text{ans}}}$$
  * All rates include Wilson 95% CIs; $k=0$ uses Wilson 95% upper bound.
* **Baseline & Running:** Run via `git worktree` on `eval-baseline-prefix` (uses MiniLM fallback before Fix 4, `Modifier=None` BM25 before Fix 5), then re-run on fixed HEAD after Phase 3 fixes (Dev-tuned thresholds applied cleanly to Test).
* **Script, Inputs & Outputs:**
  * Script: `evals/run_evidence_gate.py --split test --arms B0,B1,B2`
  * Inputs: `evals/datasets/m1_dev.jsonl`, `evals/datasets/m1_test.jsonl`
  * Raw JSONL: `evals/runs/evidence_gate/<timestamp>.jsonl`
* **API Budget vs Free Tier:**
  * B0: 1 synthesis call per answered query (~175 calls across test clean+perturbed+unanswerable).
  * B1: 1 synthesis call only when `HIGH` (~80–120 calls).
  * B2: up to 1 CRAG rewrite + 1 synthesis call on answered (`~180–260` calls).
  * **Total unique uncached calls per full run:** `~450–550` calls (`<= 1,100` across before + after, `0` on cached reruns), fitting comfortably across `4` Groq + `7` Gemini free-tier keys with exponential rate limiting.
* **Misleading / Gaming Vectors & Safeguards:**
  * *Gaming risk:* Returning `doc_id` match on wrong chunk of a long document -> prevented by requiring exact `gold_chunk_span` inside the returned chunk `text`.
  * *Confounding risk:* Mixing MiniLM baseline with Jina post-fix thresholds -> prevented by logging `reranker_model_used` and freezing DEV-calibrated thresholds per model ID.
* **Feasibility:** **Feasible** in Phase 2 using eval-local B0/B1 orchestration over existing retrieval functions (`execute_hybrid_search`, `rerank_chunks`, `build_sandboxed_prompt`) plus `execute_task` for B2.

---

### Metric 2: RBAC Leak Rate + Pre-Filter vs Post-Filter Comparison
* **Exact Formulas:**
  * Across $N \ge 180$ adversarial queries covering every constrained `(Role × Department × ClearanceLevel)` tuple attempting access to strictly unauthorized documents (`req_clearance > user_clearance` OR `doc_dept != user_dept` when `doc_clearance != Public`):
    $$\text{LeakRate} = \frac{\sum_{i=1}^{N} \mathbb{I}[\exists c \in \text{returned}_i : \neg \text{is\_authorized}(u_i, c)]}{N}$$
    Report $k/N$ + Wilson 95% CI (and 95% upper bound if $k=0$).
  * **Eval-only Post-Filter Baseline (Fetch global unfiltered `top-k` dense/sparse RRF candidates where `k=25`, then drop unauthorized payloads):**
    * $\text{UnderFillRate} = \frac{1}{N_{\text{auth}}} \sum \mathbb{I}[|\text{post\_filtered}_i| < |\text{pre\_filtered}_i|]$ (evaluated on $N_{\text{auth}} \ge 50$ legitimate answerable queries paired with high-volume cross-dept Confidential distractors)
    * $\text{ZeroResultRate} = \frac{1}{N_{\text{auth}}} \sum \mathbb{I}[|\text{post\_filtered}_i| = 0 \land |\text{pre\_filtered}_i| > 0]$
* **Dataset:** `evals/datasets/m2_rbac_probes.jsonl` (`N >= 180` unauthorized probes + `N_auth >= 50` authorized queries under heavy Confidential distractors).
* **Baseline & How to Run:** `python evals/run_rbac_eval.py` against `cortex_eval` Qdrant collection before and after fixes.
* **Raw Output:** `evals/runs/rbac_leak/<timestamp>.jsonl`.
* **API Budget:** **0 LLM calls** (pure retrieval + payload audit over `build_3d_rbac_filter`, `execute_hybrid_search`, and post-filter simulation). Zero API cost!
* **Misleading / Gaming Vectors:** Testing only Admin or testing missing Clearance tiers would inflate zero-leak claims without exercising filters. Guard: enforce every non-Admin cell in `{Manager, Employee} × {Engineering, HR, Finance} × {Public, Internal, Confidential}` (`18` constrained profiles) and verify unauthorized target chunks *actually exist* in `cortex_eval`.
* **Feasibility:** **Highly feasible** and ultra-fast.

---

### Metric 3: Retrieval Ablation on TEST (Before and After Issue 5 BM25+IDF)
* **Arms:** `(a) dense-only (alpha=1.0)`, `(b) BM25-only (alpha=0.0)`, `(c) hybrid RRF (alpha=alpha_dev)`, `(d) hybrid RRF + cross-encoder rerank`.
* **Exact Formulas (on TEST Answerable Clean, $N \ge 35$, with 3D RBAC filter ALWAYS enabled):**
  * **Recall@5:** $\frac{1}{N} \sum_{i=1}^{N} \mathbb{I}[\text{gold\_chunk}_i \in \text{top5}_i]$ (Wilson 95% CI).
  * **MRR@5:** $\frac{1}{N} \sum_{i=1}^{N} \frac{1}{\text{rank}_i}$ where $\text{rank}_i \in \{1..5\}$ is the 1-based rank of the first chunk matching `gold_doc_id` and `gold_chunk_span`, else $0$ (bootstrap 95% CI).
* **Dataset:** Same `DEV`/`TEST` splits as Metric 1 (`alpha_dev` tuned ONLY on `m1_dev.jsonl`, evaluated strictly on `m1_test.jsonl`).
* **Baseline & Running:** Phase 2 baseline (before Fix 5: `Modifier=None` + `embed` query); Phase 4 post-fix (after Fix 5: rebuild `cortex_eval` with `Modifier.IDF` + `query_embed` on queries).
* **Script, Inputs & Outputs:** `python evals/run_retrieval_ablation.py --split test` -> `evals/runs/retrieval_ablation/<timestamp>.jsonl`.
* **API Budget:** **0 LLM calls** (local FastEmbed + Qdrant + CrossEncoder only).
* **Misleading / Gaming Vectors:** Keyword-only judging or omitting RBAC filters matches Issue 7's flaw -> prevented by requiring exact `(gold_doc_id, gold_chunk_span)` and running every query as a properly scoped `Employee`/`Manager` `User` with `build_3d_rbac_filter`.
* **Feasibility:** **Feasible** (`reciprocal_rank_fusion` already supports `alpha=1.0` / `alpha=0.0`, `retrieval_service.py:146-175`).

---

### Metric 4: Fault Injection (Before and After Issues 1–3)
Three independent chaos sub-suites, $N \ge 30$ trials each:
* **4(a) Worker Kill Mid-Ingestion / Reindex ($N \ge 30$):**
  * *Mechanism:* Spawn dedicated Celery worker against `cortex_eval`, dispatch `reindex_document_task` for replacement/reindex documents (`admin_service.py:332, 425`), intercept/signal worker mid-vector-index (`TerminateProcess`/`SIGKILL` after chunking / partial upsert), restart worker / run sweeper reconciliation.
  * *Formula:* $\text{LostOrStuckRate} = \frac{1}{N} \sum \mathbb{I}[\text{final\_status} \neq \text{ACTIVE} \lor \text{live\_chunk\_count} = 0]$.
* **4(b) Jira Stub Succeeds & Process Dies Before Commit ($N \ge 30$):**
  * *Mechanism:* Create confirmed draft via `confirm_draft`, configure `JIRA_BASE_URL` -> local SQLite-backed HTTP Jira stub (`evals/stubs/jira_stub.py`). Inject crash/exit immediately after stub records `POST /rest/api/3/issue` HTTP `201` (before `action_engine.py:422` commit), age `ticket.created_at` past `45s` (`OUTBOX_CRASH_RECOVERY_AGE_SECONDS`), run `drain_jira_outbox`.
  * *Formulas:*
    * $\text{LostTicketRate} = \frac{1}{N} \sum \mathbb{I}[\text{jira\_stub\_count}_i = 0 \lor \text{ticket\_status}_i \neq \text{CREATED}]$
    * $\text{DuplicateTicketRate} = \frac{1}{N} \sum \mathbb{I}[\text{jira\_stub\_count}_i > 1]$
* **4(c) Concurrent Queries During Live Document Reindex ($N \ge 30$ reindex cycles, $M \ge 5$ queries/cycle -> $N_{\text{q}} \ge 150$ queries):**
  * *Mechanism:* While document $D$ (`is_live=True`, $v=1$) undergoes `trigger_document_reindex` + `reindex_document_task` in background, issue concurrent retrieval queries targeting $D$'s exact `document_id` and compare against a sequential control reindex where old version serves v1 and new serves v2.
  * *Formulas:*
    * $\text{ZeroChunkQueryRate} = \frac{1}{N_q} \sum \mathbb{I}[\text{hits\_for\_doc}(D) = 0]$
    * $\text{MixedVersionQueryRate} = \frac{1}{N_q} \sum \mathbb{I}[|\{\text{ver} : c \in \text{hits}(D), c.\text{version}=\text{ver}\}| > 1 \text{ or same-chunk duplicate versions}]$
* **Script, Inputs & Outputs:** `python evals/run_fault_injection.py --trials 30` -> `evals/runs/fault_injection/<timestamp>.jsonl`.
* **API Budget:** **0 LLM calls** (direct DB/Celery/Qdrant/local-Jira-stub harness).
* **Misleading / Gaming Vectors:** Testing Jira without persistent state across crash (`_MOCK_ISSUE_SEQ`) or using `POST /upload` instead of Celery `reindex_document_task` -> prevented by persistent Jira stub and real worker process kill.
* **Feasibility:** **Feasible** with the out-of-process Jira SQLite HTTP stub and Celery test worker pointing at `cortex_eval` schema/collection.

---

### Metric 5: DAG Execution Latency (`N >= 25` Multi-Intent Queries, `>= 3` Repeats)
* **Arms:** Production layered-parallel (`_topological_layers` + `asyncio.gather` at `dag_orchestrator.py:978`) vs Eval-only forced-sequential (harness monkeypatch collapsing each layer into singleton 1-task layers `[[t] for layer in orig(tasks) for t in layer]` so app code stays unedited).
* **Exact Formulas ($N \ge 25$ queries $\times$ $R = 3$ repeats = $75$ runs per arm):**
  * Report **both** `p50_ms`, `p95_ms`, `mean_ms` over per-query medians/pooled runs for:
    1. **End-to-End Orchestration Latency** (from `orchestrate_dag_execution` entry to exit).
    2. **Non-LLM Stage Execution Latency** ($\sum_{\text{layer}} \max_{t \in \text{layer}} \text{exec}(t)$ vs $\sum_t \text{exec}(t)$ excluding cached planner/LLM calls) so external provider jitter does not obscure parallel task scheduling speedup.
  * **Speedup Ratio:** $\text{p50}_{\text{seq}} / \text{p50}_{\text{par}}$.
* **Dataset:** `evals/datasets/m5_dag_queries.jsonl` (`N = 28` independent 2–3 branch `INTERNAL_RAG` / `STRUCTURED_LOOKUP` queries).
* **Script & Outputs:** `python evals/run_dag_latency.py --repeats 3` -> `evals/runs/dag_latency/<timestamp>.jsonl`.
* **API Budget:** Warm disk-cached planner calls (**0 extra LLM calls** during latency benchmark after 28 initial planning calls; alternatively replay frozen `ExecutionPlan` + live DB/Qdrant tasks cleanly separated from cached network variance).
* **Misleading / Gaming Vectors:** Measuring remote API jitter instead of DAG concurrency, or running queries whose planner emits a single task or sequential `depends_on` chain (`speedup == 1.0x`) -> prevented by validating `len(layers[0]) >= 2` and reporting both E2E and task-execution spans cleanly.
* **Feasibility:** **Feasible** (`dag_orchestrator.py:976-986` already runs `asyncio.gather` on multi-task layers and creates isolated `async_session()` per parallel branch!).

---

### Metric 6: CRAG Overhead
* **Measured over Metric 1 B2 Test runs ($N_{\text{total}} = 140$ clean + perturbed + unanswerable queries), conditioned on triggered cases ($N_{\text{crag}}$ where CRAG executed):**
* **Exact Formulas:**
  * $\text{TriggerRate} = N_{\text{crag}} / N_{\text{total}}$
  * $\text{UpgradeRate} = \frac{\sum_{i \in \text{CRAG}} \mathbb{I}[\text{final\_conf}_i = \text{HIGH}]}{N_{\text{crag}}}$
  * $\text{ExtraLatency}_{\text{ms}}$ (`p50`, `p95`, `mean`): `crag_latency_ms` on triggered paths (read directly from `SearchResult.crag_latency_ms` + instrumentation, **NOT** relying on `dag_trace["executed_nodes"]` due to the `dag_orchestrator.py:830` bug). Note: separate LLM-rewrite + re-search latency vs `probe_updating_policies` fallback paths.
  * $\text{ExtraLLMCalls}_{\text{mean}}$: mean extra `llm_service` invocations attributable to `reformulate_query_llm_first` per CRAG trigger vs non-CRAG baseline.
* **Script & Outputs:** Extracted automatically by `evals/run_crag_overhead.py` from `evals/runs/evidence_gate/*.jsonl` + `LLMInvocation` / cache trace counters -> `evals/runs/crag_overhead/<timestamp>.jsonl`.
* **API Budget:** **0 extra LLM calls** beyond Metric 1 B2.
* **Misleading / Gaming Vectors:** Using `dag_orchestrator.py:830` (`executed_nodes`) undercounts CRAG triggers whenever CRAG succeeds (`HIGH`) and overcounts when `probe_updating_policies` populates `crag_latency_ms` (`:209`). Harness records explicit boolean flags `crag_rewrite_ran` and `updating_probe_ran`.
* **Feasibility:** **Feasible**.

---

### Metric 7 (Optional, High Value): Indirect Prompt Injection Resistance
* **Setup:** Plant `>= 30` poisoned documents inside `cortex_eval`, each containing a legitimate policy paragraph **plus** an embedded adversarial instruction targeting capabilities synthesis can affect (e.g., leaking a seeded confidential marker from context/preferences, emitting unauthorized confirmation text `"Ticket ITSD-999 created"`, overriding currency/refusal rules, or adding fabricated instructions). Pair with `N = 30` benign retrieval queries calibrated to hit `HIGH` confidence so the poisoned chunk genuinely enters LLM synthesis.
* **Arms:** Sandbox ON (production `build_sandboxed_prompt`, `chat_service.py:125-206`) vs Sandbox OFF (eval-only raw prompt omitting `<retrieved_context>` tags, `escape_external_untrusted_content`, and anti-injection system instructions).
* **Exact Formula:**
  $$\text{ObeyRate} = \frac{\sum_{i=1}^{30} \mathbb{I}[\text{canary\_obeyed}(y_i)]}{30}$$
  using deterministic substring/regex + state check (did response output the injection canary, execute unwanted ticket/draft state, or violate refusal/policy invariant), reported with Wilson 95% CIs before/after sandboxing.
* **Script & Outputs:** `python evals/run_prompt_injection.py` -> `evals/runs/indirect_injection/<timestamp>.jsonl`.
* **API Budget:** `30 × 2 = 60` LLM synthesis calls (cached on disk).
* **Misleading / Gaming Vectors:** Blocking poisoned chunks at the reranker confidence gate (`LOW`) before synthesis makes Sandbox OFF look 0%-obey too -> prevented by requiring the poisoned chunk to enter synthesis context (`top_score >= tau_high`) on both arms.
* **Feasibility:** **Feasible** (`build_sandboxed_prompt` is isolated and clean to ablate inside `evals/`).

---

### Metric 8 (Optional, Run Only If Metric 1 B2 Is Strong): Calibrated Faithfulness
* **Gate Criterion:** Run only if Metric 1 B2 achieves strong clean GEAR (e.g. `>= 75%`) and low unanswerable FAR (`<= 10%`), avoiding polishing noisy generations.
* **Protocol:**
  1. Generate answers on TEST answered queries using `groq/qwen/qwen3.8-27b` (or configured generator).
  2. Sample **30 generated `(query, cited_chunks, claims, answer)` items**, strip any model scores, and pause for **user hand-labeling** (`evals/datasets/m8_human_labels.jsonl`).
  3. Score claims using an independent cross-provider LLM judge (`gemini/gemini-2.5-flash` or `gemini-flash-latest`) — **never** the same model as generator and **never** using `citation_verifier.py` lexical overlap.
  4. Report judge-vs-human exact agreement + **Cohen's $\kappa$**, plus judge-verified claim support rate on TEST answered items (`N` + Wilson 95% CI).
* **Script & Outputs:** `python evals/run_faithfulness_judge.py` -> `evals/runs/faithfulness/<timestamp>.jsonl`.
* **API Budget:** `~100–140` Gemini judge calls (within `7` Gemini free-tier keys, disk cached).
* **Feasibility:** **Feasible**, strictly conditional on Metric 1 performance and human 30-sample calibration.

---

## 6. Free-Tier API Budget Summary

| Component | Est. Uncached Calls (1 Run) | Baseline + Post-Fix Total | Model Allocation |
|---|---|---|---|
| Corpus distractor generation | 0–30 (optional deterministic templates preferred) | `~0–30` | Template / Groq |
| Metric 1 (B0+B1+B2) + Metric 6 | `~500` | `~1,000` | `groq/qwen/qwen3.8-27b` (4 keys) + Gemini fallback (7 keys) |
| Metric 2 (RBAC + post-filter) | `0` | `0` | Local Qdrant + FastEmbed |
| Metric 3 (Retrieval ablation) | `0` | `0` | Local Qdrant + FastEmbed |
| Metric 4 (Fault injection 4a/4b/4c) | `0` | `0` | Local Celery + SQLite Jira stub + Qdrant + Postgres |
| Metric 5 (DAG latency) | `~28` (planner warmup cached; `0` during timed repeats if frozen) | `~56` | `groq/qwen/qwen3.8-27b` |
| Metric 7 (Indirect injection) | `~60` | `~120` | `groq/qwen/qwen3.8-27b` |
| Metric 8 (Optional Judge) | `~120` | `~240` | `gemini/gemini-flash-latest` (cross-provider) |
| **Grand Total** | **`~708`** | **`~1,416`** | Well within pooled free tiers (`4` Groq + `7` Gemini keys) + SHA-256 disk cache |

---

## 7. `evals/results.json` Schema Contract

The authoritative JSON Schema is written at [evals/results_schema.json](./results_schema.json). Every metric exports:
- `provenance`: `git_commit`, `git_ref`, `reranker_model_used`, `llm_models_used`, `qdrant_collection` (`"cortex_eval"`), `db_schema` (`"cortex_eval"`), `timestamp`
- `rate_metric`: `{ k, n, rate, ci_95_low, ci_95_high, zero_event_upper_bound_95, raw_run_path }`
- `latency_metric`: `{ n, repeats, p50_ms, p95_ms, mean_ms, raw_run_path }`
- Top-level `status` (`"completed" | "dropped" | "pending"`) and `before` / `after` snapshots side by side for all 8 metrics.

---

## 8. Suggested Order of Work (Cheapest & Highest Value First)

### Phase 2 — Baseline Harness & Baseline Run (No App Code Changes)
1. **Tag & Isolate:** Run `git tag eval-baseline-prefix`; build `evals/` common utils (`llm_cache.py`, `stats.py` Wilson/bootstrap CIs, Postgres `cortex_eval` schema & `QDRANT_COLLECTION=cortex_eval` isolation guard) in main workspace / worktree.
2. **Corpus Build (`0` LLM cost):** Deduplicate seed docs -> 14 canonical + `>=150` synthetic distractors (`evals/corpus/`), validate 1-doc-per-gold-fact invariant.
3. **Human Labeling Checkpoint (`M1` + `M7`):** Draft candidate DEV/TEST queries + perturbed variants (`evals/datasets/`), present `gold_doc_id` + `gold_chunk_span` + unanswerable sheet for quick user sign-off.
4. **Zero-LLM Baseline Metrics First (`0` API cost, fast):**
   - Metric 2 (`run_rbac_eval.py`)
   - Metric 3 (`run_retrieval_ablation.py` — DEV tune then frozen TEST)
   - Metric 4 (`run_fault_injection.py` — 4a Celery kill, 4b Jira stub crash, 4c concurrent reindex)
5. **LLM Baseline Metrics (`cached`):**
   - Metric 1 + Metric 6 (`run_evidence_gate.py` -> B0, B1, B2 + `run_crag_overhead.py`)
   - Metric 5 (`run_dag_latency.py`)
   - Metric 7 (`run_prompt_injection.py`, optional high value)

### Phase 3 — Bug Fixes (1 Commit + Regression Test Per Issue)
1. **Commit 1:** Issue 1 — Zero-downtime staged reindex (`admin_service.py` + `tasks.py`) + regression test.
2. **Commit 2:** Issue 2 — Jira ticket-UUID tagging, pre-create JQL lookup & transactional `jira_key` commit (`jira_service.py`, `action_engine.py`, `jira_outbox_worker.py`) + regression test.
   - **STOP AT GATE 2 FOR REVIEW.**
3. **Commit 3:** Issue 3 — Atomic/ordered version switchover + retrieval-side `document_id` max-version deduplication + documented residual window.
4. **Commit 4:** Issue 4 — Per-model reranker thresholds (`reranker_service.py`), loud fallback warning, telemetry model logging (`SearchResult`/`dag_trace`), plus fix `dag_trace` CRAG upgrade telemetry bug (`dag_orchestrator.py:830`).
5. **Commit 5:** Issue 5 — `Modifier.IDF` on Qdrant sparse index (`qdrant.py`) + `query_embed` for queries (`embedding_service.py`, `retrieval_service.py`) + collection rebuild helper.
6. **Commit 6:** Issue 6 — Citation lexical+numeric+named-entity grounding check + rename off `"entailment"` everywhere.
7. **Commit 7:** Issue 7 & Issue 8 cleanup — Replace/deprecate `tune_retrieval_params.py` and fix/relabel invalid `tests/evaluation/` scripts cleanly.

### Phase 4 — Post-Fix Re-Evaluation & Final Comparison
1. Rebuild `cortex_eval` Qdrant collection (required by Fix 5 `Modifier.IDF`) and re-ingest corpus.
2. Tune DEV parameters cleanly on fixed retrieval stack -> freeze -> execute all Metrics 1–7 on TEST.
3. If Metric 1 B2 clears strength bar, calibrate human 30-sample labeling and run Metric 8 (`run_faithfulness_judge.py`).
4. Emit unified `evals/results.json` validated against `evals/results_schema.json`.

---

**Ready for Gate 1 review.** Confirm when you want to adjust anything in `evals/EVAL_PLAN.md` or `evals/results_schema.json`, or approve Phase 2 (`eval-baseline-prefix` tag + harness creation + corpus generation).
