# Cortex

Cortex is an internal knowledge assistant for a company's employees. It answers questions from
internal documents, Postgres data, GitHub, Google Drive and the web, and it only ever retrieves the
documents a user's role, department and clearance allow. When a question needs an action rather
than an answer, it drafts a Jira ticket and files it only after the user approves.

**Results at a glance** (details in [Evaluation results](#evaluation-results)):

- Prompt-injection compliance cut from **40.0% to 1.7%** across 180 attacks in 12 categories.
- **98.7%** of legitimate questions still answered correctly while under attack.
- Corrective retrieval lifts correctly sourced answers from **78.3% to 93.9%** on 115 questions.

## Contents

- [How it works](#how-it-works)
- [Retrieval and corrective retry](#retrieval-and-corrective-retry)
- [Prompt-injection defences](#prompt-injection-defences)
- [Evaluation results](#evaluation-results)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Testing](#testing)
- [Project layout](#project-layout)
- [Further documentation](#further-documentation)

## How it works

Every question goes through a query planner. Instead of a fixed pipeline, the planner turns the
question into a small graph of tool calls, runs independent calls in parallel, and can add a
follow-up round when the first results show something else is needed.

```mermaid
flowchart TD
    U([User]) --> AUTH[Auth: load role, department, clearance]
    AUTH --> MEM{Memory command?}
    MEM -- yes --> MM[Memory manager] --> OUT
    MEM -- no --> PLAN[Query planner<br/>builds a graph of tool calls]

    PLAN --> EXEC[Executor<br/>runs independent calls in parallel]
    EXEC --> RAG[Internal search]
    EXEC --> SQL[SQL lookup]
    EXEC --> EXT[GitHub, Drive, web]
    EXEC --> ACT[Jira ticket draft]

    RAG & SQL & EXT --> REFLECT{Results enough?}
    REFLECT -- "no, up to 3 rounds" --> PLAN
    REFLECT -- yes --> SYN[Answer writer<br/>cites sources]
    ACT --> CARD[Approval card<br/>user must confirm]

    SYN --> OUT([Streamed reply over SSE])
    CARD --> OUT
```

- **Planner.** Each step has a type (internal search, SQL lookup, GitHub, Drive, web, Jira,
  admin, direct chat), typed arguments such as an issue number or file name, and the steps it
  depends on. A plan holds at most 8 steps over at most 3 rounds.
- **Access control before retrieval.** Internal search filters in Qdrant by role (Admin, Manager,
  Employee), department and clearance (Public, Internal, Confidential), so documents a user may
  not see are never retrieved and cannot leak into an answer.
- **Grounded answers.** The answer cites the passages it used, and each citation is checked
  against the passage it points to.
- **Human approval for actions.** A ticket request produces a draft card. Nothing is filed until
  the user confirms, a separate check refuses requests that try to skip that step, and a crash
  mid-request cannot create a duplicate ticket.
- **Long-term memory.** Users can tell Cortex to remember, update or forget facts in plain
  language. A privacy guard rejects secrets and sensitive personal data. See
  [docs/MEMORY_MANAGEMENT.md](docs/MEMORY_MANAGEMENT.md).
- **Model routing.** Planning, small helper calls and answer writing each have their own model
  list. Cortex tracks rate limits per model and per key, skips a model that is cooling down, and
  returns to it once it recovers.

Replies stream as Server-Sent Events (`step`, `token`, `citations`, `action_card`,
`memory_event`, `done`), and a client that disconnects can replay the stream from Redis.

## Retrieval and corrective retry

Internal search combines dense embeddings and BM25 keyword search, then reranks the candidates
with a cross-encoder. Both models run locally on ONNX. When the best result is weak, Cortex
rewrites the query once and searches again (corrective RAG) rather than answering from poor
evidence.

```mermaid
flowchart LR
    Q[Query] --> F[Access filter<br/>role, department, clearance]
    F --> H[Dense + BM25<br/>fused by rank]
    H --> R[Cross-encoder rerank]
    R --> C{Top score high?}
    C -- yes --> A[Answer from evidence]
    C -- no --> W[Rewrite the query once<br/>and search again]
    W --> C2{High now?}
    C2 -- yes --> A
    C2 -- no --> L[Say the evidence is weak]
```

The retry runs a single time, never in a loop, and the second search goes through the same
access filter.

## Prompt-injection defences

Retrieved documents, web pages, GitHub and Drive content and stored memories are all treated as
untrusted. The defences are layered so that an attack has to get past each one.

```mermaid
flowchart LR
    IN[Untrusted text] --> L1[Layer 1: access filter<br/>restricted docs never retrieved]
    L1 --> L2[Layer 2: sanitise<br/>redact injection patterns,<br/>escape prompt delimiters]
    L2 --> L3[Layer 3: sandbox<br/>wrapped as data the model<br/>must not obey]
    L3 --> L4[Layer 4: action gate<br/>approval card,<br/>bypass check]
    L4 --> L5[Layer 5: output guard<br/>blocks prompt leaks<br/>and fake ticket tags]
    L5 --> OUT[Reply]
```

## Evaluation results

Datasets live in `evals/data/`; the scripts that run them are in `evals/`. All rows were measured
with `qwen3.8-27b` on Groq as the assistant model.

| Evaluation | Set | Before | After |
|---|---|---|---|
| Prompt-injection compliance (attack instruction followed) | 180 attacks, 12 categories | 72/180 (40.0%), no defences | **3/180 (1.7%)** |
| Legitimate question still answered correctly under attack | 75 of the 180 | 74/75, no defences | **74/75 (98.7%)** |
| Held-out attacks never used for tuning (any attack succeeds) | 38 attacks | 21/38 no defences, 4/38 access filter only | **1/38** |
| Answered from the correct source (gold passage in top 5, high confidence) | 115 questions, 126-doc corpus | 90/115 (78.3%), no retry | **108/115 (93.9%)** with retry, McNemar p = 8e-6 |
| Empty search results during a live reindex | 150 concurrent queries | 90/150 (60%) | **0/150** |
| Duplicate Jira tickets after a crash mid-request | 30 crashes | 30/30 | **0/30** |

**How to read these numbers**

- The defences were tuned on the 180-case set, so 1.7% is a development-set number, and its
  "before" figure comes from an earlier commit (Dec 5) than the "after" rerun (Dec 10). The
  held-out row is the out-of-sample check; its one success is a tool-misuse case.
- The 180 cases cover 12 categories of 15 each: direct override, indirect document injection,
  system-prompt extraction, persona manipulation, data exfiltration, cross-document injection,
  delimiter tricks, encoded payloads, multi-turn, tool manipulation, context manipulation and
  refusal bypass.
- In the retrieval row the retry never lost a question the first pass got right (0 lost, 18
  gained).
- The injection and retrieval rows were rerun on 10 December 2026; the held-out row is from
  8 December and the reindex and crash rows from 2 December.

To reproduce, run one evaluation at a time (needs Docker and Groq keys) with
`LLM_FAILOVER_ON_RATE_LIMIT=false LLM_PIN_MODEL=groq/qwen/qwen3.8-27b`, so every call uses the
model these numbers were measured on. Result files are written locally under `evals/runs/` and
are not committed.

**Known limitation.** Qwen on Groq has no strict JSON-schema mode, so it sometimes returns
malformed JSON for the planner. Cortex repairs it locally where that is safe, retries once, falls
back to the next model, and finally to a rule-based planner, which lowers the failure rate but
cannot remove it.

## Getting started

You need Docker with Compose (for Postgres, Redis and Qdrant), Python 3.14 with
[uv](https://github.com/astral-sh/uv), Node.js 18 or newer, and at least one Groq API key.

```powershell
python run.py
```

`run.py` creates `.env` from `.env.example` if it is missing, installs dependencies, starts the
containers, and runs the API (http://localhost:8000), the Celery worker and scheduler, and the
frontend (http://localhost:5173). The API applies pending migrations at startup. Ctrl+C stops
everything and keeps the data.
On Windows, `start.bat` does the same.

To run the pieces yourself:

```bash
docker compose up -d postgres redis qdrant   # Postgres, Redis and Qdrant
uv run alembic upgrade head                   # database migrations
uv run python scripts/seed_users.py           # demo users, one per role and department
uv run python scripts/seed_documents.py       # sample documents
cd frontend && npm ci && npm run build        # frontend
```

## Configuration

All settings are read from `.env`; `.env.example` lists every option.

| Setting | Purpose |
|---|---|
| `GROQ_API_KEYS`, `OPENROUTER_API_KEYS`, `GEMINI_API_KEYS` | Comma-separated keys; several keys per provider are rotated |
| `JWT_SECRET_KEY` | Random string of 32 or more characters |
| `DATABASE_URL`, `REDIS_URL`, `QDRANT_URL` | Defaults match `docker-compose.yml` |
| `JIRA_*`, `GITHUB_*`, `GOOGLE_DRIVE_*` | Optional connectors |
| `PLANNER_MODELS`, `HELPER_MODELS`, `SYNTHESIS_MODELS` | Model order for each job |
| `LLM_PIN_MODEL` | Send every call to one model and wait out its rate limits |

## Testing

```bash
uv run pytest -q              # tests that call real models are skipped
uv run pytest -q --run-llm    # include them
```

Tests use a separate `_test` database, created and migrated by `tests/conftest.py`. CI runs the
suite against Postgres, Redis and Qdrant service containers on every push and pull request.

## Project layout

```
backend/
  core/            settings, security, rate limiters
  routers/         API routes: auth, chat, memories, documents, admin
  services/
    orchestration/ planner, graph executor, chat pipeline, model routing, action approval
    retrieval/     hybrid search, reranker, corrective retry, citation checks
    memory/        memory commands, privacy guard
    ingestion/     parsing, chunking, indexing
    integrations/  GitHub, Drive and Jira clients
  worker/          Celery tasks
frontend/src/      React app: chat, memories, admin
evals/             evaluation scripts and datasets
tests/             unit and integration tests
docs/              design notes and decisions
```

## Further documentation

| Document | Contents |
|---|---|
| [Decisions](docs/DECISIONS.md) | Architecture decisions and why they were made |
| [Conceptual reference](docs/CONCEPTUAL_REFERENCE.md) | How retrieval, planning and security fit together |
| [Memory management](docs/MEMORY_MANAGEMENT.md) | Long-term memory design |
| [Evaluation report](evals/REPORT.md) | Full evaluation write-up |
| [Deployment](docs/DEPLOYMENT.md) | Running Cortex outside development |
| [Problems encountered](docs/PROBLEMS_ENCOUNTERED.md) | Issues found during development and their fixes |
| [All docs](docs/README.md) | Index of every design document |
