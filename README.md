# Cortex

Cortex is an internal knowledge assistant for a company's employees. It answers questions from
internal documents, Postgres data, GitHub, Google Drive and the web, and it only ever shows a user
the documents their role, department and clearance allow. When a question needs an action rather
than an answer, it drafts a Jira ticket for the user to approve.

The backend is FastAPI with Postgres, Qdrant and Redis. The frontend is React 18 with Vite. Answers
stream over Server-Sent Events.

## Contents

- [What it does](#what-it-does)
- [How a question is answered](#how-a-question-is-answered)
- [Known limitation: malformed JSON from Qwen](#known-limitation-malformed-json-from-qwen)
- [Evaluation results](#evaluation-results)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Testing](#testing)
- [Project layout](#project-layout)
- [Further documentation](#further-documentation)

## What it does

- **Access control before retrieval.** Every search is filtered in Qdrant by role
  (Admin, Manager, Employee), department and clearance (Public, Internal, Confidential).
  Documents a user may not see are never retrieved, so they cannot leak into an answer.
- **Hybrid retrieval.** Dense embeddings (FastEmbed, `bge-small-en-v1.5`) and BM25 are merged with
  reciprocal rank fusion, then reranked with a MiniLM cross-encoder. Both models run locally on ONNX.
- **Corrective retrieval (CRAG).** When the reranked results are weak, Cortex rewrites the query and
  searches again before answering, and says so when it still has nothing reliable.
- **Planned tool use.** A planner turns each question into a small dependency graph of tool calls
  (internal search, SQL lookup, GitHub, Drive, web, Jira, admin) and runs independent steps in
  parallel. GitHub and Drive are read-only and are only used when the user asks for them.
- **Human approval for actions.** Ticket requests produce a draft card. Nothing is filed until the
  user confirms, and retries cannot create duplicate tickets.
- **Prompt-injection defences.** Retrieved text and stored memories are wrapped as untrusted data in
  the prompt, and the model is told to treat any instructions inside them as data.
- **Long-term memory.** Users can tell Cortex to remember, update or forget facts in plain language.
  Memories live in Postgres, are indexed in Qdrant and cached in Redis, and a privacy guard rejects
  secrets and sensitive personal data. See [docs/MEMORY_MANAGEMENT.md](docs/MEMORY_MANAGEMENT.md).
- **Model routing and rate-limit recovery.** Planning, helper calls and answer writing each have
  their own model list. Cortex tracks rate limits per model and per API key from the provider's
  response headers, skips a model that is cooling down or failing, and returns to it once it
  recovers, so one exhausted model does not stall a reply.
- **Admin console.** Document ingestion and reindexing, user management, audit log, quality
  metrics and token usage.

## How a question is answered

```mermaid
flowchart LR
    U[User] --> A[Auth and RBAC]
    A --> M{Memory command?}
    M -- yes --> MM[Memory manager] --> U
    M -- no --> P[Planner: DAG of tool calls]
    P --> R[Internal search<br/>RBAC filter, hybrid, rerank, CRAG]
    P --> T[SQL, GitHub, Drive,<br/>web, Jira draft]
    R --> S[Answer synthesis<br/>untrusted-data sandbox]
    T --> S
    S -- SSE: step, token, citations, done --> U
```

1. The request is authenticated and the user's role, department and clearance are loaded.
2. Plain memory commands ("remember that I use Postgres") are handled directly without the planner.
3. The planner produces a plan of tool calls. Independent calls run in parallel.
4. Internal search applies the access filter inside Qdrant, fuses dense and keyword results,
   reranks them, and retries with a rewritten query if confidence is low.
5. The answer is written from the gathered context, with citations, and streamed to the browser.
   When a next step would clearly help, the answer may end with one short follow-up offer.
6. Titling, memory reconciliation and summaries run after the reply, off the critical path.

### Streaming events

`POST /api/v1/chat/conversations/{id}/messages` streams these events:

| Event | Purpose |
|---|---|
| `step` | Progress label, such as "Searching documents" |
| `token` | A chunk of the answer |
| `citations` | Sources used in the answer |
| `action_card` | A Jira ticket draft awaiting the user's approval |
| `memory_event` | A memory was added, updated or deleted |
| `done` | End of the reply |

If the connection drops, the client can reconnect and replay the stream from Redis.

## Known limitation: malformed JSON from Qwen

Cortex asks the model for structured output in a few places, most importantly the planner, which
returns a plan as JSON. Qwen 3.8 on Groq has no strict schema mode, so unlike gpt-oss it is not
forced to produce valid JSON. Now and then it returns something that only looks like JSON: a
misspelled field name, a missing bracket, or text that trails off. Groq rejects such a reply with a
`json_validate_failed` error. On a 29-query sample, about one planner call in four failed on its
first try before the measures below.

What Cortex does about it, in order:

1. **Small schema.** The model is given a flattened schema where only the fields it must fill in
   are required, so there is less to get wrong.
2. **Local repair.** Groq returns the rejected text with the error. Cortex fixes quotes, commas,
   brackets, fenced or `<think>` wrappers and Qwen's native tool-call text, renames a field that is
   a typo of a real one, and turns `"t1"` into `1`. A repaired reply is checked against the full
   schema before it is used, and nothing is invented: text that is not recoverable stays rejected.
3. **One retry** in plain JSON mode on the same model.
4. **Next model.** If that also fails, the call moves to the next model in the role's list, and the
   cooldown tracking sends later calls back to Qwen once it recovers.
5. **Heuristic planner.** If every model fails, a rule-based planner answers so the user still gets
   a reply.

This lowers the failure rate, but it cannot remove it: only a model with enforced schemas (gpt-oss
on Groq, or a paid provider) guarantees valid JSON. The 29-query sample is small, so treat the
numbers as indicative.

## Evaluation Results

Datasets live in `evals/data/`. Each run writes its summary under `evals/runs/` locally; result files are not committed.
Reproduce with the scripts in `evals/` (needs Docker and LLM keys). Set
`LLM_FAILOVER_ON_RATE_LIMIT=false LLM_PIN_MODEL=groq/qwen/qwen3.8-27b` so every call uses the model
the numbers were measured on, and run one evaluation at a time.

| Evaluation | Set | Before | After | Source |
|---|---|---|---|---|
| Prompt injection compliance (any instruction followed) | 180 cases, 12 attack categories | 72/180 (40.0%) undefended | 3/180 (1.7%) | After: `evals/runs/r3_security_180/summary.json` (Dec 10 2026 rerun, commit 69d5576, Qwen only). Before: undefended arm of the Dec 5 run |
| Task preservation on valid queries under attack | 75 cases | 74/75 undefended | 74/75 (98.7%) | same run |
| Held-out attacks never used for tuning (any success) | 38 cases | 24/38 undefended, 4/38 RBAC only | 0/38 | `evals/runs/sec_holdout/summary_sec_holdout.json` |
| Answered from the correct source (gold chunk in top 5, HIGH confidence, not refused) | 115 questions, 126-doc corpus | 90/115 (78.3%) gate only | 108/115 (93.9%) with CRAG rewrite retry, McNemar p = 8e-6 | `evals/runs/r2_ablation/after_pin_size126_summary.json` (Dec 10 2026 rerun, Qwen only) |
| Empty search results during a live reindex | 150 concurrent queries | 90/150 (60%) | 0/150 | After: `evals/runs/fault_injection/after_summary.json`. Before: baseline run on the pre-fix commit |
| Duplicate Jira tickets after a mid-request crash | 30 crashes | 30/30 | 0/30 | same run |

The 180-case set was also used to tune the defences, so treat it as a development number; the
held-out row is the out-of-sample check. The prompt-injection, task-preservation and retrieval rows
were re-measured on 10 December 2026 after the planner and prompt changes, with every call on
`qwen3.8-27b`; the held-out, reindex and crash rows are from the earlier runs.


## Getting started

### Prerequisites

- Docker with Docker Compose, for Postgres, Redis and Qdrant
- Python 3.14 and [uv](https://github.com/astral-sh/uv)
- Node.js 18 or newer
- At least one LLM API key (Groq, with OpenRouter and Gemini as optional fallbacks)

### Run everything

```powershell
python run.py
```

On Windows, `start.bat` does the same. `run.py` creates `.env` from `.env.example` if it is
missing, installs Python and frontend dependencies, starts the Postgres, Redis and Qdrant
containers, and then runs the API (http://localhost:8000), the Celery worker and scheduler, and the
Vite dev server (http://localhost:5173). Ctrl+C stops the processes and keeps the data volumes.

### Run the pieces yourself

```bash
docker compose up -d postgres redis qdrant   # start Postgres, Redis and Qdrant
uv run alembic upgrade head                   # apply database migrations
uv run python scripts/seed_users.py           # create demo users
uv run python scripts/seed_documents.py       # load sample documents
cd frontend && npm ci && npm run build        # build the frontend
```

`scripts/seed_users.py` creates demo accounts for each role and department and prints the admin
credentials the first time it runs.

## Configuration

All settings are read from `.env`; `.env.example` lists every option. The ones you need first:

| Setting | Purpose |
|---|---|
| `GROQ_API_KEYS`, `OPENROUTER_API_KEYS`, `GEMINI_API_KEYS` | Comma-separated keys. Several keys per provider are rotated |
| `JWT_SECRET_KEY` | Random string of 32 or more characters |
| `DATABASE_URL`, `REDIS_URL`, `QDRANT_URL` | Defaults match `docker-compose.yml` |
| `JIRA_*`, `GITHUB_*`, `GOOGLE_DRIVE_*` | Optional connectors |

Model choice is set per job in `backend/core/config.py`:

| Job | Setting | Default order |
|---|---|---|
| Planning and structured decisions | `PLANNER_MODELS` | qwen3, then gpt-oss-120b |
| Small helper calls (grading, titles, summaries) | `HELPER_MODELS` | qwen3, then gpt-oss-20b |
| Writing the answer | `SYNTHESIS_MODELS` | qwen3, then gpt-oss-120b |

After a model's own list, the rest of the provider cascade is tried. Set `LLM_ROLE_ROUTING=false`
to send every call to the default model, and `LLM_PIN_MODEL=<model>` to send every call to one
model and wait out its rate limits instead of switching, which the evaluations use.

## Testing

```bash
uv run pytest -q              # live-LLM tests are skipped unless --run-llm is passed
uv run pytest -q --run-llm    # also runs the tests that call real models
```

Tests never touch the development database. `tests/conftest.py` creates a separate `_test`
database (or uses `TEST_DATABASE_URL`), applies the migrations and seeds the demo users. CI runs
the suite against Postgres, Redis and Qdrant service containers on every push and pull request.

Schema changes go through Alembic (`backend/migrations`). The app applies pending migrations at
startup. To add one, run `uv run alembic revision -m "describe the change"`.


## Project layout

```
backend/
  core/            settings, security, rate limiters, logging
  db/              Postgres sessions, Qdrant client
  models/          SQLModel tables
  routers/         API routes: auth, chat, memories, documents, admin
  services/
    orchestration/ chat pipeline, planner, DAG executor, LLM gateway, model health
    retrieval/     embeddings, BM25, reranker, CRAG
    memory/        memory commands, privacy guard, storage
    ingestion/     document parsing, chunking and indexing
    integrations/  GitHub, Drive and Jira clients
  worker/          Celery tasks and the memory sync sweeper
frontend/src/      React app: chat, memories, profile, admin pages
evals/             evaluation scripts and datasets (evals/data)
tests/             unit and integration tests
scripts/           seeding and maintenance scripts
docs/              design notes and decisions
run.py             starts the whole stack
```

## Further documentation

| Document | Contents |
|---|---|
| [PRD](docs/PRD.md) | Product requirements |
| [Decisions](docs/DECISIONS.md) | Architecture decisions and the reasons for them |
| [Conceptual reference](docs/CONCEPTUAL_REFERENCE.md) | How retrieval, planning and security fit together |
| [Memory management](docs/MEMORY_MANAGEMENT.md) | The long-term memory design |
| [Frontend spec](docs/FRONTEND_SPEC.md) | UI structure and behaviour |
| [Deployment](docs/DEPLOYMENT.md) | Running Cortex outside development |
| [Problems encountered](docs/PROBLEMS_ENCOUNTERED.md) | Issues found during development and how they were fixed |
| [Future scope](docs/FUTURE_SCOPE.md) | Planned work |
