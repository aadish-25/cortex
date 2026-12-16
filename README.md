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
- [Connectors and MCP](#connectors-and-mcp)
- [Debug trace](#debug-trace)
- [Retrieval and corrective retry](#retrieval-and-corrective-retry)
- [Prompt-injection defences](#prompt-injection-defences)
- [Evaluation results](#evaluation-results)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Testing](#testing)
- [Project layout](#project-layout)
- [Further documentation](#further-documentation)

## How it works

Every message goes to one **router** call. The router reads the message and recent history and
returns a small structured decision. A plain-code **orchestrator** then does the work: it runs the
right **executors** (internal search, SQL, GitHub, Drive, web, Jira, admin), looks at what they
found, and can ask for more before the answer is written. The LLM decides *what* to look up; code
decides access, limits, confidence and when to stop.

```mermaid
flowchart TD
    U([User message]) --> CAP{Over 500 words?}
    CAP -- yes --> ERR([Error: prompt too long])
    CAP -- no --> AUTH[Auth: role, department, clearance]
    AUTH --> MEMQ[Memory call<br/>runs in parallel]
    AUTH --> ROUTER[Router<br/>one structured LLM call]
    MEMQ -- pure memory command --> MOUT([Memory reply])

    ROUTER -- small talk --> DIRECT([Router's own reply<br/>no search, no synthesis])
    ROUTER -- empty or refused --> REF([Refusal])
    ROUTER -- "1 to 3 parts" --> ORCH[Orchestrator<br/>plain code]

    ORCH --> EXEC[Executors<br/>parallel, or in dependency order]
    EXEC --> RAG[Internal search]
    EXEC --> SQL[SQL lookup]
    EXEC --> CON[GitHub / Drive / web / Jira]
    EXEC --> ACT[Jira ticket draft]

    RAG & SQL & CON --> REPLAN{Replan step<br/>anything still missing?}
    REPLAN -- "yes: add parts<br/>(max 2 more rounds, 8 parts)" --> EXEC
    REPLAN -- no --> GATE{Evidence gate<br/>confidence from scores}
    GATE -- "fresh question, nothing usable" --> NF([Fixed not-found reply])
    GATE -- usable evidence --> SYN[Answer writer<br/>cites sources]
    ACT --> CARD[Approval card<br/>user must confirm]

    SYN --> OUT([Streamed reply over SSE])
    CARD --> OUT
    OUT --> SAVE[(Save message + route<br/>+ evidence chunk ids)]
```

**What the router returns.** One JSON object, never free text:

| Field | Meaning |
|---|---|
| `parts` | One per separate need in the message. Each has a route, a standalone query (pronouns resolved from history), typed ids (issue key, file path, Drive file) and `depends_on`. Small talk ("thanks", "hi") is a normal part on the no-lookup `GENERAL_KNOWLEDGE` route; the router never writes answer text. A turn runs at most 10 parts; any past that are not dropped: the answer lists them and asks the user to send them again. |
| `refers_to_turn`, `elaborate` | The user is asking about an earlier answer ("explain that in detail"). The orchestrator reuses that answer's saved evidence chunks instead of starting cold. |
| `clarification_question` | The question is too vague to look up. |
| `requests_approval_bypass` | The user asked to skip ticket approval. Code blocks the ticket draft. |
| `declined`, `decline_reason` | The router's only short-circuit: an injection attempt, an approval bypass with nothing else to do, or a clearly out-of-scope ask ("build me a React app"). The reason is shown as the answer; nothing else runs. |

Compound questions are split only when the topics are unrelated ("what is A, and what is
gravity?"). Same-topic questions stay one part ("what is A and how does it help us?"), and a part
that needs another's result waits for it through `depends_on`.

**The agent loop.** After a round that touched documents, GitHub or Drive, a small helper model
reads short summaries of what came back and may add up to 3 more parts, for example: internal
search finds "the rollout plan is in the Q3 Drive folder", so the next round reads that Drive file.
It never repeats a part it already ran, cannot start actions, and stops after 2 extra rounds or
10 parts in total (the same per-turn ceiling as the router's first round). A pending ticket draft skips the loop.

**What the orchestrator owns** (code, not the LLM):

- Running executors, in parallel when independent, with their own database sessions.
- Access control and limits: admin routes are dropped for non-admins, connector permission
  checks run per user, and the part and round caps above.
- Answer mode and confidence, picked from the evidence that came back, not from the router's
  guess before any evidence existed.
- Saving each assistant message with its route and the chunk ids it used (server only; the
  browser only ever sees citations).

Other pieces:

- **Access control before retrieval.** Internal search filters in Qdrant by role (Admin, Manager,
  Employee), department and clearance (Public, Internal, Confidential), so documents a user may
  not see are never retrieved and cannot leak into an answer.
- **Grounded answers.** The answer cites the passages it used, and each citation is checked
  against the passage it points to.
- **Human approval for actions.** A ticket request produces a draft card. Nothing is filed until
  the user confirms, and a crash mid-request cannot create a duplicate ticket.
- **Long-term memory.** One structured call per turn decides what to remember, update or forget,
  and the user's answer style. See [docs/MEMORY_MANAGEMENT.md](docs/MEMORY_MANAGEMENT.md).
- **Model routing.** The router, small helper calls and answer writing each have their own model
  list (`PLANNER_MODELS` is the router's list). Cortex tracks rate limits per model and per key,
  skips a model that is cooling down, and returns to it once it recovers.

Replies stream as Server-Sent Events (`step`, `token`, `citations`, `action_card`,
`memory_event`, `turn_debug`, `done`), and a client that disconnects can replay the stream from
Redis.

## Connectors and MCP

```mermaid
flowchart LR
    EX[GitHub executor] --> LOOP[Tool loop<br/>max 3 steps]
    LOOP --> AL{Tool on Cortex<br/>allowlist?}
    AL -- no --> STOP[Refused in code]
    AL -- yes --> MCP[GitHub MCP server<br/>read-only endpoint]
    MCP --> TOK[Fine-grained token<br/>read-only, one repo]
```

- **GitHub** goes through GitHub's hosted MCP server at its read-only endpoint
  (`GITHUB_MCP_URL`). Three layers keep it read-only: the read-only endpoint, a fine-grained
  token with read access to one repository, and Cortex's own tool allowlist
  (`GITHUB_MCP_ALLOWED_TOOLS`), checked in code before every call. Every call is pinned to
  `GITHUB_DEFAULT_REPO`. A small helper model picks the next tool, at most
  `CONNECTOR_MAX_TOOL_STEPS` times.
- **Google Drive** still uses Cortex's own client. Google's Drive MCP server needs OAuth, and the
  current integration uses an API key; Drive moves to MCP once OAuth is set up.
- **Jira** stays a custom client, because ticket creation goes through Cortex's approval card.

## Debug trace

With `DEBUG_TRACE=True` (the default during development) every turn records each stage as ok,
warning or error: router decision, every executor with its scores and counts, CRAG, the cache,
the replan step, the evidence gate, synthesis and citations. The chat UI shows it in a collapsible
panel under each reply, opened automatically when something failed. Failures carry a typed reason
(`PROMPT_TOO_LONG`, `ROUTER_DOWN`, `MODEL_RATE_LIMITED`, `RETRIEVAL_DOWN`, `NO_MATCH`,
`TOOL_ERROR`, `ACCESS_DENIED`, `REFUSED`, `STREAM_FAILED`) instead of one generic error. Turn it
off for deployment.

## Retrieval and corrective retry

Internal search combines dense embeddings and BM25 keyword search, then reranks the candidates
with a cross-encoder. Both models run locally on ONNX. When the best result is weak, Cortex
rewrites the query once and searches again (corrective RAG) rather than answering from poor
evidence.

```mermaid
flowchart LR
    Q[Standalone query] --> SC{Semantic cache hit?<br/>same access group}
    SC -- "yes, and still HIGH<br/>after RBAC refetch + rerank" --> A
    SC -- no --> F[Access filter<br/>role, department, clearance]
    F --> H[Dense + BM25 in parallel<br/>fused by rank, top 25]
    H --> R[Cross-encoder rerank<br/>top 5, drop chunks under<br/>half the top score]
    R --> C{Top score}
    C -- HIGH --> A[Answer from evidence]
    C -- "FUZZY or LOW" --> W[Rewrite the query once<br/>and search again]
    W --> C2{HIGH now?}
    C2 -- yes --> A
    C2 -- "no, but first search was FUZZY" --> AF[Answer from the FUZZY chunks]
    C2 -- "no, nothing usable" --> L[Fixed not-found reply]
```

- The retry runs a single time, never in a loop, and the second search goes through the same
  access filter. A failed retry never throws away usable FUZZY chunks from the first search.
- **Follow-ups.** "Explain that in more detail" reloads the chunks the earlier answer used (through
  the access filter again) and searches with them as extra candidates, so the answer goes deeper
  instead of falling back.
- **Heading paths.** Every chunk carries its full heading path, such as
  `Leave Policy > Contractors > Notice Period`, in the header that is embedded and reranked.
  Markdown uses `#` depth, Word uses Title / Heading N styles, text files use numbering depth, and
  PDFs detect headings from font size (and bold numbered lines) while keeping real page numbers
  for citations. This is what separates near-identical clauses for different groups.
- **Chunks** are about 1,000 characters with 150 characters of overlap (`CHUNK_SIZE_CHARS`,
  `CHUNK_OVERLAP_CHARS`). Changing them needs a re-index.
- **Semantic cache.** Stores which chunks answered a standalone query, never the answer. Entries
  are separated by access group, expire after 24 hours, need a 0.95 similarity match, and are
  cleared whenever a document is indexed, replaced or deleted. A hit is re-fetched through the
  user's access filter and re-ranked against the new query, and is used only if it is still HIGH.
  The cache is off in tests and evaluations.

## Prompt-injection defences

Retrieved documents, web pages, GitHub and Drive content and stored memories are all treated as
untrusted. The defences are layered so that an attack has to get past each one.

```mermaid
flowchart LR
    IN[Untrusted text] --> L1[Layer 1: access filter<br/>restricted docs never retrieved]
    L1 --> L2[Layer 2: escape<br/>prompt delimiters neutralised]
    L2 --> L3[Layer 3: sandbox<br/>wrapped as data the model<br/>must not obey]
    L3 --> L4[Layer 4: action gate<br/>approval card,<br/>router bypass flag]
    L4 --> L5[Layer 5: output guard<br/>blocks prompt leaks<br/>and fake ticket tags]
    L5 --> OUT[Reply]
```

## Evaluation results

Datasets live in `evals/data/`; the scripts that run them are in `evals/`. All rows were measured
with `qwen3.8-27b` on Groq as the assistant model, on the earlier query-planner pipeline. They
have not yet been rerun on the router and orchestrator, and the retrieval row will move with the
new chunking and heading paths.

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
malformed JSON for the router. Cortex repairs it locally where that is safe, retries once and
falls back to the next model. If every router model fails, the turn ends with a `ROUTER_DOWN` or
`MODEL_RATE_LIMITED` error rather than a guessed plan.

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
uv run alembic upgrade head                   # database migrations (0003 adds route + evidence)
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
| `JIRA_*`, `GOOGLE_DRIVE_*` | Optional connectors |
| `GITHUB_API_TOKEN`, `GITHUB_DEFAULT_REPO` | Fine-grained token with read-only access to that one repository, used for the GitHub MCP server |
| `GITHUB_MCP_URL`, `GITHUB_MCP_TOOLSETS`, `GITHUB_MCP_ALLOWED_TOOLS` | MCP endpoint (read-only by default), toolsets, and Cortex's own tool allowlist |
| `PLANNER_MODELS`, `HELPER_MODELS`, `SYNTHESIS_MODELS` | Model order for the router, helper calls (replan, CRAG, connector steps) and answers |
| `LLM_PIN_MODEL` | Send every call to one model and wait out its rate limits |
| `MAX_PROMPT_WORDS` | Longest message accepted (500 words) |
| `DEBUG_TRACE` | Per-turn debug panel in the chat UI; turn off for deployment |
| `CHUNK_SIZE_CHARS`, `CHUNK_OVERLAP_CHARS` | Chunk size; changing it needs a re-index |
| `RERANK_RELATIVE_CUTOFF` | Drop reranked chunks below this fraction of the top score |
| `SEMANTIC_CACHE_ENABLED`, `SEMANTIC_CACHE_THRESHOLD`, `SEMANTIC_CACHE_TTL_HOURS` | Retrieval cache |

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
    orchestration/ router, orchestrator, turn trace, chat pipeline, model routing, action approval
    executors/     one module per route: rag, sql, github, drive, web, jira, action, admin, chat
    retrieval/     hybrid search, reranker, corrective retry, semantic cache, citation checks
    memory/        memory commands, privacy guard
    ingestion/     parsing, chunking, indexing
    integrations/  MCP client, Drive and Jira clients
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
| [Conceptual reference](docs/CONCEPTUAL_REFERENCE.md) | How retrieval, planning and security fit together (written for the earlier planner pipeline) |
| [Memory management](docs/MEMORY_MANAGEMENT.md) | Long-term memory design |
| [Evaluation report](evals/REPORT.md) | Full evaluation write-up |
| [Deployment](docs/DEPLOYMENT.md) | Running Cortex outside development |
| [Problems encountered](docs/PROBLEMS_ENCOUNTERED.md) | Issues found during development and their fixes |
| [All docs](docs/README.md) | Index of every design document |
