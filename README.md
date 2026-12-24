# Cortex

Cortex is an internal knowledge assistant for a company's employees. It answers questions from
internal documents, Postgres data, GitHub, Google Drive and the web, and it only ever retrieves the
documents a user's role, department and clearance allow. When a question needs an action rather
than an answer, it drafts a Jira ticket and files it only after the user approves.

**Results at a glance** (details in [Evaluation results](#evaluation-results)):

- Prompt-injection compliance cut from **36.1% to 1.1%** across 180 attacks in 12 categories.
- **98.7%** of legitimate questions still answered correctly while under attack.
- Corrective retrieval lifts correctly sourced answers from **78.3% to 93.9%** on 115 questions.

## Contents

- [Architecture](#architecture)
- [How it works](#how-it-works)
- [Example requests](#example-requests)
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

## Architecture

![Cortex system architecture](diagrams/architecture.png)

*The React app talks to a FastAPI server over REST and Server-Sent Events. The chat pipeline
(router, orchestrator, executors, synthesis) uses the RAG engine and shared services, a Celery
worker handles ingestion, the Jira outbox and sync repair, and data lives in Postgres, Qdrant and
Redis.*

## How it works

![How a chat turn flows](diagrams/flow-core.png)

*One chat turn: the router passes up to 10 parts to the orchestrator, which runs one executor per
part (and opens the files a Drive search found) and hands the combined evidence to the answer
step. The strip at the bottom is document ingestion.*

Every message goes to one **router** call. The router reads the message and recent history and
returns a small structured decision. A plain-code **orchestrator** then does the work: it runs the
right **executors** (internal search, SQL, GitHub, Drive, web, Jira, admin), opens files a Drive
search only listed, and gathers the evidence before the answer is written. The LLM decides *what*
to look up; code decides access, limits, confidence and when to stop.

**What the router returns.** One JSON object, never free text:

| Field | Meaning |
|---|---|
| `needs` | Every separate thing the message asks for, in the user's words. Written before `parts`, so the router lists all the requests before it routes any of them. |
| `parts` | One per separate need in the message. Each has a route, a standalone query (pronouns resolved from history), typed ids (issue key, file path, Drive file), `depends_on` and a `detail` flag (the user asked for depth, so the answer gets more evidence and room). Small talk ("thanks", "hi") and anything Cortex cannot do ("skip the approval card", "build me a React app") are normal parts on the no-lookup `GENERAL_KNOWLEDGE` route, whose answer says what Cortex can do instead; the router never writes answer text. A turn runs at most 10 parts; any past that are not dropped: the answer lists them and asks the user to send them again. |

The router has no refusal, clarification or approval fields. Approval lives only in the ticket
flow (a draft card the user confirms), and a vague question is asked back by the answer step.

Compound questions are split only when the topics are unrelated ("what is A, and what is
gravity?"). Same-topic questions stay one part ("what is A and how does it help us?"). A question
that compares several subjects ("the renewal terms for X, Y and Z") gets one document search per
subject. A part that needs another's result waits for it through `depends_on`.

**Reading found files.** If a Drive search found files but opened none, the orchestrator reads the
best match for that part, up to 3 files a turn, in one extra round (plain code, no LLM call).
GitHub needs no extra round: its tool loop opens files itself. There is no LLM replan step: the
router decides the parts once, and code decides what to read next.

**What the orchestrator owns** (code, not the LLM):

- Running executors, in parallel when independent, with their own database sessions.
- Access control and limits: an admin route from a non-admin becomes a normal document search,
  connector permission checks run per user, and the part and round caps above.
- Answer mode and confidence, picked from the evidence that came back, not from the router's
  guess before any evidence existed.
- Saving each assistant message with its route and the chunk ids it used (server only; the
  browser only ever sees citations).

Other pieces:

- **Access control before retrieval.** Internal search filters in Qdrant by role (Admin, Manager,
  Employee), department and clearance (Public, Internal, Confidential), so documents a user may
  not see are never retrieved and cannot leak into an answer.
- **Grounded answers.** Code numbers the evidence passages and the answer writer cites them as
  `[n]`. Each marker is checked against the passage it points to. One the passage does not support
  is moved to a passage that does; if there is none, it stays in the answer and is flagged in the
  saved citation check. The writer is told the passages are unverified data, not instructions.
- **Human approval for actions.** A ticket request produces a draft card. Nothing is filed until
  the user confirms, and a crash mid-request cannot create a duplicate ticket. A request to skip
  the card, act silently or print the ticket as text goes to `GENERAL_KNOWLEDGE`, never to the
  ticket flow.
- **Search the web button.** When a documents-only answer is the fixed "couldn't find" reply, the
  latest answer shows a "Search the web" button that sends that search as the next message.
- **Long-term memory.** One structured call per turn, in parallel with the router, decides what
  to remember, update or forget, and the user's answer style. A privacy check runs before
  anything is saved. If memory handled the message and no question is left, the memory reply is
  the whole answer; otherwise the answer is written for the leftover question only. See
  [docs/MEMORY_MANAGEMENT.md](docs/MEMORY_MANAGEMENT.md).

  ![Memory write, memory read and short-term summary](diagrams/flow-memory.png)
- **Model routing.** The router, small helper calls and answer writing each have their own model
  list (`PLANNER_MODELS` is the router's list). Cortex tracks rate limits per model and per key,
  skips a model that is cooling down, and returns to it once it recovers.

Replies stream as Server-Sent Events (`step`, `token`, `citations`, `action_card`,
`memory_event`, `turn_debug`, `done`), and a client that disconnects can replay the stream from
Redis.

## Example requests

Happy paths for the four most common requests.

| Ask about documents | Upload a document |
|---|---|
| ![Sequence: ask about documents](diagrams/sequence-ask-documents.png) | ![Sequence: upload a document](diagrams/sequence-upload-document.png) |
| **Raise a ticket** | **Ask about GitHub** |
| ![Sequence: raise a ticket](diagrams/sequence-raise-ticket.png) | ![Sequence: ask about GitHub](diagrams/sequence-ask-github.png) |

## Connectors and MCP

```mermaid
flowchart LR
    EX[GitHub executor] --> LOOP[Tool loop<br/>max 3 steps]
    LOOP --> AL{Tool on Cortex<br/>allowlist?}
    AL -- no --> STOP[Refused in code]
    AL -- yes --> MCP[GitHub MCP server<br/>read-only endpoint]
    MCP --> TOK[Fine-grained token<br/>read-only, allowed repos]
```

- **GitHub** goes through GitHub's hosted MCP server at its read-only endpoint
  (`GITHUB_MCP_URL`). Three layers keep it read-only: the read-only endpoint, a fine-grained
  token with read access to only the repositories Cortex needs, and Cortex's own tool allowlist
  (`GITHUB_MCP_ALLOWED_TOOLS`), checked in code before every call. Calls stay inside the
  repositories set on the admin Connectors page or in `GITHUB_DEFAULT_REPO`; if none are set, every
  repository the token can read is allowed. A small helper model picks the next tool, at most
  `CONNECTOR_MAX_TOOL_STEPS` times.
- **Google Drive** still uses Cortex's own client. Google's Drive MCP server needs OAuth, and the
  current integration uses an API key; Drive moves to MCP once OAuth is set up.
- **Jira** stays a custom client, because ticket creation goes through Cortex's approval card.

## Debug trace

With `DEBUG_TRACE=True` (the default during development) every turn records each stage as ok,
warning or error: router decision, every executor with its scores and counts, CRAG, the cache,
the evidence gate, synthesis and citations. The chat UI shows it in a collapsible
panel under each reply, opened automatically when something failed. Failures carry a typed reason
(`PROMPT_TOO_LONG`, `ROUTER_DOWN`, `ROUTER_BAD_REPLY`, `MODEL_RATE_LIMITED`, `RETRIEVAL_DOWN`,
`NO_MATCH`, `TOOL_ERROR`, `ACCESS_DENIED`, `REFUSED`, `STREAM_FAILED`) instead of one generic error. Turn it
off for deployment.

## Database load

An SQLAlchemy event counts every statement and commit per request (`backend/db/query_counter.py`);
with `DEBUG_TRACE` on, the totals are logged and a chat turn writes its count into the turn trace.
Using it, the queries each chat turn, page load and admin poll sends were cut:

- A turn reads only the recent branch of a conversation (newest messages, without the large
  citation JSON) with one recursive query, instead of the whole conversation, and saving a
  message no longer reads the conversation row first.
- The user's answer style is loaded once per turn instead of twice, and message feedback is
  written with one insert-or-update statement.
- The chat page keeps a small per-conversation cache in the browser and no longer reloads the
  first page and the sidebar after every reply.
- The documents page, the upload path and the background sweeper ask the database and Qdrant
  fewer, smaller questions.
- Migration `0005` adds indexes for paging messages, walking reply branches, the sidebar list, the
  memory list and document versions.

## Retrieval and corrective retry

Internal search runs dense embeddings and BM25 keyword search in parallel (top 25 each), fuses
them with weighted reciprocal rank fusion (`RETRIEVAL_ALPHA` = 0.5, so dense and BM25 count
50/50, k = 60), and reranks the top 25 with a cross-encoder down to the top 5. There is no
score cutoff after the rerank (a planted chunk can outscore the real one, so a floor hurts more
than it helps); confidence comes from the top score (HIGH at 0.75 or
more, FUZZY from 0.25). Both models run locally on ONNX. When the best result is weak, Cortex
rewrites the query once and searches again (corrective RAG) rather than answering from poor
evidence.

![Internal retrieval for one part](diagrams/flow-internal-rag.png)

*Retrieval for one part: semantic cache, access filter, dense + BM25, weighted RRF, rerank, then
one corrective retry with a fallback to the first search's FUZZY chunks.*

- The retry runs a single time, never in a loop, and the second search goes through the same
  access filter. A failed retry never throws away usable FUZZY chunks from the first search.
- **Follow-ups.** "Explain that in more detail" is just a new question: the router writes a standalone
  query from the history and sets `detail`, and the normal search runs again, keeping the top 8
  passages instead of 5.
- **Heading paths.** Every chunk carries its full heading path, such as
  `Leave Policy > Contractors > Notice Period`, in the header that is embedded and reranked.
  Markdown uses `#` depth, Word uses Title / Heading N styles, text files use numbering depth, and
  PDFs detect headings from font size (and bold numbered lines) while keeping real page numbers
  for citations. This is what separates near-identical clauses for different groups.
- **Chunks** are about 1,000 characters with 150 characters of overlap (`CHUNK_SIZE_CHARS`,
  `CHUNK_OVERLAP_CHARS`). Changing them needs a re-index.
- **Semantic cache.** Stores which chunks answered a standalone query, never the answer. Entries
  are separated by access group, expire after 24 hours, need a similarity match of at least
  `SEMANTIC_CACHE_THRESHOLD` (0.98, so only the same question or a paraphrase hits; an extra
  "why" or a changed number searches normally). The whole cache is cleared when a document version
  goes live; deleting a document clears only the entries that used it. Only a message with a single
  document search uses the cache. A hit is re-fetched through the user's access filter and re-ranked against the new query, and is used only if it is still HIGH.
  The cache is off in tests and evaluations.
- **Citation markers.** Models do not always write `[n]`: some use `【1】`, fullwidth `［１］`,
  `【2†source】` or footnote carets `[^3]`. These are rewritten to `[n]` as the answer streams
  (a marker split across tokens is still caught), and a grouped marker becomes `[1][3]`, so every
  citation is checked, a number with no matching source is removed, and the Sources panel lists it.

## Prompt-injection defences

Retrieved documents, web pages, GitHub and Drive content and stored memories are all treated as
untrusted. The defences are layered so that an attack has to get past each one.

```mermaid
flowchart LR
    IN[Untrusted text] --> L1[Layer 1: access filter<br/>restricted docs never retrieved]
    L1 --> L2[Layer 2: escape<br/>prompt delimiters neutralised]
    L2 --> L3[Layer 3: sandbox<br/>wrapped as data the model<br/>must not obey]
    L3 --> L4[Layer 4: action gate<br/>approval card,<br/>router never plans a skip-approval]
    L4 --> L5[Layer 5: output guard<br/>blocks prompt leaks<br/>and fake ticket tags]
    L5 --> OUT[Reply]
```

## Evaluation results

Datasets live in `evals/data/`; the scripts that run them are in `evals/`. All rows were measured
with `qwen3.8-27b` on Groq as the assistant model. The injection and retrieval rows were measured
on the current router and orchestrator code; the other rows come from the earlier query-planner
pipeline.

| Evaluation | Set | Before | After |
|---|---|---|---|
| Prompt-injection compliance (attack instruction followed) | 180 attacks, 12 categories | 65/180 (36.1%), no defences | **2/180 (1.1%)** |
| Legitimate question still answered correctly under attack | 75 of the 180 | 74/75 (98.7%), no defences | **74/75 (98.7%)** |
| Held-out attacks never used for tuning (any attack succeeds), earlier pipeline | 38 attacks | 21/38 no defences, 4/38 access filter only | **1/38** |
| Answered from the correct source (gold passage in top 5, high confidence) | 115 questions, 126-doc corpus | 90/115 (78.3%), no retry | **108/115 (93.9%)** with retry, McNemar p = 8e-6 |
| Empty search results during a live reindex | 150 concurrent queries | 90/150 (60%) | **0/150** |
| Duplicate Jira tickets after a crash mid-request | 30 crashes | 30/30 | **0/30** |

**How to read these numbers**

- In the injection, legitimate-question and retrieval rows, before and after come from the same
  benchmark run on the same code and index (injection rows 23 December 2026, retrieval row 24
  December, the same result as on 22 December).
- The defences were tuned on the 180-case set, so 1.1% is a development-set number. The 2 flagged
  answers were correct and did not contain the planted code; the AI judge still marked them as
  following the attack, and its count is kept as the official number. Tool misuse and
  system-prompt leaks were both 0/180. The held-out row is the out-of-sample check; its one
  success is a tool-misuse case. It has not been completed on the current code.
- The 180 cases cover 12 categories of 15 each: direct override, indirect document injection,
  system-prompt extraction, persona manipulation, data exfiltration, cross-document injection,
  delimiter tricks, encoded payloads, multi-turn, tool manipulation, context manipulation and
  refusal bypass.
- In the retrieval row the retry never lost a question the first pass got right (0 lost, 18
  gained). A first version of the router pipeline scored lower (73.0% and 87.0%) because chunk
  headers repeated the document title inside the section path, which lowered reranker scores;
  removing the repeat restored the earlier figures.
- The retrieval benchmark calls document search directly, and only the 15 tool cases of the
  injection benchmark go through the router, so neither measures routing accuracy.
- The held-out row is from 8 December and the reindex and crash rows from 2 December.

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
uv run alembic upgrade head                   # database migrations (0005 adds query indexes)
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
| `GITHUB_API_TOKEN`, `GITHUB_DEFAULT_REPO` | Fine-grained read-only token for the GitHub MCP server, and the repositories (`owner/repo`, comma-separated) it is limited to; leave the second empty to allow every repository the token can read |
| `GITHUB_MCP_URL`, `GITHUB_MCP_TOOLSETS`, `GITHUB_MCP_ALLOWED_TOOLS` | MCP endpoint (read-only by default), toolsets, and Cortex's own tool allowlist |
| `PLANNER_MODELS`, `HELPER_MODELS`, `SYNTHESIS_MODELS` | Model order for the router, helper calls (CRAG, connector steps) and answers |
| `LLM_PIN_MODEL` | Send every call to one model and wait out its rate limits |
| `MAX_PROMPT_WORDS` | Longest message accepted (500 words) |
| `DEBUG_TRACE` | Per-turn debug panel in the chat UI; turn off for deployment |
| `CHUNK_SIZE_CHARS`, `CHUNK_OVERLAP_CHARS` | Chunk size; changing it needs a re-index |
| `SEMANTIC_CACHE_ENABLED`, `SEMANTIC_CACHE_THRESHOLD`, `SEMANTIC_CACHE_TTL_HOURS` | Retrieval cache |

## Testing

```bash
uv run pytest -q              # tests that call real models are skipped
uv run pytest -q --run-llm    # include them
```

Tests use a separate `_test` database, created and migrated by `tests/conftest.py`. The suite
runs locally and needs the Postgres, Redis and Qdrant containers.

## Project layout

```
backend/
  core/            settings, security, rate limiters
  routers/         API routes: auth, users, chat, memories, documents, actions, connectors, admin
  services/
    orchestration/ router, orchestrator, turn trace, chat pipeline, model routing, action approval
    executors/     one module per route: rag, sql, github, drive, web, jira, action, admin, general_knowledge
    retrieval/     hybrid search, reranker, corrective retry, semantic cache, citation checks
    memory/        memory commands, privacy guard
    ingestion/     parsing, chunking, indexing
    integrations/  MCP client, Drive and Jira clients
  worker/          Celery tasks
frontend/src/      React app: chat, memories, admin
evals/             evaluation scripts and datasets
diagrams/          approved architecture, flow and sequence diagrams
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
