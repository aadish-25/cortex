#!/usr/bin/env python3
"""
Metric 4: Real Chaos Fault Injection (Before vs After Issues 1-3, 0 LLM calls).

Three suites (`N = 30` trials each by default):
  4(a) Subprocess crash mid-reindex after chunking/indexing prep (`N=30`) + sweeper reconciliation.
  4(b) Jira stub returns HTTP 201 and request process crashes (`os._exit`) BEFORE Phase 2 DB commit (`N=30`),
       followed by `drain_jira_outbox` crash recovery.
  4(c) Concurrent retrieval queries (`M=5` per cycle = 150 queries) while a live document undergoes reindex (`N=30`).

Usage:
    python evals/run_fault_injection.py --collection cortex_eval --tag after --trials 30
    python evals/run_fault_injection.py --repo-root ../cortex_baseline --collection cortex_eval_baseline --git-ref eval-baseline-prefix --tag before --trials 30
"""

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from typing import Any, Dict, List

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.env import setup_eval_environment  # noqa: E402
from evals.stats import wilson_ci  # noqa: E402
from evals.stubs.jira_stub import PersistentJiraStubServer  # noqa: E402


async def run_suite_4a_worker_kill(
    repo_root: Path,
    collection_name: str,
    trials: int,
) -> List[Dict[str, Any]]:
    """
    4(a): Creates a fresh live trial doc, runs trigger_document_reindex, spawns a subprocess
    executing `reindex_document_task` that terminates abruptly mid-index (`os._exit(91)` right
    when `index_document_chunks` is entered), then runs `run_reconciliation_sweeper` and checks
    whether `doc.status != ACTIVE` OR `live_chunk_count == 0`, followed by cleanup.
    """
    from qdrant_client import models as qmodels
    import sqlalchemy as sa
    from backend.core.config import settings
    from backend.db.database import async_session
    from backend.db.qdrant import get_qdrant_client
    from backend.models.document import Document
    from backend.models.enums import ClearanceLevel, DocumentStatus
    from backend.services.ingestion.chunking_service import chunk_sections
    from backend.services.ingestion.document_service import (
        compute_file_hash,
        finalize_document_activation,
        persist_document_file,
        register_document_upload,
    )
    from backend.services.ingestion.ingestion_service import parse_file
    from backend.services.vector.vector_service import activate_document_version, index_document_chunks
    from backend.worker.sweeper import run_reconciliation_sweeper

    qc = get_qdrant_client()
    results: List[Dict[str, Any]] = []

    worker_kill_snippet = """
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evals.env import setup_eval_environment
setup_eval_environment(repo_root=Path(sys.argv[1]), collection_name=sys.argv[2])
import backend.services.vector.vector_service as vs
import backend.worker.tasks as tasks_mod
def _crash(*args, **kwargs):
    os._exit(91)
vs.index_document_chunks = _crash
tasks_mod.reindex_document_task(sys.argv[3])
"""
    # Note: place helper code inline via python -c so no temp script files are needed
    child_code = (
        "import os, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(EVALS_DIR.parent)!r}); "
        "from evals.env import setup_eval_environment; "
        "setup_eval_environment(repo_root=Path(sys.argv[1]), collection_name=sys.argv[2]); "
        "import backend.services.vector.vector_service as vs; "
        "vs.index_document_chunks = lambda *a, **kw: os._exit(91); "
        "from backend.worker.tasks import reindex_document_task; "
        "reindex_document_task(sys.argv[3])"
    )

    for i in range(trials):
        tag_id = f"fi4a-{i}-{uuid.uuid4().hex[:6]}"
        filename = f"ENG_PUB_{tag_id}.md"
        content = (
            f"# Fault Injection Trial {tag_id}\n\n"
            "## Policy\n\n"
            f"Break-glass anchor token {tag_id} expires in 90 minutes.\n"
        ).encode("utf-8")

        async with async_session() as session:
            doc, _ = await register_document_upload(
                session=session,
                filename=filename,
                content=content,
                department="Engineering",
                clearance_level=ClearanceLevel.PUBLIC,
                title=f"Fault 4A {tag_id}",
            )
            doc.storage_path = persist_document_file(doc.id, filename, content)
            session.add(doc)
            await session.commit()

            sections = parse_file(filename, content)
            chunks = chunk_sections(sections, doc.title, doc.version, doc.department)
            index_document_chunks(qc, doc.id, doc.version, doc.department, doc.clearance_level, chunks, is_live=False)
            activate_document_version(qc, doc.id, doc.version)
            await finalize_document_activation(session, doc.id)
            doc_id = doc.id

            from backend.services.admin.admin_service import trigger_document_reindex

            # Trigger reindex WITHOUT waiting for Celery (patch delay -> noop; we spawn crash subprocess manually)
            import backend.worker.tasks as tasks_mod
            orig_delay = tasks_mod.reindex_document_task.delay
            tasks_mod.reindex_document_task.delay = lambda *_a, **_kw: None
            try:
                await trigger_document_reindex(session=session, doc_id=doc_id)
            finally:
                tasks_mod.reindex_document_task.delay = orig_delay

        # Spawn external Python worker process that kills mid-index (exit 91)
        proc = subprocess.run(
            [sys.executable, "-c", child_code, str(repo_root), collection_name, str(doc_id)],
            capture_output=True,
            text=True,
            timeout=60,
        )

        # Run sweeper reconciliation & inspect final state + live chunk availability
        async with async_session() as session:
            try:
                from backend.db.redis import redis_manager
                await redis_manager.get_client()
                await run_reconciliation_sweeper(session, qc)
            except Exception as exc:
                print(f"[WARN] Sweeper raised: {exc}")
            from sqlmodel import select
            refreshed = (await session.execute(select(Document).where(Document.id == doc_id))).scalar_one()
            live_cnt = qc.count(
                collection_name=collection_name,
                count_filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=str(doc_id))),
                        qmodels.FieldCondition(key="is_live", match=qmodels.MatchValue(value=True)),
                    ]
                ),
                exact=True,
            ).count

            lost_or_stuck = (refreshed.status != DocumentStatus.ACTIVE) or (live_cnt == 0)
            results.append({
                "suite": "4a_worker_kill",
                "trial": i + 1,
                "exit_code": proc.returncode,
                "final_status": refreshed.status.value,
                "doc_is_live": refreshed.is_live,
                "live_chunk_count": live_cnt,
                "zero_live_chunks": live_cnt == 0,
                "lost_or_stuck": lost_or_stuck,
            })

            # Cleanup trial artifacts cleanly
            qc.delete(
                collection_name=collection_name,
                points_selector=qmodels.FilterSelector(
                    filter=qmodels.Filter(must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=str(doc_id)))])
                ),
            )
            await session.execute(sa.text("DELETE FROM audit_logs WHERE details LIKE :p"), {"p": f"%{doc_id}%"})
            await session.execute(sa.text("DELETE FROM document_processing_logs WHERE document_id = :id"), {"id": doc_id})
            await session.execute(sa.text("DELETE FROM documents WHERE id = :id"), {"id": doc_id})
            await session.commit()

    return results


async def run_suite_4b_jira_crash(
    repo_root: Path,
    collection_name: str,
    trials: int,
) -> List[Dict[str, Any]]:
    """
    4(b): Runs `confirm_draft` against a persistent SQLite HTTP Jira stub inside a subprocess
    that crashes (`os._exit(92)`) right after Jira HTTP 201 returns (before DB Phase 2 commit).
    Then ages the ticket past OUTBOX_CRASH_RECOVERY_AGE_SECONDS and invokes `drain_jira_outbox`.
    """
    import sqlalchemy as sa
    from sqlmodel import select
    from backend.db.database import async_session
    from backend.models.action_draft import ActionDraft, ActionDraftPayload
    from backend.models.enums import ActionDraftStatus, TicketStatus
    from backend.models.ticket import Ticket
    from backend.models.user import User
    from backend.services.integrations.jira_service import jira_service
    from backend.worker.jira_outbox_worker import drain_jira_outbox

    stub_db = EVALS_DIR / "cache" / "jira_stub_eval.sqlite"
    stub = PersistentJiraStubServer(stub_db)
    base_url = stub.start()
    stub.clear()

    orig_env_url = os.environ.get("JIRA_BASE_URL", "")
    orig_env_email = os.environ.get("JIRA_API_EMAIL", "")
    orig_env_tok = os.environ.get("JIRA_API_TOKEN", "")
    os.environ["JIRA_BASE_URL"] = base_url
    os.environ["JIRA_API_EMAIL"] = "eval-jira@cortex.local"
    os.environ["JIRA_API_TOKEN"] = "eval-jira-token"
    jira_service.base_url = base_url
    jira_service.api_email = "eval-jira@cortex.local"
    jira_service.api_token = "eval-jira-token"

    child_code = "\n".join([
        "import asyncio, os, sys, uuid",
        "from pathlib import Path",
        f"sys.path.insert(0, {str(EVALS_DIR.parent)!r})",
        "from evals.env import setup_eval_environment",
        "setup_eval_environment(repo_root=Path(sys.argv[1]), collection_name=sys.argv[2])",
        "from backend.db.database import async_session",
        "from backend.models.user import User",
        "from backend.services.orchestration.action_engine import action_engine",
        "from backend.services.integrations.jira_service import jira_service",
        "from sqlmodel import select",
        "jira_service.base_url = sys.argv[5]",
        "jira_service.api_email = 'eval-jira@cortex.local'",
        "jira_service.api_token = 'eval-jira-token'",
        "orig_create = jira_service.create_issue",
        "async def crash_after_jira(*a, **kw):",
        "    await orig_create(*a, **kw)",
        "    os._exit(92)",
        "jira_service.create_issue = crash_after_jira",
        "async def run():",
        "    async with async_session() as s:",
        "        u = (await s.execute(select(User).where(User.id == uuid.UUID(sys.argv[3])))).scalar_one()",
        "        await action_engine.confirm_draft(s, u, uuid.UUID(sys.argv[4]))",
        "asyncio.run(run())",
    ])

    results: List[Dict[str, Any]] = []
    try:
        async with async_session() as session:
            user = (await session.execute(select(User).where(User.username == "manager_eng"))).scalar_one()
            user_id = user.id

        for i in range(trials):
            title = f"Eval Jira Crash Trial {i}-{uuid.uuid4().hex[:8]}"
            now = datetime.now(timezone.utc)
            async with async_session() as session:
                draft_payload = ActionDraftPayload(
                    department="Engineering",
                    project_key="ITSD",
                    title=title,
                    description=f"Hardware replacement needed for {title}.",
                    status=ActionDraftStatus.PENDING,
                )
                draft = ActionDraft(
                    user_id=user_id,
                    action_type="RAISE_TICKET",
                    payload=draft_payload.model_dump_json(),
                    expires_at=now + timedelta(minutes=15),
                    is_committed=False,
                    created_at=now,
                )
                session.add(draft)
                await session.commit()
                await session.refresh(draft)
                draft_id = draft.id

            proc = subprocess.run(
                [sys.executable, "-c", child_code, str(repo_root), collection_name, str(user_id), str(draft_id), base_url],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 92:
                raise RuntimeError(f"4b subprocess failed (rc={proc.returncode}):\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}")

            # Reclaim crashed ticket via drain_jira_outbox
            async with async_session() as session:
                t = (await session.execute(select(Ticket).where(Ticket.draft_id == draft_id))).scalar_one()
                # Age created_at past 45s recovery window
                t.created_at = datetime.now(timezone.utc) - timedelta(seconds=120)
                session.add(t)
                await session.commit()
                ticket_id = t.id

                await drain_jira_outbox(session, max_retries=1, base_delay=0.05)

                t_final = (await session.execute(select(Ticket).where(Ticket.id == ticket_id))).scalar_one()
                jira_cnt = stub.count_issues_for_ticket(str(ticket_id), title)
                is_lost = (jira_cnt == 0) or (t_final.status != TicketStatus.CREATED)
                is_dup = jira_cnt > 1

                results.append({
                    "suite": "4b_jira_crash",
                    "trial": i + 1,
                    "crash_exit_code": proc.returncode,
                    "jira_stub_issue_count": jira_cnt,
                    "final_ticket_status": t_final.status.value,
                    "lost_ticket": is_lost,
                    "duplicate_ticket": is_dup,
                })

                # Cleanup trial rows from cortex_eval DB
                await session.execute(sa.text("DELETE FROM audit_logs WHERE details LIKE :p"), {"p": f"%{draft_id}%"})
                await session.execute(sa.text("DELETE FROM tickets WHERE id = :id"), {"id": ticket_id})
                await session.execute(sa.text("DELETE FROM action_drafts WHERE id = :id"), {"id": draft_id})
                await session.commit()
    finally:
        stub.stop()
        os.environ["JIRA_BASE_URL"] = orig_env_url
        os.environ["JIRA_API_EMAIL"] = orig_env_email
        os.environ["JIRA_API_TOKEN"] = orig_env_tok

    return results


async def run_suite_4c_concurrent_reindex(
    repo_root: Path,
    collection_name: str,
    trials: int,
    queries_per_trial: int = 5,
) -> List[Dict[str, Any]]:
    """
    4(c): Live document undergoes `trigger_document_reindex` + `reindex_document_task`
    concurrently while M=5 hybrid queries execute across the reindex lifecycle (N=150 queries).
    """
    from qdrant_client import models as qmodels
    import sqlalchemy as sa
    from sqlmodel import select
    from backend.db.database import async_session
    from backend.db.qdrant import get_qdrant_client
    from backend.models.document import Document
    from backend.models.enums import ClearanceLevel
    from backend.models.user import User
    from backend.services.admin.admin_service import trigger_document_reindex
    from backend.services.ingestion.chunking_service import chunk_sections
    from backend.services.ingestion.document_service import (
        finalize_document_activation,
        persist_document_file,
        register_document_upload,
    )
    from backend.services.ingestion.ingestion_service import parse_file
    from backend.services.retrieval.retrieval_service import (
        build_3d_rbac_filter,
        execute_hybrid_search,
        reciprocal_rank_fusion,
    )
    from backend.services.vector.vector_service import activate_document_version, index_document_chunks
    import backend.worker.tasks as tasks_mod

    qc = get_qdrant_client()
    results: List[Dict[str, Any]] = []

    async with async_session() as session:
        admin_user = (await session.execute(select(User).where(User.username == "admin"))).scalar_one()
        mgr_user = (await session.execute(select(User).where(User.username == "manager_eng"))).scalar_one()

    for i in range(trials):
        uid = f"fi4c-{i}-{uuid.uuid4().hex[:6]}"
        filename = f"ENG_PUB_{uid}.md"
        query_text = f"What is the concurrency timeout quota {uid}?"
        content = (
            f"# Concurrency Trial {uid}\n\n"
            "## Quota\n\n"
            f"The concurrency timeout quota {uid} is 42 seconds per operation.\n"
        ).encode("utf-8")

        async with async_session() as session:
            doc, _ = await register_document_upload(
                session=session,
                filename=filename,
                content=content,
                department="Engineering",
                clearance_level=ClearanceLevel.PUBLIC,
                title=f"Concurrent Trial {uid}",
            )
            doc.storage_path = persist_document_file(doc.id, filename, content)
            session.add(doc)
            await session.commit()

            sections = parse_file(filename, content)
            chunks = chunk_sections(sections, doc.title, doc.version, doc.department)
            index_document_chunks(qc, doc.id, doc.version, doc.department, doc.clearance_level, chunks, is_live=False)
            activate_document_version(qc, doc.id, doc.version)
            await finalize_document_activation(session, doc.id)
            doc_id = doc.id

        # Run reindex concurrently against M=5 queries in background thread + async query storm
        orig_delay = tasks_mod.reindex_document_task.delay
        tasks_mod.reindex_document_task.delay = lambda *_a, **_kw: None

        async def _do_reindex() -> None:
            try:
                async with async_session() as s2:
                    await trigger_document_reindex(session=s2, doc_id=doc_id)
                await asyncio.sleep(0.02)
                await asyncio.to_thread(tasks_mod.reindex_document_task, str(doc_id))
            finally:
                tasks_mod.reindex_document_task.delay = orig_delay

        async def _probe_queries() -> List[Dict[str, Any]]:
            rbac_filter = build_3d_rbac_filter(mgr_user)
            q_logs = []
            for q_idx in range(queries_per_trial):
                await asyncio.sleep(0.015 * q_idx)
                d_hits, s_hits = await execute_hybrid_search(qc, query_text, rbac_filter)
                fused = reciprocal_rank_fusion(d_hits, s_hits, top_k=25)
                doc_hits = [h for h in fused if str(h.get("document_id") or "") == str(doc_id)]
                versions = {int(h.get("version") or 1) for h in doc_hits}
                has_mixed = len(versions) > 1 or len(doc_hits) > len({(int(h.get("version") or 1), str(h.get("text") or "")[:80]) for h in doc_hits})
                q_logs.append({
                    "suite": "4c_concurrent_reindex",
                    "trial": i + 1,
                    "query_idx": q_idx + 1,
                    "doc_hits_count": len(doc_hits),
                    "versions_seen": sorted(list(versions)),
                    "zero_chunk": len(doc_hits) == 0,
                    "mixed_version": has_mixed,
                })
            return q_logs

        _, probe_logs = await asyncio.gather(_do_reindex(), _probe_queries())
        results.extend(probe_logs)

        # Clean up trial artifacts
        async with async_session() as session:
            qc.delete(
                collection_name=collection_name,
                points_selector=qmodels.FilterSelector(
                    filter=qmodels.Filter(must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=str(doc_id)))])
                ),
            )
            await session.execute(sa.text("DELETE FROM audit_logs WHERE details LIKE :p"), {"p": f"%{doc_id}%"})
            await session.execute(sa.text("DELETE FROM document_processing_logs WHERE document_id = :id"), {"id": doc_id})
            await session.execute(sa.text("DELETE FROM documents WHERE id = :id"), {"id": doc_id})
            await session.commit()

    return results


async def run_all(repo_root: Path, git_ref: str, collection_name: str, tag: str, trials: int) -> Dict[str, Any]:
    from evals.common import build_provenance

    res_4a = await run_suite_4a_worker_kill(repo_root, collection_name, trials)
    res_4b = await run_suite_4b_jira_crash(repo_root, collection_name, trials)
    res_4c = await run_suite_4c_concurrent_reindex(repo_root, collection_name, trials)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = EVALS_DIR / "runs" / "fault_injection"
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / f"{tag}_{ts}.jsonl"
    raw_rel = f"evals/runs/fault_injection/{tag}_{ts}.jsonl"
    raw_path.write_text("\n".join(json.dumps(r) for r in (res_4a + res_4b + res_4c)) + "\n", encoding="utf-8")

    summary = {
        "provenance": build_provenance(repo_root, git_ref, collection_name, llm_models_used=[]),
        "worker_kill_lost_or_stuck_docs": wilson_ci(sum(1 for r in res_4a if r["lost_or_stuck"]), len(res_4a), raw_rel),
        "worker_kill_zero_live_chunks_only": wilson_ci(sum(1 for r in res_4a if r["zero_live_chunks"]), len(res_4a), raw_rel),
        "jira_crash_lost_tickets": wilson_ci(sum(1 for r in res_4b if r["lost_ticket"]), len(res_4b), raw_rel),
        "jira_crash_duplicate_tickets": wilson_ci(sum(1 for r in res_4b if r["duplicate_ticket"]), len(res_4b), raw_rel),
        "reindex_zero_chunk_queries": wilson_ci(sum(1 for r in res_4c if r["zero_chunk"]), len(res_4c), raw_rel),
        "reindex_mixed_version_queries": wilson_ci(sum(1 for r in res_4c if r["mixed_version"]), len(res_4c), raw_rel),
    }

    (run_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Metric 4 Real Chaos Fault Injection.")
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--git-ref", type=str, default="HEAD")
    parser.add_argument("--collection", type=str, default="cortex_eval")
    parser.add_argument("--tag", type=str, default="run")
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()

    repo_root = setup_eval_environment(repo_root=Path(args.repo_root) if args.repo_root else None, collection_name=args.collection)
    asyncio.run(run_all(repo_root=repo_root, git_ref=args.git_ref, collection_name=args.collection, tag=args.tag, trials=args.trials))


if __name__ == "__main__":
    main()
