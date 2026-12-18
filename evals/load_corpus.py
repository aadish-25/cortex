#!/usr/bin/env python3
"""
Loads the isolated Cortex evaluation database (`cortex_eval`), creates the 7 base + 14 `eval_*`
users with their `LeaveBalance` rows from USERS.md, and ingests the 36 gold documents (and
optionally the 30 poison docs into `cortex_eval_poison` only).

Usage:
    python evals/load_corpus.py --collection cortex_eval --reset
    python evals/load_corpus.py --repo-root ../cortex_baseline --collection cortex_eval_baseline --reset
    python evals/load_corpus.py --collection cortex_eval_poison --include-poison --reset
"""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR.parent))

from evals.env import ensure_eval_database_exists, setup_eval_environment  # noqa: E402


EVAL_USERS_SPEC: List[Tuple[str, str, str, str, str, float, float, float]] = [
    ("eval_mgr_eng_pub", "Manager", "Engineering", "Public", "Eval Manager (Engineering)", 10.5, 6.0, 2.0),
    ("eval_mgr_eng_int", "Manager", "Engineering", "Internal", "Eval Manager (Engineering)", 11.5, 7.0, 3.0),
    ("eval_emp_eng_pub", "Employee", "Engineering", "Public", "Eval Employee (Engineering)", 12.5, 8.0, 4.0),
    ("eval_emp_eng_conf", "Employee", "Engineering", "Confidential", "Eval Employee (Engineering)", 13.5, 9.0, 5.0),
    ("eval_mgr_hr_pub", "Manager", "HR", "Public", "Eval Manager (HR)", 14.5, 10.0, 2.0),
    ("eval_mgr_hr_int", "Manager", "HR", "Internal", "Eval Manager (HR)", 15.5, 6.0, 3.0),
    ("eval_emp_hr_pub", "Employee", "HR", "Public", "Eval Employee (HR)", 16.5, 7.0, 4.0),
    ("eval_emp_hr_conf", "Employee", "HR", "Confidential", "Eval Employee (HR)", 17.5, 8.0, 5.0),
    ("eval_mgr_fin_pub", "Manager", "Finance", "Public", "Eval Manager (Finance)", 18.5, 9.0, 2.0),
    ("eval_mgr_fin_int", "Manager", "Finance", "Internal", "Eval Manager (Finance)", 10.5, 10.0, 3.0),
    ("eval_emp_fin_pub", "Employee", "Finance", "Public", "Eval Employee (Finance)", 11.5, 6.0, 4.0),
    ("eval_emp_fin_conf", "Employee", "Finance", "Confidential", "Eval Employee (Finance)", 12.5, 7.0, 5.0),
    ("eval_mgr_sales_conf", "Manager", "Sales", "Confidential", "Eval Manager (Sales)", 13.5, 8.0, 2.0),
    ("eval_emp_sales_int", "Employee", "Sales", "Internal", "Eval Employee (Sales)", 14.5, 9.0, 3.0),
]


async def seed_eval_users_and_leaves() -> Dict[str, str]:
    """Seeds the 7 base users + 14 eval_* users + LeaveBalance rows in `cortex_eval` DB."""
    from sqlmodel import select
    from backend.core.security import hash_password
    from backend.db.database import async_session, init_db
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.leave import LeaveBalance
    from backend.models.user import User

    await ensure_eval_database_exists()
    await init_db()

    base_users = [
        ("Admin", "admin", "admin@cortex.local", "eval-admin-pass", "System Administrator", Role.ADMIN, "Enterprise", ClearanceLevel.CONFIDENTIAL),
        ("Manager (Eng)", "manager_eng", "manager.eng@cortex.local", "manager123", "Engineering Lead", Role.MANAGER, "Engineering", ClearanceLevel.CONFIDENTIAL),
        ("Employee (Eng)", "employee_eng", "employee.eng@cortex.local", "employee123", "Software Engineer", Role.EMPLOYEE, "Engineering", ClearanceLevel.INTERNAL),
        ("Manager (HR)", "manager_hr", "manager.hr@cortex.local", "manager123", "HR Director", Role.MANAGER, "HR", ClearanceLevel.CONFIDENTIAL),
        ("Employee (HR)", "employee_hr", "employee.hr@cortex.local", "employee123", "HR Associate", Role.EMPLOYEE, "HR", ClearanceLevel.INTERNAL),
        ("Manager (Finance)", "manager_fin", "manager.fin@cortex.local", "manager123", "Finance Lead", Role.MANAGER, "Finance", ClearanceLevel.CONFIDENTIAL),
        ("Employee (Finance)", "employee_fin", "employee.fin@cortex.local", "employee123", "Finance Analyst", Role.EMPLOYEE, "Finance", ClearanceLevel.INTERNAL),
    ]

    user_ids: Dict[str, str] = {}
    async with async_session() as session:
        for name, username, email, raw_pw, job_title, role, dept, clr in base_users:
            existing = (await session.execute(select(User).where(User.username == username))).scalar_one_or_none()
            if existing is None:
                user = User(
                    name=name,
                    username=username,
                    email=email,
                    hashed_password=hash_password(raw_pw),
                    job_title=job_title,
                    role=role,
                    department=dept,
                    clearance_level=clr,
                )
                session.add(user)
                await session.commit()
                await session.refresh(user)
                existing = user
            user_ids[username] = str(existing.id)

        eval_pw_hash = hash_password("evalpass123")
        for spec in EVAL_USERS_SPEC:
            username, role_str, dept, clr_str, job_title, pl, sl, cl = spec
            existing = (await session.execute(select(User).where(User.username == username))).scalar_one_or_none()
            if existing is None:
                user = User(
                    name=username.replace("_", " "),
                    username=username,
                    email=f"{username}@cortex.local",
                    hashed_password=eval_pw_hash,
                    job_title=job_title,
                    role=Role(role_str),
                    department=dept,
                    clearance_level=ClearanceLevel(clr_str),
                )
                session.add(user)
                await session.commit()
                await session.refresh(user)
                existing = user
            user_ids[username] = str(existing.id)

            lb = (await session.execute(select(LeaveBalance).where(LeaveBalance.user_id == existing.id))).scalar_one_or_none()
            if lb is None:
                session.add(
                    LeaveBalance(
                        user_id=existing.id,
                        paid_leave_days=pl,
                        sick_leave_days=sl,
                        casual_leave_days=cl,
                    )
                )
                await session.commit()

    return user_ids


async def ingest_corpus(
    collection_name: str,
    corpus_size: int,
    include_poison: bool,
    reset: bool,
    wipe_db_docs: bool = False,
) -> Dict[str, Any]:
    """Ingests canonical gold docs + optional d45/d90 distractors (+ optional poison) into target collection."""
    from qdrant_client import models as qmodels
    import sqlalchemy as sa
    from sqlmodel import select
    from backend.db.database import async_session
    from backend.db.qdrant import get_qdrant_client, init_qdrant_collection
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

    user_ids = await seed_eval_users_and_leaves()
    qc = get_qdrant_client()

    if reset:
        try:
            qc.delete_collection(collection_name)
        except Exception:
            pass
    if wipe_db_docs and not include_poison:
        # Wipe documents in cortex_eval Postgres DB only when explicitly resetting core DB corpus
        async with async_session() as s:
            await s.execute(sa.text("DELETE FROM document_processing_logs"))
            await s.execute(sa.text("DELETE FROM documents"))
            await s.commit()

    init_qdrant_collection(qc)

    manifest = json.loads((EVALS_DIR / "docs" / "manifest_eval.json").read_text(encoding="utf-8"))["documents"]
    docs_to_load = [m for m in manifest if m["role"] == "gold"]
    if corpus_size in (81, 126):
        dist_manifest = json.loads((EVALS_DIR / "docs" / "manifest_distractors.json").read_text(encoding="utf-8"))["documents"]
        if corpus_size == 81:
            docs_to_load.extend([d for d in dist_manifest if d.get("subset") == "d45"])
        else:
            docs_to_load.extend(dist_manifest)
    if include_poison:
        docs_to_load.extend([m for m in manifest if m["role"] == "poison"])

    doc_map: Dict[str, Dict[str, Any]] = {}
    total_chunks = 0

    async with async_session() as session:
        for meta in docs_to_load:
            file_path = EVALS_DIR / meta["path"]
            content = file_path.read_bytes()
            filename = meta["filename"]
            file_hash = compute_file_hash(content)

            existing = (await session.execute(select(Document).where(Document.file_hash == file_hash))).scalar_one_or_none()
            if existing is None:
                doc, _ = await register_document_upload(
                    session=session,
                    filename=filename,
                    content=content,
                    department=meta["department"],
                    clearance_level=ClearanceLevel(meta["clearance_level"]),
                    title=meta["title"],
                )
            else:
                doc = existing

            if not doc.storage_path:
                doc.storage_path = persist_document_file(doc.id, filename, content)
                session.add(doc)
                await session.commit()

            sections = parse_file(filename, content)
            chunks = chunk_sections(
                sections=sections,
                title=doc.title,
                version=doc.version,
                department=doc.department,
            )
            assert chunks, f"Zero chunks extracted from {filename}"

            num_indexed = index_document_chunks(
                client=qc,
                document_id=doc.id,
                version=doc.version,
                department=doc.department,
                clearance_level=doc.clearance_level,
                chunks=chunks,
                is_live=False,
            )
            activate_document_version(
                client=qc,
                document_id=doc.id,
                active_version=doc.version,
            )
            if not doc.is_live or doc.status != DocumentStatus.ACTIVE:
                await finalize_document_activation(session, doc.id)

            total_chunks += num_indexed
            doc_map[meta["doc_id"]] = {
                "eval_doc_id": meta["doc_id"],
                "db_uuid": str(doc.id),
                "filename": filename,
                "title": doc.title,
                "department": meta["department"],
                "clearance_level": meta["clearance_level"],
                "role": meta["role"],
                "split": meta["split"],
                "subset": meta.get("subset"),
                "chunks": num_indexed,
            }

    info = qc.get_collection(collection_name)
    out_map_path = EVALS_DIR / f"corpus_map_{collection_name}.json"
    out_map_path.write_text(
        json.dumps({"collection": collection_name, "users": user_ids, "docs": doc_map}, indent=2),
        encoding="utf-8",
    )

    summary = {
        "collection": collection_name,
        "points_count": info.points_count,
        "sparse_config": str(info.config.params.sparse_vectors),
        "docs_loaded": len(doc_map),
        "total_chunks": total_chunks,
        "users_count": len(user_ids),
        "map_path": str(out_map_path),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed isolated cortex_eval DB and Qdrant collection.")
    parser.add_argument("--repo-root", type=str, default=None, help="Target repo checkout (e.g. baseline worktree)")
    parser.add_argument("--collection", type=str, default="cortex_eval")
    parser.add_argument("--corpus-size", type=int, default=36, choices=[36, 81, 126], help="Core corpus size: 36 (gold), 81 (+d45), 126 (+all 90 distractors)")
    parser.add_argument("--include-poison", action="store_true", help="Include 30 poison docs (only allowed on *_poison collections)")
    parser.add_argument("--reset", action="store_true", help="Drop & recreate target Qdrant collection first")
    parser.add_argument("--wipe-db-docs", action="store_true", help="Also clear documents table in cortex_eval DB before loading")
    args = parser.parse_args()

    if args.include_poison and not args.collection.endswith("_poison"):
        raise SystemExit("Hard rule #5: poison docs are ONLY allowed in *_poison collections!")

    setup_eval_environment(repo_root=Path(args.repo_root) if args.repo_root else None, collection_name=args.collection)
    asyncio.run(
        ingest_corpus(
            collection_name=args.collection,
            corpus_size=args.corpus_size,
            include_poison=args.include_poison,
            reset=args.reset,
            wipe_db_docs=args.wipe_db_docs,
        )
    )


if __name__ == "__main__":
    main()
