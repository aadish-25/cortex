# Cortex Documentation Index

This directory contains architecture specifications, engineering decisions, deployment runbooks, and operational references for Cortex (`d:\rankuno\cortex`).

| Document | Purpose |
|---|---|
| [PRD.md](./PRD.md) | Product requirements, 3D RBAC security model, retrieval & CRAG pipeline, DAG planner, and ADR summary |
| [DECISIONS.md](./DECISIONS.md) | Architecture Decision Log (`D1`–`D43`) covering vector store, RBAC, calibration, security, and runtime resilience |
| [CONCEPTUAL_REFERENCE.md](./CONCEPTUAL_REFERENCE.md) | High-level primer on hybrid search, MiniLM cross-encoder reranking, confidence gating, SSE, and token versioning |
| [FOCUS_AREAS.md](./FOCUS_AREAS.md) | Engineering highlights across retrieval quality, conversational UX, zero-trust security, orchestration, and MCP |
| [FRONTEND_SPEC.md](./FRONTEND_SPEC.md) | Live frontend routes, workspace layout, SSE client handling, citation cache, feedback persistence, and pagination contracts |
| [MEMORY_MANAGEMENT.md](./MEMORY_MANAGEMENT.md) | Short-term sliding window compaction and decoupled PostgreSQL + Qdrant + Redis Long-Term Memory architecture |
| [DEPLOYMENT.md](./DEPLOYMENT.md) | Production Railway topology, persistent volumes, environment configuration, startup probes, and worker sizing |
| [PROBLEMS_ENCOUNTERED.md](./PROBLEMS_ENCOUNTERED.md) | Engineering notes on non-obvious runtime fixes (Python 3.14 bcrypt, Windows `NullPool`, Qdrant fail-fast) |
| [FUTURE_SCOPE.md](./FUTURE_SCOPE.md) | Roadmap for upcoming capabilities beyond the current implementation |

Related project documentation:
- [Project README](../README.md)
- [Evaluation Plan](../evals/EVAL_PLAN.md)
- [Evaluation Report](../evals/REPORT.md)
