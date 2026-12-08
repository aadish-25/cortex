# Common tasks. Evals need Docker (Postgres, Redis, Qdrant) and LLM keys in .env.
# Set LLM_FAILOVER_ON_RATE_LIMIT=false (done below) so every eval call stays on one model.

EVAL_ENV = LLM_FAILOVER_ON_RATE_LIMIT=false

.PHONY: up migrate seed test test-llm build eval-security eval-holdout eval-crag evals

up:
	docker compose up -d postgres redis qdrant

migrate:
	uv run alembic upgrade head

seed:
	uv run python scripts/seed_users.py
	uv run python scripts/seed_documents.py

test:
	uv run pytest -q -p no:cacheprovider

test-llm:
	uv run pytest -q -p no:cacheprovider --run-llm

build:
	cd frontend && npm ci && npm run build

# Prompt-injection benchmark: 180 cases, 12 categories (evals/data/security_benchmark_180.jsonl)
eval-security:
	$(EVAL_ENV) uv run python evals/run_security_benchmark_180.py

# 38 usable held-out attacks the defences were never tuned on
eval-holdout:
	uv run python evals/sec_holdout_dataset.py
	$(EVAL_ENV) uv run python evals/run_security_benchmark_180.py --cases-jsonl evals/data/security_holdout.jsonl --run-tag sec_holdout

# Confidence gate + CRAG rewrite ablation on the 115-question set
eval-crag:
	$(EVAL_ENV) uv run python evals/run_r2_ablation.py --collection cortex_eval_126 --corpus-size 126 --commit-tag after_fixes

evals: eval-security eval-holdout eval-crag
