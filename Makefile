.DEFAULT_GOAL := help
.PHONY: help install hooks format lint typecheck test test-qdrant test-all check audit up services down logs ingest api ui eval-draft eval-finalize eval-retrieval eval clean

help: ## List the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-14s %s\n", $$1, $$2}'

install: ## Install all dependency groups and the git hooks
	uv sync --all-groups
	uv run prek install

hooks: ## Install the git hooks only
	uv run prek install

format: ## Format and auto-fix lint issues
	uv run ruff format .
	uv run ruff check --fix .

lint: ## Check formatting, lint rules, security lint and dependency direction without changing files
	uv run ruff format --check .
	uv run ruff check .
	uv run bandit --quiet -r src/
	uv run lint-imports

typecheck: ## Type-check the source with ty
	uv run ty check src/

test: ## Run unit tests with coverage (skips integration tests)
	uv run pytest -m "not integration"

test-qdrant: ## Run the integration tests that need only Qdrant (skipped when it is down, except in CI)
	uv run pytest -m qdrant --no-cov

test-all: ## Run every test, including those that need Qdrant and Ollama
	uv run pytest

check: ## Every hook on all files, commit and push stages: exactly what CI runs
	uv run prek run --all-files --show-diff-on-failure --hook-stage pre-commit
	uv run prek run --all-files --show-diff-on-failure --hook-stage pre-push

# The audit is the one check that asks the network (PyPI's vulnerability data). PyPI sometimes
# answers slowly, so each request may wait longer than pip-audit's 15-second default, and a failed
# run is tried once more before the audit fails.
AUDIT_TIMEOUT_SECONDS := 60
AUDIT_COMMAND := uv export --locked --all-groups --no-emit-project --format requirements.txt \
	| uvx pip-audit@2.10.1 --strict --disable-pip --timeout $(AUDIT_TIMEOUT_SECONDS) --requirement /dev/stdin

audit: ## Scan the locked dependencies for known vulnerabilities (retried once if PyPI fails)
	$(AUDIT_COMMAND) \
		|| { echo "audit: failed (vulnerability found or PyPI unreachable); running once more"; $(AUDIT_COMMAND); }

up: ## Build and start Archon in Docker (Qdrant, Ollama and its model, the API, the chat page on http://localhost:8501) and wait until it is healthy
	docker compose up --build --detach --wait

services: ## Like make up, without the API and the chat page: for make api, make ingest and the evaluation on the host
	docker compose up --build --detach --wait --scale api=0 --scale ui=0

down: ## Stop every Docker service, whatever its profile; the library, saved chats and models stay in volumes
	docker compose --profile '*' down

logs: ## Follow every Docker service's logs
	docker compose --profile '*' logs --follow

ingest: ## Index the books in the books folder
	uv run archon-ingest

api: ## Serve the answering API on http://127.0.0.1:8000 (start Qdrant and Ollama with make services)
	uv run uvicorn archon.entrypoints.api:app --host 127.0.0.1 --port 8000

ui: ## Serve the chat page on http://localhost:8501 (needs `make api` running)
	uv run streamlit run src/archon/entrypoints/ui.py --server.address=127.0.0.1

eval-draft: ## Draft golden questions from the indexed books for review (needs Qdrant and Ollama)
	uv run archon-draft-golden-set

eval-finalize: ## Write the reviewed draft questions to the golden set (see eval/README.md)
	uv run archon-draft-golden-set --finalize

eval-retrieval: ## Score retrieval of each pipeline variant against the golden set, in minutes (needs Qdrant)
	uv run archon-eval --retrieval-only

eval: ## Score retrieval and the judged answers against the golden set, about an hour (needs Qdrant and Ollama)
	uv run archon-eval

clean: ## Remove caches and coverage output
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov dist
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
