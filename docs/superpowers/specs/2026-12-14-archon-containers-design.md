# Archon containers and README (plan group 19)

## Intent

Archon is a portfolio project: a reader should be able to start it and use it
without installing Python or uv. The owner, too, should run the chat as a
service rather than as two terminals. Group 19 packages the API and the chat
page as containers next to Qdrant, and rewrites the README for a reader who has
never seen the project.

## Goals

- `make up` (`docker compose up --build --detach --wait`) starts Qdrant,
  Ollama, the API and the chat page; the chat opens at `http://localhost:8501`.
- One image serves the API, the chat page and the ingest command.
- The library, saved chats and downloaded models survive `make down`.
- The README explains what Archon is, how it works, how to run it and how it is
  evaluated.

## Non-goals

- The GPU inside Archon's containers. The embedder and reranker run on the CPU
  by design: the chat model fills the 8 GB GPU.
- The evaluation commands in a container. They write `eval/` in the checkout
  and need the dev dependencies (DeepEval), so they stay on the host with uv.
- Hosting, TLS or a reverse proxy: every port stays on this machine.

## Design

| Piece | Decision |
|---|---|
| Image | `Dockerfile`, two stages on `python:3.14-slim`. uv (pinned) installs the locked dependencies in their own layer, then the project; the runtime stage copies the venv, the source and `.streamlit/config.toml` (root-owned, read-only to the app), runs as a non-root `archon` user and defaults to the API (`uvicorn … --host 0.0.0.0 --port 8000`). The data and model-cache folders exist in the image and belong to `archon`, so fresh named volumes on them start writable. |
| PyTorch | The image installs the CPU-only build through a `cpu` extra sourced from the PyTorch CPU index; this keeps about 3 GB of CUDA libraries out of the image. A matching `cuda` extra exists only so uv locks both builds side by side; the host's plain `uv sync` keeps PyPI's build, which can use the GPU (`ARCHON_MODEL_DEVICE=cuda` for faster ingests). |
| Build context | `.dockerignore` admits only `pyproject.toml`, `uv.lock`, `README.md` and `src/`, so books, `.env`, the venv and chats never enter the image. |
| `api` service | Built from the Dockerfile, port `127.0.0.1:8000`. Reaches Qdrant at `http://qdrant:6333` and Ollama at `OLLAMA_BASE_URL_IN_DOCKER` (`http://ollama:11434`; `host.docker.internal` via `host-gateway` for an Ollama on the host). Waits for `ollama-models` when that profile runs. Reads `.env` when present; the compose `environment` overrides what differs inside the container: the service URLs, `ARCHON_MODEL_DEVICE=cpu` (the image has no CUDA build) and the books and chats paths that match its mounts. Healthcheck on `/health`, which answers only after the models load; `start_period` 15 minutes because the first start downloads them. |
| `ui` service | Same image, runs `streamlit run src/archon/entrypoints/ui.py` headless on `0.0.0.0:8501`, port `127.0.0.1:8501`, `ARCHON_API_URL=http://api:8000`. Starts once the API is healthy. |
| Volumes | `huggingface_cache` (models, about 5 GB, downloaded once), `archon_chats` (the SQLite chat database at `data/chats/archon.db`), `ollama_models` (the chat model, about 7 GB, pulled once), the existing `qdrant_storage`, and `data/books` bind-mounted read-only for `docker compose run --rm api archon-ingest`. |
| Langfuse | Its six services move behind the `tracing` compose profile: `docker compose --profile tracing up -d`. Tracing stays off until its keys are set, so the default start no longer runs six containers nobody uses. |
| Ollama | An `ollama` service (pinned image, `OLLAMA_NO_CLOUD`, the GPU through an NVIDIA device reservation, port `127.0.0.1:${OLLAMA_PORT}`, models in the `ollama_models` volume) and a one-shot `ollama-models` that pulls the chat and judge models, both behind the `ollama` profile that `.env.example` turns on with `COMPOSE_PROFILES`. Needs the NVIDIA Container Toolkit and the Docker Engine (Docker Desktop's VM has no GPU). |
| Make | `make up` / `make down` / `make logs` for Docker, and `make services` (everything but `api` and `ui`) for host development and the evaluation; `make ui` serves the chat page from the host (on `127.0.0.1`) next to `make api`, for development. Streamlit's shared options (headless, no usage stats) live in `.streamlit/config.toml`, read by both. |
| Dependabot | Also proposes updates for the Dockerfile's and compose file's images; the Python base image gets patch updates only (Python 3.14 only). |

## README

Rewritten for a newcomer: what Archon is; the architecture diagram (ingestion
and answering); the stack with one line of "why" per tool; quick start
(the GPU check, books, `.env`, `make up`, ingest, open the chat);
running without Docker; the evaluation section, which links `eval/results.md`
and will quote its numbers once the owner's reviewed golden set has run
(a later PR); design notes (references from chunk locations, the labeled
general-knowledge section, the GPU budget); development commands.

## Verification

`docker compose build` succeeds; `make up` brings up `api` healthy and `ui`;
`curl localhost:8000/health` returns `{"status":"ok"}`; `/books` lists the 9
ingested books; a question asked through the API is answered end to end with
references and its chat is saved; the chat page answers 200; `make check`
passes.

## Builder calls

- The `tracing` profile for Langfuse (the main design had `docker compose up`
  start it too). The main design's Serving section is updated to match.
- The CPU-only PyTorch extra for the image.
- The chats volume path `data/chats/`, so the volume holds only the database.
