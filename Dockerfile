# One image for every Archon service: the API, the chat page and the ingest command. Ollama runs in
# its own container on the GPU (compose.yaml); the embedder and reranker run on the CPU here.

FROM python:3.14-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first, in their own layer, so a source change does not reinstall them.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --extra cpu --no-install-project
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra cpu

FROM python:3.14-slim
RUN useradd --create-home --uid 1000 archon
WORKDIR /app
# Root keeps the code; archon can read it but not change it.
COPY --from=build /app/.venv /app/.venv
# The source too: the project is an editable install, so the venv points at /app/src, and
# `streamlit run` takes the page's file path.
COPY --from=build /app/src /app/src
COPY .streamlit ./.streamlit
# Owned by archon, so the named volumes mounted on them start writable.
RUN mkdir -p /app/data/chats /home/archon/.cache/huggingface \
    && chown -R archon:archon /app/data /home/archon/.cache
USER archon
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
EXPOSE 8000 8501
CMD ["uvicorn", "archon.entrypoints.api:app", "--host", "0.0.0.0", "--port", "8000"]
