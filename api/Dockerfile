# syntax=docker/dockerfile:1
# API do classificador de tickets, em duas etapas:
#   builder: o uv instala as dependências e o projeto (como pacote) num ambiente virtual e o
#            modelo é treinado ali mesmo, a partir do CSV, da divisão e dos rótulos versionados;
#   runtime: só o Python, esse ambiente virtual pronto e o modelo treinado. Sem uv, sem cache de
#            download, sem dados e sem o código-fonte do repositório.
#
# Build a partir da raiz do repositório (o contexto precisa de classifier/ e api/):
#   make docker-build   →   docker build -f api/Dockerfile -t ticket-classifier .
# Só precisa de Docker: o treino é determinístico e gera o mesmo modelo_id de `make train`.

ARG PYTHON_IMAGE=python:3.12-slim

# --- builder -------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Dependências primeiro: a camada é reaproveitada enquanto o uv.lock não mudar. O cache do uv fica
# num volume de build e não entra em nenhuma imagem.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra api --no-install-project

# Projeto instalado como pacote (não editável): código + configs (taxonomia, parâmetros,
# stopwords) vão para o site-packages do ambiente virtual. --reinstall-package força o rebuild:
# sem ele, o uv reaproveita do cache o pacote da build anterior (a chave do cache é o
# pyproject.toml) e a imagem sai com código ou taxonomia desatualizados.
COPY classifier ./classifier
COPY api ./api
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra api --no-editable --reinstall-package ticket-classifier

# Treino (~10 s): roda a partir do código em /app (python -m usa o diretório atual), então lê os
# dados e grava o modelo em /app/classifier/. Só o modelo segue para a imagem final.
RUN .venv/bin/python -m classifier.cli train

# --- runtime -------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/queue_model.joblib \
    PREDICTIONS_LOG=/app/logs/predictions.jsonl

RUN useradd --create-home --uid 1000 app && mkdir -p /app/logs && chown app /app/logs

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/classifier/models/queue_model.joblib /app/models/queue_model.joblib

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
