"""API HTTP do classificador de tickets (FastAPI).

Rodar localmente: `make api` (ou `uv run uvicorn api.app:app --port 8000`).
Documentação interativa em http://localhost:8000/docs.

- O modelo é carregado uma vez, na inicialização (`MODEL_PATH`, padrão
  classifier/models/queue_model.joblib); sem modelo ou com taxonomia diferente da do treino, a
  API não sobe.
- Cada predição pode ser registrada em JSONL (`PREDICTIONS_LOG`) para monitoramento: id, hash do
  texto, fila, probabilidade, rota e prioridade. O texto bruto nunca é gravado (LGPD).
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator

from classifier import __version__
from classifier.config import MODEL_PATH, load_params
from classifier.predict import Prediction, TicketClassifier

LIMITS = load_params()["inference"]


class TicketIn(BaseModel):
    subject: str = Field(
        "", max_length=LIMITS["max_subject_chars"], description="Assunto (opcional)"
    )
    body: str = Field(
        ..., min_length=1, max_length=LIMITS["max_body_chars"], description="Corpo do ticket"
    )

    @field_validator("body")
    @classmethod
    def body_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("o corpo do ticket está vazio")
        return value

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "subject": "Cobrança duplicada na fatura",
                    "body": "Fui cobrado duas vezes pela assinatura deste mês. "
                    "Podem verificar e estornar o valor?",
                }
            ]
        }
    }


class BatchIn(BaseModel):
    tickets: list[TicketIn] = Field(..., min_length=1, max_length=LIMITS["max_batch_size"])


class QueueScore(BaseModel):
    fila: str
    probabilidade: float


class ClassificationOut(BaseModel):
    id: str = Field(description="Identificador desta predição (também no log)")
    fila: str = Field(description="Fila prevista (sugestão, mesmo quando a rota é triagem)")
    probabilidade: float
    top_3: list[QueueScore]
    rota: Literal["fila", "triagem"]
    motivos_triagem: list[str]
    prioridade: Literal["alta", "media", "baixa"]
    motivos_prioridade: list[str]
    urgencia_declarada: bool = Field(description="O cliente pediu urgência (não eleva prioridade)")
    termos_relevantes: list[str]
    modelo_id: str
    versao_taxonomia: str


class BatchOut(BaseModel):
    resultados: list[ClassificationOut]


class HealthOut(BaseModel):
    status: Literal["ok"]
    versao_api: str
    modelo_id: str
    versao_taxonomia: str
    tau: float
    filas: list[str]


def _log(path: Path | None, ticket: TicketIn, out: ClassificationOut) -> None:
    if path is None:
        return
    record = {
        "id": out.id,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "texto_sha256": hashlib.sha256(f"{ticket.subject}\n{ticket.body}".encode()).hexdigest(),
        "palavras": len(ticket.body.split()),
        "tem_assunto": bool(ticket.subject.strip()),
        "fila": out.fila,
        "probabilidade": out.probabilidade,
        "rota": out.rota,
        "motivos_triagem": out.motivos_triagem,
        "prioridade": out.prioridade,
        "modelo_id": out.modelo_id,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def create_app(model_path: Path | None = None, log_path: Path | None = None) -> FastAPI:
    """Monta a aplicação. Sem argumentos, lê `MODEL_PATH` e `PREDICTIONS_LOG` do ambiente."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = model_path or Path(os.environ.get("MODEL_PATH", MODEL_PATH))
        app.state.classifier = TicketClassifier.load(path)
        env_log = os.environ.get("PREDICTIONS_LOG")
        app.state.log_path = log_path or (Path(env_log) if env_log else None)
        yield

    app = FastAPI(
        title="Classificador de tickets de atendimento",
        version=__version__,
        description="Roteia tickets para a fila do time certo, com prioridade e motivos; "
        "casos de baixa confiança vão para triagem humana.",
        lifespan=lifespan,
    )

    def respond(request: Request, tickets: list[TicketIn]) -> list[ClassificationOut]:
        classifier: TicketClassifier = request.app.state.classifier
        frame = pd.DataFrame([{"subject": t.subject, "body": t.body} for t in tickets])
        predictions: list[Prediction] = classifier.predict_frame(frame)
        results = []
        for ticket, prediction in zip(tickets, predictions, strict=True):
            out = ClassificationOut(
                id=str(uuid.uuid4()),
                modelo_id=classifier.model_id,
                versao_taxonomia=classifier.taxonomy_version,
                **prediction.as_dict(),
            )
            _log(request.app.state.log_path, ticket, out)
            results.append(out)
        return results

    @app.get("/health", response_model=HealthOut)
    def health(request: Request) -> HealthOut:
        classifier: TicketClassifier = request.app.state.classifier
        return HealthOut(
            status="ok",
            versao_api=__version__,
            modelo_id=classifier.model_id,
            versao_taxonomia=classifier.taxonomy_version,
            tau=classifier.tau,
            filas=[str(c) for c in classifier.classes],
        )

    @app.post("/classify", response_model=ClassificationOut)
    def classify(ticket: TicketIn, request: Request) -> ClassificationOut:
        """Classifica um ticket: fila, prioridade, rota (fila ou triagem) e motivos."""
        return respond(request, [ticket])[0]

    @app.post("/classify/batch", response_model=BatchOut)
    def classify_batch(batch: BatchIn, request: Request) -> BatchOut:
        """Classifica até `max_batch_size` tickets de uma vez (mesma ordem da entrada)."""
        return BatchOut(resultados=respond(request, batch.tickets))

    return app


app = create_app()
