"""Inferência: fila + prioridade + rota (fila do time ou triagem humana), com os motivos.

`TicketClassifier` junta o modelo treinado (`make train`), as regras de prioridade e as
sinalizações de entrada. É o mesmo código usado pela CLI (`make predict`) e pela API.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from classifier.config import MODEL_PATH, load_params, load_taxonomy, taxonomy_hash
from classifier.model import linear_coefficients
from classifier.preprocessing import clean_text, is_support_reply
from classifier.rules import PriorityRules

ROUTE_QUEUE, ROUTE_TRIAGE = "fila", "triagem"


class ModelMismatchError(RuntimeError):
    """O modelo salvo não corresponde à taxonomia ou aos rótulos atuais: precisa de novo treino."""


@dataclass(frozen=True)
class Prediction:
    """Resultado de um ticket. A fila prevista vem sempre, inclusive quando a rota é triagem
    (serve de sugestão para quem faz a triagem)."""

    fila: str
    probabilidade: float
    top_3: list[dict[str, Any]]
    rota: str
    motivos_triagem: list[str]
    prioridade: str
    motivos_prioridade: list[str]
    urgencia_declarada: bool
    termos_relevantes: list[str]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class TicketClassifier:
    """Classificador pronto para uso: `TicketClassifier.load().predict_one(assunto, corpo)`.

    Rota `triagem` quando:
    - a probabilidade da fila prevista fica abaixo de τ (escolhido no dev);
    - o texto parece resposta do próprio suporte;
    - o corpo é curto demais para decidir.
    """

    def __init__(
        self,
        artifact: dict[str, Any],
        *,
        taxonomy: dict[str, Any],
        params: dict[str, Any],
        model_id: str,
    ):
        self.pipeline = artifact["pipeline"]
        # Limpeza + TF-IDF de um lado e classificador do outro: cada lote é vetorizado uma vez e a
        # mesma matriz serve às probabilidades e aos termos relevantes.
        self._features, self._model = self.pipeline[:-1], self.pipeline[-1]
        self.classes = np.asarray(artifact["classes"], dtype=object)
        self.tau = float(artifact["tau"])
        self.taxonomy_version = str(artifact["taxonomia"]["versao"])
        self.model_id = model_id
        self.min_words = params["min_body_words"]
        self.n_terms = params["n_relevant_terms"]
        self.priority = PriorityRules(taxonomy)
        names = self.pipeline.named_steps["features"].get_feature_names_out()
        self._is_word = np.array([name.startswith("word__") for name in names])
        self._terms = np.array([name.split("__", 1)[1] for name in names], dtype=object)
        self._coef = linear_coefficients(self.pipeline)

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> TicketClassifier:
        """Carrega o artefato do `make train` e confere a taxonomia."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} não existe: rode `make train` antes")
        artifact = joblib.load(path)
        expected, current = artifact["taxonomia"]["hash"], taxonomy_hash()
        if expected != current:
            raise ModelMismatchError(
                f"modelo treinado com a taxonomia {expected}, mas a atual é {current}: "
                "rode `make train` de novo"
            )
        model_id = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        return cls(
            artifact,
            taxonomy=load_taxonomy(),
            params=load_params()["inference"],
            model_id=model_id,
        )

    def predict_one(self, subject: str | None, body: str) -> Prediction:
        frame = pd.DataFrame({"subject": [subject or ""], "body": [body]})
        return self.predict_frame(frame)[0]

    def predict_frame(self, df: pd.DataFrame) -> list[Prediction]:
        """Um resultado por linha de `df` (colunas `subject` e `body`), na mesma ordem."""
        X = pd.DataFrame(
            {
                "subject": df["subject"].fillna("").astype(str).to_numpy(),
                "body": df["body"].fillna("").astype(str).to_numpy(),
            }
        )
        features = sparse.csr_matrix(self._features.transform(X))
        proba = self._model.predict_proba(features)
        results = []
        for i, (subject, body) in enumerate(zip(X["subject"], X["body"], strict=True)):
            order = np.argsort(proba[i])[::-1]
            best = order[0]
            probability = float(proba[i, best])
            triage = []
            if is_support_reply(body):
                triage.append("resposta_do_suporte")
            if len(clean_text(body).split()) < self.min_words:
                triage.append("texto_insuficiente")
            if probability < self.tau:
                triage.append("baixa_confianca")
            priority = self.priority.assess(subject, body)
            results.append(
                Prediction(
                    fila=str(self.classes[best]),
                    probabilidade=round(probability, 4),
                    top_3=[
                        {
                            "fila": str(self.classes[j]),
                            "probabilidade": round(float(proba[i, j]), 4),
                        }
                        for j in order[:3]
                    ],
                    rota=ROUTE_TRIAGE if triage else ROUTE_QUEUE,
                    motivos_triagem=triage,
                    prioridade=priority.level,
                    motivos_prioridade=priority.reasons,
                    urgencia_declarada=priority.declared_urgency,
                    termos_relevantes=self._relevant_terms(features[i], best),
                )
            )
        return results

    def _relevant_terms(self, row, class_index: int) -> list[str]:
        """Palavras do ticket que mais empurraram a decisão para a fila prevista
        (valor TF-IDF × coeficiente da fila; só contribuições positivas)."""
        words = self._is_word[row.indices]
        idx, values = row.indices[words], row.data[words]
        contribution = values * self._coef[class_index, idx]
        order = np.argsort(contribution)[::-1]
        return [str(self._terms[idx[j]]) for j in order[: self.n_terms] if contribution[j] > 0]


def predictions_table(df: pd.DataFrame, predictions: list[Prediction]) -> pd.DataFrame:
    """Tabela plana (uma linha por ticket) para gravar em CSV."""
    rows = []
    for ticket_id, p in zip(df["ticket_id"], predictions, strict=True):
        rows.append(
            {
                "ticket_id": ticket_id,
                "fila": p.fila,
                "probabilidade": p.probabilidade,
                "rota": p.rota,
                "motivos_triagem": "; ".join(p.motivos_triagem),
                "prioridade": p.prioridade,
                "motivos_prioridade": "; ".join(p.motivos_prioridade),
                "urgencia_declarada": p.urgencia_declarada,
                "termos_relevantes": ", ".join(p.termos_relevantes),
            }
        )
    return pd.DataFrame(rows)
