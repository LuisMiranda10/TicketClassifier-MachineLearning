"""Fixtures compartilhadas: um mini-modelo treinado em dados sintéticos, salvo como o artefato
do `make train` (pipeline + classes + τ + tipo, hiperparâmetros, treino e taxonomia)."""

import joblib
import numpy as np
import pandas as pd
import pytest

from classifier.config import load_taxonomy, taxonomy_hash
from classifier.model import build_pipeline

STOPWORDS = ["de", "o", "a", "meu", "minha", "com", "na", "no", "e", "da", "do"]

TEMPLATES = {
    "faturamento": (
        "Cobrança {}",
        "Recebi uma cobrança duplicada na fatura {} do cartão e quero o estorno.",
    ),
    "hardware": ("Impressora {}", "Minha impressora {} não imprime e atola papel toda vez."),
    "infra_cloud": ("Servidor {}", "O servidor {} da AWS está fora do ar com interrupção geral."),
}


@pytest.fixture(scope="session")
def tiny_corpus():
    rows = [
        {"subject": subject.format(i), "body": body.format(i), "label": label}
        for label, (subject, body) in TEMPLATES.items()
        for i in range(12)
    ]
    df = pd.DataFrame(rows)
    return df[["subject", "body"]], df["label"].to_numpy(dtype=object)


@pytest.fixture(scope="session")
def tiny_model_path(tmp_path_factory, tiny_corpus):
    X, y = tiny_corpus
    pipeline = build_pipeline("logreg", stopwords=STOPWORDS, word_min_df=1, char_ngrams=True)
    pipeline.fit(X, y)
    taxonomy = load_taxonomy()
    artifact = {
        "pipeline": pipeline,
        "classes": sorted(np.unique(y)),
        "tau": 0.5,
        "tipo": "logreg",
        "hiperparametros": {"C": 1.0, "char_ngrams": True},
        "treino": {
            "tickets": len(y),
            "por_fila": {k: int(v) for k, v in pd.Series(y).value_counts().items()},
            "lotes": "todos",
        },
        "taxonomia": {"versao": str(taxonomy["version"]), "hash": taxonomy_hash()},
    }
    path = tmp_path_factory.mktemp("modelo") / "queue_model.joblib"
    joblib.dump(artifact, path)
    return path
