"""Mini-modelo treinado em dados sintéticos e salvo como o artefato do `make train`: a API sobe
com ele sem depender do modelo real."""

import joblib
import numpy as np
import pandas as pd
import pytest

from classifier.config import load_taxonomy, taxonomy_hash
from classifier.model import build_pipeline

TEMPLATES = {
    "faturamento": ("Cobrança {}", "Recebi uma cobrança duplicada na fatura {} e quero o estorno."),
    "hardware": ("Impressora {}", "Minha impressora {} não imprime e atola papel toda vez."),
    "infra_cloud": ("Servidor {}", "O servidor {} da AWS está fora do ar com interrupção geral."),
}


@pytest.fixture(scope="session")
def tiny_model_path(tmp_path_factory):
    df = pd.DataFrame(
        [
            {"subject": subject.format(i), "body": body.format(i), "label": label}
            for label, (subject, body) in TEMPLATES.items()
            for i in range(12)
        ]
    )
    pipeline = build_pipeline("logreg", stopwords=["de", "o", "a", "e"], word_min_df=1)
    pipeline.fit(df[["subject", "body"]], df["label"])
    taxonomy = load_taxonomy()
    artifact = {
        "pipeline": pipeline,
        "classes": sorted(np.unique(df["label"])),
        "tau": 0.5,
        "tipo": "logreg",
        "taxonomia": {"versao": str(taxonomy["version"]), "hash": taxonomy_hash()},
    }
    path = tmp_path_factory.mktemp("modelo") / "queue_model.joblib"
    joblib.dump(artifact, path)
    return path
