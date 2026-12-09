"""Pipeline de classificação de fila: limpeza → TF-IDF → modelo linear.

O mesmo `Pipeline` roda no treino, na validação cruzada e na inferência (CLI/API): recebe um
DataFrame com `subject` e `body` e devolve a fila com probabilidades.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from classifier.preprocessing import TextCleaner

ModelKind = Literal["logreg", "svc"]
MODEL_KINDS: tuple[ModelKind, ...] = ("logreg", "svc")
MODEL_NAMES = {"logreg": "Regressão Logística", "svc": "LinearSVC calibrado"}


def word_vectorizer(stopwords: list[str], min_df: int, max_df: float) -> TfidfVectorizer:
    """TF-IDF de palavras 1-2, sem acentos e sem stopwords (como na descoberta)."""
    return TfidfVectorizer(
        strip_accents="unicode",
        stop_words=stopwords,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
    )


def char_vectorizer(ngram_range: tuple[int, int], min_df: int) -> TfidfVectorizer:
    """TF-IDF de n-gramas de caracteres dentro das palavras (tolera flexões e grafias)."""
    return TfidfVectorizer(
        strip_accents="unicode",
        analyzer="char_wb",
        ngram_range=tuple(ngram_range),
        min_df=min_df,
        sublinear_tf=True,
    )


def build_pipeline(
    kind: ModelKind,
    *,
    stopwords: list[str],
    word_min_df: int = 2,
    word_max_df: float = 0.9,
    char_ngram_range: tuple[int, int] = (3, 5),
    char_ngrams: bool = False,
    C: float = 1.0,
    random_state: int = 0,
) -> Pipeline:
    """Pipeline completo para um tipo de modelo.

    - `logreg`: Regressão Logística multinomial; probabilidades nativas e coeficientes por
      classe (explicável).
    - `svc`: LinearSVC dentro de `CalibratedClassifierCV` (sigmoid), porque o SVC sozinho não
      dá probabilidades e o roteamento por limiar precisa delas.

    Ambos usam `class_weight="balanced"`: as filas são desbalanceadas.
    """
    features = ColumnTransformer(
        [
            ("word", word_vectorizer(stopwords, word_min_df, word_max_df), "text"),
            (
                "char",
                char_vectorizer(char_ngram_range, word_min_df) if char_ngrams else "drop",
                "text",
            ),
        ],
        sparse_threshold=1.0,  # sempre esparso: o formato da saída não pode depender da entrada
    )
    if kind == "logreg":
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    elif kind == "svc":
        clf = CalibratedClassifierCV(
            LinearSVC(C=C, class_weight="balanced", random_state=random_state),
            method="sigmoid",
            cv=3,
        )
    else:
        raise ValueError(f"modelo desconhecido: {kind!r}")
    return Pipeline([("clean", TextCleaner()), ("features", features), ("clf", clf)])


def param_grid(
    kind: ModelKind,
    C_values: list[float],
    char_options: list[bool],
    char_ngram_range: tuple[int, int],
    min_df: int,
) -> dict[str, list[Any]]:
    """Grid do `GridSearchCV`: C do modelo × com/sem n-gramas de caracteres."""
    c_param = "clf__C" if kind == "logreg" else "clf__estimator__C"
    chars = [char_vectorizer(char_ngram_range, min_df) if on else "drop" for on in char_options]
    return {c_param: list(C_values), "features__char": chars}


def describe_params(params: dict[str, Any]) -> dict[str, Any]:
    """Versão legível de uma combinação do grid (para relatórios)."""
    C = params.get("clf__C", params.get("clf__estimator__C"))
    return {"C": C, "char_ngrams": params.get("features__char") != "drop"}


def describe_pipeline(pipeline: Pipeline) -> dict[str, Any]:
    """Tipo e hiperparâmetros de um pipeline de `build_pipeline`, como nos metadados do artefato."""
    params = pipeline.get_params()
    kind = "logreg" if isinstance(params["clf"], LogisticRegression) else "svc"
    return {"tipo": kind, **describe_params(params)}


def linear_coefficients(pipeline: Pipeline) -> np.ndarray:
    """Coeficientes (classes × features) do modelo ajustado.

    Para o SVC calibrado, é a média dos SVCs internos da calibração.
    """
    clf = pipeline.named_steps["clf"]
    if isinstance(clf, LogisticRegression):
        return clf.coef_
    return np.mean([c.estimator.coef_ for c in clf.calibrated_classifiers_], axis=0)


def top_terms(pipeline: Pipeline, n: int = 10) -> pd.DataFrame:
    """Termos com maior peso positivo por classe: o que o modelo usa para decidir cada fila."""
    names = pipeline.named_steps["features"].get_feature_names_out()
    is_word = np.array([name.startswith("word__") for name in names])
    words = np.array([name.split("__", 1)[1] for name in names])[is_word]
    coef = linear_coefficients(pipeline)[:, is_word]  # só palavras: legíveis para humanos
    classes = pipeline.named_steps["clf"].classes_
    rows = []
    for i, label in enumerate(classes):
        order = np.argsort(coef[i])[::-1][:n]
        rows.append({"fila": label, "termos": ", ".join(words[order])})
    return pd.DataFrame(rows)
