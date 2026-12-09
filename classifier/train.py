"""Seleção de modelo no dev, escolha do limiar τ e treino do modelo final.

Tudo aqui usa só o dev rotulado:
- `GridSearchCV` com `StratifiedGroupKFold` (grupos = quase-duplicatas), repetido com seeds
  diferentes, e macro-F1 como métrica principal;
- baselines (classe majoritária e regras) avaliados nas MESMAS dobras e com a MESMA métrica;
- previsões out-of-fold do modelo escolhido para a curva cobertura × acurácia e o τ.

O teste não é lido aqui: `load_training_data` falha se algum ticket do teste aparecer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from classifier.annotation import label_options
from classifier.config import (
    DEV_LABELS_CSV,
    FIGURES_DIR,
    MODEL_PATH,
    REPORTS_DIR,
    load_params,
    load_stopwords,
    load_taxonomy,
    taxonomy_hash,
)
from classifier.dataset import (
    DEV,
    assert_no_test_leakage,
    dev_tickets,
    load_labels,
    load_split,
    load_tickets,
)
from classifier.evaluate import (
    choose_threshold,
    classification_table,
    coverage_accuracy_curve,
    plot_confusion,
    plot_coverage_curve,
    plot_model_comparison,
)
from classifier.model import (
    MODEL_KINDS,
    MODEL_NAMES,
    build_pipeline,
    describe_params,
    param_grid,
    top_terms,
)
from classifier.rules import QueueRules

ABSTAIN = "(abstencao)"


@dataclass
class TrainingData:
    """Tickets rotulados do dev prontos para o scikit-learn."""

    X: pd.DataFrame  # subject, body
    y: np.ndarray
    groups: np.ndarray
    ticket_ids: np.ndarray

    @property
    def classes(self) -> list[str]:
        return sorted(np.unique(self.y))


def load_training_data(
    labels_path: Path = DEV_LABELS_CSV,
    *,
    batches: list[str] | None = None,
    taxonomy: dict[str, Any] | None = None,
    splits: pd.DataFrame | None = None,
    tickets: pd.DataFrame | None = None,
) -> TrainingData:
    """Rótulos do dev (sem `fora_escopo`) + texto e grupo de quase-duplicata de cada ticket."""
    taxonomy = taxonomy or load_taxonomy()
    splits = load_split() if splits is None else splits
    tickets = load_tickets() if tickets is None else tickets
    labels = load_labels(
        labels_path, allowed=label_options(taxonomy).values(), splits=splits, split=DEV
    )
    if batches:
        labels = labels[labels["batch"].isin(batches)]
    labels = labels[labels["label"] != taxonomy["out_of_scope"]["id"]]
    df = dev_tickets(tickets, splits).merge(labels[["ticket_id", "label"]], on="ticket_id")
    assert_no_test_leakage(df["ticket_id"], splits)
    return TrainingData(
        X=df[["subject", "body"]].reset_index(drop=True),
        y=df["label"].to_numpy(dtype=object),
        groups=df["dup_group"].to_numpy(),
        ticket_ids=df["ticket_id"].to_numpy(),
    )


def cv_splits(
    y: np.ndarray, groups: np.ndarray, n_splits: int, repeats: int, random_state: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Dobras estratificadas por fila e agrupadas por quase-duplicata, repetidas `repeats` vezes."""
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for repeat in range(repeats):
        cv = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state + repeat
        )
        splits += list(cv.split(np.zeros(len(y)), y, groups))
    return splits


def macro_f1_scorer(classes: list[str]):
    """Macro-F1 sobre as filas conhecidas; predição fora delas (abstenção) conta como erro."""
    return make_scorer(f1_score, average="macro", labels=classes, zero_division=0)


def grid_search(
    kind: str,
    data: TrainingData,
    splits: list,
    cfg: dict[str, Any],
    stopwords: list[str],
    random_state: int,
) -> pd.DataFrame:
    """Todas as combinações do grid de um tipo de modelo, com macro-F1 médio e desvio."""
    pipeline = build_pipeline(
        kind,
        stopwords=stopwords,
        word_min_df=cfg["word_min_df"],
        word_max_df=cfg["word_max_df"],
        char_ngram_range=tuple(cfg["char_ngram_range"]),
        random_state=random_state,
    )
    grid = param_grid(
        kind,
        cfg["grid"]["C"],
        cfg["grid"]["char_ngrams"],
        tuple(cfg["char_ngram_range"]),
        cfg["word_min_df"],
    )
    search = GridSearchCV(
        pipeline,
        grid,
        scoring=macro_f1_scorer(data.classes),
        cv=splits,
        n_jobs=-1,
        refit=False,
        error_score="raise",
    )
    search.fit(data.X, data.y)
    results = search.cv_results_
    rows = []
    for params, mean, std in zip(
        results["params"], results["mean_test_score"], results["std_test_score"], strict=True
    ):
        rows.append(
            {
                "tipo": kind,
                "modelo": MODEL_NAMES[kind],
                **describe_params(params),
                "f1_macro_media": mean,
                "f1_macro_desvio": std,
            }
        )
    return pd.DataFrame(rows)


def baseline_scores(data: TrainingData, splits: list, taxonomy: dict[str, Any]) -> pd.DataFrame:
    """Classe majoritária e regras de palavras-chave nas mesmas dobras e com a mesma métrica."""
    scorer = macro_f1_scorer(data.classes)
    dummy = cross_val_score(
        DummyClassifier(strategy="most_frequent"), data.X, data.y, cv=splits, scoring=scorer
    )
    rules = QueueRules(taxonomy).predict(data.X)["rules_queue"].fillna(ABSTAIN).to_numpy()
    rule_scores = np.array(
        [
            f1_score(
                data.y[test], rules[test], average="macro", labels=data.classes, zero_division=0
            )
            for _, test in splits
        ]
    )
    return pd.DataFrame(
        [
            {
                "tipo": "dummy",
                "modelo": "Classe majoritária",
                "f1_macro_media": dummy.mean(),
                "f1_macro_desvio": dummy.std(),
            },
            {
                "tipo": "regras",
                "modelo": "Regras (palavras-chave)",
                "f1_macro_media": rule_scores.mean(),
                "f1_macro_desvio": rule_scores.std(),
            },
        ]
    )


@dataclass
class TrainingResult:
    comparison: pd.DataFrame  # baselines + melhor configuração de cada tipo de modelo
    grid: pd.DataFrame  # todas as configurações testadas
    chosen: pd.Series
    pipeline: Pipeline  # treinado em todo o dev rotulado
    oof_proba: np.ndarray
    curve: pd.DataFrame
    threshold: dict[str, Any]
    data: TrainingData


def hyperparameters(row: pd.Series) -> dict[str, Any]:
    """Hiperparâmetros de uma configuração do grid, no formato gravado no artefato."""
    return {"C": float(row["C"]), "char_ngrams": bool(row["char_ngrams"])}


def configured_pipeline(kind: str, hyperparams: dict[str, Any], params: dict[str, Any]) -> Pipeline:
    """Pipeline (ainda não treinado) de um tipo de modelo com os hiperparâmetros dados."""
    cfg = params["model"]
    return build_pipeline(
        kind,
        stopwords=load_stopwords(),
        word_min_df=cfg["word_min_df"],
        word_max_df=cfg["word_max_df"],
        char_ngram_range=tuple(cfg["char_ngram_range"]),
        char_ngrams=hyperparams["char_ngrams"],
        C=hyperparams["C"],
        random_state=params["random_state"],
    )


def search_configurations(data: TrainingData, params: dict[str, Any]) -> tuple[list, pd.DataFrame]:
    """Dobras da validação cruzada e grid de todos os tipos de modelo, do melhor para o pior.

    Empate exato no macro-F1 médio favorece a Regressão Logística (mais simples e explicável).
    """
    cfg, seed = params["model"], params["random_state"]
    splits = cv_splits(data.y, data.groups, cfg["cv_folds"], cfg["cv_repeats"], seed)
    searches = pd.concat(
        [grid_search(kind, data, splits, cfg, load_stopwords(), seed) for kind in MODEL_KINDS],
        ignore_index=True,
    )
    order = {kind: i for i, kind in enumerate(MODEL_KINDS)}
    ranked = (
        searches.assign(_ordem=searches["tipo"].map(order))
        .sort_values(["f1_macro_media", "_ordem"], ascending=[False, True])
        .drop(columns="_ordem")
    )
    return splits, ranked


def best_per_kind(ranked: pd.DataFrame) -> pd.DataFrame:
    """Melhor configuração de cada tipo de modelo (a partir do grid já ordenado)."""
    return ranked.groupby("tipo", sort=False).head(1)


def run_training(
    data: TrainingData, *, params: dict[str, Any], taxonomy: dict[str, Any]
) -> TrainingResult:
    """Seleção de modelo, previsões out-of-fold, τ e ajuste final em todo o dev rotulado."""
    cfg = params["model"]
    splits, ranked = search_configurations(data, params)
    chosen = ranked.iloc[0]
    comparison = pd.concat(
        [baseline_scores(data, splits, taxonomy), best_per_kind(ranked)], ignore_index=True
    )

    pipeline = configured_pipeline(chosen["tipo"], hyperparameters(chosen), params)
    first_repeat = splits[: cfg["cv_folds"]]  # uma partição completa para o out-of-fold
    oof_proba = cross_val_predict(
        pipeline, data.X, data.y, cv=first_repeat, method="predict_proba", n_jobs=-1
    )
    curve = coverage_accuracy_curve(oof_proba, data.y, data.classes)
    threshold = choose_threshold(curve, cfg["target_accuracy"])
    pipeline.fit(data.X, data.y)
    return TrainingResult(
        comparison=comparison,
        grid=ranked,
        chosen=chosen,
        pipeline=pipeline,
        oof_proba=oof_proba,
        curve=curve,
        threshold=threshold,
        data=data,
    )


def save_artifacts(
    result: TrainingResult,
    *,
    params: dict[str, Any],
    taxonomy: dict[str, Any],
    batches: list[str] | None,
    model_path: Path = MODEL_PATH,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Grava modelo (joblib + metadados), relatórios do dev e figuras. Devolve o resumo."""
    data, chosen = result.data, result.chosen
    classes = data.classes
    oof_pred = np.asarray(classes)[result.oof_proba.argmax(axis=1)]
    report = classification_table(data.y, oof_pred, classes)

    summary = {
        "modelo": chosen["modelo"],
        "tipo": chosen["tipo"],
        "hiperparametros": hyperparameters(chosen),
        "cv": {
            "dobras": params["model"]["cv_folds"],
            "repeticoes": params["model"]["cv_repeats"],
            "f1_macro_media": round(float(chosen["f1_macro_media"]), 4),
            "f1_macro_desvio": round(float(chosen["f1_macro_desvio"]), 4),
        },
        # Baselines + melhor configuração de cada tipo de modelo. A avaliação no teste treina os
        # outros tipos com estes hiperparâmetros, sem refazer a busca.
        "comparacao": [
            {
                "modelo": row["modelo"],
                "tipo": row["tipo"],
                **({"hiperparametros": hyperparameters(row)} if row["tipo"] in MODEL_KINDS else {}),
                "f1_macro_media": round(float(row["f1_macro_media"]), 4),
                "f1_macro_desvio": round(float(row["f1_macro_desvio"]), 4),
            }
            for _, row in result.comparison.iterrows()
        ],
        "out_of_fold": {
            "f1_macro": round(float(report.loc["macro", "f1"]), 4),
            "acuracia": round(float((oof_pred == data.y).mean()), 4),
        },
        "limiar": {
            "acuracia_alvo": params["model"]["target_accuracy"],
            **{
                k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.threshold.items()
            },
        },
        "treino": {
            "tickets": int(len(data.y)),
            "por_fila": {k: int(v) for k, v in pd.Series(data.y).value_counts().items()},
            "lotes": batches or "todos",
        },
        "taxonomia": {"versao": str(taxonomy["version"]), "hash": taxonomy_hash()},
        "sklearn": sklearn.__version__,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": _reproducible(result.pipeline),
            "classes": classes,
            "tau": result.threshold["tau"],
            **summary,
        },
        model_path,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    # Um único relatório do dev: o resumo (também gravado no artefato) + os detalhes da seleção.
    errors = pd.DataFrame(
        {
            "ticket_id": data.ticket_ids,
            "rotulo": data.y,
            "previsto": oof_pred,
            "confianca": result.oof_proba.max(axis=1).round(3),
            "assunto": data.X["subject"].fillna("").astype(str).str.slice(0, 90),
        }
    )
    errors = errors[errors["rotulo"] != errors["previsto"]].sort_values(
        "confianca", ascending=False
    )
    details = {
        "out_of_fold": {
            **summary["out_of_fold"],
            "por_fila": {
                fila: {
                    "precisao": round(float(row["precisao"]), 4),
                    "recall": round(float(row["recall"]), 4),
                    "f1": round(float(row["f1"]), 4),
                    "suporte": int(row["suporte"]),
                }
                for fila, row in report.iterrows()
            },
            "erros": errors.to_dict(orient="records"),
        },
        "grid": [
            {
                "modelo": row["modelo"],
                "C": float(row["C"]),
                "char_ngrams": bool(row["char_ngrams"]),
                "f1_macro_media": round(float(row["f1_macro_media"]), 4),
                "f1_macro_desvio": round(float(row["f1_macro_desvio"]), 4),
            }
            for _, row in result.grid.iterrows()
        ],
        "termos_por_fila": {
            row["fila"]: row["termos"].split(", ")
            for _, row in top_terms(result.pipeline).iterrows()
        },
    }
    (reports_dir / "dev_metrics.json").write_text(
        json.dumps({**summary, **details}, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )

    comp = result.comparison
    plot_model_comparison(
        comp["modelo"],
        comp["f1_macro_media"],
        comp["f1_macro_media"] - comp["f1_macro_desvio"],
        comp["f1_macro_media"] + comp["f1_macro_desvio"],
        chosen["modelo"],
        figures_dir / "modelo_comparacao_dev.png",
        xlabel="macro-F1 na validação cruzada do dev (média ± desvio entre dobras)",
    )
    plot_coverage_curve(
        result.curve,
        result.threshold,
        params["model"]["target_accuracy"],
        figures_dir / "modelo_cobertura_dev.png",
    )
    plot_confusion(
        data.y,
        oof_pred,
        classes,
        figures_dir / "modelo_confusao_dev.png",
        f"Matriz de confusão out-of-fold no dev ({chosen['modelo']})",
    )
    return summary


def _reproducible(pipeline: Pipeline) -> Pipeline:
    """Tira do pipeline o único atributo que muda a cada execução.

    O TF-IDF guarda `id()` da lista de stopwords (um endereço de memória) para não revalidá-la.
    Sem ele, dois treinos iguais geram arquivos idênticos e, portanto, o mesmo `modelo_id`. O
    atributo é recriado na primeira predição.
    """
    for _, transformer, _ in pipeline.named_steps["features"].transformers_:
        if hasattr(transformer, "_stop_words_id"):
            del transformer._stop_words_id
    return pipeline


def _json_default(value: Any) -> Any:
    """Converte tipos do numpy para JSON."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"não serializável em JSON: {type(value).__name__}")


def train(batches: list[str] | None = None) -> dict[str, Any]:
    """Fluxo completo de `make train`."""
    params, taxonomy = load_params(), load_taxonomy()
    data = load_training_data(batches=batches, taxonomy=taxonomy)
    result = run_training(data, params=params, taxonomy=taxonomy)
    return save_artifacts(result, params=params, taxonomy=taxonomy, batches=batches)
