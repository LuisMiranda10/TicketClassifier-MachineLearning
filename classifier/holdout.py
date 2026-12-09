"""Avaliação única no conjunto de teste.

O teste foi isolado antes de qualquer descoberta, rotulado com o codebook congelado e é avaliado
uma vez, com o modelo já congelado por `make train`. Nada aqui realimenta o modelo, o τ, as regras
ou a taxonomia.

Medidos nos mesmos tickets e com as mesmas métricas:
- baselines: classe majoritária (ajustada no dev) e regras de palavras-chave;
- o modelo oficial: o artefato congelado, escolhido no dev antes de o teste ser rotulado;
- por transparência, o melhor de cada outro tipo de modelo no grid do dev, treinado no mesmo dev
  rotulado com os hiperparâmetros que o `make train` gravou no artefato.

A busca do dev não é refeita: os metadados do artefato são conferidos contra o pipeline salvo e o
dev rotulado atual (`check_artifact`).

Intervalos de confiança por bootstrap pareado, reamostrando grupos de quase-duplicatas.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from classifier.annotation import label_options
from classifier.config import (
    FIGURES_DIR,
    MODEL_PATH,
    REPORTS_DIR,
    TEST_LABELS_CSV,
    load_params,
    load_taxonomy,
)
from classifier.dataset import (
    TEST,
    DataValidationError,
    ids_in_split,
    load_labels,
    load_split,
    load_tickets,
)
from classifier.evaluate import (
    SUMMARY_METRICS,
    classification_table,
    coverage_accuracy_curve,
    group_bootstrap,
    label_metrics,
    percentile_interval,
    plot_confusion,
    plot_coverage_curve,
    plot_model_comparison,
)
from classifier.model import MODEL_KINDS, describe_pipeline
from classifier.predict import ROUTE_QUEUE, ModelMismatchError, Prediction, TicketClassifier
from classifier.rules import QueueRules
from classifier.train import ABSTAIN, TrainingData, configured_pipeline, load_training_data

DUMMY_NAME = "Classe majoritária"
RULES_NAME = "Regras (palavras-chave)"


class HoldoutReuseError(RuntimeError):
    """O teste já avaliou outro modelo ou outros rótulos."""


@dataclass
class HoldoutData(TrainingData):
    """Tickets do teste com rótulo de fila; os `fora_escopo` ficam à parte."""

    doubt: np.ndarray
    out_of_scope: pd.DataFrame  # ticket_id, subject, body


def load_holdout_data(
    labels_path: Path = TEST_LABELS_CSV,
    *,
    taxonomy: dict[str, Any],
    splits: pd.DataFrame,
    tickets: pd.DataFrame,
) -> HoldoutData:
    """Rótulos do teste + texto e grupo de quase-duplicata. Exige o teste inteiro rotulado."""
    labels = load_labels(
        labels_path, allowed=label_options(taxonomy).values(), splits=splits, split=TEST
    )
    unlabeled = ids_in_split(splits, TEST) - set(labels["ticket_id"])
    if unlabeled:
        raise DataValidationError(
            f"{len(unlabeled)} tickets do teste sem rótulo: o teste é avaliado inteiro"
        )
    test = splits.loc[splits["split"] == TEST, ["ticket_id", "dup_group"]]
    df = tickets.merge(test, on="ticket_id").merge(
        labels[["ticket_id", "label", "doubt"]], on="ticket_id"
    )
    outside = df["label"] == taxonomy["out_of_scope"]["id"]
    queues = df[~outside].reset_index(drop=True)
    return HoldoutData(
        X=queues[["subject", "body"]],
        y=queues["label"].to_numpy(dtype=object),
        groups=queues["dup_group"].to_numpy(),
        ticket_ids=queues["ticket_id"].to_numpy(),
        doubt=queues["doubt"].to_numpy(dtype=bool),
        out_of_scope=df.loc[outside, ["ticket_id", "subject", "body"]].reset_index(drop=True),
    )


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def check_reuse(summary_path: Path, model_id: str, labels_id: str, *, force: bool) -> None:
    """Falha se o teste já avaliou outro modelo ou outra versão dos rótulos.

    Repetir a avaliação com o MESMO modelo e os MESMOS rótulos só reproduz o resultado. Avaliar
    outro modelo (ou rótulos revistos depois de ver o resultado) no mesmo teste o transforma em
    parte da seleção, e o número deixa de ser uma estimativa independente.
    """
    if force or not summary_path.exists():
        return
    previous = json.loads(summary_path.read_text(encoding="utf-8"))
    used = (previous.get("modelo_id"), previous.get("rotulos_id"))
    if used != (model_id, labels_id):
        raise HoldoutReuseError(
            f"o teste já avaliou o modelo {used[0]} com os rótulos {used[1]} "
            f"(agora: modelo {model_id}, rótulos {labels_id}). Avaliar de novo faz do teste parte "
            "da seleção; use --force só registrando o motivo."
        )


def check_artifact(artifact: dict[str, Any], dev: TrainingData) -> None:
    """Confere os metadados do artefato congelado, em vez de refazer a busca do dev.

    - O tipo e os hiperparâmetros gravados descrevem o pipeline salvo.
    - O dev rotulado atual tem as mesmas filas e os mesmos tickets por fila do treino; se não,
      o artefato ficou velho.
    """
    problems = []
    if describe_pipeline(artifact["pipeline"]) != {
        "tipo": artifact["tipo"],
        **artifact["hiperparametros"],
    }:
        problems.append("o tipo ou os hiperparâmetros gravados não descrevem o pipeline salvo")
    per_queue = {k: int(v) for k, v in pd.Series(dev.y).value_counts().items()}
    if list(artifact["classes"]) != dev.classes or artifact["treino"]["por_fila"] != per_queue:
        problems.append("o dev rotulado mudou depois do treino")
    if problems:
        raise ModelMismatchError("; ".join(problems) + ": rode `make train`")


def predict_candidates(
    artifact: dict[str, Any],
    dev: TrainingData,
    test: HoldoutData,
    *,
    params: dict[str, Any],
    taxonomy: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fila prevista no teste por cada candidato e as probabilidades do modelo oficial.

    O oficial é o artefato congelado. Os outros tipos de modelo são treinados no dev com os
    hiperparâmetros gravados no artefato.
    """
    rules = QueueRules(taxonomy).predict(test.X)["rules_queue"]
    predictions = {
        DUMMY_NAME: DummyClassifier(strategy="most_frequent").fit(dev.X, dev.y).predict(test.X),
        RULES_NAME: rules.astype(object).fillna(ABSTAIN).to_numpy(dtype=object),
    }
    classes = np.asarray(artifact["classes"], dtype=object)
    proba = artifact["pipeline"].predict_proba(test.X)
    for candidate in artifact["comparacao"]:
        if candidate["tipo"] == artifact["tipo"]:
            predictions[candidate["modelo"]] = classes[proba.argmax(axis=1)]
        elif candidate["tipo"] in MODEL_KINDS:
            pipeline = configured_pipeline(candidate["tipo"], candidate["hiperparametros"], params)
            predictions[candidate["modelo"]] = pipeline.fit(dev.X, dev.y).predict(test.X)
    return predictions, proba


def compare_models(
    y,
    predictions: dict[str, np.ndarray],
    groups,
    labels,
    *,
    reference: str,
    n_samples: int,
    confidence: float,
    random_state: int,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Métricas de cada modelo com IC e a diferença pareada de macro-F1 para `reference`."""
    samples = group_bootstrap(
        y, predictions, groups, labels, n_samples=n_samples, random_state=random_state
    )
    reference_f1 = label_metrics(y, predictions[reference], labels)["f1_macro"]
    rows = []
    for name, pred in predictions.items():
        point = label_metrics(y, pred, labels)
        low, high = percentile_interval(samples[name], confidence)
        row: dict[str, Any] = {"modelo": name}
        for metric in SUMMARY_METRICS:
            row |= {
                metric: point[metric],
                f"{metric}_inf": low[metric],
                f"{metric}_sup": high[metric],
            }
        if name == reference:
            row |= {"dif_f1_macro": np.nan, "dif_f1_macro_inf": np.nan, "dif_f1_macro_sup": np.nan}
        else:
            diff = samples[name]["f1_macro"] - samples[reference]["f1_macro"]
            d_low, d_high = percentile_interval(diff, confidence)
            row |= {
                "dif_f1_macro": point["f1_macro"] - reference_f1,
                "dif_f1_macro_inf": d_low,
                "dif_f1_macro_sup": d_high,
            }
        rows.append(row)
    return pd.DataFrame(rows), samples


def per_queue_table(y, pred, labels, samples: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Precisão, recall, F1 (com IC) e suporte de cada fila, mais a linha macro."""
    table = classification_table(y, pred, labels)
    low, high = percentile_interval(samples, confidence)
    keys = [f"f1_{label}" for label in labels] + ["f1_macro"]
    table["f1_inf"] = [low[k] for k in keys]
    table["f1_sup"] = [high[k] for k in keys]
    return table


def routing_summary(
    classifier: TicketClassifier, test: HoldoutData
) -> tuple[dict[str, Any], list[Prediction]]:
    """Rota de cada ticket como em produção (τ + sinalizações) e acerto dos roteados."""
    predictions = classifier.predict_frame(test.X)
    queue = np.array([p.fila for p in predictions], dtype=object)
    routed = np.array([p.rota == ROUTE_QUEUE for p in predictions])
    correct = queue == test.y
    reasons = pd.Series([r for p in predictions for r in p.motivos_triagem], dtype=object)
    outside = classifier.predict_frame(test.out_of_scope) if len(test.out_of_scope) else []
    summary = {
        "tickets": int(len(test.y)),
        "roteados": int(routed.sum()),
        "cobertura": routed.mean(),
        "acuracia_roteados": correct[routed].mean() if routed.any() else math.nan,
        # A fila prevista vai como sugestão para quem faz a triagem.
        "acuracia_sugestao_na_triagem": correct[~routed].mean() if (~routed).any() else math.nan,
        "motivos_triagem": {k: int(v) for k, v in reasons.value_counts().items()},
        "fora_escopo": [
            {"ticket_id": int(tid), "rota": p.rota, "motivos_triagem": p.motivos_triagem}
            for tid, p in zip(test.out_of_scope["ticket_id"], outside, strict=True)
        ],
    }
    return summary, predictions


def point_at_threshold(proba: np.ndarray, y, classes, tau: float) -> dict[str, Any]:
    """Cobertura e acurácia só pela probabilidade (sem as sinalizações) no τ do dev."""
    confidence = proba.max(axis=1)
    correct = np.asarray(classes, dtype=object)[proba.argmax(axis=1)] == np.asarray(y)
    routed = confidence >= tau
    return {
        "tau": tau,
        "cobertura": routed.mean(),
        "acuracia": correct[routed].mean() if routed.any() else math.nan,
        "roteados": int(routed.sum()),
    }


def errors_table(
    test: HoldoutData,
    predictions: dict[str, np.ndarray],
    official: str,
    proba: np.ndarray,
    routed: list[Prediction],
) -> list[dict[str, Any]]:
    """Erros do modelo oficial, do mais confiante para o menos: rota, regras e dúvida do rótulo."""
    table = pd.DataFrame(
        {
            "ticket_id": test.ticket_ids,
            "rotulo": test.y,
            "rotulo_em_duvida": test.doubt,
            "previsto": predictions[official],
            "confianca": proba.max(axis=1),
            "rota": [p.rota for p in routed],
            "regras": predictions[RULES_NAME],
            "assunto": test.X["subject"].fillna("").astype(str).str.slice(0, 90),
        }
    )
    wrong = table[table["rotulo"] != table["previsto"]].sort_values("confianca", ascending=False)
    return [
        {k: (bool(v) if isinstance(v, np.bool_) else v) for k, v in row.items()}
        for row in wrong.to_dict(orient="records")
    ]


def _clean(value: Any) -> Any:
    """Arredonda floats e troca NaN por null (JSON válido)."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return None if math.isnan(value) else round(float(value), 4)
    return value


def evaluate_holdout(
    *,
    force: bool = False,
    model_path: Path = MODEL_PATH,
    labels_path: Path = TEST_LABELS_CSV,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Fluxo completo de `make evaluate`: métricas, relatórios e figuras do teste."""
    params, taxonomy = load_params(), load_taxonomy()
    summary_path = reports_dir / "test_metrics.json"
    classifier = TicketClassifier.load(model_path)  # confere a taxonomia
    labels_id = file_digest(labels_path)
    check_reuse(summary_path, classifier.model_id, labels_id, force=force)

    artifact = joblib.load(model_path)
    splits, tickets = load_split(), load_tickets()
    batches = artifact["treino"]["lotes"]  # os mesmos lotes de rótulos do treino
    dev = load_training_data(
        batches=None if batches == "todos" else batches,
        taxonomy=taxonomy,
        splits=splits,
        tickets=tickets,
    )
    check_artifact(artifact, dev)
    test = load_holdout_data(labels_path, taxonomy=taxonomy, splits=splits, tickets=tickets)
    predictions, proba = predict_candidates(artifact, dev, test, params=params, taxonomy=taxonomy)

    official, labels = artifact["modelo"], list(artifact["classes"])
    cfg = params["evaluation"]
    comparison, samples = compare_models(
        test.y,
        predictions,
        test.groups,
        labels,
        reference=RULES_NAME,
        n_samples=cfg["bootstrap_samples"],
        confidence=cfg["confidence"],
        random_state=params["random_state"],
    )
    per_queue = per_queue_table(
        test.y, predictions[official], labels, samples[official], cfg["confidence"]
    )
    routing, routed = routing_summary(classifier, test)
    curve = coverage_accuracy_curve(proba, test.y, labels)
    at_tau = point_at_threshold(proba, test.y, labels, classifier.tau)
    sure = ~test.doubt

    summary = _clean(
        {
            "modelo_oficial": official,
            "modelo_id": classifier.model_id,
            "rotulos_id": labels_id,
            "taxonomia": artifact["taxonomia"],
            "teste": {
                "tickets_com_fila": int(len(test.y)),
                "fora_escopo": int(len(test.out_of_scope)),
                "por_fila": {k: int(v) for k, v in pd.Series(test.y).value_counts().items()},
                "rotulos_em_duvida": int(test.doubt.sum()),
            },
            "bootstrap": {
                "amostras": cfg["bootstrap_samples"],
                "confianca": cfg["confidence"],
                "unidade": "grupo de quase-duplicatas",
                "grupos": int(len(np.unique(test.groups))),
            },
            "comparacao": [
                {
                    "modelo": row["modelo"],
                    **{
                        key: row[key]
                        for metric in (*SUMMARY_METRICS, "dif_f1_macro")
                        for key in (metric, f"{metric}_inf", f"{metric}_sup")
                    },
                }
                for _, row in comparison.iterrows()
            ],
            "referencia_da_diferenca": RULES_NAME,
            "por_fila": {
                fila: {
                    **{k: row[k] for k in ("precisao", "recall", "f1", "f1_inf", "f1_sup")},
                    "suporte": int(row["suporte"]),
                }
                for fila, row in per_queue.iterrows()
            },
            "roteamento": {**routing, "esperado_no_dev": artifact["limiar"]},
            "curva_no_tau": at_tau,
            "sem_rotulos_em_duvida": {
                name: {
                    k: v
                    for k, v in label_metrics(test.y[sure], pred[sure], labels).items()
                    if k in SUMMARY_METRICS
                }
                for name, pred in predictions.items()
            },
            "dev": {
                "cv_f1_macro": artifact["cv"]["f1_macro_media"],
                "oof_f1_macro": artifact["out_of_fold"]["f1_macro"],
            },
            "erros": errors_table(test, predictions, official, proba, routed),
        }
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_model_comparison(
        comparison["modelo"],
        comparison["f1_macro"],
        comparison["f1_macro_inf"],
        comparison["f1_macro_sup"],
        official,
        figures_dir / "modelo_comparacao_teste.png",
        xlabel=f"macro-F1 no teste (IC de {cfg['confidence']:.0%} por bootstrap)",
        title="Teste: baselines × modelos (azul = oficial, escolhido no dev)",
    )
    plot_confusion(
        test.y,
        predictions[official],
        labels,
        figures_dir / "modelo_confusao_teste.png",
        f"Matriz de confusão no teste ({official})",
    )
    plot_coverage_curve(
        curve,
        at_tau,
        params["model"]["target_accuracy"],
        figures_dir / "modelo_cobertura_teste.png",
        title="Cobertura × acurácia no teste (τ escolhido no dev)",
        label_offset=(-240, -30),
    )
    return summary
