"""Métricas, limiar de confiança (τ) e figuras de avaliação.

Usado na seleção de modelo (previsões out-of-fold do dev) e, na fase final, na avaliação única
do teste.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MultipleLocator
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# Métricas por modelo no teste (e em cada reamostragem do bootstrap).
SUMMARY_METRICS = ("f1_macro", "acuracia", "kappa")

# Paleta de referência (skill de visualização): série de destaque, neutro de contexto e tintas
# de texto. Rampa sequencial azul de um só matiz para magnitude (matriz de confusão).
SERIES = "#257de0"
NEUTRAL = "#8a8a8a"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "azul", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)


def classification_table(y_true, y_pred, labels) -> pd.DataFrame:
    """Precisão, recall, F1 e suporte por fila, mais a linha macro."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0
    )
    table = pd.DataFrame(
        {"precisao": p, "recall": r, "f1": f, "suporte": s}, index=pd.Index(labels, name="fila")
    )
    table.loc["macro"] = [p.mean(), r.mean(), f.mean(), s.sum()]
    table["suporte"] = table["suporte"].astype(int)
    return table


def coverage_accuracy_curve(proba: np.ndarray, y_true, classes) -> pd.DataFrame:
    """Para cada limiar τ: fração roteada automaticamente (prob. máxima ≥ τ) e sua acurácia."""
    classes = np.asarray(classes)
    y_true = np.asarray(y_true)
    confidence = proba.max(axis=1)
    correct = classes[proba.argmax(axis=1)] == y_true
    rows = []
    for tau in np.unique(confidence):
        routed = confidence >= tau
        rows.append(
            {
                "tau": float(tau),
                "cobertura": routed.mean(),
                "acuracia": correct[routed].mean(),
                "roteados": int(routed.sum()),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(curve: pd.DataFrame, target_accuracy: float, min_routed: int = 10) -> dict:
    """Menor τ (maior cobertura) cujos tickets roteados atingem a acurácia alvo.

    `min_routed` evita escolher τ com base em meia dúzia de tickets. Se nenhum τ atinge a meta,
    tudo vai para triagem (τ = 1).
    """
    ok = curve[(curve["acuracia"] >= target_accuracy) & (curve["roteados"] >= min_routed)]
    if ok.empty:
        return {"tau": 1.0, "cobertura": 0.0, "acuracia": float("nan"), "roteados": 0}
    best = ok.sort_values(["cobertura", "tau"], ascending=[False, True]).iloc[0]
    return {key: (int(v) if key == "roteados" else float(v)) for key, v in best.items()}


# --- métricas no teste e bootstrap -------------------------------------------------------------


def metric_names(labels) -> list[str]:
    """Ordem das colunas de `label_metrics` e do bootstrap: resumo + F1 de cada fila."""
    return [*SUMMARY_METRICS, *(f"f1_{label}" for label in labels)]


def _encode(values, vocabulary: dict) -> np.ndarray:
    return np.array([vocabulary[v] for v in values], dtype=np.int64)


def _vocabulary(labels, *arrays) -> dict:
    """Códigos inteiros: as filas primeiro (0..k-1), depois outros valores (ex.: abstenção)."""
    vocabulary = {label: i for i, label in enumerate(labels)}
    for array in arrays:
        for value in array:
            vocabulary.setdefault(value, len(vocabulary))
    return vocabulary


def _metrics_from_codes(t: np.ndarray, p: np.ndarray, k: int, v: int) -> np.ndarray:
    """macro-F1 (só as k filas), acurácia, κ de Cohen e F1 por fila, pela matriz de confusão."""
    n = len(t)
    cm = np.bincount(t * v + p, minlength=v * v).reshape(v, v).astype(float)
    tp = np.diag(cm)[:k]
    denominator = cm[:k, :].sum(axis=1) + cm[:, :k].sum(axis=0)  # suporte + previstos
    f1 = np.divide(2 * tp, denominator, out=np.zeros(k), where=denominator > 0)
    observed = np.trace(cm) / n
    expected = float(cm.sum(axis=1) @ cm.sum(axis=0)) / n**2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else float("nan")
    return np.concatenate([[f1.mean(), observed, kappa], f1])


def label_metrics(y_true, y_pred, labels) -> dict[str, float]:
    """macro-F1, acurácia, κ de Cohen e F1 de cada fila.

    Predição fora de `labels` (ex.: abstenção das regras) conta como erro. Dá o mesmo resultado
    do scikit-learn (coberto por teste), mas é rápido o bastante para o bootstrap.
    """
    labels = list(labels)
    vocabulary = _vocabulary(labels, y_true, y_pred)
    values = _metrics_from_codes(
        _encode(y_true, vocabulary), _encode(y_pred, vocabulary), len(labels), len(vocabulary)
    )
    return dict(zip(metric_names(labels), values.tolist(), strict=True))


def group_bootstrap(
    y_true,
    predictions: dict[str, np.ndarray],
    groups,
    labels,
    *,
    n_samples: int,
    random_state: int,
) -> dict[str, pd.DataFrame]:
    """Métricas de cada modelo em `n_samples` reamostragens do conjunto avaliado.

    - Reamostra GRUPOS de quase-duplicatas com reposição: paráfrases do mesmo ticket não contam
      como evidências independentes.
    - Todos os modelos são medidos nas MESMAS reamostragens (pareado), o que permite um intervalo
      para a diferença entre dois modelos.
    """
    labels = list(labels)
    vocabulary = _vocabulary(labels, y_true, *predictions.values())
    k, v = len(labels), len(vocabulary)
    t = _encode(y_true, vocabulary)
    codes = {name: _encode(pred, vocabulary) for name, pred in predictions.items()}
    _, group_index = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(group_index == g) for g in range(group_index.max() + 1)]

    rng = np.random.default_rng(random_state)
    samples = {name: np.empty((n_samples, len(SUMMARY_METRICS) + k)) for name in predictions}
    for b in range(n_samples):
        drawn = rng.integers(0, len(members), size=len(members))
        idx = np.concatenate([members[g] for g in drawn])
        for name, p in codes.items():
            samples[name][b] = _metrics_from_codes(t[idx], p[idx], k, v)
    columns = metric_names(labels)
    return {name: pd.DataFrame(values, columns=columns) for name, values in samples.items()}


def percentile_interval(samples: pd.DataFrame | pd.Series, confidence: float):
    """Intervalo de percentis do bootstrap: (inferior, superior) para cada coluna."""
    alpha = (1 - confidence) / 2
    return samples.quantile(alpha), samples.quantile(1 - alpha)


# --- figuras -----------------------------------------------------------------------------------


def _style(ax: Axes) -> None:
    """Eixos e grade discretos; texto nas tintas de texto, nunca na cor da série."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)
    ax.title.set_color(TEXT)
    ax.set_axisbelow(True)


def plot_model_comparison(
    names,
    values,
    lows,
    highs,
    chosen: str,
    path: Path,
    *,
    xlabel: str,
    title: str = "Baselines × modelos (azul = modelo escolhido)",
) -> None:
    """Barras horizontais de macro-F1 com intervalo (inferior, superior); escolhido em destaque."""
    table = pd.DataFrame({"modelo": names, "valor": values, "inf": lows, "sup": highs})
    table = table.sort_values("valor")
    fig = Figure(figsize=(7, 0.6 * len(table) + 1.2))
    ax = fig.subplots()
    colors = [SERIES if name == chosen else NEUTRAL for name in table["modelo"]]
    y = np.arange(len(table))
    ax.barh(y, table["valor"], height=0.5, color=colors)
    ax.errorbar(
        table["valor"],
        y,
        xerr=[table["valor"] - table["inf"], table["sup"] - table["valor"]],
        fmt="none",
        ecolor=TEXT_SECONDARY,
        elinewidth=1,
        capsize=3,
    )
    for yi, (value, high) in enumerate(zip(table["valor"], table["sup"], strict=True)):
        ax.text(high + 0.02, yi, f"{value:.2f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, table["modelo"], color=TEXT)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_coverage_curve(
    curve: pd.DataFrame,
    choice: dict,
    target: float,
    path: Path,
    title: str = "Cobertura × acurácia (previsões out-of-fold do dev)",
    label_offset: tuple[int, int] = (-190, -70),
) -> None:
    """Acurácia dos tickets roteados × fração roteada; o τ escolhido marcado."""
    curve = curve.sort_values("cobertura")
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.plot(curve["cobertura"], curve["acuracia"], color=SERIES, linewidth=2)
    ax.axhline(target, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(0.01, target + 0.01, f"meta {target:.0%}", color=TEXT_SECONDARY, fontsize=9)
    if choice["roteados"]:
        ax.scatter(
            [choice["cobertura"]],
            [choice["acuracia"]],
            s=60,
            color=SERIES,
            edgecolor="white",
            linewidth=2,
            zorder=3,
        )
        ax.annotate(
            f"τ = {choice['tau']:.2f}\n{choice['cobertura']:.0%} roteados, "
            f"{choice['acuracia']:.0%} de acerto",
            (choice["cobertura"], choice["acuracia"]),
            xytext=label_offset,  # em pontos; escolhido para cair na área vazia sob a curva
            textcoords="offset points",
            fontsize=9,
            color=TEXT,
            arrowprops={"arrowstyle": "-", "color": TEXT_SECONDARY, "linewidth": 0.8},
        )
    ax.set_xlim(0, 1.02)
    ax.set_ylim(max(0, curve["acuracia"].min() - 0.05), 1.02)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))  # ticks exatos: nada de 97,5% → "98%"
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("tickets roteados automaticamente (o resto vai para triagem)")
    ax.set_ylabel("acurácia dos roteados")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_confusion(y_true, y_pred, labels, path: Path, title: str) -> None:
    """Matriz de confusão com contagens; cor = fração da linha (recall de cada fila)."""
    labels = list(labels)
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    fig = Figure(figsize=(7, 6))
    ax = fig.subplots()
    ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if counts[i, j]:
                ink = "white" if share[i, j] > 0.55 else TEXT
                ax.text(j, i, counts[i, j], ha="center", va="center", fontsize=10, color=ink)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("fila prevista")
    ax.set_ylabel("fila rotulada")
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
