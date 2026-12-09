import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from classifier.config import load_taxonomy
from classifier.dataset import DEV, LABEL_COLUMNS, TEST, DataValidationError
from classifier.evaluate import group_bootstrap, label_metrics, percentile_interval
from classifier.holdout import (
    HoldoutReuseError,
    check_artifact,
    check_reuse,
    compare_models,
    load_holdout_data,
    point_at_threshold,
)
from classifier.predict import ModelMismatchError
from classifier.train import TrainingData

LABELS = ["a", "b", "c"]


# --- métricas e bootstrap ----------------------------------------------------------------------


def test_metricas_iguais_ao_scikit_learn_inclusive_com_abstencao():
    rng = np.random.default_rng(0)
    y = rng.choice(LABELS, size=200)
    pred = rng.choice([*LABELS, "(abstencao)"], size=200)
    got = label_metrics(y, pred, LABELS)
    assert got["f1_macro"] == pytest.approx(
        f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)
    )
    assert got["acuracia"] == pytest.approx(accuracy_score(y, pred))
    assert got["kappa"] == pytest.approx(cohen_kappa_score(y, pred))
    per_class = f1_score(y, pred, labels=LABELS, average=None, zero_division=0)
    assert [got[f"f1_{c}"] for c in LABELS] == pytest.approx(per_class)


def test_fila_sem_suporte_nem_previsao_tem_f1_zero():
    got = label_metrics(["a", "a", "b"], ["a", "a", "b"], LABELS)
    assert got["f1_c"] == 0
    assert got["f1_macro"] == pytest.approx(2 / 3)


def test_bootstrap_e_deterministico_e_pareado():
    rng = np.random.default_rng(1)
    y = rng.choice(LABELS, size=60)
    noisy = np.where(rng.random(60) < 0.3, "a", y)
    groups = np.arange(60) // 2  # pares de quase-duplicatas
    preds = {"perfeito": y.copy(), "ruidoso": noisy, "copia": noisy.copy()}
    first, second = (
        group_bootstrap(y, preds, groups, LABELS, n_samples=200, random_state=7) for _ in range(2)
    )
    pd.testing.assert_frame_equal(first["ruidoso"], second["ruidoso"])
    assert (first["perfeito"]["f1_macro"] == 1).all()
    # mesmas reamostragens para todos os modelos: dois modelos iguais não diferem nunca
    assert (first["ruidoso"]["f1_macro"] == first["copia"]["f1_macro"]).all()
    low, high = percentile_interval(first["ruidoso"], 0.95)
    point = label_metrics(y, noisy, LABELS)["f1_macro"]
    assert low["f1_macro"] <= point <= high["f1_macro"]


def test_comparacao_traz_diferenca_pareada_para_a_referencia():
    rng = np.random.default_rng(2)
    y = rng.choice(LABELS, size=80)
    preds = {"regras": np.where(rng.random(80) < 0.4, "b", y), "modelo": y.copy()}
    table, _ = compare_models(
        y,
        preds,
        np.arange(80),
        LABELS,
        reference="regras",
        n_samples=300,
        confidence=0.95,
        random_state=0,
    )
    table = table.set_index("modelo")
    assert np.isnan(table.loc["regras", "dif_f1_macro"])
    diff = table.loc["modelo"]
    assert diff["dif_f1_macro"] == pytest.approx(1 - table.loc["regras", "f1_macro"])
    assert 0 < diff["dif_f1_macro_inf"] <= diff["dif_f1_macro"] <= diff["dif_f1_macro_sup"]


def test_ponto_no_tau_usa_so_a_probabilidade():
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.55, 0.45]])
    got = point_at_threshold(proba, ["a", "a", "a"], ["a", "b"], tau=0.5)
    assert got["roteados"] == 3
    assert got["acuracia"] == pytest.approx(2 / 3)


# --- dados do teste e trava de reuso -----------------------------------------------------------


@pytest.fixture
def holdout_files(tmp_path):
    tickets = pd.DataFrame(
        {
            "ticket_id": [1, 2, 3, 4, 5],
            "subject": ["Fatura", "Impressora", "", "Fatura 2", "Treino"],
            "body": ["cobrança errada", "não imprime", "Recebemos seu pedido.", "x", "y"],
        }
    )
    splits = pd.DataFrame(
        {
            "ticket_id": [1, 2, 3, 4, 5],
            "split": [TEST, TEST, TEST, TEST, DEV],
            "dup_group": [0, 1, 2, 0, 3],
        }
    )
    labels = pd.DataFrame(
        {
            "ticket_id": [1, 2, 3, 4],
            "label": ["faturamento", "hardware", "fora_escopo", "faturamento"],
            "doubt": [False, True, False, False],
            "note": ["", "talvez troca", "", ""],
            "batch": "T",
            "taxonomy_version": "1.1",
        }
    )[list(LABEL_COLUMNS)]
    path = tmp_path / "test_labels.csv"
    labels.to_csv(path, index=False)
    return path, tickets, splits


def test_teste_separa_fora_de_escopo_e_guarda_duvidas(holdout_files):
    path, tickets, splits = holdout_files
    data = load_holdout_data(path, taxonomy=load_taxonomy(), splits=splits, tickets=tickets)
    assert list(data.ticket_ids) == [1, 2, 4]
    assert list(data.groups) == [0, 1, 0]
    assert list(data.doubt) == [False, True, False]
    assert list(data.out_of_scope["ticket_id"]) == [3]


def test_teste_incompleto_nao_e_avaliado(holdout_files):
    path, tickets, splits = holdout_files
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="sem rótulo"):
        load_holdout_data(path, taxonomy=load_taxonomy(), splits=splits, tickets=tickets)


def test_trava_impede_avaliar_outro_modelo_no_mesmo_teste(tmp_path):
    summary = tmp_path / "test_metrics.json"
    check_reuse(summary, "m1", "r1", force=False)  # primeira avaliação
    summary.write_text(json.dumps({"modelo_id": "m1", "rotulos_id": "r1"}))
    check_reuse(summary, "m1", "r1", force=False)  # reproduzir o mesmo resultado é permitido
    with pytest.raises(HoldoutReuseError, match="já avaliou"):
        check_reuse(summary, "m2", "r1", force=False)
    with pytest.raises(HoldoutReuseError):
        check_reuse(summary, "m1", "r2", force=False)  # rótulos revistos depois do resultado
    check_reuse(summary, "m2", "r1", force=True)


# --- metadados do artefato congelado (no lugar de refazer a busca do dev) ----------------------


@pytest.fixture
def frozen(tiny_model_path, tiny_corpus):
    X, y = tiny_corpus
    dev = TrainingData(X=X, y=y.copy(), groups=np.arange(len(y)), ticket_ids=np.arange(len(y)))
    return joblib.load(tiny_model_path), dev


def test_artefato_coerente_com_o_dev_e_aceito(frozen):
    check_artifact(*frozen)


def test_metadados_que_nao_descrevem_o_pipeline_pedem_novo_treino(frozen):
    artifact, dev = frozen
    artifact["hiperparametros"] = {"C": 10.0, "char_ngrams": True}
    with pytest.raises(ModelMismatchError, match="hiperparâmetros.*make train"):
        check_artifact(artifact, dev)


def test_dev_rotulado_depois_do_treino_pede_novo_treino(frozen):
    artifact, dev = frozen
    dev.y[0] = "hardware"  # um rótulo revisto muda a contagem por fila
    with pytest.raises(ModelMismatchError, match="dev rotulado mudou"):
        check_artifact(artifact, dev)
