import json

import numpy as np
import pandas as pd
import pytest

from classifier.config import load_params, load_taxonomy
from classifier.dataset import DEV, TEST, LeakageError
from classifier.evaluate import (
    choose_threshold,
    classification_table,
    coverage_accuracy_curve,
    plot_confusion,
    plot_coverage_curve,
    plot_model_comparison,
)
from classifier.model import (
    build_pipeline,
    describe_params,
    describe_pipeline,
    param_grid,
    top_terms,
)
from classifier.train import (
    TrainingData,
    cv_splits,
    load_training_data,
    run_training,
    save_artifacts,
)

STOPWORDS = ["de", "o", "a", "meu", "minha", "com", "na", "no"]

# Três filas com vocabulário próprio; 12 tickets cada.
TEMPLATES = {
    "faturamento": ("Cobrança {}", "Recebi uma cobrança duplicada na fatura {} do cartão."),
    "hardware": ("Impressora {}", "Minha impressora {} não imprime e atola papel."),
    "infra_cloud": ("Servidor {}", "O servidor {} da AWS está fora do ar com interrupção."),
}


@pytest.fixture(scope="module")
def corpus():
    rows = []
    for label, (subject, body) in TEMPLATES.items():
        for i in range(12):
            rows.append({"subject": subject.format(i), "body": body.format(i), "label": label})
    df = pd.DataFrame(rows)
    return df[["subject", "body"]], df["label"].to_numpy(dtype=object)


@pytest.mark.parametrize("kind", ["logreg", "svc"])
@pytest.mark.parametrize("char_ngrams", [False, True])
def test_pipeline_treina_e_preve_probabilidades(corpus, kind, char_ngrams):
    X, y = corpus
    pipe = build_pipeline(kind, stopwords=STOPWORDS, word_min_df=1, char_ngrams=char_ngrams)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(y), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert (pipe.predict(X) == y).mean() == 1


def test_pipeline_aceita_ticket_novo_sem_assunto(corpus):
    X, y = corpus
    pipe = build_pipeline("logreg", stopwords=STOPWORDS, word_min_df=1).fit(X, y)
    new = pd.DataFrame({"subject": [""], "body": ["Cobrança em dobro na minha fatura"]})
    assert pipe.predict(new)[0] == "faturamento"


def test_grid_cobre_c_e_ngramas_de_caracteres():
    grid = param_grid("svc", [0.1, 1], [False, True], (3, 5), 2)
    assert grid["clf__estimator__C"] == [0.1, 1]
    assert grid["features__char"][0] == "drop"
    assert describe_params({"clf__C": 1, "features__char": "drop"}) == {
        "C": 1,
        "char_ngrams": False,
    }


@pytest.mark.parametrize("kind", ["logreg", "svc"])
def test_pipeline_se_descreve_como_nos_metadados(kind):
    pipe = build_pipeline(kind, stopwords=STOPWORDS, char_ngrams=True, C=10.0)
    assert describe_pipeline(pipe) == {"tipo": kind, "C": 10.0, "char_ngrams": True}


def test_modelo_desconhecido_falha():
    with pytest.raises(ValueError, match="desconhecido"):
        build_pipeline("arvore", stopwords=STOPWORDS)


@pytest.mark.parametrize("kind", ["logreg", "svc"])
def test_termos_por_fila_sao_palavras_da_fila(corpus, kind):
    X, y = corpus
    pipe = build_pipeline(kind, stopwords=STOPWORDS, word_min_df=1, char_ngrams=True).fit(X, y)
    terms = top_terms(pipe, n=3).set_index("fila")["termos"]
    assert "impressora" in terms["hardware"]
    assert "servidor" in terms["infra_cloud"]


# --- métricas e limiar --------------------------------------------------------------------


def test_tabela_por_fila_tem_linha_macro():
    table = classification_table(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
    assert list(table.index) == ["a", "b", "macro"]
    assert table.loc["macro", "suporte"] == 3


def test_curva_e_escolha_do_limiar():
    classes = ["a", "b"]
    # confianças 0,9..0,5; só o ticket de confiança 0,5 está errado
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.4, 0.6], [0.5, 0.5]])
    y = np.array(["a", "a", "b", "b", "b"])
    curve = coverage_accuracy_curve(proba, y, classes)
    assert curve.set_index("tau").loc[0.5, "cobertura"] == 1.0
    assert curve.set_index("tau").loc[0.5, "acuracia"] == 0.8
    choice = choose_threshold(curve, target_accuracy=0.95, min_routed=1)
    assert choice["tau"] == 0.6 and choice["cobertura"] == 0.8 and choice["acuracia"] == 1.0


def test_limiar_sem_meta_atingivel_manda_tudo_para_triagem():
    curve = pd.DataFrame({"tau": [0.5], "cobertura": [1.0], "acuracia": [0.5], "roteados": [20]})
    assert choose_threshold(curve, 0.9)["tau"] == 1.0


def test_limiar_ignora_cobertura_com_poucos_tickets():
    curve = pd.DataFrame(
        {"tau": [0.5, 0.9], "cobertura": [1.0, 0.1], "acuracia": [0.6, 1.0], "roteados": [50, 5]}
    )
    assert choose_threshold(curve, 0.9, min_routed=10)["tau"] == 1.0


def test_figuras_sao_gravadas(tmp_path):
    plot_model_comparison(
        ["A", "B"], [0.5, 0.8], [0.4, 0.7], [0.6, 0.9], "B", tmp_path / "c.png", xlabel="macro-F1"
    )
    curve = pd.DataFrame(
        {"tau": [0.4, 0.8], "cobertura": [1.0, 0.5], "acuracia": [0.8, 0.95], "roteados": [20, 10]}
    )
    plot_coverage_curve(curve, curve.iloc[1].to_dict(), 0.9, tmp_path / "t.png")
    plot_confusion(["a", "b"], ["a", "a"], ["a", "b"], tmp_path / "m.png", "teste")
    assert all((tmp_path / n).stat().st_size > 0 for n in ("c.png", "t.png", "m.png"))


# --- dados de treino e validação cruzada --------------------------------------------------


def test_dobras_respeitam_grupos_e_repeticoes():
    y = np.array(["a", "b"] * 20)
    groups = np.repeat(np.arange(20), 2)  # pares de quase-duplicatas
    splits = cv_splits(y, groups, n_splits=4, repeats=2, random_state=0)
    assert len(splits) == 8
    for train, test in splits:
        assert not set(groups[train]) & set(groups[test])


@pytest.fixture
def labeled_files(tmp_path):
    tickets = pd.DataFrame(
        {
            "ticket_id": [1, 2, 3, 4],
            "subject": ["Fatura", "Impressora", "", "Servidor"],
            "body": ["Cobrança dupla.", "Não imprime.", "Olá.", "Fora do ar."],
        }
    )
    splits = pd.DataFrame(
        {"ticket_id": [1, 2, 3, 4], "split": [DEV, DEV, DEV, TEST], "dup_group": [0, 1, 2, 3]}
    )
    labels = pd.DataFrame(
        {
            "ticket_id": [1, 2, 3],
            "label": ["faturamento", "hardware", "fora_escopo"],
            "doubt": False,
            "note": "",
            "batch": ["A", "B1", "A"],
            "taxonomy_version": "1.1",
        }
    )
    path = tmp_path / "labels.csv"
    labels.to_csv(path, index=False)
    return path, tickets, splits, labels


def test_dados_de_treino_excluem_fora_de_escopo(labeled_files):
    path, tickets, splits, _ = labeled_files
    data = load_training_data(path, splits=splits, tickets=tickets)
    assert data.ticket_ids.tolist() == [1, 2]
    assert data.classes == ["faturamento", "hardware"]


def test_dados_de_treino_filtram_lotes(labeled_files):
    path, tickets, splits, _ = labeled_files
    data = load_training_data(path, batches=["A"], splits=splits, tickets=tickets)
    assert data.ticket_ids.tolist() == [1]


def test_treino_falha_com_ticket_do_teste(labeled_files):
    path, tickets, splits, labels = labeled_files
    leaked = pd.concat([labels, labels.iloc[[0]].assign(ticket_id=4)])
    leaked.to_csv(path, index=False)
    with pytest.raises(LeakageError):
        load_training_data(path, splits=splits, tickets=tickets)


# --- fluxo completo num mini-dataset ------------------------------------------------------


def test_treino_completo_grava_modelo_e_relatorios(corpus, tmp_path):
    import joblib

    X, y = corpus
    data = TrainingData(X=X, y=y, groups=np.arange(len(y)), ticket_ids=np.arange(len(y)))
    params = load_params()
    small = {
        **params,
        "model": {
            **params["model"],
            "cv_folds": 3,
            "cv_repeats": 1,
            "word_min_df": 1,
            "grid": {"C": [1.0], "char_ngrams": [False]},
        },
    }
    taxonomy = load_taxonomy()
    result = run_training(data, params=small, taxonomy=taxonomy)
    assert set(result.comparison["tipo"]) == {"dummy", "regras", "logreg", "svc"}
    summary = save_artifacts(
        result,
        params=small,
        taxonomy=taxonomy,
        batches=None,
        model_path=tmp_path / "m.joblib",
        reports_dir=tmp_path,
        figures_dir=tmp_path / "fig",
    )
    assert summary["out_of_fold"]["f1_macro"] == 1.0
    # cada tipo de modelo leva a sua configuração: a avaliação no teste não refaz a busca
    configs = {row["tipo"]: row.get("hiperparametros") for row in summary["comparacao"]}
    assert configs == {
        "dummy": None,
        "regras": None,
        "logreg": {"C": 1.0, "char_ngrams": False},
        "svc": {"C": 1.0, "char_ngrams": False},
    }
    artifact = joblib.load(tmp_path / "m.joblib")
    assert artifact["classes"] == data.classes
    assert 0 < artifact["tau"] <= 1
    assert artifact["taxonomia"]["versao"] == str(taxonomy["version"])
    word = artifact["pipeline"].named_steps["features"].named_transformers_["word"]
    assert not hasattr(word, "_stop_words_id")  # endereço de memória: tornaria o arquivo instável
    new = pd.DataFrame({"subject": [""], "body": ["A impressora atola papel"]})
    assert artifact["pipeline"].predict(new)[0] == "hardware"
    report = json.loads((tmp_path / "dev_metrics.json").read_text(encoding="utf-8"))
    assert report["out_of_fold"]["por_fila"]["macro"]["f1"] == 1.0
    assert len(report["grid"]) == 2  # 1 configuração × 2 tipos de modelo
    assert set(report["termos_por_fila"]) == set(data.classes)
    assert sorted(p.name for p in (tmp_path / "fig").iterdir()) == [
        "modelo_cobertura_dev.png",
        "modelo_comparacao_dev.png",
        "modelo_confusao_dev.png",
    ]
