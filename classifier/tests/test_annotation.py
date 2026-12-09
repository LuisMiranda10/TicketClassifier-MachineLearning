import io

import pandas as pd
import pytest

from classifier.annotation import (
    AnnotationSession,
    Answer,
    ReviewSession,
    format_codebook,
    label_options,
    parse_answer,
    read_reviews,
    sample_stage_a,
)
from classifier.config import load_taxonomy
from classifier.dataset import (
    DEV,
    TEST,
    DataValidationError,
    LeakageError,
    load_labels,
    read_labels,
    validate_labels,
)


@pytest.fixture(scope="module")
def taxonomy():
    return load_taxonomy()


@pytest.fixture(scope="module")
def options(taxonomy):
    return label_options(taxonomy)


# --- amostragem da etapa A ------------------------------------------------------------------


@pytest.fixture
def dev_pool():
    # 60 tickets em 3 clusters (30/20/10); os tickets 0 e 1 são quase-duplicatas (grupo 0).
    ids = list(range(60))
    dev = pd.DataFrame({"ticket_id": ids, "dup_group": [0, 0] + list(range(2, 60))})
    clusters = pd.DataFrame({"ticket_id": ids, "cluster": [0] * 30 + [1] * 20 + [2] * 10})
    return dev, clusters


def test_amostra_estratificada_e_proporcional(dev_pool):
    dev, clusters = dev_pool
    sample = sample_stage_a(dev, clusters, n=30, random_state=0)
    assert len(sample) == 30
    counts = sample["cluster"].value_counts().to_dict()
    assert counts == {0: 15, 1: 10, 2: 5}


def test_amostra_tem_um_ticket_por_quase_duplicata(dev_pool):
    dev, clusters = dev_pool
    for seed in range(10):
        sample = sample_stage_a(dev, clusters, n=50, random_state=seed)
        groups = dev.set_index("ticket_id").loc[sample["ticket_id"], "dup_group"]
        assert groups.is_unique


def test_amostra_maior_que_o_numero_de_grupos_falha(dev_pool):
    dev, clusters = dev_pool
    with pytest.raises(ValueError, match="grupos"):
        sample_stage_a(dev, clusters, n=59, random_state=0)


def test_amostra_deterministica_e_ordenada(dev_pool):
    dev, clusters = dev_pool
    a = sample_stage_a(dev, clusters, n=20, random_state=7)
    b = sample_stage_a(dev, clusters, n=20, random_state=7)
    pd.testing.assert_frame_equal(a, b)
    assert a["order"].tolist() == list(range(1, 21))


def test_amostra_exige_cluster_para_todo_ticket(dev_pool):
    dev, clusters = dev_pool
    with pytest.raises(ValueError, match="sem cluster"):
        sample_stage_a(dev, clusters.iloc[:-1], n=10, random_state=0)


# --- respostas e codebook -------------------------------------------------------------------


def test_opcoes_sao_filas_mais_fora_de_escopo(options, taxonomy):
    assert options["1"] == taxonomy["queues"][0]["id"]
    assert options["0"] == "fora_escopo"
    assert len(options) == len(taxonomy["queues"]) + 1


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("3", Answer("hardware", False, "")),
        (" 5? ", Answer("pedidos_logistica", True, "")),
        (
            "5? pede troca e descreve defeito",
            Answer("pedidos_logistica", True, "pede troca e descreve defeito"),
        ),
        ("0 resposta do suporte", Answer("fora_escopo", False, "resposta do suporte")),
        ("Q", "q"),
        ("u", "u"),
    ],
)
def test_parse_answer(options, raw, expected):
    assert parse_answer(raw, options) == expected


@pytest.mark.parametrize("raw", ["", "9", "abc", "?"])
def test_parse_answer_invalida(options, raw):
    with pytest.raises(ValueError):
        parse_answer(raw, options)


def test_codebook_lista_todas_as_opcoes(taxonomy, options):
    text = format_codebook(taxonomy, options)
    for key, label in options.items():
        assert f"[{key}] {label}" in text
    assert "desempate:" in text


# --- sessão de anotação ---------------------------------------------------------------------


@pytest.fixture
def tickets():
    return pd.DataFrame(
        {
            "ticket_id": [11, 22, 33],
            "subject": ["Fatura", "", "Impressora"],
            "body": ["Cobrança em dobro.", "Olá<br>tudo bem?", "Não imprime."],
        }
    )


def run_session(tickets, path, taxonomy, answers):
    feed = iter(answers)

    def fake_input(_prompt):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    out = io.StringIO()
    session = AnnotationSession(
        tickets, path, batch="A", taxonomy=taxonomy, input_fn=fake_input, out=out, width=80
    )
    return session, session.run(), out.getvalue()


def test_sessao_salva_cada_resposta(tmp_path, tickets, taxonomy):
    path = tmp_path / "labels.csv"
    _, n, _ = run_session(tickets, path, taxonomy, ["4", "0? parece teste", "3"])
    labels = read_labels(path)
    assert n == 3
    assert labels["label"].tolist() == ["faturamento", "fora_escopo", "hardware"]
    assert labels["doubt"].tolist() == [False, True, False]
    assert labels["note"].tolist() == ["", "parece teste", ""]
    assert set(labels["batch"]) == {"A"}
    assert set(labels["taxonomy_version"].astype(str)) == {str(taxonomy["version"])}


def test_sessao_mostra_texto_limpo_e_nao_mostra_previsoes(tmp_path, tickets, taxonomy):
    _, _, out = run_session(tickets, tmp_path / "l.csv", taxonomy, ["q"])
    assert "ASSUNTO: Fatura" in out and "Cobrança em dobro." in out
    for hint in ("cluster", "regra", "score", "previs"):
        assert hint not in out.lower()


def test_sessao_pular_desfazer_e_retomar(tmp_path, tickets, taxonomy):
    path = tmp_path / "labels.csv"
    # pula 11, rotula 22, desfaz (volta ao 22), rotula 22 de novo, sai antes do 33
    session, n, _ = run_session(tickets, path, taxonomy, ["s", "1", "u", "2", "q"])
    assert n == 1
    assert read_labels(path)[["ticket_id", "label"]].values.tolist() == [[22, "software_acessos"]]
    assert session.pending() == [11, 33]

    # nova sessão retoma só os pendentes
    _, n, _ = run_session(tickets, path, taxonomy, ["4", "3"])
    assert n == 2
    assert sorted(read_labels(path)["ticket_id"]) == [11, 22, 33]


def test_sessao_ignora_resposta_invalida_e_mostra_codebook(tmp_path, tickets, taxonomy):
    path = tmp_path / "labels.csv"
    _, n, out = run_session(tickets, path, taxonomy, ["x", "c", "4"])
    assert n == 1
    assert "opção inválida" in out and "CODEBOOK" in out
    assert read_labels(path)["ticket_id"].tolist() == [11]


def test_desfazer_sem_historico_nao_quebra(tmp_path, tickets, taxonomy):
    _, n, out = run_session(tickets, tmp_path / "l.csv", taxonomy, ["u", "q"])
    assert n == 0 and "nada para desfazer" in out


# --- revisão --------------------------------------------------------------------------------


def scripted(answers):
    feed = iter(answers)

    def fake_input(_prompt):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    return fake_input


def run_review(tickets, labels_path, review_path, taxonomy, answers):
    out = io.StringIO()
    session = ReviewSession(
        tickets,
        labels_path,
        review_path,
        batch="A",
        taxonomy=taxonomy,
        input_fn=scripted(answers),
        out=out,
        width=80,
    )
    return session, session.run(), out.getvalue()


@pytest.fixture
def labeled(tmp_path, tickets, taxonomy):
    """Três tickets já rotulados numa versão anterior da taxonomia."""
    path = tmp_path / "labels.csv"
    old = {**taxonomy, "version": "0.9"}
    run_session(tickets, path, old, ["4", "0 parece vazio", "3"])
    return path


def test_revisao_enter_mantem_e_tecla_troca(labeled, tmp_path, tickets, taxonomy):
    review_path = tmp_path / "review.csv"
    _, n, out = run_review(tickets, labeled, review_path, taxonomy, ["", "2", ""])
    assert n == 3
    assert "RÓTULO ATUAL: faturamento" in out
    labels = read_labels(labeled)
    assert labels["label"].tolist() == ["faturamento", "software_acessos", "hardware"]
    assert set(labels["taxonomy_version"].astype(str)) == {str(taxonomy["version"])}
    assert labels["note"].tolist() == ["", "", ""]  # a nota antiga sai junto com o rótulo antigo
    reviews = read_reviews(review_path)
    assert reviews["changed"].tolist() == [False, True, False]
    assert reviews.loc[1, ["label_before", "label_after"]].tolist() == [
        "fora_escopo",
        "software_acessos",
    ]


def test_revisao_desfazer_restaura_o_rotulo_anterior(labeled, tmp_path, tickets, taxonomy):
    review_path = tmp_path / "review.csv"
    before = read_labels(labeled)
    session, n, _ = run_review(tickets, labeled, review_path, taxonomy, ["", "2", "u", "q"])
    assert n == 1
    pd.testing.assert_frame_equal(read_labels(labeled).iloc[1:], before.iloc[1:])
    assert read_reviews(review_path)["ticket_id"].tolist() == [11]
    assert session.pending() == [22, 33]


def test_revisao_retoma_so_os_pendentes(labeled, tmp_path, tickets, taxonomy):
    review_path = tmp_path / "review.csv"
    run_review(tickets, labeled, review_path, taxonomy, ["", "q"])
    session, n, _ = run_review(tickets, labeled, review_path, taxonomy, ["", ""])
    assert n == 2 and session.pending() == []
    assert sorted(read_reviews(review_path)["ticket_id"]) == [11, 22, 33]


def test_revisao_ignora_tickets_ainda_nao_rotulados(tmp_path, tickets, taxonomy):
    path = tmp_path / "labels.csv"
    run_session(tickets, path, taxonomy, ["4", "q"])
    session, n, _ = run_review(tickets, path, tmp_path / "r.csv", taxonomy, [""])
    assert n == 1 and session.pending() == []


# --- contrato dos rótulos -------------------------------------------------------------------


@pytest.fixture
def splits():
    return pd.DataFrame(
        {"ticket_id": [11, 22, 33, 99], "split": [DEV, DEV, DEV, TEST], "dup_group": [0, 1, 2, 3]}
    )


def make_labels(ids, labels):
    return pd.DataFrame(
        {
            "ticket_id": ids,
            "label": labels,
            "doubt": [False] * len(ids),
            "note": [""] * len(ids),
            "batch": ["A"] * len(ids),
            "taxonomy_version": ["1.0"] * len(ids),
        }
    )


def test_rotulos_validos(splits, options):
    validate_labels(
        make_labels([11, 22], ["hardware", "fora_escopo"]),
        allowed=options.values(),
        splits=splits,
        split=DEV,
    )


@pytest.mark.parametrize(
    "ids, labels, error",
    [
        ([11, 11], ["hardware", "hardware"], DataValidationError),
        ([11], ["nao_existe"], DataValidationError),
        ([11, 99], ["hardware", "hardware"], LeakageError),
    ],
)
def test_rotulos_invalidos(splits, options, ids, labels, error):
    with pytest.raises(error):
        validate_labels(
            make_labels(ids, labels), allowed=options.values(), splits=splits, split=DEV
        )


def test_rotulos_do_teste_so_com_tickets_do_teste(splits, options):
    with pytest.raises(DataValidationError, match="fora do test"):
        validate_labels(
            make_labels([11], ["hardware"]), allowed=options.values(), splits=splits, split=TEST
        )


def test_load_labels_ida_e_volta(tmp_path, splits, options):
    path = tmp_path / "labels.csv"
    make_labels([11, 22], ["hardware", "comercial"]).to_csv(path, index=False)
    labels = load_labels(path, allowed=options.values(), splits=splits, split=DEV)
    assert labels["ticket_id"].tolist() == [11, 22]
    assert labels["note"].tolist() == ["", ""]
    with pytest.raises(FileNotFoundError, match="make annotate"):
        load_labels(tmp_path / "nao.csv", allowed=options.values(), splits=splits, split=DEV)
