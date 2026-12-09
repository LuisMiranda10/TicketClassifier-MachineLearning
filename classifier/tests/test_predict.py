import joblib
import pandas as pd
import pytest

from classifier.predict import ModelMismatchError, TicketClassifier, predictions_table
from classifier.preprocessing import TextCleaner

FATURA = "Recebi uma cobrança duplicada na fatura do cartão e quero o estorno do valor."
SUPORTE = (
    "Prezado <name>, sentimos muito pelo transtorno. Nossa equipe já está verificando o caso."
    "<br><br>Atenciosamente,<br>Equipe de Suporte"
)


@pytest.fixture(scope="module")
def classifier(tiny_model_path):
    return TicketClassifier.load(tiny_model_path)


def test_ticket_claro_vai_direto_para_a_fila(classifier):
    p = classifier.predict_one("Cobrança duplicada", FATURA)
    assert p.fila == "faturamento"
    assert p.rota == "fila" and p.motivos_triagem == []
    assert p.probabilidade >= classifier.tau
    assert [t["fila"] for t in p.top_3][0] == "faturamento" and len(p.top_3) == 3


def test_termos_relevantes_vem_do_texto_e_apoiam_a_fila(classifier):
    p = classifier.predict_one("Cobrança duplicada", FATURA)
    assert p.termos_relevantes
    assert any(term in "cobranca duplicada fatura cartao estorno" for term in p.termos_relevantes)


def test_baixa_confianca_vai_para_triagem(tiny_model_path):
    classifier = TicketClassifier.load(tiny_model_path)
    classifier.tau = 0.999
    p = classifier.predict_one("", FATURA)
    assert p.rota == "triagem" and "baixa_confianca" in p.motivos_triagem
    assert p.fila == "faturamento"  # a sugestão continua disponível para a triagem


def test_resposta_do_suporte_vai_para_triagem(classifier):
    p = classifier.predict_one("Re: seu chamado", SUPORTE)
    assert "resposta_do_suporte" in p.motivos_triagem and p.rota == "triagem"


def test_texto_curto_vai_para_triagem(classifier):
    p = classifier.predict_one("", "Ajuda, por favor.")
    assert "texto_insuficiente" in p.motivos_triagem


def test_prioridade_e_urgencia_declarada(classifier):
    p = classifier.predict_one("URGENTE", "O servidor está fora do ar e todos os usuários pararam.")
    assert p.prioridade == "alta" and p.urgencia_declarada
    assert any(m.startswith("servico_indisponivel") for m in p.motivos_prioridade)
    p = classifier.predict_one("URGENTE", "Gostaria de saber o preço da impressora nova, obrigado.")
    assert p.prioridade == "baixa" and p.urgencia_declarada


def test_lote_preserva_ordem_e_aceita_assunto_vazio(classifier):
    df = pd.DataFrame(
        {
            "ticket_id": [7, 8],
            "subject": [None, "Servidor"],
            "body": ["Minha impressora não imprime e atola papel sempre.", "AWS fora do ar."],
        }
    )
    predictions = classifier.predict_frame(df)
    assert [p.fila for p in predictions] == ["hardware", "infra_cloud"]
    table = predictions_table(df, predictions)
    assert table["ticket_id"].tolist() == [7, 8]
    assert {"fila", "rota", "prioridade", "motivos_triagem"} <= set(table.columns)


def test_lote_e_limpo_e_vetorizado_uma_vez_so(classifier, tiny_corpus, monkeypatch):
    X, _ = tiny_corpus
    calls = []
    transform = TextCleaner.transform

    def counting(self, df):
        calls.append(len(df))
        return transform(self, df)

    monkeypatch.setattr(TextCleaner, "transform", counting)
    predictions = classifier.predict_frame(X)
    assert calls == [len(X)]  # probabilidades e termos relevantes saem da mesma matriz
    expected = classifier.pipeline.predict_proba(X).max(axis=1)
    assert [p.probabilidade for p in predictions] == pytest.approx(expected, abs=1e-4)


def test_modelo_inexistente_falha_com_dica(tmp_path):
    with pytest.raises(FileNotFoundError, match="make train"):
        TicketClassifier.load(tmp_path / "nao_existe.joblib")


def test_taxonomia_diferente_da_do_treino_falha(tmp_path, tiny_model_path):
    artifact = joblib.load(tiny_model_path)
    artifact["taxonomia"]["hash"] = "outro"
    path = tmp_path / "m.joblib"
    joblib.dump(artifact, path)
    with pytest.raises(ModelMismatchError, match="make train"):
        TicketClassifier.load(path)


def test_model_id_identifica_o_arquivo(classifier):
    assert len(classifier.model_id) == 12
