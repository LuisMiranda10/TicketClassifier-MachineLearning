import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from classifier.preprocessing import (
    TextCleaner,
    build_text,
    clean_text,
    fold_text,
    is_support_reply,
)


class TestCleanText:
    def test_html_breaks_become_line_breaks(self):
        assert clean_text("Olá,<br><br>Minha impressora parou.<br/>Obrigado") == (
            "Olá,\n\nMinha impressora parou.\nObrigado"
        )

    def test_placeholders_become_canonical_tokens(self):
        text = clean_text("Conta <acc_num>, cliente <nome>, pedido <order_number>")
        assert text == "Conta ph_account, cliente ph_name, pedido ph_order"

    def test_unknown_placeholder_is_kept_as_generic_token(self):
        assert clean_text("Ver <campo_novo>") == "Ver ph_other"

    def test_html_entities_are_unescaped(self):
        assert clean_text("Preço &gt; R$ 10 &amp; frete") == "Preço > R$ 10 & frete"

    def test_whitespace_is_normalized(self):
        assert clean_text("  Caro   time,\n\n\n   texto\t aqui  ") == "Caro time,\n\ntexto aqui"

    @pytest.mark.parametrize("value", [None, float("nan"), ""])
    def test_missing_values_become_empty_string(self, value):
        assert clean_text(value) == ""


def test_build_text_uses_body_alone_when_subject_is_empty():
    assert build_text("", "corpo") == "corpo"
    assert build_text("Assunto", "corpo") == "Assunto\n\ncorpo"


def test_fold_text_lowercases_and_strips_accents():
    assert fold_text("Cobrança INDEVIDA à vista") == "cobranca indevida a vista"


class TestSupportReply:
    def test_team_signoff_is_flagged(self):
        body = (
            "Prezado <name>,\n\nSeu pedido foi enviado.\n\n"
            "Cordialmente,\nEquipe de Atendimento ao Cliente"
        )
        assert is_support_reply(body)

    def test_greeting_to_customer_with_agent_phrase_is_flagged(self):
        body = "Olá <name>,\n\nRecebemos o seu relatório e estamos analisando."
        assert is_support_reply(body)

    def test_customer_email_is_not_flagged(self):
        body = "Caro time de suporte,\n\nMinha impressora não liga.\n\nAtenciosamente,\n<name>"
        assert not is_support_reply(body)

    def test_customer_greeting_a_named_agent_is_not_flagged(self):
        body = "Olá <name>,\n\nO Visual Studio Code trava ao abrir.\n\nCordialmente,\n<name>"
        assert not is_support_reply(body)


class TestTextCleaner:
    def test_outputs_clean_columns_and_combined_text(self):
        X = pd.DataFrame({"subject": ["Erro <br>no Jira"], "body": ["Conta <acc_num>"]})
        out = TextCleaner().fit_transform(X)
        assert list(out.columns) == ["subject", "body", "text"]
        assert out.loc[0, "text"] == "Erro\nno Jira\n\nConta ph_account"

    def test_handles_missing_subject_and_does_not_mutate_input(self):
        X = pd.DataFrame({"subject": [None, ""], "body": ["a <name>", "b"]})
        original = X.copy()
        out = TextCleaner().transform(X)
        assert out["text"].tolist() == ["a ph_name", "b"]
        pd.testing.assert_frame_equal(X, original)

    def test_works_inside_a_pipeline_and_preserves_index(self):
        X = pd.DataFrame({"subject": ["s"], "body": ["b"]}, index=[10])
        out = Pipeline([("clean", TextCleaner())]).fit_transform(X)
        assert out.index.tolist() == [10]

    def test_missing_columns_raise(self):
        with pytest.raises(ValueError, match="body"):
            TextCleaner().fit(pd.DataFrame({"subject": ["s"]}))
