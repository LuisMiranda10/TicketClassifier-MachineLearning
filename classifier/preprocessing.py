"""Limpeza de texto dos tickets.

Os e-mails chegam com HTML residual (`<br>`) e placeholders de anonimização (`<name>`,
`<acc_num>`…). Os placeholders são trocados por tokens canônicos (`ph_name`, `ph_account`…):
- variantes do mesmo dado viram o mesmo token (`<nome>` e `<name>` → `ph_name`);
- o token continua disponível para o modelo (ex.: `ph_order` pode indicar pedido).
"""

from __future__ import annotations

import html
import re
import unicodedata

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Variantes encontradas nos dados → token canônico.
PLACEHOLDER_CANONICAL: dict[str, str] = {
    "name": "name",
    "nome": "name",
    "email": "email",
    "email_address": "email",
    "tel_num": "phone",
    "acc_num": "account",
    "cust_id": "account",
    "card_num": "card",
    "company": "company",
    "company_name": "company",
    "organization": "company",
    "position": "position",
    "order_num": "order",
    "order_number": "order",
    "order_ref_num": "order",
    "ref_num": "order",
    "serial_num": "serial",
    "incident_num": "ticket_ref",
    "ticket_number": "ticket_ref",
    "date": "date",
    "purchase_date": "date",
    "start_time": "date",
    "address": "address",
    "new_address": "address",
    "headquarters_address": "address",
    "city": "address",
    "state": "address",
    "zip_code": "address",
    "amount": "amount",
}
UNKNOWN_PLACEHOLDER = "other"

HTML_TAGS = {"br", "p", "div", "span", "b", "i", "u", "strong", "em", "ul", "ol", "li", "a"}

_TAG_RE = re.compile(r"<\s*(/?)\s*([A-Za-z_]+)\s*/?\s*>")
_SPACES_RE = re.compile("[ \t\u00a0]+")  # espaço, tab e espaço não separável
_SPACE_BEFORE_PUNCT_RE = re.compile(r" +([,.;:!?])")
_BLANK_LINES_RE = re.compile(r"\n\s*\n+")

# Respostas escritas pelo próprio suporte (não pelo cliente). Dois sinais:
# 1) despedida assinada por uma equipe ("Cordialmente, Equipe de Atendimento ao Cliente");
# 2) saudação dirigida ao cliente anonimizado + frase típica de atendente ("Sentimos muito…").
_TEAM = r"(?:equipe|time|servico|central)\s+de\s+(?:atendimento|suporte)"
_TEAM_SIGNOFF_RE = re.compile(
    r"(?:atenciosamente|cordialmente|saudacoes|abracos)[\s,.!]*" + _TEAM + r"[^\n]*$"
)
_GREETING_TO_CUSTOMER_RE = re.compile(r"^\s*(?:prezad[oa]|car[oa]|ola|oi)\s*,?\s*ph_name\b")
_AGENT_PHRASE_RE = re.compile(
    r"sentimos muito|lamentamos|pedimos desculpas|recebemos (?:o seu|a sua|seu|sua)"
    r"|agradecemos (?:por|pelo|pela) (?:entrar em contato|escolher|seu contato|sua mensagem)"
    r"|nossa equipe (?:esta|ira|vai)"
)


def _replace_tag(match: re.Match[str]) -> str:
    name = match.group(2).lower()
    if name in HTML_TAGS:
        return "\n"
    canonical = PLACEHOLDER_CANONICAL.get(name, UNKNOWN_PLACEHOLDER)
    return f" ph_{canonical} "


def clean_text(text: str | None) -> str:
    """Remove HTML, troca placeholders por tokens canônicos e normaliza espaços.

    Os parágrafos são preservados (úteis para a leitura na anotação).
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = html.unescape(str(text))
    text = _TAG_RE.sub(_replace_tag, text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES_RE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def build_text(subject: str, body: str) -> str:
    """Texto completo do ticket: assunto (quando existe) seguido do corpo."""
    subject, body = subject.strip(), body.strip()
    return f"{subject}\n\n{body}" if subject else body


def fold_text(text: str) -> str:
    """Minúsculas e sem acentos, para casar padrões de forma robusta (regras e sinalizações)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def is_support_reply(body: str) -> bool:
    """Sinaliza corpos escritos pelo suporte (resposta ao cliente), que devem ir para triagem."""
    folded = fold_text(clean_text(body))
    if _TEAM_SIGNOFF_RE.search(folded):
        return True
    return bool(_GREETING_TO_CUSTOMER_RE.search(folded) and _AGENT_PHRASE_RE.search(folded))


class TextCleaner(BaseEstimator, TransformerMixin):
    """Transformer do scikit-learn: recebe `subject`/`body` e devolve as colunas limpas + `text`.

    Não tem estado (fit não aprende nada); existe para que a mesma limpeza rode no treino e na
    inferência, dentro do `Pipeline`.
    """

    def fit(self, X: pd.DataFrame, y=None) -> TextCleaner:
        self._check_columns(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_columns(X)
        subject = X["subject"].map(clean_text)
        body = X["body"].map(clean_text)
        text = [build_text(s, b) for s, b in zip(subject, body, strict=True)]
        return pd.DataFrame({"subject": subject, "body": body, "text": text}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return pd.Index(["subject", "body", "text"]).to_numpy(dtype=object)

    @staticmethod
    def _check_columns(X: pd.DataFrame) -> None:
        missing = {"subject", "body"} - set(X.columns)
        if missing:
            raise ValueError(f"TextCleaner precisa das colunas {sorted(missing)}")
