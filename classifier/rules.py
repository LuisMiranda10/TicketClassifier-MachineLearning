"""Regras transparentes definidas em configs/taxonomy.yaml.

- `QueueRules`: baseline de fila por palavras-chave. Serve de comparação para o modelo e não
  é usado para rotular dados de treino.
- `PriorityRules`: prioridade por sinais de impacto. Não há modelo de ML para prioridade,
  porque não existem rótulos de prioridade.

Os padrões casam contra o texto limpo, em minúsculas e sem acentos (`fold_text`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from classifier.config import KEYWORD_TIERS, queue_ids
from classifier.preprocessing import build_text, clean_text, fold_text

_Patterns = list[tuple[re.Pattern[str], float]]


def _fold(text: str) -> str:
    return fold_text(clean_text(text))


def _compile_groups(groups: dict[str, list[str]]) -> dict[str, list[re.Pattern[str]]]:
    return {name: [re.compile(p) for p in patterns] for name, patterns in groups.items()}


def _strip(groups: dict[str, list[re.Pattern[str]]], text: str) -> str:
    """Apaga do texto os trechos que casam com algum padrão dos grupos."""
    for patterns in groups.values():
        for pattern in patterns:
            text = pattern.sub(" ", text)
    return text


def _first_match(patterns: list[re.Pattern[str]], text: str) -> str | None:
    """Primeiro trecho que casa com algum padrão (na ordem da lista), ou None."""
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def _first_group_match(groups: dict[str, list[re.Pattern[str]]], text: str) -> str | None:
    """Motivo ("grupo: 'trecho'") do primeiro grupo que casa, na ordem dos grupos, ou None."""
    for group, patterns in groups.items():
        term = _first_match(patterns, text)
        if term:
            return f"{group}: '{term}'"
    return None


@dataclass(frozen=True)
class QueueRuleResult:
    """Fila prevista pelas regras (`None` = abstenção), pontuações e termos que casaram."""

    queue: str | None
    score: float
    scores: dict[str, float]
    matched: dict[str, list[str]] = field(default_factory=dict)


class QueueRules:
    """Fila por pontuação de palavras-chave.

    - Pontuação da fila = Σ peso do termo × (subject_weight se casa no assunto + 1 se casa no
      corpo), com pesos por camada (`explicit` > `strong` > `weak`).
    - Vence a maior pontuação; empate exato segue `tie_break_order`.
    - Fila com `requires_no_active_problem` não vence se o texto tiver sinal de problema ativo
      ou impacto alto: a decisão passa à próxima fila.
    - Abaixo de `min_score`, as regras se abstêm.
    """

    def __init__(self, taxonomy: dict[str, Any]):
        cfg = taxonomy["rules"]
        weights = {tier: cfg[f"{tier}_weight"] for tier in KEYWORD_TIERS}
        self.queues = queue_ids(taxonomy)
        self.subject_weight = cfg["subject_weight"]
        self.min_score = cfg["min_score"]
        self.tie_rank = {queue: i for i, queue in enumerate(cfg["tie_break_order"])}
        self.patterns: dict[str, _Patterns] = {
            queue["id"]: [
                (re.compile(pattern), weights[tier])
                for tier in KEYWORD_TIERS
                for pattern in queue["keywords"].get(tier, [])
            ]
            for queue in taxonomy["queues"]
        }
        self.needs_no_problem = {
            q["id"] for q in taxonomy["queues"] if q.get("requires_no_active_problem")
        }
        self.priority = PriorityRules(taxonomy)

    def classify(self, subject: str, body: str) -> QueueRuleResult:
        subject, body = _fold(subject), _fold(body)
        scores: dict[str, float] = {}
        matched: dict[str, list[str]] = {}
        for queue, patterns in self.patterns.items():
            score, terms = 0.0, []
            for pattern, weight in patterns:
                in_subject = pattern.search(subject)
                in_body = pattern.search(body)
                hits = self.subject_weight * bool(in_subject) + bool(in_body)
                if hits:
                    score += weight * hits
                    terms.append((in_subject or in_body).group(0))
            scores[queue] = score
            if terms:
                matched[queue] = terms

        has_problem = bool(self.needs_no_problem) and self.priority.has_problem_signal(
            build_text(subject, body)
        )
        ranking = sorted(scores, key=lambda q: (-scores[q], self.tie_rank[q]))
        for queue in ranking:
            if scores[queue] < self.min_score:
                break
            if has_problem and queue in self.needs_no_problem:
                continue
            return QueueRuleResult(queue, scores[queue], scores, matched)
        return QueueRuleResult(None, max(scores.values()), scores, matched)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Uma linha por ticket: fila (NA se abstém), pontuação e termos da fila escolhida."""
        rows = []
        for subject, body in zip(df["subject"], df["body"], strict=True):
            result = self.classify(subject, body)
            rows.append(
                {
                    "rules_queue": result.queue,
                    "rules_score": result.score,
                    "rules_terms": ", ".join(result.matched.get(result.queue, [])),
                }
            )
        return pd.DataFrame(rows, index=df.index)


@dataclass(frozen=True)
class PriorityResult:
    """Prioridade, motivos (sinais que dispararam) e urgência declarada pelo cliente."""

    level: str
    reasons: list[str]
    declared_urgency: bool


class PriorityRules:
    """Prioridade por sinais de impacto.

    1. Qualquer sinal de impacto alto → `alta`, mesmo com sinais de baixa (conservador).
       Trechos de `high_impact_ignore` (menção preventiva, interrupção de uma só pessoa,
       inatividade que não é queda) são apagados antes.
    2. Sinal de baixa (`low_no_active_problem`) e nenhum problema ativo → `baixa`. Trechos de
       `active_problem_ignore` (problema negado, termo genérico) não contam como problema ativo.
    3. Demais casos → `media`.

    Cada grupo da taxonomia tem nome, e o motivo devolvido diz qual grupo disparou.

    Urgência declarada ("urgente", "crítico"…) é só registrada: nunca eleva a prioridade, porque
    aparece em quase metade dos tickets e não distingue impacto.
    """

    def __init__(self, taxonomy: dict[str, Any]):
        cfg = taxonomy["priority_rules"]
        self.high_impact = _compile_groups(cfg["high_impact"])
        self.ignore = _compile_groups(cfg["high_impact_ignore"])
        self.low = _compile_groups(cfg["low_no_active_problem"])
        self.active = _compile_groups(cfg["active_problem"])
        self.active_ignore = _compile_groups(cfg["active_problem_ignore"])
        self.urgency = [re.compile(p) for p in cfg["declared_urgency"]]

    def _high_impact(self, text: str) -> list[str]:
        """Sinais de impacto alto ("grupo: 'trecho'") no texto já normalizado."""
        text = _strip(self.ignore, text)
        signals = []
        for group, patterns in self.high_impact.items():
            term = _first_match(patterns, text)
            if term:
                signals.append(f"{group}: '{term}'")
        return signals

    def _active_problem(self, text: str) -> str | None:
        """Motivo do primeiro problema ativo, ignorando problema negado e termos genéricos."""
        return _first_group_match(self.active, _strip(self.active_ignore, text))

    def has_problem_signal(self, text: str) -> bool:
        """Há problema ativo ou impacto alto? (`text` já normalizado com `fold_text`)."""
        return bool(self._active_problem(text) or self._high_impact(text))

    def assess(self, subject: str, body: str) -> PriorityResult:
        text = fold_text(build_text(clean_text(subject), clean_text(body)))
        urgency = _first_match(self.urgency, text) is not None

        high = self._high_impact(text)
        if high:
            return PriorityResult("alta", high, urgency)

        active = self._active_problem(text)
        low = _first_group_match(self.low, text)
        if low and not active:
            return PriorityResult("baixa", [low], urgency)
        if active:
            return PriorityResult("media", [active], urgency)
        return PriorityResult("media", ["padrao: nenhum sinal de impacto"], urgency)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Uma linha por ticket: prioridade, motivos e urgência declarada."""
        rows = []
        for subject, body in zip(df["subject"], df["body"], strict=True):
            result = self.assess(subject, body)
            rows.append(
                {
                    "priority": result.level,
                    "priority_reasons": "; ".join(result.reasons),
                    "declared_urgency": result.declared_urgency,
                }
            )
        return pd.DataFrame(rows, index=df.index)
