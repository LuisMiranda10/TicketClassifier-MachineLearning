"""Amostragem para rotulação e sessão interativa de anotação no terminal.

Protocolo:
- a sessão mostra só assunto e corpo limpos, nunca a previsão das regras, do modelo nem o
  cluster (evita viés de ancoragem);
- o rótulo é uma das filas da taxonomia ou `fora_escopo`; "?" marca dúvida e uma nota livre
  registra o porquê (vira insumo para ajustar o codebook);
- cada resposta é salva na hora: dá para parar e retomar.
"""

from __future__ import annotations

import shutil
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import pandas as pd
from sklearn.model_selection import train_test_split

from classifier.config import queue_ids
from classifier.dataset import LABEL_COLUMNS, read_labels
from classifier.preprocessing import clean_text

OUT_OF_SCOPE_KEY = "0"
COMMANDS = {
    "s": "pular (fica pendente)",
    "u": "desfazer o último",
    "c": "mostrar o codebook",
    "q": "sair (o que foi rotulado já está salvo)",
}


def sample_stage_a(
    dev: pd.DataFrame, clusters: pd.DataFrame, n: int, random_state: int
) -> pd.DataFrame:
    """Amostra da etapa A: estratificada por cluster, um ticket por grupo de quase-duplicatas.

    `dev` precisa de `ticket_id` e `dup_group`; `clusters`, de `ticket_id` e `cluster`.
    Devolve `ticket_id`, `cluster` e `order` (ordem embaralhada de apresentação).
    """
    pool = dev[["ticket_id", "dup_group"]].merge(clusters, on="ticket_id", how="inner")
    if len(pool) != len(dev):
        raise ValueError("há tickets do dev sem cluster: rode `make discover` de novo")
    representatives = pool.sample(frac=1, random_state=random_state).drop_duplicates("dup_group")
    if n >= len(representatives):
        raise ValueError(f"amostra de {n} pedida, mas só há {len(representatives)} grupos")
    chosen, _ = train_test_split(
        representatives,
        train_size=n,
        stratify=representatives["cluster"],
        random_state=random_state,
    )
    chosen = chosen.sample(frac=1, random_state=random_state).reset_index(drop=True)
    chosen["order"] = range(1, len(chosen) + 1)
    return chosen[["ticket_id", "cluster", "order"]]


def label_options(taxonomy: dict[str, Any]) -> dict[str, str]:
    """Tecla → rótulo: 1..N para as filas, 0 para fora de escopo."""
    options = {str(i): queue for i, queue in enumerate(queue_ids(taxonomy), start=1)}
    options[OUT_OF_SCOPE_KEY] = taxonomy["out_of_scope"]["id"]
    return options


@dataclass(frozen=True)
class Answer:
    label: str
    doubt: bool
    note: str


def parse_answer(raw: str, options: dict[str, str]) -> Answer | str:
    """Interpreta `<tecla>[?] [nota]` (ex.: "3", "5?", "5? pede troca e descreve defeito").

    Devolve o comando (s/u/c/q) ou a resposta; levanta ValueError se não entender.
    """
    raw = raw.strip()
    if raw.lower() in COMMANDS:
        return raw.lower()
    key, _, note = raw.partition(" ")
    doubt = key.endswith("?")
    key = key.rstrip("?")
    if key not in options:
        raise ValueError(f"opção inválida: {raw!r}")
    return Answer(options[key], doubt, note.strip())


def format_guidelines(taxonomy: dict[str, Any], width: int = 100) -> str:
    """Diretrizes de rotulação (seção `guidelines` da taxonomia)."""
    rules = taxonomy.get("guidelines", [])
    return "\n".join(
        textwrap.fill(rule, width, initial_indent=f"  {i}. ", subsequent_indent="     ")
        for i, rule in enumerate(rules, start=1)
    )


def format_codebook(taxonomy: dict[str, Any], options: dict[str, str], width: int = 100) -> str:
    """Codebook legível no terminal: definição, o que inclui e desempates de cada rótulo."""

    def fill(text: str, prefix: str = "") -> str:
        indent = "    "
        return textwrap.fill(
            text, width, initial_indent=indent + prefix, subsequent_indent=indent + "  "
        )

    queues = {q["id"]: q for q in taxonomy["queues"]}
    lines = [f"CODEBOOK (taxonomia v{taxonomy['version']})", format_guidelines(taxonomy, width)]
    for key, label in options.items():
        if label not in queues:
            lines += ["", f"[{key}] {label}", fill(taxonomy["out_of_scope"]["description"])]
            continue
        queue = queues[label]
        lines += ["", f"[{key}] {label} — {queue['name']}", fill(queue["description"])]
        lines += [fill(item, "+ ") for item in queue.get("includes", [])]
        lines += [fill(item, "desempate: ") for item in queue.get("tie_breaks", [])]
    return "\n".join(lines)


class AnnotationSession:
    """Rotula `tickets` (na ordem dada) e grava cada resposta em `labels_path`.

    `input_fn` e `out` são injetáveis para os testes.
    """

    verb = "rotulados"

    def __init__(
        self,
        tickets: pd.DataFrame,
        labels_path: Path,
        *,
        batch: str,
        taxonomy: dict[str, Any],
        input_fn: Callable[[str], str] = input,
        out: TextIO | None = None,
        width: int | None = None,
    ):
        self.tickets = tickets.set_index("ticket_id")[["subject", "body"]]
        self.labels_path = Path(labels_path)
        self.batch = batch
        self.taxonomy = taxonomy
        self.version = str(taxonomy["version"])
        self.options = label_options(taxonomy)
        self.input_fn = input_fn
        self.out = out or sys.stdout
        self.width = width or min(shutil.get_terminal_size((100, 20)).columns, 100)

    # --- pontos de extensão (a revisão sobrescreve) -----------------------------------------

    def pending(self) -> list[int]:
        done = set(read_labels(self.labels_path)["ticket_id"])
        return [tid for tid in self.tickets.index if tid not in done]

    def _parse(self, ticket_id: int, raw: str) -> Answer | str:
        return parse_answer(raw, self.options)

    def _save(self, ticket_id: int, answer: Answer) -> None:
        row = pd.DataFrame(
            [
                {
                    "ticket_id": ticket_id,
                    "label": answer.label,
                    "doubt": answer.doubt,
                    "note": answer.note,
                    "batch": self.batch,
                    "taxonomy_version": self.version,
                }
            ]
        )
        labels = read_labels(self.labels_path)
        self._write(row if labels.empty else pd.concat([labels, row], ignore_index=True))

    def _undo(self, ticket_id: int) -> None:
        labels = read_labels(self.labels_path)
        self._write(labels[labels["ticket_id"] != ticket_id])

    def _context(self, ticket_id: int) -> str:
        """Linha extra exibida abaixo do ticket (vazia na anotação)."""
        return ""

    def _help(self) -> str:
        return '"3?" = dúvida · "3 texto" = com nota'

    # --- loop -------------------------------------------------------------------------------

    def run(self) -> int:
        """Loop interativo. Devolve quantos tickets foram respondidos nesta sessão."""
        queue = self.pending()
        history: list[int] = []
        total = len(self.tickets)
        self._print(f"{total - len(queue)}/{total} já {self.verb}; {len(queue)} pendentes.")
        self._print(f"Diretrizes de rotulação (taxonomia v{self.version}):")
        self._print(format_guidelines(self.taxonomy, self.width))
        self._print(self._menu())
        i = 0
        while i < len(queue):
            ticket_id = queue[i]
            self._show(ticket_id, total - len(self.pending()) + 1, total)
            try:
                raw = self.input_fn("> ")
            except (EOFError, KeyboardInterrupt):
                self._print("\nSessão encerrada; respostas salvas.")
                break
            try:
                answer = self._parse(ticket_id, raw)
            except ValueError as exc:
                self._print(f"  {exc}\n{self._menu()}")
                continue
            if answer == "q":
                break
            if answer == "s":
                i += 1
            elif answer == "c":
                self._print(format_codebook(self.taxonomy, self.options, self.width))
            elif answer == "u":
                if not history:
                    self._print("  nada para desfazer nesta sessão")
                    continue
                last = history.pop()
                self._undo(last)
                i = queue.index(last)
                self._print(f"  resposta do ticket {last} desfeita")
            else:
                self._save(ticket_id, answer)
                history.append(ticket_id)
                i += 1
        self._print(f"Respondidos nesta sessão: {len(history)}. Pendentes: {len(self.pending())}.")
        return len(history)

    # --- persistência -----------------------------------------------------------------------

    def _write(self, labels: pd.DataFrame) -> None:
        """Escrita atômica: um arquivo temporário substitui o original."""
        _atomic_csv(labels[list(LABEL_COLUMNS)], self.labels_path)

    # --- apresentação -----------------------------------------------------------------------

    def _menu(self) -> str:
        keys = "  ".join(f"[{k}] {label}" for k, label in self.options.items())
        commands = " · ".join(f"{k} {desc.split(' (')[0]}" for k, desc in COMMANDS.items())
        return textwrap.fill(keys, self.width) + f"\n{self._help()} · {commands}"

    def _show(self, ticket_id: int, position: int, total: int) -> None:
        subject = clean_text(self.tickets.at[ticket_id, "subject"]) or "(sem assunto)"
        body = clean_text(self.tickets.at[ticket_id, "body"])
        header = f" {position}/{total} · ticket {ticket_id} "
        wrapped = "\n".join(
            textwrap.fill(line, self.width, initial_indent="  ", subsequent_indent="  ")
            if line
            else ""
            for line in body.split("\n")
        )
        context = self._context(ticket_id)
        self._print(
            f"\n{header.center(self.width, '─')}\n"
            f"ASSUNTO: {subject}\n\n{wrapped}\n{'─' * self.width}"
            + (f"\n{context}" if context else "")
        )

    def _print(self, text: str) -> None:
        print(text, file=self.out)


class ReviewSession(AnnotationSession):
    """Revisão dos rótulos já feitos de um lote, com o codebook atual.

    Mostra o rótulo atual: Enter confirma, uma tecla troca. Cada resposta atualiza o rótulo
    (com a versão atual da taxonomia) e vira uma linha em `review_path` (antes → depois), o que
    deixa a revisão auditável e retomável. Não mostra previsão de regras nem de modelo.
    """

    verb = "revisados"

    def __init__(self, tickets: pd.DataFrame, labels_path: Path, review_path: Path, **kwargs):
        super().__init__(tickets, labels_path, **kwargs)
        self.review_path = Path(review_path)
        self._previous: dict[int, pd.Series] = {}

    def pending(self) -> list[int]:
        labeled = set(read_labels(self.labels_path)["ticket_id"])
        reviewed = set(read_reviews(self.review_path)["ticket_id"])
        return [tid for tid in self.tickets.index if tid in labeled and tid not in reviewed]

    def _current(self, ticket_id: int) -> pd.Series:
        labels = read_labels(self.labels_path)
        return labels.loc[labels["ticket_id"] == ticket_id].iloc[0]

    def _parse(self, ticket_id: int, raw: str) -> Answer | str:
        if raw.strip() == "":
            current = self._current(ticket_id)
            return Answer(current["label"], bool(current["doubt"]), current["note"])
        return parse_answer(raw, self.options)

    def _save(self, ticket_id: int, answer: Answer) -> None:
        labels = read_labels(self.labels_path)
        mask = labels["ticket_id"] == ticket_id
        before = labels.loc[mask].iloc[0].copy()
        self._previous[ticket_id] = before
        labels.loc[mask, ["label", "doubt", "note", "taxonomy_version"]] = [
            answer.label,
            answer.doubt,
            answer.note,
            self.version,
        ]
        self._write(labels)
        review = pd.DataFrame(
            [
                {
                    "ticket_id": ticket_id,
                    "label_before": before["label"],
                    "label_after": answer.label,
                    "changed": before["label"] != answer.label,
                    "taxonomy_version": self.version,
                }
            ]
        )
        reviews = read_reviews(self.review_path)
        _atomic_csv(
            review if reviews.empty else pd.concat([reviews, review], ignore_index=True),
            self.review_path,
        )

    def _undo(self, ticket_id: int) -> None:
        labels = read_labels(self.labels_path)
        before = self._previous.pop(ticket_id)
        mask = labels["ticket_id"] == ticket_id
        labels.loc[mask, list(LABEL_COLUMNS)] = before[list(LABEL_COLUMNS)].to_numpy()
        self._write(labels)
        reviews = read_reviews(self.review_path)
        _atomic_csv(reviews[reviews["ticket_id"] != ticket_id], self.review_path)

    def _context(self, ticket_id: int) -> str:
        current = self._current(ticket_id)
        flag = " (dúvida)" if current["doubt"] else ""
        note = f" — nota: {current['note']}" if current["note"] else ""
        return f"RÓTULO ATUAL: {current['label']}{flag}{note}"

    def _help(self) -> str:
        return 'Enter = manter o rótulo atual · "3" = trocar · "3?" = dúvida'


REVIEW_COLUMNS = ("ticket_id", "label_before", "label_after", "changed", "taxonomy_version")


def read_reviews(path: Path | str) -> pd.DataFrame:
    """Registro de uma revisão (antes → depois); vazio se ainda não existe."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame({col: pd.Series(dtype=object) for col in REVIEW_COLUMNS})
    text_columns = ("label_before", "label_after", "taxonomy_version")
    reviews = pd.read_csv(path, dtype=dict.fromkeys(text_columns, "string"))
    reviews["ticket_id"] = reviews["ticket_id"].astype(int)
    reviews["changed"] = reviews["changed"].astype(bool)
    return reviews


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
