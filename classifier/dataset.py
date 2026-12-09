"""Carga e validação dos tickets, quase-duplicatas e divisão dev/teste."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

from classifier.config import RAW_CSV, SPLITS_CSV
from classifier.preprocessing import build_text, clean_text

REQUIRED_COLUMNS = ("ticket_id", "subject", "body")
LABEL_COLUMNS = ("ticket_id", "label", "doubt", "note", "batch", "taxonomy_version")
DEV, TEST = "dev", "test"


class DataValidationError(ValueError):
    """O arquivo de entrada não segue o contrato esperado."""


class LeakageError(RuntimeError):
    """Algum ticket do conjunto de teste apareceu onde não deveria (treino, regras, seleção)."""


def validate_tickets(df: pd.DataFrame) -> None:
    """Contrato: colunas obrigatórias, ticket_id preenchido e único, corpo não vazio."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Colunas ausentes: {missing}")
    if df["ticket_id"].isna().any():
        raise DataValidationError("Há tickets sem ticket_id")
    duplicated = df["ticket_id"].duplicated()
    if duplicated.any():
        raise DataValidationError(
            f"ticket_id duplicado: {df.loc[duplicated, 'ticket_id'].tolist()[:5]}"
        )
    empty_body = df["body"].fillna("").astype(str).str.strip().eq("")
    if empty_body.any():
        raise DataValidationError(f"{int(empty_body.sum())} tickets com corpo vazio")


def load_tickets(path: Path | str = RAW_CSV) -> pd.DataFrame:
    """Lê o CSV de tickets, valida o contrato e normaliza tipos (assunto ausente vira "")."""
    df = pd.read_csv(path, dtype={"subject": "string", "body": "string"})
    validate_tickets(df)
    return pd.DataFrame(
        {
            "ticket_id": df["ticket_id"].astype(int),
            "subject": df["subject"].fillna("").astype(str),
            "body": df["body"].astype(str),
        }
    ).reset_index(drop=True)


def ticket_texts(df: pd.DataFrame) -> list[str]:
    """Texto limpo (assunto + corpo) de cada ticket."""
    return [
        build_text(clean_text(s), clean_text(b))
        for s, b in zip(df["subject"], df["body"], strict=True)
    ]


def near_duplicate_groups(texts: Iterable[str], threshold: float) -> np.ndarray:
    """Agrupa textos quase idênticos: cosseno em TF-IDF de palavras 1-2 ≥ threshold.

    Os grupos são componentes conexos do grafo de similaridade (se A~B e B~C, A, B e C ficam
    juntos). Tickets sem par formam grupos unitários.
    """
    matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(list(texts))
    similarity = (matrix @ matrix.T).tocsr()
    similarity.data[similarity.data < threshold] = 0
    similarity.eliminate_zeros()
    _, groups = connected_components(similarity, directed=False)
    return groups


def make_split(
    df: pd.DataFrame, test_size: float, threshold: float, random_state: int
) -> pd.DataFrame:
    """Divide os tickets em dev/teste sem separar quase-duplicatas.

    Retorna `ticket_id`, `split` e `dup_group` (ordenado por ticket_id). A divisão é aleatória
    com seed fixo: o teste reflete a distribuição real dos tickets.
    """
    groups = near_duplicate_groups(ticket_texts(df), threshold)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    _, test_idx = next(splitter.split(df, groups=groups))
    split = np.full(len(df), DEV, dtype=object)
    split[test_idx] = TEST
    result = pd.DataFrame(
        {"ticket_id": df["ticket_id"].to_numpy(), "split": split, "dup_group": groups}
    )
    return result.sort_values("ticket_id").reset_index(drop=True)


def save_split(splits: pd.DataFrame, path: Path | str = SPLITS_CSV) -> None:
    splits.to_csv(path, index=False)


def load_split(path: Path | str = SPLITS_CSV) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} não existe: rode `make split` primeiro")
    return pd.read_csv(path)


def ids_in_split(splits: pd.DataFrame, name: str) -> set[int]:
    return set(splits.loc[splits["split"] == name, "ticket_id"].astype(int))


def dev_tickets(df: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Somente os tickets do dev, com o grupo de quase-duplicata (para a validação cruzada)."""
    dev = splits.loc[splits["split"] == DEV, ["ticket_id", "dup_group"]]
    return df.merge(dev, on="ticket_id", how="inner")


def assert_no_test_leakage(ticket_ids: Iterable[int], splits: pd.DataFrame) -> None:
    """Falha se algum ticket do teste estiver em `ticket_ids` (ex.: dados de treino)."""
    leaked = sorted(set(map(int, ticket_ids)) & ids_in_split(splits, TEST))
    if leaked:
        raise LeakageError(f"{len(leaked)} tickets de teste fora do lugar: {leaked[:10]}")


def empty_labels() -> pd.DataFrame:
    return pd.DataFrame({col: pd.Series(dtype=object) for col in LABEL_COLUMNS})


def read_labels(path: Path | str) -> pd.DataFrame:
    """Lê um arquivo de rótulos sem validar (vazio se ainda não existe)."""
    path = Path(path)
    if not path.exists():
        return empty_labels()
    text_columns = ("label", "note", "batch", "taxonomy_version")
    labels = pd.read_csv(path, dtype=dict.fromkeys(text_columns, "string"))
    labels["ticket_id"] = labels["ticket_id"].astype(int)
    labels["doubt"] = labels["doubt"].astype(bool)
    labels["note"] = labels["note"].fillna("").astype(str)
    return labels


def validate_labels(
    labels: pd.DataFrame, *, allowed: Iterable[str], splits: pd.DataFrame, split: str
) -> None:
    """Contrato dos rótulos: colunas, um rótulo por ticket, valores conhecidos e split certo.

    Rótulos do dev com algum ticket do teste levantam `LeakageError`.
    """
    missing = set(LABEL_COLUMNS) - set(labels.columns)
    if missing:
        raise DataValidationError(f"rótulos sem as colunas {sorted(missing)}")
    repeated = labels["ticket_id"][labels["ticket_id"].duplicated()]
    if not repeated.empty:
        raise DataValidationError(f"tickets rotulados mais de uma vez: {sorted(repeated)[:10]}")
    unknown = set(labels["label"]) - set(allowed)
    if unknown:
        raise DataValidationError(f"rótulos desconhecidos: {sorted(unknown)}")
    if split == DEV:
        assert_no_test_leakage(labels["ticket_id"], splits)
    outside = set(labels["ticket_id"].astype(int)) - ids_in_split(splits, split)
    if outside:
        raise DataValidationError(f"{len(outside)} tickets fora do {split}: {sorted(outside)[:10]}")


def load_labels(
    path: Path | str, *, allowed: Iterable[str], splits: pd.DataFrame, split: str
) -> pd.DataFrame:
    """Lê e valida os rótulos de um split."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} não existe: rode `make annotate` primeiro")
    labels = read_labels(path)
    validate_labels(labels, allowed=allowed, splits=splits, split=split)
    return labels
