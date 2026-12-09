"""Caminhos do projeto e leitura das configurações."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Tudo do treino fica dentro de classifier/: código, configs, dados, modelo e relatórios.
PACKAGE_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = PACKAGE_DIR / "configs"
DATA_DIR = PACKAGE_DIR / "data"
RAW_CSV = DATA_DIR / "raw" / "classificacao_atendimento.csv"
SPLITS_CSV = DATA_DIR / "splits.csv"
INTERIM_DIR = DATA_DIR / "interim"
DEV_CLUSTERS_CSV = INTERIM_DIR / "dev_clusters.csv"
LABELS_DIR = DATA_DIR / "labels"
DEV_LABELS_CSV = LABELS_DIR / "dev_labels.csv"
TEST_LABELS_CSV = LABELS_DIR / "test_labels.csv"
MODELS_DIR = PACKAGE_DIR / "models"
MODEL_PATH = MODELS_DIR / "queue_model.joblib"
REPORTS_DIR = PACKAGE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

PARAMS_PATH = CONFIGS_DIR / "params.yaml"
STOPWORDS_PATH = CONFIGS_DIR / "stopwords_pt.txt"
TAXONOMY_PATH = CONFIGS_DIR / "taxonomy.yaml"

PRIORITY_LEVELS = ("alta", "media", "baixa")
KEYWORD_TIERS = ("explicit", "strong", "weak")
# Seções de `priority_rules` organizadas em grupos nomeados ({nome: [padrões]}).
PRIORITY_RULE_GROUPS = (
    "high_impact",
    "high_impact_ignore",
    "low_no_active_problem",
    "active_problem",
    "active_problem_ignore",
)


class ConfigError(ValueError):
    """Arquivo de configuração inválido."""


@lru_cache(maxsize=1)
def load_params(path: Path = PARAMS_PATH) -> dict[str, Any]:
    """Seeds, tamanhos da divisão, hiperparâmetros e limiares do projeto."""
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def load_stopwords(path: Path = STOPWORDS_PATH) -> list[str]:
    """Stopwords em português, sem acento e em minúsculas (como o TF-IDF compara os tokens)."""
    from classifier.preprocessing import fold_text

    words = {
        fold_text(line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    return sorted(words)


def dev_sample_csv(batch: str) -> Path:
    """Lista de tickets do dev a rotular num lote (A = estratificado; B1, B2 = active learning)."""
    return LABELS_DIR / f"dev_sample_{batch}.csv"


def dev_review_csv(batch: str) -> Path:
    """Registro da revisão de um lote do dev (rótulo antes → depois)."""
    return LABELS_DIR / f"dev_review_{batch}.csv"


@lru_cache(maxsize=1)
def load_taxonomy(path: Path = TAXONOMY_PATH) -> dict[str, Any]:
    """Filas, codebook, palavras-chave das regras e regras de prioridade (validados)."""
    with path.open(encoding="utf-8") as fh:
        taxonomy = yaml.safe_load(fh)
    validate_taxonomy(taxonomy)
    return taxonomy


def taxonomy_hash(path: Path = TAXONOMY_PATH) -> str:
    """Hash curto do CONTEÚDO da taxonomia: vai nos metadados do modelo e das predições.

    Calculado sobre o YAML já lido (chaves ordenadas), não sobre o arquivo: comentários e
    formatação não invalidam o modelo; mudar fila, palavra-chave ou regra, sim.
    """
    with path.open(encoding="utf-8") as fh:
        content = yaml.safe_load(fh)
    canonical = json.dumps(content, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def queue_ids(taxonomy: dict[str, Any]) -> list[str]:
    """Ids das filas aprendidas, na ordem do arquivo."""
    return [queue["id"] for queue in taxonomy["queues"]]


def validate_taxonomy(taxonomy: dict[str, Any]) -> None:
    """Falha cedo, com mensagem clara, se a taxonomia estiver incompleta ou inconsistente."""
    required = {"version", "queues", "out_of_scope", "rules", "priorities", "priority_rules"}
    missing = required - set(taxonomy or {})
    if missing:
        raise ConfigError(f"taxonomia sem as seções {sorted(missing)}")

    ids = []
    for queue in taxonomy["queues"]:
        absent = {"id", "name", "description", "keywords"} - set(queue)
        if absent:
            raise ConfigError(f"fila {queue.get('id', '?')} sem os campos {sorted(absent)}")
        unknown = set(queue["keywords"]) - set(KEYWORD_TIERS)
        if unknown:
            raise ConfigError(f"fila {queue['id']}: camadas desconhecidas {sorted(unknown)}")
        if not (queue["keywords"].get("strong") or queue["keywords"].get("explicit")):
            raise ConfigError(f"fila {queue['id']} sem palavras-chave fortes")
        ids.append(queue["id"])
    if len(ids) != len(set(ids)):
        raise ConfigError(f"ids de fila repetidos: {ids}")
    if taxonomy["out_of_scope"]["id"] in ids:
        raise ConfigError("o rótulo fora de escopo não pode ser uma fila")

    absent = {f"{tier}_weight" for tier in KEYWORD_TIERS} - set(taxonomy["rules"])
    if absent:
        raise ConfigError(f"rules sem os pesos {sorted(absent)}")
    tie_break = taxonomy["rules"]["tie_break_order"]
    if sorted(tie_break) != sorted(ids):
        raise ConfigError(f"tie_break_order deve listar cada fila uma vez: {tie_break}")

    levels = [p["id"] for p in taxonomy["priorities"]]
    if sorted(levels) != sorted(PRIORITY_LEVELS):
        raise ConfigError(f"prioridades devem ser {PRIORITY_LEVELS}, recebido {levels}")

    rules = taxonomy["priority_rules"]
    patterns = [
        p for q in taxonomy["queues"] for tier in KEYWORD_TIERS for p in q["keywords"].get(tier, [])
    ]
    for key in PRIORITY_RULE_GROUPS:  # grupos nomeados: {nome: [padrões]}
        patterns += [p for group in rules[key].values() for p in group]
    patterns += rules["declared_urgency"]
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ConfigError(f"regex inválida {pattern!r}: {exc}") from exc
