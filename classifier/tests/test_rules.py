import copy

import pandas as pd
import pytest

from classifier.config import (
    PRIORITY_LEVELS,
    TAXONOMY_PATH,
    ConfigError,
    load_taxonomy,
    queue_ids,
    taxonomy_hash,
    validate_taxonomy,
)
from classifier.rules import PriorityRules, QueueRules

# --- taxonomia sintética: testa o motor sem depender do conteúdo do YAML ---------------------

TINY = {
    "version": "test",
    "queues": [
        {
            "id": "a",
            "name": "A",
            "description": "fila a",
            "keywords": {"strong": [r"\balfa\b"], "weak": [r"\bum\b"]},
        },
        {
            "id": "b",
            "name": "B",
            "description": "fila b",
            "requires_no_active_problem": True,
            "keywords": {"explicit": [r"\bpedido b\b"], "strong": [r"\bbeta\b"]},
        },
    ],
    "out_of_scope": {"id": "fora", "description": "fora"},
    "rules": {
        "explicit_weight": 4,
        "strong_weight": 2,
        "weak_weight": 1,
        "subject_weight": 2,
        "min_score": 2,
        "tie_break_order": ["b", "a"],
    },
    "priorities": [{"id": level} for level in PRIORITY_LEVELS],
    "priority_rules": {
        "high_impact": {"queda": [r"\bcaiu\b"]},
        "high_impact_ignore": {"negada": [r"\bnunca caiu\b"]},
        "low_no_active_problem": {"sem_problema_ativo": [r"\bduvida\b"]},
        "active_problem": {"problema_ativo": [r"\berro\b"]},
        "active_problem_ignore": {"negado": [r"\bsem erro\b"]},
        "declared_urgency": [r"\burgente\b"],
    },
}


@pytest.fixture
def tiny():
    return copy.deepcopy(TINY)


def test_tiny_taxonomy_is_valid(tiny):
    validate_taxonomy(tiny)


def test_empate_segue_tie_break_order(tiny):
    result = QueueRules(tiny).classify("", "alfa beta")
    assert result.scores == {"a": 2, "b": 2}
    assert result.queue == "b"


def test_assunto_pesa_mais_que_corpo(tiny):
    result = QueueRules(tiny).classify("Alfa", "beta")
    assert result.scores == {"a": 4, "b": 2}
    assert result.queue == "a"


def test_camada_explicit_vence_termo_forte_e_fraco(tiny):
    # cada padrão conta uma vez por campo: a = forte (2) + fraco (1); b = explicit (4)
    result = QueueRules(tiny).classify("", "pedido b: alfa, alfa e mais um alfa")
    assert result.scores == {"a": 3, "b": 4}
    assert result.queue == "b"


def test_abstencao_abaixo_do_min_score(tiny):
    result = QueueRules(tiny).classify("", "um texto qualquer")
    assert result.queue is None
    assert result.score == 1


def test_fila_sem_problema_ativo_cede_para_a_proxima(tiny):
    rules = QueueRules(tiny)
    assert rules.classify("", "beta beta").queue == "b"
    assert rules.classify("", "beta e alfa, mas deu erro").queue == "a"
    assert rules.classify("", "beta deu erro").queue is None


def test_termos_casados_sao_reportados(tiny):
    result = QueueRules(tiny).classify("Alfa", "um alfa")
    assert result.matched == {"a": ["alfa", "um"]}


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda t: t["queues"].append(copy.deepcopy(t["queues"][0])), "repetidos"),
        (lambda t: t["rules"]["tie_break_order"].pop(), "tie_break_order"),
        (lambda t: t["queues"][0]["keywords"].update(medio=["x"]), "camadas desconhecidas"),
        (lambda t: t["queues"][0]["keywords"]["strong"].append("(aberto"), "regex inválida"),
        (lambda t: t["priority_rules"]["active_problem"]["problema_ativo"].append("[x"), "regex"),
        (lambda t: t["priorities"].pop(), "prioridades"),
        (lambda t: t["rules"].pop("explicit_weight"), "pesos"),
        (lambda t: t.pop("out_of_scope"), "seções"),
        (lambda t: t["out_of_scope"].update(id="a"), "fora de escopo"),
    ],
)
def test_taxonomia_invalida_falha_cedo(tiny, mutate, message):
    mutate(tiny)
    with pytest.raises(ConfigError, match=message):
        validate_taxonomy(tiny)


# --- taxonomia real (configs/taxonomy.yaml) -------------------------------------------------


@pytest.fixture(scope="module")
def taxonomy():
    return load_taxonomy()


@pytest.fixture(scope="module")
def queue_rules(taxonomy):
    return QueueRules(taxonomy)


@pytest.fixture(scope="module")
def priority_rules(taxonomy):
    return PriorityRules(taxonomy)


def test_taxonomia_real_tem_seis_filas(taxonomy):
    assert queue_ids(taxonomy) == [
        "infra_cloud",
        "software_acessos",
        "hardware",
        "faturamento",
        "pedidos_logistica",
        "comercial",
    ]


@pytest.mark.parametrize(
    "subject, body, expected",
    [
        ("Servidor AWS fora do ar", "Nossa instância parou e o site caiu.", "infra_cloud"),
        ("Erro de login no Outlook", "Não consigo acessar meu e-mail.", "software_acessos"),
        ("Impressora atolando papel", "A impressora HP atola a cada página.", "hardware"),
        ("Cobrança incorreta na fatura", "Fomos cobrados duas vezes pela AWS.", "faturamento"),
        (
            "Solicitação de troca",
            "Comprei uma impressora que veio com defeito e gostaria de trocar.",
            "pedidos_logistica",
        ),
        ("", "Gostaria de uma cotação de consultoria para otimizar custos.", "comercial"),
    ],
)
def test_exemplos_conhecidos_de_fila(queue_rules, subject, body, expected):
    assert queue_rules.classify(subject, body).queue == expected


def test_comercial_com_incidente_ativo_vai_para_fila_tecnica(queue_rules):
    body = "Nosso servidor está fora do ar desde ontem, precisamos de consultoria."
    assert queue_rules.classify("Consultoria", body).queue == "infra_cloud"


def test_comercial_com_mencao_preventiva_continua_comercial(queue_rules):
    body = "Gostaria de saber sobre consultoria para minimizar o tempo de inatividade."
    assert queue_rules.classify("Consultoria", body).queue == "comercial"


def test_texto_sem_sinal_abstem(queue_rules):
    assert queue_rules.classify("", "Olá, bom dia. Obrigado!").queue is None


@pytest.mark.parametrize(
    "subject, body, level",
    [
        ("Sistema fora do ar", "Todos os usuários foram afetados.", "alta"),
        ("", "Houve um vazamento de dados de clientes.", "alta"),
        ("Dúvida", "Gostaria de saber o preço do MacBook Air.", "baixa"),
        ("", "Minha impressora não imprime.", "media"),
        ("Dúvida", "Erro ao abrir o Excel.", "media"),  # dúvida + problema ativo → média
        ("", "Olá, segue o pedido.", "media"),  # nenhum sinal → média (padrão)
    ],
)
def test_niveis_de_prioridade(priority_rules, subject, body, level):
    assert priority_rules.assess(subject, body).level == level


def test_urgencia_declarada_nunca_eleva_a_prioridade(priority_rules):
    result = priority_rules.assess("URGENTE!!!", "Gostaria de saber o preço do MacBook. É crítico!")
    assert result.declared_urgency
    assert result.level == "baixa"


def test_alta_vence_sinal_de_baixa(priority_rules):
    result = priority_rules.assess("", "Gostaria de saber por que o sistema está fora do ar.")
    assert result.level == "alta"
    assert any(r.startswith("servico_indisponivel") for r in result.reasons)


def test_mencao_preventiva_nao_vira_alta(priority_rules):
    body = "Gostaria de saber sobre consultoria para minimizar o tempo de inatividade."
    assert priority_rules.assess("", body).level == "baixa"


def test_motivos_listam_cada_grupo_de_impacto(priority_rules):
    result = priority_rules.assess("Sistema fora do ar", "Todos os usuários foram afetados.")
    groups = {reason.split(":")[0] for reason in result.reasons}
    assert groups == {"servico_indisponivel", "impacto_amplo"}


@pytest.mark.parametrize(
    "body, level, rule",
    [
        # sinais de alta
        ("O banco de dados de produção parou de responder.", "alta", "servico_sem_resposta"),
        ("Todos os sistemas da filial estão parados.", "alta", "sistemas_parados"),
        ("Encontramos uma perda severa de dados no MySQL.", "alta", "perda_de_dados_grave"),
        # trechos ignorados para alta: interrupção de uma pessoa, inatividade que não é queda
        ("Uma falha causa interrupções no meu fluxo de trabalho.", "media", "problema_ativo"),
        ("O tablet falha após um período curto de inatividade.", "media", "problema_ativo"),
        ("Gostaria de saber o possível tempo de inatividade.", "baixa", "sem_problema_ativo"),
        # sinais de baixa e trechos que não contam como problema ativo
        ("Solicitamos uma alteração no painel de relatórios.", "baixa", "pedido_de_mudanca"),
        ("Não temos nenhum problema, queremos agendar uma demo.", "baixa", "sem_problema_ativo"),
        ("Preciso de orientação sobre solução de problemas.", "baixa", "pedido_de_mudanca"),
        # reclamação de cobrança: problema ativo, mesmo com sinal de baixa
        ("Cobrança inesperada no serviço de otimização.", "media", "cobranca_contestada"),
        ("Gostaria de entender o porquê: fui cobrado em dobro.", "media", "cobranca_contestada"),
        # aparelho (não serviço) que parou: continua média
        ("Meu notebook parou de funcionar.", "media", "padrao"),
        ("A tela do tablet não responde ao toque.", "media", "problema_ativo"),
    ],
)
def test_regras_nomeadas_de_prioridade(priority_rules, body, level, rule):
    result = priority_rules.assess("", body)
    assert result.level == level
    assert result.reasons[0].startswith(rule)


def test_predict_preserva_indice(queue_rules, priority_rules):
    df = pd.DataFrame(
        {"subject": ["Fatura", ""], "body": ["Cobrança duplicada.", "Olá."]}, index=[10, 20]
    )
    queues = queue_rules.predict(df)
    priorities = priority_rules.predict(df)
    assert list(queues.index) == [10, 20]
    assert queues.loc[10, "rules_queue"] == "faturamento"
    assert pd.isna(queues.loc[20, "rules_queue"])  # abstenção
    assert list(priorities.columns) == ["priority", "priority_reasons", "declared_urgency"]


def test_hash_da_taxonomia_e_estavel(tmp_path):
    from classifier.config import taxonomy_hash

    path = tmp_path / "taxonomy.yaml"
    path.write_text("version: '1'\n", encoding="utf-8")
    first = taxonomy_hash(path)
    assert first == taxonomy_hash(path) and len(first) == 12
    path.write_text("version: '2'\n", encoding="utf-8")
    assert taxonomy_hash(path) != first


def test_hash_da_taxonomia_ignora_comentarios_mas_nao_regras(tmp_path):
    text = TAXONOMY_PATH.read_text(encoding="utf-8")
    commented = tmp_path / "comentada.yaml"
    commented.write_text("# só um comentário novo\n" + text, encoding="utf-8")
    changed = tmp_path / "regra.yaml"
    changed.write_text(text.replace("min_score: 2", "min_score: 3"), encoding="utf-8")
    assert taxonomy_hash(commented) == taxonomy_hash()
    assert taxonomy_hash(changed) != taxonomy_hash()
