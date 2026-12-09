import json

import pytest
from fastapi.testclient import TestClient

from api.app import LIMITS, create_app

FATURA = {
    "subject": "Cobrança duplicada",
    "body": "Recebi uma cobrança duplicada na fatura do cartão e quero o estorno do valor.",
}


@pytest.fixture(scope="module")
def log_path(tmp_path_factory):
    return tmp_path_factory.mktemp("logs") / "predictions.jsonl"


@pytest.fixture(scope="module")
def client(tiny_model_path, log_path):
    with TestClient(create_app(model_path=tiny_model_path, log_path=log_path)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["filas"] == ["faturamento", "hardware", "infra_cloud"]
    assert body["tau"] == 0.5 and len(body["modelo_id"]) == 12


def test_classify(client):
    r = client.post("/classify", json=FATURA)
    assert r.status_code == 200
    out = r.json()
    assert out["fila"] == "faturamento" and out["rota"] == "fila"
    assert out["prioridade"] in {"alta", "media", "baixa"}
    assert len(out["top_3"]) == 3 and out["id"]
    for key in ("motivos_triagem", "motivos_prioridade", "termos_relevantes", "versao_taxonomia"):
        assert key in out


def test_classify_sem_assunto(client):
    r = client.post("/classify", json={"body": FATURA["body"]})
    assert r.status_code == 200 and r.json()["fila"] == "faturamento"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"subject": "só assunto"},
        {"body": ""},
        {"body": "   "},
        {"body": "x" * (LIMITS["max_body_chars"] + 1)},
        {"subject": "x" * (LIMITS["max_subject_chars"] + 1), "body": "texto válido aqui"},
        {"body": 123},
    ],
)
def test_entrada_invalida_retorna_422(client, payload):
    assert client.post("/classify", json=payload).status_code == 422


def test_lote_preserva_ordem(client):
    tickets = [
        {"body": "Minha impressora não imprime e atola papel toda vez."},
        FATURA,
        {"subject": "Servidor", "body": "O servidor da AWS está fora do ar com interrupção."},
    ]
    r = client.post("/classify/batch", json={"tickets": tickets})
    assert r.status_code == 200
    assert [x["fila"] for x in r.json()["resultados"]] == [
        "hardware",
        "faturamento",
        "infra_cloud",
    ]


def test_lote_vazio_ou_grande_demais_retorna_422(client):
    assert client.post("/classify/batch", json={"tickets": []}).status_code == 422
    big = {"tickets": [FATURA] * (LIMITS["max_batch_size"] + 1)}
    assert client.post("/classify/batch", json=big).status_code == 422


def test_log_registra_predicao_sem_texto_bruto(client, log_path):
    r = client.post("/classify", json=FATURA)
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    record = next(rec for rec in records if rec["id"] == r.json()["id"])
    assert record["fila"] == "faturamento" and len(record["texto_sha256"]) == 64
    raw = log_path.read_text(encoding="utf-8")
    assert "estorno" not in raw and "Cobrança" not in raw


def test_api_nao_sobe_sem_modelo(tmp_path):
    app = create_app(model_path=tmp_path / "nao_existe.joblib")
    with pytest.raises(FileNotFoundError), TestClient(app):
        pass
