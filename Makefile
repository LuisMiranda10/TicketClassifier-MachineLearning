.PHONY: setup lint format test split discover rules sample annotate review labels train evaluate predict api docker-build docker-run notebooks

MODEL := classifier/models/queue_model.joblib
# Porta da API no host: `make api PORT=8001`, `make docker-run PORT=8080`.
PORT ?= 8000
CODE := classifier api

setup:  ## Instala Python 3.12 e todas as dependências (incluindo API e ferramentas de dev)
	uv python install 3.12
	uv sync --extra api

lint:  ## Checa estilo e erros comuns
	uv run ruff check $(CODE)

format:  ## Formata o código
	uv run ruff format $(CODE)
	uv run ruff check --fix $(CODE)

test:  ## Roda os testes do classificador e da API
	uv run pytest

# --- classifier: dados, rotulação, treino e avaliação -------------------------------------------

split:  ## Divide os tickets em dev/teste (classifier/data/splits.csv), de forma determinística
	uv run ticket-classifier split

discover:  ## Descoberta de temas no dev: varredura de k e clusters
	uv run ticket-classifier discover

rules:  ## Aplica as regras de fila e prioridade no dev (cobertura e distribuição)
	uv run ticket-classifier rules

sample:  ## Amostra da etapa A do dev para rotulação (classifier/data/labels/dev_sample_A.csv)
	uv run ticket-classifier sample

annotate:  ## Sessão interativa de anotação do lote A (salva a cada resposta; pode retomar)
	uv run ticket-classifier annotate --batch A

review:  ## Revisa os rótulos do lote A com o codebook atual (Enter mantém; pode retomar)
	uv run ticket-classifier review --batch A

labels:  ## Progresso da anotação e contagem por fila
	uv run ticket-classifier labels

train:  ## Seleção de modelo no dev (CV), τ e treino final (modelo + reports/dev_metrics.json)
	uv run ticket-classifier train

$(MODEL):
	uv run ticket-classifier train

evaluate: $(MODEL)  ## Avaliação única no teste rotulado (reports/test_metrics.json + figuras)
	uv run ticket-classifier evaluate

predict: $(MODEL)  ## Classifica os 473 tickets (classifier/reports/predictions.csv)
	uv run ticket-classifier predict

notebooks:  ## Executa todos os notebooks de análise
	for nb in classifier/notebooks/*.ipynb; do uv run jupyter nbconvert --to notebook --execute --inplace $$nb; done

# --- api ----------------------------------------------------------------------------------------

api: $(MODEL)  ## Sobe a API local em http://localhost:$(PORT) (docs em /docs)
	PREDICTIONS_LOG=api/logs/predictions.jsonl uv run uvicorn api.app:app --port $(PORT)

docker-build:  ## Imagem Docker da API, multi-stage (treina o modelo dentro do build)
	docker build -f api/Dockerfile -t ticket-classifier .

docker-run:  ## Roda a imagem da API em http://localhost:$(PORT)
	docker run --rm -p $(PORT):8000 ticket-classifier
