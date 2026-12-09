# Arquitetura da solução

Visão simples de como um ticket vira uma **fila** (quem atende) e uma **prioridade** (quando
atender). São dois momentos: o **treino**, feito uma vez (e refeito no retreino), e a
**inferência**, que roda para cada ticket novo.

## Visão geral

```mermaid
flowchart LR
    A["Tickets brutos<br/>(assunto + corpo)"] --> B["1. Pré-processamento"]
    B --> C["2. Divisão dev / teste"]
    C --> D["3. Descoberta<br/>(clusterização)"]
    D --> E["4. Taxonomia<br/>+ regras"]
    E --> F["5. Rotulação<br/>manual"]
    F --> G["6. Treino e<br/>seleção do modelo"]
    G --> H["7. Avaliação única<br/>no teste"]
    H --> I["8. API<br/>(inferência)"]
    I --> J["9. Monitoramento<br/>e retreino"]
    J -.->|"decisões da triagem<br/>viram rótulos"| F
```

## Etapas do treino

| # | Etapa | O que faz | Onde |
|---|---|---|---|
| 1 | **Pré-processamento** | Remove HTML, troca dados anonimizados (`<name>`, `<acc_num>`…) por tokens fixos, junta assunto + corpo, tira acentos e stopwords (inclusive saudações e assinaturas). Sinaliza respostas do próprio suporte. | `preprocessing.py` |
| 2 | **Divisão dev / teste** | 75% dev e 25% teste, **antes de qualquer análise**. Tickets quase idênticos (paráfrases) ficam sempre do mesmo lado. O teste fica isolado até o fim. | `dataset.py` |
| 3 | **Descoberta** | TF-IDF → redução para 100 dimensões (SVD) → KMeans com k de 4 a 12. O k = 9 foi o mais estável. Resultado: os grupos se formam **por produto** ("Dell XPS", "roteador Cisco"), não por tipo de atendimento. | `discovery.py`, notebook 02 |
| 4 | **Taxonomia + regras** | Com o que a descoberta mostrou, as filas foram definidas por **intenção** (quem resolve). Um YAML guarda filas, critérios, desempates, palavras-chave e regras de prioridade. | `configs/taxonomy.yaml`, `rules.py` |
| 5 | **Rotulação** | 100 tickets do dev, amostrados de forma proporcional aos clusters, rotulados à mão sem ver previsões. | `annotation.py` |
| 6 | **Treino e seleção** | Compara baselines (classe majoritária, regras) com Regressão Logística e LinearSVC, em validação cruzada que respeita as quase-duplicatas. Escolhe o limiar de confiança **τ**. | `model.py`, `train.py` |
| 7 | **Avaliação única** | Mede, uma única vez, o modelo congelado nos 119 tickets do teste: macro-F1, matriz de confusão, intervalos de confiança e roteamento com τ. | `holdout.py`, `evaluate.py` |

Todos os arquivos `.py` ficam em `classifier/`. A API fica em `api/`.

## O modelo, por dentro

Um único `Pipeline` do scikit-learn, o mesmo no treino, na validação e na API:

```mermaid
flowchart LR
    T["assunto + corpo"] --> L["Limpeza<br/>(TextCleaner)"]
    L --> W["TF-IDF de palavras<br/>(1 e 2 palavras)"]
    L --> C["TF-IDF de caracteres<br/>(pedaços de 3 a 5 letras)"]
    W --> M["Regressão Logística<br/>(classes balanceadas)"]
    C --> M
    M --> P["probabilidade<br/>de cada fila"]
```

- **Palavras** capturam termos como "cobrança", "troca", "roteador".
- **Pedaços de caracteres** toleram variações ("cobrança", "cobrado", "cobranças") sem precisar de
  stemming.
- **Regressão Logística** dá probabilidades (usadas no τ) e pesos por termo (explicam a decisão).

## Inferência: o caminho de um ticket novo

```mermaid
flowchart TD
    N["Ticket novo<br/>POST /classify"] --> V{"Entrada válida?"}
    V -->|não| E422["HTTP 422"]
    V -->|sim| PRE["Limpeza"]
    PRE --> MOD["Modelo: fila mais provável<br/>+ probabilidade"]
    PRE --> PRI["Regras de prioridade<br/>alta / média / baixa + motivos"]
    PRE --> FLAG["Sinalizações:<br/>resposta do suporte? texto curto?"]
    MOD --> R{"probabilidade ≥ τ<br/>e sem sinalização?"}
    FLAG --> R
    R -->|sim| Q["Vai direto para a fila"]
    R -->|não| TRI["Triagem humana<br/>(com a fila sugerida e o motivo)"]
    Q --> LOG["Log da predição<br/>(sem o texto: LGPD)"]
    TRI --> LOG
    PRI --> LOG
```

No teste, **69%** dos tickets foram direto para a fila com **96%** de acerto. O restante foi para
triagem.

## Como as peças se organizam no repositório

```mermaid
flowchart LR
    subgraph classifier["classifier/ (treino)"]
        CFG["configs/<br/>taxonomia, parâmetros"]
        DATA["data/<br/>tickets, divisão, rótulos"]
        CODE["código Python<br/>(pré-processamento → avaliação)"]
        MODEL["models/<br/>queue_model.joblib"]
        REP["reports/<br/>métricas e figuras"]
    end
    subgraph api["api/ (serviço)"]
        APP["app.py<br/>FastAPI"]
        DOCK["Dockerfile<br/>multi-stage"]
    end
    CFG --> CODE
    DATA --> CODE
    CODE --> MODEL
    CODE --> REP
    MODEL --> APP
    CFG --> APP
    APP --> DOCK
```

- `classifier/` treina e avalia. `make train` gera o modelo; `make evaluate` mede no teste.
- `api/` só **usa** o modelo pronto: carrega `queue_model.joblib` uma vez e responde às requisições.
- O modelo guarda o hash da taxonomia com que foi treinado: se a taxonomia mudar sem retreino, a API
  se recusa a subir.

## Ciclo de vida em produção

```mermaid
flowchart LR
    API["API classifica"] --> MON["Painel Streamlit<br/>Accuracy, Auto-Routed Tickets,<br/>Retraining Frequency"]
    MON -->|"alerta ou<br/>agenda mensal"| RET["Retreino com<br/>rótulos acumulados"]
    TRI["Triagem e<br/>reatribuições"] -->|"novos rótulos"| RET
    RET --> CMP{"Desafiante melhor<br/>que o atual?"}
    CMP -->|sim| API
    CMP -->|não| KEEP["Mantém o modelo atual"]
```

O detalhe de cada indicador e da estratégia de retreino está no [README](../README.md#avaliação-monitoramento-e-retreino).
