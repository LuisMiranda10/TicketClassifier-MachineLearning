# TicketClassifier: classificação de tickets de atendimento com Machine Learning

Classificador que lê o assunto e o corpo de um ticket e responde:
- **qual time deve atender** (fila);
- **com que prioridade**;
- **se vai direto para a fila** ou passa por triagem humana.

## Resumo

| | |
|---|---|
| **Classes** | 6 filas definidas pela **intenção** do cliente (quem resolve), não pelo produto citado |
| **Modelo** | TF-IDF (palavras + caracteres) → Regressão Logística, em scikit-learn, sem LLM |
| **Resultado no teste** (119 tickets nunca vistos) | macro-F1 **0,84** [IC 95%: 0,75–0,91] |
| **Roteamento automático** | **69%** dos tickets vão direto para a fila com **96%** de acerto; o resto vai para triagem com uma sugestão |
| **Prioridade** | regras transparentes (alta / média / baixa) com o motivo de cada decisão |
| **Entrega** | pacote Python + CLI, API FastAPI em Docker, 175 testes automatizados |

Detalhes: [docs/arquitetura.md](docs/arquitetura.md) (pipeline e diagramas) e
[docs/modelagem.md](docs/modelagem.md) (modelagem e avaliação).

---

## Como rodar

### Docker (recomendado)

Só precisa de Docker. O build instala as dependências travadas e treina o modelo dentro da imagem
(cerca de 10 s, de forma determinística).

```bash
docker build -f api/Dockerfile -t ticket-classifier .
docker run --rm -p 8000:8000 ticket-classifier
```

A API sobe em http://localhost:8000 (documentação interativa em http://localhost:8000/docs).

### Local (treino, avaliação e testes)

Requer [uv](https://docs.astral.sh/uv/).

```bash
make setup      # Python 3.12 + dependências travadas (uv.lock)
make test       # testes automatizados
make train      # seleção de modelo no dev, τ e treino → classifier/models/queue_model.joblib
make evaluate   # avaliação única no teste → classifier/reports/test_metrics.json + figuras
make predict    # classifica os 473 tickets → classifier/reports/predictions.csv
make api        # a mesma API, sem Docker
```

### Testando a API

```bash
curl -s -X POST localhost:8000/classify -H 'Content-Type: application/json' \
  -d '{"subject":"Servidor fora do ar","body":"Nosso servidor na AWS está fora do ar e todos os usuários estão sem acesso."}'
```

Resposta (resumida):

```json
{
  "fila": "infra_cloud",
  "probabilidade": 0.287,
  "rota": "triagem",
  "motivos_triagem": ["baixa_confianca"],
  "prioridade": "alta",
  "motivos_prioridade": ["servico_indisponivel: 'fora do ar'", "impacto_amplo: 'todos os usuarios'"],
  "termos_relevantes": ["servidor", "aws", "acesso"],
  "modelo_id": "0c623ade25d7"
}
```

A fila sugerida está certa, mas a confiança (0,29) fica abaixo de τ (0,33). Então o ticket vai
para triagem com a sugestão e prioridade alta.

Outros endpoints: `GET /health` e `POST /classify/batch` (até 100 tickets).

---

## 1. Os dados

São 473 tickets em português, com assunto e corpo de e-mail e **sem rótulos**. A análise
exploratória ([notebook 01](classifier/notebooks/01_eda.ipynb)) definiu alguns cuidados:

- **Dataset pequeno** (corpo com mediana de 98 palavras, 11% sem assunto): modelos lineares e
  validação cuidadosa.
- **Dados anonimizados** (`<name>`, `<acc_num>`…) e HTML residual: a limpeza troca os marcadores
  por tokens fixos.
- **~11 pares de paráfrases:** ficam sempre do mesmo lado da divisão, senão o modelo "decora" a
  resposta.
- **Respostas do próprio suporte** no meio dos tickets: vão para triagem.
- **46% dos tickets se dizem "urgentes":** a urgência declarada não define a prioridade.

Antes de qualquer análise, 25% dos tickets (119) foram separados como **teste**. Eles ficaram fora
da descoberta, das regras, da rotulação de treino e da escolha do modelo, e foram avaliados uma
única vez, no fim.

## 2. Como as classes foram definidas

**Primeiro, clusterização** (TF-IDF → SVD → KMeans, [notebook 02](classifier/notebooks/02_descoberta.ipynb)).
Os clusters se formam **por produto** ("Dell XPS", "roteador Cisco", "Jira") e misturam pedidos de
times diferentes. "Meu Dell não liga" e "quero trocar meu Dell" caem juntos, mas o primeiro é
suporte técnico e o segundo é pós-venda.

![Intenções por cluster](classifier/reports/figures/descoberta_intencoes_por_cluster.png)

**Decisão: classe = intenção**, porque é ela que decide qual time atende. Os clusters serviram para
entender os temas. O produto muda com o catálogo e fica só como metadado.

| Fila | Atende | Exemplo |
|---|---|---|
| `infra_cloud` | servidores, AWS, banco de dados, rede, roteadores, indisponibilidade | "Servidor AWS fora do ar" |
| `software_acessos` | aplicativos, instalação, login, senha, permissões, e-mail | "Não consigo logar no Jira" |
| `hardware` | defeito ou configuração de aparelhos | "Impressora não conecta ao Wi-Fi" |
| `faturamento` | cobrança incorreta ou duplicada, fatura, assinatura, pagamento | "Cobrança em dobro no Office 365" |
| `pedidos_logistica` | entrega, atraso, troca, devolução, garantia | "Quero trocar o notebook com defeito" |
| `comercial` | cotação, especificações, consultoria e otimização **sem falha ativa** | "Cotação de 20 licenças" |

Os desempates ficam num codebook ([taxonomy.yaml](classifier/configs/taxonomy.yaml)). Por exemplo,
troca de aparelho com defeito vai para `pedidos_logistica`, e cobrança da AWS vai para
`faturamento`.

**Triagem humana é uma rota, não uma classe.** Vai para triagem o ticket com confiança baixa, texto
curto demais ou que é resposta do próprio suporte.

**Rotulação:**
- 100 tickets do dev para treino, amostrados de forma proporcional aos clusters e rotulados à mão
  sem ver previsões;
- o codebook foi esclarecido na primeira passada (v1.0 → v1.1), e 30 rótulos foram revistos;
- os 119 tickets do teste foram rotulados às cegas, com o codebook congelado.

## 3. Como a prioridade é definida

Não há rótulos de prioridade, então ela sai de **regras transparentes**, configuráveis no YAML, e
não de um modelo:

| Prioridade | Quando |
|---|---|
| **alta** | serviço indisponível, impacto amplo ("todos os usuários"), operação parada, segurança ou perda de dados |
| **baixa** | informação, cotação, dúvida, agendamento, pedido de mudança ou consultoria, sem problema ativo |
| **média** | o resto: problema de um usuário ou aparelho, cobrança contestada, troca |

- **"Urgente" não sobe a prioridade sozinho.** Vira só o sinal `urgencia_declarada`, para desempate.
- **Menções que não são problema são ignoradas**, como "sem interrupções" ou "sem nenhum problema".
- **Cada resposta traz o nome da regra** que disparou, para auditoria.
- É uma **proposta inicial**, que precisa ser validada pelo negócio.

Nos 473 tickets, o resultado foi 104 alta, 287 média e 82 baixa. O ajuste das regras está em
[docs/modelagem.md](docs/modelagem.md#ajuste-das-regras-de-prioridade).

## 4. Pipeline

```mermaid
flowchart LR
    A["Tickets"] --> B["Pré-processamento"]
    B --> C["Divisão<br/>dev / teste"]
    C --> D["Clusterização<br/>(descoberta)"]
    D --> E["Taxonomia<br/>+ regras"]
    E --> F["Rotulação"]
    F --> G["Treino +<br/>seleção + τ"]
    G --> H["Avaliação<br/>no teste"]
    H --> I["API"]
    I --> J["Monitoramento"]
    J -.->|"rótulos da triagem"| F
```

Cada etapa está detalhada em [docs/arquitetura.md](docs/arquitetura.md).

**Por que esta abordagem:**
- **Só clusterização** foi descartada como solução: agrupa por produto e não dá probabilidade.
  Serviu para descobrir os temas.
- **Regras de palavras-chave** ficaram como baseline forte e transparente.
- **Supervisionado com rótulos manuais** é a solução: métricas confiáveis, probabilidade por ticket
  e decisão explicável.
- **LLM** ficou de fora por escolha: o objetivo era uma solução leve, reprodutível e auditável.

## 5. Resultados

**Seleção do modelo** (validação cruzada só no dev, 100 tickets):

| Modelo | macro-F1 (média ± desvio) |
|---|---|
| Classe majoritária | 0,08 |
| Regras (palavras-chave) | 0,83 ± 0,07 |
| **Regressão Logística** (escolhida) | 0,80 ± 0,11 |
| LinearSVC calibrado | 0,80 ± 0,10 |

A Regressão Logística empatou com o SVC e foi escolhida por ser mais simples e explicável. O
limiar **τ = 0,33** foi escolhido no dev para que os tickets roteados direto tenham pelo menos 90%
de acerto.

**Avaliação única no teste** (118 tickets com fila + 1 fora de escopo):

| Modelo | macro-F1 [IC 95%] | Acurácia | Diferença para as regras |
|---|---|---|---|
| Classe majoritária | 0,06 | 0,22 | −0,81 |
| Regras (palavras-chave) | 0,87 [0,79; 0,93] | 0,88 | — |
| **Regressão Logística** (oficial) | **0,84 [0,75; 0,91]** | 0,86 | −0,03 [−0,12; +0,07] |
| LinearSVC calibrado | 0,82 [0,72; 0,89] | 0,84 | −0,05 [−0,16; +0,05] |

| | Esperado (dev) | Teste |
|---|---|---|
| Tickets direto para a fila | 61% | **69%** |
| Acerto desses tickets | 90% | **96%** |

| Matriz de confusão (teste) | Cobertura × acurácia (teste) |
|---|---|
| ![Matriz de confusão](classifier/reports/figures/modelo_confusao_teste.png) | ![Cobertura](classifier/reports/figures/modelo_cobertura_teste.png) |

**Leitura:**
- **O modelo generaliza:** o macro-F1 no teste (0,84) não ficou abaixo do dev (0,80), e o τ se
  manteve.
- **Regras e modelo empatam estatisticamente:** o intervalo da diferença contém zero.
- **O τ protege a operação:** dos 17 erros do modelo, 14 foram para triagem.
- **O que o modelo entrega a mais é operacional:** confiança para rotear sozinho a maior parte dos
  tickets, melhora com os rótulos que a triagem gera e dispensa a curadoria manual de listas de
  termos.

**Limitações:**
- Os rótulos do teste foram feitos pela mesma pessoa que definiu a taxonomia e escreveu as regras.
- Com 100 rótulos de treino e de 9 a 28 tickets por fila no teste, as conclusões são de ordem de
  grandeza.
- O modelo ainda aprende produto ("surface" e "dell" pesam para `hardware`).
- As regras de prioridade não foram medidas: faltam rótulos de prioridade.

---

## Avaliação, monitoramento e retreino

### Como avaliar a classificação de novos tickets?

Como as classes foram definidas por nós, o critério de acerto é o **codebook**, a definição escrita
de cada fila. Eu avaliaria de duas formas:

1. **Amostra rotulada:** todo mês, um especialista rotula uma amostra de tickets novos (por
   exemplo, 50) sem ver a previsão, e medimos o acerto geral e por fila. Foi o que fizemos no teste
   deste projeto.
2. **Sinais da operação, sem rótulo:** tickets que os times devolvem ou repassam (o sinal de erro
   mais direto) e correções feitas na triagem.

Se um time recebe com frequência tickets que não são dele, a taxonomia precisa ser revista com o
negócio, não só o modelo.

### Como monitorar a solução? Quais métricas?

Um **painel em Streamlit**, alimentado pelo log que a API já grava a cada predição (sem o texto
bruto, por cuidado com a LGPD), com três métricas:

| Métrica | O que mostra |
|---|---|
| **Accuracy** | acerto do modelo na amostra rotulada por um especialista |
| **Auto-Routed Tickets** | % de tickets enviados direto à fila (confiança ≥ τ) |
| **Retraining Frequency** | quantos retreinos houve e quando; se o intervalo encurta, o modelo está envelhecendo mais rápido |

**Se o desempenho cair, somos alertados** (e-mail ou Slack): por exemplo, accuracy abaixo de 90%
ou Auto-Routed Tickets caindo mais de 10 pontos. O alerta dispara a avaliação de um retreino.

### Haveria retreino? Qual a estratégia? Qual periodicidade?

Sim.
- **Periodicidade:** mensal no início, antecipada por alerta do painel ou mudança de fila. Se o
  modelo ficar estável por alguns meses, o intervalo pode aumentar.
- **Dados:** rótulos da amostra mensal, decisões da triagem (cada ticket resolvido por um atendente
  vira rótulo) e correções de tickets repassados.
- **Estratégia:** o modelo novo só substitui o atual se for igual ou melhor num conjunto de
  referência e nenhuma fila piorar. Antes de assumir, roda em paralelo (shadow mode). Cada versão
  guarda modelo, τ, hash da taxonomia e métricas, para rollback simples.

### Bônus: e se rotulássemos 1% dos dados agora?

1% são **cerca de 5 tickets**, menos do que as 6 filas. Sorteados, deixariam filas sem nenhum
exemplo. Então a questão passa a ser **quais tickets rotular**:

1. **Sementes diversas:** rotular os tickets mais representativos de clusters diferentes, para
   cobrir o máximo de temas.
2. **Active learning:** treinar com as sementes e pedir rótulo, em lotes, para os tickets em que o
   modelo está mais incerto, retreinando a cada lote. Em produção isso já acontece: os tickets
   abaixo de τ vão para a triagem, e a decisão do atendente vira rótulo.
3. **Semi-supervisionado só se ajudar:** pseudo-rótulos (`SelfTrainingClassifier`) ou as regras
   como rótulos fracos entram apenas se superarem, num conjunto rotulado separado, o modelo
   treinado só com rótulos manuais.

---

## O que não funcionou e o que ficou de fora

- **Clusterização como classificador:** agrupa por produto, não por time.
- **Peso extra para o assunto no modelo:** piorou o macro-F1 em 3 a 5 pontos, porque o assunto
  concentra nomes de produto.
- **Codebook v1.0 ambíguo:** a lição é escrever os desempates **antes** de rotular em volume.
- **Rótulo suspeito não corrigido:** só foi achado porque o modelo errou nele; corrigir só esses
  casos inflaria as métricas.
- **Active learning na prática:** a segunda etapa de rotulação guiada pelo modelo foi planejada,
  mas não executada.

## Próximos passos

1. Mais rótulos nas fronteiras em que o modelo erra (alteração em software × comercial; defeito ×
   troca).
2. Rotular a prioridade numa amostra para medir as regras.
3. Implementar o painel em Streamlit e a amostra mensal rotulada.

---

## Estrutura do repositório

```
├── api/                    # FastAPI, Dockerfile multi-stage, testes da API
├── classifier/             # treino, avaliação e inferência
│   ├── configs/            # taxonomia (filas, codebook, regras), parâmetros, stopwords
│   ├── data/               # tickets brutos, divisão dev/teste, rótulos
│   ├── models/             # modelo treinado (gerado por `make train`)
│   ├── notebooks/          # 01 análise exploratória · 02 descoberta
│   ├── reports/            # métricas, predições e figuras
│   └── tests/
├── docs/                   # arquitetura e modelagem
├── Makefile                # todos os comandos
└── pyproject.toml · uv.lock
```

| Módulo | Responsabilidade |
|---|---|
| `preprocessing.py` | limpeza do texto e `TextCleaner` (transformer do scikit-learn) |
| `dataset.py` | carga, quase-duplicatas, divisão dev/teste, rótulos |
| `discovery.py` | clusterização para descoberta dos temas |
| `rules.py` | baseline de palavras-chave (fila) e regras de prioridade |
| `annotation.py` | amostragem e rotulação interativa |
| `model.py` / `train.py` | pipeline, validação cruzada, seleção, τ, treino final |
| `evaluate.py` / `holdout.py` | métricas, bootstrap, figuras, avaliação única no teste |
| `predict.py` | `TicketClassifier`: fila, prioridade, rota e motivos |
| `api/app.py` | endpoints `/health`, `/classify`, `/classify/batch` |
