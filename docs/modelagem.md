# Modelagem e seleção (só dev)

`make train` reproduz tudo abaixo de forma determinística. O teste não é lido nesta etapa:
`load_training_data` falha se algum ticket do teste aparecer.

## Configuração

- **Dados:** 100 tickets do dev rotulados na etapa A (codebook v1.1).

  | Fila | Tickets |
  |---|---|
  | infra_cloud | 30 |
  | software_acessos | 19 |
  | hardware | 18 |
  | comercial | 13 |
  | faturamento | 10 |
  | pedidos_logistica | 10 |

- **Pipeline:** `TextCleaner` → TF-IDF de palavras 1-2 (sem acentos, sem stopwords) [+ TF-IDF
  de caracteres 3-5 dentro das palavras] → classificador linear com
  `class_weight="balanced"`. O mesmo objeto roda no treino, no CV e na inferência.
- **Modelos:**
  - Regressão Logística (principal: probabilidades nativas, coeficientes explicáveis);
  - LinearSVC dentro de `CalibratedClassifierCV` (sigmoid), para ter probabilidades.
- **Baselines:** classe majoritária (`DummyClassifier`) e as regras de palavras-chave, avaliados
  **nas mesmas dobras e com a mesma métrica**. Uma abstenção das regras conta como erro.
- **Validação:** `StratifiedGroupKFold` com 5 dobras (grupos = quase-duplicatas), repetido 3×
  com seeds diferentes, totalizando 15 dobras.
  - Métrica: macro-F1 sobre as 6 filas.
  - `GridSearchCV` com C ∈ {0,1; 1; 10} × com/sem n-gramas de caracteres.

## Resultados (validação cruzada no dev)

| Modelo | macro-F1 (média ± desvio entre dobras) |
|---|---|
| Classe majoritária | 0,077 ± 0,002 |
| Regras (palavras-chave) | 0,829 ± 0,065 |
| **Regressão Logística** (C=1, + caracteres) | **0,803 ± 0,107** |
| LinearSVC calibrado (C=0,1, + caracteres) | 0,802 ± 0,098 |

- **Escolhido: Regressão Logística.** Empata com o LinearSVC; o empate favorece o modelo mais
  simples e explicável.
- **Previsões out-of-fold:** macro-F1 0,804; acurácia 0,80.

| Fila | F1 out-of-fold |
|---|---|
| faturamento | 0,95 |
| comercial | 0,86 |
| infra_cloud | 0,85 |
| pedidos_logistica | 0,73 |
| hardware | 0,72 |
| software_acessos | 0,72 |

- **Limiar τ = 0,33:** 61% dos tickets são roteados automaticamente com 90% de acerto (a meta);
  os outros 39% vão para triagem humana. Com τ = 0, 100% seriam roteados com 80% de acerto.

Figuras em `classifier/reports/figures/`:

- `modelo_comparacao_dev.png`
- `modelo_cobertura_dev.png`
- `modelo_confusao_dev.png`

O grid completo, as métricas por fila, os termos de cada fila e os erros out-of-fold estão em
`classifier/reports/dev_metrics.json`.

### Leitura

1. **Modelo e regras empatam no dev, dentro do desvio.** Esse número favorece as regras: elas
   foram ajustadas olhando tickets do dev, e os padrões revisados na rotulação vieram da
   comparação com elas. A comparação justa é no teste, rotulado às cegas com o codebook
   congelado.
2. **O que o modelo entrega e as regras não:**
   - **probabilidade calibrável**, que permite trocar cobertura por precisão com τ e mandar o
     resto para triagem;
   - melhora com mais rótulos;
   - manutenção sem curadoria manual de listas de termos.
3. **Os erros ficam nas fronteiras ambíguas do codebook:**
   - hardware ↔ pedidos_logistica (defeito × troca);
   - software_acessos ↔ infra_cloud (falha de app × falha de serviço).

   São as fronteiras que geraram mais mudanças na revisão da rotulação.
4. **O modelo ainda aprende produto:** os termos de `hardware` são `surface`, `dell`, `xps`.
   Com 18 exemplos, o modelo associa a fila ao produto mais frequente. É um risco de
   generalização para produtos novos; mais rótulos (ex.: decisões da triagem em produção) devem reduzi-lo.
5. **Variância alta** (desvio ~0,1 entre dobras): com ~20 tickets por dobra, um ou dois erros
   mudam muito o macro-F1. As conclusões são de ordem de grandeza.

## O que não funcionou

- **Canal TF-IDF separado para o assunto.** A hipótese era repetir o peso dobrado que as regras
  dão ao assunto. O resultado piorou o macro-F1 em 3 a 5 pontos em todas as configurações. Os
  assuntos concentram nomes de produto e reforçam justamente o sinal que a taxonomia por
  intenção quer evitar. Não entrou no pipeline.
- **C maior ou menor:** quase sem efeito (variação < 0,03). O ganho consistente vem dos
  n-gramas de caracteres (+0,03 a +0,05).

## Rótulo suspeito não corrigido

A análise de erros apontou o ticket 1716 (impressora Canon offline, rotulado `infra_cloud`);
pelo codebook v1.1, seria `hardware`.

- **Não foi corrigido.** Corrigir só os rótulos em que o modelo erra empurraria os rótulos na
  direção do modelo e inflaria o CV.
- Fica como ruído conhecido de rotulação (1 de 100).

## Modelo congelado

- **Modelo final:** a Regressão Logística acima, treinada nos 100 tickets do dev rotulado. Sai
  de `make train` como `classifier/models/queue_model.joblib`, junto com τ, versão e hash da
  taxonomia.
- **Sem retreino a partir daqui:** a etapa B de active learning foi dispensada, então o passo
  seguinte foi a avaliação única no teste (abaixo).
- **Filas pequenas:** as 6 filas foram mantidas apesar de `faturamento` e `pedidos_logistica`
  terem 10 exemplos, abaixo dos 12 previstos na regra de fusão. O CV do dev mostrou as duas
  aprendíveis (F1 out-of-fold de 0,95 e 0,73), e fundir `pedidos_logistica` em `hardware`
  desfaria o critério de rotular pela intenção, não pelo produto.

## Ajuste das regras de prioridade

A primeira versão das regras errava em casos de teste escritos à mão. Nos tickets reais, marcava
como alta "interrupções no meu fluxo de trabalho" e deixava como média pedidos de otimização sem
problema algum. Os padrões novos vieram desses casos e da revisão dos tickets do dev; o teste não
foi usado.

| | Antes | Depois |
|---|---|---|
| Casos que motivaram o ajuste (9) | 6 certos | 9 certos |
| Casos de controle escritos antes do ajuste, inclusive os que não podem mudar (17) | 8 certos | 17 certos |
| Tickets com prioridade diferente (dos 473) | — | 49 |

Um caso de controle ("fui cobrado em duplicidade") falhou na primeira versão e virou a regra
`cobranca_contestada`, então o controle não é totalmente independente. O modelo de fila não muda:
fila, probabilidade e rota saem idênticas nos 473 tickets.

## Avaliação única no teste

`make evaluate` reproduz tudo abaixo (`classifier/reports/test_metrics.json`, com os erros do
modelo, e `classifier/reports/figures/modelo_*_teste.png`). O comando recusa avaliar outro modelo
ou rótulos alterados no mesmo teste; repetir com o mesmo modelo e os mesmos rótulos só reproduz o
resultado.

A avaliação não refaz a busca do dev: usa o arquivo congelado do modelo e confere os metadados
dele. O tipo e os hiperparâmetros têm de descrever o pipeline salvo, e as filas e os tickets por
fila têm de bater com o dev rotulado. O LinearSVC da comparação é treinado no dev com a
configuração que o `make train` gravou no mesmo arquivo.

- **Reexecuções com `--force` (4), sem mudança de modelo:**
  1. o pacote mudou de nome na reorganização do código, e o arquivo do modelo guarda o caminho
     dos módulos;
  2. o hash da taxonomia passou a ser calculado sobre o conteúdo (comentários não contam), e o
     arquivo do modelo ficou reproduzível: o TF-IDF guardava um endereço de memória;
  3. as regras de prioridade foram ajustadas na taxonomia. O hash dela mudou, e com ele o
     arquivo do modelo (`modelo_id` 23107aefeb57 → 6a1e64b48a1a). As filas e os pesos do modelo
     não mudaram, e a fila prevista pelo baseline de regras ficou igual em todos os tickets
     rotulados;
  4. a avaliação deixou de refazer a busca do dev. O arquivo do modelo passou a guardar a
     configuração de cada tipo de modelo, e o `modelo_id` mudou (6a1e64b48a1a → 0c623ade25d7).
     Os pesos, o vocabulário e o τ não mudaram.

  Nas quatro, as predições de fila dos 473 tickets e todas as métricas do teste saíram idênticas. Nada no
  modelo, no τ ou nos rótulos mudou. Agora dois `make train` geram o mesmo arquivo e o mesmo
  `modelo_id`.

- **Dados:** os 119 tickets do teste (25%), isolados desde a divisão. São 118 com fila e 1
  `fora_escopo`.
- **Rotulação do teste:**
  - Usou o codebook v1.1 congelado e as decisões do dev como precedente nos casos de fronteira.
  - Rotulou às cegas: só assunto e corpo, sem previsão do modelo nem das regras.
  - 20 rótulos ficaram marcados como dúvida, com nota.
  - **Limitação:** quem rotulou o teste também redigiu as palavras-chave das regras. A avaliação
    mede a concordância com o codebook como foi interpretado, não com um anotador independente.
- **Candidatos:**
  - classe majoritária (ajustada no dev);
  - regras de palavras-chave;
  - **Regressão Logística congelada** (oficial, escolhida no dev antes de o teste ser rotulado);
  - LinearSVC calibrado (melhor configuração do dev, treinado no dev), por transparência.
- **Intervalos de 95%:** bootstrap pareado (as mesmas 2.000 reamostragens para todos os modelos)
  sobre os 109 grupos de quase-duplicatas, para que paráfrases do mesmo ticket não contem como
  evidências independentes.

| Modelo | macro-F1 | acurácia | κ | Δ macro-F1 vs regras |
|---|---|---|---|---|
| Classe majoritária | 0,06 [0,04; 0,08] | 0,22 | 0,00 | −0,81 [−0,87; −0,73] |
| Regras (palavras-chave) | 0,87 [0,79; 0,93] | 0,88 | 0,85 | — |
| **Regressão Logística** (oficial) | **0,84 [0,75; 0,91]** | 0,86 | 0,82 | −0,03 [−0,12; +0,07] |
| LinearSVC calibrado | 0,82 [0,72; 0,89] | 0,84 | 0,80 | −0,05 [−0,16; +0,05] |

| Fila (modelo oficial) | F1 [IC 95%] | Precisão | Recall | Tickets |
|---|---|---|---|---|
| infra_cloud | 0,94 [0,86; 1,00] | 0,93 | 0,96 | 26 |
| faturamento | 0,92 [0,80; 1,00] | 1,00 | 0,86 | 14 |
| software_acessos | 0,88 [0,75; 0,97] | 1,00 | 0,79 | 28 |
| hardware | 0,81 [0,68; 0,92] | 0,77 | 0,86 | 28 |
| comercial | 0,76 [0,53; 0,94] | 0,69 | 0,85 | 13 |
| pedidos_logistica | 0,74 [0,40; 0,93] | 0,70 | 0,78 | 9 |

**Roteamento como em produção** (τ = 0,33 escolhido no dev, mais as sinalizações):

| | Dev (out-of-fold, esperado) | Teste |
|---|---|---|
| Direto para a fila | 61% | **69%** (81 tickets) |
| Acerto dos roteados | 90% | **96%** |

- Os 37 tickets restantes vão para triagem por baixa confiança. A fila sugerida acerta 62% deles.
- O ticket `fora_escopo` (1052, resposta do suporte) foi para triagem, sinalizado como
  `resposta_do_suporte`.

### Leitura

1. **O modelo generaliza.** O macro-F1 no teste é 0,84, contra 0,80 no CV do dev, e o τ escolhido
   no dev se transfere: os tickets roteados têm 96% de acerto, acima da meta de 90%.
2. **Regras e modelo empatam.** A diferença é −0,03, com intervalo de −0,12 a +0,07, que contém
   zero: 118 tickets não separam os dois. Esse empate ainda favorece as regras, porque quem rotulou
   o teste também escreveu as palavras-chave. As regras acertam 15 dos 17
   erros do modelo.
3. **Onde o modelo erra (17 tickets):**
   - **3 erros seriam roteados direto para a fila errada**, e os 3 têm rótulo marcado como dúvida
     (upgrade de RAM ×2 e tela azul após atualização do Windows). Os erros que passam de τ estão
     onde o próprio rótulo é discutível.
   - **Os outros 14 vão para triagem:** o τ cumpre o papel de barrar os casos difíceis.
   - **"Solicitação de alteração" em software vira `comercial`** (permissões do Jira ×2,
     configuração de e-mail). Com 100 rótulos, o modelo associou o vocabulário de pedido de
     mudança à consultoria.
   - **Aparelho com defeito comprado na loja vira `pedidos_logistica`** (3 casos): o modelo
     aprendeu "comprei na sua loja" como sinal de pós-venda.
4. **Filas pequenas, intervalos largos.** `pedidos_logistica` (9 tickets) tem F1 entre 0,40 e
   0,93; `comercial` (13), entre 0,53 e 0,94.
5. **Sem os 20 rótulos em dúvida,** o macro-F1 sobe para 0,88 no modelo e 0,92 nas regras.

### Conclusão

- **Com 100 rótulos, regras bem curadas acertam tanto quanto o modelo.**
- **O que o modelo entrega a mais é operacional:**
  - confiança calibrada, que põe 69% dos tickets direto na fila com 96% de acerto e manda o resto
    para triagem com uma sugestão;
  - melhora com os rótulos que a própria triagem produz;
  - dispensa a curadoria manual de listas de termos.
- **Próximos passos,** a validar com tickets novos e não com este teste, que já foi usado:
  - mais rótulos nas fronteiras que o modelo erra;
  - usar a concordância entre modelo e regras como sinal extra de roteamento;
  - usar as regras como features do modelo.
