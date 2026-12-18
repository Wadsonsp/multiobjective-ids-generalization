# Passo 5 — Referência com os 37 atributos

**Sobre o nome.** Desde 17/12/2026 este passo é a "referência com os 37 atributos". O nome
"linha de base", que ele tinha até então, passou a ser o da solução de 3 atributos escolhida no
Passo 6 (decisões 19 e 20 do `ORIENTACOES.md`). Nos trechos escritos antes da execução, de
"Pergunta" a "Previsto", "linha de base" ainda quer dizer esta referência. A pasta e os
arquivos mantêm o nome antigo.

## Pergunta

Quanto a linha de base, com todos os atributos, atinge nos três objetivos?

## O que foi feito

A linha de base é o classificador treinado com os 37 atributos, sem NSGA-II e sem seleção.
Ela é o ponto de partida: os resultados do NSGA-II serão comparados com ela.

O mesmo classificador é treinado em quatro cenários, com o treino balanceado do Passo 4 e a
seed 42:

| Cenário | Treina com | Registros no treino | Serve para |
|---|---|---|---|
| A | UNSW, ToN e CIC | 155.928 | Desempenho e custo |
| B | ToN e CIC | 103.952 | Generalização: medido no UNSW, que ele não viu |
| C | UNSW e CIC | 103.952 | Generalização: medido no ToN, que ele não viu |
| D | UNSW e ToN | 103.952 | Generalização: medido no CIC, que ele não viu |

Os cenários B, C e D não sorteiam registros novos: usam o arquivo do Passo 4 sem as linhas do
dataset que fica de fora.

Cada cenário é medido na validação dos três datasets (Passo 3). O teste não é lido.

Só uma parte dessas medidas entra nos objetivos: o cenário A nas três validações
(desempenho) e os cenários B, C e D, cada um na validação do dataset que ficou de fora
(generalização). As outras medidas dos cenários B, C e D, nos dois datasets que eles
conhecem, servem só de controle: mostram se treinar com um dataset a menos muda o resultado.

Como rodar: `python passos/p05_linha_de_base/executar.py`

## Por que quatro cenários

- **Desempenho** pergunta quão bem o modelo detecta em domínios que ele conhece. O treino tem
  os três datasets: cenário A.
- **Generalização** pergunta quão bem o modelo detecta em um domínio que ele nunca viu. O
  dataset medido não pode ter nenhum registro no treino. Como são três datasets, são três cenários.

Não dá para medir generalização com o cenário A, porque ele já viu registros dos três
datasets.

## Dois termos usados em toda a nota

| Termo | O que quer dizer | Onde é medido |
|---|---|---|
| **Dataset conhecido** | O treino do cenário tem registros de treino desse dataset | Na validação desse dataset |
| **Dataset não conhecido** | O treino do cenário não tem nenhum registro desse dataset | Na validação desse dataset |

Neste projeto, cada dataset é tratado como um domínio: "domínio conhecido" e "dataset
conhecido" são a mesma coisa. "Conhecido" e "não conhecido" falam do dataset, e não dos registros medidos. **Toda medida deste
passo é feita na validação**, em registros que não estão no treino. A única exceção, sempre
avisada, é a conferência "nos próprios registros de treino", que serve para ver o quanto a
árvore se ajusta ao treino.

Nos arquivos de resultado ficaram os nomes antigos: as colunas `no_treino`,
`recall_com_o_dataset_no_treino` e `recall_com_o_dataset_fora_do_treino` e a chave
`no_treino_com_um_dataset_a_menos` querem dizer "dataset conhecido" e "dataset não conhecido".
Mudar esses nomes exige gerar os arquivos de novo na máquina dos dados.

Exemplo, com o UNSW: o cenário A treina com UNSW, ToN e CIC e é medido na validação do UNSW;
ali o UNSW é um dataset conhecido. O cenário B treina só com ToN e CIC e é medido na mesma
validação do UNSW; ali o UNSW é um dataset não conhecido.

## Os três objetivos

| Objetivo | Número da linha de base |
|---|---|
| Desempenho | Média, entre os três datasets, do erro do cenário A na validação de cada um |
| Generalização | Média, entre os três datasets, do erro do cenário que não viu aquele dataset |
| Custo | Tempo de inferência do cenário A, em microssegundos por registro. Desde 08/12/2026 o custo inclui também o número de atributos (`ORIENTACOES.md`, decisão 17) |

O erro é calculado de três formas, lado a lado: 1 − acurácia, 1 − acurácia balanceada e
1 − F1-macro. Nenhuma delas foi escolhida como o erro do projeto. Qual guia o NSGA-II é
decisão dos orientadores, com os números na mão.

## O que é medido

- **Em cada validação:** recall de ataque, recall de benigno, precisão, acurácia, acurácia
  balanceada, F1-macro e MCC. As fórmulas estão em `ids/metricas.py`.
- **Referências sem modelo:** responder sempre "benigno" e responder sempre "ataque". A
  **melhor resposta fixa** de cada métrica é o maior valor entre as duas. Exemplo: na
  acurácia, é a resposta da classe mais frequente, "benigno" no UNSW e no CIC e "ataque" no
  ToN. Ela é escolhida conhecendo a proporção do dataset medido, e não é um piso para toda
  métrica: no F1-macro, um chute ao acaso pode ficar acima dela. Por isso as tabelas trazem
  também o valor esperado de dois chutes: cara ou coroa, e chute na proporção de ataques.
- **Nos próprios registros de treino:** as mesmas métricas, para ver o quanto o modelo se
  ajusta ao treino.
- **Por tipo de ataque:** o recall de cada tipo na validação, com o dataset conhecido e com o
  dataset não conhecido. No gráfico entram os tipos com 30 registros ou mais na validação.
- **Custo:** tempo para classificar 65.536 registros da validação (partes iguais dos três
  datasets, os mesmos para todos os cenários), em lotes de 4.096, com 2 aquecimentos e 7
  repetições. Fica a mediana.
- **Tamanho da árvore:** profundidade, folhas e nós.

## O classificador é uma peça trocável

O script pede o modelo pelo nome a `ids/modelos.py` e só usa dele `fit` e `predict`. Os dados,
os cenários, as métricas e os gráficos são os mesmos para qualquer modelo. Cada modelo grava
os resultados na própria pasta (`resultados/arvore/`, `figuras/arvore/`).

Nesta rodada o modelo é a árvore de decisão. Quando a MLP entrar, ela usa este mesmo script,
e as duas linhas de base saem comparáveis.

## Decisões deste passo

| Decisão | Motivo | Situação |
|---|---|---|
| Quatro cenários; na generalização, o dataset medido não tem nenhum registro no treino | É o que separa domínio conhecido de domínio não conhecido | Minha, a confirmar |
| Só treino e validação | O teste é lido uma única vez, no fim | Protocolo do projeto |
| Métrica por dataset e depois a média | A validação do CIC é 37 vezes maior que a do UNSW; juntando tudo, o CIC decidiria a nota | Minha, a confirmar |
| Acurácia, acurácia balanceada e F1-macro lado a lado nas tabelas, cada uma com a melhor resposta fixa, sem modelo. Das três, o gráfico b mostra a acurácia e o F1-macro; as barras da linha de base mostram só o F1-macro, e a acurácia fica na tabela acadêmica | A acurácia balanceada ainda não foi tratada com os orientadores. Nenhuma métrica é eleita como o erro antes da decisão deles | A decidir com os orientadores |
| Árvore com a configuração padrão, sem limite de profundidade | Não cria um parâmetro a justificar. A profundidade fica registrada | Minha, a confirmar |
| Mínimo de 30 registros para um tipo entrar no gráfico por tipo | Com poucos registros, o recall de um tipo não tem significado | Minha, a confirmar |
| Custo medido pelo tempo de inferência | É o custo de um IDS em operação | Minha, a confirmar. Desde 08/12/2026 o custo inclui também o número de atributos (`ORIENTACOES.md`, decisão 17) |

## Previsto

Escrito antes de rodar.

**Eu não prevejo os valores das métricas do modelo.** Só rodando para saber, e inventar um
número aqui não ajudaria.

**O que é exato, porque depende só das contagens do Passo 3:**

| Dataset | Validação | Sempre benigno: acurácia | Sempre benigno: F1-macro | Sempre benigno: acurácia balanceada | Sempre ataque: acurácia | Sempre ataque: F1-macro |
|---|---|---|---|---|---|---|
| UNSW | 35.537 | 0,843 | 0,457 | 0,500 | 0,157 | 0,135 |
| ToN | 370.722 | 0,246 | 0,197 | 0,500 | 0,754 | 0,430 |
| CIC | 1.327.236 | 0,939 | 0,484 | 0,500 | 0,061 | 0,058 |

- Cenário A treina com 155.928 registros; B, C e D, com 103.952 cada.
- No gráfico por tipo entram 25 dos 32 tipos. Ficam de fora, por terem menos de 30 registros
  na validação: `dos attacks-slowloris` (28), `backdoor` do ToN (21), `brute force -xss` (21),
  `worms` (8), `sql injection` (7), `ftp-bruteforce` (3) e `dos attacks-slowhttptest` (2).

**O que eu espero, sem valor:**

- Com o dataset conhecido, a árvore deve ficar bem acima da referência sem modelo.
- Com o dataset não conhecido, o resultado deve ser pior. O tamanho dessa queda é o que o
  passo mede.
- Nos próprios registros de treino, a árvore sem limite de profundidade deve acertar quase tudo. Se a
  validação ficar bem abaixo do treino, a árvore decorou.

## Obtido

Executado em 07/12/2026 na máquina onde estão os dados (commit `e70e711`). Os números são os
de `resultados/arvore/p05_resumo.json` e `resultados/arvore/p05_metricas.csv`.

**Ajustes de apresentação, em 07/12/2026.** Os rótulos "no treino" e "fora do treino" foram
trocados por "dataset conhecido" e "dataset não conhecido", porque "fora do treino" podia ser lido
como "na validação". Depois, "dataset não visto" passou a "dataset não conhecido", que
é o oposto direto de "dataset conhecido"; na literatura em inglês, o termo é "unseen". A acurácia balanceada ainda não foi tratada com
os orientadores. Por isso ela deixou de ser o número de destaque: as tabelas desta nota mostram
a acurácia, a acurácia balanceada e o F1-macro lado a lado, cada uma com a melhor resposta
fixa, sem modelo. Na noite do mesmo dia, a acurácia balanceada saiu de todos os gráficos e
ficou só nas tabelas. Nenhum número medido mudou: o resumo e as figuras foram refeitos a partir dos
resultados gravados, com `python passos/p05_linha_de_base/executar.py --redesenhar`. A figura
das duas métricas foi incorporada à figura b, e a do custo passou a se chamar `p05_e_custo`.

**As tabelas abaixo são escritas pelo script, e não digitadas.** Ficam também em
`resultados/arvore/p05_tabelas.md`. Um teste (`tests/test_nota_p05.py`) confere que todo número
citado no restante desta nota existe nos arquivos de resultado.

<!-- tabelas-arvore:inicio -->
**Modelo:** árvore de decisão (DecisionTreeClassifier do scikit-learn, configuração padrão, sem limite de profundidade). Parâmetros, lidos do próprio modelo: `criterion=gini, splitter=best, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, class_weight=None, ccp_alpha=0.0, random_state=42`.

**A referência com os 37 atributos nas três métricas** (média dos três datasets, na validação):

|  | Acurácia | Acurácia balanceada | F1-macro |
|---|---|---|---|
| Dataset conhecido, treino com os três datasets (cenário A) | 0,927 | 0,928 | 0,853 |
| Dataset conhecido, treino com dois datasets (média de 6 medidas) | 0,928 | 0,929 | 0,854 |
| Dataset não conhecido | 0,567 | 0,406 | 0,383 |
| Melhor resposta fixa, sem modelo (média das três, uma por dataset) | 0,845 | 0,500 | 0,457 |
| Erro de desempenho (1 − a métrica, com o dataset conhecido) | 0,073 | 0,072 | 0,147 |
| Erro de generalização (1 − a métrica, com o dataset não conhecido) | 0,433 | 0,594 | 0,617 |

**Custo:** 0,272 microssegundo por registro (mínimo 0,243 e máximo 0,484, em 65.536 registros).

**Dataset por dataset, com a melhor resposta fixa de cada métrica:**

| Dataset | Métrica | Dataset conhecido (cenário A) | Dataset não conhecido | Melhor resposta fixa |
|---|---|---|---|---|
| UNSW | Acurácia | 0,967 | 0,731 | 0,843 (sempre benigno) |
| UNSW | Acurácia balanceada | 0,963 | 0,460 | 0,500 |
| UNSW | F1-macro | 0,941 | 0,457 | 0,457 (sempre benigno) |
| ToN | Acurácia | 0,942 | 0,267 | 0,754 (sempre ataque) |
| ToN | Acurácia balanceada | 0,942 | 0,352 | 0,500 |
| ToN | F1-macro | 0,925 | 0,267 | 0,430 (sempre ataque) |
| CIC | Acurácia | 0,872 | 0,704 | 0,939 (sempre benigno) |
| CIC | Acurácia balanceada | 0,879 | 0,405 | 0,500 |
| CIC | F1-macro | 0,694 | 0,426 | 0,484 (sempre benigno) |

**Dataset conhecido (cenário A), medido na validação:**

| Dataset | Recall de ataque | Recall de benigno | Precisão | Acurácia | Acurácia balanceada | F1-macro | MCC |
|---|---|---|---|---|---|---|---|
| UNSW | 0,958 | 0,969 | 0,851 | 0,967 | 0,963 | 0,941 | 0,884 |
| ToN | 0,942 | 0,941 | 0,980 | 0,942 | 0,942 | 0,925 | 0,852 |
| CIC | 0,887 | 0,871 | 0,311 | 0,872 | 0,879 | 0,694 | 0,479 |
| Média | 0,929 | 0,927 | 0,714 | 0,927 | 0,928 | 0,853 | 0,738 |

**Dataset não conhecido, medido na validação:**

| Dataset medido | Cenário | Recall de ataque | Recall de benigno | Precisão | Acurácia | Acurácia balanceada | F1-macro | MCC |
|---|---|---|---|---|---|---|---|---|
| UNSW | B | 0,066 | 0,854 | 0,078 | 0,731 | 0,460 | 0,457 | −0,085 |
| ToN | C | 0,184 | 0,520 | 0,541 | 0,267 | 0,352 | 0,267 | −0,291 |
| CIC | D | 0,065 | 0,746 | 0,016 | 0,704 | 0,405 | 0,426 | −0,106 |
| Média |  | 0,105 | 0,707 | 0,212 | 0,567 | 0,406 | 0,383 | −0,161 |

**Matriz de confusão na validação** (ataque é a classe positiva). A taxa de alarme falso é a parte dos benignos que virou alarme; a última coluna é a parte dos alarmes que era falsa:

| Dataset | Situação | Cenário | Ataques detectados | Ataques que passaram | Benignos acertados | Alarmes falsos | Taxa de alarme falso | Alarmes falsos em cada 1.000 alarmes |
|---|---|---|---|---|---|---|---|---|
| UNSW | conhecido | A | 5.334 | 235 | 29.037 | 931 | 3,1 % | 149 |
| UNSW | não conhecido | B | 368 | 5.201 | 25.592 | 4.376 | 14,6 % | 922 |
| ToN | conhecido | A | 263.431 | 16.133 | 85.775 | 5.383 | 5,9 % | 20 |
| ToN | não conhecido | C | 51.431 | 228.133 | 47.444 | 43.714 | 48,0 % | 459 |
| CIC | conhecido | A | 72.247 | 9.212 | 1.085.383 | 160.394 | 12,9 % | 689 |
| CIC | não conhecido | D | 5.298 | 76.161 | 928.829 | 316.948 | 25,4 % | 984 |

**Referências sem modelo, em cada dataset.** As duas respostas fixas são medidas na validação. Os dois chutes são valores esperados, calculados só com a proporção de ataques do dataset:

| Dataset | Ataques na validação | Referência | Acurácia | Acurácia balanceada | F1-macro | MCC |
|---|---|---|---|---|---|---|
| UNSW | 15,7 % | Sempre benigno | 0,843 | 0,500 | 0,457 | 0,000 |
| UNSW | 15,7 % | Sempre ataque | 0,157 | 0,500 | 0,135 | 0,000 |
| UNSW | 15,7 % | Cara ou coroa | 0,500 | 0,500 | 0,433 | 0,000 |
| UNSW | 15,7 % | Chute na proporção de ataques do dataset | 0,736 | 0,500 | 0,500 | 0,000 |
| ToN | 75,4 % | Sempre benigno | 0,246 | 0,500 | 0,197 | 0,000 |
| ToN | 75,4 % | Sempre ataque | 0,754 | 0,500 | 0,430 | 0,000 |
| ToN | 75,4 % | Cara ou coroa | 0,500 | 0,500 | 0,465 | 0,000 |
| ToN | 75,4 % | Chute na proporção de ataques do dataset | 0,629 | 0,500 | 0,500 | 0,000 |
| CIC | 6,1 % | Sempre benigno | 0,939 | 0,500 | 0,484 | 0,000 |
| CIC | 6,1 % | Sempre ataque | 0,061 | 0,500 | 0,058 | 0,000 |
| CIC | 6,1 % | Cara ou coroa | 0,500 | 0,500 | 0,381 | 0,000 |
| CIC | 6,1 % | Chute na proporção de ataques do dataset | 0,885 | 0,500 | 0,500 | 0,000 |

**A mesma medida, juntando as três validações em uma só.** Aqui cada registro pesa igual, e o CIC, por ser o maior, domina a conta:

|  | Registros | Acurácia | Acurácia balanceada | F1-macro |
|---|---|---|---|---|
| Dataset conhecido (cenário A) | 1.733.495 | 0,889 | 0,904 | 0,853 |
| Dataset não conhecido (cenários B, C e D) | 1.733.495 | 0,611 | 0,444 | 0,446 |

O CIC tem 76,6 % dos registros dessa conta.

**Medido nos próprios registros de treino** (para ver o quanto o modelo se ajusta ao treino):

| Cenário | Treina com | Registros no treino | Erros nos registros de treino | Ataques classificados como benigno | Benignos classificados como ataque |
|---|---|---|---|---|---|
| A | UNSW + ToN + CIC | 155.928 | 3 | 3 | 0 |
| B | ToN + CIC | 103.952 | 0 | 0 | 0 |
| C | UNSW + CIC | 103.952 | 1 | 1 | 0 |
| D | UNSW + ToN | 103.952 | 2 | 2 | 0 |

**Custo e tamanho do modelo em cada cenário:**

| Cenário | Treina com | Microssegundo por registro (mediana) | Mínimo | Máximo | Profundidade | Folhas |
|---|---|---|---|---|---|---|
| A | UNSW + ToN + CIC | 0,272 | 0,243 | 0,484 | 55 | 10.471 |
| B | ToN + CIC | 0,259 | 0,253 | 0,328 | 62 | 8.513 |
| C | UNSW + CIC | 0,242 | 0,239 | 0,247 | 64 | 7.370 |
| D | UNSW + ToN | 0,186 | 0,182 | 0,193 | 56 | 4.655 |
<!-- tabelas-arvore:fim -->

**O que os números mostram:**

- **Com o dataset conhecido, a árvore detecta bem no UNSW e no ToN.** As três métricas ficam
  entre 0,925 e 0,967. O ponto fraco é o CIC: a precisão é 0,311, ou seja, de cada 1.000
  alarmes, 689 são falsos (160.394 alarmes falsos contra 72.247 detecções). A taxa de alarme
  falso, sobre os benignos, é 3,1 % no UNSW, 5,9 % no ToN e 12,9 % no CIC.
- **Com o dataset conhecido, a árvore fica acima da melhor resposta fixa em 8 das 9
  comparações.** A exceção é a acurácia no CIC: 0,872 contra 0,939 de quem responde sempre
  benigno, embora a árvore detecte 887 de cada 1.000 ataques.
- **Com o dataset não conhecido, a árvore fica abaixo do acaso.** A frase se apoia em duas medidas
  que têm o mesmo valor para qualquer resposta sem modelo. A acurácia balanceada é 0,500 para
  qualquer chute, e a árvore ficou em 0,460, 0,352 e 0,405. O MCC é 0 para qualquer chute, e
  ficou negativo nos três: −0,085, −0,291 e −0,106. De cada 1.000 ataques, a árvore
  detecta 66 no UNSW, 184 no ToN e 65 no CIC.
  - **Isso é mais do que uma queda.** Ficar abaixo de 0,500 quer dizer que a árvore erra de
    forma sistemática: com a resposta invertida, a acurácia balanceada seria 0,540, 0,648 e
    0,595. Eu não sei a causa, e ainda não descartei um erro no meu próprio pipeline. Os
    diagnósticos que proponho estão em "Perguntas em aberto".
  - **Contra a melhor resposta fixa**, a árvore fica abaixo em 8 comparações e empata em 1
    (F1-macro do UNSW: 0,4569 contra 0,4575). As três métricas de um dataset saem da mesma
    matriz de confusão: são 3 evidências, e não 9.
  - **A melhor resposta fixa não é um piso para o F1-macro.** Um chute ao acaso na proporção
    de ataques do dataset tem F1-macro esperado de 0,500 em qualquer dataset, acima dela. A
    tabela "Referências sem modelo" traz as quatro referências.
- **A queda não vem de o treino ter 103.952 registros em vez de 155.928.** Com o dataset
  conhecido e o treino com só dois datasets, as três métricas ficam praticamente iguais às do
  cenário A: 0,928, 0,929 e 0,854 contra 0,927, 0,928 e 0,853. O que esse controle não testa é
  a quantidade de registros do próprio dataset medido, que é a mesma nos dois casos.
- **A árvore se ajusta ao treino quase sem erro e perde na validação.** Medida nos próprios
  registros de treino, ela erra 3 dos 155.928, e as três métricas valem 1,000. Na validação do
  dataset conhecido, a acurácia balanceada é 0,963, 0,942 e 0,879. A árvore do cenário A tem
  profundidade 55 e 10.471 folhas. Eu não testei uma árvore menor, então não sei quanto dessa
  perda vem da profundidade. Há duas outras explicações, também não testadas:
  - No CIC, 9.154 dos 9.212 ataques que passaram são de um tipo só, a `infilteration`. Sem
    ela, o recall de ataque do CIC seria 0,999.
  - O balanceamento manteve 18,6 % dos benignos de treino do UNSW, 6,1 % dos do ToN e 0,45 %
    dos do CIC, e a taxa de alarme falso segue a mesma ordem: 3,1 %, 5,9 % e 12,9 %. São só
    três pontos.
- **Os erros nos próprios registros de treino são todos ataques classificados como benigno:**
  3 no cenário A (2 no UNSW e 1 no CIC), 1 no cenário C, 2 no cenário D e nenhum no cenário
  B. O número e a distribuição são compatíveis com as 3 combinações de atributos que o Passo 4
  achou com rótulos diferentes entre datasets. Eu não conferi registro a registro.
- **Por tipo de ataque, com o dataset não conhecido quase nada é detectado.** Dos 25 tipos do
  gráfico, 12 têm recall abaixo de 0,100 e só 2 passam de 0,500 (`ddos attack-loic-udp`,
  0,912, e `ddos attacks-loic-http`, 0,654). Os tipos dominantes caem assim: `exploits` de
  0,973 para 0,022; `xss` de 0,943 para 0,229; `dos attacks-hulk` de 1,000 para 0,001. Um caso
  vai no sentido contrário: a `infilteration` tem recall de 0,178 com o CIC conhecido e de
  0,298 com o CIC não conhecido.
- **Mesmo com o dataset conhecido, 4 dos 25 tipos do gráfico ficam abaixo de 0,800:**
  `infilteration` (0,178), `scanning` (0,422), `ransomware` (0,500) e `analysis` (0,781).
  Contando os 32 tipos, são 8: entram o `backdoor` do ToN (0,476, com 21 registros), o
  `sql injection` (0,714, com 7) e os dois tipos sem registro no treino. Com poucos
  registros, a medida é imprecisa; o `analysis` tem 114 registros na validação. Sobre a
  `infilteration`: no Passo 1 ela tinha registros idênticos a registros benignos, que saíram
  na limpeza do Passo 2. Eu não testei se os que ficaram se parecem com tráfego benigno.
- **Os dois tipos que não têm nenhum registro no treino balanceado** (`ftp-bruteforce` e
  `dos attacks-slowhttptest`) não foram detectados na validação do CIC: 0 de 3 e 0 de 2. São
  só 5 registros.
- **O erro vem dos dois lados** (é a pergunta do gráfico c). Com o dataset não conhecido, os
  ataques passam (recall de ataque de 0,066, 0,184 e 0,065) e os alarmes falsos sobem (taxa
  de alarme falso de 14,6 %, 48,0 % e 25,4 %).
- **As três métricas contam histórias diferentes.**
  - **Acurácia.** A melhor resposta fixa muda com a proporção de benignos do dataset: 0,843
    no UNSW, 0,754 no ToN e 0,939 no CIC. Por isso um mesmo valor quer dizer coisas
    diferentes em cada dataset. Exemplo: com o CIC não conhecido, a acurácia é 0,704, e a árvore
    detecta 65 de cada 1.000 ataques.
  - **Acurácia balanceada.** Qualquer resposta sem modelo dá 0,500 em qualquer dataset, o que
    permite comparar um dataset com outro. O que ela não vê são os alarmes falsos em um
    dataset com muito benigno: com o CIC conhecido, ela vale 0,879 com precisão de 0,311.
  - **F1-macro.** Pune os alarmes falsos: no mesmo caso do CIC, vale 0,694. As referências
    sem modelo mudam com o dataset e com o tipo de chute.
  - Com o dataset conhecido, a acurácia e a acurácia balanceada quase coincidem (0,967 e 0,963
    no UNSW; 0,942 e 0,942 no ToN; 0,872 e 0,879 no CIC). A diferença aparece com o dataset
    não conhecido.
- **Nos quatro cenários, as medianas do tempo seguem o número de folhas:** 0,272 (10.471
  folhas), 0,259 (8.513), 0,242 (7.370) e 0,186 (4.655) microssegundo por registro, com os
  mesmos 37 atributos. Mas a medida é ruidosa. As faixas dos cenários A (0,243 a 0,484), B
  (0,253 a 0,328) e C (0,239 a 0,247) se sobrepõem; só o cenário D (0,182 a 0,193) se separa.
  O que decide o tempo de uma árvore é o caminho médio percorrido, que eu não medi.
- **As 13 verificações passaram na execução.** A última testava só a acurácia balanceada. O
  script foi corrigido para comparar as três métricas com a melhor resposta fixa (o resultado
  é o "8 das 9" acima). O arquivo `p05_verificacoes.json` é o da execução de 07/12/2026 e só
  muda quando o passo rodar de novo na máquina dos dados.

**Correções de 07/12/2026.**

- Na primeira versão desta nota, eu comparei o F1-macro só com quem responde sempre benigno
  e escrevi que, com o ToN não conhecido, ele ficava acima do piso (0,267 contra 0,197). Contra a
  melhor resposta fixa, que no ToN é responder sempre ataque (0,430), ele fica abaixo.
- Na segunda versão, eu chamei a melhor resposta fixa de "piso" de cada métrica e escrevi que
  a árvore ficava abaixo "nas 9 comparações". A revisão independente mostrou que ela não é
  piso para o F1-macro e que uma das 9 é empate. O texto acima já está corrigido.
- Até a noite de 07/12/2026, o gráfico da referência com os 37 atributos mostrava só o valor de cada dataset.
  As médias dos três datasets, que são os valores dos objetivos e que eu citava no texto, não
  apareciam em nenhum gráfico. Na mesma data, esse gráfico foi dividido em dois, um de
  desempenho e outro de generalização (`p05_a1_linha_de_base_desempenho.png` e
  `p05_a2_linha_de_base_generalizacao.png`), com o mesmo tamanho e a mesma escala nos dois
  eixos. O último grupo de cada um dos dois é a média dos três datasets, e o rodapé diz que
  ela é a média simples, com o mesmo peso para cada dataset.
- Em 08/12/2026, esses dois gráficos e o das matrizes de confusão foram trocados pelas
  figuras no padrão acadêmico (seção "Gráficos"). Os números são os mesmos. A média continua
  sendo o último grupo das barras, e a definição dela passou do rodapé para a legenda.

**Previsto contra obtido:** as referências sem modelo e os tamanhos dos treinos bateram
exatamente. A expectativa de queda com o dataset não conhecido se confirmou, com tamanho maior do
que eu supunha. A expectativa de a árvore acertar quase tudo nos próprios registros de treino
se confirmou. A expectativa de a árvore ficar "bem acima da referência sem modelo" com o
dataset conhecido não se confirmou em um caso: a acurácia no CIC.

Validado em: 08/12/2026.

## Gráficos

São dois grupos. As figuras da referência com os 37 atributos seguem o padrão acadêmico, aprovado pelos
orientadores em 08/12/2026. Os gráficos de apoio (b, c, d, e) continuam no padrão anterior.

### Figuras da referência com os 37 atributos, no padrão acadêmico

Em `figuras/arvore/academico/`. Em 08/12/2026 elas tomaram o lugar dos gráficos `p05_a1`,
`p05_a2` e `p05_f`, que saíram do repositório. **Nenhum número foi medido de novo:** elas são
desenhadas a partir de `p05_metricas.csv` e `p05_resumo.json`.

Como gerar só este grupo, sem ler os datasets e sem tocar no resumo, nas tabelas desta nota nem
nos outros gráficos: `python passos/p05_linha_de_base/executar.py --academico`. As opções
`--com-acuracia` e `--com-hachura` mudam o gráfico de barras.

O estilo é um bloco só (`ESTILO`, em `ids/academico.py`), igual para todas: fonte serifada,
tons de azul e um único destaque em vermelho para o F1-macro, PDF vetorial e PNG com 300 dpi.
O painel das matrizes e o gráfico de barras têm 16 cm de largura; cada matriz individual tem
7,5 cm por 6,0 cm. Dentro da figura ficam só os dados e os eixos. O cenário, os parâmetros do
modelo e a definição da média vão para a legenda. A fonte que eu pedi é a Times New Roman; os
arquivos gravados foram gerados em uma máquina sem ela e saíram com a Liberation Serif, que
tem as mesmas medidas.

Para o desempenho (dataset conhecido) e para a generalização (dataset não conhecido), cada
arquivo em PDF e em PNG:

| Arquivo | O que mostra | Pergunta que responde |
|---|---|---|
| `p05_desempenho_barras` | Desempenho: o cenário A na validação de cada dataset (dataset conhecido), com quatro métricas: recall de ataque, recall de benigno, precisão e F1-macro. O último grupo, depois da linha pontilhada, é a média simples dos três datasets: é o valor do objetivo, lido de `resumo['objetivos']` | Qual é o resultado da referência com os 37 atributos em desempenho? |
| `p05_generalizacao_barras` | Generalização: os cenários B, C e D, cada um na validação do dataset que não entrou no treino (dataset não conhecido), com as mesmas métricas, o mesmo tamanho e a mesma escala. Aqui cada parcela da média vem de um cenário diferente (B, C e D): ela não é a medida de um modelo só | Qual é o resultado da referência com os 37 atributos em generalização? |
| `p05_desempenho_matrizes` e `p05_generalizacao_matrizes` | As três matrizes de confusão em um painel só: (a) UNSW, (b) ToN e (c) CIC. Em cada célula, a taxa em relação ao total da classe real e, entre parênteses, a contagem. A cor segue a taxa, sempre de 0 a 100 %, e não a contagem | De onde vem cada grupo de barras? |
| `p05_desempenho_matriz_unsw`, `_ton` e `_cic`, e os três de `p05_generalizacao_matriz_` | A mesma matriz de cada dataset, em um arquivo próprio, com a mesma escala de cor | A mesma, um dataset por vez |

Os valores exatos das barras não estão escritos na figura. Eles ficam em
`resultados/arvore/p05_tabela_academica.md` e `p05_tabela_academica.tex` (formato booktabs),
com a acurácia e as contagens da validação. As quatro legendas de figura (as matrizes
individuais usam a do painel) e a da tabela estão em
`resultados/arvore/p05_legendas_academicas.md`. A tabela e as legendas são escritas pelo
script. O teste `tests/test_p05_academico.py` confere cada célula das matrizes, cada barra, a
média e cada célula da tabela contra as medidas; os PNG e os PDF gravados são conferidos só
pela existência.

Decisões deste grupo:

| Decisão | Motivo | Situação |
|---|---|---|
| A acurácia fica fora do gráfico de barras e entra na tabela | Em um dataset desbalanceado, como o CIC, ela é dominada pela classe mais frequente | Minha, a confirmar |
| A acurácia balanceada e o MCC ficam fora da tabela acadêmica | A acurácia balanceada ainda não foi tratada com os orientadores. O MCC saiu para a tabela ficar só com as métricas dos gráficos e a acurácia. As duas continuam nas tabelas desta nota | Minha, em 08/12/2026 |
| Barras lisas, sem hachura | A hachura deixava o gráfico carregado. A desvantagem: em preto e branco, o recall de ataque e o F1-macro ficam com o mesmo tom de cinza. Por isso a legenda diz a ordem das barras em cada grupo | Minha, em 08/12/2026 |
| Cor do texto das células pela razão de contraste, e não por um limiar fixo de 50 % | Perto de 50 % o azul ainda é claro, e o texto branco sobre ele fica pouco legível. Nos resultados atuais, só muda a célula de 52,0 % | Minha, a confirmar |
| Eixo das barras com uma casa decimal, de 0,0 a 1,0 | Foi o que eu pedi para este grupo. Nos gráficos de apoio, o eixo de 0 a 1 tem duas casas | Minha, a confirmar |

O que não foi verificado: se este visual e o formato das legendas correspondem a um padrão
escrito do PPGIa ou da PUCPR. Nenhum documento do programa foi consultado.

### Gráficos de apoio (b, c, d, e)

Em `figuras/arvore/`. Os quatro seguem o padrão anterior:

- **A cor da barra diz a métrica**, sempre a mesma cor para a mesma métrica. A exceção é o gráfico
  do tempo de inferência, em que cada cenário tem uma cor, e a legenda diz qual.
- **O fundo colorido diz que o dataset é não conhecido.** Sem fundo, o dataset é conhecido.
- **Painéis e rótulos iguais:** "Desempenho: dataset conhecido" e "Generalização: dataset não
  conhecido", com o cenário e o treino escritos sob cada grupo. Nos gráficos b e c, são
  painéis do mesmo gráfico, o de desempenho à esquerda.
- **Legenda embaixo, centralizada.** O rodapé, quando há, vem sob ela.
- **Eixos com duas casas; valores com três.**
- **A acurácia balanceada não aparece nos gráficos.** Ela fica só nas tabelas desta nota,
  porque ainda não foi tratada com os orientadores e não entra em nenhum objetivo. A decisão
  é de 07/12/2026.

| Arquivo | O que mostra | Pergunta que responde |
|---|---|---|
| `p05_b_conhecido_e_nao_conhecido.png` | A acurácia e o F1-macro em três painéis: dataset conhecido, controle com dois datasets no treino e dataset não conhecido. Cada barra traz a linha da melhor resposta fixa | Quanto se perde em um domínio não conhecido? E o que cada métrica mostra? |
| `p05_c_recall_de_ataque_e_de_benigno.png` | Os dois recalls, com o dataset conhecido e com o dataset não conhecido | O erro vem de deixar passar ataque ou de alarme falso? |
| `p05_d_recall_por_tipo_de_ataque.png` | O recall de cada tipo de ataque, nos dois casos | O tipo dominante esconde os outros? |
| `p05_e_custo.png` | O tempo de inferência de cada cenário: mediana, mínimo e máximo. O tamanho da árvore saiu do gráfico por enquanto e continua na tabela de custo | Qual é o custo de partida? |

## Verificações

O script confere e grava em `resultados/arvore/p05_verificacoes.json`:

- o treino é o do Passo 4, com a mesma quantidade de cada dataset, metade benigno e metade
  ataque;
- a validação de cada dataset é a do Passo 3;
- cada cenário treinou só com os datasets que devia;
- em toda medida, a matriz de confusão soma o total de registros avaliados;
- as métricas estão entre 0 e 1 (o MCC, entre −1 e 1);
- sem modelo, a acurácia balanceada é 0,500 em todos os datasets;
- com o dataset conhecido, o modelo fica acima da melhor resposta fixa nas três métricas.
  Esta só avisa. Na execução de 07/12/2026 ela ainda testava só a acurácia balanceada.

Os testes automáticos conferem as fórmulas das métricas contra as do scikit-learn.

## Limites desta referência

- **Uma seed só.** Com uma única execução, eu não sei quanto os números variam por acaso.
  Diferenças pequenas entre a referência com os 37 atributos e o NSGA-II não poderão ser lidas como ganho.
- **Treinos de tamanhos diferentes.** O cenário A tem 155.928 registros e os de generalização,
  103.952. Para separar o efeito do domínio não conhecido do efeito do treino menor, o gráfico b
  mostra também o dataset conhecido com o treino de dois datasets.
- **Tipos raros.** Dois tipos do CIC não estão no treino balanceado, e outros três têm 3 ou 4
  registros.
- **Rótulo binário e tipo dominante.** Nos três datasets, um tipo é mais da metade dos
  ataques do treino balanceado: `exploits` no UNSW (59,3 %), `xss` no ToN (50,4 %) e
  `dos attacks-hulk` no CIC (58,0 %).
- **Árvore sem ajuste.** Configuração padrão, sem limite de profundidade. Nenhuma árvore
  menor foi testada.
- **Medida do custo ruidosa.** O tempo depende da máquina, e só se comparam tempos medidos
  nela. No cenário A, o máximo das 7 repetições é o dobro do mínimo.
- **Média simples entre datasets.** Cada dataset pesa igual, embora a validação do CIC seja
  37 vezes maior que a do UNSW. A tabela "juntando as três validações" mostra a outra conta.
  Usar a média, e não a mediana ou o pior dataset, é decisão minha, a confirmar. Com três
  valores, a mediana seria só o valor do meio e ignoraria o pior dataset.
- **A validação vai ser usada duas vezes.** O NSGA-II vai escolher atributos olhando a mesma
  validação em que a referência com os 37 atributos foi medida. A comparação entre os dois, na validação,
  favorece o NSGA-II. A comparação justa é a do teste, no fim.
- **Para a busca, o dataset "não conhecido" deixa de ser não conhecido.** Se o NSGA-II usar a
  validação do dataset deixado de fora como objetivo, a seleção de atributos passa a
  conhecê-lo. Com três datasets, não sobra um quarto domínio que ninguém viu.
- **A melhor resposta fixa conhece a proporção do dataset medido.** Um modelo de verdade não
  conhece essa proporção em um dataset não conhecido.

## Perguntas em aberto

Nada desta seção foi feito. Cada item precisa dos dados, e a decisão é dos orientadores e
minha.

1. **Por que a árvore fica abaixo do acaso em um dataset não conhecido?** Diagnósticos baratos:
   treinar em um dataset e medir em cada um dos outros (matriz de 3 por 3); treinar um
   classificador para dizer de qual dataset veio o registro; olhar os atributos do topo da
   árvore; conferir se os 37 atributos têm o mesmo significado e a mesma unidade nos três
   datasets.
2. **Quanto da perda na validação vem da profundidade da árvore?** Exige treinar árvores
   menores.
3. **O custo distingue seleções de atributos?** Antes do NSGA-II, vale medir com mais
   repetições e mais aquecimento, intercalando os modelos.
4. **Como o NSGA-II vai usar a validação** sem gastar o dataset não conhecido?
5. **Que diferença contará como ganho**, com uma seed só?

## O que este passo decide para o próximo

- A referência para o NSGA-II. Com o dataset conhecido: acurácia de 0,927, acurácia
  balanceada de 0,928 e F1-macro de 0,853. Com o dataset não conhecido: 0,567, 0,406 e
  0,383. Custo de 0,272 microssegundo por registro.
- A pergunta para os orientadores: qual das três métricas é o erro do NSGA-II? Os números
  mostram o que cada uma vê e o que esconde. Enquanto eles não decidirem, as três seguem lado
  a lado e nenhuma é tratada como o erro.
- O custo, na 2ª passada do NSGA-II, vai refletir também o tamanho da árvore, e não só a
  seleção de atributos. Vale decidir se a árvore continua sem limite de profundidade.
- Em 08/12/2026, depois deste passo, os orientadores orientaram que o custo leva em conta,
  por enquanto, o número de atributos e o tempo de inferência (`ORIENTACOES.md`, decisão 17).
  Eu entendo que as duas medidas viram um número só; esse entendimento é meu, a confirmar, e a
  regra para juntá-las ainda não está definida. As duas partes, na referência, são os 37
  atributos e o tempo de inferência do cenário A. Nesta nota, "custo" continua sendo só o
  tempo de inferência.
