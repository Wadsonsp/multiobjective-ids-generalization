# Passo 5 — Linha de base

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

Como rodar: `python passos/p05_linha_de_base/executar.py`

## Por que quatro cenários

- **Desempenho** pergunta quão bem o modelo detecta em domínios que ele conhece. O treino tem
  os três datasets: cenário A.
- **Generalização** pergunta quão bem o modelo detecta em um domínio que ele nunca viu. O
  dataset medido precisa ficar fora do treino. Como são três datasets, são três cenários.

Não dá para medir generalização com o cenário A, porque ele já viu registros dos três
datasets.

## Os três objetivos

| Objetivo | Número da linha de base |
|---|---|
| Desempenho | Média, entre os três datasets, do erro do cenário A na validação de cada um |
| Generalização | Média, entre os três datasets, do erro do cenário que não viu aquele dataset |
| Custo | Tempo de inferência do cenário A, em microssegundos por registro |

O erro é calculado de duas formas, lado a lado: 1 − F1-macro e 1 − acurácia balanceada. Qual
das duas guia o NSGA-II é decidido depois deste passo, com os números na mão.

## O que é medido

- **Em cada validação:** recall de ataque, recall de benigno, precisão, F1-macro, acurácia
  balanceada e MCC. A acurácia comum entra só como referência. As fórmulas estão em
  `ids/metricas.py`.
- **Referências sem modelo:** responder sempre "benigno" e responder sempre "ataque".
- **No próprio treino:** as mesmas métricas, para ver se o modelo decorou o que viu.
- **Por tipo de ataque:** o recall de cada tipo na validação, com o dataset no treino e fora
  do treino. No gráfico entram os tipos com 30 registros ou mais na validação.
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
| Quatro cenários, com o dataset medido fora do treino na generalização | É o que separa domínio conhecido de domínio não visto | Minha, a confirmar |
| Só treino e validação | O teste é lido uma única vez, no fim | Protocolo do projeto |
| Métrica por dataset e depois a média | A validação do CIC é 37 vezes maior que a do UNSW; juntando tudo, o CIC decidiria a nota | Minha, a confirmar |
| F1-macro e acurácia balanceada lado a lado | A escolha do erro fica para depois, com os números | A decidir com os orientadores |
| Árvore com a configuração padrão, sem limite de profundidade | Não cria um parâmetro a justificar. A profundidade fica registrada | Minha, a confirmar |
| Mínimo de 30 registros para um tipo entrar no gráfico por tipo | Com poucos registros, o recall de um tipo não tem significado | Minha, a confirmar |
| Custo medido pelo tempo de inferência | É o custo de um IDS em operação | Minha, a confirmar |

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

- Com o dataset no treino, a árvore deve ficar bem acima da referência sem modelo.
- Com o dataset fora do treino, o resultado deve ser pior. O tamanho dessa queda é o que o
  passo mede.
- No próprio treino, a árvore sem limite de profundidade deve acertar quase tudo. Se a
  validação ficar bem abaixo do treino, a árvore decorou.

## Obtido

Executado em 07/12/2026 na máquina onde estão os dados (commit `e70e711`). Os números são os
de `resultados/arvore/p05_resumo.json` e `resultados/arvore/p05_metricas.csv`.

**Os três números da linha de base:**

| Objetivo | Erro pela acurácia balanceada | Erro pelo F1-macro |
|---|---|---|
| Desempenho (dataset no treino) | 0,072 | 0,147 |
| Generalização (dataset fora do treino) | 0,594 | 0,617 |

| Objetivo | Valor |
|---|---|
| Custo | 0,272 microssegundo por registro (mínimo 0,243 e máximo 0,484, em 7 repetições) |

**Com o dataset no treino (cenário A), na validação:**

| Dataset | Recall de ataque | Recall de benigno | Precisão | F1-macro | Acurácia balanceada | MCC |
|---|---|---|---|---|---|---|
| UNSW | 0,958 | 0,969 | 0,851 | 0,941 | 0,963 | 0,884 |
| ToN | 0,942 | 0,941 | 0,980 | 0,925 | 0,942 | 0,852 |
| CIC | 0,887 | 0,871 | 0,311 | 0,694 | 0,879 | 0,479 |
| Média | 0,929 | 0,927 | 0,714 | 0,853 | 0,928 | 0,738 |

**Com o dataset fora do treino, na validação:**

| Dataset medido | Cenário | Recall de ataque | Recall de benigno | Precisão | F1-macro | Acurácia balanceada | MCC |
|---|---|---|---|---|---|---|---|
| UNSW | B | 0,066 | 0,854 | 0,078 | 0,457 | 0,460 | −0,085 |
| ToN | C | 0,184 | 0,520 | 0,541 | 0,267 | 0,352 | −0,291 |
| CIC | D | 0,065 | 0,746 | 0,016 | 0,426 | 0,405 | −0,106 |
| Média | | 0,105 | 0,707 | 0,212 | 0,383 | 0,406 | −0,161 |

**O que os números mostram:**

- **Em domínio conhecido, a árvore detecta bem.** A acurácia balanceada média é 0,928, muito
  acima da referência sem modelo (0,500). O ponto fraco é o CIC: a precisão é 0,311, ou seja,
  de cada 1.000 alarmes, 689 são falsos (160.394 alarmes falsos contra 72.247 detecções).
- **Em domínio não visto, a árvore fica pior do que não ter modelo.** A acurácia balanceada é
  0,460 no UNSW, 0,352 no ToN e 0,405 no CIC, todas abaixo de 0,500, e o MCC é negativo nos
  três. De cada 1.000 ataques, a árvore detecta 66 no UNSW, 184 no ToN e 65 no CIC. Eu
  esperava uma queda; não esperava que ficasse abaixo da referência sem modelo. Eu não sei a
  causa: este passo mede a queda, não a explica.
- **A queda não vem do treino menor.** Com o dataset no treino e só dois datasets (103.952
  registros), a acurácia balanceada média é 0,929, praticamente igual à do cenário A (0,928).
  A queda média de 0,522 vem de o domínio não ter sido visto.
- **A árvore decorou o treino.** No próprio treino, a acurácia balanceada é 1,000 nos três
  datasets; na validação, 0,963, 0,942 e 0,879. A árvore do cenário A tem profundidade 55 e
  10.471 folhas.
- **Os únicos erros no treino são 3 ataques classificados como benigno** no cenário A (2 no
  UNSW e 1 no CIC), 1 no cenário C e 2 no cenário D, e nenhum no cenário B. O número e a
  distribuição são compatíveis com as 3 combinações de atributos que o Passo 4 achou com
  rótulos diferentes entre datasets.
- **Por tipo de ataque, fora do treino quase nada é detectado.** Dos 25 tipos do gráfico, 12
  têm recall abaixo de 0,100 e só 2 passam de 0,500 (`ddos attack-loic-udp`, 0,912, e
  `ddos attacks-loic-http`, 0,654). Os tipos dominantes caem assim: `exploits` de 0,973 para
  0,022; `xss` de 0,943 para 0,229; `dos attacks-hulk` de 1,000 para 0,001.
- **Mesmo com o dataset no treino, quatro tipos ficam abaixo de 0,800:** `infilteration`
  (0,178), `scanning` (0,422), `ransomware` (0,500) e `analysis` (0,781). A `infilteration` é
  o tipo que, no Passo 1, tinha registros idênticos a registros benignos.
- **Os dois tipos que não entraram no treino** (`ftp-bruteforce` e `dos attacks-slowhttptest`)
  não foram detectados na validação do CIC: 0 de 3 e 0 de 2. São só 5 registros.
- **As duas métricas contam histórias diferentes em dois pontos.** No CIC com o dataset no
  treino, o F1-macro é 0,694 e a acurácia balanceada é 0,879: o F1-macro pune os alarmes
  falsos, a acurácia balanceada não. Fora do treino, a acurácia balanceada mostra os três
  datasets abaixo do piso de 0,500; o F1-macro fica igual ao piso no UNSW (0,457 contra 0,457),
  acima no ToN (0,267 contra 0,197) e abaixo no CIC (0,426 contra 0,484), porque o piso dele
  muda com o dataset.
- **O custo acompanha o tamanho da árvore.** Os quatro cenários usam os mesmos 37 atributos e
  têm tempos diferentes: 0,272 (10.471 folhas), 0,259 (8.513), 0,242 (7.370) e 0,186 (4.655)
  microssegundo por registro.
- **As 13 verificações passaram.**

**Previsto contra obtido:** as referências sem modelo e os tamanhos dos treinos bateram
exatamente. A expectativa de queda fora do treino se confirmou, com tamanho maior do que eu
supunha. A expectativa de a árvore acertar quase tudo no treino se confirmou.

Validado em: aguardando.

## Gráficos

Em `figuras/arvore/`:

| Arquivo | O que mostra | Pergunta que responde |
|---|---|---|
| `p05_a_desempenho.png` | As métricas do cenário A na validação de cada dataset | A árvore com tudo detecta bem? |
| `p05_b_dentro_e_fora_do_treino.png` | A acurácia balanceada de cada dataset no treino com três datasets, no treino com dois e fora do treino | Quanto se perde em um domínio não visto? |
| `p05_c_recall_de_ataque_e_de_benigno.png` | Os dois recalls, com o dataset no treino e fora | O erro vem de deixar passar ataque ou de alarme falso? |
| `p05_d_recall_por_tipo_de_ataque.png` | O recall de cada tipo de ataque, nos dois casos | O tipo dominante esconde os outros? |
| `p05_e_f1_macro_e_acuracia_balanceada.png` | As duas métricas do mesmo modelo, com o piso sem modelo | Qual das duas guia o NSGA-II? |
| `p05_f_custo.png` | O tempo de inferência e o tamanho da árvore de cada cenário | Qual é o custo de partida? |

## Verificações

O script confere e grava em `resultados/arvore/p05_verificacoes.json`:

- o treino é o do Passo 4, com a mesma quantidade de cada dataset, metade benigno e metade
  ataque;
- a validação de cada dataset é a do Passo 3;
- cada cenário treinou só com os datasets que devia;
- em toda medida, a matriz de confusão soma o total de registros avaliados;
- as métricas estão entre 0 e 1 (o MCC, entre −1 e 1);
- sem modelo, a acurácia balanceada é 0,500 em todos os datasets;
- com o dataset no treino, o modelo fica acima da referência sem modelo. Esta só avisa.

Os testes automáticos conferem as fórmulas das métricas contra as do scikit-learn.

## Limites desta linha de base

- **Uma seed só.** Com uma única execução, eu não sei quanto os números variam por acaso.
  Diferenças pequenas entre a linha de base e o NSGA-II não poderão ser lidas como ganho.
- **Treinos de tamanhos diferentes.** O cenário A tem 155.928 registros e os de generalização,
  103.952. Para separar o efeito do domínio não visto do efeito do treino menor, o gráfico b
  mostra também o dataset no treino com dois datasets.
- **Tipos raros.** Dois tipos do CIC não estão no treino balanceado, e outros três têm 3 ou 4
  registros.
- **Rótulo binário e tipo dominante.** No ToN e no CIC, "ataque" é principalmente `xss` e
  `dos attacks-hulk`.
- **Árvore sem ajuste.** Configuração padrão, sem limite de profundidade.
- **O tempo depende da máquina.** Só se comparam tempos medidos na mesma máquina.

## O que este passo decide para o próximo

- Os três números da linha de base, que são a referência para o NSGA-II: erro de desempenho
  de 0,072, erro de generalização de 0,594 (os dois pela acurácia balanceada) e custo de 0,272
  microssegundo por registro.
- A escolha de qual métrica é o erro. Os números mostram que cada uma esconde uma coisa: a
  acurácia balanceada não vê os alarmes falsos do CIC, e o piso do F1-macro muda com o
  dataset. É decisão para os orientadores.
- O custo, na 2ª passada do NSGA-II, vai refletir também o tamanho da árvore, e não só a
  seleção de atributos. Vale decidir se a árvore continua sem limite de profundidade.
