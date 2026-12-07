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
  dataset medido não pode ter nenhum registro no treino. Como são três datasets, são três cenários.

Não dá para medir generalização com o cenário A, porque ele já viu registros dos três
datasets.

## Dois termos usados em toda a nota

| Termo | O que quer dizer | Onde é medido |
|---|---|---|
| **Dataset conhecido** | O treino do cenário tem registros de treino desse dataset | Na validação desse dataset |
| **Dataset não visto** | O treino do cenário não tem nenhum registro desse dataset | Na validação desse dataset |

"Conhecido" e "não visto" falam do dataset, e não dos registros medidos. **Toda medida deste
passo é feita na validação**, em registros que o modelo nunca viu. A única exceção, sempre
avisada, é a conferência "nos próprios registros de treino", que serve para ver se a árvore
decorou.

Exemplo, com o UNSW: o cenário A treina com UNSW, ToN e CIC e é medido na validação do UNSW;
ali o UNSW é um dataset conhecido. O cenário B treina só com ToN e CIC e é medido na mesma
validação do UNSW; ali o UNSW é um dataset não visto.

## Os três objetivos

| Objetivo | Número da linha de base |
|---|---|
| Desempenho | Média, entre os três datasets, do erro do cenário A na validação de cada um |
| Generalização | Média, entre os três datasets, do erro do cenário que não viu aquele dataset |
| Custo | Tempo de inferência do cenário A, em microssegundos por registro |

O erro é calculado de três formas, lado a lado: 1 − acurácia, 1 − acurácia balanceada e
1 − F1-macro. Nenhuma delas foi escolhida como o erro do projeto. Qual guia o NSGA-II é
decisão dos orientadores, com os números na mão.

## O que é medido

- **Em cada validação:** recall de ataque, recall de benigno, precisão, acurácia, acurácia
  balanceada, F1-macro e MCC. As fórmulas estão em `ids/metricas.py`.
- **Referências sem modelo:** responder sempre "benigno" e responder sempre "ataque". O piso
  de cada métrica é a **melhor resposta fixa**: o maior valor entre as duas. Exemplo: na
  acurácia, é a resposta da classe mais frequente, "benigno" no UNSW e no CIC e "ataque" no
  ToN.
- **No próprio treino:** as mesmas métricas, para ver se o modelo decorou o que viu.
- **Por tipo de ataque:** o recall de cada tipo na validação, com o dataset conhecido e com o
  dataset não visto. No gráfico entram os tipos com 30 registros ou mais na validação.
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
| Quatro cenários; na generalização, o dataset medido não tem nenhum registro no treino | É o que separa domínio conhecido de domínio não visto | Minha, a confirmar |
| Só treino e validação | O teste é lido uma única vez, no fim | Protocolo do projeto |
| Métrica por dataset e depois a média | A validação do CIC é 37 vezes maior que a do UNSW; juntando tudo, o CIC decidiria a nota | Minha, a confirmar |
| Acurácia, acurácia balanceada e F1-macro lado a lado, cada uma com o seu piso sem modelo | A acurácia balanceada ainda não foi tratada com os orientadores. Nenhuma métrica é eleita como o erro antes da decisão deles | A decidir com os orientadores |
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

- Com o dataset conhecido, a árvore deve ficar bem acima da referência sem modelo.
- Com o dataset não visto, o resultado deve ser pior. O tamanho dessa queda é o que o
  passo mede.
- Nos próprios registros de treino, a árvore sem limite de profundidade deve acertar quase tudo. Se a
  validação ficar bem abaixo do treino, a árvore decorou.

## Obtido

Executado em 07/12/2026 na máquina onde estão os dados (commit `e70e711`). Os números são os
de `resultados/arvore/p05_resumo.json` e `resultados/arvore/p05_metricas.csv`.

**Ajustes de apresentação, em 07/12/2026.** Os rótulos "no treino" e "fora do treino" foram
trocados por "dataset conhecido" e "dataset não visto", porque "fora do treino" podia ser lido
como "na validação". A acurácia balanceada ainda não foi tratada com
os orientadores. Por isso ela deixou de ser o número de destaque: a nota e o gráfico principal
mostram agora a acurácia, a acurácia balanceada e o F1-macro lado a lado, cada uma com o seu
piso sem modelo. Nenhum número medido mudou: o resumo e as figuras foram refeitos a partir dos
resultados gravados, com `python passos/p05_linha_de_base/executar.py --redesenhar`. A figura
das duas métricas foi incorporada à figura b, e a do custo passou a se chamar `p05_e_custo`.

**As tabelas abaixo são escritas pelo script, e não digitadas.** Ficam também em
`resultados/arvore/p05_tabelas.md`. Um teste (`tests/test_nota_p05.py`) confere que todo número
citado no restante desta nota existe nos arquivos de resultado.

<!-- tabelas-arvore:inicio -->
**A linha de base nas três métricas** (média dos três datasets, na validação):

|  | Acurácia | Acurácia balanceada | F1-macro |
|---|---|---|---|
| Dataset conhecido, treino com os três datasets (cenário A) | 0,927 | 0,928 | 0,853 |
| Dataset conhecido, treino com dois datasets | 0,928 | 0,929 | 0,854 |
| Dataset não visto | 0,567 | 0,406 | 0,383 |
| Melhor resposta fixa, sem modelo | 0,845 | 0,500 | 0,457 |
| Erro de desempenho (1 − a métrica, com o dataset conhecido) | 0,073 | 0,072 | 0,147 |
| Erro de generalização (1 − a métrica, com o dataset não visto) | 0,433 | 0,594 | 0,617 |

**Custo:** 0,272 microssegundo por registro (mínimo 0,243 e máximo 0,484, em 65.536 registros).

**Dataset por dataset, com o piso de cada métrica:**

| Dataset | Métrica | Dataset conhecido (cenário A) | Dataset não visto | Melhor resposta fixa |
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

**Dataset não visto, medido na validação:**

| Dataset medido | Cenário | Recall de ataque | Recall de benigno | Precisão | Acurácia | Acurácia balanceada | F1-macro | MCC |
|---|---|---|---|---|---|---|---|---|
| UNSW | B | 0,066 | 0,854 | 0,078 | 0,731 | 0,460 | 0,457 | −0,085 |
| ToN | C | 0,184 | 0,520 | 0,541 | 0,267 | 0,352 | 0,267 | −0,291 |
| CIC | D | 0,065 | 0,746 | 0,016 | 0,704 | 0,405 | 0,426 | −0,106 |
| Média |  | 0,105 | 0,707 | 0,212 | 0,567 | 0,406 | 0,383 | −0,161 |

**Matriz de confusão na validação** (ataque é a classe positiva):

| Dataset | Situação | Cenário | Ataques detectados | Ataques que passaram | Benignos acertados | Alarmes falsos | Alarmes falsos em cada 1.000 alarmes |
|---|---|---|---|---|---|---|---|
| UNSW | conhecido | A | 5.334 | 235 | 29.037 | 931 | 149 |
| UNSW | não visto | B | 368 | 5.201 | 25.592 | 4.376 | 922 |
| ToN | conhecido | A | 263.431 | 16.133 | 85.775 | 5.383 | 20 |
| ToN | não visto | C | 51.431 | 228.133 | 47.444 | 43.714 | 459 |
| CIC | conhecido | A | 72.247 | 9.212 | 1.085.383 | 160.394 | 689 |
| CIC | não visto | D | 5.298 | 76.161 | 928.829 | 316.948 | 984 |

**Medido nos próprios registros de treino** (para ver se o modelo decorou):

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

- **Em domínio conhecido, a árvore detecta bem.** No UNSW e no ToN, as três métricas ficam
  entre 0,925 e 0,967. O ponto fraco é o CIC: a precisão é 0,311, ou seja, de cada 1.000
  alarmes, 689 são falsos (160.394 alarmes falsos contra 72.247 detecções).
- **Em domínio não visto, a árvore não supera a melhor resposta fixa.** Isso vale nas três
  métricas e nos três datasets, ou seja, nas 9 comparações. No F1-macro do UNSW a diferença é
  mínima: 0,4569 contra 0,4575. O MCC é negativo nos três. De cada 1.000 ataques, a árvore
  detecta 66 no UNSW, 184 no ToN e 65 no CIC. Eu esperava uma queda; não esperava que ficasse
  abaixo da referência sem modelo. Eu não sei a causa: este passo mede a queda, não a explica.
- **A queda não vem do treino menor.** Com o dataset conhecido e o treino com só dois datasets (103.952
  registros), as três métricas ficam praticamente iguais às do cenário A: 0,928, 0,929 e 0,854
  contra 0,927, 0,928 e 0,853. A queda vem de o domínio não ter sido visto.
- **A árvore decorou o treino.** Medida nos próprios registros de treino, ela erra 3 dos 155.928 registros, e as
  três métricas valem 1,000. Na validação, a acurácia balanceada é 0,963, 0,942 e 0,879. A
  árvore do cenário A tem profundidade 55 e 10.471 folhas.
- **Os únicos erros nos próprios registros de treino são 3 ataques classificados como benigno** no cenário A (2 no
  UNSW e 1 no CIC), 1 no cenário C e 2 no cenário D, e nenhum no cenário B. O número e a
  distribuição são compatíveis com as 3 combinações de atributos que o Passo 4 achou com
  rótulos diferentes entre datasets.
- **Por tipo de ataque, com o dataset não visto quase nada é detectado.** Dos 25 tipos do gráfico, 12
  têm recall abaixo de 0,100 e só 2 passam de 0,500 (`ddos attack-loic-udp`, 0,912, e
  `ddos attacks-loic-http`, 0,654). Os tipos dominantes caem assim: `exploits` de 0,973 para
  0,022; `xss` de 0,943 para 0,229; `dos attacks-hulk` de 1,000 para 0,001.
- **Mesmo com o dataset conhecido, quatro tipos ficam abaixo de 0,800:** `infilteration`
  (0,178), `scanning` (0,422), `ransomware` (0,500) e `analysis` (0,781). A `infilteration` é
  o tipo que, no Passo 1, tinha registros idênticos a registros benignos.
- **Os dois tipos que não têm nenhum registro no treino balanceado** (`ftp-bruteforce` e `dos attacks-slowhttptest`)
  não foram detectados na validação do CIC: 0 de 3 e 0 de 2. São só 5 registros.
- **As três métricas contam histórias diferentes.**
  - **Acurácia.** O piso dela muda com a proporção de benignos do dataset: 0,843 no UNSW,
    0,754 no ToN e 0,939 no CIC. Por isso um mesmo valor quer dizer coisas diferentes em cada
    dataset. Exemplo: com o CIC não visto, a acurácia é 0,704, e a árvore detecta 65 de cada
    1.000 ataques. E, com o CIC conhecido, a acurácia é 0,872, abaixo do piso de 0,939, embora
    a árvore detecte 887 de cada 1.000 ataques.
  - **Acurácia balanceada.** O piso é 0,500 em qualquer dataset, o que permite comparar um
    dataset com outro. O que ela não vê são os alarmes falsos em um dataset com muito benigno:
    com o CIC conhecido, ela vale 0,879 com precisão de 0,311.
  - **F1-macro.** Pune os alarmes falsos: no mesmo caso do CIC, vale 0,694. O piso dele muda
    com o dataset: 0,457 no UNSW, 0,430 no ToN e 0,484 no CIC.
  - Com o dataset conhecido, a acurácia e a acurácia balanceada quase coincidem (0,967 e 0,963
    no UNSW; 0,942 e 0,942 no ToN; 0,872 e 0,879 no CIC). A diferença aparece com o dataset não visto.
- **Correção de 07/12/2026.** Na primeira versão desta nota, eu comparei o F1-macro só com
  quem responde sempre benigno e escrevi que, com o ToN não visto, ele ficava acima do piso
  (0,267 contra 0,197). A comparação justa é com a melhor resposta fixa, que no ToN é
  responder sempre ataque (0,430). Contra ela, o F1-macro fica abaixo.
- **O custo acompanha o tamanho da árvore.** Os quatro cenários usam os mesmos 37 atributos e
  têm tempos diferentes: 0,272 (10.471 folhas), 0,259 (8.513), 0,242 (7.370) e 0,186 (4.655)
  microssegundo por registro.
- **As 13 verificações passaram.**

**Previsto contra obtido:** as referências sem modelo e os tamanhos dos treinos bateram
exatamente. A expectativa de queda com o dataset não visto se confirmou, com tamanho maior do que eu
supunha. A expectativa de a árvore acertar quase tudo nos próprios registros de treino se confirmou.

Validado em: aguardando.

## Gráficos

Em `figuras/arvore/`:

| Arquivo | O que mostra | Pergunta que responde |
|---|---|---|
| `p05_a_desempenho.png` | As métricas do cenário A na validação de cada dataset | A árvore com tudo detecta bem? |
| `p05_b_dentro_e_fora_do_treino.png` | Cada dataset, conhecido (treino com três e com dois datasets) e não visto, em três métricas (acurácia, acurácia balanceada e F1-macro), cada uma com o piso da melhor resposta fixa | Quanto se perde em um domínio não visto? E o que cada métrica mostra? |
| `p05_c_recall_de_ataque_e_de_benigno.png` | Os dois recalls, com o dataset conhecido e com o dataset não visto | O erro vem de deixar passar ataque ou de alarme falso? |
| `p05_d_recall_por_tipo_de_ataque.png` | O recall de cada tipo de ataque, nos dois casos | O tipo dominante esconde os outros? |
| `p05_e_custo.png` | O tempo de inferência e o tamanho da árvore de cada cenário | Qual é o custo de partida? |

## Verificações

O script confere e grava em `resultados/arvore/p05_verificacoes.json`:

- o treino é o do Passo 4, com a mesma quantidade de cada dataset, metade benigno e metade
  ataque;
- a validação de cada dataset é a do Passo 3;
- cada cenário treinou só com os datasets que devia;
- em toda medida, a matriz de confusão soma o total de registros avaliados;
- as métricas estão entre 0 e 1 (o MCC, entre −1 e 1);
- sem modelo, a acurácia balanceada é 0,500 em todos os datasets;
- com o dataset conhecido, o modelo fica acima da referência sem modelo. Esta só avisa.

Os testes automáticos conferem as fórmulas das métricas contra as do scikit-learn.

## Limites desta linha de base

- **Uma seed só.** Com uma única execução, eu não sei quanto os números variam por acaso.
  Diferenças pequenas entre a linha de base e o NSGA-II não poderão ser lidas como ganho.
- **Treinos de tamanhos diferentes.** O cenário A tem 155.928 registros e os de generalização,
  103.952. Para separar o efeito do domínio não visto do efeito do treino menor, o gráfico b
  mostra também o dataset conhecido com o treino de dois datasets.
- **Tipos raros.** Dois tipos do CIC não estão no treino balanceado, e outros três têm 3 ou 4
  registros.
- **Rótulo binário e tipo dominante.** No ToN e no CIC, "ataque" é principalmente `xss` e
  `dos attacks-hulk`.
- **Árvore sem ajuste.** Configuração padrão, sem limite de profundidade.
- **O tempo depende da máquina.** Só se comparam tempos medidos na mesma máquina.

## O que este passo decide para o próximo

- A referência para o NSGA-II. Com o dataset conhecido: acurácia de 0,927, acurácia
  balanceada de 0,928 e F1-macro de 0,853. Com o dataset não visto: 0,567, 0,406 e
  0,383. Custo de 0,272 microssegundo por registro.
- A pergunta para os orientadores: qual das três métricas é o erro do NSGA-II? Os números
  mostram o que cada uma vê e o que esconde. Enquanto eles não decidirem, as três seguem lado
  a lado e nenhuma é tratada como o erro.
- O custo, na 2ª passada do NSGA-II, vai refletir também o tamanho da árvore, e não só a
  seleção de atributos. Vale decidir se a árvore continua sem limite de profundidade.
