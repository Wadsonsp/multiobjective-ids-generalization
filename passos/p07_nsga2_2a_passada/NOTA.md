# Passo 7 — NSGA-II, 2ª passada: 3 atributos e três objetivos

**O plano mudou em 27/12/2026:** a comparação passou de dois para nove classificadores. O
que vale agora está na seção "Mudança de plano em 27/12/2026", mais abaixo.

Situação do texto original: **escrito antes da execução, em 17/12/2026,** para a árvore de
decisão e a MLP. As seções "Pergunta", "O que será
feito", "Regras declaradas antes de rodar" e "Previsto" não mudam depois que a busca rodar. O
que a execução mostrar entra em "Obtido".

## Pergunta

Com a quantidade de atributos da linha de base (3), quais seleções são ótimas em erro de
desempenho, erro de generalização e custo? E como a fronteira da árvore de decisão se compara
com a da MLP e com a linha de base?

A linha de base é a solução escolhida no Passo 6: a árvore de decisão com os atributos
IN_BYTES, LONGEST_FLOW_PKT e TCP_WIN_MAX_IN. No Passo 6 ela teve erro de 0,082 com o dataset
conhecido e de 0,620 com o dataset não conhecido.

## O que será feito

1. **Medir a linha de base** nesta máquina: os dois erros e, com 7 repetições, o tempo de
   treino e o tempo de inferência. Fica a mediana de cada tempo. Esses dois números são os
   divisores do custo, os mesmos para a árvore e para a MLP.
2. **Rodar o NSGA-II com a árvore de decisão:** população de 24, 100 gerações, seed 42. Toda
   seleção tem exatamente 3 dos 37 atributos. Cada seleção nova pede 4 modelos: o do cenário
   A, com os três datasets, e um para cada dataset deixado de fora.
3. **Rodar a mesma busca com a MLP,** com os mesmos dados, a mesma seed e os mesmos divisores
   do custo.
4. **Medir de novo os tempos das soluções da fronteira** de cada busca, com 5 repetições, e
   os da linha de base, para ver quanto os tempos da máquina se deslocaram durante a busca.
5. **Comparar as duas fronteiras entre si e com a linha de base.** Essa parte é feita depois
   das duas buscas, a partir dos arquivos gravados; o script da busca entrega uma fronteira
   por classificador.

Só uma busca roda de cada vez, e nada mais pesado roda na máquina durante a busca, porque o
custo é tempo medido.

Os três objetivos, todos a minimizar e todos medidos na validação:

| Objetivo | Como é medido |
|---|---|
| Erro de desempenho | 1 − F1-macro com o dataset conhecido: cenário A, média simples dos três datasets |
| Erro de generalização | 1 − F1-macro com o dataset não conhecido: média simples dos três cenários com um dataset deixado de fora |
| Custo | Raiz quadrada de (tempo de treino do cenário A ÷ o da linha de base) × (tempo de inferência ÷ o da linha de base). A linha de base tem custo 1 |

O conjunto de teste não é lido.

## Regras declaradas antes de rodar

| Regra | De quem é |
|---|---|
| Quantidade de atributos fixa em 3; linha de base; comparação entre árvore de decisão e MLP; três objetivos | Orientadores |
| Uma busca para cada classificador | Minha, em 17/12/2026 |
| Custo com tempo de treino e tempo de inferência em um número só, pela regra de [`REGRA_DO_CUSTO.md`](REGRA_DO_CUSTO.md) | Minha, validada em 17/12/2026, a confirmar com os orientadores |
| População de 24, 100 gerações, seed 42: as mesmas da 1ª passada | Minha, a confirmar |
| Operadores que mantêm a quantidade de atributos: sorteio de 3 atributos na população inicial; no cruzamento, o filho fica com os atributos comuns aos dois pais e completa com sorteados entre os que só um deles tem; na mutação, um atributo marcado é trocado por um não marcado. O cruzamento acontece em 90 % dos pares e a mutação em todos os filhos, que são os valores padrão do pymoo. Os operadores da 1ª passada não servem aqui, porque quase toda seleção que eles geram tem outra quantidade | Minha, a confirmar |
| A fronteira de cada busca é tirada de todas as seleções avaliadas, e não só da população final | Minha, como na 1ª passada |
| O custo que entra na busca vem de uma medida de cada tempo. Os tempos medidos de novo nas soluções da fronteira ficam ao lado, sem substituir os da busca | Minha, a confirmar |
| Este passo não escolhe uma solução. Ele entrega as duas fronteiras e a comparação com a linha de base | Minha, a confirmar |
| A linha de base continua sendo a solução do Passo 6, mesmo que a busca com a árvore ache uma seleção de 3 atributos com erro menor | Minha, a confirmar |

## Previsto

Escrevo aqui o que eu espero, para comparar depois. Nada disto é resultado.

- **A busca com a árvore deve achar seleções de 3 atributos com erro de desempenho menor que o
  da linha de base.** A 1ª passada avaliou 223 das 7.770 seleções de 3 atributos, e a linha de
  base é a melhor só entre essas.
- **Não espero uma seleção que melhore muito o erro de generalização.** Com o dataset não
  conhecido, o resultado tem sido ruim em todos os passos, e a causa ainda é desconhecida.
- **Espero que a MLP tenha erro de desempenho maior que o da árvore** e tempo de treino maior.
  Sobre o tempo de inferência eu não tenho expectativa firme: a minha hipótese era a árvore
  mais rápida, mas uma medida com dados inventados, do tamanho do treino, deu tempos
  parecidos.
- **Na busca com a MLP, o custo deve variar pouco de uma seleção para outra,** porque toda MLP
  de 3 atributos tem a mesma arquitetura. É o primeiro limite descrito em `REGRA_DO_CUSTO.md`.
- **Cada busca deve avaliar menos de 2.400 seleções,** porque uma seleção que reaparece não é
  medida de novo.

## Limites conhecidos antes de rodar

- **Uma seed só.** A MLP depende mais da seed do que a árvore.
- **O tempo muda de uma medida para outra.** No Passo 6, a mesma seleção medida em dois dias
  teve diferença mediana de 6,5 % no tempo de treino e de 2,6 % no de inferência. No treino, a
  diferença foi quase toda no mesmo sentido: o segundo dia foi mais lento. Um deslocamento
  assim, entre a medida da linha de base e o fim da busca, desloca o custo de todas as
  soluções; por isso a linha de base é medida de novo no fim.
- **Uma medida só pode tirar uma solução da fronteira.** O custo da busca vem de uma medida de
  cada tempo. Uma medida lenta, por acaso, pode deixar de fora uma solução que estaria na
  fronteira, e a medida nova só cobre as que já estão nela.
- **A busca não mede todas as seleções.** São 7.770 possíveis e até 2.400 avaliações por
  classificador. Medir todas é possível e fica como ponto a levar aos orientadores.
- **A MLP aprende com 90 % do treino,** porque 10 % ficam para a parada antecipada.

## Mudança de plano em 27/12/2026

Escrito antes da nova execução. As seções acima ficam como foram escritas em 17/12/2026; o que
esta seção diz vale no lugar delas, onde houver diferença.

**O que aconteceu.** As duas buscas descritas acima rodaram em 18/12/2026. Depois disso, a
orientação de 26/12/2026 pediu a comparação com mais classificadores. Os resultados de
18/12/2026 não são usados: eles saíram da pasta `resultados/` e continuam no histórico do
repositório (commit `e3e154a`). As buscas da árvore de decisão e da MLP são refeitas junto com
as dos outros classificadores, com o mesmo código e os mesmos divisores do custo. As decisões
estão em [`ORIENTACOES.md`](../../ORIENTACOES.md), com os números 26 a 36.

**O que muda.**

| O que | Como fica | De quem é |
|---|---|---|
| Classificadores | Nove: árvore de decisão, MLP, Random Forest, Extra Trees, XGBoost, LightGBM, regressão logística, LDA e kNN (decisões 27 e 30) | Vários classificadores: orientação de 26/12/2026. A lista: minha |
| Processadores | Um processador para todos os classificadores, porque o custo é tempo de relógio (decisão 34) | Minha, em 27/12/2026 |
| Medida completa | Com seis classificadores, todas as seleções de 1, de 2 e de 3 atributos são medidas: 37 + 666 + 7.770 = 8.473 seleções por classificador. Ordem: LDA, regressão logística, árvore de decisão, XGBoost, MLP e LightGBM, do mais rápido para o mais lento. Script: `medida_completa.py` | Minha, em 27/12/2026 |
| Busca com esses seis | O NSGA-II roda depois e usa as medidas da medida completa, sem medir nenhuma seleção de novo. Ele ainda treina para medir de novo os tempos das soluções da fronteira e os da linha de base. Com a medida completa pela metade, a busca não começa | Minha, em 27/12/2026 |
| Random Forest e Extra Trees | Só a busca, sem a medida completa, que levaria dias com cada um | Minha, em 27/12/2026 |
| kNN | Fica para depois dos outros oito (decisão 33) | Minha, em 27/12/2026 |
| Ordem das seleções na medida completa | Da menor quantidade de atributos para a maior; dentro de cada quantidade, sorteada com a seed 42, a mesma para todos os classificadores. Com a ordem sorteada, uma mudança lenta nos tempos da máquina não se confunde com os atributos dentro de uma quantidade. Entre as quantidades e entre os classificadores, o que mostra uma mudança assim é a conferência da linha de base | Minha, a confirmar |
| Linha de base durante a medida completa | Os divisores do custo são medidos uma vez. Eles são conferidos, sem serem trocados, no começo de cada sessão, a cada 1.000 seleções ou a cada hora (o que vier primeiro) e no fim de cada classificador | Minha, a confirmar |
| Seleção que um classificador não consegue treinar | Fica registrada, com o erro que deu, e a medida segue. A verificação do fim acusa a falta. Com mais de 50 seleções assim, a medida desse classificador para, e a execução passa para o classificador seguinte | Minha, a confirmar |
| Processadores durante a medida | Em cada seleção fica registrado o tempo de processador dividido pelo tempo de relógio. Acima de 1,05 no total do classificador, a verificação falha, porque fere a regra de um processador. Abaixo de 0,95, ela avisa: o processo ficou esperando, e a máquina pode ter estado ocupada com outra coisa | Minha, a confirmar |

**O que continua em aberto.** A quantidade de atributos (fixa em 3, ou livre como quarto
objetivo) e a regra do custo ainda dependem dos orientadores. A medida completa serve aos
dois caminhos, e os dois tempos de cada seleção ficam gravados separados.

**Previsto para a medida completa.** Pela medida de tempo de 27/12/2026
(`resultados/p07_tempo_resumo.json`), os seis classificadores somam 98,6 horas de máquina. É
uma previsão, tirada de poucas seleções de cada quantidade.

**Limite conhecido antes de rodar: uma medida só de cada tempo.** Na medida de tempo de
27/12/2026, o tempo de treino da mesma seleção, medido três vezes, variou até 18,8 % no LDA e
até 26,2 % na regressão logística. Uma diferença de custo dessa ordem entre duas seleções do
mesmo classificador pode ser só da medida. Por isso a fronteira de um classificador, no eixo
do custo, pode guardar seleções que tiveram uma medida favorável. Entre a maioria dos
classificadores a diferença de custo é muito maior do que isso. Há dois pares de custo
parecido na medida de tempo, em que a diferença também é dessa ordem: o LDA e a regressão
logística, e a MLP e o XGBoost. A busca mede de novo, com repetições, os tempos das soluções
da fronteira; e os dois tempos de cada seleção ficam gravados.

**Limite conhecido antes de rodar: dois atributos de valores extremos (decisão 35).** Dois atributos têm poucos registros com
valores gigantescos: DST_TO_SRC_SECOND_BYTES e SRC_TO_DST_SECOND_BYTES. Depois da
padronização, os valores distintos deles no treino caem de 17.251 para 2 e de 23.476 para 4
(`resultados/p07_diagnostico_atributos.csv`). A MLP, a regressão logística, o LDA e o kNN usam
a padronização e, por isso, rodam praticamente sem esses dois atributos. A árvore de decisão,
a Random Forest, as Extra Trees, o XGBoost e o LightGBM não são afetados. Nada é tratado
antes da padronização. Parte da diferença entre as duas famílias de classificadores pode vir
desse preparo dos dados.

## Obtido

A preencher depois da execução.
