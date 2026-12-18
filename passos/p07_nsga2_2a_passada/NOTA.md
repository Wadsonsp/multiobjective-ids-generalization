# Passo 7 — NSGA-II, 2ª passada: árvore de decisão e MLP, com 3 atributos e três objetivos

Situação: **escrito antes da execução, em 17/12/2026.** As seções "Pergunta", "O que será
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

## Obtido

A preencher depois da execução.
