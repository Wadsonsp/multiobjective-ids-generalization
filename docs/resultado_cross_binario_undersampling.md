# Cross-dataset do E2 em binário, com random undersampling (02/12/2026)

Este documento resume o que eu executei para atender à orientação de 01/12/2026: tratar
o desbalanceamento com random undersampling, com uma seed. Os números vêm de
`Resultados/diagnosticos/cross_binario_undersampling/` e de
`Resultados/diagnosticos/limiar_por_classe/`. O protocolo está na Entrada 011 do diário e
a leitura, na Entrada 012.

## O que foi feito

- Rótulo binário (benigno contra ataque) nas seis direções do cross-dataset do E2.
- Árvore de decisão de profundidade 8, seed 42, nas cinco máscaras que o E2 já tinha
  escolhido (baseline e S1 a S4). A busca do NSGA-II não foi refeita.
- Três condições de treino: pesos balanceados, sem pesos, e random undersampling de 1
  para 1 (sem pesos). O teste é sempre o dataset de destino inteiro.
- A leitura binária do E2 original (árvore treinada com todas as classes e pesos
  balanceados) entra como referência.

## O treino antes e depois do undersampling

| Dataset | Benigno antes | Ataque antes | Classe reduzida | Registros depois |
|---|---|---|---|---|
| UNSW | 1.911.666 (96,2 %) | 75.079 | benigno | 150.158 |
| ToN | 3.601.194 (27,4 %) | 9.534.556 | ataque | 7.202.388 |
| CIC | 16.635.366 (88,0 %) | 2.258.089 | benigno | 4.516.178 |

Depois do sorteio, cada treino tem 50,0 % de benigno e 50,0 % de ataque.

## Resultado 1: baseline (37 atributos), média das seis direções

| Condição | Recall de ataque | Recall do benigno | Precisão de ataque | F1-macro binário | Acurácia balanceada |
|---|---|---|---|---|---|
| E2 original (todas as classes, pesos) | 0,698 | 0,281 | 0,286 | 0,356 | 0,490 |
| Binário, pesos balanceados | 0,362 | 0,779 | 0,315 | 0,450 | 0,571 |
| Binário, sem pesos | 0,237 | 0,694 | 0,225 | 0,351 | 0,466 |
| Binário, undersampling de 1 para 1 | 0,401 | 0,745 | 0,319 | 0,464 | 0,573 |

Referências sem modelo: responder sempre "benigno" dá F1-macro binário médio de 0,391; a
melhor resposta fixa para cada destino ("benigno" no UNSW e no CIC, "ataque" no ToN) dá
0,460.

## Resultado 2: as máscaras do E2, com undersampling

| Solução | Atributos | Recall de ataque | Recall do benigno | F1-macro binário | Acurácia balanceada |
|---|---|---|---|---|---|
| Baseline | 37 | 0,401 | 0,745 | 0,464 | 0,573 |
| S1 | 7 | 0,073 | 0,799 | 0,390 | 0,436 |
| S2 | 8 | 0,054 | 0,832 | 0,392 | 0,443 |
| S3 | 11 | 0,063 | 0,867 | 0,403 | 0,465 |
| S4 | 12 | 0,109 | 0,860 | 0,442 | 0,484 |

## Resultado 3: baseline com undersampling, por direção

| Direção | Recall de ataque | Recall do benigno | F1-macro binário | Melhor resposta fixa |
|---|---|---|---|---|
| UNSW→ToN | 0,502 | 0,847 | 0,590 | 0,421 |
| UNSW→CIC | 0,028 | 0,644 | 0,370 | 0,468 |
| ToN→UNSW | 0,775 | 0,405 | 0,332 | 0,490 |
| ToN→CIC | 0,940 | 0,816 | 0,733 | 0,468 |
| CIC→UNSW | 0,095 | 0,937 | 0,510 | 0,490 |
| CIC→ToN | 0,065 | 0,819 | 0,249 | 0,421 |

## Resultado 4: ataques de classes conhecidas e de classes nunca vistas (baseline)

A classe conta como conhecida quando existia, com o mesmo nome, no dataset de treino. Só
há ataques conhecidos em duas direções (entre UNSW e ToN); nas seis há ataques nunca
vistos.

| Condição | Recall nos conhecidos (2 direções) | Recall nos nunca vistos (6 direções) | Recall do benigno |
|---|---|---|---|
| E2 original (todas as classes, pesos) | 0,824 | 0,692 | 0,281 |
| Binário, pesos balanceados | 0,395 | 0,366 | 0,779 |
| Binário, sem pesos | 0,312 | 0,238 | 0,694 |
| Binário, undersampling de 1 para 1 | 0,687 | 0,400 | 0,745 |

## Tempo de treino e teste por máscara (baseline, em segundos)

| Dataset de treino | Pesos balanceados | Undersampling de 1 para 1 |
|---|---|---|
| UNSW | 41,5 | 12,8 |
| ToN | 183,3 | 113,3 |
| CIC | 426,2 | 94,0 |

O tempo inclui treinar a árvore e testar nos outros dois datasets.

## Como eu leio estes resultados

1. **O undersampling melhorou o baseline.** É a condição com maior F1-macro binário
   (0,464) e maior acurácia balanceada (0,573). Em relação ao treino sem balanceamento,
   sobem o recall de ataque (de 0,237 para 0,401) e o recall do benigno (de 0,694 para
   0,745).
2. **Em binário, undersampling e pesos balanceados quase empatam** (0,464 e 0,450), como
   era de esperar: os dois igualam a influência das classes. O undersampling treina mais
   rápido.
3. **O excesso de alarmes do E2 original vinha do treino com todas as classes.** Em
   binário o comportamento se inverte: o recall do benigno passa de 0,281 para 0,745 e o
   recall de ataque cai de 0,698 para 0,401.
4. **As máscaras que o E2 escolheu não transferem a detecção de ataques.** Com
   undersampling, o recall de ataque de S1 a S4 fica entre 0,054 e 0,109 e a acurácia
   balanceada fica abaixo de 0,500. O baseline, com os 37 atributos, é melhor que todas.
   Isso confirma o diagnóstico da Entrada 009: o objetivo antigo premiava reconhecer
   benigno.
5. **A generalização continua sem estar demonstrada.** Na média, o baseline com
   undersampling (0,464) supera responder sempre "benigno" (0,391), mas empata com a
   melhor resposta fixa por destino (0,460). Ele ganha com folga em duas direções
   (UNSW→ToN e ToN→CIC), fica 0,020 acima em uma (CIC→UNSW) e perde em três.
6. **Sobre os ataques que o modelo não conhece:** dentro do binário, o undersampling
   sobe o recall nas classes nunca vistas de 0,238 (sem balanceamento) para 0,400, sem
   custo no recall do benigno. Contra o E2 original (0,692), o recall é menor, e o do
   benigno é muito maior.

## Complemento: regra de decisão sem retreino no E3 (validação e teste)

Eu calibrei na validação o limiar por classe e a correção de prior para as MLPs do
baseline, da S22 e da S10. A classe guardada, escolhida pela regra dos 5 % dos falsos
alarmes, foi `infilteration`. As escolhas ficaram gravadas em
`limiares_antes_do_teste.json`, e o teste foi lido uma única vez, em 02/12/2026.

Teste reservado do E3:

| Solução | Regra | F1-macro | Acurácia | Recall do benigno | Recall de ataque | Precisão de ataque |
|---|---|---|---|---|---|---|
| Baseline (37) | atual | 0,532 | 0,572 | 0,449 | 0,991 | 0,413 |
| Baseline (37) | limiar de 0,95 em `infilteration` | 0,538 | 0,789 | 0,754 | 0,983 | 0,609 |
| Baseline (37) | correção de prior, alfa 0,1 | 0,544 | 0,639 | 0,539 | 0,987 | 0,455 |
| S22 (21) | atual | 0,533 | 0,574 | 0,463 | 0,990 | 0,418 |
| S22 (21) | limiar de 0,8 em `infilteration` | 0,538 | 0,801 | 0,781 | 0,982 | 0,636 |
| S22 (21) | correção de prior, alfa 0,2 | 0,550 | 0,784 | 0,756 | 0,980 | 0,611 |
| S10 (8) | atual | 0,463 | 0,471 | 0,323 | 0,993 | 0,364 |
| S10 (8) | limiar de 0,8 em `infilteration` | 0,462 | 0,689 | 0,627 | 0,984 | 0,507 |
| S10 (8) | correção de prior, alfa 0,1 | 0,471 | 0,563 | 0,453 | 0,985 | 0,413 |

Como eu leio:

1. **Um único limiar, sem treinar de novo, recupera boa parte do tráfego benigno.** Na
   S22, o recall do benigno sobe de 0,463 para 0,781, e os registros benignos barrados
   caem de 2.013.024 para 820.646. O recall de ataque passa de 0,990 para 0,982.
2. **A precisão de ataque sobe de 0,418 para 0,636.** De cada 1.000 alarmes da S22,
   os falsos caem de cerca de 582 para cerca de 364.
3. **O F1-macro quase não muda** (0,533 para 0,538 com o limiar; 0,550 com a correção de
   prior). O ganho está no ponto de operação, que o F1-macro não mostrava.
4. **O ganho no teste é menor que na validação**, como previsto: na validação o recall
   do benigno da S22 chegou a 0,887. No teste, depois do limiar, 69,4 % dos falsos
   alarmes que restam vão para `scanning`, desvio que a validação não mostrou. O recall
   do benigno do ToN continua baixo (0,162 na S22), enquanto o do CIC sobe de 0,531 para
   0,945.
5. **A conclusão principal do E3 se mantém:** com qualquer das três regras, a S22
   iguala ou supera o baseline com 21 dos 37 atributos.

A ideia desta regra surgiu depois de eu ter visto a matriz de confusão do teste; a
classe guardada e os limiares foram escolhidos só na validação, por regra declarada, mas
a análise deve ser lida como exploratória.

## Limites

- Uma seed (42).
- As máscaras vêm da busca com o objetivo antigo. Não houve busca nova; por isso não há
  HV (hipervolume) novo.
- A árvore em binário não é o mesmo modelo do E2, que foi treinado com todas as classes.
- O teste do cross-dataset é o dataset de destino inteiro, o mesmo usado pelo objetivo
  da busca do E2.
- A regra de decisão do E3 é uma análise exploratória, feita depois de o teste já ter
  sido visto uma vez com a regra atual.

## Arquivos

- `Resultados/diagnosticos/cross_binario_undersampling/`: `01_medias_por_condicao`,
  `02_por_direcao_*`, `03_balanceamento_do_treino`, `05_` e `06_ataques_conhecidos_e_nunca_vistos`,
  `medias.csv`, `resultados.csv`, `recall_por_classe.csv`, `resumo.json` e `protocolo.json`.
- `Resultados/diagnosticos/limiar_por_classe/`: `limiar_resumo_teste`, curvas, gráficos
  de antes e depois na validação e no teste, `limiares_antes_do_teste.json` e
  `teste_com_limiar.json`.
- `Resultados/diagnosticos/cross_binario.log`: registro da execução.
