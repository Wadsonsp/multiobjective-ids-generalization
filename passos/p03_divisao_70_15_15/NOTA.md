# Passo 3 — Divisão em 70 % treino, 15 % validação e 15 % teste

## Pergunta

A divisão em 70, 15 e 15 manteve a composição do dataset nas três partes?

## O que foi feito

Cada dataset limpo (Passo 2) é dividido em três arquivos, gravados em `dados/p03_divisao/`,
fora do GitHub:

- **treino (70 %):** o modelo aprende com ele. É a única parte que será balanceada, no Passo 4;
- **validação (15 %):** o NSGA-II usa para dar nota a cada seleção de atributos;
- **teste (15 %):** fica guardado e é lido uma única vez, no fim.

O sorteio usa a seed 42 e é estratificado pelo tipo do registro: "benign" ou o nome do tipo de
ataque.

Como rodar: `python passos/p03_divisao_70_15_15/executar.py`

## Por que estratificar

Estratificar é sortear dentro de cada tipo, e não no dataset inteiro. Três motivos:

1. **Cada parte precisa ser uma miniatura do dataset.** Se a validação tiver uma proporção de
   benigno e o teste outra, a mesma seleção de atributos recebe notas diferentes só por causa da
   composição, e as duas notas deixam de ser comparáveis.
2. **A validação guia a busca e o teste dá o número final.** Se as duas não se parecem, o
   NSGA-II otimiza para uma coisa e o resultado mede outra.
3. **Tipos raros somem em um sorteio simples.** O `dos attacks-slowhttptest` do CIC ficou com 15
   registros depois da limpeza. Em um sorteio simples, ele teria 17,0 % de chance de ficar sem
   nenhum registro na validação ou no teste. Estratificando, todo tipo com 3 registros ou mais
   aparece nas três partes.

Como o tipo já diz se o registro é benigno ou ataque, estratificar pelo tipo garante também a
proporção entre benigno e ataque.

## Decisões deste passo

| Decisão | Motivo | Situação |
|---|---|---|
| Dividir cada dataset em 70, 15 e 15 antes de balancear | O balanceamento vale só para o treino | Orientadores, em 04/12/2026 |
| Estratificar pelo tipo do registro | Os três motivos acima | Minha, a confirmar |
| Repartir cada tipo pelo método dos maiores restos | Cada tipo fica o mais perto possível de 70, 15 e 15, e nenhum registro se perde no arredondamento | Minha |
| Validação e teste não são balanceados | Orientador 2: a mesma quantidade de eventos é só para o treinamento | Orientador 2 |

## Previsto

Escrito antes de rodar. A repartição depende só das contagens do Passo 2, então estes números
devem bater exatamente.

| Dataset | Treino | Validação | Teste | Benigno nas três partes |
|---|---|---|---|---|
| UNSW | 165.840 | 35.537 | 35.535 | 84,3 % |
| ToN | 1.730.025 | 370.722 | 370.717 | 24,6 % |
| CIC | 6.193.772 | 1.327.236 | 1.327.233 | 93,9 % |

| Dataset | Ataques no treino | Ataques na validação | Ataques no teste |
|---|---|---|---|
| UNSW | 25.988 | 5.569 | 5.567 |
| ToN | 1.304.621 | 279.564 | 279.559 |
| CIC | 380.144 | 81.459 | 81.456 |

Tipos mais raros (treino, validação, teste):

| Dataset | Tipo | Registros | Estratificado | Chance de parte vazia no sorteio simples |
|---|---|---|---|---|
| CIC | `dos attacks-slowhttptest` | 15 | 11, 2 e 2 | 17,0 % |
| CIC | `ftp-bruteforce` | 19 | 13, 3 e 3 | 9,0 % |
| CIC | `sql injection` | 46 | 32, 7 e 7 | 0,1 % |
| UNSW | `worms` | 50 | 35, 8 e 7 | 0,1 % |
| ToN | `backdoor` | 137 | 96, 21 e 20 | menos de 0,1 % |

## Obtido

Executado em 04/12/2026 na máquina onde estão os datasets (commit `9c2db6a`). Os números são os
de `resultados/p03_resumo.json` e `resultados/p03_tipos_por_parte.csv`.

**O previsto bateu exatamente, em todos os números.**

| Dataset | Treino | Validação | Teste | Benigno no treino, na validação e no teste |
|---|---|---|---|---|
| UNSW | 165.840 | 35.537 | 35.535 | 84,3 % nas três |
| ToN | 1.730.025 | 370.722 | 370.717 | 24,6 % nas três |
| CIC | 6.193.772 | 1.327.236 | 1.327.233 | 93,9 % nas três |

| Dataset | Ataques no treino | Ataques na validação | Ataques no teste | Benignos no treino | Benignos na validação | Benignos no teste |
|---|---|---|---|---|---|---|
| UNSW | 25.988 | 5.569 | 5.567 | 139.852 | 29.968 | 29.968 |
| ToN | 1.304.621 | 279.564 | 279.559 | 425.404 | 91.158 | 91.158 |
| CIC | 380.144 | 81.459 | 81.456 | 5.813.628 | 1.245.777 | 1.245.777 |

Tipos mais raros (treino, validação, teste):

| Dataset | Tipo | Registros | Estratificado | Chance de parte vazia no sorteio simples |
|---|---|---|---|---|
| CIC | `dos attacks-slowhttptest` | 15 | 11, 2 e 2 | 17,0 % |
| CIC | `ftp-bruteforce` | 19 | 13, 3 e 3 | 9,0 % |
| CIC | `sql injection` | 46 | 32, 7 e 7 | 0,1 % |
| UNSW | `worms` | 50 | 35, 8 e 7 | 0,1 % |
| ToN | `backdoor` | 137 | 96, 21 e 20 | menos de 0,1 % |

O que os números mostram:

- **Nenhum registro aparece em duas partes**, nos três datasets (0 registros).
- **Os 35 tipos (32 de ataque e o benigno de cada dataset) aparecem nas três partes.** A tabela
  completa está em `resultados/p03_tipos_por_parte.csv`.
- **As 18 verificações passaram** (6 por dataset), gravadas em `resultados/p03_verificacoes.json`.
- **A validação e o teste de alguns tipos são muito pequenos.** O `dos attacks-slowhttptest` tem
  2 registros na validação e 2 no teste; o `ftp-bruteforce`, 3 e 3. Qualquer métrica calculada
  só sobre esses tipos não teria significado. Isso não afeta a medida binária (benigno contra
  ataque), mas pesa na decisão futura sobre a medida por tipo de ataque.

## Gráficos

| Arquivo | O que mostra |
|---|---|
| `figuras/p03_a_partes.png` | Tamanho e proporção de benigno de treino, validação e teste, em cada dataset |
| `figuras/p03_b_tipos_por_parte.png` | Participação de cada tipo de ataque em cada parte |
| `figuras/p03_c_por_que_estratificar.png` | Os tipos mais raros: o risco em um sorteio simples e o que a divisão estratificada entregou |

## Verificações

O script confere, para cada dataset, e grava em `resultados/p03_verificacoes.json`:

- treino + validação + teste = registros do dataset limpo;
- as partes têm 70 %, 15 % e 15 %, com tolerância de 0,1 ponto;
- a proporção de benigno é a mesma nas três partes, com tolerância de 0,1 ponto;
- nenhum registro aparece em duas partes;
- todo tipo com 3 registros ou mais aparece nas três partes;
- os registros de entrada são os do Passo 2.

## O que este passo decide para o próximo

- O Passo 4 usa só os arquivos de treino: undersampling de 1 para 1 em cada dataset e a mesma
  quantidade de registros dos três.
- O menor grupo é o de ataques do treino do UNSW, com 25.988 registros (confirmado). Ele define
  o tamanho do treino balanceado: 51.976 registros por dataset, 155.928 no total.
- No treino, um tipo responde por mais da metade dos ataques de cada dataset: `exploits` no
  UNSW (15.406 de 25.988), `xss` no ToN (667.670 de 1.304.621) e `dos attacks-hulk` no CIC
  (218.074 de 380.144).
- Decisão tomada em 04/12/2026 para o Passo 4: os ataques são sorteados ao acaso, sem cota por
  tipo. A escolha só existe no ToN e no CIC; no UNSW, que define o tamanho, os 25.988 ataques
  do treino entram todos. A cota por tipo fica como variante, se os orientadores pedirem.

Validado em 04/12/2026.
