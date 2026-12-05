# Passo 2 — Limpeza: retirar cópias e conflitos

## Pergunta

Quanto de cada dataset sobra depois de retirar as cópias repetidas e os rótulos em conflito?

## O que foi feito

Em cada dataset, o script:

1. retira as cópias: registros com os mesmos 37 atributos e o mesmo rótulo (benigno ou ataque)
   viram um só;
2. retira os conflitos: combinações de atributos que aparecem como benigno e como ataque saem
   por inteiro;
3. grava o dataset limpo em `dados/p02_limpo/`, fora do GitHub, com três colunas a mais:
   `ataque` (0 ou 1), `tipo` (o tipo de ataque mais frequente do grupo) e `copias` (quantos
   registros originais aquele representa);
4. relê o arquivo gravado e confere que não sobrou cópia nem conflito.

Como rodar: `python passos/p02_limpeza/executar.py`

## Decisões deste passo

| Decisão | Motivo | Situação |
|---|---|---|
| Retirar as cópias antes do random undersampling | É o procedimento comum, e sem cópias um mesmo registro não cai no treino e no teste | Orientador 1, em 04/12/2026 |
| Retirar os registros em conflito que sobram depois das cópias | Com os mesmos atributos e rótulos opostos, nenhum modelo acerta os dois | Orientador 1, em 04/12/2026 |
| A cópia é definida pelos 37 atributos e pelo rótulo binário | O rótulo deste projeto é binário; o tipo de ataque não entra na comparação | Minha |
| Quando um grupo de cópias tem mais de um tipo de ataque, fica o mais frequente | O tipo só é usado para estratificar e para os gráficos | Minha |

## Previsto

Escrito antes de rodar. Os números saem das contagens do Passo 1 e devem bater exatamente.

| Dataset | Antes | Sem cópias | Conflitos retirados | Depois | Parte que fica | Benigno depois |
|---|---|---|---|---|---|---|
| UNSW | 1.986.745 | 236.946 | 34 | 236.912 | 11,9 % | 84,3 % |
| ToN | 13.135.750 | 2.472.038 | 574 | 2.471.464 | 18,8 % | 24,6 % |
| CIC | 18.893.455 | 8.849.539 | 1.298 | 8.848.241 | 46,8 % | 93,9 % |

| Dataset | Benignos depois | Ataques depois |
|---|---|---|
| UNSW | 199.788 | 37.124 |
| ToN | 607.720 | 1.863.744 |
| CIC | 8.305.182 | 543.059 |

Tipos de ataque: espero que o tipo mais presente mude em dois datasets. As estimativas abaixo
são aproximadas, porque uma combinação que tinha dois tipos passa a contar para um só.

| Dataset | Mais presente antes | Mais presente depois (estimativa) |
|---|---|---|
| UNSW | `exploits` (39,8 %) | `exploits` (cerca de 62 %) |
| ToN | `scanning` (31,5 %) | `xss` (cerca de 51 %) |
| CIC | `ddos attack-hoic` (47,9 %) | `dos attacks-hulk` (cerca de 57 %) |

## Obtido

Execução de 04/12/2026. Os números vêm de `resultados/p02_resumo.json` e
`resultados/p02_tipos_de_ataque.csv`. As 21 verificações passaram.

| Dataset | Antes | Sem cópias | Conflitos retirados | Depois | Parte que fica | Benigno depois |
|---|---|---|---|---|---|---|
| UNSW | 1.986.745 | 236.946 | 34 | 236.912 | 11,9 % | 84,3 % |
| ToN | 13.135.750 | 2.472.038 | 574 | 2.471.464 | 18,8 % | 24,6 % |
| CIC | 18.893.455 | 8.849.539 | 1.298 | 8.848.241 | 46,8 % | 93,9 % |

| Dataset | Benignos depois | Ataques depois | Maior grupo de cópias | Arquivo limpo |
|---|---|---|---|---|
| UNSW | 199.788 | 37.124 | 41.089 registros iguais | 5,9 MB |
| ToN | 607.720 | 1.863.744 | 1.764.020 registros iguais | 40,7 MB |
| CIC | 8.305.182 | 543.059 | 398.419 registros iguais | 201,8 MB |

Tipo de ataque mais presente, como parte do total de ataques de cada dataset:

| Dataset | Antes | Depois |
|---|---|---|
| UNSW | `exploits` (39,8 %) | `exploits` (59,3 %) |
| ToN | `scanning` (31,5 %) | `xss` (51,2 %) |
| CIC | `ddos attack-hoic` (47,9 %) | `dos attacks-hulk` (57,4 %) |

Tipos que quase desaparecem depois da limpeza:

| Dataset | Tipo | Antes | Depois |
|---|---|---|---|
| ToN | `scanning` | 3.002.169 | 26.250 |
| CIC | `bot` | 143.097 | 471 |
| CIC | `ftp-bruteforce` | 25.933 | 19 |
| CIC | `dos attacks-slowhttptest` | 14.116 | 15 |
| CIC | `sql injection` | 432 | 46 |
| UNSW | `worms` | 164 | 50 |

## Previsto contra obtido

- **Confirmado, número por número:** registros sem cópias, conflitos retirados, registros
  depois, benignos e ataques saíram iguais ao previsto nos três datasets.
- **Confirmado:** o tipo de ataque mais presente mudou no ToN e no CIC, para os tipos que eu
  tinha estimado, com percentuais próximos (59,3 %, 51,2 % e 57,4 %, contra cerca de 62 %, 51 %
  e 57 %).
- **Novo:** o tamanho dos maiores grupos de cópias. No ToN, uma única combinação de atributos
  aparecia 1.764.020 vezes.

## Leitura

1. A limpeza muda a proporção entre benigno e ataque. O UNSW passa de 96,2 % para 84,3 % de
   benigno; o ToN, de 27,4 % para 24,6 %; o CIC, de 88,0 % para 93,9 %.
2. Depois das cópias, os conflitos que sobram são poucos, como o orientador 1 esperava: 34
   registros no UNSW, 574 no ToN e 1.298 no CIC.
3. Em cada dataset, um único tipo de ataque passa a ser mais da metade dos ataques. É o ponto
   que o orientador 2 pediu para olhar.
4. Alguns tipos ficam com poucas dezenas de registros. Na divisão em 70, 15 e 15, o
   `dos attacks-slowhttptest` terá cerca de 10, 2 e 3 registros.
5. O menor grupo continua sendo o de ataques do UNSW, agora com 37.124 registros. Ele define o
   tamanho do treino balanceado.

## Gráficos

| Arquivo | O que mostra |
|---|---|
| `figuras/p02_a_antes_e_depois.png` | Benignos e ataques de cada dataset, antes e depois da limpeza |
| `figuras/p02_b_tipos_de_ataque_antes_e_depois.png` | Parte de cada tipo de ataque no total de ataques, antes e depois |

## Verificações

O script confere, para cada dataset, e grava em `resultados/p02_verificacoes.json`:

- registros sem cópias − conflitos retirados = registros depois;
- benignos + ataques = registros depois;
- o arquivo limpo não tem cópias repetidas;
- o arquivo limpo não tem rótulos em conflito;
- sobraram benignos e ataques;
- os registros de entrada são os mesmos do Passo 1;
- registros depois = registros distintos − grupos em conflito, pelos números do Passo 1.

## O que este passo decide para o próximo

- Os datasets limpos são a entrada do Passo 3, a divisão em 70, 15 e 15.
- O gráfico dos tipos de ataque responde ao pedido do orientador 2: ver se um tipo acontece
  muito mais que os outros. Se um tipo dominar, eu decido no Passo 4 se o sorteio dos ataques
  do treino usa uma cota por tipo.
