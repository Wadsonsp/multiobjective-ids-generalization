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

Aguardando a execução na máquina onde estão os datasets.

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
