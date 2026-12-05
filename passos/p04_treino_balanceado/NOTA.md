# Passo 4 — Treino balanceado

## Pergunta

Como fica o treino balanceado, com a mesma quantidade dos três datasets?

## O que foi feito

O script lê o treino de cada dataset (Passo 3) e faz dois sorteios, com a seed 42:

1. **1 para 1.** Dentro de cada dataset, a classe maior é sorteada até o tamanho da menor. No
   fim há um benigno para cada ataque.
2. **Mesma quantidade.** Os três datasets são igualados ao tamanho do menor deles, mantendo o
   1 para 1.

O resultado é um único arquivo, `dados/p04_treino_balanceado/treino.parquet`, fora do GitHub.
Ele tem os 37 atributos, o rótulo (`ataque`), o tipo (`tipo`) e a coluna `dataset`, que diz de
onde veio cada registro. A coluna `dataset` é o que permite, mais adiante, treinar com dois
datasets e testar no terceiro.

A validação e o teste não mudam: continuam como saíram do Passo 3.

Como rodar: `python passos/p04_treino_balanceado/executar.py`

## Por que balancear, e por que só o treino

Os algoritmos de aprendizado são estatísticos: aprendem mais da classe que aparece mais. No
treino do CIC, 93,9 % dos registros são benignos; um modelo que responde sempre "benigno"
acerta 93,9 % e não detecta nenhum ataque. Com 1 para 1, as duas classes pesam igual.

O mesmo vale entre os datasets: o treino do CIC tem 6.193.772 registros e o do UNSW, 165.840.
Sem igualar, o modelo aprenderia quase só o CIC.

A validação e o teste servem para medir, e não para aprender. Por isso ficam com a composição
de cada dataset depois da limpeza (orientador 2: a mesma quantidade de eventos é só para o
treinamento).

## Decisões deste passo

| Decisão | Motivo | Situação |
|---|---|---|
| Random undersampling de 1 para 1 em cada dataset e, depois, a mesma quantidade dos três | Pedido na reunião e confirmado à noite | Orientadores, em 04/12/2026 |
| Só o treino é balanceado | A mesma quantidade de eventos é só para o treinamento | Orientador 2 |
| Os ataques são sorteados ao acaso, sem cota por tipo | É o que foi pedido, é uma regra só para os três datasets e não acrescenta escolhas minhas. A cota fica como variante, com o mesmo tamanho | Minha, em 04/12/2026, a confirmar |
| A quantidade por classe é a do menor grupo entre os três treinos | Nenhum registro é repetido e nada é descartado além do necessário | Minha |
| Um gerador de números aleatórios por dataset, com a seed 42 | O sorteio de um dataset não depende do tamanho dos outros, e rodar de novo dá o mesmo resultado | Minha |
| O arquivo guarda o dataset de origem de cada registro | A medida de generalização treina com dois datasets e testa no terceiro | Minha |

**Sobre os dois sorteios.** Sortear em duas etapas, sem reposição, equivale a sortear uma vez
só: cada registro da classe tem a mesma chance de ficar. As duas etapas são mantidas para a
demonstração seguir a ordem que os orientadores descreveram.

**Onde a escolha "ao acaso ou por cota" existe.** Só no ToN e no CIC. O UNSW é o dataset que
define o tamanho: os 25.988 ataques do treino dele entram todos, nas duas opções.

## Previsto

Escrito antes de rodar.

**Tamanhos.** Dependem só das contagens do Passo 3, então devem bater exatamente.

| Dataset | Treino do Passo 3 | Depois do 1 para 1 | Depois de igualar | Fica do treino |
|---|---|---|---|---|
| UNSW | 165.840 | 51.976 | 51.976 | 31,3 % |
| ToN | 1.730.025 | 850.808 | 51.976 | 3,0 % |
| CIC | 6.193.772 | 760.288 | 51.976 | 0,8 % |

- Quantidade por classe em cada dataset: 25.988 (os ataques do treino do UNSW).
- Treino balanceado: 155.928 registros, com 77.964 benignos e 77.964 ataques.

**Tipos de ataque.** No UNSW os números são exatos, porque todos os ataques entram. No ToN e
no CIC o resultado depende do sorteio; a previsão é o valor esperado e o intervalo que contém
o resultado em 95 % dos sorteios (distribuição hipergeométrica).

| Dataset | Tipo | No treino | Esperado no treino balanceado | Intervalo de 95 % | Parte dos ataques |
|---|---|---|---|---|---|
| UNSW | `exploits` | 15.406 | 15.406 (exato) | | 59,3 % |
| UNSW | `fuzzers` | 4.720 | 4.720 (exato) | | 18,2 % |
| UNSW | `worms` | 35 | 35 (exato) | | 0,1 % |
| ToN | `xss` | 667.670 | 13.300 | 13.144 a 13.456 | 51,2 % |
| ToN | `dos` | 194.720 | 3.879 | 3.768 a 3.991 | 14,9 % |
| ToN | `ddos` | 176.199 | 3.510 | 3.403 a 3.617 | 13,5 % |
| ToN | `mitm` | 5.323 | 106 | 87 a 126 | 0,4 % |
| ToN | `ransomware` | 390 | 8 | 3 a 14 | menos de 0,1 % |
| ToN | `backdoor` | 96 | 2 | 0 a 5 | menos de 0,1 % |
| CIC | `dos attacks-hulk` | 218.074 | 14.908 | 14.757 a 15.059 | 57,4 % |
| CIC | `ddos attack-hoic` | 66.922 | 4.575 | 4.459 a 4.691 | 17,6 % |
| CIC | `infilteration` | 51.984 | 3.554 | 3.449 a 3.659 | 13,7 % |
| CIC | `bot` | 330 | 23 | 14 a 32 | 0,1 % |
| CIC | `sql injection` | 32 | 2 | 0 a 5 | menos de 0,1 % |
| CIC | `ftp-bruteforce` | 13 | 1 | 0 a 3 | menos de 0,1 % |
| CIC | `dos attacks-slowhttptest` | 11 | 1 | 0 a 3 | menos de 0,1 % |

**Tipos que podem ficar de fora.** Em um sorteio ao acaso, a chance de um tipo ficar com zero
registros no treino balanceado é de 45,9 % para o `dos attacks-slowhttptest`, 39,8 % para o
`ftp-bruteforce`, 10,4 % para o `sql injection` (os três do CIC) e 14,5 % para o `backdoor` do
ToN. Se isso acontecer, não é erro do script: é a consequência esperada do sorteio ao acaso, e
aparece na tabela e no gráfico.

**Dominância.** O tipo mais presente deve continuar com mais da metade dos ataques de cada
dataset: `exploits` com 59,3 % no UNSW, `xss` com cerca de 51 % no ToN e `dos attacks-hulk`
com cerca de 57 % no CIC.

## Obtido

Executado em 04/12/2026 na máquina onde estão os datasets (commit `a68437e`). Os números são os
de `resultados/p04_resumo.json` e `resultados/p04_tipos_de_ataque.csv`.

**Tamanhos: o previsto bateu exatamente.**

| Dataset | Treino do Passo 3 | Depois do 1 para 1 | Depois de igualar | Benignos | Ataques |
|---|---|---|---|---|---|
| UNSW | 165.840 | 51.976 | 51.976 | 25.988 | 25.988 |
| ToN | 1.730.025 | 850.808 | 51.976 | 25.988 | 25.988 |
| CIC | 6.193.772 | 760.288 | 51.976 | 25.988 | 25.988 |

O treino balanceado tem 155.928 registros, com 77.964 benignos e 77.964 ataques. O dataset que
define o tamanho é o UNSW, pela classe de ataque.

**Tipos de ataque: tabela do treino balanceado.**

| Dataset | Tipo | No treino | No treino balanceado | Parte dos ataques | Esperado ao acaso | Intervalo de 95 % |
|---|---|---|---|---|---|---|
| UNSW | `exploits` | 15.406 | 15.406 | 59,3 % | 15.406 | exato |
| UNSW | `fuzzers` | 4.720 | 4.720 | 18,2 % | 4.720 | exato |
| UNSW | `generic` | 2.524 | 2.524 | 9,7 % | 2.524 | exato |
| UNSW | `dos` | 2.187 | 2.187 | 8,4 % | 2.187 | exato |
| UNSW | `analysis` | 530 | 530 | 2,0 % | 530 | exato |
| UNSW | `reconnaissance` | 254 | 254 | 1,0 % | 254 | exato |
| UNSW | `backdoor` | 184 | 184 | 0,7 % | 184 | exato |
| UNSW | `shellcode` | 148 | 148 | 0,6 % | 148 | exato |
| UNSW | `worms` | 35 | 35 | 0,1 % | 35 | exato |
| ToN | `xss` | 667.670 | 13.105 | 50,4 % | 13.300 | 13.144 a 13.456 |
| ToN | `dos` | 194.720 | 3.991 | 15,4 % | 3.879 | 3.768 a 3.991 |
| ToN | `ddos` | 176.199 | 3.551 | 13,7 % | 3.510 | 3.403 a 3.617 |
| ToN | `password` | 127.823 | 2.581 | 9,9 % | 2.546 | 2.454 a 2.640 |
| ToN | `injection` | 114.025 | 2.261 | 8,7 % | 2.271 | 2.183 a 2.360 |
| ToN | `scanning` | 18.375 | 381 | 1,5 % | 366 | 330 a 403 |
| ToN | `mitm` | 5.323 | 102 | 0,4 % | 106 | 87 a 126 |
| ToN | `ransomware` | 390 | 12 | menos de 0,1 % | 8 | 3 a 14 |
| ToN | `backdoor` | 96 | 4 | menos de 0,1 % | 2 | 0 a 5 |
| CIC | `dos attacks-hulk` | 218.074 | 15.062 | 58,0 % | 14.908 | 14.757 a 15.059 |
| CIC | `ddos attack-hoic` | 66.922 | 4.456 | 17,1 % | 4.575 | 4.459 a 4.691 |
| CIC | `infilteration` | 51.984 | 3.549 | 13,7 % | 3.554 | 3.449 a 3.659 |
| CIC | `dos attacks-goldeneye` | 18.912 | 1.247 | 4,8 % | 1.293 | 1.227 a 1.360 |
| CIC | `ddos attacks-loic-http` | 11.754 | 826 | 3,2 % | 804 | 751 a 857 |
| CIC | `ssh-bruteforce` | 10.291 | 717 | 2,8 % | 704 | 654 a 753 |
| CIC | `ddos attack-loic-udp` | 1.439 | 81 | 0,3 % | 98 | 80 a 117 |
| CIC | `bot` | 330 | 20 | 0,1 % | 23 | 14 a 32 |
| CIC | `brute force -web` | 155 | 13 | 0,1 % | 11 | 5 a 17 |
| CIC | `dos attacks-slowloris` | 132 | 11 | menos de 0,1 % | 9 | 4 a 15 |
| CIC | `brute force -xss` | 95 | 3 | menos de 0,1 % | 7 | 2 a 12 |
| CIC | `sql injection` | 32 | 3 | menos de 0,1 % | 2 | 0 a 5 |
| CIC | `ftp-bruteforce` | 13 | 0 | 0 | 1 | 0 a 3 |
| CIC | `dos attacks-slowhttptest` | 11 | 0 | 0 | 1 | 0 a 3 |

O que os números mostram:

- **A dominância continua.** O tipo mais presente responde por mais da metade dos ataques de
  cada dataset: `exploits` com 59,3 % no UNSW, `xss` com 50,4 % no ToN e `dos attacks-hulk`
  com 58,0 % no CIC.
- **Dois tipos ficaram de fora do treino balanceado:** `ftp-bruteforce` e
  `dos attacks-slowhttptest`, os dois do CIC. Estão presentes 30 dos 32 tipos. Eu tinha
  previsto esse risco (39,8 % e 45,9 %); a chance de os dois ficarem de fora ao mesmo tempo
  era de 18,3 %. Na validação eles têm 3 e 2 registros, e no teste também: o modelo será
  medido em tipos que não viu no treino, mas em 5 registros de 81.459 ataques da validação
  do CIC.
- **Previsto contra obtido nos tipos sorteados (ToN e CIC).** Dos 23 tipos, 20 ficaram dentro
  do intervalo de 95 % que eu previ e 3 ficaram fora: `xss` (13.105, abaixo de 13.144),
  `dos attacks-hulk` (15.062, acima de 15.059) e `ddos attack-hoic` (4.456, abaixo de 4.459).
  Todos estão dentro do intervalo de 99,9 % que o script confere. No conjunto, a composição é
  compatível com um sorteio ao acaso: teste qui-quadrado de aderência com p = 0,122 no ToN e
  p = 0,224 no CIC.
- **Tipos com muito poucos registros.** Além dos dois ausentes, o treino balanceado tem 3
  registros de `sql injection`, 3 de `brute force -xss` e 4 do `backdoor` do ToN.
- **Um aviso das verificações:** 4 combinações de atributos aparecem em mais de um dataset
  dentro do treino balanceado, e 3 delas com rótulos diferentes (benigno em um dataset e
  ataque em outro). Como cada combinação aparece no máximo uma vez por dataset, isso
  corresponde a algo entre 6 e 9 registros, em 155.928. Eu não retirei: o efeito é mínimo e
  retirar quebraria o 1 para 1 exato. Fica registrado para levar aos orientadores.
- **As verificações:** 25 passaram e 1 ficou como aviso (a do item anterior). Nenhuma falhou.
  Nenhum registro foi sorteado duas vezes e nenhum veio da validação ou do teste.

Validado em 04/12/2026.

## Gráficos

| Arquivo | O que mostra |
|---|---|
| `figuras/p04_a_etapas_do_balanceamento.png` | Cada dataset no treino do Passo 3, depois do 1 para 1 e depois de igualar a quantidade |
| `figuras/p04_b_treino_balanceado.png` | O treino balanceado: a mesma quantidade de cada dataset, metade benigno e metade ataque |
| `figuras/p04_c_tipos_de_ataque_no_treino_balanceado.png` | Participação de cada tipo nos ataques, no treino do Passo 3 e no treino balanceado, com os registros disponíveis e os sorteados |

A tabela completa dos tipos está em `resultados/p04_tipos_de_ataque.csv`.

## Verificações

O script confere e grava em `resultados/p04_verificacoes.json`.

Para cada dataset:

- a entrada é o treino do Passo 3 (registros, benignos e ataques);
- depois do 1º sorteio, benigno e ataque têm o tamanho da classe menor do treino;
- no arquivo gravado, benigno e ataque estão em 1 para 1;
- nenhum registro foi sorteado duas vezes;
- nenhum registro do treino balanceado está na validação ou no teste;
- os tipos de ataque do arquivo gravado são os do sorteio;
- cada tipo ficou dentro do que se espera de um sorteio ao acaso (intervalo de 99,9 %). Esta
  verificação só avisa; não interrompe.

Para o conjunto:

- os datasets entram com a mesma quantidade de registros;
- a quantidade por classe é a do menor grupo entre os treinos;
- o arquivo tem 2 x (quantidade por classe) x (número de datasets) registros;
- o arquivo tem os 37 atributos, o rótulo, o tipo e o dataset de origem;
- nenhuma combinação de atributos aparece como benigno em um dataset e como ataque em outro.
  Esta verificação só avisa: o Passo 1 mostrou que os datasets quase não têm registros
  idênticos entre si, e aqui eu confiro se algum caiu no treino com rótulos diferentes.

## O que este passo decide para o próximo

- O Passo 5 treina a linha de base (árvore de decisão com os 37 atributos) neste arquivo.
- Para o desempenho, o treino usa os três datasets (155.928 registros). Para a
  generalização, usa os registros de dois datasets (103.952) e testa no terceiro.
- Dois tipos do CIC ficaram de fora do treino balanceado e três tipos têm 3 ou 4 registros.
  Levo aos orientadores junto com o gráfico dos tipos; é o argumento concreto para avaliar a
  variante com cota por tipo.
- No Passo 5, além das métricas gerais, eu meço o acerto por tipo de ataque na validação,
  para os tipos com registros suficientes.
