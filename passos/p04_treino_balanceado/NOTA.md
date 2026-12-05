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

Aguardando a execução na máquina onde estão os datasets.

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
- Para o desempenho, o treino usa os três datasets (155.928 registros previstos). Para a
  generalização, usa os registros de dois datasets (103.952 previstos) e testa no terceiro.
- Se algum tipo de ataque ficar de fora do treino balanceado, eu registro aqui e levo aos
  orientadores junto com o gráfico dos tipos.
