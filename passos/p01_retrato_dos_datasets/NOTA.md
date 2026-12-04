# Passo 1 — Retrato dos três datasets

## Pergunta

Como são os três datasets antes de qualquer tratamento?

## O que foi feito

O script lê os três arquivos originais em lotes e mede, em cada um:

- quantos registros existem e quantos são inválidos (valor infinito, vazio ou tipo de ataque em branco);
- quantos são benignos e quantos são ataques;
- quais tipos de ataque existem e em quantos datasets cada nome aparece;
- quantos registros são cópias idênticas de outro, e quantos grupos de cópias têm rótulos em
  conflito (um benigno e um ataque com os mesmos atributos);
- quantos registros idênticos aparecem em dois datasets diferentes.

Como rodar: `python passos/p01_retrato_dos_datasets/executar.py`

Na execução de 04/12/2026, as 22 verificações passaram.

## Decisões deste passo

| Decisão | Motivo | Situação |
|---|---|---|
| Ficam fora dos atributos: endereços IP, portas de origem e de destino, `MIN_TTL` e `MAX_TTL` | Identificam máquinas, serviços e a topologia de cada laboratório, e não o comportamento do tráfego. Um modelo que aprende isso não generaliza para outro domínio | A confirmar com os orientadores |
| Atributos = colunas numéricas que existem nos três datasets | O dataset único precisa das mesmas colunas nos três | Decidido |
| O tipo de ataque é comparado em minúsculas e sem espaços nas pontas | `Benign` e `benign` são o mesmo rótulo | Decidido |
| O rótulo binário vem do tipo de ataque (benigno ou não) e é conferido com a coluna `Label` | Duas fontes para o mesmo rótulo; se discordarem, o script avisa | Decidido |

## Previsto

Escrito antes de rodar. Os números vêm das contagens que eu já tinha destes arquivos.

| Dataset | Registros válidos | Inválidos | Benigno | Tipos de ataque |
|---|---|---|---|---|
| UNSW | 1.986.745 | 0 | 96,2 % | 9 |
| ToN | 13.135.750 | 131 | 27,4 % | 9 |
| CIC | 18.893.455 | 253 | 88,0 % | 14 |

- Atributos comuns: 37.
- Cópias repetidas: espero que sejam muitas, mas não tenho número.
- Rótulos em conflito e registros idênticos entre datasets: não sei.

## Obtido

Execução de 04/12/2026, na máquina onde estão os datasets. Os números vêm de
`resultados/p01_resumo.json` e `resultados/p01_tipos_de_ataque.csv`.

| Dataset | Registros válidos | Inválidos | Benigno | Tipos de ataque |
|---|---|---|---|---|
| UNSW | 1.986.745 | 0 | 96,2 % | 9 |
| ToN | 13.135.750 | 131 | 27,4 % | 9 |
| CIC | 18.893.455 | 253 | 88,0 % | 14 |

Atributos comuns: 37. A coluna `Label` concorda com o tipo de ataque em todos os registros.

| Dataset | Registros distintos | Cópias repetidas | Grupos em conflito | Registros em conflito |
|---|---|---|---|---|
| UNSW | 236.929 | 1.749.816 (88,1 %) | 17 | 1.734 (0,1 %) |
| ToN | 2.471.751 | 10.663.999 (81,2 %) | 287 | 3.819 (0,03 %) |
| CIC | 8.848.890 | 10.044.565 (53,2 %) | 649 | 1.515.762 (8,0 %) |

| Par de datasets | Vetores de atributos idênticos nos dois |
|---|---|
| UNSW e ToN | 76 |
| UNSW e CIC | 1.551 |
| ToN e CIC | 3.777 |

Registros distintos por rótulo (cada combinação diferente de atributos conta uma vez):

| Dataset | Benignos | Benignos distintos | Ataques | Ataques distintos |
|---|---|---|---|---|
| UNSW | 1.911.666 | 199.805 | 75.079 | 37.141 |
| ToN | 3.601.194 | 608.007 | 9.534.556 | 1.864.031 |
| CIC | 16.635.366 | 8.305.831 | 2.258.089 | 543.708 |

Quem está nos grupos em conflito (`resultados/p01_conflitos.csv`):

| Dataset | Grupos | Benignos em conflito | Ataques em conflito | Tipo de ataque mais presente |
|---|---|---|---|---|
| UNSW | 17 | 103 | 1.631 | `fuzzers` (1.567) |
| ToN | 287 | 1.321 | 2.498 | `scanning` (2.471) |
| CIC | 649 | 1.506.088 | 9.674 | `infilteration` (9.638) |

Alguns tipos de ataque têm muitos registros e poucas combinações diferentes
(`resultados/p01_tipos_de_ataque.csv`):

| Dataset | Tipo | Registros | Combinações distintas |
|---|---|---|---|
| CIC | `ftp-bruteforce` | 25.933 | 19 |
| CIC | `dos attacks-slowhttptest` | 14.116 | 15 |
| CIC | `bot` | 143.097 | 472 |
| ToN | `backdoor` | 16.259 | 137 |
| ToN | `scanning` | 3.002.169 | 26.523 |

Nomes de tipo de ataque: 30 ao todo. Nenhum aparece nos três datasets; 2 aparecem em dois
(`dos` e `backdoor`, no UNSW e no ToN); 28 aparecem em um só.

## Previsto contra obtido

- **Confirmado:** registros válidos, inválidos, proporção de benigno, tipos de ataque e os 37
  atributos saíram iguais ao previsto.
- **Novo:** as cópias repetidas são a maior parte dos registros no UNSW (88,1 %) e no ToN
  (81,2 %), e mais da metade no CIC (53,2 %). Eu esperava muitas, mas não tinha o número.
- **Novo:** no CIC, 8,0 % dos registros estão em grupos com rótulos em conflito. No UNSW
  (0,09 %) e no ToN (0,03 %), isso é menos de 0,1 %.
- **Novo:** os três datasets quase não têm registros idênticos entre si.

## Leitura

1. Os nomes dos ataques quase não coincidem entre os datasets (2 de 30). Isso sustenta o rótulo
   binário.
2. Com tantas cópias, um sorteio por registro escolhe principalmente cópias. O undersampling e a
   divisão em 70, 15 e 15 precisam de uma regra para registros idênticos.
3. O conflito do CIC tem um dono: 1.506.088 registros benignos (9,1 % dos benignos do CIC) têm
   exatamente os mesmos atributos de 9.638 registros de `infilteration`. Com estes 37 atributos,
   nenhum modelo separa os dois lados.
4. O menor grupo do projeto é o de ataques do UNSW: 75.079 registros, mas só 37.141
   combinações distintas. É ele que define o tamanho do dataset único.
5. Vários tipos de ataque são quase só repetição. O `ftp-bruteforce` tem 25.933 registros e 19
   combinações distintas.

## Gráficos

| Arquivo | O que mostra |
|---|---|
| `figuras/p01_a_benigno_e_ataque.png` | Benignos e ataques em cada dataset, um painel por dataset |
| `figuras/p01_b_tipos_de_ataque.png` | Tipos de ataque de cada dataset, coloridos pelo número de datasets em que o nome aparece |
| `figuras/p01_c_registros_repetidos.png` | Registros distintos, cópias repetidas e rótulos em conflito |
| `figuras/p01_d_rotulos_em_conflito.png` | Quem está nos grupos em conflito: benignos e cada tipo de ataque |

## Verificações

O script confere, para cada dataset, e grava em `resultados/p01_verificacoes.json`:

- benignos + ataques = registros válidos;
- a soma dos tipos de ataque = ataques;
- registros distintos + cópias repetidas = registros válidos;
- distintos benignos + distintos de ataque − grupos em conflito = registros distintos;
- benignos em conflito + ataques em conflito = registros em conflito;
- o dataset tem benignos e tem ataques;
- a coluna `Label` concorda com o tipo de ataque (se discordar, é aviso, não erro).

## O que este passo decide para o próximo

Duas decisões ficam abertas, e eu as tomo antes de começar o Passo 2:

- **Cópias repetidas:** o sorteio do undersampling é feito sobre os registros como estão ou
  sobre as combinações distintas?
- **Rótulos em conflito:** os registros em conflito entram no dataset único ou ficam de fora?
