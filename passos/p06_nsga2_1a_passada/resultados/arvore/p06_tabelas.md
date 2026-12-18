# Passo 6 — tabelas geradas pelo script

Não editar à mão. A nota do passo copia estas tabelas, e um teste confere a cópia.

## A busca

| Item | Valor |
|---|---:|
| Seleções avaliadas | 2.126 |
| Propostas sem nenhum atributo, descartadas | 13 |
| Menor quantidade de atributos avaliada | 1 |
| Maior quantidade de atributos avaliada | 24 |
| Seleções com erro menor que o da referência com os 37 atributos (0,147) | 1.634 (76,9 %) |
| Seleções com DNS_QUERY_ID e erro menor que o da referência com os 37 atributos | 12 de 125 (9,6 %) |
| Seleções sem DNS_QUERY_ID e erro menor que o da referência com os 37 atributos | 1.622 de 2.001 (81,1 %) |
| Soluções na fronteira | 13 |
| Quantidades de atributos diferentes na fronteira | 9 |
| Soluções na resposta do NSGA-II | 13 |
| Última geração em que a quantidade escolhida pela regra mudou | 52 |
| Última geração em que o HV (hipervolume) cresceu | 93 |
| Tempo da execução | 26,2 min |
| Versões | scikit-learn 1.9.0 e pymoo 0.6.2 |

## A fronteira

| Atributos | Erro | Distância ao ponto ideal | Escolhida | Erro de generalização (relatório) | Tempo de inferência (µs) | Folhas | Seleção |
|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 0,208 | 0,210 |  | 0,620 | 0,088 | 138 | TCP_WIN_MAX_IN |
| 2 | 0,118 | 0,129 |  | 0,542 | 0,140 | 2.983 | OUT_BYTES, TCP_WIN_MAX_OUT |
| 3 | 0,082 | 0,115 | sim | 0,620 | 0,165 | 5.353 | IN_BYTES, LONGEST_FLOW_PKT, TCP_WIN_MAX_IN |
| 3 | 0,082 | 0,115 |  | 0,620 | 0,170 | 5.353 | IN_BYTES, MAX_IP_PKT_LEN, TCP_WIN_MAX_IN |
| 4 | 0,071 | 0,129 |  | 0,630 | 0,168 | 3.982 | IN_PKTS, MIN_IP_PKT_LEN, MAX_IP_PKT_LEN, TCP_WIN_MAX_IN |
| 4 | 0,071 | 0,129 |  | 0,630 | 0,159 | 3.982 | IN_PKTS, LONGEST_FLOW_PKT, MIN_IP_PKT_LEN, TCP_WIN_MAX_IN |
| 5 | 0,067 | 0,151 |  | 0,605 | 0,166 | 4.350 | L7_PROTO, IN_PKTS, MIN_IP_PKT_LEN, MAX_IP_PKT_LEN, TCP_WIN_MAX_IN |
| 5 | 0,067 | 0,151 |  | 0,605 | 0,167 | 4.350 | L7_PROTO, IN_PKTS, LONGEST_FLOW_PKT, MIN_IP_PKT_LEN, TCP_WIN_MAX_IN |
| 6 | 0,066 | 0,175 |  | 0,606 | 0,168 | 4.401 | L7_PROTO, IN_PKTS, MIN_IP_PKT_LEN, MAX_IP_PKT_LEN, TCP_WIN_MAX_IN, DNS_QUERY_TYPE |
| 6 | 0,066 | 0,175 |  | 0,606 | 0,164 | 4.401 | L7_PROTO, IN_PKTS, LONGEST_FLOW_PKT, MIN_IP_PKT_LEN, TCP_WIN_MAX_IN, DNS_QUERY_TYPE |
| 7 | 0,066 | 0,200 |  | 0,612 | 0,168 | 4.384 | L7_PROTO, IN_PKTS, LONGEST_FLOW_PKT, SHORTEST_FLOW_PKT, MIN_IP_PKT_LEN, TCP_WIN_MAX_IN, DNS_QUERY_TYPE |
| 8 | 0,066 | 0,226 |  | 0,595 | 0,160 | 4.360 | PROTOCOL, L7_PROTO, IN_PKTS, SHORTEST_FLOW_PKT, MIN_IP_PKT_LEN, MAX_IP_PKT_LEN, TCP_WIN_MAX_IN, DNS_QUERY_TYPE |
| 9 | 0,065 | 0,252 |  | 0,598 | 0,174 | 4.361 | PROTOCOL, L7_PROTO, IN_PKTS, LONGEST_FLOW_PKT, SHORTEST_FLOW_PKT, MIN_IP_PKT_LEN, MAX_IP_PKT_LEN, TCP_WIN_MAX_IN, DNS_QUERY_TYPE |

## A solução escolhida e a referência com os 37 atributos

| Medida | Referência (37 atributos) | Escolhida |
|---|---:|---:|
| Atributos | 37 | 3 |
| Erro (1 − F1-macro com o dataset conhecido) | 0,147 | 0,082 |
| F1-macro no UNSW | 0,941 | 0,937 |
| F1-macro no ToN | 0,925 | 0,930 |
| F1-macro no CIC | 0,694 | 0,887 |
| Erro de generalização (relatório) | 0,617 | 0,620 |
| Tempo de inferência (µs por registro), medido neste passo | 0,236 | 0,165 |
| Folhas da árvore | 10.471 | 5.353 |

## O relatório de generalização, por dataset

| Atributos | Escolhida | Erro de generalização | Recall de ataque (média) | Recall de benigno (média) | Recall de ataque + recall de benigno no UNSW | Recall de ataque + recall de benigno no ToN | Recall de ataque + recall de benigno no CIC |
|---:|---|---:|---:|---:|---:|---:|---:|
| Referência (37 atributos) |  | 0,617 | 0,105 | 0,707 | 0,920 | 0,704 | 0,811 |
| 1 |  | 0,620 | 0,005 | 0,974 | 0,977 | 0,959 | 0,999 |
| 2 |  | 0,542 | 0,259 | 0,856 | 0,988 | 0,878 | 1,480 |
| 3 | sim | 0,620 | 0,036 | 0,884 | 0,964 | 0,944 | 0,852 |
| 3 |  | 0,620 | 0,036 | 0,884 | 0,964 | 0,944 | 0,852 |
| 4 |  | 0,630 | 0,027 | 0,897 | 0,969 | 0,945 | 0,856 |
| 4 |  | 0,630 | 0,027 | 0,897 | 0,969 | 0,945 | 0,856 |
| 5 |  | 0,605 | 0,085 | 0,871 | 1,103 | 0,943 | 0,822 |
| 5 |  | 0,605 | 0,085 | 0,871 | 1,103 | 0,943 | 0,822 |
| 6 |  | 0,606 | 0,076 | 0,883 | 1,085 | 0,950 | 0,839 |
| 6 |  | 0,606 | 0,076 | 0,883 | 1,085 | 0,950 | 0,839 |
| 7 |  | 0,612 | 0,065 | 0,877 | 1,047 | 0,955 | 0,825 |
| 8 |  | 0,595 | 0,097 | 0,878 | 1,132 | 0,963 | 0,831 |
| 9 |  | 0,598 | 0,095 | 0,875 | 1,123 | 0,962 | 0,825 |
| Soluções da fronteira com soma abaixo de 1: 31 de 39 medidas |  |  |  |  | 6 | 13 | 12 |

## O que a busca visitou das seleções pequenas

| Atributos | Seleções possíveis | Seleções avaliadas | Menor erro encontrado | Erro abaixo do qual a quantidade escolhida mudaria |
|---:|---:|---:|---:|---:|
| 1 | 37 | 18 | 0,208 | 0,112 |
| 2 | 666 | 117 | 0,118 | 0,102 |
| 3 | 7.770 | 223 | 0,082 | é a quantidade escolhida |
| 4 | 66.045 | 268 | 0,071 | 0,040 |

## O menor erro de cada quantidade de atributos

| Atributos | Seleções avaliadas | Menor erro |
|---:|---:|---:|
| 1 | 18 | 0,208 |
| 2 | 117 | 0,118 |
| 3 | 223 | 0,082 |
| 4 | 268 | 0,071 |
| 5 | 259 | 0,067 |
| 6 | 208 | 0,066 |
| 7 | 185 | 0,066 |
| 8 | 180 | 0,066 |
| 9 | 146 | 0,065 |
| 10 | 118 | 0,065 |
| 11 | 84 | 0,066 |
| 12 | 52 | 0,067 |
| 13 | 54 | 0,068 |
| 14 | 54 | 0,069 |
| 15 | 47 | 0,070 |
| 16 | 28 | 0,073 |
| 17 | 24 | 0,074 |
| 18 | 14 | 0,074 |
| 19 | 15 | 0,074 |
| 20 | 15 | 0,074 |
| 21 | 9 | 0,077 |
| 22 | 3 | 0,148 |
| 23 | 3 | 0,076 |
| 24 | 2 | 0,076 |

## A regra com os eixos em outras escalas

| Escala dos eixos | Quantidade que a regra escolheria |
|---|---:|
| Atributos divididos por 37, o total (é a regra declarada) | 3 |
| Atributos divididos por 24, a maior quantidade avaliada | 2 |
| Os dois eixos entre o menor e o maior valor da fronteira | 3 |
| Erro dividido pelo erro da referência com os 37 atributos; atributos divididos por 37 | 5 |

## O andamento da busca

| Geração | Seleções avaliadas | Soluções na fronteira | HV (hipervolume) | Quantidade que a regra escolheria | Erro dessa solução |
|---:|---:|---:|---:|---:|---:|
| 1 | 24 | 3 | 0,5743 | 14 | 0,099 |
| 10 | 239 | 6 | 0,7780 | 6 | 0,082 |
| 25 | 594 | 6 | 0,8700 | 5 | 0,072 |
| 50 | 1.138 | 9 | 0,8988 | 4 | 0,071 |
| 75 | 1.657 | 9 | 0,9032 | 3 | 0,082 |
| 100 | 2.126 | 13 | 0,9034 | 3 | 0,082 |

## O tempo de inferência

| Relação, entre todas as seleções avaliadas | Correlação de postos (Spearman) |
|---|---:|
| Tempo de inferência e número de atributos | 0,518 |
| Tempo de inferência e número de folhas da árvore | 0,831 |

## O efeito de cada atributo, em pares de seleções

| Atributo | Pares | Pares em que o erro é maior com ele | Diferença mediana do erro (com ele menos sem ele) | Diferença mediana do F1-macro no CIC | Alarmes falsos no CIC, mediana sem ele | Alarmes falsos no CIC, mediana com ele | Soluções da fronteira que o usam |
|---|---:|---:|---:|---:|---:|---:|---:|
| DNS_QUERY_ID | 32 | 32 | +0,079 | −0,202 | 20.271 | 154.360 | 0 |
| DNS_TTL_ANSWER | 27 | 15 | +0,007 | −0,031 | 25.055 | 42.558 | 0 |
| SRC_TO_DST_SECOND_BYTES | 26 | 14 | +0,001 | −0,019 | 26.164 | 29.979 | 0 |
| NUM_PKTS_256_TO_512_BYTES | 38 | 26 | +0,001 | −0,003 | 29.395 | 29.775 | 0 |
| NUM_PKTS_UP_TO_128_BYTES | 27 | 15 | +0,001 | −0,011 | 26.650 | 40.918 | 0 |
| TCP_WIN_MAX_IN | 122 | 1 | −0,048 | +0,067 | 66.261 | 26.453 | 12 |
| IN_PKTS | 84 | 6 | −0,049 | −0,001 | 38.122 | 37.799 | 9 |
| OUT_BYTES | 73 | 11 | −0,051 | −0,004 | 44.355 | 49.763 | 1 |
| MAX_IP_PKT_LEN | 107 | 7 | −0,085 | +0,026 | 98.100 | 29.629 | 6 |
| DST_TO_SRC_SECOND_BYTES | 58 | 15 | −0,085 | −0,005 | 47.404 | 47.721 | 0 |

## Com e sem o DNS_QUERY_ID, por tamanho da seleção

| Atributos na seleção | Seleções | Avaliadas | Com erro menor que o da referência com os 37 atributos | Erro mediano | Menor erro |
|---|---|---:|---:|---:|---:|
| 1 a 5 | sem DNS_QUERY_ID | 852 | 536 (62,9 %) | 0,125 | 0,067 |
| 1 a 5 | com DNS_QUERY_ID | 33 | 0 (0,0 %) | 0,223 | 0,150 |
| 6 a 10 | sem DNS_QUERY_ID | 791 | 728 (92,0 %) | 0,080 | 0,065 |
| 6 a 10 | com DNS_QUERY_ID | 46 | 4 (8,7 %) | 0,155 | 0,146 |
| 11 ou mais | sem DNS_QUERY_ID | 358 | 358 (100,0 %) | 0,076 | 0,066 |
| 11 ou mais | com DNS_QUERY_ID | 46 | 8 (17,4 %) | 0,149 | 0,146 |

## Trocas entre atributos das soluções empatadas

| Atributos trocados um pelo outro | Trocas avaliadas nas duas formas | Com erro idêntico | Maior diferença de erro |
|---|---:|---:|---:|
| LONGEST_FLOW_PKT e MAX_IP_PKT_LEN | 43 | 37 | 0,000015 |

## Verificações

| Verificação | Situação | Detalhe |
|---|---|---|
| O treino é o do Passo 4 | ok | 155928 registros e 77964 ataques |
| UNSW: a validação é a do Passo 3 | ok | 35537 registros e 5569 ataques |
| ToN: a validação é a do Passo 3 | ok | 370722 registros e 279564 ataques |
| CIC: a validação é a do Passo 3 | ok | 1327236 registros e 81459 ataques |
| Com todos os atributos, o erro é o da linha de base (Passo 5) | ok | 0,146889 aqui e 0,146889 no Passo 5 |
| Toda seleção avaliada tem pelo menos um atributo, e a contagem bate com a máscara | ok | 2126 seleções |
| A busca avaliou no máximo população x gerações seleções | ok | 2126 seleções em 100 gerações; 13 propostas sem atributo, descartadas |
| O erro de cada seleção é 1 menos a média do F1-macro dos datasets, e o F1-macro de cada dataset sai da matriz de confusão gravada | ok | 2126 seleções |
| Em toda medida, a matriz de confusão soma o total de registros da validação | ok | 6378 medidas |
| A fronteira tem todas as soluções não dominadas, e só elas | ok | 13 soluções |
| Toda solução da resposta do NSGA-II está na fronteira | ok | 13 soluções na resposta do NSGA-II; 0 delas são superadas por uma solução avaliada antes |
| A solução escolhida é a mais próxima do ponto ideal; no empate, a de menor erro | ok | 3 atributos, erro 0,082, distância 0,115 |
| Na fronteira, o erro de generalização é 1 menos a média do F1-macro com o dataset não conhecido, e cada matriz de confusão soma a validação do dataset | ok | 13 soluções |
