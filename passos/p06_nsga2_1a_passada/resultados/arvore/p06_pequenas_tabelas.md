<!-- Gerado por pequenas.py. Não editar: a nota COMPLEMENTO.md copia estas tabelas e um teste confere. -->

## O complemento

|  | Valor |
|---|---:|
| Seleções de 1 e de 2 atributos, todas medidas | 703 |
| Dessas, já avaliadas na busca (medidas de novo, como conferência) | 135 |
| Dessas, novas | 568 |
| Seleções avaliadas ao todo, com as da busca | 2.694 |
| Modelos treinados | 703 |
| Tempo total | 4,9 min |

## As seleções de 1 e de 2 atributos

| Atributos | Seleções possíveis | Medidas | Já avaliadas na busca | Menor erro na busca | Menor erro entre as novas | Menor erro de todas | Erro abaixo do qual a quantidade mudaria | Mais perto do ponto ideal que a escolhida |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37 | 37 | 18 | 0,208 | 0,266 | 0,208 | 0,112 | 0 |
| 2 | 666 | 666 | 117 | 0,118 | 0,140 | 0,118 | 0,102 | 0 |

## As seleções de menor erro, de cada quantidade

| Atributos | Seleção | Erro | Distância ao ponto ideal | Já avaliada na busca |
|---:|---|---:|---:|---|
| 1 | TCP_WIN_MAX_IN | 0,208 | 0,210 | sim |
| 1 | OUT_BYTES | 0,221 | 0,223 | sim |
| 1 | DST_TO_SRC_SECOND_BYTES | 0,223 | 0,225 | sim |
| 1 | TCP_WIN_MAX_OUT | 0,224 | 0,225 | sim |
| 1 | DST_TO_SRC_AVG_THROUGHPUT | 0,248 | 0,250 | sim |
| 2 | OUT_BYTES e TCP_WIN_MAX_OUT | 0,118 | 0,129 | sim |
| 2 | DST_TO_SRC_SECOND_BYTES e TCP_WIN_MAX_OUT | 0,118 | 0,129 | sim |
| 2 | DST_TO_SRC_AVG_THROUGHPUT e TCP_WIN_MAX_OUT | 0,119 | 0,131 | sim |
| 2 | DST_TO_SRC_SECOND_BYTES e TCP_WIN_MAX_IN | 0,128 | 0,139 | sim |
| 2 | DST_TO_SRC_AVG_THROUGHPUT e TCP_WIN_MAX_IN | 0,129 | 0,140 | sim |

## A solução escolhida, antes e depois

|  | Atributos | Erro | Distância ao ponto ideal | Seleção |
|---|---:|---:|---:|---|
| Na busca | 3 | 0,082 | 0,115 | IN_BYTES, LONGEST_FLOW_PKT, TCP_WIN_MAX_IN |
| Com o complemento | 3 | 0,082 | 0,115 | IN_BYTES, LONGEST_FLOW_PKT, TCP_WIN_MAX_IN |

## A fronteira, antes e depois

|  | Valor |
|---|---:|
| Soluções na fronteira da busca | 13 |
| Soluções na fronteira com o complemento | 13 |
| Soluções novas, vindas do complemento | 0 |
| Soluções da busca que saíram da fronteira | 0 |
| Soluções da fronteira com origem na busca | 13 |

## Verificações

| Verificação | Situação | Detalhe |
|---|---|---|
| Foram medidas todas as seleções de 1 a 2 atributos, cada uma uma vez | ok | 703 medidas; 703 possíveis |
| Cada seleção foi medida de novo, com um modelo treinado só para ela | ok | 703 modelos treinados para 703 seleções |
| Os dados e o modelo são os mesmos da busca | ok | assinatura igual |
| As seleções que a busca já tinha avaliado dão a mesma medida quando medidas de novo: erro, métricas, matrizes de confusão e tamanho da árvore | ok | 135 seleções medidas duas vezes; 0 diferentes |
| O erro de cada seleção é 1 menos a média do F1-macro dos datasets, e o F1-macro de cada dataset sai da matriz de confusão gravada | ok | 703 seleções |
| Em toda medida, a matriz de confusão soma o total de registros da validação | ok | 2109 medidas |
| A fronteira tem todas as soluções não dominadas da busca e do complemento, e só elas | ok | 13 soluções entre 2694 seleções |
| A solução escolhida é a mais próxima do ponto ideal; no empate, a de menor erro | ok | 3 atributo(s), erro 0,082, distância 0,115 |
| A quantidade escolhida muda se, e só se, alguma seleção pequena fica mais perto do ponto ideal do que a escolhida na busca | ok | 0 seleção(ões) mais perto; a quantidade não mudou |
