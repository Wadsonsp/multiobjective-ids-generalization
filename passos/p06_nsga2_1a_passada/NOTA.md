# Passo 6 — NSGA-II, 1ª passada

Situação: executado em 08/12/2026 e **validado em 17/12/2026**, depois do complemento.

Da seção "Pergunta" até a seção "Previsto", esta nota foi escrita antes de existir qualquer
resultado, e esse trecho não foi mudado depois: o que seria feito, a regra de escolha e o que
eu esperava encontrar. Este cabeçalho e tudo o que vem depois de "Previsto" foram escritos ou
completados depois da execução.

**Resultado: a regra escolheu 3 atributos.** O complemento de 17/12/2026, que mediu todas as
seleções de 1 e de 2 atributos, não mudou a quantidade (`COMPLEMENTO.md`).

**Sobre os nomes.** Desde 17/12/2026, a árvore de decisão com os 37 atributos (Passo 5) é
chamada de "referência com os 37 atributos", e "linha de base" passou a ser o nome da solução
de 3 atributos escolhida neste passo (decisões 19 e 20 do `ORIENTACOES.md`). Nos trechos
escritos antes da execução, de "Pergunta" a "Previsto", e nas verificações gravadas pelo
script, "linha de base" ainda quer dizer a referência com os 37 atributos.

## Pergunta

Qual é a quantidade ótima de atributos?

## O que será feito

O NSGA-II procura, com a árvore de decisão, seleções de atributos entre os 37 da linha de
base. O resultado do passo é uma quantidade de atributos. É ela que vai para a 2ª passada, em
que a busca recomeça com a quantidade fixa e os três objetivos. A seleção escolhida aqui não
passa adiante: só a quantidade.

Cada solução candidata é uma seleção com pelo menos um atributo. Para medir uma seleção, a
árvore é treinada só com os atributos dela, com o treino balanceado do Passo 4 e a seed 42, e
medida na validação de cada dataset (Passo 3). O teste não é lido.

Como rodar:

- teste rápido, de poucos minutos: `python passos/p06_nsga2_1a_passada/executar.py --teste-rapido`
- a busca inteira: `python passos/p06_nsga2_1a_passada/executar.py`

Se a execução for interrompida, é só rodar de novo o mesmo comando. As seleções já medidas
ficam guardadas a cada geração e não são treinadas de novo.

## Os dois objetivos

Os dois são minimizados.

| Objetivo | O que é | Como é medido |
|---|---|---|
| Erro | **1 − F1-macro com o dataset conhecido** | Um modelo treinado no cenário A (UNSW, ToN e CIC) só com os atributos da seleção, medido na validação de cada dataset. Fica a média simples dos três datasets |
| Número de atributos | Quantos atributos a seleção tem | Contagem, de 1 a 37 |

O erro é a mesma medida do objetivo de desempenho da linha de base. Lá, com os 37 atributos,
ele vale 0,147.

Nesta passada, a parte do custo é só o número de atributos. O tempo de inferência não entra
na busca.

## A fronteira

A fronteira são as soluções que nenhuma outra supera nos dois objetivos ao mesmo tempo:
nenhuma outra tem erro menor ou igual com menos atributos, nem menos atributos ou a mesma
quantidade com erro menor.

Ela é tirada de **todas as seleções que a busca avaliou**, e não só da população da última
geração. A população tem tamanho fixo, e o NSGA-II pode largar no caminho uma solução que
continua sem ser superada. O arquivo da fronteira marca quais soluções também estão na
resposta do NSGA-II.

## A regra de escolha, declarada antes de rodar

Fica a solução da fronteira **mais próxima do ponto ideal**. O ponto ideal é erro 0 e nenhum
atributo. Os dois eixos vão de 0 a 1: o erro já está nessa escala, e o número de atributos é
dividido por 37. A distância é a raiz da soma dos dois quadrados.

No empate de distância, fica a solução de menor erro. Se ainda empatar, a que a busca avaliou
primeiro.

A quantidade de atributos dessa solução é o resultado do passo.

## O que é medido só como relatório

Nada do que está aqui entra na busca nem na regra de escolha. A quantidade escolhida não muda
por causa destes números.

| Medida | Em quais soluções | Como |
|---|---|---|
| Erro de generalização: 1 − F1-macro com o dataset não conhecido | Nas soluções da fronteira | Os cenários B, C e D treinados com a mesma seleção, cada um medido na validação do dataset que ele não conhece. Média simples dos três |
| Tempo de inferência | Em toda seleção avaliada | Como na linha de base: os mesmos 65.536 registros, na mesma ordem; fica a mediana |
| Tamanho da árvore | Em toda seleção avaliada | Profundidade, folhas e nós |

## A conferência antes da busca

Antes de gastar horas, o script confere a régua: com os 37 atributos marcados, o erro tem de
ser o da linha de base. Se não for, ele para e não começa a busca. Essa seleção com os 37
atributos só entra na fronteira se a própria busca chegar a ela.

## A configuração do NSGA-II

| Item | Valor |
|---|---|
| População | 24 soluções |
| Gerações | 100 |
| Seleções avaliadas | No máximo 2.400 (24 por geração) |
| Seed | 42 |
| População inicial | Sorteio: cada atributo entra ou não com a mesma chance |
| Cruzamento | Dois pontos, com probabilidade de 0,9 |
| Mutação | Inversão de bit: cada atributo troca de estado (entra na seleção ou sai dela) com chance de 1 em 37. Podem trocar vários de uma vez, ou nenhum |
| Soluções repetidas | Não entram na população |
| Seleção sem nenhum atributo | Inviável: é descartada e nunca chega à fronteira |

Os operadores são os que a documentação do pymoo usa para variáveis binárias, sem nenhum
parâmetro alterado. Os operadores que a classe do NSGA-II traz por padrão são para números
reais e não servem para uma seleção de atributos. As probabilidades acima são as do pymoo
0.6.2. As de fato usadas na execução ficam gravadas no resumo do passo, lidas do próprio
pymoo, junto com a versão dele.

## Previsto

Escrito antes de rodar.

- **A conferência bate.** Com os 37 atributos, o erro é 0,147, o da linha de base.
- **A fronteira mostra uma troca.** Com menos atributos, o erro sobe. Espero que ele suba
  devagar enquanto há muitos atributos, porque atributos de fluxo costumam repetir informação,
  e depressa quando sobram poucos.
- **A regra escolhe uma quantidade pequena,** bem abaixo de 37. O eixo dos atributos vai de 0
  a 1 inteiro, e o erro deve variar em uma faixa estreita. Por isso a distância ao ponto ideal
  pesa mais a quantidade de atributos do que o erro.
- **O erro de generalização da fronteira continua alto,** perto do da linha de base (0,617),
  porque a busca não olha para ele. Não sei prever se ele melhora ou piora com menos
  atributos.
- **O tempo de inferência cai pouco com menos atributos.** Na linha de base ele acompanhou o
  tamanho da árvore, e não a quantidade de atributos.
- **Não sei se 100 gerações bastam.** O HV (hipervolume) da fronteira a cada geração vai
  mostrar se a busca ainda estava avançando quando parou.

## Obtido

Executado em 08/12/2026, na máquina virtual. As tabelas desta seção são geradas pelo script
(`resultados/arvore/p06_tabelas.md`); um teste confere que a nota as copia sem mudança.

### A busca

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

A conferência antes da busca bateu: com os 37 atributos, o erro foi o mesmo do Passo 5.

### A fronteira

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

- **A regra escolheu a solução com 3 atributos:** IN_BYTES, LONGEST_FLOW_PKT e TCP_WIN_MAX_IN,
  com erro de 0,082 e distância de 0,115 ao ponto ideal.
- **As duas vizinhas ficaram logo atrás, praticamente à mesma distância (0,129):** a de 4
  atributos (erro 0,071) e a de 2 atributos (erro 0,118).
- **Há quatro pares de soluções com o mesmo erro,** com 3, 4, 5 e 6 atributos. Em cada par, a
  única diferença é a troca de LONGEST_FLOW_PKT por MAX_IP_PKT_LEN, e as matrizes de confusão
  gravadas das duas são idênticas.
- **O segundo desempate foi usado.** Entre as duas soluções de 3 atributos, com o mesmo erro e
  a mesma distância, ficou a que a busca avaliou primeiro. A quantidade, que é o resultado do
  passo, é 3 nas duas.

Essa troca aparece também fora da fronteira. Entre todas as seleções avaliadas:

| Atributos trocados um pelo outro | Trocas avaliadas nas duas formas | Com erro idêntico | Maior diferença de erro |
|---|---:|---:|---:|
| LONGEST_FLOW_PKT e MAX_IP_PKT_LEN | 43 | 37 | 0,000015 |

Os dois atributos dão quase sempre o mesmo erro nestes dados. Eu não comparei as duas colunas
nos dados.

### A solução escolhida e a referência com os 37 atributos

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

### O relatório de generalização, por dataset

Com o dataset não conhecido. Os dois recalls são a média dos três datasets. A soma do recall de
ataque com o recall de benigno vale 1 para uma resposta que não olha o registro; abaixo de 1,
o modelo separa as classes pior do que ela.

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

### O que a busca visitou das seleções pequenas

A última coluna diz que erro uma seleção daquela quantidade precisaria ter para ficar mais
perto do ponto ideal do que a solução escolhida.

| Atributos | Seleções possíveis | Seleções avaliadas | Menor erro encontrado | Erro abaixo do qual a quantidade escolhida mudaria |
|---:|---:|---:|---:|---:|
| 1 | 37 | 18 | 0,208 | 0,112 |
| 2 | 666 | 117 | 0,118 | 0,102 |
| 3 | 7.770 | 223 | 0,082 | é a quantidade escolhida |
| 4 | 66.045 | 268 | 0,071 | 0,040 |

### Complemento: todas as seleções de 1 e de 2 atributos

Executado em 17/12/2026, depois da busca, com o script `pequenas.py`. A nota dele é o
`COMPLEMENTO.md`, e esta tabela é copiada de `resultados/arvore/p06_pequenas_tabelas.md`. A
última coluna conta as seleções que ficam mais perto do ponto ideal do que a solução escolhida.

| Atributos | Seleções possíveis | Medidas | Já avaliadas na busca | Menor erro na busca | Menor erro entre as novas | Menor erro de todas | Erro abaixo do qual a quantidade mudaria | Mais perto do ponto ideal que a escolhida |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37 | 37 | 18 | 0,208 | 0,266 | 0,208 | 0,112 | 0 |
| 2 | 666 | 666 | 117 | 0,118 | 0,140 | 0,118 | 0,102 | 0 |

Nenhuma solução nova entrou na fronteira, e a solução escolhida é a mesma.

### O menor erro de cada quantidade de atributos

Entre todas as seleções avaliadas, e não só as da fronteira.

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

### A regra com os eixos em outras escalas

Só a primeira linha é a regra declarada. As outras não foram usadas: estão aqui para mostrar o
quanto a quantidade escolhida depende da escala dos eixos.

| Escala dos eixos | Quantidade que a regra escolheria |
|---|---:|
| Atributos divididos por 37, o total (é a regra declarada) | 3 |
| Atributos divididos por 24, a maior quantidade avaliada | 2 |
| Os dois eixos entre o menor e o maior valor da fronteira | 3 |
| Erro dividido pelo erro da referência com os 37 atributos; atributos divididos por 37 | 5 |

### O andamento da busca

O HV (hipervolume) vai com quatro casas: com três, as gerações 75 e 100 ficariam iguais.

| Geração | Seleções avaliadas | Soluções na fronteira | HV (hipervolume) | Quantidade que a regra escolheria | Erro dessa solução |
|---:|---:|---:|---:|---:|---:|
| 1 | 24 | 3 | 0,5743 | 14 | 0,099 |
| 10 | 239 | 6 | 0,7780 | 6 | 0,082 |
| 25 | 594 | 6 | 0,8700 | 5 | 0,072 |
| 50 | 1.138 | 9 | 0,8988 | 4 | 0,071 |
| 75 | 1.657 | 9 | 0,9032 | 3 | 0,082 |
| 100 | 2.126 | 13 | 0,9034 | 3 | 0,082 |

### O tempo de inferência (só relatório)

| Relação, entre todas as seleções avaliadas | Correlação de postos (Spearman) |
|---|---:|
| Tempo de inferência e número de atributos | 0,518 |
| Tempo de inferência e número de folhas da árvore | 0,831 |

### O efeito de cada atributo, em pares de seleções

Um par são duas seleções avaliadas iguais em tudo, menos em um atributo: uma tem o atributo e
a outra não. A diferença de erro de cada par vem da presença desse atributo: o treino é o
mesmo, com a mesma seed. A tabela traz
os cinco atributos em que o erro mais sobe com a presença deles e os cinco em que mais cai,
entre os que têm pelo menos 10 pares. A lista inteira está em
`resultados/arvore/p06_atributos.csv`.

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

Os pares não foram sorteados: são os que a busca encontrou. É a comparação mais limpa que os
arquivos permitem, mas não é o experimento direto.

### Com e sem o DNS_QUERY_ID, por tamanho da seleção

Os 32 pares do DNS_QUERY_ID só existem em seleções pequenas. Esta tabela usa todas as seleções
avaliadas, separadas pelo tamanho.

| Atributos na seleção | Seleções | Avaliadas | Com erro menor que o da referência com os 37 atributos | Erro mediano | Menor erro |
|---|---|---:|---:|---:|---:|
| 1 a 5 | sem DNS_QUERY_ID | 852 | 536 (62,9 %) | 0,125 | 0,067 |
| 1 a 5 | com DNS_QUERY_ID | 33 | 0 (0,0 %) | 0,223 | 0,150 |
| 6 a 10 | sem DNS_QUERY_ID | 791 | 728 (92,0 %) | 0,080 | 0,065 |
| 6 a 10 | com DNS_QUERY_ID | 46 | 4 (8,7 %) | 0,155 | 0,146 |
| 11 ou mais | sem DNS_QUERY_ID | 358 | 358 (100,0 %) | 0,076 | 0,066 |
| 11 ou mais | com DNS_QUERY_ID | 46 | 8 (17,4 %) | 0,149 | 0,146 |

## Diferença entre o previsto e o obtido

| Previsto | Obtido | Confere? |
|---|---|---|
| A conferência bate | Bateu | Sim |
| Com menos atributos, o erro sobe: devagar enquanto há muitos, depressa quando sobram poucos | Dentro da fronteira, sim: de 9 para 5 atributos o erro vai de 0,065 a 0,067; de 4 para 1, de 0,071 a 0,208. O que o Previsto não antecipou: com os 37 atributos o erro é 0,147, mais que o dobro do menor erro encontrado | Em parte |
| A regra escolhe uma quantidade pequena | 3 atributos | Sim |
| O erro de generalização da fronteira continua alto, perto de 0,617 | Ficou de 0,595 a 0,630, com uma exceção: a solução de 2 atributos, com 0,542. Na solução escolhida, 0,620 | Sim, com uma exceção |
| O tempo de inferência cai pouco com menos atributos e acompanha o tamanho da árvore | Na solução escolhida ele foi 0,165, contra 0,236 da referência com os 37 atributos medida neste passo. Ele acompanha mais o número de folhas (correlação de 0,831) do que o número de atributos (0,518) | Em parte: caiu mais do que eu esperava |
| Não sei se 100 gerações bastam | A quantidade que a regra escolhe não muda desde a geração 52. A fronteira ainda mudou depois disso: o HV (hipervolume) cresceu até a geração 93, de 0,8988 na geração 50 para 0,9034 na geração 100 | Não era uma previsão |

## O que os números mostram

- **A regra escolheu 3 atributos, com erro menor que o da referência com os 37 atributos.** A solução escolhida
  tem erro de 0,082, contra 0,147 da referência com os 37 atributos.
- **O ganho da solução escolhida vem quase todo do CIC.** Da referência com os 37 atributos para ela, o F1-macro
  no CIC vai de 0,694 a 0,887. No UNSW ele fica em 0,937 (era 0,941) e no ToN em 0,930 (era
  0,925).
- **A maior parte das seleções sem o DNS_QUERY_ID erra menos do que a referência com os 37 atributos.** Das
  2.126 seleções avaliadas, 1.634 (76,9 %) tiveram erro menor que o da referência com os 37 atributos. Entre as
  2.001 sem o DNS_QUERY_ID, foram 1.622 (81,1 %). Entre as 125 com ele, foram 12 (9,6 %).
- **O tamanho da seleção não explica essa diferença.** Com 11 atributos ou mais, as 358
  seleções sem o DNS_QUERY_ID ficam todas abaixo da referência com os 37 atributos, com erro mediano de 0,076.
  Das 46 com ele, 8 ficam abaixo, e o erro mediano é 0,149. Nenhuma das 125 seleções com ele
  tem erro menor que 0,146, e o erro da referência com os 37 atributos é 0,147.
- **Nos pares, o DNS_QUERY_ID piora o erro todas as vezes.** Há 32 pares de seleções avaliadas
  que só diferem por esse atributo. Nos 32, o erro é maior com ele, com diferença mediana de
  0,079. No CIC, o F1-macro cai 0,202 e os alarmes falsos vão de 20.271 para 154.360, nas
  medianas. Nenhuma solução da fronteira usa esse atributo. Junto com o item anterior,
  isso indica que a queda de erro em relação à referência com os 37 atributos vem mais de tirar esse atributo
  do que de ter poucos atributos. A comparação vale para as seleções que a busca avaliou, de
  até 24 atributos. É o indício mais forte que os arquivos permitem, e não o experimento
  direto: falta treinar a referência sem esse atributo.
- **Depois de 5 atributos, o erro quase não cai.** O menor erro fica entre 0,065 e 0,067 de 5
  a 12 atributos. Acima disso ele sobe devagar, até 0,077 com 21 atributos. Com 22, 23 e 24
  atributos há só 3, 3 e 2 seleções avaliadas. As 3 de 22 atributos têm o DNS_QUERY_ID, e por
  isso o menor erro dessa linha é 0,148.
- **O erro de generalização quase não mudou, mas a detecção de ataques piorou.** O erro de
  generalização da solução escolhida é 0,620, contra 0,617 da referência com os 37 atributos. Por dentro, o
  recall de ataque com o dataset não conhecido caiu de 0,105 para 0,036, e o recall de benigno
  subiu de 0,707 para 0,884.
- **Com o dataset não conhecido, a solução escolhida continua separando as classes pior do
  que uma resposta que não olha o registro.** A soma dos dois recalls fica em 0,964 no UNSW,
  0,944 no ToN e 0,852 no CIC. Na referência com os 37 atributos ela era 0,920, 0,704 e 0,811. Das 39 medidas
  da fronteira, 31 ficam abaixo de 1.
- **A quantidade escolhida está parada desde a geração 52, mas a busca não esgotou as seleções
  pequenas.** Ela avaliou 18 das 37 seleções de 1 atributo e 117 das 666 de 2 atributos. Uma
  seleção de 2 atributos com erro abaixo de 0,102, ou de 1 atributo com erro abaixo de 0,112,
  mudaria a quantidade escolhida. Os menores erros encontrados foram 0,118 e 0,208.
- **O complemento mediu todas as seleções de 1 e de 2 atributos, e a quantidade não mudou.** Das 703
  seleções de 1 e de 2 atributos, nenhuma fica mais perto do ponto ideal do que a escolhida.
  Os menores erros continuam os que a busca tinha encontrado, 0,118 e 0,208. Entre as 568
  seleções novas, os menores foram 0,140 e 0,266.
- **A quantidade escolhida depende da escala dos eixos.** Com a regra declarada, ela é 3. Com
  os atributos divididos por 24, seria 2. Com o erro dividido pelo erro da referência com os 37 atributos,
  seria 5.

## Gráficos

Em `figuras/arvore/`, no padrão acadêmico do Passo 5, cada um em PDF e em PNG. As legendas
estão em `resultados/arvore/p06_legendas.md`.

| Arquivo | O que mostra | Pergunta que responde |
|---|---|---|
| `p06_a_fronteira` | Tudo o que foi avaliado (o título diz quantas seleções): as 2.126 da busca, em cinza, e as 568 novas do complemento, em azul-claro. Também a fronteira, a solução escolhida, a curva dos pontos à mesma distância do ponto ideal que ela e, em linha tracejada, o erro da referência com os 37 atributos. Os dois valores da solução escolhida (3 atributos e erro de 0,082) aparecem em negrito nos eixos. O eixo do erro vai até 0,50: ficam acima disso 4 seleções, e a legenda da figura diz isso | Qual é a quantidade ótima de atributos? |
| `p06_b_fronteira_e_generalizacao` | Para cada quantidade da fronteira, o erro de desempenho (usado na busca) e o erro de generalização (só relatório), com os valores da referência com os 37 atributos em linhas tracejadas | A quantidade escolhida é ruim para a generalização? |
| `p06_c_atributos_da_fronteira` | Quais atributos cada solução da fronteira usa. A coluna em vermelho é a solução escolhida | Quais atributos sustentam a fronteira? |
| `p06_d_andamento_da_busca` | Em um gráfico só, a cada geração: o HV (hipervolume) da fronteira, no eixo da esquerda, e a quantidade de atributos da solução que seria escolhida se a busca parasse ali, no eixo da direita. Duas linhas pontilhadas marcam a geração 52, a última em que a quantidade mudou, e a geração 93, a última em que o HV (hipervolume) cresceu | A busca ainda avançava quando parou? |

Para refazer só as figuras, as tabelas e as legendas, sem ler os datasets:
`python passos/p06_nsga2_1a_passada/executar.py --redesenhar`

## Perguntas em aberto

Só a segunda foi respondida, pelo complemento de 17/12/2026. As outras continuam abertas.

1. **O DNS_QUERY_ID é a causa dos alarmes falsos do CIC na referência com os 37 atributos?** Os pares apontam que
   sim. Falta o experimento direto: treinar a referência só com os outros 36 atributos e medir
   de novo.
2. **Existe uma seleção de 1 ou de 2 atributos melhor do que as que a busca achou?** São 703
   seleções ao todo. Respondida: não. O complemento mediu todas, e as de menor erro já eram as
   da busca (`COMPLEMENTO.md`).
3. **LONGEST_FLOW_PKT e MAX_IP_PKT_LEN são a mesma coluna nestes dados?** Basta comparar as duas
   colunas nos três datasets. O complemento trouxe um indício a mais: sozinhos, e em par com
   cada um dos outros 35 atributos, os dois dão a mesma medida. Ainda não é a comparação das
   colunas.
4. **Três atributos são mesmo a quantidade a levar para a 2ª passada?** A regra escolheu 3, mas
   com 5 atributos o erro é 0,067, contra 0,082, e a quantidade muda com a escala dos eixos. A
   decisão de aceitar o ponto fica para a minha validação e para os orientadores.
5. **Outra seed daria a mesma quantidade?** Este passo usou uma seed só.

## O que este passo decide para o próximo

- **A quantidade para a 2ª passada é 3,** se a regra for mantida. O complemento mediu todas as
  seleções de 1 e de 2 atributos, e nenhuma muda a quantidade. Falta a quantidade 4, que só
  seria escolhida com erro abaixo de 0,040; o menor erro que a busca encontrou, em qualquer
  quantidade, foi 0,065.
- **Com 3 atributos fixos, há 7.770 seleções possíveis** (combinações de 37 atributos, 3 a 3).
  É um número pequeno o bastante para medir todas, em vez de buscar com o NSGA-II. Pelo tempo
  desta execução (cerca de 0,7 segundo por modelo treinado e medido), seria cerca de 1 hora e
  meia só para o erro de desempenho, e de três a quatro vezes isso com os cenários B, C e D. É um ponto a levar aos orientadores, e não uma decisão.
- **Se o experimento direto confirmar o efeito do DNS_QUERY_ID,** a leitura da referência com os 37 atributos
  (Passo 5) muda: boa parte do erro dela no CIC viria de um atributo só. Também é um ponto a
  levar aos orientadores.
- **Com o dataset não conhecido, a solução escolhida não ficou melhor do que a referência com os 37 atributos
  no que importa.** O erro de generalização é praticamente o mesmo, e ela detecta menos
  ataques. A soma dos dois recalls subiu nos três datasets, mas continua abaixo de 1. A 2ª
  passada vai ter a generalização como objetivo sem que a causa do resultado ruim seja
  conhecida.
- **O tempo de inferência de todas as seleções avaliadas está gravado,** em
  `p06_avaliacoes.csv`, para a regra do custo.

## Arquivos de resultado

Em `resultados/arvore/` (o teste rápido grava em `resultados/arvore_teste_rapido/`):

| Arquivo | O que tem |
|---|---|
| `p06_resumo.json` | A configuração, a conferência com a referência com os 37 atributos, a solução escolhida e os totais da busca |
| `p06_avaliacoes.csv` | Uma linha por seleção avaliada, na ordem da busca: geração, atributos, erro, F1-macro e matriz de confusão de cada dataset, tempo de inferência e tamanho da árvore |
| `p06_fronteira.csv` | As soluções da fronteira, com a distância ao ponto ideal, a marca da escolhida e o erro de generalização |
| `p06_geracoes.csv` | Uma linha por geração: seleções avaliadas, tamanho da fronteira, menor erro, HV (hipervolume) e a quantidade que a regra escolheria se a busca parasse ali |
| `p06_verificacoes.json` | As verificações do passo e o resultado de cada uma |
| `p06_atributos.csv` | Para cada atributo, o erro e o F1-macro medianos das seleções avaliadas com ele e sem ele, e a comparação em pares |
| `p06_tabelas.md` | As tabelas desta nota, geradas pelo script |
| `p06_tabela_academica.md` e `.tex`, `p06_legendas.md` | A tabela da fronteira e as legendas das figuras, para a dissertação |
| `p06_pequenas.csv`, `p06_pequenas_fronteira.csv`, `p06_pequenas_resumo.json`, `p06_pequenas_verificacoes.json`, `p06_pequenas_tabelas.md` | O complemento com todas as seleções de 1 e de 2 atributos, descrito no `COMPLEMENTO.md` |

## Decisões deste passo

| Decisão | Motivo | Situação |
|---|---|---|
| O erro é 1 − F1-macro com o dataset conhecido (erro de desempenho) | Entre três opções levadas aos orientadores em 08/12/2026: erro de desempenho, erro de generalização e a média dos dois | Orientadores, em 08/12/2026 |
| O erro de generalização das soluções da fronteira é medido só como relatório | Para ver se a quantidade escolhida é ruim para a generalização, sem ela dirigir a busca | Orientadores, em 08/12/2026 |
| Nesta passada, a parte do custo é só o número de atributos | O objetivo do passo é sair com a melhor quantidade de atributos | Minha, em 08/12/2026 |
| O tempo de inferência de toda seleção avaliada fica gravado | Vou precisar dele depois, para a regra do custo | Minha, em 08/12/2026 |
| No empate da regra de escolha, fica a solução de menor erro | Entre duas soluções à mesma distância, prefiro a que erra menos | Minha, em 08/12/2026 |
| Se ainda empatar (mesmo erro e mesma quantidade), fica a que a busca avaliou primeiro | Para o resultado não depender do acaso | Minha, a confirmar |
| A fronteira é tirada de todas as seleções avaliadas, e não só da última população | A população tem tamanho fixo e pode perder uma solução que não foi superada | Minha, a confirmar |
| Operadores binários da documentação do pymoo, sem parâmetro alterado | Os operadores padrão da classe do NSGA-II são para números reais | Minha, a confirmar |
| Seleção sem nenhum atributo é inviável | Não há como treinar um modelo sem atributos | Minha, a confirmar |
| População de 24, 100 gerações e seed 42 | Decisão 10 do `ORIENTACOES.md` | Minha, a confirmar |
| O ponto ideal é erro 0 e nenhum atributo, e o número de atributos é dividido por 37 | É a minha leitura de "o ideal é o que estiver mais próximo de 0", do orientador (decisão 8 do `ORIENTACOES.md`) | Minha, a confirmar |

## Limites

- **Uma seed só.** Diferenças pequenas de erro entre soluções vizinhas da fronteira podem ser
  ruído, e a quantidade escolhida pode mudar com outra seed.
- **A quantidade é escolhida olhando a validação.** O erro da solução escolhida, na validação,
  tende a ser otimista. A medida final é no teste, uma vez, no fim do projeto.
- **A regra do ponto ideal depende da escala dos eixos.** Com os atributos divididos por 37,
  ela tende a puxar para poucos atributos. Vale olhar a fronteira inteira antes de aceitar o
  ponto.
- **A busca não olha a generalização.** A quantidade pode sair boa para o dataset conhecido e
  ruim para o dataset não conhecido. O relatório mostra isso, mas não muda a escolha.
- **O relatório de generalização tende a ser otimista.** Os modelos dos cenários B, C e D
  não conhecem o dataset medido, mas a seleção de atributos conhece: ela foi escolhida pela
  busca olhando a validação dos três datasets.
- **O relatório de generalização herda o problema da referência com os 37 atributos.** Lá, com o dataset não
  conhecido, o modelo separou as classes pior do que uma resposta que não olha o registro, e
  a causa ainda não é conhecida.
- **O tempo de inferência é medido uma vez por seleção, no meio da busca.** Na referência com os 37 atributos
  essa medida já se mostrou instável. Ele serve para comparar soluções entre si, e não como
  medida fina.
- **Só a árvore de decisão.** A MLP entra depois, no mesmo protocolo.
- **A busca não visitou seleções com mais de 24 atributos.** A população inicial tem cerca de
  metade dos atributos, e a busca desce a partir dali. Acima de 15 atributos, o menor erro de
  cada quantidade vem de poucas seleções. O único ponto com mais de 24 atributos é a linha de
  base, com os 37.
- **A busca não esgotou as seleções pequenas,** que são as que decidem a quantidade: ela
  avaliou 18 das 37 seleções de 1 atributo e 117 das 666 de 2 atributos. O complemento mediu
  todas as de 1 e de 2 atributos. As de 3 e de 4 atributos continuam medidas só em parte: 223
  das 7.770 e 268 das 66.045. Uma seleção melhor de 3 atributos mudaria a seleção, e não a
  quantidade. Uma de 4 atributos só mudaria a quantidade com erro abaixo de 0,040.
- **A comparação em pares não é um experimento.** Os pares são os que a busca encontrou, e não
  foram sorteados. O efeito do DNS_QUERY_ID na própria referência, só com os outros 36
  atributos, não foi medido.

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

Todas passaram.

Validado em: 17/12/2026.
