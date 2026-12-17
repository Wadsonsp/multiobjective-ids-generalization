# Passo 6, complemento: todas as seleções de 1 e de 2 atributos

Situação: executado e **validado em 17/12/2026**, junto com o Passo 6.

Da seção "Pergunta" até a seção "Previsto", esta nota foi escrita antes de existir qualquer
resultado do complemento, e esse trecho não foi mudado depois. Este cabeçalho e tudo o que vem
depois de "Previsto" foram escritos depois da execução.

**Resultado: a quantidade escolhida continua 3.**

## Pergunta

A busca do Passo 6 escolheu 3 atributos, com erro de 0,082 e distância de 0,115 ao ponto
ideal. Essa quantidade continua a mesma quando todas as seleções de 1 e de 2 atributos são
medidas?

## Por que a dúvida existe

A regra escolhe a solução da fronteira mais próxima do ponto ideal. Uma seleção de 1 ou de 2
atributos com erro baixo o bastante ficaria mais perto do ponto ideal do que a escolhida, e a
busca não mediu todas elas:

| Atributos | Seleções possíveis | Avaliadas na busca | Menor erro que a busca encontrou | Erro abaixo do qual a quantidade mudaria |
|---:|---:|---:|---:|---:|
| 1 | 37 | 18 | 0,208 | 0,112 |
| 2 | 666 | 117 | 0,118 | 0,102 |

Os dois limites estão arredondados para três casas. O que decide é a conta exata da regra, a
distância ao ponto ideal, e é ela que o script usa.

## O que será feito

O script `pequenas.py` mede as 703 seleções de 1 e de 2 atributos, uma a uma, do mesmo jeito
que a busca mediu: mesmo treino balanceado, mesma validação, mesma árvore de decisão, mesma
seed, erro igual a 1 − F1-macro com o dataset conhecido. O conjunto de teste não é lido.

1. Mede as 703, inclusive as 135 que a busca já tinha avaliado. Essas 135 servem de
   conferência: a medida nova tem de ser igual à da busca.
2. Junta as seleções novas com as 2.126 da busca e refaz a fronteira.
3. Aplica a mesma regra de escolha, com os mesmos desempates.
4. Só como relatório, mede o erro de generalização das soluções que entrarem na fronteira.

Nada muda nos arquivos que a busca gravou. A regra não muda.

Duas regras ficam fixadas antes de rodar:

- **Desempate.** As seleções novas entram depois das 2.126 da busca, na ordem em que o script
  as enumera. Isso só importa em um empate exato de erro e de quantidade: pode decidir qual
  seleção é relatada, nunca a quantidade.
- **Se uma verificação falhar,** o resultado não vale até a diferença ser entendida. Isso
  inclui as 135 seleções repetidas não darem a mesma medida e os dados ou o modelo não serem
  os da busca.

## O que cada resultado significa

- **Nenhuma seleção de 2 atributos com erro abaixo de 0,102, e nenhuma de 1 atributo com erro
  abaixo de 0,112:** a quantidade continua 3, e a dúvida sobre as seleções pequenas fecha.
- **Alguma abaixo desses limites:** a regra passa a escolher 1 ou 2 atributos, e o resultado
  do Passo 6 muda.

No primeiro caso, a fronteira ainda pode ganhar soluções novas de 1 ou de 2 atributos; a
quantidade escolhida continua 3.

O que o complemento não fecha:

- **Uma seleção de 3 atributos melhor que a escolhida** pode existir: a busca avaliou 223 das
  7.770. Ela mudaria a seleção, e não a quantidade.
- **Quatro atributos** só seriam escolhidos com erro abaixo de 0,040. O menor que a busca
  encontrou com 4 atributos foi 0,071, em 268 das 66.045 seleções.
- **Cinco atributos ou mais** não podem ser escolhidos com esta regra, qualquer que seja o
  erro: só a parte dos atributos (5 dividido por 37, que dá 0,135) já passa da distância da
  escolhida, 0,115.

## Previsto

Espero que a quantidade continue 3. O melhor erro que a busca encontrou com 2 atributos é
0,118, e o limite é 0,102. Com 1 atributo a folga é maior ainda: erro de 0,208 contra o limite
de 0,112. Mas a
busca viu só 117 das 666 seleções de 2 atributos, e por isso não dou o resultado como certo.

Espero também que alguma seleção nova de 2 atributos tenha erro menor que 0,118 e entre na
fronteira, sem chegar a 0,102.

## Obtido

Executado em 17/12/2026, na máquina virtual. As tabelas desta seção são geradas pelo script
(`resultados/arvore/p06_pequenas_tabelas.md`); um teste confere que a nota as copia sem
mudança.

### O complemento

|  | Valor |
|---|---:|
| Seleções de 1 e de 2 atributos, todas medidas | 703 |
| Dessas, já avaliadas na busca (medidas de novo, como conferência) | 135 |
| Dessas, novas | 568 |
| Seleções avaliadas ao todo, com as da busca | 2.694 |
| Modelos treinados | 703 |
| Tempo total | 4,9 min |

### As seleções de 1 e de 2 atributos

A última coluna conta as seleções que ficam mais perto do ponto ideal do que a solução
escolhida na busca. É ela que decide.

| Atributos | Seleções possíveis | Medidas | Já avaliadas na busca | Menor erro na busca | Menor erro entre as novas | Menor erro de todas | Erro abaixo do qual a quantidade mudaria | Mais perto do ponto ideal que a escolhida |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37 | 37 | 18 | 0,208 | 0,266 | 0,208 | 0,112 | 0 |
| 2 | 666 | 666 | 117 | 0,118 | 0,140 | 0,118 | 0,102 | 0 |

### As seleções de menor erro, de cada quantidade

As cinco de menor erro com 1 atributo e as cinco com 2 atributos.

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

### A solução escolhida, antes e depois

|  | Atributos | Erro | Distância ao ponto ideal | Seleção |
|---|---:|---:|---:|---|
| Na busca | 3 | 0,082 | 0,115 | IN_BYTES, LONGEST_FLOW_PKT, TCP_WIN_MAX_IN |
| Com o complemento | 3 | 0,082 | 0,115 | IN_BYTES, LONGEST_FLOW_PKT, TCP_WIN_MAX_IN |

### A fronteira, antes e depois

|  | Valor |
|---|---:|
| Soluções na fronteira da busca | 13 |
| Soluções na fronteira com o complemento | 13 |
| Soluções novas, vindas do complemento | 0 |
| Soluções da busca que saíram da fronteira | 0 |
| Soluções da fronteira com origem na busca | 13 |

## Diferença entre o previsto e o obtido

| Previsto | Obtido | Confere? |
|---|---|---|
| A quantidade continua 3 | Continua 3. Nenhuma seleção de 1 ou de 2 atributos fica mais perto do ponto ideal do que a escolhida | Sim |
| Alguma seleção nova de 2 atributos tem erro menor que 0,118 e entra na fronteira, sem chegar a 0,102 | Nenhuma. A melhor seleção nova de 2 atributos tem erro de 0,140, e a fronteira não ganhou nenhuma solução | Não |

## O que os números mostram

- **A quantidade escolhida continua 3.** Das 703 seleções de 1 e de 2 atributos, nenhuma fica
  mais perto do ponto ideal do que a solução escolhida na busca. A dúvida sobre as seleções
  de 1 e de 2 atributos está fechada, para esta regra, com esta escala dos eixos, esta seed e
  a árvore de decisão.
- **A busca já tinha achado as seleções de menor erro.** As cinco de menor erro com 1
  atributo e as cinco de menor erro com 2 atributos já tinham sido avaliadas na busca. Entre
  as 568 novas, o menor erro foi 0,266 com 1 atributo e 0,140 com 2 atributos. Os menores da
  busca eram 0,208 e 0,118. A melhor seleção nova é a 6ª de menor erro entre as 37 de 1
  atributo e a 8ª entre as 666 de 2 atributos.
- **A fronteira não mudou.** Ela tem as mesmas 13 soluções da busca: nenhuma solução nova
  entrou e nenhuma saiu. A solução escolhida é a mesma.
- **A melhor seleção de 2 atributos não troca de lugar com a escolhida.** Ela tem erro de
  0,118 e fica a 0,129 do ponto ideal; a escolhida fica a 0,115. Para trocar, o erro teria de
  cair 0,016, para abaixo de 0,102. Não sei dizer se essa diferença é grande ou pequena: não
  há medida do ruído, porque o passo usou uma seed só.
- **A medição é a mesma da busca.** As 135 seleções que a busca já tinha avaliado foram
  medidas de novo e deram a mesma medida, todas. Os dados e o modelo são os da busca.

## Limites

- **O complemento fecha só as quantidades 1 e 2.** O que ele não fecha está na seção "O que
  cada resultado significa": pode existir uma seleção de 3 atributos melhor que a escolhida, e
  4 atributos só seriam escolhidos com um erro bem menor do que o melhor encontrado.
- **A regra é a mesma, com a mesma escala dos eixos.** O complemento não responde se a regra
  é a certa. A nota do passo mostra que a quantidade muda com a escala dos eixos.
- **Uma seed só,** a mesma da busca.

## Arquivos de resultado

Em `resultados/arvore/`:

| Arquivo | O que tem |
|---|---|
| `p06_pequenas.csv` | Uma linha por seleção medida: atributos, erro, F1-macro e matriz de confusão de cada dataset, tempo de inferência, tamanho da árvore e se a busca já a tinha avaliado |
| `p06_pequenas_fronteira.csv` | A fronteira da busca junto com o complemento, com a distância ao ponto ideal, a marca da escolhida, a origem de cada solução e o erro de generalização |
| `p06_pequenas_resumo.json` | A resposta e os números principais |
| `p06_pequenas_verificacoes.json` | As verificações do script e o resultado de cada uma |
| `p06_pequenas_tabelas.md` | As tabelas desta nota, geradas pelo script |

Para refazer só as tabelas, sem ler os datasets:
`python passos/p06_nsga2_1a_passada/pequenas.py --tabelas`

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

Todas passaram.

Validado em: 17/12/2026.
