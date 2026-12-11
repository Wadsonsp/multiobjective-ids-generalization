# Passo 6, complemento: todas as seleções de 1 e de 2 atributos

Situação: aguardando a execução na máquina virtual.

Esta nota foi escrita antes de existir qualquer resultado do complemento. O que a execução
mostrar entra depois, em "Obtido".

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

Aguardando a execução.
