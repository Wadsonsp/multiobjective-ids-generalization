# Orientações de 04/12/2026 e decisões do recomeço

Este documento separa o que os orientadores pediram do que eu decidi para conseguir executar.
As decisões minhas ficam marcadas como "a confirmar".

## O que os orientadores pediram

1. O trabalho estava confuso. Refazer do zero, com organização clara.
2. Os objetivos são três: generalizar bem entre domínios diferentes, desempenho preditivo e
   custo computacional.
3. Preparação dos dados: aplicar random undersampling em cada um dos três datasets e, depois,
   aplicar random undersampling de novo para formar um dataset único a partir dos três.
4. Dividir a base em 70, 15 e 15.
5. O NSGA-II passa duas vezes. A primeira passada encontra a quantidade ótima de atributos.
   A segunda traz as seleções ótimas para os três objetivos.

Da orientação de 01/12/2026 continua valendo: random undersampling com uma seed, para o
resultado ser reproduzível.

## Respostas dos orientadores na noite de 04/12/2026

Depois do Passo 1, eu perguntei sobre os registros repetidos e os rótulos em conflito.

**Orientador 1:**

- Posso seguir. Retirar as cópias (drop duplicates) antes do random undersampling é comum.
- Rótulos diferentes para a mesma entrada não são comuns. Depois de retirar as cópias devem
  sobrar poucos; se sobrarem, removo e vejo o resultado.
- O ponto principal: a mesma quantidade de eventos de cada um dos três datasets, e balanceado.

**Orientador 2:**

- A mesma quantidade de eventos é só para o treinamento. Nas partes de validação e de teste
  isso não é necessário.
- É importante olhar se um tipo de ataque acontece muito mais que os outros.
- A preferência dele é multiclasse, com balanceamento por classe, porque no binário o tipo
  que acontece muito acaba dominando. Para um primeiro resultado, o binário balanceado serve.

## Orientação de 08/12/2026

- O padrão visual acadêmico e as figuras novas da linha de base (Passo 5) foram aprovados.
- O custo leva em conta, por enquanto, o número de atributos e o tempo de inferência.
- O erro do NSGA-II é 1 − F1-macro.
- Na 1ª passada, o erro é o de desempenho: 1 − F1-macro com o dataset conhecido. O erro de
  generalização das soluções da fronteira é medido depois, só como relatório, sem entrar na
  busca nem na escolha da quantidade. Foi a opção 1 entre as três que eu levei: erro de
  desempenho, erro de generalização e a média dos dois.

Eu entendo que as duas medidas viram um número só de custo. Esse entendimento é meu, a
confirmar, e a regra para juntar as duas ainda não foi definida.

Dois pontos que essa orientação abre, a levar aos orientadores (observações minhas):

- Como juntar duas medidas de unidades diferentes (uma contagem e um tempo) em um número só.
- Na 2ª passada do NSGA-II a quantidade de atributos é fixa (decisão 9). Nela, a parte do
  custo que vem do número de atributos é igual para todas as soluções, e só o tempo de
  inferência as distingue.

## Decisões

| Nº | Assunto | Decisão | Origem |
|---|---|---|---|
| 1 | Rótulo | Binário (benigno e ataque) nesta primeira rodada. Multiclasse, com balanceamento por classe, fica como próximo estágio | Aceito pelo orientador 2 para o primeiro resultado |
| 2 | Limpeza | Antes de tudo, retirar as cópias repetidas (fica um registro por combinação de atributos e rótulo) e, depois, os registros com rótulos em conflito | Orientador 1 |
| 3 | Divisão | Cada dataset limpo é dividido em 70 % treino, 15 % validação e 15 % teste. Validação e teste não são balanceados | Orientadores (04/12, manhã e noite) |
| 4 | Estratificação | A divisão mantém, em cada parte, a proporção de benigno e ataque e de tipo de ataque | Minha, a confirmar |
| 5 | Balanceamento do treino | Só no treino: random undersampling de 1 para 1 entre benigno e ataque em cada dataset, com seed 42, e depois a mesma quantidade de registros dos três datasets | Orientadores 1 e 2 |
| 5a | Sorteio dos ataques no balanceamento | Ao acaso, sem cota por tipo de ataque. A participação de cada tipo no treino balanceado é mostrada em tabela e em gráfico. A cota por tipo fica como variante, com o mesmo tamanho, se os orientadores pedirem | Minha, em 04/12/2026, a confirmar |
| 6 | Tipos de ataque | Mostrar em gráfico a participação de cada tipo de ataque, antes e depois de cada tratamento | Orientador 2 |
| 7 | Generalização | Treinar em dois datasets e testar no terceiro, nas três combinações. O resultado por dataset entra como relatório | Minha, a confirmar |
| 8 | NSGA-II, 1ª passada | Dois objetivos: erro e número de atributos. Quantidade escolhida: a da solução da fronteira mais próxima do ponto ideal (erro 0 e nenhum atributo), com os dois eixos na mesma escala, de 0 a 1. A regra é declarada antes de rodar. Em 07/12/2026 eu larguei a regra anterior, de tolerância fixa no erro, que era minha e tinha um parâmetro arbitrário. Desde 08/12/2026: o erro é o de desempenho (decisão 14); no empate de distância, fica a solução de menor erro e, se ainda empatar, a que a busca avaliou primeiro; a fronteira é tirada de todas as seleções avaliadas na busca; o erro de generalização das soluções da fronteira é só relatório, e o tempo de inferência também (decisão 18) | Passada e critério: orientador (o ideal é o que estiver mais próximo de 0). Leitura de 0 como o ponto ideal dos dois objetivos e a forma de colocar os eixos na mesma escala: minhas, a confirmar. Erro de desempenho e relatório de generalização: orientadores, em 08/12/2026. Desempate pelo menor erro: meu, em 08/12/2026. Segundo desempate e fronteira de todas as avaliadas: minhas, a confirmar |
| 9 | NSGA-II, 2ª passada | Quantidade de atributos fixa. Três objetivos: desempenho, generalização e custo. O que entra no custo está na decisão 17 | Passada: orientadores |
| 10 | Configuração do NSGA-II | População de 24, 100 gerações, seed 42. Operadores que a documentação do pymoo usa para variáveis binárias, sem parâmetro alterado: sorteio binário da população inicial, cruzamento de dois pontos e mutação por inversão de bit, sem soluções repetidas. Seleção sem nenhum atributo é inviável | Minha, a confirmar |
| 11 | Classificador | Árvore de decisão nesta rodada. A MLP entra depois, no mesmo protocolo, para a comparação | Minha, a confirmar |
| 12 | Métricas com validação e teste desbalanceados | Calculadas por dataset e depois tiradas em média, para os três pesarem igual | Minha, a confirmar |
| 13 | Linha de base (Passo 5) | O classificador com os 37 atributos, sem seleção, em quatro cenários: A com os três datasets (desempenho e custo) e um cenário para cada dataset deixado de fora (generalização). Só treino e validação; o teste não é lido | Minha, a confirmar |
| 14 | Qual métrica é o erro | 1 − F1-macro. Na 1ª passada, medido com o dataset conhecido (erro de desempenho). Até 08/12/2026 a escolha estava em aberto, e a linha de base (Passo 5) mede a acurácia, a acurácia balanceada e o F1-macro lado a lado | Orientadores, em 08/12/2026 |
| 15 | Árvore de decisão | Configuração padrão do scikit-learn, sem limite de profundidade, seed 42. A profundidade e o número de folhas ficam registrados | Minha, a confirmar |
| 16 | Medida do tempo de inferência, uma das duas partes do custo (decisão 17) | Tempo de inferência por registro, em 65.536 registros da validação (partes iguais dos três datasets, os mesmos para todos os modelos), em lotes de 4.096, com 2 aquecimentos e 7 repetições; fica a mediana. Medido sempre na mesma máquina | Minha, a confirmar |
| 17 | Custo | Por enquanto, leva em conta o número de atributos e o tempo de inferência, juntados em um número só. A regra para juntar os dois não está definida. Até 08/12/2026 o custo era só o tempo de inferência, e é assim que a linha de base (Passo 5) o relata | O que entra no custo: orientadores, em 08/12/2026. Um número só: entendimento meu, a confirmar. Regra para juntar: a definir com os orientadores |
| 18 | O custo e o tempo de inferência na 1ª passada | Na 1ª passada, a parte do custo é só o número de atributos, que já é um dos dois objetivos. O tempo de inferência de toda seleção avaliada fica gravado, só como relatório, para a regra do custo que vem depois | Minha, em 08/12/2026 |

## O que fica fora desta rodada

- Os experimentos E1, E2 e E3. Estão guardados na tag `estudo-preliminar-2026-12-03`.
- A classificação multiclasse.
- A comparação entre árvore e MLP.

## Cuidados que entram no desenho

- **Os datasets dão nomes diferentes aos ataques.** Dos 30 nomes, só 2 aparecem em dois
  datasets e nenhum nos três (Passo 1). Isso pesa a favor do binário agora e é um obstáculo a
  resolver antes do multiclasse.
- **A limpeza vem antes da divisão.** Sem cópias, um mesmo registro não pode cair no treino e
  no teste.
- **O teste é lido uma única vez,** no fim. A busca do NSGA-II só usa treino e validação.
- **Toda métrica vem acompanhada** de recall de ataque, recall do benigno e de uma referência
  sem modelo.
- **Um passo por vez.** Eu só começo um passo depois de validar o anterior. Os passos que
  preparam os dados são mostrados aos orientadores antes de qualquer NSGA-II.
