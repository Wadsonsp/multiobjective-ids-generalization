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

- O padrão visual acadêmico e as figuras novas do Passo 5 (hoje, a referência com os 37
  atributos) foram aprovados.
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

## Orientação de 17/12/2026

- A melhor solução com 3 atributos, escolhida na 1ª passada (Passo 6), é a linha de base
  (baseline) do trabalho.
- A 2ª passada do NSGA-II serve para comparar os classificadores: árvore de decisão e MLP.
- Tudo deve ser avaliado e descrito.

O que eu decidi a partir dela:

- **A MLP faz a própria busca.** Na 2ª passada o NSGA-II roda uma vez com a árvore de decisão
  e uma vez com a MLP, cada um procurando as melhores seleções de 3 atributos. As duas
  fronteiras são comparadas entre si e com a linha de base. A outra forma seria treinar a MLP
  nas seleções que a árvore achou; eu a deixei de lado porque mediria a MLP em atributos
  escolhidos para outro classificador.
- **O Passo 5 muda de nome.** A árvore com os 37 atributos, que eu chamava de linha de base,
  passa a ser a "referência com os 37 atributos". O nome "linha de base" fica só para a
  solução de 3 atributos. As pastas e os arquivos mantêm o nome antigo (`p05_linha_de_base`),
  para não quebrar os links nem o histórico.
- **"Tudo avaliado e descrito"** eu leio assim: toda seleção medida entra na contagem e na
  descrição, venha da busca ou de um complemento. O alcance dessa leitura é meu, a confirmar.

Até 17/12/2026 este documento dizia que a comparação entre árvore e MLP ficava fora desta
rodada e que a MLP entraria depois. As duas afirmações eram decisão minha, a confirmar, e
estavam erradas.

### O custo computacional (17/12/2026, noite)

Os orientadores indicaram o meu artigo do IWCMC 2026
([doi:10.1109/IWCMC69287.2026.11580096](https://doi.org/10.1109/IWCMC69287.2026.11580096))
e pediram que eu aplicasse algo do método dele, para que o custo computacional não seja só o
tempo de inferência. O artigo mede o tempo de treino e o tempo de inferência de cada
classificador, lado a lado.

O que eu decidi a partir disso:

- **Do artigo, só o que trata do custo** entra neste projeto.
- **O custo tem dois tempos: o de treino e o de inferência,** juntados em um número só. Esse
  número é o terceiro objetivo da 2ª passada.
- **A regra para juntar os dois tempos** eu validei em 17/12/2026, e ela ainda precisa ser
  confirmada com os orientadores: o custo é a raiz quadrada do produto de duas razões, o tempo
  de treino dividido pelo da linha de base e o tempo de inferência dividido pelo da linha de
  base. A pesquisa, a regra e os limites dela estão em
  [`passos/p07_nsga2_2a_passada/REGRA_DO_CUSTO.md`](passos/p07_nsga2_2a_passada/REGRA_DO_CUSTO.md).
- **A MLP segue os parâmetros do experimento,** com a seed 42, como a árvore. O experimento é
  o da MLP do estudo preliminar (tag `estudo-preliminar-2026-12-03`); confirmei essa
  identificação em 26/12/2026. A configuração está na decisão 22.
- **Haverá um Passo 8,** depois da 2ª passada.

A minha expectativa é que a árvore de decisão seja sempre mais rápida que a MLP, o que faria
do custo computacional uma contribuição da pesquisa. É uma hipótese: o Passo 7 mede os dois
tempos dos dois classificadores antes de afirmar.

## Orientação de 26/12/2026 (professor Santin)

Perguntei ao professor Santin, por mensagem, sobre a candidata a contribuição da dissertação,
os critérios da 2ª passada e os classificadores. Ele respondeu com três áudios.

O que ele disse, resumido com as minhas palavras (nenhum trecho abaixo é citação):

- **Quem trouxe a importância de minimizar o custo no mundo real fui eu.** Para ele, isso
  pode ser um ponto de interesse do trabalho: um modelo que não só faça o que todo mundo faz,
  mas também traga o custo mais baixo possível.
- **Comparar vários classificadores,** dizendo de cada um qual é a acurácia e qual é o custo.
- **Uma ideia, que ele mesmo depois disse que talvez nem precise:** abrir mão de um pouco de
  acurácia no melhor classificador (2 %, 5 %, 10 %) e ver quanto se ganha em custo, para
  permitir a escolha a quem usa.
- **Com a generalização entra outra variável:** buscar a melhor generalização e o menor
  custo. A acurácia entra na generalização. Para ele, isso forma uma troca entre os dois.
- **O resultado seria uma tabela dos menores custos contra a melhor generalização:** o melhor
  custo, a melhor generalização, ou a melhor generalização pagando um pouco mais de custo.
- **A contribuição estaria aí, mas só com os dados na mão.** Sair escrevendo agora é
  prematuro. Primeiro eu olho os dados e vejo se essa situação existe.
- **A seleção de features multiobjetivo é o meio para chegar nesse resultado.** Para avaliar a
  melhor generalização e o menor custo, a técnica tem de ser controlada e mostrar que eu
  busquei o melhor, e que o resultado não veio do acaso. O processo tem de mostrar a
  melhor generalização e a melhor acurácia; em função disso eu posso fazer escolhas.

O que ele não respondeu:

- se a quantidade de atributos entra como objetivo na 2ª passada, com 4 critérios;
- se a lista de classificadores é a do artigo do IWCMC 2026;
- se comparar formas de definir o custo faz parte da contribuição.

Dos três, a lista de classificadores foi fechada por mim em 27/12/2026: é a da decisão 27, e
não é uma pergunta em aberto. Os outros dois continuam abertos. Os objetivos da 2ª passada não mudaram por causa desta
orientação: ele fala em acurácia, generalização e custo, e a busca já mede o erro com o dataset
conhecido (1 − F1-macro, e não a acurácia), o erro com o dataset não conhecido e o custo. O
que mudou está nas decisões 26 a 31: mais classificadores e as buscas refeitas.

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
| 9 | NSGA-II, 2ª passada | Quantidade de atributos fixa: 3, a do Passo 6. Três objetivos: erro de desempenho, erro de generalização e custo. Roda uma vez com a árvore de decisão e uma vez com a MLP, para comparar os classificadores. As duas fronteiras são comparadas entre si e com a linha de base (decisão 19). Em 26/12/2026 a comparação passou a ter nove classificadores (decisão 27). O que entra no custo está na decisão 17 | Passada, comparação entre os classificadores e linha de base: orientadores, em 04/12 e 17/12/2026. Os três objetivos: orientadores. Uma busca para cada classificador: minha, em 17/12/2026 |
| 10 | Configuração do NSGA-II | População de 24, 100 gerações, seed 42. Operadores que a documentação do pymoo usa para variáveis binárias, sem parâmetro alterado: sorteio binário da população inicial, cruzamento de dois pontos e mutação por inversão de bit, sem soluções repetidas. Seleção sem nenhum atributo é inviável | Minha, a confirmar |
| 11 | Classificador | Árvore de decisão na 1ª passada. Na 2ª passada, árvore de decisão e MLP, no mesmo protocolo. A configuração da MLP está na decisão 22 | Árvore na 1ª passada: minha, a confirmar. Os dois classificadores na 2ª passada: orientadores, em 17/12/2026 |
| 12 | Métricas com validação e teste desbalanceados | Calculadas por dataset e depois tiradas em média, para os três pesarem igual | Minha, a confirmar |
| 13 | Referência com os 37 atributos (Passo 5) | Até 17/12/2026, chamada de linha de base (decisão 20). O classificador com os 37 atributos, sem seleção, em quatro cenários: A com os três datasets (desempenho e custo) e um cenário para cada dataset deixado de fora (generalização). Só treino e validação; o teste não é lido | Minha, a confirmar |
| 14 | Qual métrica é o erro | 1 − F1-macro. Na 1ª passada, medido com o dataset conhecido (erro de desempenho). Até 08/12/2026 a escolha estava em aberto, e a referência com os 37 atributos (Passo 5) mede a acurácia, a acurácia balanceada e o F1-macro lado a lado | Orientadores, em 08/12/2026 |
| 15 | Árvore de decisão | Configuração padrão do scikit-learn, sem limite de profundidade, seed 42. A profundidade e o número de folhas ficam registrados | Minha, a confirmar |
| 16 | Medida do tempo de inferência, um dos dois tempos do custo (decisão 17) | Tempo de inferência por registro, em 65.536 registros da validação (partes iguais dos três datasets, os mesmos para todos os modelos), em lotes de 4.096, com 2 aquecimentos e 7 repetições; fica a mediana. Medido sempre na mesma máquina | Minha, a confirmar |
| 17 | Custo | O tempo de treino e o tempo de inferência, juntados em um número só, que é o terceiro objetivo da 2ª passada. A regra: custo = raiz quadrada de (tempo de treino ÷ o da linha de base) × (tempo de inferência ÷ o da linha de base); a linha de base tem custo 1. A pesquisa e os limites estão em [`REGRA_DO_CUSTO.md`](passos/p07_nsga2_2a_passada/REGRA_DO_CUSTO.md). Na 2ª passada o número de atributos é fixo (decisão 9) e por isso não distingue as soluções. Histórico: até 08/12/2026 o custo era só o tempo de inferência, e é assim que a referência com os 37 atributos (Passo 5) o relata; de 08/12 a 17/12/2026, era o número de atributos e o tempo de inferência | Ir além do tempo de inferência, a partir do artigo do IWCMC 2026: orientadores, em 17/12/2026. Os dois tempos em um número só: minha, em 17/12/2026. Regra para juntar: minha, validada em 17/12/2026, a confirmar com os orientadores |
| 18 | O custo e o tempo de inferência na 1ª passada | Na 1ª passada, a parte do custo é só o número de atributos, que já é um dos dois objetivos. O tempo de inferência de toda seleção avaliada fica gravado, só como relatório, para a regra do custo que vem depois | Minha, em 08/12/2026 |
| 19 | Linha de base (baseline) | A solução escolhida na 1ª passada: a árvore de decisão com os 3 atributos do Passo 6. É contra ela que as soluções da 2ª passada são comparadas | Orientadores, em 17/12/2026 |
| 20 | Nome do Passo 5 | Referência com os 37 atributos. O nome "linha de base" fica só para a solução da decisão 19. As pastas e os arquivos mantêm o nome antigo (`p05_linha_de_base`) | Minha, em 17/12/2026 |
| 21 | O que é contado e descrito | Toda seleção medida entra na contagem e na descrição, venha da busca ou de um complemento | Tudo avaliado e descrito: orientadores, em 17/12/2026. O alcance: leitura minha, a confirmar |
| 22 | MLP | A do experimento com a MLP do estudo preliminar: três camadas escondidas de 2k neurônios (k é o número de atributos da seleção), ReLU, Adam, taxa de aprendizado de 0,001, regularização (alpha) de 0,0001, lotes de 1.024 registros, até 30 épocas, parada antecipada depois de 5 épocas sem melhora de pelo menos 0,0001, atributos padronizados só com o treino, seed 42. As principais diferenças em relação àquele experimento: a parada antecipada usa 10 % do próprio treino, e não a validação, porque aqui a validação mede os objetivos da busca, e por isso a MLP aprende com 90 % do treino; a parada olha a acurácia, e não o F1, porque é o que o scikit-learn oferece; não há peso por classe, porque o treino já é balanceado; o embaralhamento de cada época é o do scikit-learn | Parâmetros do experimento e seed 42: minha, em 17/12/2026. Qual experimento: confirmado por mim em 26/12/2026 (as três camadas de 2k neurônios estão em `Modulos/modelo_mlp.py` da tag `estudo-preliminar-2026-12-03`). As diferenças: minhas, a confirmar |
| 23 | Passo 8 | Vem depois da 2ª passada. Eu proponho que seja a leitura única do conjunto de teste, com as soluções escolhidas | Haverá o Passo 8: minha, em 17/12/2026. O conteúdo: proposta minha, a confirmar |
| 24 | Medida do tempo de treino, o outro tempo do custo (decisão 17) | Tempo de relógio do treino do cenário A (os três datasets), medido uma vez por seleção, na mesma máquina. Na MLP, inclui a padronização dos atributos e a nota de cada época usada na parada antecipada. O tempo de inferência da MLP também inclui a padronização | Minha, em 17/12/2026, a confirmar |
| 25 | Operadores do NSGA-II na 2ª passada | A decisão 10 vale para a população, as gerações e a seed. Os operadores mudam, porque os da 1ª passada não mantêm a quantidade de atributos: sorteio de 3 atributos na população inicial; no cruzamento, o filho fica com os atributos comuns aos dois pais e completa com sorteados entre os que só um deles tem; na mutação, um atributo marcado é trocado por um não marcado. Sem soluções repetidas | Minha, em 17/12/2026, a confirmar |
| 26 | Candidata a contribuição da dissertação | A troca entre o menor custo e a melhor generalização, comparando vários classificadores, mostrada de modo que quem usa possa escolher: uma tabela dos menores custos contra a melhor generalização. Só é escrita depois que os dados mostrarem que essa situação existe | Professor Santin, em 26/12/2026. A importância de minimizar o custo no mundo real: minha |
| 27 | Mais classificadores | A comparação usa vários classificadores, e não só a árvore de decisão e a MLP. A lista é a do meu artigo do IWCMC 2026: Random Forest, Extra Trees, XGBoost, LightGBM, regressão logística, LDA, kNN e MLP, além da árvore de decisão, que dá a linha de base. As configurações estão na decisão 30 | Vários classificadores: professor Santin, em 26/12/2026. A lista do artigo: minha, em 26/12/2026, e fechada por mim em 27/12/2026 |
| 28 | A busca não pode parecer acaso | O processo tem de mostrar que a técnica é controlada e que buscou o melhor. Como mostrar ainda não está definido | Professor Santin, em 26/12/2026. Forma de mostrar: a definir |
| 29 | Como rodar a comparação com os nove classificadores | As buscas da árvore de decisão e da MLP feitas em 18/12/2026 são refeitas junto com as dos classificadores novos: a linha de base é medida uma vez, e as nove buscas usam o mesmo código e os mesmos divisores do custo. As buscas rodam uma depois da outra. Motivo: o script da 2ª passada não aceita resultados medidos com outra versão do código dos classificadores, e acrescentar classificadores muda essa versão. Os resultados de 18/12/2026 continuam no histórico do repositório (commit `e3e154a`); antes da nova execução eles têm de sair da pasta `resultados/` do Passo 7, porque o script não começa enquanto estiverem lá | Minha, em 26/12/2026 |
| 30 | Configurações dos nove classificadores | Árvore de decisão e MLP: as que já estão no projeto (decisões 19 e 22). Os sete novos: as configurações do código antigo deste repositório (`Modulos/classificadores.py`, commit `dc59860`, de 11/06/2026), com quatro ajustes. (1) XGBoost com taxa de aprendizado de 0,1 e 100 estimadores, como no artigo do IWCMC 2026; o código antigo usava 0,3, o padrão da biblioteca. (2) Um processador para todos, porque o custo é tempo medido; o código antigo usava todos os processadores. (3) Sem peso por classe, porque o treino já é balanceado (25.988 registros de cada classe em cada dataset) e o peso seria 1. (4) Atributos padronizados na regressão logística, no kNN e no LDA, com a mesma padronização da MLP; o código antigo normalizava todos com Min-Max. O LDA entrou em 27/12/2026: no teste na máquina virtual ele avisou de estouro numérico com os 37 atributos, porque os dados são de precisão simples e há atributos de valores enormes; sem a padronização ele avisa só do estouro e deixa o peso desses atributos em zero. A padronização entra no tempo de treino e no de inferência desses três, como na MLP (decisão 24). Seed 42 em todos os que aceitam seed; o LDA e o kNN não aceitam, porque não fazem sorteio. Três diferenças em relação ao código antigo que não mudam o modelo: a regressão logística recebe a seed; o parâmetro `penalty` dela não é mais passado, porque o scikit-learn o marcou para remoção, e a regularização continua L2; e o XGBoost tem os 100 estimadores escritos, que já eram o padrão | Minha, em 26/12/2026, a confirmar com os orientadores |
| 31 | O que a nova execução refaz | A 1ª passada (Passo 6) não é refeita. A nova execução da 2ª passada tem de medir, de uma vez, tudo de que as conclusões vão depender, para não precisar de um complemento depois, como o das 703 seleções de 1 e de 2 atributos na 1ª passada | Minha, em 27/12/2026. O alcance de "tudo" na 2ª passada: a definir |
| 32 | A ordem do trabalho na nova execução da 2ª passada | (1) Medir o tempo dos nove classificadores, com várias quantidades de atributos. (2) Perguntar aos orientadores sobre a quantidade de atributos (fixa em 3, ou livre como quarto objetivo), a regra do custo e a regra de um processador. (3) Medir todas as seleções de 1, de 2 e de 3 atributos (37, 666 e 7.770, que somam 8.473 por classificador): vale com a quantidade fixa e com a livre. (4) Rodar a busca do NSGA-II com 3 ou com 4 objetivos, conforme a resposta; sem resposta a tempo, começa pela quantidade fixa em 3, que é a decisão 9, e a livre fica como acréscimo. A quantidade de atributos continua em aberto | Minha, em 27/12/2026 |
| 33 | Sem atalho no código que mede | O código que mede fica como está, igual para todos os classificadores. A ideia de classificar cada registro distinto uma vez, para encurtar o cálculo dos erros, não é adotada agora: economizaria cerca de 4 dias de máquina nos oito classificadores, mas acrescenta código, um caminho diferente para parte dos classificadores e uma igualdade de resultados que teria de ser provada nos dados reais. O kNN fica para depois dos outros oito; para ele, a escolha entre esperar ou adotar esse atalho só nele será feita na hora, sem mexer no código que mede os outros | Minha, em 27/12/2026 |
| 34 | A regra de um processador está mantida | Todos os classificadores são medidos com um processador (ajuste 2 da decisão 30). Motivo: o custo é tempo de relógio, e a linha de base, que é a árvore de decisão, só usa um processador; sem a regra, o custo de um classificador dependeria de quantos processadores ele consegue usar nesta máquina de 88. O que a regra custa: ela desfavorece os classificadores feitos para rodar em paralelo, e o custo medido é o esforço de computação, e não o tempo de resposta em uma máquina grande. Deixa de ser uma das perguntas da decisão 32 | Minha, em 27/12/2026 |
| 35 | Os dois atributos de valores extremos ficam como estão, e o limite é declarado | DST_TO_SRC_SECOND_BYTES e SRC_TO_DST_SECOND_BYTES têm poucos registros com valores gigantescos (até 2,61e38 e 1,56e37). Na padronização, esses poucos valores dominam a conta, e os outros valores do atributo são reduzidos a 2 e a 4 valores distintos no treino (eram 17.251 e 23.476). Por isso a MLP, a regressão logística, o LDA e o kNN, que usam a padronização, rodam praticamente sem esses dois atributos; a árvore de decisão, a Random Forest, as Extra Trees, o XGBoost e o LightGBM não são afetados. Nada é tratado antes da padronização. O limite vai declarado na nota do Passo 7, com os números do diagnóstico de 27/12/2026 (`p07_diagnostico_atributos.csv`) | Minha, em 27/12/2026 |
| 36 | A medida completa na nova execução da 2ª passada | Com seis classificadores, todas as seleções de 1, de 2 e de 3 atributos são medidas (8.473 por classificador), na ordem LDA, regressão logística, árvore de decisão, XGBoost, MLP e LightGBM, do mais rápido para o mais lento pela medida de tempo de 27/12/2026. Depois, a busca do NSGA-II com esses seis usa essas medidas, sem treinar de novo. Random Forest e Extra Trees ficam só com a busca, porque a medida completa levaria dias com cada um. O kNN continua para depois (decisão 33). A classificação é binária (decisão 1). As regras de detalhe (ordem sorteada das seleções, conferência da linha de base ao longo da medida, registro da seleção que não treina) estão na nota do Passo 7 | O desenho: meu, em 27/12/2026. As regras de detalhe: minhas, a confirmar |
| 37 | Multiclasse e features invariantes | A classificação multiclasse deve entrar na dissertação, como uma segunda rodada, depois da binária. O primeiro passo é um mapeamento dos tipos de ataque entre os datasets, porque dos 30 nomes só 2 aparecem em dois datasets e nenhum nos três (Passo 1); o desenho do multiclasse é decidido com esse mapeamento na mão. A regra do que é uma feature "invariante" ainda não existe: ela é escrita antes de olhar os resultados da medida completa. As duas coisas são preparadas enquanto a medida completa roda, e não mudam o código que mede | Minha, em 27/12/2026. O mapeamento e a regra: a fazer |

## O que fica fora desta rodada

- Os experimentos E1, E2 e E3. Estão guardados na tag `estudo-preliminar-2026-12-03`.
- A classificação multiclasse.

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
