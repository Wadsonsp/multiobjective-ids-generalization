# Passo 6 — NSGA-II, 1ª passada

Situação: script pronto, **ainda não executado**. Esta nota foi escrita antes de existir
qualquer resultado: o que será feito, a regra de escolha e o que eu espero encontrar.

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

Aguardando a execução na máquina virtual.

## Arquivos de resultado

Em `resultados/arvore/` (o teste rápido grava em `resultados/arvore_teste_rapido/`):

| Arquivo | O que tem |
|---|---|
| `p06_resumo.json` | A configuração, a conferência com a linha de base, a solução escolhida e os totais da busca |
| `p06_avaliacoes.csv` | Uma linha por seleção avaliada, na ordem da busca: geração, atributos, erro, F1-macro e matriz de confusão de cada dataset, tempo de inferência e tamanho da árvore |
| `p06_fronteira.csv` | As soluções da fronteira, com a distância ao ponto ideal, a marca da escolhida e o erro de generalização |
| `p06_geracoes.csv` | Uma linha por geração: seleções avaliadas, tamanho da fronteira, menor erro, HV (hipervolume) e a quantidade que a regra escolheria se a busca parasse ali |
| `p06_verificacoes.json` | As verificações do passo e o resultado de cada uma |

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
- **O relatório de generalização herda o problema da linha de base.** Lá, o resultado com o
  dataset não conhecido ficou pior que o acaso, e a causa ainda não é conhecida.
- **O tempo de inferência é medido uma vez por seleção, no meio da busca.** Na linha de base
  essa medida já se mostrou instável. Ele serve para comparar soluções entre si, e não como
  medida fina.
- **Só a árvore de decisão.** A MLP entra depois, no mesmo protocolo.
