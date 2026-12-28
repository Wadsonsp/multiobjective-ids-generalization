# Passo 7 — Revisões independentes

## Primeira revisão (17/12/2026): preparação do passo

Um segundo agente, que não viu o trabalho ser feito, revisou três coisas antes de qualquer
execução com os dados: a nota da regra do custo, o código novo (a MLP e a medida dos tempos)
e a troca de nome do Passo 5 para "referência com os 37 atributos".

**O que ele refez e bateu.** Todos os números da nota do custo, a partir da Tabela II do
artigo do IWCMC 2026: os tempos dos três classificadores da tabela, as médias geométricas
(0,255 e 0,186), as 3,5 vezes no treino, as cerca de 100 vezes na inferência, o empate em
894.030 registros e a ordem igual com as sete referências. A troca de nome não alterou nenhum
número nos 14 arquivos de texto. Os 117 testes daquele momento passaram; com as correções, são 119.

**Os três achados mais sérios**

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 1 | Falta | Com 3 atributos fixos, toda MLP tem a mesma arquitetura. O tempo de inferência não muda com a seleção, e o de treino só muda com o número de épocas. Na busca com a MLP, o custo separa pouco as soluções | Registrado como o primeiro limite em `REGRA_DO_CUSTO.md`. Eu validei a regra antes de conhecer este achado; a nota diz isso. Levar aos orientadores |
| 2 | Código | A parada antecipada da MLP parava depois de 6 épocas sem melhora, e não 5: o scikit-learn para quando a contagem passa do valor configurado | Corrigido no código. Um teste novo confere que a última melhora fica exatamente 5 épocas antes do fim |
| 3 | Afirmação | Frases sobre as fontes mais fortes do que um resumo sustenta, inclusive sobre o artigo dos orientadores (Viegas 2017) | Reescritas: o que eu não li no texto completo saiu ou ficou marcado. Uma afirmação negativa sobre o artigo dos orientadores foi retirada |

**Os outros achados**

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 4 | Afirmação | "É a única em que a ordem não depende de uma escala escolhida por mim" e "sem parâmetro escolhido por mim" eram exagero: os pesos iguais são uma escolha | Reescrito: a ordem não depende da referência nem da unidade; os pesos iguais são escolha minha |
| 5 | Falta | No NSGA-II importa a dominância, e não só a ordem | Acrescentado: a dominância também não muda com a referência; o HV (hipervolume) e os gráficos mudam |
| 6 | Falta | O repositório já tinha medida do ruído dos tempos: 135 seleções medidas duas vezes no Passo 6 | Eu refiz a conta e coloquei os números na nota (6,5 % no treino e 2,6 % na inferência, de mediana) |
| 7 | Afirmação | Pesos iguais tratam o treino, pago uma vez, como a inferência, paga a cada registro | Dito na nota como o ponto fraco da regra |
| 8 | Falta | A nota não discutia a média aritmética das duas razões | Acrescentada, com um exemplo de como a ordem muda com a referência |
| 9 | Afirmação | A nota dava os dois tempos em um número como orientação. Dos orientadores veio ir além do tempo de inferência | Corrigido na nota. No `ORIENTACOES.md`, a origem da decisão 9 foi separada |
| 10 | Afirmação | "A literatura não tem" e "os trabalhos da área" generalizavam a partir de três trabalhos | Trocado por "nos trabalhos que encontrei" |
| 11 | Clareza | "A referência é a linha de base" usava "referência" em mais um sentido | Trocado por "modelo de comparação", com o motivo de ele ser a linha de base |
| 12 | Número | A tabela do artigo tem oito classificadores, sete com tempo de treino; o 0,002 ms tem um algarismo só | Corrigido e avisado |
| 13 | Código | Ordem das classes-base da MLP invertida: o scikit-learn não a reconhecia como classificador | Corrigido, com teste |
| 14 | Afirmação | "Três diferenças" em relação ao experimento preliminar: havia mais | Listadas as principais no código e na decisão 22 |
| 15 | Código | Divisão por zero na medida dos tempos quando o treino da árvore arredonda para zero | Corrigido, com teste |
| 16 | Clareza | As linhas da MLP recebiam o rótulo "linha de base", mas a linha de base é a árvore | O rótulo passou a ser "atributos da linha de base" |
| 17 | Código | A estimativa da duração da busca vinha de 3 seleções | Passou para 10 seleções, com a faixa de tempo entre elas e o registro da máquina |
| 18 | Falta | Não havia decisão sobre a medida do tempo de treino | Decisão 24 no `ORIENTACOES.md` |

**O que ficou como está, e por quê**

- A chave `linha_de_base` tem sentidos diferentes nos arquivos dos Passos 6 e 7, e docstrings
  e arquivos antigos ainda dizem "linha de base" para o modelo de 37 atributos. Os arquivos
  de resultado já validados não são reescritos; o aviso "Sobre o nome" cobre as notas.
- "Referência" em dois sentidos na linha do Passo 5 do `ROTEIRO.md` e nas legendas acadêmicas do Passo 5.
  Não mexi: são textos de passo validado, e a mudança de redação precisa do meu pedido.
- A frase "a melhor solução com 3 atributos é a linha de base" é a da orientação. A busca do
  Passo 6 avaliou 223 das 7.770 seleções de 3 atributos, então a 2ª passada com a árvore pode
  achar uma seleção de 3 atributos com erro menor. A nota do Passo 7 precisa prever esse caso.
- Não há teste que confira os números digitados em `REGRA_DO_CUSTO.md` contra a Tabela II.

**O que o revisor não conferiu.** O conteúdo das fontes externas; ele não abriu nenhuma.
Qualquer medida com os dados reais. Os PDFs das figuras refeitas.

**Depois da revisão.** As correções não voltaram ao revisor.

## Segunda revisão (17/12/2026): o código da busca, antes de rodar

Outro agente revisou a busca (`executar.py`), os operadores de quantidade fixa
(`ids/selecao.py`), a função do custo (`ids/custo.py`), os testes e a nota escrita antes da
execução.

**Conclusão dele.** Nenhum defeito de código que quebre a execução ou troque um número. Os
riscos são de operação: tempos contaminados e divisores do custo diferentes entre a árvore e
a MLP, sem aviso.

**O que ele conferiu e bateu.** O uso do pymoo 0.6.2, lido no código instalado. A busca se
repete com a mesma seed, em três processos. Em uma simulação do tamanho real (37 atributos, 3
por seleção, população de 24, 100 gerações), nenhuma seleção teve outra quantidade e as 100
gerações rodaram. A retomada depois de uma queda no meio de uma geração refaz as medidas que
faltam e dá arquivos idênticos em uma nova execução. A fronteira de três objetivos está
correta. O conjunto de teste não é lido. Os números que a nota cita do Passo 6 batem com os
arquivos. Os 130 testes daquele momento passaram.

| # | Gravidade | Achado | O que foi feito |
|---|---|---|---|
| 1 | Alta (operação) | Nada impedia rodar as duas buscas ao mesmo tempo; os tempos de uma estragariam os da outra | Arquivo de trava: a segunda busca para com uma mensagem. Com teste |
| 2 | Média | Se o arquivo da linha de base sumisse depois da busca da árvore, a MLP mediria outros divisores, sem aviso | O script para se precisar medir a linha de base de novo e já houver resultado de busca. No fim, confere que os divisores são os da outra busca. Com teste |
| 3 | Média | Uma medida lenta, por acaso, pode tirar da fronteira uma solução que estaria nela | Declarado como limite na nota. Não mudei o código |
| 4 | Média | A diferença de 6,5 % no tempo de treino entre os dois dias do Passo 6 foi quase toda no mesmo sentido: é deslocamento, e não ruído simétrico | Dito na nota. A linha de base passou a ser medida de novo no fim de cada busca, e o deslocamento fica gravado e aparece nas verificações como aviso |
| 5 | Média-baixa | A assinatura das medidas guardadas não tinha a máquina nem a versão do código | Entraram as duas |
| 6 | Baixa | Antes da busca, só um dos dois erros da linha de base era conferido com o Passo 6 | Os dois são conferidos antes |
| 7 | Baixa | "O erro se repetiu" com igualdade exata poderia dar falso alarme na MLP | Na MLP, fica como aviso |
| 8 | Baixa | A verificação do custo refaz a mesma fórmula com as mesmas entradas | Mantida, e acrescentada a comparação dos divisores (achado 2) |
| 9 | Baixa | As probabilidades dos operadores não ficavam gravadas | São lidas do pymoo e gravadas no resumo; a nota diz os valores |
| 10 | Baixa | `requirements.txt` aceitava pymoo 0.6.1, que não foi conferido | Passou para 0.6.2 |
| 11 | Baixa | O arquivo da linha de base do teste rápido não estava no `.gitignore` | Acrescentado, com a trava |
| 12 | Baixa | Arquivos JSON gravados sem troca de uma vez | `salvar_json` grava ao lado e troca |
| 13 | Baixa | A nota prometia a comparação entre as fronteiras; o script entrega uma fronteira por classificador | A nota diz que a comparação é feita depois, dos arquivos gravados |
| 14 | Baixa | Os números digitados na `NOTA.md` não têm teste | Não feito. Fica para a escrita do "Obtido" |

**O que os testes não cobrem.** O teste de integração usa datasets de brinquedo com 6
seleções possíveis, então o cruzamento e a mutação quase não rodam nele; eles são testados à
parte, com 10 e com 12 atributos. Nada roda com os dados reais antes da máquina virtual: por
isso o teste rápido vem antes da busca.

**O que o revisor não conferiu.** Nada com os dados reais. Se a MLP repete exatamente o erro
na máquina virtual. As versões do pymoo e do scikit-learn instaladas hoje na máquina virtual.

**Depois da revisão.** As correções não voltaram ao revisor. Com elas, os 133 testes passam.

## Medida dos tempos na máquina virtual (17/12/2026)

Rodei `medir_tempo.py` na máquina virtual. A saída mostrou a árvore mais rápida que a MLP nos
dois tempos, nas 10 seleções medidas, e o erro da linha de base igual ao do Passo 6. Os
arquivos dessa medida ainda não estão no repositório; os números entram nas notas quando
estiverem.

## Terceira revisão, curta (18/12/2026): a mensagem com o resumo dos resultados

Antes de eu ler o resumo das duas buscas, um agente independente refez com um script próprio,
só a partir dos arquivos de `resultados/`, cada número da mensagem.

**Números.** Um não batia: o menor custo da árvore é 0,258, e a mensagem dizia 0,259.
Corrigido. Todos os outros bateram: as contagens, os mínimos, as faixas, as 413 seleções
avaliadas pelas duas buscas, a fronteira conjunta de 137 soluções (129 da árvore e 8 da MLP),
as razões entre o custo medido de novo e o da busca, e o deslocamento de 5,2 % nos tempos.

**Afirmações corrigidas.**

| # | O que estava | O que ficou |
|---|---|---|
| 1 | "A MLP custou mais em todas as medidas" e "a árvore foi mais barata em todas" | Vale para o custo e para o tempo de treino, nas 413 seleções comuns. No tempo de inferência, a MLP foi mais rápida em 17 das 413 |
| 2 | A hipótese do custo "se confirmou" | Os números apoiam a hipótese no custo e no treino; na inferência, ela vale na mediana, e não em todas as seleções |
| 3 | "A MLP empatou com a árvore" no erro com o dataset não conhecido | Empate no melhor valor. Seleção por seleção, a MLP teve esse erro menor em 345 das 413 comuns |
| 4 | "Há uma troca clara entre os dois erros", apoiada em um par | Apoiada em uma contagem: das 31 seleções da árvore com erro até 0,100, nenhuma teve erro com o dataset não conhecido abaixo de 0,521. Na MLP a troca não aparece do mesmo jeito |
| 5 | "De 0,620 para 0,293" | A comparação é desigual: o 0,620 é de uma solução escolhida sem olhar esse erro, e o 0,293 é o menor entre 1.569 seleções escolhidas olhando esse erro |
| 6 | "Onde eu errei no Previsto" sem as previsões que se confirmaram | Acrescentadas |

**O que o revisor não conferiu.** Se o conjunto de teste não foi lido (aceitou o resumo), as
verificações por dentro e a origem da hipótese do custo.

## Quarta revisão, completa (27/12/2026): os sete classificadores novos e a regra de um processador

A mudança: sete classificadores no registro (`ids/modelos.py`), o limite de um processador em
toda medida (`ids/selecao.py`), a medida dos tempos para qualquer classificador
(`medir_tempo.py`), os testes e o `requirements.txt`. O script da busca não foi tocado.

Um agente independente leu a mudança antes do commit, rodou a bateria completa (161 testes,
nenhuma falha) e fez as próprias medidas. Ele não achou erro que mude um resultado. Achou oito
riscos e sete detalhes.

**O que ele conferiu e bateu.**

- **Configurações.** Comparou, parâmetro por parâmetro, os sete classificadores novos com o
  código de junho (`Modulos/classificadores.py`, commit `dc59860`) e com o artigo. As
  diferenças são as quatro da decisão 30 e três sem efeito no modelo, que passaram a constar
  da decisão.
- **Resultados já validados.** Rodou o desempenho e a generalização com o código do commit
  anterior e com o novo, nos mesmos dados sorteados: erros, métricas, matrizes de confusão e
  tamanho do modelo idênticos, para a árvore e para a MLP.
- **O limite não entra no tempo medido.** O contexto do limite é criado fora dos dois trechos
  cronometrados.
- **A regra de um processador,** em uma máquina de 2 processadores: os nove ficaram em 1,00
  dentro do limite. Sem o limite, a MLP, a regressão logística e o LDA ocuparam perto de 2.

**O que foi corrigido por causa da revisão.**

| # | O que ele apontou | O que ficou |
|---|---|---|
| 1 | Na primeira medida de cada processo, as bibliotecas do XGBoost e do LightGBM eram carregadas depois do limite e ficavam fora dele. Sem efeito medido, porque o `n_jobs=1` segura os dois | `um_processador()` carrega os dois pacotes antes de criar o limite. Um teste em processo novo falha sem essa correção |
| 2 | Os testes da conferência dos processadores passavam com a conta trocada, invertida ou com o teto em 100 | Testes novos, com medidas inventadas e com um classificador que ocupa dois processadores de propósito. As três trocas do revisor e mais duas fazem os testes falhar |
| 3 | A conferência não media a generalização, não tinha piso e não avisava que em máquina de um processador ela não prova nada | A razão é medida também na generalização, o resumo guarda a maior e a menor, e a tela avisa quando a máquina tem um processador só |
| 4 | `medir_tempo.py` arredondava o tempo de treino para o milésimo de segundo; a busca não arredonda. Com um classificador rápido, isso muda a medida | O tempo de treino fica como o relógio mediu |
| 5 | O teto de 1,10 tinha uma justificativa sem medida | Teto de 1,05, descrito como escolha minha, ainda não conferida na máquina virtual |
| 6 | Textos imprecisos: "31 folhas por árvore" (é o máximo); "seed em todos os que fazem sorteio" (na configuração usada, o XGBoost, o LightGBM e a regressão logística não dependem da seed); "quem tem n_jobs recebe um processador" (a regressão logística não recebe, e não precisa) | Corrigidos no código e na decisão 30 |
| 7 | Frases do `ORIENTACOES.md` em conflito com as decisões 27 e 29 | Corrigidas |
| 8 | O resumo da medida não guardava evidência do limite | Guarda as bibliotecas de cálculo dentro do limite e a versão do threadpoolctl |

**O que ficou para quando o script da busca for alterado.**

- **A busca não grava a versão do XGBoost e do LightGBM,** nem as inclui na assinatura das
  medidas guardadas (`executar.py`, função `maquina`).
- **Textos do Passo 7 que ainda falam em dois classificadores:** `executar.py`, `NOTA.md`,
  `REGRA_DO_CUSTO.md` (linhas 137 e 138) e `ROTEIRO.md` (linha 15).

**Riscos que só a medida na máquina virtual resolve.**

- **kNN.** Cada seleção classifica 4.056.814 registros: os 1.733.495 da validação no
  desempenho, os mesmos na generalização e 589.824 na medida da inferência. Com dados
  sorteados, na máquina do revisor, isso deu de cerca de 24 s a cerca de 590 s por seleção,
  conforme a quantidade de registros repetidos no treino.
- **LightGBM.** Ele escolhe dentro do treino, por uma medida de tempo, como montar os
  histogramas. Se o tempo de treino variar muito entre repetições, fixar `force_col_wise`
  seria um quinto ajuste a declarar na decisão 30.

**Limites da revisão.** A máquina do revisor tem 2 processadores, então a regra de um
processador só foi distinguida entre 1 e 2; na máquina virtual, de 88, nada foi medido. Os
dados reais não estão no ambiente da revisão: tudo foi medido com dados sorteados.

## Quinta revisão, curta (27/12/2026): o `medir_tempo.py` com a gravação por classificador e as outras quantidades de atributos

A mudança: a árvore é medida primeiro e o kNN por último; os dois arquivos são gravados ao fim
de cada classificador; além das seleções de 3 atributos, são medidas seleções de outras
quantidades; e o resumo estima as horas para medir todas as seleções de 1, de 2 e de 3
atributos (37, 666 e 7.770, que somam 8.473).

Um agente independente leu o arquivo inteiro, refez a conta das horas com números dele e
testou os casos de borda. Não achou erro de lógica. A conta das horas usa, em cada quantidade,
o tempo medido naquela quantidade. Conferiu no scikit-learn 1.9.1 que o kNN usa a busca por
árvore até 15 atributos e a busca completa a partir de 16.

**O que foi corrigido por causa da revisão.**

| # | O que ele apontou | O que ficou |
|---|---|---|
| 1 | Se a execução caísse já na árvore, os arquivos de uma execução anterior ficavam na pasta como se fossem desta | Os dois arquivos são gravados no começo, vazios e marcados como incompletos, com a hora de início |
| 2 | O CSV não era gravado de uma vez: uma queda no meio da gravação podia deixá-lo pela metade | O CSV é gravado ao lado e trocado de uma vez, como o JSON |
| 3 | Os testes só protegiam um dos números contra a mistura de quantidades de atributos | O teste confere também os tempos mínimo e máximo, a inferência, os segundos por seleção, as horas da busca e a variação entre repetições |
| 4 | Um teste dependia de a máquina estar livre: falhou enquanto outra bateria rodava ao mesmo tempo | O teste passou a usar um relógio controlado; continua falhando com a conta trocada ou invertida |
| 5 | A estimativa das horas ficava vazia, sem aviso, se 1, 2 ou 3 atributos não fossem medidos | As quantidades 1, 2 e 3 são sempre medidas |
| 6 | O texto dizia que o resumo informa quais classificadores faltaram, e não havia esse campo | O campo existe |

**O que ficou como está, de propósito.**

- **A gravação é por classificador, e não por seleção.** Uma interrupção no meio do kNN perde
  as medidas do próprio kNN.
- **A estimativa das horas da busca usa só o tempo com 3 atributos.** Vale para a quantidade
  fixa. Se a quantidade ficar livre (decisão 32, em aberto), essa conta tem de ser refeita
  com os tempos por quantidade.

Depois das correções, a bateria completa passou, com 169 testes.

## Sexta revisão, curta (27/12/2026): a padronização no LDA

A mudança (commit `9e2c935`): o LDA passou a receber os atributos padronizados. O motivo foi um
aviso de estouro numérico no teste da medida de tempo na máquina virtual, com os 37 atributos.
A correção foi enviada antes desta revisão, para a medida de tempo poder começar; a revisão
rodou em seguida.

**O que o revisor confirmou.**

- **O motivo.** Com dados sorteados em precisão simples e uma coluna na casa de 1e20, o LDA sem
  padronização avisa do estouro, deixa o peso do atributo em zero e dá erro quando a seleção
  só tem essa coluna. Com a padronização antes, não há aviso e o resultado é igual ao dos
  mesmos dados em escala pequena.
- **A padronização do scikit-learn não estoura** com valores positivos até perto do máximo da
  precisão simples: a média e a variância são calculadas em precisão dupla.
- **Os classificadores de árvores não têm o problema** com valores positivos enormes: XGBoost e
  LightGBM deram previsões idênticas às da escala pequena.
- **O teste novo pega o defeito:** com o LDA antigo, ele falha.

**O que a correção não resolve.**

- **Poucos valores extremos estragam o atributo para quem usa a padronização.** No teste do
  revisor, uma coluna informativa com 10 valores de 1e20 entre 200 mil registros ficou com 11
  valores distintos depois de padronizada, e a acurácia caiu de 0,690 para 0,502. Isso vale
  para o LDA, a regressão logística, o kNN e a MLP, e não para os classificadores de árvores.
  Falta medir nos dados reais, por atributo, o maior valor, o percentil 99,9 e quantos
  valores distintos sobram depois da padronização.
- **Valores enormes só na validação.** Se o treino tiver valores pequenos e a validação tiver
  valores na casa de 1e38, a padronização devolve infinito e os quatro classificadores dão
  erro. Com 1e20 isso não acontece.

**Textos a corrigir na próxima mudança do código.**

- O comentário do LDA em `ids/modelos.py` diz que ele "ignora o atributo sem avisar". Há o
  aviso do estouro; o que não há é aviso de que o peso do atributo ficou em zero.
- O teste novo cobre valores positivos na casa de 1e20, e o nome dele promete mais do que isso.
  A comparação da MLP com uma coluna só é vazia: ela prevê uma classe só nas duas escalas.
- O código cita a decisão 30 do `ORIENTACOES.md`, que ainda não está no repositório.

## Sétima revisão, curta (27/12/2026): o diagnóstico dos dados

O script `diagnostico_dos_dados.py` (commit `76ebffc`) conta os registros distintos da validação
por seleção e mede os valores extremos de cada atributo. Ele foi enviado e rodado na máquina
virtual antes desta revisão, porque só lê os dados e roda em menos de um minuto.

**O que o revisor confirmou.**

- **A contagem dos registros distintos está certa:** igual à do NumPy em 25 casos e em 6.000
  matrizes sorteadas, inclusive com valores enormes em precisão simples.
- **O sorteio das seleções não repete nem trava,** em 216 combinações testadas.
- **A conta da parte distinta corresponde ao que o projeto faz:** uma classificação por
  dataset de validação. A medida da inferência fica de fora, e deve ficar, porque ela é a
  própria medida.
- **A padronização do script é a mesma dos classificadores:** média e desvio em precisão
  dupla, saída em precisão simples.
- **O script não lê o conjunto de teste** e não altera nenhum resultado já existente.

**Os limites que ele apontou.** Nenhum muda os números já lidos.

- **O limite do quadrado é conferido no valor cru, e não no valor padronizado.** Os quatro
  classificadores que padronizam recebem o valor já padronizado. O script não mede o maior
  valor padronizado da validação, nem refaz a padronização em cada cenário que deixa um
  dataset de fora, que é onde a validação pode ficar com valores enormes.
- **A parte distinta sozinha não decide o atalho.** Para a árvore, a regressão logística e o
  LDA, contar os distintos custa mais do que classificar tudo. E o tempo medido da contagem
  não inclui montar o índice que devolve a previsão a cada registro.
- **Só 2 seleções sorteadas para 5, 10, 16 e 20 atributos:** a faixa dessas quantidades diz
  pouco.
- **Um valor infinito nos dados derrubaria o script antes de gravar a primeira parte.**
- **Dois textos imprecisos:** a tela diz "valor infinito", e a conta inclui também os valores
  indefinidos; e o "maior valor padronizado" é só do treino.

Esses pontos ficam para a próxima versão do script, se a decisão for tratar os valores
extremos antes da padronização.


## Oitava revisão, completa (27/12/2026): a medida completa e a busca que usa as medidas dela

**O que foi revisado.** O script novo `medida_completa.py`, as mudanças em `executar.py` (a
leitura e a linha de base compartilhadas, a trava única, as versões dos pacotes, a busca usando
as medidas da medida completa), os testes novos e a seção "Mudança de plano em 27/12/2026" da
nota. O revisor trabalhou em uma cópia do repositório: derrubou a execução com quatro sinais
diferentes, fez 42 mutações no código e conferiu a ordem sorteada em três versões do numpy.
Ele não tinha os dados reais nem a máquina virtual.

**Veredito do revisor.** Nenhum defeito que invalide os números medidos. Sete achados médios e
uma lista de leves.

**O que ele confirmou.**

- **A medida da medida completa é a mesma da busca:** as mesmas chamadas, o mesmo avaliador e
  as mesmas colunas. O código que mede (`ids/`) não foi alterado.
- **A ida e volta pelo arquivo é exata** para os seis classificadores.
- **A mudança em `executar.py` preservou a busca:** mesmas colunas, mesmas verificações, mesma
  1ª geração e mesmos erros nas seleções comuns, comparando com a versão anterior.
- **A retomada funciona** depois de uma parada pedida, de uma interrupção pelo teclado, de um
  processo derrubado e de um terminal fechado: o comando seguinte mede só o que falta.
- **A trava recusa a segunda execução** e só é retirada sozinha quando o processo que a deixou
  não existe mais, nesta máquina.
- **A proteção da linha de base funciona nos dois sentidos,** entre a busca e a medida
  completa.
- **A ordem sorteada é a mesma** com o numpy 2.1.0, 2.5.2 e 2.5.3.
- **A comparação da árvore com o Passo 6 tem com o que comparar nos arquivos reais:** 926
  seleções em comum.
- **Os números da nota batem com os arquivos.**

**Os achados médios e o que foi feito.**

| Achado | O que foi feito |
|---|---|
| Com a medida completa pela metade, a busca media por conta própria as seleções que faltavam, e os números dela deixavam de ser os da medida completa, sem aviso | Corrigido. A busca não começa com a medida completa pela metade, nem quando o resumo dela existe e as medidas não são achadas. A medida completa não começa se já há busca gravada com um classificador que ainda tem seleção a medir. A busca ganhou a verificação de que toda seleção veio da medida completa |
| Um problema em um classificador derrubava a fila inteira, e os erros só ficavam na tela | Corrigido. Antes de medir, cada classificador pedido é criado e as medidas guardadas são lidas. No limite de falhas, o classificador para, os erros vão para `p07_completa_falhas.json` e a execução segue com o próximo; no fim, o comando termina com erro |
| O teste rápido repetido respondia "já estava medido" sem testar nada, e sobras de um teste rápido antigo barravam o novo | Corrigido. O teste rápido apaga, ao começar, só o que tem o rótulo do teste rápido |
| `medir_tempo.py` não usava a trava e regrava os próprios arquivos logo no começo | Corrigido. Ele usa a mesma trava, antes de gravar qualquer coisa |
| Nada acusava a máquina disputada, e mais de um processador era só aviso | Corrigido. Fica registrada também a menor ocupação. Acima de 1,05 no total, a verificação falha; abaixo de 0,95, avisa. A linha de base passou a ser conferida também por tempo, a cada hora |
| Com uma medida só de cada tempo, o custo entre seleções do mesmo classificador pode ser só ruído, em especial no LDA; e o texto falava em "fronteira verdadeira" | Declarado na nota como limite conhecido antes de rodar, com os números da medida de tempo. O texto foi trocado para "a fronteira entre todas as seleções medidas". Repetir as medidas mudaria a regra de uma medida de cada tempo: não foi feito |
| Um arquivo de medidas danificado só seria percebido no fim, depois de medir tudo | Corrigido. A gravação garante o conteúdo no disco antes da troca do arquivo, e a leitura confere cada linha e para antes de medir, com o nome do arquivo |

**Os achados leves.**

- **Corrigidos:** os textos que diziam "na ordem em que foi medida" (é a ordem sorteada); a
  comparação com o Passo 6, que passava sem nenhuma seleção em comum; a nota, que citava as
  decisões "26 a 35" (são 26 a 36), não declarava o limite de 50 falhas e dizia "sem treinar de
  novo"; o texto do `ROTEIRO.md`; o título da nota. Foi acrescentada a verificação de que as
  sessões registradas somam as seleções medidas.
- **Não adotados, com o motivo, que é meu e não do revisor:** a assinatura das medidas cobre
  os cinco arquivos de `ids/` e não os dois scripts do passo, porque incluir os scripts
  invalidaria as medidas a cada mudança de texto neles; a corrida entre duas partidas no mesmo
  instante com uma trava velha, porque sou eu quem dá a partida, uma de cada vez; a
  verificação do custo, que refaz a mesma conta, igual à da busca.
- **Cuidados para a execução, sem mudança de código:** a assinatura inclui a versão do sistema
  da máquina; um reinício com atualização no meio da medida obriga a recomeçar. Durante a
  medida, nada mais pode rodar na máquina, nem os testes.

**Os testes.** Das 42 mutações do revisor, 24 não eram percebidas pelos testes. Foram
acrescentados testes que adulteram a entrada de cada verificação, que controlam os relógios da
medida de um classificador e que cobrem a gravação de tempos em tempos, o limite de falhas, a
parada pedida, a ordem de gravação da assinatura e a precedência das medidas da medida
completa sobre as da busca.

**Segunda passagem do revisor, curta, sobre as correções.** Ele comparou o repositório
corrigido com a cópia que tinha revisado e rodou testes direcionados. Veredito: nenhuma
correção derruba ou estraga a medida. Confirmou que a leitura conferida aceita as medidas
válidas dos seis classificadores, que a conferência da linha de base por contagem ou por tempo
está certa, que o classificador que para por falhas deixa a retomada coerente e que o fluxo
previsto (medida completa, buscas dos seis, busca da Random Forest, segunda chamada da medida
completa) roda sem nenhuma parada. Achou cinco pontos:

| Achado da segunda passagem | O que foi feito |
|---|---|
| O teste rápido da busca ficava barrado depois do teste rápido da medida completa, com uma mensagem falsa ("pela metade") | Corrigido: o teste rápido da busca não usa as medidas da medida completa |
| A nota dizia que entre classificadores a diferença de custo é muito maior que a variação da medida; não é, entre o LDA e a regressão logística e entre a MLP e o XGBoost | Corrigido na nota, com os dois pares citados |
| A limpeza do teste rápido apagaria resultados de verdade se fosse chamada com um rótulo com separador de pasta. Pela linha de comando isso não acontece | Corrigido: só aceita o rótulo do teste rápido |
| Se um classificador tiver uma seleção de 3 atributos que nunca treina, a busca com ele fica barrada | A mensagem da busca passou a dizer isso. O que fazer com essas seleções fica para decidir se o caso aparecer |
| Dois trechos deste registro: a frase sobre a falta de uma segunda passagem, e um motivo atribuído ao revisor que era meu | Corrigidos |

Essas últimas correções foram conferidas pelos testes.
