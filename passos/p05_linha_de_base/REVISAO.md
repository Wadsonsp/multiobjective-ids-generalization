# Passo 5 — Revisão independente

**Data:** 07/12/2026.
**Quem revisou:** um segundo agente, que não participou da produção do passo. Ele recebeu a
nota, o script, os resultados e as figuras, com a instrução de agir como um orientador que
procura falhas. Só leu e refez contas; não alterou o repositório.
**Versão revisada:** commit `70392fa`.
**O que ele não tinha:** os datasets. Por isso não treinou nada de novo.

Nota de vocabulário: este registro usa "dataset não visto", que era o termo no dia da revisão.
Depois dela, o termo passou a "dataset não conhecido" na nota, no script e nos gráficos.

## Veredito do revisor

"A aritmética fecha toda, mas a nota não deve ir aos orientadores como está. Há uma
verificação que afirma mais do que testa, três conclusões mais fortes que a evidência e um
piso de F1-macro que não é piso."

## Achados e o que foi feito

Gravidade: **erro** é algo falso ou conta que não fecha; **risco** é afirmação mais forte que
a evidência ou escolha de método questionável; **clareza** é redação ou figura ambígua.

| Nº | Gravidade | Achado | O que foi feito |
|---|---|---|---|
| 1 | Erro | A verificação "com o dataset conhecido, o modelo fica acima da referência sem modelo" testava só a acurácia balanceada. Pelas três métricas, a árvore fica acima em 8 de 9: a acurácia no CIC fica abaixo | Corrigido no script, que agora compara as três métricas. A nota diz "8 das 9" e registra a expectativa que não se confirmou. O `p05_verificacoes.json` é o da execução e só muda quando o passo rodar de novo |
| 2 | Erro | O limite "tipo dominante" citava o ToN e o CIC e deixava de fora o UNSW, que tem a maior dominância | Corrigido: a nota cita os três |
| 3 | Erro leve | "Quatro tipos ficam abaixo de 0,800" só vale para os 25 tipos do gráfico; entre os 32, são 8 | Corrigido. A nota avisa que a medida é imprecisa nos tipos pequenos. Os intervalos de confiança por tipo não foram acrescentados |
| 4 | Risco | A "melhor resposta fixa" não é piso para o F1-macro: um chute ao acaso na proporção do dataset fica acima dela. E ela é escolhida conhecendo a proporção do dataset medido | Corrigido. A conclusão passou a se apoiar na acurácia balanceada e no MCC. As tabelas ganharam quatro referências sem modelo por dataset. A palavra "piso" saiu |
| 5 | Risco | "Nas 9 comparações" conta 3 matrizes de confusão como 9 evidências, e uma das 9 é empate | Corrigido: "abaixo em 8 e empata em 1; são 3 evidências, e não 9" |
| 6 | Risco | O resultado com o dataset não visto é anticorrelação, e a nota o tratava só como queda. Falta descartar erro de pipeline | A nota registra o fato e diz que o erro de pipeline não foi descartado. Os diagnósticos estão em "Perguntas em aberto". **Em aberto** |
| 7 | Risco | "A árvore decorou o treino" é mais forte que o teste feito. Nenhuma árvore menor foi testada, e há explicações alternativas | Reescrito, com as duas explicações alternativas. O teste com árvores menores fica **em aberto** |
| 8 | Risco | "O custo acompanha o tamanho da árvore" depende de usar a mediana; as faixas de três cenários se sobrepõem | Reescrito, com as faixas. Uma medida de custo melhor fica **em aberto** |
| 9 | Risco | "A queda não vem do treino menor" vale só em sentido estreito | Reescrito, dizendo o que o controle testa e o que não testa |
| 10 | Risco | A nota não declarava dois limites do uso da validação pelo NSGA-II | Acrescentados aos limites. O protocolo fica **em aberto**, para os orientadores |
| 11 | Risco menor | Faltava o número alternativo à média simples entre datasets | Acrescentada a tabela com as três validações juntas |
| 12 | Risco menor | "Compatíveis com as 3 combinações" não foi conferido registro a registro | A nota diz que não foi conferido. A conferência precisa dos dados. **Em aberto** |
| 13 | Clareza | "Visto" com dois sentidos; "domínio" e "dataset" alternados | Corrigido no quadro dos termos |
| 14 | Clareza | Rótulos antigos em nome de figura, colunas, chave do resumo e textos do script | Figura b renomeada; textos do script e de `ids/metricas.py` corrigidos. As colunas e a chave dos arquivos de resultado ficaram com o nome antigo, e a nota explica. Mudar exige rodar o passo de novo. **Em aberto** |
| 15 | Clareza | A figura do custo desenhava a profundidade, e o texto falava de folhas | Corrigido: a figura mostra as folhas |
| 16 | Clareza | Na figura b, os rótulos cortavam a linha de referência | Corrigido: o valor vai dentro da barra quando encostaria na linha |
| 17 | Clareza | Na figura d, as anotações de um painel encostavam no painel seguinte | Corrigido: mais espaço e anotação mais curta |
| 18 | Clareza | Faltava a taxa de alarme falso usual em IDS, sobre os benignos | Acrescentada à tabela da matriz de confusão |
| 19 | Clareza | A frase sobre a `infilteration` sugeria uma explicação não testada | Reescrita |
| 20 | Clareza | Média de 6 medidas sob o título "média dos três datasets"; pergunta do gráfico c sem resposta em palavras; este arquivo não existia | Corrigidos |
| 21 | Código | Nenhum erro que altere números. O `--redesenhar` não refaz as verificações | Registrado na nota |
| 22 | Risco | O teste da nota protegia pouco o texto fora das tabelas: sete trocas feitas pelo revisor passaram | Teste reescrito. As tabelas são geradas de novo a partir dos arquivos, e cada frase numérica é refeita a partir das medidas. As sete trocas do revisor e mais duas agora são pegas. Limite que resta: uma frase nova, sem conta no teste, só tem a rede de segurança |

## O que eu conferi dos achados antes de corrigir

Refiz por conta própria, a partir dos arquivos de resultado: os 8 tipos abaixo de 0,800, os
ataques da `infilteration` que passaram, a conta com as validações juntas, o valor esperado
dos chutes ao acaso e a acurácia balanceada com a resposta invertida.

Não usei na nota o que eu não refiz: os intervalos de confiança e os erros-padrão que o
revisor calculou.

## As cinco perguntas mais duras, segundo o revisor

| Pergunta | A nota respondia? | Depois das correções |
|---|---|---|
| Por que a árvore fica abaixo do acaso, e como saber que não é erro de pipeline? | Não | Continua sem resposta. Está em "Perguntas em aberto", com os diagnósticos |
| O piso é justo? | Em parte | A nota separa as referências e apoia a conclusão em medidas que não dependem do piso |
| O alarme falso do CIC vem da árvore, do undersampling ou da `infilteration`? | Não | A nota lista as três hipóteses e diz que nenhuma foi testada |
| Se o NSGA-II otimiza na validação do dataset não visto, o que resta de não visto? | Não | Está nos limites e nas perguntas em aberto. A decisão é dos orientadores |
| Com uma seed e um custo ruidoso, que diferença contará como ganho? | Em parte | A nota declara o ruído do custo. O critério de ganho continua em aberto |

## O que o revisor não conseguiu verificar

- Tudo o que exige os datasets: novo treino, variação entre seeds, as causas dos achados 6 e 7.
- Os tempos, que dependem da máquina.
- Os números dos Passos 1 a 4, dos quais ele só comparou os resumos entre si.
- Se os 37 atributos têm o mesmo significado e a mesma unidade nos três datasets.

## Segunda revisão: as duas figuras da linha de base (07/12/2026, à noite)

**O que mudou e foi revisado.** O gráfico da linha de base foi dividido em dois
(`p05_a1_linha_de_base_desempenho.png` e `p05_a2_linha_de_base_generalizacao.png`) e ganhou,
em cada um, o grupo "Média dos três datasets". Um segundo agente, que não participou da
mudança, conferiu as figuras, o código, os testes e o texto. A partir daqui este arquivo usa
"dataset não conhecido", o termo atual.

**O que ele confirmou.** Os 36 valores por dataset e as 12 médias escritos nas duas figuras
são iguais aos de `p05_metricas.csv` e de `p05_resumo.json`. A média vem de
`resumo['objetivos']`; não é digitada nem calculada dentro da figura. O `--redesenhar` não
muda o resumo, as tabelas nem a nota, e os gráficos b, c, d e e saem idênticos.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 23 | Risco | As duas figuras tinham a mesma escala vertical, mas a horizontal diferia: o fundo colorido alargava o eixo só na de generalização | A escala horizontal foi fixada nas duas. Um teste confere tamanho e escala dos dois eixos |
| 24 | Risco | O gráfico não dizia que a média é simples, com o mesmo peso por dataset. Pelas contagens somadas os valores são outros, porque o CIC pesa mais | Rodapé nas duas figuras. A nota diz que, na generalização, cada valor da média vem de um cenário diferente |
| 25 | Erro de rótulo | O título e o rodapé do gráfico das matrizes de confusão falavam em "gráfico da linha de base", no singular | Corrigidos para "gráficos"; o título passou a dizer "de cada dataset" |
| 26 | Risco alto | Os testes novos conferiam as peças da figura, e não a figura final. Nove trocas feitas pelo revisor passavam, entre elas dar a uma figura a média da outra | Teste novo, que confere as duas figuras como são desenhadas: arquivo, título, rótulos, altura, cor e número de cada barra, negrito da média, rodapé, tamanho e escala. As nove trocas e mais uma agora são pegas |
| 27 | Redação | Na nota, "com a mesma escala" valia só para o eixo vertical, e a frase sobre a média vinha antes da que explica a divisão | Reescrito |
| 28 | Resíduo | Um comentário do código ainda dizia "primeiro gráfico" | Corrigido |

**O que ficou como estava, por ser anterior a esta mudança.**

- O zero do eixo vertical aparece como "0", e não "0,00".
- A frase dos parâmetros termina em "Seed teve o valor fixado =42.", que é o texto pedido.
- Um parágrafo histórico da nota ("Ajustes de apresentação") ainda fala em "piso sem modelo".
- Ao redesenhar, os PDF que não mudaram ganham uma data nova e aparecem como alterados no git.
- A ligação entre cada figura e a sua média é feita pela ordem de duas listas. O teste novo
  pega a troca.

**O que o revisor não verificou.** O mesmo da primeira revisão: tudo o que exige os datasets.

## Terceira revisão: gráficos sem a acurácia balanceada e mensagens (07/12/2026, à noite)

**O que mudou e foi revisado.** A acurácia balanceada saiu de todos os gráficos e ficou só nas
tabelas da nota. Os gráficos a1, a2 e f passaram a ter cinco métricas, e o b, duas. O revisor
conferiu também o rascunho das mensagens aos orientadores: cada número contra os arquivos de
resultado e contra o gráfico que a mensagem manda anexar.

**O que ele confirmou.** Nenhum número dos quatro gráficos nem das mensagens diverge dos
arquivos. Nenhum gráfico menciona a acurácia balanceada, e ela continua nas tabelas. O
`--redesenhar` não muda o resumo, as tabelas, a nota nem os sete gráficos.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 29 | Erro | Um parágrafo da nota ainda dizia que "o gráfico principal" mostra a acurácia balanceada | Reescrito |
| 30 | Risco | A nota e o script ainda chamavam a melhor resposta fixa de "piso sem modelo" em três lugares | Corrigidos na nota e no script. O `ORIENTACOES.md` ficou como estava: a linha é sobre a métrica do erro, que será tratada depois |
| 31 | Risco | Mensagem: "por causa dos alarmes falsos" atribuía causa não testada à precisão do CIC | A mensagem passou a dar só as contagens |
| 32 | Risco | Mensagem: "treino balanceado único: 155.928 registros" podia ser lida como o treino dos quatro cenários | A mensagem diz o tamanho do treino do cenário A e o dos cenários B, C e D |
| 33 | Risco | Mensagem: "a medida é ruidosa" só se sustenta no cenário A | A mensagem diz que os valores são medianas e relata a faixa do cenário A |
| 34 | Risco | Mensagem: "deixa passar a maior parte dos ataques" omitia que o recall de benigno também cai | A mensagem dá os dois recalls médios e diz que a soma dos dois fica abaixo de 1 nos três datasets |
| 35 | Risco | A versão curta das mensagens dava o custo sem dizer que é mediana e falava em "dois primeiros gráficos" | Corrigido |

**O que ficou como estava.**

- A mensagem dá como próximo passo a 1ª aplicação do NSGA-II e, ao mesmo tempo, diz que o
  erro de pipeline não foi descartado. A ordem das duas coisas é decisão do Wadson.
- No gráfico b, em cinco barras o número fica acima da linha pontilhada e pode ser lido como
  o valor da linha. O gráfico b não vai anexado em nenhuma mensagem.
- No gráfico f há uma faixa vazia entre as métricas e a legenda.

## Quarta revisão: mensagem sobre os níveis intra- e cross-dataset (07/12/2026, à noite)

**O que foi revisado.** O rascunho de uma mensagem aos orientadores que justifica a ausência do
F1 intra-dataset estrito (treinar em um dataset só e medir nele mesmo) e liga os dois gráficos
da linha de base aos níveis intra- e cross-dataset do objetivo geral da dissertação.

**O que ele confirmou.** Os oito valores de F1-macro citados conferem com os arquivos e estão
nos dois gráficos. A orientação de formar um dataset único a partir dos três está registrada.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 36 | Erro | O rascunho dizia que o desempenho é medido "no mesmo modelo que o NSGA-II vai avaliar: um só". Os Passos 6 e 7 não existem, o uso do cenário A é decisão a confirmar, e cada seleção será avaliada em quatro modelos | Frase retirada. A mensagem diz que definir o desempenho sobre o treino com os três datasets é decisão a confirmar |
| 37 | Erro | Um dos três motivos (a figura mantém a leitura por dataset) não era motivo para deixar o intra-dataset estrito de fora | Retirado da lista |
| 38 | Risco | Chamar o primeiro gráfico de "nível intra-dataset" redefinia o termo, e a ressalva vinha depois do rótulo | A mensagem usa os títulos dos gráficos e diz que nenhum dos dois é o sentido estrito |
| 39 | Risco | O rascunho não reconhecia o que fica sem resposta sem o intra-dataset estrito | A mensagem diz: quanto o treino conjunto muda o resultado de cada dataset |
| 40 | Risco | "O dataset medido está no treino" podia ser lido como vazamento | Reescrito: o treino tem registros do dataset, e a medida é na validação |

**O que eu corrigi na sugestão do revisor.** Ele propôs escrever que, no estudo anterior, o
treino era sempre com um dataset só. Isso não vale para o experimento com a MLP, que já
treinava com os três datasets juntos. A mensagem define os sentidos estritos sem citar o
estudo anterior.

## Quinta revisão: figuras no padrão acadêmico (08/12/2026)

**O que foi revisado.** O conjunto novo de figuras da linha de base (dez figuras em
`figuras/arvore/academico/`), a tabela em Markdown e em LaTeX, as legendas, o módulo
`ids/academico.py`, a parte nova do script e os testes. Revisão completa, por um segundo agente
que não participou da produção. Ele não alterou o repositório e não tinha os datasets.

**O que ele confirmou.** Todas as taxas, contagens, alturas de barra, médias, células da tabela
e números das legendas batem com `p05_metricas.csv` e `p05_resumo.json`. As matrizes têm a
classe real nas linhas e a prevista nas colunas. A figura de generalização usa, para cada
dataset, o cenário que não treinou com ele. Nenhum arquivo já versionado mudou com a geração
das figuras.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 41 | Erro | Um comentário do código dava o contraste do texto branco em uma célula de 52 % como 2,4 para 1; a conta dá 2,6 | Corrigido |
| 42 | Risco | Os testes deixavam passar cinco erros feitos de propósito pelo revisor: texto das células em posição trocada (dois casos), cores da legenda invertidas, cor de uma barra trocada e a conta do contraste errada. Outros dois passavam depois de gerar os arquivos de novo: cabeçalho da tabela trocado e número de atributos digitado nas legendas | Testes reforçados. Os sete erros foram refeitos e agora são pegos |
| 43 | Risco | Sem hachura, o recall de ataque e o F1-macro ficam com o mesmo tom em tons de cinza | A legenda passou a dizer a ordem das barras em cada grupo. A opção `--com-hachura` foi criada. As barras lisas são decisão minha |
| 44 | Risco | A tabela em LaTeX cabia em 16 cm com folga de menos de 1 mm na fonte padrão e não cabia com Arial | Colunas mais juntas. A função diz com que fontes foi conferida |
| 45 | Risco | O teste aceitava a largura de 16 cm com tolerância de 0,3 cm | Tolerância de 0,05 cm |
| 46 | Risco | A tabela em LaTeX não protegia caracteres como `_` e `%` | Protegidos |
| 47 | Clareza | Legenda das barras de generalização: "cada valor da média vem de um cenário diferente" podia ser lido como "cada métrica vem de um cenário" | Reescrito: "cada uma das três parcelas da média" |
| 48 | Clareza | "Dataset que não tem nenhum registro no treino" podia ser lido como "nenhum registro idêntico" | Reescrito com a definição da nota: o treino do cenário não tem nenhum registro dele |
| 49 | Clareza | As matrizes individuais não tinham legenda | As legendas dos dois painéis dizem que valem para elas |
| 50 | Clareza | O texto que descrevia o conjunto dizia "16 cm" para todas as figuras e não dava o motivo de tirar o MCC da tabela | Corrigido |

**O que ficou como estava.**

- As legendas repetem "configuração padrão" e listam `random_state=42`. O texto vem do resumo
  do passo, que é anterior a esta mudança.
- O resumo gravado não tem a versão do scikit-learn; ela entra quando o passo rodar de novo na
  máquina dos dados.
- Os parâmetros do modelo aparecem inteiros nas quatro legendas.
- A tabela acadêmica não traz o F1 de cada classe, que está no CSV.
- Os PNG e os PDF gravados não são conferidos pelo conteúdo, só pela existência.
- As figuras gravadas saíram com a fonte Liberation Serif; não havia Times New Roman na máquina
  em que foram geradas.

**O que o revisor não verificou.** Tudo o que exige os datasets. Se o visual e o formato das
legendas correspondem a um padrão escrito do PPGIa ou da PUCPR. A compilação da tabela com o
modelo de dissertação da PUCPR e a impressão em papel.

## Regra de revisão a partir de 08/12/2026

Revisão completa na entrega de um passo. Revisão curta, só de números e afirmações, em
mensagens e ajustes pequenos. A regra está também no `ROTEIRO.md`.

## Sexta revisão (curta): troca dos gráficos, validação e custo (08/12/2026)

**O que foi revisado.** Só números e afirmações do texto novo: a seção "Gráficos" e os outros
trechos alterados da nota, a linha do Passo 5 no `ROTEIRO.md`, a orientação de 08/12/2026 e a
decisão 17 no `ORIENTACOES.md`, e a quinta revisão acima. O contexto: os gráficos `p05_a1`,
`p05_a2` e `p05_f` foram trocados pelas figuras no padrão acadêmico, o Passo 5 foi validado e
os orientadores disseram que o custo leva em conta, por enquanto, o número de atributos e o
tempo de inferência.

**O que ele confirmou.** Nenhum erro de número. Os números do roteiro, a tabela acadêmica e as
legendas batem com os arquivos de resultado. A pasta `academico/` tem as dez figuras, cada uma
em PDF e em PNG, e em `figuras/arvore/` restam só os gráficos b, c, d, e. As três opções de
linha de comando citadas existem. Não sobrou menção aos gráficos trocados como se existissem.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 51 | Risco | Na nota, "os orientadores definiram" deixava o "número só" de custo parecer parte da orientação. No `ORIENTACOES.md` ele está como entendimento meu | Reescrito: a orientação é o que entra no custo; o número só é entendimento meu, a confirmar |
| 52 | Risco | "É o pedido para este grupo" e "a fonte pedida" não diziam quem pediu | Reescrito: o pedido foi meu |
| 53 | Clareza | O quadro dos três objetivos e a decisão "custo medido pelo tempo de inferência" tinham ficado como antes da decisão 17 | As duas linhas apontam para a decisão 17 |
| 54 | Clareza | No roteiro, "Custo: 0,272" já não é o custo inteiro | A linha diz que é só o tempo de inferência, com os 37 atributos |
| 55 | Clareza | A regra nova de revisão estava só neste arquivo | Acrescentada ao `ROTEIRO.md` |
| 56 | Clareza | "O custo: em preto e branco" usava "custo" fora do sentido do objetivo; "as legendas das quatro figuras" convivia com "dez figuras" | Reescritos |

**Depois da revisão.** A nota dizia que o padrão e as figuras foram "aprovados em
08/12/2026", sem dizer por quem. Eu registrei na nota e no `ORIENTACOES.md`: foram os
orientadores. Esta frase não passou pelo revisor.

**O que o revisor não conferiu.** Os testes, o conteúdo visual das figuras, a compilação da
tabela em LaTeX e o que a quinta revisão diz ter feito.

