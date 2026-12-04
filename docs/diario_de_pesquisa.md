# Meu diário de pesquisa: decisões, experimentos e descobertas

## Como organizo este registro

Eu mantenho este diário para explicar aos meus orientadores como desenvolvo
os experimentos e que evidências utilizo na dissertação. Eu separo o que
**decidi e implementei**, o que **observei** e o que **ainda pretendo investigar**.
Não trato uma hipótese como resultado, nem um orçamento de execução como prova
de convergência.

Eu iniciei este diário em **7 de setembro de 2026**, no horário de Brasília.
Nesta primeira entrada, reconstruo retrospectivamente decisões discutidas ao
longo da preparação. Quando não disponho da data original ou de uma justificativa
contemporânea, eu explicito essa limitação em vez de inventar uma cronologia.
Nas próximas entradas, vou registrar a decisão no momento em que a tomar e
preservar as entradas anteriores, acrescentando correções identificadas.

Eu uso o [protocolo com três datasets](experimento_tres_datasets.md) para a
descrição do método e este diário para acompanhar sua evolução. Eu reúno as
evidências desta entrada no [registro de 7 de setembro](registros/2026-09-07_tres_datasets.json).
Esse registro é uma fotografia do estado observado, não um painel atualizado
em tempo real.

## Entrada 001 — 07/09/2026: minha evolução de duas para três bases

### D01 — Por que mantive inicialmente 15 gerações

**Minha decisão adotada:** eu mantive população 24, 15 gerações e seed 42 na
primeira rodada com três bases, preservando esses parâmetros da configuração
anterior.

**Minha justificativa:** eu quis iniciar a ampliação sem mudar simultaneamente
a quantidade de bases, a população, a seed e o orçamento de gerações. Eu trato
15 gerações como um orçamento exploratório, correspondente a aproximadamente
360 avaliações do NSGA-II, incluindo possíveis máscaras repetidas.

**O que eu não consigo justificar retrospectivamente:** eu não tenho, nos
registros consultados, uma análise que demonstre por que 15 foi escolhido
originalmente ou que esse valor seja ótimo. Minha justificativa documentada
refere-se à manutenção desse orçamento na ampliação para três bases. Eu não
atribuo esse número a uma exigência do NSGA-II ou a uma conclusão da literatura.

**Evidência que me fez questionar o orçamento:** na rodada concluída com duas
bases, observei aumento do hipervolume de 0,100282 para 0,170428. A última geração
ainda acrescentou aproximadamente 0,003375. Por isso, eu não afirmo que a busca
estabilizou ao atingir 15 gerações.

**Consequência para minha dissertação:** eu vou relatar o orçamento e o
comportamento observado separadamente. Manter os parâmetros facilita comparar
as configurações, mas não torna idênticas as tarefas de duas e três bases.

**Minha próxima questão, ainda sem decisão implementada:** depois de examinar
a curva da rodada atual, vou discutir com meus orientadores se ampliarei o
orçamento e se realizarei outras seeds. Eu ainda não defini um limiar de
estabilização, uma janela de gerações ou um novo limite de execução. Antes de
uma nova rodada, pretendo registrar esses critérios, o custo disponível e se
estou fazendo uma análise exploratória ou confirmatória.

Eu vinculo esta decisão à [configuração da rodada anterior](../src/config.yaml),
à [configuração com três bases](../src/config_tres_datasets.yaml) e aos
[valores de hipervolume do experimento concluído](../Resultados/figuras/orientadores_final/convergencia_nsga2.csv).

### D02 — Como ampliei a pergunta experimental

**Minha decisão adotada:** eu incluí NF-CSE-CIC-IDS2018-v2 junto de
NF-UNSW-NB15-v2 e NF-ToN-IoT-v2 na otimização e na avaliação.

**Minha justificativa:** eu quis investigar se a seleção de atributos mantém
um compromisso útil ao considerar uma terceira base da família NetFlow v2.
Eu preservei as bases separadas e passei de duas para seis transferências:
UNSW→ToN, ToN→UNSW, UNSW→CSE, CSE→UNSW, ToN→CSE e CSE→ToN.

**Alternativa que considerei:** inicialmente, considerei reservar a terceira
base apenas como teste externo. Ao decidir incluí-la na otimização, mudei a
pergunta desta rodada. Eu já não posso apresentá-la como teste externo
independente. Para investigar essa condição, precisarei selecionar em duas
bases e avaliar na terceira sem usá-la na seleção ou no ajuste de parâmetros.

Eu detalho esse desenho no [protocolo experimental](experimento_tres_datasets.md).

### D03 — Como mantive dois objetivos com três datasets

**Minha decisão adotada:** eu mantive a formulação biobjetivo:

```text
f1 = 1 - média dos seis F1-macro direcionais
f2 = número de atributos selecionados / número de atributos comuns
```

**Minha justificativa:** eu atribuí o mesmo peso a cada direção, para que uma
base maior não determine diretamente o peso da média. Eu preservei os seis
F1 individuais para investigar perdas que uma média agregada pode esconder.

**Minha limitação de interpretação:** eu reconheço que a composição de `f1`
mudou em relação à rodada de duas bases. Mesmo mantendo escala e referência,
eu não comparo diretamente seus hipervolumes como se medissem a mesma tarefa.

Eu implemento essa formulação em [Modulos/otimizacao.py](../Modulos/otimizacao.py).

### D04 — Como preparei e conferi os arquivos de dados

**Minha decisão adotada:** eu converti o CSV oficial do CSE diretamente do ZIP
para Parquet em lotes, sem subamostragem, e conferi 18.893.708 registros em ambos
os formatos. Eu mantive os números em `float64` no arquivo convertido e usei
`float32` nas features após a limpeza, para reduzir o consumo de memória.
Eu preservei os hashes SHA-256 de origem e destino no registro local de conversão.

**O que observei no carregamento real:** eu obtive 37 atributos comuns e as
seguintes contagens:

| Minha base | Linhas do arquivo | Linhas que removi | Linhas válidas que utilizei |
|---|---:|---:|---:|
| NF-UNSW-NB15-v2 | 1.986.745 | 0 | 1.986.745 |
| NF-ToN-IoT-v2 | 13.135.881 | 131 | 13.135.750 |
| NF-CSE-CIC-IDS2018-v2 | 18.893.708 | 253 | 18.893.455 |
| Total | 34.016.334 | 384 | 34.015.950 |

Eu removi registros com valores ausentes, infinitos ou fora do intervalo
numérico admitido. Eu não reduzi os arquivos por amostragem. Essas contagens
comprovam o uso dos registros válidos dos arquivos locais; eu não as trato,
isoladamente, como comprovação de correspondência integral com toda versão
publicada desses datasets.

Eu descrevo a preparação em [Datasets/README.md](../Datasets/README.md) e
preservo as contagens no [registro desta entrada](registros/2026-09-07_tres_datasets.json).

### D05 — Por que acrescentei o diagnóstico de convergência

**Minha decisão adotada:** eu acrescentei hipervolume por geração, variação do
hipervolume e uma interpretação escrita ao material dos orientadores. Eu
reconheci que o gráfico de Pareto, sozinho, não demonstrava a evolução da busca.

**Meu procedimento:** eu reconstruí as gerações consultando somente o cache,
com os mesmos parâmetros, e conferi a fronteira reconstruída contra a salva.
Eu utilizei referência fixa `(1.1, 1.1)` e os objetivos em `[0,1]`, sem
normalização distinta a cada geração. Eu medi a fronteira sobrevivente, não
um conjunto acumulado de todas as soluções visitadas.

**Minha interpretação:** eu interpreto aumento do hipervolume como progresso
nos objetivos definidos. Não o trato como prova de ótimo global, estabilidade
entre seeds ou generalização em dados externos.

Eu vinculo este procedimento ao [código do diagnóstico](../src/diagnostico_nsga2.py)
e ao [PDF do experimento concluído](../Resultados/figuras/orientadores_final/relatorio_graficos.pdf).
Eu consultei a [análise de convergência do pymoo](https://pymoo.org/getting_started/part_4.html)
como referência metodológica, sem atribuir a ela a escolha específica de 15 gerações.

### D06 — Como limitei minhas conclusões sobre taxonomia e domain shift

**Minha decisão adotada:** eu preservei a definição atual do F1 cross e
explicitei que classes do destino ausentes no treino são agrupadas no código
`-1`. Eu não interpreto esse cálculo como macro-F1 individual de todas as
categorias desconhecidas originais.

**Correção que fiz na apresentação:** eu substituí a atribuição automática de
erros em classes conhecidas a “domain shift” por uma descrição do erro nesse
grupo. Eu reconheço que a partição não isola causalmente domain shift e não
constitui uma decomposição do F1.

**Questão que deixo em aberto:** se eu estudar outra definição de F1, uma tarefa
binária ou uma taxonomia harmonizada, vou registrar outro protocolo e não
misturar os resultados ou caches com os desta rodada.

Eu explico esses limites nas [notas do relatório anterior](../Resultados/figuras/orientadores_final/LEIA-ME.md).

### D07 — Como mantive continuidade e rastreabilidade

**Minha decisão adotada:** eu utilizei `systemd` com reinício após falhas e
persistência após logout. Eu separei as saídas em `Resultados/tres_datasets_v1/`
e identifiquei o experimento pela configuração e pelos hashes dos Parquets.

**Minha justificativa:** eu quis preservar a rodada de duas bases e evitar
reaproveitar um cache agregado cujo objetivo mudou. Eu inicio uma nova busca
para seis direções. Eu uso checkpoints na Fase 1 e salvo cada solução detalhada
concluída na Fase 2, antes de seguir para a próxima.

**O que verifiquei:** eu testei as seis direções, a média dos objetivos, a
separação de identidades, a preparação dos dados e a reconstrução do Pareto.
Também executei o fluxo completo com dados sintéticos até baseline e gráficos,
e confirmei que uma segunda execução reconheceu a conclusão sem recomputar.
Eu interpreto esses testes como verificação do software, não como validação
das hipóteses científicas.

Eu utilizo [executar_experimento.py](../src/executar_experimento.py) e a
[unidade do serviço](../deploy/systemd/ids-tres-datasets.service).

### O que observei no acompanhamento desta entrada

Às **15h49 de 07/09/2026**, eu registrei o serviço ativo, sem reinícios, duas
gerações concluídas e 50 avaliações únicas salvas no cache. Eu ainda não concluí
a otimização com três bases. Eu não confundo as avaliações únicas do cache com
o contador de indivíduos avaliados pelo NSGA-II, pois máscaras podem se repetir.

Na consulta das 14h03, eu havia observado 44 avaliações em aproximadamente
12 horas. A partir desse ritmo, estimei cerca de 100 horas totais para a Fase 1,
mais o tempo da avaliação detalhada. Eu trato essa conta como uma projeção
operacional provisória: custo por máscara, cache e carga da máquina podem
alterá-la. Eu não a utilizo como duração final medida na dissertação.

Eu preservo a configuração, o commit do código, as contagens, a fronteira parcial
e o trecho do log no [registro de evidências](registros/2026-09-07_tres_datasets.json).
Eu identifico o código desta observação pelo commit `b5ae8ed`; esse identificador
antecede a criação do próprio diário.

### Como posso redigir esta decisão na dissertação

> Eu adotei inicialmente população 24, 15 gerações e seed 42, mantendo os
> parâmetros da rodada anterior ao ampliar a análise para três datasets.
> Tratei o número de gerações como um orçamento exploratório, sem pressupor
> convergência. Para examinar a evolução da busca, acompanhei o hipervolume
> com escala e ponto de referência fixos. No experimento anterior, com duas
> bases, observei melhoria também na última geração, o que motivou a discussão
> sobre ampliar o orçamento em investigações posteriores. Na rodada com três
> bases, passei a agregar seis direções de transferência, preservando seus
> resultados individuais para evitar que a média ocultasse diferenças.

Eu considero esse parágrafo uma proposta de redação baseada nos registros
atuais. Antes de incorporá-lo à dissertação, vou ajustá-lo aos resultados finais
e à discussão com meus orientadores.

## Entrada 002 — 07/09/2026: como interpretei o log do algoritmo

Às 17h24, eu confirmei duas gerações concluídas, 56 máscaras únicas salvas e
nenhum reinício por falha. Eu esclareci que a linha do log é atualizada por
geração concluída, enquanto o cache recebe avaliações durante a geração.

Eu consultei as classes de exibição e de variação dos objetivos no pymoo 0.6.2
instalado e documentei `n_gen`, `n_eval`, `n_nds`, `eps` e `indicator` no
[README](../README.md). Eu distingui o número de indivíduos das máscaras únicas
e a mudança indicada por `eps` do hipervolume. Eu também registrei que
`ideal`, `nadir` e `f` seguem uma prioridade de exibição e que a tolerância
interna da tabela não substitui meu critério de parada de 15 gerações.

Eu não alterei parâmetros nem reiniciei a execução ao acrescentar essa
explicação. Eu usei essa leitura para tornar o acompanhamento compreensível
sem afirmar convergência ou melhoria percentual a partir de `eps`.

## Entrada 003 — 07/09/2026: como distingui os mecanismos e a penalização

Eu investiguei se a penalização estava sendo utilizada nos experimentos.
Eu conferi o código de pré-processamento, classificação, avaliação e otimização,
além da configuração de três bases. Eu registrei a explicação completa na
[metodologia atual](experimento_tres_datasets.md#como-aplico-os-mecanismos-da-metodologia-atual).

Eu confirmei a penalização explícita da máscara sem atributos: eu atribuo
`[1, 1]` aos objetivos e não treino o classificador. Para máscaras não vazias,
eu minimizo `1 - média dos seis F1 macro` e `k/37`. Eu esclareci que a quantidade
de atributos é um objetivo separado, sem coeficiente adicional somado ao F1.
Eu não alterei essa formulação durante a execução.

Eu distingui a limpeza de registros inválidos, a exclusão e o alinhamento dos
atributos, a normalização textual dos rótulos e o uso de `float32` da penalização
na busca. Eu também registrei que trato o desbalanceamento com pesos de classe
na árvore, sem subamostrar as bases.

Eu verifiquei que as classes ausentes na origem recebem o código `-1` no teste.
Eu reconheci que esse agrupamento afeta o F1 e não equivale a avaliar cada
categoria desconhecida separadamente. Eu não o interpreto como uma penalização
extra nem como reconhecimento aprendido de classes desconhecidas.

Eu confirmei a existência da regra para máscaras vazias, mas não medi sua
frequência: essas máscaras retornam antes da gravação no cache. Eu não deduzo
sua ausência na busca a partir da ausência no cache. Eu também não atribuo
benefícios empíricos a cada mecanismo sem experimentos comparativos.

Eu mantenho como próximo passo examinar as seis direções, os diagnósticos de
taxonomia, o baseline e a evolução do hipervolume quando os resultados estiverem
disponíveis. Eu acrescentei documentação sem modificar o código ou reiniciar
o serviço. Eu uso como referência de implementação o commit `b5ae8ed` e a
configuração `src/config_tres_datasets.yaml`.

## Entrada 004 — 21/09/2026: minha nova orientação com MLP

Eu recebi do Eduardo a orientação de passar para 100 gerações, manter seed 42,
unir as três bases no treinamento, usar uma MLP com três camadas de duas vezes
a quantidade de atributos e acrescentar o tempo de inferência por evento.
Eu também preciso rever a leitura do Pareto e apresentar resultados por classe.

Eu implementei um protocolo separado, com treino/validação/teste aproximados de
70%/15%/15%, agrupando entradas idênticas antes da divisão. Eu interpretei o
tamanho das camadas como `2k`, dependente da seleção. Eu registrei os parâmetros
adicionais como decisões de implementação, e não como escolhas expressas pelo orientador.

Eu apresento somente gráficos de Pareto 2D, conforme solicitado. Eu verifico o
sentido dos eixos e um candidato geométrico a joelho; eu não garanto uma barriga.
Eu preservo os registros da árvore e não comparo diretamente seu hipervolume
com o novo indicador de três objetivos.

Eu detalho os procedimentos e limites no [novo protocolo](experimento_mlp_conjunto.md)
e no [roteiro para orientação](roteiro_mlp_conjunto.md). Eu registro a conclusão
científica da rodada somente depois da execução real, separando-a dos testes de software.

## Entrada 005 — 23/10/2026: como passei a representar os três objetivos em 2D

**Pergunta que investiguei.** Eu me perguntei se um gráfico de Pareto em 3D
representaria melhor os três objetivos da MLP (erro `1 − F1-macro`, proporção
de atributos e tempo por evento) e se fazia sentido gerar o Pareto de erro e o
de tempo em figuras separadas.

**O que observei antes da mudança.** No gráfico erro × atributos, eu ligava só
os pontos não dominados daquela projeção e mostrava o tempo apenas na cor.
Soluções rápidas, como S2, S5 e S8, pareciam dominadas e, portanto, ruins, embora
continuem não dominadas nos três objetivos. Na figura de tempo, os dois painéis
mostravam só pontos azuis iguais, sem fronteira, sem o objetivo omitido e sem o
baseline. Assim, as três projeções não eram lidas da mesma forma.

**Alternativas que considerei.**

1. Pareto 3D estático: eu o rejeitei para PNG/PDF. A perspectiva impede ler
   valores, os rótulos se sobrepõem e uma superfície exigiria interpolar entre
   soluções, o que contraria meu critério de não suavizar nem sugerir resultados
   intermediários medidos. Com o tempo num eixo, eu também daria a ele o mesmo
   peso visual que ao erro, embora sua amplitude seja pequena (≈0,65–1,6 µs/evento).
2. Pareto 3D interativo no `index.html`: eu o considerei útil para explorar,
   mas não para a dissertação impressa. Eu não o adotei nesta entrada.
3. Matriz única com as três projeções: eu a rejeitei porque os painéis ficariam
   pequenos para 22 rótulos e para o diagnóstico de joelho.
4. Coordenadas paralelas: eu constatei que já as gero em
   `figuras_extras/g1_coordenadas_paralelas`, com os três objetivos e mais seis
   métricas; eu não criei uma versão reduzida a três eixos.

**Decisão que tomei.** Eu mantive somente gráficos 2D e as duas figuras
separadas: a figura 01 (erro × atributos) continua como principal, porque é o
trade-off central e é nela que calculo o candidato a joelho. Eu passei a usar a
mesma codificação nas três projeções:

- a cor mostra o objetivo que ficou fora dos eixos, com uma única matiz fixa por
  objetivo: azul para tempo, verde para atributos e roxo para erro. Mais escuro
  é sempre pior, e a barra de cores diz “Cor = <objetivo>, mais escuro = pior”;
- círculos estão na fronteira daquela projeção, ligados por segmentos;
- losangos ficam fora da fronteira projetada, mas não são dominados nos três
  objetivos. Eles vencem, no objetivo da cor, as soluções que os dominam na
  projeção;
- um “x” cinza marcaria uma solução dominada nos três objetivos, se houvesse;
- o baseline aparece como X cinza nos três painéis;
- a legenda de cada painel explica as cores dos pontos: dois quadrados mostram
  o tom claro e o escuro, com o nome do objetivo e o valor de cada extremo
  (por exemplo, “Cor clara: tempo = 0.65 µs/evento (melhor)”). Eu acrescentei
  isso porque só a barra de cores não deixava claro, à primeira leitura, o que
  a cor dos pontos representava. Na figura 02, eu pus a legenda abaixo de cada
  painel para não cobrir pontos;
- cada painel tem um título no formato “Y × X — cor: objetivo”, por exemplo
  “Erro × atributos — cor: tempo”. Eu troquei o título genérico da figura 01
  porque ele não dizia o que estava em cada eixo, e isso levou a uma leitura
  errada (atributos × tempo em vez de atributos × erro).

Eu troquei o `viridis` por matizes únicas porque cada barra de cores agora
representa um objetivo diferente; com o mesmo mapa, a mesma cor significaria
coisas diferentes em cada painel.

**Justificativa e evidências.** Na geração 72/100 (relatório PARCIAL, seed 42,
somente validação), as 22 soluções salvas são não dominadas nos três objetivos.
Nas projeções, 15 estão na fronteira erro × atributos, 11 na fronteira
erro × tempo e só 3 (S1, S2 e S5) na fronteira atributos × tempo. S11 e S18
não estão em nenhuma das três fronteiras projetadas e continuam não dominadas:
elas equilibram os três objetivos. Esse caso mostra que nenhuma projeção 2D,
sozinha ou em conjunto, substitui a dominância nos três objetivos, e justifica
marcar a dominância tridimensional explicitamente em todos os painéis.

**Configuração, experimento e código.** `src/config_mlp_conjunto.yaml`,
`Resultados/mlp_conjunto_v1/`. Eu alterei `src/relatorio_mlp.py`: criei
`nao_dominados` e `painel_pareto` e reescrevi as figuras 01 e 02 sobre essa
função. Acrescentei `test_dominancia_em_tres_objetivos` em
`tests/test_mlp_conjunto.py`. A mudança parte do commit `a67b962` e ainda não
estava commitada quando a registrei. Ela altera somente a apresentação: não
muda objetivos, busca, seleção ou medições.

**Limitações que reconheci.** Os números acima são parciais e mudarão até a
geração 100. Soluções com o mesmo número de atributos têm a mesma arquitetura
(três camadas de `2k` neurônios), mas tempos bem diferentes: com seis atributos,
S9 tem 1,42 µs/evento e S10, 0,83 µs/evento. Eu atribuo essa diferença
principalmente às condições da medição, e não ao modelo, e por isso não
interpreto diferenças pequenas de tempo entre soluções de tamanho parecido. A fronteira projetada depende de empates: com atributos e erro
iguais, eu mantenho a primeira solução pela ordem. A distinção entre círculo e
losango é geométrica e não indica qual solução é melhor. A execução em andamento
importou o módulo antigo ao iniciar; até ela terminar ou ser reiniciada, a pasta
`figuras/` continua recebendo a codificação anterior, e eu preciso regenerar o
relatório depois.

**Próximo passo.** Regenerar o relatório ao fim das 100 gerações, conferir de
novo quantas soluções ficam fora de todas as fronteiras projetadas e decidir com
o orientador se vale incluir um 3D interativo apenas como material de apoio.

**Arquivos que preservo como evidência.** `src/relatorio_mlp.py` e a cópia
das figuras da geração 72, reconstruída de `geracoes/072.json`, em `Resultados/revisao_pareto_tres_objetivos/`
(figuras 01 e 02 em PNG/PDF, com LEIA-ME). Eu salvei essa cópia à parte
porque a execução em andamento sobrescreve `mlp_conjunto_v1/figuras/`.

**Discussão com os orientadores.** Ainda não discuti esta mudança com eles.

## Entrada 006 — 23/10/2026: o que os gráficos mostram na geração 73 e o problema de peso

**Pergunta que investiguei.** Eu precisei explicar aos orientadores, de forma
rápida, o que cada gráfico mostra sobre os três objetivos da dissertação e o
que o desempenho por base revela sobre a detecção do tráfego benigno.

**Decisão que tomei.** Eu congelei a geração 73/100 (PARCIAL, seed 42,
somente validação) e gerei com o mesmo estado as figuras 01, 02, g1 e g3 e a
tabela `metricas_solucoes.csv` em `Resultados/mlp_conjunto_v1/orientadores_g073/`.
Eu reconstruí o estado com as soluções de `geracoes/073.json` e o histórico de
`progresso.json` até essa geração. Eu escrevi cinco mensagens curtas em
[explicacoes_rapidas_orientadores.md](explicacoes_rapidas_orientadores.md),
no formato do WhatsApp.

**Resultado que observei (geração 73).**

- As 22 soluções são não dominadas nos três objetivos. Nas projeções, 16 estão
  na fronteira erro × atributos, 12 na erro × tempo e 3 na tempo × atributos.
  S10 e S18 não estão em nenhuma fronteira 2D.
- O erro cai rápido até cerca de oito atributos (F1-macro de 0,102 com 2
  atributos para 0,458 com 8) e depois a curva achata: de 17 para 21 atributos,
  o F1 vai de 0,544 para 0,551. O candidato geométrico a joelho é S11, com 7
  atributos.
- Cinco soluções dominam o baseline (37 atributos, F1 0,516, 1,63 µs/evento):
  S17, S19, S20, S21 e S22. A de maior F1, S22, tem F1 0,551 com 21 atributos
  (−43%) e 1,32 µs/evento (−19%). A de compromisso, S12, tem 8 atributos (−78%)
  e 0,84 µs/evento (−48%), com perda de 0,058 de F1.
- Por base, S22 supera o baseline em UNSW (0,43 vs 0,39) e CIC (0,72 vs 0,65)
  e fica próxima em ToN (0,56 vs 0,58).
- O hipervolume está perto de 0,50 desde a geração 40 (0,4979 na 40; 0,4997 na
  73; máximo de 0,5014 na 65).

**O problema de peso que identifiquei.** No g3, o TPR (ataque classificado como
algum ataque) fica entre 0,97 e 1,00 em todas as bases e soluções, mas o TNR
(benigno reconhecido como benigno) é baixo: de 0,04 a 0,46 na validação
conjunta e de 0,005 a 0,32 em ToN. Na validação conjunta, cerca de metade dos
alertas é falso alarme: 52% para S22 e 53% para o baseline.

Minha hipótese, ainda não testada, é o peso por classe no treino
(`pesos_balanceados: true`, `pesos = n / (31 × contagem)` em
`Modulos/modelo_mlp.py`). O benigno é 63,5% dos 24.500.089 exemplos de
treino, mas recebe 1/31 (3,2%) do peso total. Cada exemplo benigno pesa 0,051,
enquanto um exemplo de `worms`, a classe mais rara (130 exemplos), pesa cerca de
6.079. Errar benigno como ataque custa pouco para a rede. O F1-macro também
atribui ao benigno 1/31 do objetivo, embora os falsos alarmes reduzam
indiretamente a precisão das classes de ataque. Como o baseline com 37
atributos tem o mesmo comportamento, eu atribuo o problema ao protocolo de
treino e não à seleção de atributos. A proporção de benigno no treino varia por
base: 96,2% em UNSW, 26,1% em ToN e 88,7% em CIC.

**Alternativas que considerei, sem adotar.** Pesos suavizados (por exemplo,
raiz quadrada da razão), um peso maior para o benigno, ou a inclusão da taxa
de falso alarme como objetivo ou restrição. Qualquer uma delas exige um novo
experimento, com nova pasta, sem misturar com `mlp_conjunto_v1`.

**Limitações que reconheci.** Os resultados são de validação, com uma seed,
numa geração intermediária. O TPR não exige acertar o tipo do ataque. A
relação entre os pesos e o TNR baixo é uma hipótese compatível com os dados,
não uma causa demonstrada. O script dos gráficos complementares
(`src/graficos_mlp_extras.py`) ainda não estava versionado quando gerei estas
figuras.

**Próximo passo.** Enviar as mensagens aos orientadores, discutir se testamos
outro esquema de pesos num novo experimento e repetir esta análise na geração 100.

**Arquivos que preservo como evidência.**
`Resultados/mlp_conjunto_v1/orientadores_g073/` (figuras 01, 02, g1 e g3 em
PNG/PDF e `metricas_solucoes.csv`), `geracoes/073.json`,
`preparacao_resumo.json` (contagens por classe) e
`docs/explicacoes_rapidas_orientadores.md`.

**Ajuste no g3.** Os painéis da direita não mostravam os valores do eixo Y,
porque compartilham a escala com os da esquerda, e isso gerou dúvida na
leitura. Eu passei a escrever o nome da métrica no eixo Y de cada painel, como
“TPR (0–1, maior é melhor)”, e a repetir os valores nos quatro painéis. Também
registrei que, no painel de F1-macro, a barra “Conjunto” é o F1-macro geral com
as 31 classes, o mesmo do objetivo, e não a média das três bases.

**Discussão com os orientadores.** Mensagens preparadas em 23/10/2026; ainda
sem retorno registrado.

## Entrada 007 — 23/10/2026: o que as curvas de treino revelam sobre as seeds

**Pergunta que investiguei.** Eu quis entender o gráfico de evolução por época
(g6) e sua relação com a seed única do experimento.

**O que o gráfico mostra.** Para cada solução escolhida e o baseline, o painel
esquerdo traz o F1-macro de validação após cada época (uma passada pelos
24.500.089 registros de treino), e o direito, a loss de treino (entropia
cruzada com pesos de classe). O treino para após 5 épocas sem melhora maior que
0,0001 no F1 de validação (máximo de 30) e mantém o modelo da melhor época.
Na geração 73: S22 teve a melhor época na 11 e parou na 16 (cerca de 40 min);
S12, 11 e 16 (24 min); S1, 12 e 17 (20 min); S4, 6 e 11 (12 min); baseline,
6 e 11 (33 min).

**Resultado que observei.**

- O F1 de validação oscila de 0,07 a 0,11 entre épocas consecutivas. S22 foi de
  0,437 na época 10 para 0,551 na 11 e voltou a 0,48 na 16; S4 caiu de 0,233
  para 0,159 de uma época para a seguinte.
- O F1 que atribuo a cada solução é o pico escolhido na mesma validação que
  define o objetivo do NSGA-II; portanto, tende a ser otimista.
- Na S22, a loss continua caindo após a época 11 enquanto o F1 cai, o que
  justifica parar pelo F1 e não pela loss.
- A loss é irregular, com picos nas épocas 7 e 10. Uma hipótese, não testada, é
  a instabilidade causada pelos pesos de classe extremos (Entrada 006).
- S1, com 2 atributos, mantém loss perto de 2 e F1 perto de 0,10: não aprende o
  suficiente.

**Relação com as seeds.** A seed 42 controla quatro coisas no código: a divisão
dos dados (`Modulos/dados_mlp.py`), os pesos iniciais da MLP e a ordem dos
dados por época (`Modulos/modelo_mlp.py`) e o NSGA-II (`Modulos/busca_mlp.py`).
Cada curva é uma única realização. Pela oscilação entre épocas, eu espero que a
variação entre seeds tenha ordem parecida, maior que a diferença entre S22 e o
baseline (0,035) e muito maior que a diferença entre S20, S21 e S22 (menos de
0,01). Com uma seed, eu não afirmo que essas diferenças de F1 sejam reais.

**Proposta que ainda não adotei.** Retreinar as quatro soluções escolhidas e o
baseline com cinco seeds de modelo, mantendo a divisão dos dados, sem repetir a
busca: cerca de 20 treinos e 10 horas. Isso exige separar a seed da divisão da
seed do modelo, num experimento novo. Eu detalhei o desenho em
[proposta_estudo_seeds.md](proposta_estudo_seeds.md) e acrescentei a mensagem 6
em [explicacoes_rapidas_orientadores.md](explicacoes_rapidas_orientadores.md).

**Limitações que reconheci.** A estimativa da variação entre seeds é uma
inferência a partir da oscilação entre épocas, não uma medição. O estudo
proposto não mede a variação da busca nem da divisão dos dados.

**Arquivos que preservo como evidência.**
`Resultados/mlp_conjunto_v1/orientadores_g073/g6_curvas_treino.png`,
`curvas_treino.csv` e `estado_g073.json` na mesma pasta. Eu salvei esse estado
porque `geracoes/` e `progresso.json` não são versionados; com ele, as figuras
da geração 73 podem ser refeitas. Fiz o mesmo para a geração 72 em
`Resultados/revisao_pareto_tres_objetivos/estado_g072.json`.

**Discussão com os orientadores.** Proposta preparada em 23/10/2026; ainda sem
decisão.

## Entrada 008 — 23/10/2026: como passei a organizar os experimentos

**Pergunta.** Eu precisava achar rapidamente os resultados, figuras e textos de
cada etapa e mostrar a ordem da pesquisa a quem receber o projeto.

**Decisão.** Eu numerei os experimentos em ordem cronológica (E0 a E3) e
descrevi cada um pelas quatro dimensões que mudaram: classificador, protocolo,
objetivos e bases. Eu não usei essas dimensões como hierarquia de pastas,
porque elas não variaram uma de cada vez: de E1 para E2 mudou só o número de
bases, e de E2 para E3 mudaram classificador, protocolo e objetivos juntos.
Uma hierarquia teria muitos níveis com uma única pasta e não acomodaria bem os
experimentos propostos (seeds, árvore no protocolo conjunto, generalização
externa da MLP).

**Fase A (feita).** Criei o [mapa da pesquisa](../MAPA_DA_PESQUISA.md), com a
linha do tempo, o que mudou em cada passagem, os experimentos propostos e onde
está cada tipo de arquivo, e uma ficha por experimento nas pastas atuais:
`Resultados/EXPERIMENTO_E1.md` (que também registra o teste E0),
`Resultados/tres_datasets_v1/EXPERIMENTO_E2.md` e
`Resultados/mlp_conjunto_v1/EXPERIMENTO_E3.md`. Dei às fichas um nome diferente
de `LEIA-ME.md` porque os geradores de relatório sobrescrevem os `LEIA-ME.md`
das pastas de figuras. Nenhum arquivo foi movido.

**Fase B (pendente).** Mover cada experimento para
`experimentos/E<n>_<classificador>_<protocolo>_<bases>_<objetivos>/`, com
`git mv`, atualizando configurações, serviços, `.gitignore` e links. Eu só vou
mover o E3 depois que a busca terminar, porque a execução grava em
`Resultados/mlp_conjunto_v1` e a identidade experimental pode recusar a
retomada com caminhos novos.

**O que descobri ao mapear.** A revisão dos eixos em
`Resultados/revisao_pareto_anterior/` usa os resultados do E2, e não do E1.
Antes do E0, entre maio e agosto de 2026, houve uma fase de desenvolvimento do
pipeline cujos resultados não foram preservados no projeto.

## Entrada 009 — 30/11/2026: por que as métricas parecem estranhas e o que proponho medir

**Data do evento.** Apresentei o seminário em 26/11/2026. Fiz esta revisão em
30/11/2026.

**Pergunta que investiguei.** Por que o F1-macro está baixo, por que a acurácia
às vezes parece alta, e se o desbalanceamento de classes explica as duas
coisas. Eu também queria saber se Focal Loss, Weighted Cross-Entropy ou SMOTE
resolveriam, e para onde vão os falsos alarmes do tráfego benigno no E3.

**Proposta que ainda não adotei.** Eu não mudei nenhum experimento. Recalculei
métricas adicionais a partir das matrizes de confusão já gravadas e escrevi
três scripts de diagnóstico. O relato completo, com as tabelas, está em
[diagnostico_metricas_e_desbalanceamento.md](diagnostico_metricas_e_desbalanceamento.md).
Proponho, sem ter executado, medir os rótulos em conflito entre registros
idênticos e testar uma regra de decisão sem retreino.

**Como o desbalanceamento é tratado hoje.** A árvore do E1 e do E2 usa
`class_weight="balanced"`. A MLP do E3 usa peso por exemplo igual a
`n / (31 × contagem)`, que é a Weighted Cross-Entropy com peso inverso à
frequência. Não há reamostragem nem Focal Loss. Ou seja, a alternativa
"Weighted Cross-Entropy" já é a que está em uso.

**Resultado que observei.** O que eu chamava de desbalanceamento são três
problemas diferentes.

1. *Rótulos diferentes entre os datasets (E1 e E2, cross-dataset).* Só
   `benign` existe nos três datasets. O F1-macro cross é a soma dos F1 das
   classes em comum dividida pelo número de rótulos que aparecem, que vai de
   10 a 14 no baseline e na S2. Mesmo com F1 igual a 1 em todas as classes em
   comum, a média dos limites seria 0,152 no baseline e 0,156 na S2. O valor
   baixo (0,035 e 0,058) vem em boa parte de a métrica cobrar classes que o
   modelo nunca viu. Isso não se resolve com pesos, perda ou reamostragem.
2. *Compensação em excesso (E3).* No teste, o baseline detecta 0,991 dos
   ataques como algum ataque, mas só reconhece 0,449 do benigno; a precisão de
   ataque é 0,413. Dos 3.747.858 registros benignos do teste, 2.063.566 viram
   alarme: 1.237.352 (60,0 %) como `infilteration` e 551.900 (26,7 %) como
   `scanning`. Sem esses dois desvios o recall do benigno seria 0,927. Por
   dataset, o recall do benigno é 0,777 no UNSW, 0,120 no ToN e 0,507 no CIC.
   A S22 repete o padrão (0,990; 0,463; 0,418).
3. *Divisão por grupos sem estratificação (E3).* O grupo de registros
   idênticos vai inteiro para uma partição. `ftp-bruteforce` ficou com 12.086
   registros no treino, 1 na validação e 13.846 no teste; `bot`, com 6.762,
   132.631 e 3.704; o benigno do ToN, com 2.616.128, 244.509 e 740.557
   (72,6 %, 6,8 % e 20,6 %, contra os 70/15/15 planejados).

**O que eu não tinha visto antes.**

- *No E2, a S2 ganha F1-macro cross e detecta menos ataques.* Na leitura
  binária, a S2 tem recall de ataque médio de 0,205 contra 0,698 do baseline,
  e fica abaixo dele nas seis direções. O recall do benigno sobe de 0,281 para
  0,609, também nas seis. O ganho de F1-macro cross (de 0,035 para 0,058) vem
  de acertar mais a classe `benign`, que é quase a única em comum. O mesmo
  ocorre com a S1 do E1 (0,234 contra 0,564). Um classificador que respondesse
  sempre "benigno" teria F1-macro binário médio de 0,391 nas seis direções do
  E2; o baseline tem 0,356, a S2 tem 0,396 e a S4 tem 0,422.
- *Validação e teste do E3 não mostram o mesmo falso alarme.* Na validação, o
  benigno do ToN vai para `scanning` em 12,3 % dos casos; no teste, em 74,1 %.
  Na validação conjunta do baseline, `infilteration` responde por 78,7 % dos
  falsos alarmes e `scanning` não está entre os quatro maiores destinos.
- *A acurácia engana nos dois sentidos.* Na validação intra-dataset do E2, o
  UNSW tem acurácia 0,976 com F1-macro 0,473, porque 96,2 % do dataset é
  benigno. O CIC tem acurácia 0,472 com F1-macro 0,620, porque o benigno, que é
  88,0 % do dataset, tem recall de 0,404. No teste do E3, responder sempre
  "benigno" daria acurácia 0,719, acima da acurácia binária do baseline (0,601).
- *Agrupar em categorias-pai baixa o F1-macro do E3.* Com as 20 categorias-pai
  de Sarhan, Layeghy e Portmann, os mesmos modelos têm F1-macro de 0,451
  (baseline), 0,455 (S22) e 0,363 (S10), contra 0,532, 0,533 e 0,463 com 31
  classes. Várias classes fáceis do CIC viram uma só.

**Alternativas que considerei.**

- *Weighted Cross-Entropy:* já em uso. O que falta é calibrar o peso (sem
  pesos, raiz do inverso, número efetivo de amostras, atual).
- *Focal Loss:* o `MLPClassifier` do scikit-learn não aceita perda própria;
  exigiria migrar a MLP para PyTorch. Fica para depois da calibração dos pesos.
- *SMOTE (imbalanced-learn):* não adoto como primeira opção. O modelo já
  favorece as classes raras; igualar as classes exigiria centenas de milhões
  de registros sintéticos; atributos que são códigos ou contagens não se
  interpolam bem (o `SMOTENC` exige declarar os categóricos); `worms` tem 130
  exemplos; e o SMOTE não mexe na diferença de rótulos entre datasets.
- *Nível de rótulo:* 31 classes para o desempenho no treino conjunto; binário
  como nível principal da generalização cross-dataset, por ser o único comum
  a todos os datasets; categorias-pai como leitura complementar. Eu escolho o
  nível pela validade da comparação, não pelo tamanho do número.

**Justificativa e evidências que consultei.** Matrizes de confusão de
`Resultados/metricas/pareto_20260907_000921_decision_tree/` (E1),
`Resultados/tres_datasets_v1/metricas/` (E2) e
`Resultados/mlp_conjunto_v1/teste/` (E3); contagens de
`Resultados/mlp_conjunto_v1/preparacao_resumo.json`; históricos de HV
(hipervolume) dos três experimentos. A hipótese dos pesos já estava na
Entrada 006; aqui eu acrescento para quais classes o benigno é desviado e a
diferença entre validação e teste.

**Configuração, experimento e commit que utilizei.** Nenhum treino. Scripts
novos, no branch `diagnostico-metricas-2026-11-30`, a partir do commit
`c82d273`:

- `src/diagnostico_metricas.py`: executado; gera as tabelas e as figuras de
  `Resultados/diagnosticos/2026-11-30_metricas/`.
- `src/diagnostico_conflitos_rotulos.py`: conta os grupos de registros
  idênticos com mais de um rótulo e quanto do benigno é idêntico a cada classe
  de ataque. Testado só com dados sintéticos.
- `src/limiar_por_classe.py`: aplica limiar por classe e correção de prior aos
  modelos salvos, com escolha na validação gravada antes do teste. Testado só
  com dados sintéticos.
- `tests/test_diagnosticos_metricas.py`: 16 testes; a suíte tem 95 testes.

**Limitações que reconheci.** Uma seed. A relação entre os pesos e o falso
alarme continua sendo hipótese. A leitura binária do cross-dataset vem de
modelos treinados com todas as classes, não de classificadores binários. Os
dois scripts que dependem dos dados preparados e dos modelos do E3 ainda não
têm resultado real. A ideia da regra de decisão surgiu depois de eu ter visto
a matriz de confusão do teste; é análise exploratória. Limiar e correção de
prior mudam o ponto de operação, não o dataset nem o modelo. Eu não encontrei
fonte que descreva a classe `infilteration` como problemática e não afirmo isso.

**Correção de interpretação.** No seminário eu apresentei o ganho de F1-macro
cross da S2 como melhora de generalização. A frase correta é: a S2 melhora o
F1-macro cross porque reconhece mais tráfego benigno, e detecta menos ataques
que o baseline nas seis direções.

**Próximo passo.** Executar `diagnostico_conflitos_rotulos.py` e
`limiar_por_classe.py` na máquina onde estão os dados e os modelos; levar aos
orientadores a escolha do nível de rótulo e a ordem das etapas (estratificar a
divisão, calibrar os pesos, refazer a busca com objetivo cross-dataset em nível
comum). Qualquer novo treino vai para uma pasta nova, sem misturar com
`mlp_conjunto_v1`.

**Acréscimo no mesmo dia: erro por classe e classe por direção.** Eu
acrescentei duas figuras ao `diagnostico_metricas.py`.

- *Erro por classe no E3 (figura 08).* O objetivo da busca, 1 − F1-macro, é a
  média do erro de cada classe (1 − F1). Quem calcula esse número é o meu
  código de avaliação, na validação; o NSGA-II só o recebe. No baseline, a
  média é 0,484 na validação e 0,468 no teste. Separando os dois tipos de
  erro no teste, a média de 1 − recall é 0,272 e a de 1 − precisão é 0,492; o
  erro de precisão é maior que o de recall em 30 das 31 classes, e a exceção é
  `benign`. Baseline e S22 têm o mesmo erro médio no teste (0,468 e 0,467) com
  perfis diferentes: a S22 erra menos em `ddos attack-loic-udp` (0,034 contra
  0,294) e mais em `bot` (0,125 contra 0,004). O erro de `scanning` no baseline
  é 0,363 na validação e 0,920 no teste.
- *Classe por direção no E2 (figura 09).* Somando as seis direções, o destino
  tem 70 classes: 10 em comum com a origem e 60 que o modelo nunca viu. Das 10
  em comum, 6 são `benign`. `backdoor` tem F1 0,000 nas duas direções entre
  UNSW e ToN, no baseline e na S2. `benign` responde por 95,6 % da soma dos F1
  das classes em comum no baseline e por 98,7 % na S2. O F1-macro cross é, na
  prática, o F1 de `benign` dividido pelo número de rótulos.

Eu também passei a registrar a acurácia balanceada, que é a média dos recalls
das classes. Ela não pune alarme falso; por isso fica em 0,728 no teste do
baseline, acima do F1-macro de 0,532.

**Arquivos que preservo como evidência.**
`Resultados/diagnosticos/2026-11-30_metricas/` (onze figuras em PNG e PDF,
onze CSV e `resumo.json`) e
`docs/diagnostico_metricas_e_desbalanceamento.md`.

**Discussão com os orientadores.** Ainda não registrada.

## Entrada 010 — 30/11/2026: proposta de redesenho dos experimentos (E4 a E6)

**Data do evento.** 30/11/2026, depois do diagnóstico da Entrada 009.

**Pergunta que investiguei.** Como seguir depois do diagnóstico das métricas:
o que fazer com E1, E2 e E3 e quais experimentos novos respondem aos três
critérios da dissertação (desempenho preditivo, generalização cross-dataset e
custo computacional).

**Proposta que ainda não adotei.** Eu mantenho E1, E2 e E3 como estudo
preliminar, com os identificadores que já têm, e proponho os experimentos
abaixo. Nenhum foi executado. A proposta depende da conversa com os
orientadores.

| Experimento | Classificador e treino | Rótulo principal | Critérios que cobre |
|---|---|---|---|
| E4 | Árvore de decisão, treino conjunto nos três datasets, nas mesmas partições do E3 | 31 classes, com leitura binária ao lado | desempenho e custo |
| E5 | Treino em dois datasets e teste no terceiro, nas três combinações | binário (benigno contra ataque) | generalização |
| E6 (candidato) | Busca com NSGA-III | a definir | a definir |

**Numeração.** No seminário eu chamava de E4 a busca com NSGA-III e quatro
funções objetivo. Esse experimento passa a ser o E6, como candidato. A partir
desta entrada, E4 é a árvore com treino conjunto e E5 é o experimento de
generalização.

**Por que não há um experimento novo com a MLP.** A MLP com treino conjunto
já existe: é o E3. Para comparar árvore e MLP, as duas precisam das mesmas
partições. Por isso o E4 usa as partições do E3, que já estão preparadas em
`Resultados/mlp_conjunto_v1/dados`.

**O que E1, E2 e E3 mostraram, e que eu levo como estudo preliminar.**

- *E1 e E2 (árvore, cross-dataset).* A busca funciona e reduz atributos. Não
  se sustenta dizer que a seleção melhorou a generalização: a S2 do E2 sobe o
  F1-macro cross de 0,035 para 0,058 detectando menos ataques (recall de
  ataque de 0,205 contra 0,698 do baseline).
- *E3 (MLP, treino conjunto).* A S22 iguala o baseline com 21 dos 37 atributos
  (0,533 contra 0,532). Os dois reconhecem só cerca de metade do tráfego
  benigno (0,463 e 0,449).
- *A busca do E1 e do E2 foi curta.* População de 24, 15 gerações e seed 42.
  O HV (hipervolume) ainda subia no fim: de 0,167 para 0,170 no E1 e de 0,142
  para 0,146 no E2. Isso é limitação da busca, e não a causa do problema das
  métricas; a árvore é treinada por inteiro em cada avaliação.

**Protocolo que proponho.**

1. *E4:* as mesmas partições do E3 (treino, validação e teste), para que a
   diferença entre árvore e MLP venha do classificador e não dos dados.
2. *E5:* a busca só olha os dois datasets de treino. O terceiro entra uma
   vez, no fim.
3. A seed varia a busca e a inicialização do classificador, não as partições.
4. Teste usado uma única vez, depois de as escolhas estarem gravadas.
5. F1-macro sempre acompanhado de recall de ataque, recall do benigno,
   precisão de ataque e da referência trivial (responder sempre "benigno").

**Nível de rótulo e balanceamento, na ordem em que pretendo tratar.**

1. *Binário* como nível principal da generalização (E5), por ser o único
   comum às seis direções. Ele vale no cross-dataset e no intra-dataset. Não
   melhora o resultado; torna a comparação válida.
2. *Pesos calibrados* (sem pesos, intermediário, atual), porque o problema de
   hoje é excesso de peso nas classes raras.
3. *SMOTE* como mais uma alternativa nessa comparação, só no treino e só para
   classes que existem naquele treino.

**Alternativas que considerei.**

- *Substituir E1 e E2 pela árvore com treino conjunto e renumerar os
  experimentos já feitos.* Descartei. Treino conjunto não mede generalização,
  porque o teste tem registros dos mesmos datasets do treino; e renumerar o
  que já foi feito quebraria a correspondência com as pastas, com este diário
  e com o seminário.
- *Fazer o E4 em uma divisão 70/15/15 estratificada.* Corrigiria as partições
  desiguais do E3, mas exigiria refazer a MLP para a comparação valer. Pelo
  prazo, prefiro as partições do E3 e declaro a limitação.
- *Usar SMOTE para inserir em um dataset as classes que só existem em outro.*
  Descartei. O SMOTE interpola entre registros reais da mesma classe e não
  cria classe ausente. Copiar registros do dataset de destino para o treino
  seria vazamento e deixaria de ser cross-dataset.
- *Quatro seeds.* Com quatro pares, o menor valor-p possível no teste de
  Wilcoxon pareado é 0,125. Com seis seeds ele chega a 0,031. Com quatro eu
  só posso mostrar média e variação.
- *Voltar à pergunta de qual classificador acerta mais.* Passa a ser possível
  com o E4 e o E3, porque árvore e MLP usam as mesmas partições e a mesma
  métrica. Hoje não é, porque os protocolos são diferentes.

**Justificativa e evidências que consultei.** Entrada 009 e
[diagnostico_metricas_e_desbalanceamento.md](diagnostico_metricas_e_desbalanceamento.md);
`src/config.yaml` e `src/config_tres_datasets.yaml` (população, gerações e
seed do E1 e do E2); históricos de HV dos dois experimentos.

**Limitações que reconheci.** O E4 herda as partições desiguais do E3 (por
exemplo, `ftp-bruteforce` com 1 registro na validação); a limitação vale
igualmente para a árvore e para a MLP. Eu não medi quanto custa treinar a
árvore no conjunto de 24.500.089 registros; antes de fixar 100 gerações e
seis seeds, preciso cronometrar uma avaliação. O E3 tem uma seed; se o E4
tiver várias, a comparação com a MLP continua limitada pela seed única dela.
A defesa está prevista para 11/02/2027. Minha ordem de prioridade é E5,
depois E4: o E5 sustenta o critério de generalização.

**Decisões que vou pedir aos orientadores.**

1. Binário como nível principal da generalização.
2. E1, E2 e E3 como estudo preliminar, com E4 e E5 como experimentos
   principais.
3. Prioridade entre E4 e E5 e número de seeds, dado o prazo.
4. Onde entra o NSGA-III (E6): como variação da busca dentro de E4 e E5, com
   o NSGA-II de controle, ou como experimento separado.

**Próximo passo.** Enviar o resumo aos orientadores e marcar a conversa.
Enquanto isso, executar os dois scripts de diagnóstico da Entrada 009, que
não treinam nada.

**Discussão com os orientadores.** Em 01/12/2026 recebi a orientação de usar
random undersampling, com uma seed; está na Entrada 011. Os demais pontos
desta proposta continuam sem resposta registrada.

## Entrada 011 — 01/12/2026: orientação de usar random undersampling, com uma seed

**Data do evento.** 01/12/2026, conversa com os orientadores.

**Orientação que recebi.**

1. Usar random undersampling para tratar o desbalanceamento.
2. Fazer com uma seed, para ficar reproduzível.

Nesta entrada eu registro só esses dois pontos. Os demais pontos da proposta
da Entrada 010 continuam sem resposta registrada.

**Prazo.** Preciso mostrar um resultado até sexta-feira, 04/12/2026, às 09:20.
O objetivo é tratar o balanceamento das classes entre os datasets e gerar os
gráficos de novo.

**Pergunta que investiguei.** Dá para atender à orientação sem treinar de
novo? Não. O random undersampling muda o conjunto de treino, então o modelo
precisa ser treinado nele. O que dá é manter o treino barato: só a árvore,
nas máscaras que o E2 já escolheu, sem refazer a busca.

**Decisão que tomei.**

- *Entrega principal:* refazer o cross-dataset do E2 em binário (benigno
  contra ataque), com random undersampling no treino, nas cinco máscaras do
  E2 (baseline e S1 a S4) e nas seis direções.
- *Complemento:* a regra de decisão sem retreino nos modelos do E3
  (`src/limiar_por_classe.py`, Entrada 009).
- *Seed 42* para o sorteio do undersampling e para a árvore, como em E1, E2 e
  E3.
- *Proporção de 1 para 1:* a classe maior do treino é reduzida até igualar a
  menor.

**Protocolo.**

1. O undersampling atinge só o treino. O teste é o dataset de destino
   inteiro, com a distribuição natural.
2. Um sorteio por dataset de treino, sem reposição, igual para todas as
   máscaras. Eu gravo as contagens antes e depois e o SHA-256 dos índices
   sorteados.
3. A classe reduzida é a maior de cada dataset. No UNSW e no CIC é o benigno;
   no ToN é o ataque.
4. Com undersampling eu não uso pesos de classe, para não compensar duas
   vezes.
5. Árvore de profundidade 8, como no E2, treinada em três condições para a
   comparação: pesos balanceados sem amostragem, sem pesos e sem amostragem,
   e undersampling de 1 para 1.
6. A leitura binária do E2 já gravado entra nos gráficos como referência.
7. Saídas em pasta nova (`Resultados/diagnosticos/cross_binario_undersampling`);
   as pastas do E2 não são alteradas.
8. O recall de ataque é separado em duas partes, por direção e por condição:
   ataques de classes que existiam no dataset de treino e ataques de classes
   que o modelo nunca viu. A classe conta como conhecida pelo nome exato; como
   leitura complementar, também pela categoria-pai.

**O que os resultados já gravados do E2 mostram sobre ataques nunca vistos.**
Eu fiz essa separação nas matrizes de confusão do E2, antes de qualquer
treino novo. Quase todos os ataques do destino são de classes que o modelo
não conhecia: em quatro das seis direções, todos; de UNSW para ToN, 8.863.938
de 9.534.556 (93,0 %); de ToN para UNSW, 70.074 de 75.079 (93,3 %). O baseline
sinaliza como ataque 0,692 dos ataques de classes nunca vistas (média das
seis direções) e 0,824 dos de classes conhecidas (duas direções, entre UNSW
e ToN), com recall do benigno de 0,281. A S2 sinaliza 0,209 dos nunca vistos
e 0,124 dos conhecidos, com recall do benigno de 0,609. Esses são os valores
de partida para medir se o undersampling sobe o recall dos nunca vistos e
quanto de recall do benigno isso custa.

**Ordem do balanceamento, atualizada.** Binário como nível principal da
generalização; random undersampling com seed fixa como primeira técnica;
pesos atuais e "sem pesos" como referências; SMOTE como alternativa posterior.

**Alternativas que considerei.**

- *Só a regra de decisão sem retreino.* Muda o ponto de operação, mas não é
  undersampling. Fica como complemento.
- *Refazer a busca do NSGA-II ou retreinar a MLP com undersampling.* Não cabe
  no prazo.
- *Várias seeds.* Fica para depois; a orientação foi usar uma.
- *Proporção intermediária.* Fica como segunda rodada, se a de 1 para 1
  derrubar o recall do benigno.

**Configuração, experimento e commit que utilizei.** Script novo
`src/cross_binario_undersampling.py`, com 9 testes em
`tests/test_cross_binario_undersampling.py`; a suíte tem 104 testes. O script
foi testado com dados sintéticos e com Parquets sintéticos no formato NF-v2.
Ele ainda não foi executado nos dados reais.

```bash
# ensaio rápido, para conferir que roda e medir o tempo
python src/cross_binario_undersampling.py --linhas 500000 --condicoes "undersampling 1:1"

# entrega principal: três condições, cinco máscaras, seis direções
python src/cross_binario_undersampling.py

# opcional: também a validação cruzada dentro de cada dataset
python src/cross_binario_undersampling.py --intra

# complemento, sem treino (Entrada 009)
python src/limiar_por_classe.py --solucoes Baseline S22 S10
```

**Limitações que reconheci.** As máscaras foram escolhidas pela busca com o
objetivo antigo, que premiava reconhecer benigno; aqui eu meço o efeito do
rótulo binário e do undersampling nessas máscaras, não uma busca nova. Por
isso não há HV (hipervolume) novo. É uma seed. A árvore passa a ser treinada
em binário, e não com todas as classes, como no E2; por isso eu incluo as
condições com e sem pesos, para separar o efeito do rótulo do efeito do
undersampling. Um modelo treinado com classes igualadas e testado na
distribuição natural pode dar mais alarmes falsos. Eu não sei se os números
vão melhorar: hoje, em binário, o baseline do E2 (0,356) está abaixo de
responder sempre "benigno" (0,391).

**Próximo passo.** Executar os comandos acima, gerar os gráficos e registrar
os resultados em nova entrada.

**Arquivos que preservo como evidência.** Ainda nenhum resultado; o script e
os testes estão no branch `diagnostico-metricas-2026-11-30`.

**Discussão com os orientadores.** A orientação de 01/12/2026 está registrada
no início desta entrada.

## Entrada 012 — 02/12/2026: resultado do cross-dataset em binário com random undersampling

**Data do evento.** 02/12/2026. Executei na máquina virtual Linux os scripts da
Entrada 011, no commit `4b34d40`, e gravei as saídas no commit `bf3cabc`.

**Pergunta que investiguei.** O random undersampling, com rótulo binário,
melhora o cross-dataset do E2? E ele ajuda a detectar ataques de classes que
o modelo nunca viu?

**Configuração, experimento e commit que utilizei.**
`src/cross_binario_undersampling.py`, com `src/config_tres_datasets.yaml` e as
máscaras de `pareto_20260910_053058_decision_tree`: seed 42, árvore de
profundidade 8, undersampling de 1 para 1 no treino, três condições, cinco
máscaras, seis direções. O treino passou de 1.986.745 para 150.158 registros
no UNSW (benigno reduzido), de 13.135.750 para 7.202.388 no ToN (ataque
reduzido) e de 18.893.455 para 4.516.178 no CIC (benigno reduzido). Os SHA-256
dos índices sorteados estão em `resumo.json`.

**Resultado que observei.** As tabelas completas estão em
[resultado_cross_binario_undersampling.md](resultado_cross_binario_undersampling.md).
Média das seis direções, baseline (37 atributos):

| Condição | Recall de ataque | Recall do benigno | F1-macro binário | Acurácia balanceada |
|---|---|---|---|---|
| E2 original (todas as classes, pesos) | 0,698 | 0,281 | 0,356 | 0,490 |
| Binário, pesos balanceados | 0,362 | 0,779 | 0,450 | 0,571 |
| Binário, sem pesos | 0,237 | 0,694 | 0,351 | 0,466 |
| Binário, undersampling de 1 para 1 | 0,401 | 0,745 | 0,464 | 0,573 |

1. O undersampling melhorou o baseline: maior F1-macro binário e maior
   acurácia balanceada das quatro condições. Contra o treino sem
   balanceamento, sobem o recall de ataque e o do benigno.
2. Em binário, undersampling e pesos balanceados quase empatam (0,464 e
   0,450). O undersampling treina mais rápido: no CIC, 94,0 s contra 426,2 s
   por máscara.
3. O excesso de alarmes do E2 original vinha do treino com todas as classes.
   Em binário o recall do benigno passa de 0,281 para 0,745.
4. As máscaras escolhidas pelo E2 não transferem a detecção de ataques. Com
   undersampling, o recall de ataque de S1 a S4 fica entre 0,054 e 0,109, e a
   acurácia balanceada fica abaixo de 0,500 (0,436; 0,443; 0,465; 0,484). O
   baseline é melhor que todas.
5. Responder sempre "benigno" dá F1-macro binário médio de 0,391. A melhor
   resposta fixa por destino dá 0,460. O baseline com undersampling (0,464)
   supera a primeira e empata com a segunda: ganha com folga em UNSW→ToN
   (0,590) e em ToN→CIC (0,733), fica 0,020 acima em CIC→UNSW e perde nas
   outras três direções.
6. Ataques de classes nunca vistas (seis direções), baseline: 0,692 no E2
   original, 0,366 com pesos, 0,238 sem pesos e 0,400 com undersampling. Nas
   classes conhecidas (duas direções): 0,824; 0,395; 0,312; 0,687.

**Complemento no E3, só na validação.** `src/limiar_por_classe.py` calibrou as
MLPs S22 e S10. A classe guardada foi `infilteration`. Na S22, o limiar de 0,8
leva o recall do benigno de 0,456 para 0,887 e o recall de ataque de 0,984
para 0,976, com F1-macro de 0,551 para 0,559; a correção de prior com alfa 0,2
leva o F1-macro a 0,571 e o recall do benigno a 0,842. Na S10, o limiar leva o
recall do benigno de 0,353 para 0,815. O teste ainda não foi lido. O baseline
do E3 não aparece em `limiares_antes_do_teste.json`.

**Acréscimo no mesmo dia: teste do E3 com a regra de decisão.** Calibrei
também o baseline (limiar de 0,95 em `infilteration`; alfa de 0,1) e li o teste
uma única vez, com as escolhas já gravadas em `limiares_antes_do_teste.json`
(commit `e502df8`).

| Solução | Regra | F1-macro | Recall do benigno | Recall de ataque | Precisão de ataque |
|---|---|---|---|---|---|
| Baseline (37) | atual | 0,532 | 0,449 | 0,991 | 0,413 |
| Baseline (37) | limiar | 0,538 | 0,754 | 0,983 | 0,609 |
| Baseline (37) | correção de prior | 0,544 | 0,539 | 0,987 | 0,455 |
| S22 (21) | atual | 0,533 | 0,463 | 0,990 | 0,418 |
| S22 (21) | limiar | 0,538 | 0,781 | 0,982 | 0,636 |
| S22 (21) | correção de prior | 0,550 | 0,756 | 0,980 | 0,611 |
| S10 (8) | atual | 0,463 | 0,323 | 0,993 | 0,364 |
| S10 (8) | limiar | 0,462 | 0,627 | 0,984 | 0,507 |
| S10 (8) | correção de prior | 0,471 | 0,453 | 0,985 | 0,413 |

Sem treinar de novo, o limiar na classe `infilteration` leva o recall do
benigno da S22 de 0,463 para 0,781 e a precisão de ataque de 0,418 para 0,636,
com o recall de ataque passando de 0,990 para 0,982. Os registros benignos
barrados caem de 2.013.024 para 820.646. O F1-macro quase não muda (0,533 para
0,538). O ganho no teste é menor que na validação (0,887), como eu esperava:
depois do limiar, 69,4 % dos falsos alarmes que restam vão para `scanning`, e
o recall do benigno do ToN fica em 0,162, enquanto o do CIC sobe de 0,531 para
0,945. Com as três regras, a S22 iguala ou supera o baseline com 21 dos 37
atributos.

Isso é compatível com a hipótese da Entrada 006: os pesos deslocaram o ponto
de operação. Não a demonstra, porque eu não treinei com outros pesos. A
análise é exploratória: a ideia surgiu depois de eu ter visto o teste com a
regra atual, embora a classe guardada e os limiares tenham sido escolhidos só
na validação.

Durante a execução apareceu o aviso "divide by zero encountered in log". Ele
vem de probabilidades iguais a zero em precisão simples e não altera as
decisões; eu comparei as duas versões do código em 200.000 registros e
corrigi a origem do aviso.

**Decisão que tomei.** Nenhuma ainda. Levo o resultado aos orientadores em
04/12/2026.

**Limitações que reconheci.** Uma seed. As máscaras vêm da busca com o
objetivo antigo; não houve busca nova nem HV (hipervolume) novo. A árvore em
binário não é o mesmo modelo do E2. O dataset de destino inteiro, usado aqui
como teste, é o mesmo que o objetivo da busca do E2 usou. O resultado do E3 é
de validação e, por isso, otimista: no teste, 26,7 % dos falsos alarmes do
baseline vão para `scanning`, desvio que a validação não mostrou.

**O que isso muda na proposta da Entrada 010.** Reforça que o objetivo de
generalização precisa ser refeito em binário antes de qualquer busca nova: as
máscaras atuais não servem para o E5. O undersampling de 1 para 1 passa a ser
o balanceamento padrão que eu proponho para a árvore em binário.

**Próximo passo.** Apresentar o resultado em 04/12/2026. Executar
`src/diagnostico_conflitos_rotulos.py` para medir quanto do desvio para
`scanning` vem de registros idênticos com rótulos diferentes.

**Arquivos que preservo como evidência.**
`Resultados/diagnosticos/cross_binario_undersampling/`,
`Resultados/diagnosticos/limiar_por_classe/` e
`Resultados/diagnosticos/cross_binario.log`.

**Acréscimo de 03/12/2026: figura do balanceamento e leitura do "1 para 1".**
Ao rever a figura `03_balanceamento_do_treino`, percebi que a barra do UNSW
depois do undersampling não aparecia. O eixo era comum aos três datasets e ia
até os 18.893.455 registros do CIC; o treino do UNSW depois do sorteio tem
150.158 registros, menos de 1 % dessa altura. Refiz a figura com um painel por
dataset, cada um com a própria escala, e escrevi em cada painel quanto sobra do
treino: 7,6 % no UNSW, 54,8 % no ToN e 23,9 % no CIC. Nenhum número do
experimento mudou. Mudou a função `fig_balanceamento`, em
`src/cross_binario_undersampling.py`, e a figura foi gerada de novo a partir do
`resumo.json`, sem executar o experimento outra vez.

Registro três leituras que fiz ao preparar a reunião de 04/12/2026.

*O que é o "1 para 1".* No treino, eu descarto por sorteio registros da classe
maior até as duas classes terem o mesmo tamanho. No UNSW ficam os 75.079
ataques e 75.079 dos 1.911.666 registros benignos. O binário define o que o
modelo aprende (benigno ou ataque); o undersampling define quantos exemplos de
cada classe entram no treino. São duas decisões, e o experimento as separa ao
treinar a mesma árvore em binário com pesos balanceados, sem pesos e com
undersampling.

*O 1 para 1 não reduziu a detecção de ataque na média, mas o efeito não é
uniforme.* Baseline, recall de ataque sem pesos e com undersampling:

| Direção | Sem pesos | Undersampling de 1 para 1 |
|---|---|---|
| UNSW→ToN | 0,066 | 0,502 |
| UNSW→CIC | 0,203 | 0,028 |
| ToN→UNSW | 0,681 | 0,775 |
| ToN→CIC | 0,377 | 0,940 |
| CIC→UNSW | 0,037 | 0,095 |
| CIC→ToN | 0,057 | 0,065 |
| Média | 0,237 | 0,401 |

Subiu em cinco direções e caiu em uma (UNSW→CIC). Com uma seed, eu não sei
dizer se essa queda vem do método ou do sorteio. O que reduziu a detecção em
relação ao E2 original (0,698) foi a troca para o treino binário: as três
condições em binário ficam abaixo (0,362; 0,237; 0,401), e o E2 original
reconhecia só 0,281 do benigno. Em três direções o recall de ataque fica abaixo
de 0,100 mesmo com undersampling.

*Balancear por categoria de ataque ainda não foi medido.* Igualar todas as
classes à menor é inviável: no UNSW a menor classe de ataque é `worms`, com 164
registros, e o treino cairia para 1.640 registros. Manter o binário e
equilibrar as categorias dentro da metade de ataque, com um teto por categoria,
é uma condição que eu posso acrescentar ao script: no UNSW, `exploits` e
`fuzzers` somam 67,3 % dos ataques do treino. É proposta, e eu não espero que
resolva o cross-dataset, porque de 93,0 % a 100,0 % dos ataques do destino são
de classes que a origem não tem.

**Discussão com os orientadores.** Ainda não registrada.

## Como vou acrescentar minhas próximas entradas

Eu vou registrar mudanças de dataset, métrica, taxonomia, seed, população,
orçamento de gerações, pré-processamento ou critério de parada antes de iniciar
a rodada correspondente. Também vou acrescentar conclusões de execução,
interrupções relevantes e correções de interpretação. Eu não vou sobrescrever
uma decisão passada para fazê-la parecer prevista desde o início.

Para cada entrada, vou preencher este roteiro:

```text
Entrada e data em que registrei:
Data do evento, se for diferente:
Pergunta que investiguei:
Decisão que tomei (ou proposta que ainda não adotei):
Alternativas que considerei:
Justificativa e evidências que consultei:
Configuração, experimento e commit que utilizei:
Resultado que observei:
Limitações que reconheci:
Próximo passo que pretendo executar:
Arquivos que preservo como evidência:
Discussão com os orientadores, quando ocorrer:
```

Eu ainda não registro neste diário uma aprovação dos orientadores para ampliar
as gerações ou alterar a métrica, porque essa discussão não foi documentada aqui.
