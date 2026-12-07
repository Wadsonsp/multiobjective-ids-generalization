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
