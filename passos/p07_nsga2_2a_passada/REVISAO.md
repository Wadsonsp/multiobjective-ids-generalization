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
