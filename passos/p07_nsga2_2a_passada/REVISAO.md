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
