# Legendas das figuras e da tabela do Passo 6

Geradas pelo script do passo, a partir dos resultados. A numeração é a desta lista; na dissertação, vale a do capítulo.

**Figura 1 – Fronteira da 1ª passada do NSGA-II: erro e número de atributos.** NSGA-II com árvore de decisão, população de 24 e 100 gerações, seed 42. Erro: 1 − F1-macro com o dataset conhecido (cenário A, média simples da validação dos datasets). As 2.694 seleções avaliadas e a fronteira: 2.126 pelo NSGA-II e 568 por um complemento, que mediu todas as seleções de 1 e de 2 atributos que a busca não tinha avaliado. As do complemento estão em azul-claro, um pouco à direita da coluna, para não cobrir as outras. O eixo do erro vai até 0,50; ficam acima disso 4 das seleções avaliadas. A linha tracejada marca o erro da linha de base (0,147), que tem 37 atributos e ficaria à direita do gráfico. Os dois valores da solução escolhida estão destacados nos eixos. Ela é a mais próxima do ponto ideal (erro 0 e nenhum atributo), com os dois eixos de 0 a 1: tem 3 atributos e erro de 0,082. A curva pontilhada reúne os pontos à mesma distância do ponto ideal que ela.

Fonte: autoria própria.

Arquivo: `p06_a_fronteira`

**Figura 2 – Erro de desempenho e erro de generalização das soluções da fronteira.** NSGA-II com árvore de decisão, população de 24 e 100 gerações, seed 42. Erro: 1 − F1-macro com o dataset conhecido (cenário A, média simples da validação dos datasets). O erro de generalização (1 − F1-macro com o dataset não conhecido, cenários B, C e D) foi medido depois da busca, só como relatório: não entrou na busca nem na escolha da quantidade. As linhas tracejadas são os valores da linha de base, com 37 atributos.

Fonte: autoria própria.

Arquivo: `p06_b_fronteira_e_generalizacao`

**Figura 3 – Atributos usados por cada solução da fronteira.** NSGA-II com árvore de decisão, população de 24 e 100 gerações, seed 42. Erro: 1 − F1-macro com o dataset conhecido (cenário A, média simples da validação dos datasets). Cada coluna é uma solução, identificada pelo número de atributos; só aparecem os atributos usados por pelo menos uma solução. Duas colunas com o mesmo número são seleções diferentes com o mesmo erro.

Fonte: autoria própria.

Arquivo: `p06_c_atributos_da_fronteira`

**Figura 4 – Andamento da busca: HV (hipervolume) da fronteira e quantidade de atributos da solução escolhida.** NSGA-II com árvore de decisão, população de 24 e 100 gerações, seed 42. Erro: 1 − F1-macro com o dataset conhecido (cenário A, média simples da validação dos datasets). Em azul, no eixo da esquerda, o HV (hipervolume) da fronteira a cada geração, com os eixos de 0 a 1 e o ponto de referência no pior canto. Em vermelho, no eixo da direita, a quantidade de atributos da solução que seria escolhida se a busca parasse naquela geração. As linhas pontilhadas marcam a geração 52, a última em que essa quantidade mudou, e a geração 93, a última em que o HV (hipervolume) cresceu. Os valores finais estão destacados nos eixos: HV (hipervolume) de 0,903 e 3 atributos.

Fonte: autoria própria.

Arquivo: `p06_d_andamento_da_busca`

**Tabela 1 – Soluções da fronteira da 1ª passada do NSGA-II (árvore de decisão, 37 atributos disponíveis). Erro: 1 − F1-macro com o dataset conhecido. Distância: ao ponto ideal, com os dois eixos de 0 a 1. O erro de generalização (dataset não conhecido) é só relatório.**

Fonte: autoria própria.

Arquivos: `p06_tabela_academica.md` e `p06_tabela_academica.tex`
