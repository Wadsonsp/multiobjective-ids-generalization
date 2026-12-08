# Legendas das figuras e da tabela no padrão acadêmico

Geradas pelo script do passo, a partir do resumo. A numeração é a desta lista; na dissertação, vale a do capítulo.

**Figura 1 – Matrizes de confusão da linha de base com o dataset conhecido (desempenho):** árvore de decisão com os 37 atributos. Treino: cenário A, com UNSW, ToN e CIC (155.928 registros no treino balanceado). Medida: validação de (a) UNSW, (b) ToN e (c) CIC. Cada célula traz a taxa em relação ao total da classe real e, entre parênteses, a contagem de registros; a cor segue a taxa. Modelo: DecisionTreeClassifier do scikit-learn, configuração padrão, sem limite de profundidade (criterion=gini, splitter=best, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, class_weight=None, ccp_alpha=0.0, random_state=42).

Fonte: autoria própria.

Arquivo: `p05_desempenho_matrizes`. As matrizes de um dataset só (`p05_desempenho_matriz_` e o nome do dataset) usam esta legenda, sem as letras dos painéis.

**Figura 2 – Métricas da linha de base com o dataset conhecido (desempenho):** árvore de decisão com os 37 atributos. Treino: cenário A, com UNSW, ToN e CIC (155.928 registros no treino balanceado). Medida: validação de cada dataset. Em cada grupo, da esquerda para a direita: recall de ataque, recall de benigno, precisão e F1-macro. Média: média simples dos valores dos três datasets, com o mesmo peso para cada dataset; não é a métrica calculada com os registros dos datasets somados. Modelo: DecisionTreeClassifier do scikit-learn, configuração padrão, sem limite de profundidade (criterion=gini, splitter=best, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, class_weight=None, ccp_alpha=0.0, random_state=42).

Fonte: autoria própria.

Arquivo: `p05_desempenho_barras`

**Figura 3 – Matrizes de confusão da linha de base com o dataset não conhecido (generalização):** árvore de decisão com os 37 atributos. Medida: validação do dataset não conhecido, isto é, o treino do cenário não tem nenhum registro dele. Cada painel vem de um modelo diferente: (a) UNSW, cenário B, treino com ToN e CIC; (b) ToN, cenário C, treino com UNSW e CIC; (c) CIC, cenário D, treino com UNSW e ToN (103.952 registros no treino balanceado de cada cenário). Cada célula traz a taxa em relação ao total da classe real e, entre parênteses, a contagem de registros; a cor segue a taxa. Modelo: DecisionTreeClassifier do scikit-learn, configuração padrão, sem limite de profundidade (criterion=gini, splitter=best, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, class_weight=None, ccp_alpha=0.0, random_state=42).

Fonte: autoria própria.

Arquivo: `p05_generalizacao_matrizes`. As matrizes de um dataset só (`p05_generalizacao_matriz_` e o nome do dataset) usam esta legenda, sem as letras dos painéis.

**Figura 4 – Métricas da linha de base com o dataset não conhecido (generalização):** árvore de decisão com os 37 atributos. Medida: validação do dataset não conhecido, isto é, o treino do cenário não tem nenhum registro dele. Cada grupo de barras vem de um modelo diferente: UNSW, cenário B, treino com ToN e CIC; ToN, cenário C, treino com UNSW e CIC; CIC, cenário D, treino com UNSW e ToN (103.952 registros no treino balanceado de cada cenário). Em cada grupo, da esquerda para a direita: recall de ataque, recall de benigno, precisão e F1-macro. Média: média simples dos valores dos três datasets, com o mesmo peso para cada dataset; não é a métrica calculada com os registros dos datasets somados. Aqui cada uma das três parcelas da média vem de um cenário diferente (B, C e D): ela não é a medida de um modelo só. Modelo: DecisionTreeClassifier do scikit-learn, configuração padrão, sem limite de profundidade (criterion=gini, splitter=best, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, class_weight=None, ccp_alpha=0.0, random_state=42).

Fonte: autoria própria.

Arquivo: `p05_generalizacao_barras`

**Tabela 1 – Métricas da linha de base (árvore de decisão com os 37 atributos) na validação de cada dataset, com o dataset conhecido e com o dataset não conhecido. Registros, ataques e benignos são as contagens da validação. Média: média simples entre os três datasets, com o mesmo peso para cada um.**

Fonte: autoria própria.

Arquivos: `p05_tabela_academica.md` e `p05_tabela_academica.tex`
