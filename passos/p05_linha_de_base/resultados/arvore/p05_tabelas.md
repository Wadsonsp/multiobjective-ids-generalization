**Modelo:** árvore de decisão (DecisionTreeClassifier do scikit-learn, configuração padrão, sem limite de profundidade). Parâmetros, lidos do próprio modelo: `criterion=gini, splitter=best, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, class_weight=None, ccp_alpha=0.0, random_state=42`.

**A referência com os 37 atributos nas três métricas** (média dos três datasets, na validação):

|  | Acurácia | Acurácia balanceada | F1-macro |
|---|---|---|---|
| Dataset conhecido, treino com os três datasets (cenário A) | 0,927 | 0,928 | 0,853 |
| Dataset conhecido, treino com dois datasets (média de 6 medidas) | 0,928 | 0,929 | 0,854 |
| Dataset não conhecido | 0,567 | 0,406 | 0,383 |
| Melhor resposta fixa, sem modelo (média das três, uma por dataset) | 0,845 | 0,500 | 0,457 |
| Erro de desempenho (1 − a métrica, com o dataset conhecido) | 0,073 | 0,072 | 0,147 |
| Erro de generalização (1 − a métrica, com o dataset não conhecido) | 0,433 | 0,594 | 0,617 |

**Custo:** 0,272 microssegundo por registro (mínimo 0,243 e máximo 0,484, em 65.536 registros).

**Dataset por dataset, com a melhor resposta fixa de cada métrica:**

| Dataset | Métrica | Dataset conhecido (cenário A) | Dataset não conhecido | Melhor resposta fixa |
|---|---|---|---|---|
| UNSW | Acurácia | 0,967 | 0,731 | 0,843 (sempre benigno) |
| UNSW | Acurácia balanceada | 0,963 | 0,460 | 0,500 |
| UNSW | F1-macro | 0,941 | 0,457 | 0,457 (sempre benigno) |
| ToN | Acurácia | 0,942 | 0,267 | 0,754 (sempre ataque) |
| ToN | Acurácia balanceada | 0,942 | 0,352 | 0,500 |
| ToN | F1-macro | 0,925 | 0,267 | 0,430 (sempre ataque) |
| CIC | Acurácia | 0,872 | 0,704 | 0,939 (sempre benigno) |
| CIC | Acurácia balanceada | 0,879 | 0,405 | 0,500 |
| CIC | F1-macro | 0,694 | 0,426 | 0,484 (sempre benigno) |

**Dataset conhecido (cenário A), medido na validação:**

| Dataset | Recall de ataque | Recall de benigno | Precisão | Acurácia | Acurácia balanceada | F1-macro | MCC |
|---|---|---|---|---|---|---|---|
| UNSW | 0,958 | 0,969 | 0,851 | 0,967 | 0,963 | 0,941 | 0,884 |
| ToN | 0,942 | 0,941 | 0,980 | 0,942 | 0,942 | 0,925 | 0,852 |
| CIC | 0,887 | 0,871 | 0,311 | 0,872 | 0,879 | 0,694 | 0,479 |
| Média | 0,929 | 0,927 | 0,714 | 0,927 | 0,928 | 0,853 | 0,738 |

**Dataset não conhecido, medido na validação:**

| Dataset medido | Cenário | Recall de ataque | Recall de benigno | Precisão | Acurácia | Acurácia balanceada | F1-macro | MCC |
|---|---|---|---|---|---|---|---|---|
| UNSW | B | 0,066 | 0,854 | 0,078 | 0,731 | 0,460 | 0,457 | −0,085 |
| ToN | C | 0,184 | 0,520 | 0,541 | 0,267 | 0,352 | 0,267 | −0,291 |
| CIC | D | 0,065 | 0,746 | 0,016 | 0,704 | 0,405 | 0,426 | −0,106 |
| Média |  | 0,105 | 0,707 | 0,212 | 0,567 | 0,406 | 0,383 | −0,161 |

**Matriz de confusão na validação** (ataque é a classe positiva). A taxa de alarme falso é a parte dos benignos que virou alarme; a última coluna é a parte dos alarmes que era falsa:

| Dataset | Situação | Cenário | Ataques detectados | Ataques que passaram | Benignos acertados | Alarmes falsos | Taxa de alarme falso | Alarmes falsos em cada 1.000 alarmes |
|---|---|---|---|---|---|---|---|---|
| UNSW | conhecido | A | 5.334 | 235 | 29.037 | 931 | 3,1 % | 149 |
| UNSW | não conhecido | B | 368 | 5.201 | 25.592 | 4.376 | 14,6 % | 922 |
| ToN | conhecido | A | 263.431 | 16.133 | 85.775 | 5.383 | 5,9 % | 20 |
| ToN | não conhecido | C | 51.431 | 228.133 | 47.444 | 43.714 | 48,0 % | 459 |
| CIC | conhecido | A | 72.247 | 9.212 | 1.085.383 | 160.394 | 12,9 % | 689 |
| CIC | não conhecido | D | 5.298 | 76.161 | 928.829 | 316.948 | 25,4 % | 984 |

**Referências sem modelo, em cada dataset.** As duas respostas fixas são medidas na validação. Os dois chutes são valores esperados, calculados só com a proporção de ataques do dataset:

| Dataset | Ataques na validação | Referência | Acurácia | Acurácia balanceada | F1-macro | MCC |
|---|---|---|---|---|---|---|
| UNSW | 15,7 % | Sempre benigno | 0,843 | 0,500 | 0,457 | 0,000 |
| UNSW | 15,7 % | Sempre ataque | 0,157 | 0,500 | 0,135 | 0,000 |
| UNSW | 15,7 % | Cara ou coroa | 0,500 | 0,500 | 0,433 | 0,000 |
| UNSW | 15,7 % | Chute na proporção de ataques do dataset | 0,736 | 0,500 | 0,500 | 0,000 |
| ToN | 75,4 % | Sempre benigno | 0,246 | 0,500 | 0,197 | 0,000 |
| ToN | 75,4 % | Sempre ataque | 0,754 | 0,500 | 0,430 | 0,000 |
| ToN | 75,4 % | Cara ou coroa | 0,500 | 0,500 | 0,465 | 0,000 |
| ToN | 75,4 % | Chute na proporção de ataques do dataset | 0,629 | 0,500 | 0,500 | 0,000 |
| CIC | 6,1 % | Sempre benigno | 0,939 | 0,500 | 0,484 | 0,000 |
| CIC | 6,1 % | Sempre ataque | 0,061 | 0,500 | 0,058 | 0,000 |
| CIC | 6,1 % | Cara ou coroa | 0,500 | 0,500 | 0,381 | 0,000 |
| CIC | 6,1 % | Chute na proporção de ataques do dataset | 0,885 | 0,500 | 0,500 | 0,000 |

**A mesma medida, juntando as três validações em uma só.** Aqui cada registro pesa igual, e o CIC, por ser o maior, domina a conta:

|  | Registros | Acurácia | Acurácia balanceada | F1-macro |
|---|---|---|---|---|
| Dataset conhecido (cenário A) | 1.733.495 | 0,889 | 0,904 | 0,853 |
| Dataset não conhecido (cenários B, C e D) | 1.733.495 | 0,611 | 0,444 | 0,446 |

O CIC tem 76,6 % dos registros dessa conta.

**Medido nos próprios registros de treino** (para ver o quanto o modelo se ajusta ao treino):

| Cenário | Treina com | Registros no treino | Erros nos registros de treino | Ataques classificados como benigno | Benignos classificados como ataque |
|---|---|---|---|---|---|
| A | UNSW + ToN + CIC | 155.928 | 3 | 3 | 0 |
| B | ToN + CIC | 103.952 | 0 | 0 | 0 |
| C | UNSW + CIC | 103.952 | 1 | 1 | 0 |
| D | UNSW + ToN | 103.952 | 2 | 2 | 0 |

**Custo e tamanho do modelo em cada cenário:**

| Cenário | Treina com | Microssegundo por registro (mediana) | Mínimo | Máximo | Profundidade | Folhas |
|---|---|---|---|---|---|---|
| A | UNSW + ToN + CIC | 0,272 | 0,243 | 0,484 | 55 | 10.471 |
| B | ToN + CIC | 0,259 | 0,253 | 0,328 | 62 | 8.513 |
| C | UNSW + CIC | 0,242 | 0,239 | 0,247 | 64 | 7.370 |
| D | UNSW + ToN | 0,186 | 0,182 | 0,193 | 56 | 4.655 |
