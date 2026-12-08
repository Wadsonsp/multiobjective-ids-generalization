**Dataset conhecido: cenário A, treinado com UNSW, ToN e CIC**

| Dataset | Cenário | Registros | Ataques | Benignos | Recall de ataque | Recall de benigno | Precisão | F1-macro | Acurácia |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UNSW | A | 35.537 | 5.569 | 29.968 | 0,958 | 0,969 | 0,851 | 0,941 | 0,967 |
| ToN | A | 370.722 | 279.564 | 91.158 | 0,942 | 0,941 | 0,980 | 0,925 | 0,942 |
| CIC | A | 1.327.236 | 81.459 | 1.245.777 | 0,887 | 0,871 | 0,311 | 0,694 | 0,872 |
| Média | — | — | — | — | 0,929 | 0,927 | 0,714 | 0,853 | 0,927 |

**Dataset não conhecido: cenários B, C e D, cada um medido no dataset que não entrou no treino**

| Dataset | Cenário | Registros | Ataques | Benignos | Recall de ataque | Recall de benigno | Precisão | F1-macro | Acurácia |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UNSW | B | 35.537 | 5.569 | 29.968 | 0,066 | 0,854 | 0,078 | 0,457 | 0,731 |
| ToN | C | 370.722 | 279.564 | 91.158 | 0,184 | 0,520 | 0,541 | 0,267 | 0,267 |
| CIC | D | 1.327.236 | 81.459 | 1.245.777 | 0,065 | 0,746 | 0,016 | 0,426 | 0,704 |
| Média | — | — | — | — | 0,105 | 0,707 | 0,212 | 0,383 | 0,567 |
