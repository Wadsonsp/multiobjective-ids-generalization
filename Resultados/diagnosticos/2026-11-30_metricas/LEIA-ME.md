# Diagnóstico das métricas, 30/11/2026

Gerado por `src/diagnostico_metricas.py` a partir de resultados já gravados (E1, E2 e
E3). Nenhum modelo foi treinado. A interpretação está em
[docs/diagnostico_metricas_e_desbalanceamento.md](../../../docs/diagnostico_metricas_e_desbalanceamento.md)
e na Entrada 009 do diário.

| Arquivo | O que mostra |
|---|---|
| `01_hv_experimentos` | HV (hipervolume) por geração no E1, no E2 e no E3. Os valores não são comparáveis entre experimentos |
| `02_metricas_e3_teste` | E3, teste: F1-macro, acurácia, acurácia balanceada, recall do benigno, recall de ataque, precisão de ataque, F1-macro binário e MCC por solução |
| `03_f1_por_classe_e3` | E3, baseline, teste: precisão, recall e F1 de cada uma das 31 classes |
| `04_falsos_alarmes_e3` | E3, baseline, teste: para quais classes o tráfego benigno é desviado, no conjunto e por dataset |
| `05_e1_cross_binario`, `05_e2_cross_binario` | Cross-dataset: recall de ataque, recall do benigno e F1-macro original por direção |
| `06_e2_intra_acuracia_f1` | E2, validação intra-dataset: acurácia contra F1-macro |
| `07_distribuicao_classes_e3` | E3: registros por classe em treino, validação e teste |
| `08_e3_erro_por_classe_validacao`, `08_e3_erro_por_classe_teste` | E3: erro de cada classe (1 − F1) em cada solução, separado em 1 − recall e 1 − precisão. A média da primeira matriz é o 1 − F1-macro |
| `09_e2_cross_classe_por_direcao` | E2: F1 de cada classe do destino em cada direção (baseline, S2 e S4), com as classes que o modelo nunca viu marcadas com × |
| `erros_por_classe_e3.csv` | Os valores da figura 08, por partição, solução e classe |
| `classes_e1_cross.csv`, `classes_e2_cross.csv` | F1 por classe do destino e a conta dos rótulos de cada direção |
| `metricas_e3_teste.csv` | As métricas da figura 02, mais o F1-macro com categorias-pai |
| `falsos_alarmes_e3.csv` | Destino do benigno por solução e por dataset |
| `metricas_e1_cross.csv`, `metricas_e2_cross.csv` | Decomposição do F1-macro cross e leitura binária por direção |
| `metricas_e1_intra.csv`, `metricas_e2_intra.csv` | Acurácia, acurácia balanceada e F1-macro por dataset |
| `distribuicao_classes_e3.csv` | Contagens por partição e peso balanceado de cada classe |
| `hv_e3_por_geracao.csv` | HV do E3 nas 100 gerações |
| `resumo.json` | Médias, HV e indicadores de balanceamento das partições |

"Recall de ataque" conta como detectado o ataque previsto como qualquer ataque. Na
leitura binária do cross-dataset, os modelos foram treinados com todas as classes; eu
só agrupei as previsões depois.
