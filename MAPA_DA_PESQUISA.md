# Mapa da minha pesquisa

Eu uso este mapa para achar cada experimento, seus resultados e seus textos, na ordem em que fiz a pesquisa. Atualizado em 19/11/2026.

Os arquivos ainda estão nas pastas originais (fase A da reorganização). Cada experimento tem uma ficha com tudo o que lhe pertence. O nome-padrão indica para onde ele irá na fase B, quando eu mover as pastas para `experimentos/`.

## Linha do tempo

| Exp. | Período | Classificador | Protocolo | Objetivos | Bases | NSGA-II | Situação | Ficha |
|---|---|---|---|---|---|---|---|---|
| E0 | 27/08/2026 | árvore de decisão | transferência | 2 | 2 | pop. 1, 1 geração | teste de execução, descartado | [E1](Resultados/EXPERIMENTO_E1.md#e0--teste-de-execução) |
| E1 | 07/09/2026 | árvore de decisão | transferência | 2 | 2 | pop. 24, 15 gerações | concluído | [E1](Resultados/EXPERIMENTO_E1.md) |
| E2 | 07–17/09/2026 | árvore de decisão | transferência | 2 | **3** | pop. 24, 15 gerações | concluído | [E2](Resultados/tres_datasets_v1/EXPERIMENTO_E2.md) |
| E3 | 21/09 → 18/11/2026 | **MLP** | **treino conjunto** | **3** | 3 | pop. 24, **100** gerações | concluído; teste reservado avaliado | [E3](Resultados/mlp_conjunto_v1/EXPERIMENTO_E3.md) |

Todos usam seed 42, os mesmos 37 atributos candidatos da família NetFlow v2 e a remoção de portas e TTL por risco de vazamento.

- **Objetivos com 2:** erro de transferência (`1 − F1-macro cross médio`) e proporção de atributos (`k/37`).
- **Objetivos com 3:** erro na validação conjunta (`1 − F1-macro`), proporção de atributos e tempo de inferência por evento.
- **Bases:** NF-UNSW-NB15-v2 (UNSW), NF-ToN-IoT-v2 (ToN) e, a partir do E2, NF-CSE-CIC-IDS2018-v2 (CIC).

## O que mudou de um experimento para o outro

| Passagem | O que mudou | O que isso permite concluir |
|---|---|---|
| E0 → E1 | só o orçamento da busca (pop. 1 → 24; 1 → 15 gerações) | nada sobre o método; o E0 só testou a execução |
| E1 → E2 | **bases 2 → 3** (2 → 6 direções de transferência) | o efeito de acrescentar uma rede, com o resto igual |
| E2 → E3 | **classificador, protocolo e objetivos ao mesmo tempo**, além de 15 → 100 gerações e da nova divisão treino/validação/teste | uma mudança de pergunta; a diferença de desempenho não pode ser atribuída a um fator isolado |

Uma leitura possível do fio condutor, ainda a discutir com os orientadores: no E1 e no E2, a transferência entre redes falha (F1 cross de 0,01 a 0,10) e a seleção de atributos melhora pouco; o E3 responde treinando com as três redes juntas e acrescenta o custo de inferência. Resultado final do E3 (geração 100, teste reservado): S22 com 21 atributos (−43%) e 1,32 µs/evento (−19%) alcança F1-macro de teste 0,533, igual ao baseline de 37 atributos; S10 com 8 atributos fica em 0,463. Uma única seed; o E3 não testa transferência para rede ausente do treino.

## Experimentos propostos, ainda não executados

| Proposta | O que isolaria | Onde está descrita |
|---|---|---|
| Estudo de seeds do modelo (E3) | variação do F1 causada só pelo treino | [proposta_estudo_seeds.md](docs/proposta_estudo_seeds.md), diário Entrada 007 |
| **E4**: árvore com treino conjunto, nas mesmas partições do E3 | efeito do classificador (árvore contra MLP) no mesmo protocolo | diário Entrada 010 |
| Outro esquema de pesos de classe | causa dos falsos alarmes (TNR baixo) | diário Entradas 006 e 009; [diagnóstico](docs/diagnostico_metricas_e_desbalanceamento.md), etapa 4 |
| Rótulos em conflito entre registros idênticos (E3) | quanto do falso alarme nenhum classificador evita | [diagnóstico](docs/diagnostico_metricas_e_desbalanceamento.md), etapa 1; script pronto, sem resultado real |
| Regra de decisão sem retreino (limiar por classe, correção de prior) | quanto do falso alarme vem do ponto de operação | [diagnóstico](docs/diagnostico_metricas_e_desbalanceamento.md), etapa 2; executado em 02/12/2026, na validação e no teste, como análise exploratória: [resultado](docs/resultado_cross_binario_undersampling.md) |
| Divisão por grupos estratificada | efeito das partições desiguais (validação diferente do teste) | [diagnóstico](docs/diagnostico_metricas_e_desbalanceamento.md), etapa 3 |
| Busca com objetivo cross-dataset em nível de rótulo comum | se a seleção melhora a detecção ou só o reconhecimento do benigno | [diagnóstico](docs/diagnostico_metricas_e_desbalanceamento.md), etapa 5 |
| Cross-dataset do E2 refeito em binário, com random undersampling (seed 42, 1 para 1) | efeito do rótulo binário e do balanceamento, sem refazer a busca | executado em 02/12/2026: diário Entradas 011 e 012; [resultado](docs/resultado_cross_binario_undersampling.md) |
| **E5**: treino em dois datasets e teste no terceiro, em binário | generalização para um dataset nunca visto | diário Entrada 010 |
| **E6** (candidato): busca com NSGA-III | se direções de referência ajudam com três ou mais objetivos | diário Entrada 010; no seminário aparecia como E4 |
| Comparação com métodos simples de seleção | se o NSGA-II é necessário | ainda só sugerida; sem documento |

## Onde encontrar cada tipo de coisa

| Procuro | E1 | E2 | E3 |
|---|---|---|---|
| Configuração | [src/config.yaml](src/config.yaml) | [src/config_tres_datasets.yaml](src/config_tres_datasets.yaml) | [src/config_mlp_conjunto.yaml](src/config_mlp_conjunto.yaml) |
| Protocolo | [README](README.md), seções “Como formulei o experimento concluído com duas bases” e “Como reproduzo a execução com duas bases” | [experimento_tres_datasets.md](docs/experimento_tres_datasets.md) | [experimento_mlp_conjunto.md](docs/experimento_mlp_conjunto.md) |
| Roteiro para orientadores | [roteiro_completo_orientadores.md](docs/roteiro_completo_orientadores.md), seção 6 | [roteiro_tres_datasets.md](docs/roteiro_tres_datasets.md); roteiro completo, seções 7 e 8 | [roteiro_mlp_conjunto.md](docs/roteiro_mlp_conjunto.md); roteiro completo, seções 10 a 14 |
| Pareto e métricas | `Resultados/pareto/`, `Resultados/metricas/` | `Resultados/tres_datasets_v1/pareto/`, `metricas/` | `Resultados/mlp_conjunto_v1/` — `escolhas_antes_do_teste.json`, `teste/`, `figuras/resumo_validacao.csv`; `resultado_final.json` em Git LFS; `modelos/` só local |
| Figuras principais | [figuras/orientadores_final/](Resultados/figuras/orientadores_final/) | [tres_datasets_v1/figuras/](Resultados/tres_datasets_v1/figuras/) | [figuras/](Resultados/mlp_conjunto_v1/figuras/) (geração 100, com teste) e `figuras_extras/` |
| Figuras congeladas e revisões | [figuras/orientadores_parcial/](Resultados/figuras/orientadores_parcial/) | [revisao_pareto_anterior/](Resultados/revisao_pareto_anterior/) | [revisao_pareto_tres_objetivos/](Resultados/revisao_pareto_tres_objetivos/) (g72), [orientadores_g073/](Resultados/mlp_conjunto_v1/orientadores_g073/) (g73) |
| Mensagens rápidas | — | — | [explicacoes_rapidas_orientadores.md](docs/explicacoes_rapidas_orientadores.md) |
| Diagnóstico das métricas (30/11/2026) | [diagnostico_metricas_e_desbalanceamento.md](docs/diagnostico_metricas_e_desbalanceamento.md); `Resultados/diagnosticos/2026-11-30_metricas/` | idem | idem |
| Diário | Entradas 001–003 e 009 | Entradas 001–003 e 009 | Entradas 004–007 e 009 |

O [diário de pesquisa](docs/diario_de_pesquisa.md) é único e cronológico para todos os experimentos. O [roteiro completo](docs/roteiro_completo_orientadores.md) cobre E1, E2 e E3 numa só apresentação.

## Antes do E0: desenvolvimento do pipeline (maio a agosto de 2026)

Entre maio e agosto, eu montei o pipeline: scripts iniciais (removidos no commit `2e9b777`), suporte a XGBoost, análise da queda de desempenho cross-dataset (`src/graficos_cross.py`, commit `228112e`) e a refatoração do NSGA-II para execução local (`7cb748b`). Não há resultados dessa fase preservados no projeto; o histórico está no git.

## Código compartilhado

O código fica fora das pastas de experimento, porque os experimentos o compartilham: `Modulos/` (dados, modelos, otimização, avaliação), `src/` (pontos de entrada, relatórios e gráficos) e `tests/`. Os serviços que rodam cada experimento em segundo plano estão em [deploy/systemd/](deploy/systemd/).
