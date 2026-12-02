# Diagnóstico das métricas e do desbalanceamento (30/11/2026)

Este documento reúne o que eu apurei, depois do seminário, sobre por que o F1-macro
está baixo, por que a acurácia às vezes parece alta e o que o desbalanceamento de
classes tem a ver com isso. Ele serve de base para a redação da dissertação.

Tudo o que está aqui foi recalculado a partir de arquivos já gravados no repositório
(matrizes de confusão, históricos de hipervolume e contagens da preparação). Nenhum
modelo foi treinado de novo. Os números saem de
`src/diagnostico_metricas.py`, e as tabelas completas estão em
`Resultados/diagnosticos/2026-11-30_metricas/`.

O que ainda **não** foi medido está marcado como hipótese ou como pendência.

## 1. Como o desbalanceamento é tratado hoje

| Experimento | Classificador | Tratamento | Onde está no código |
|---|---|---|---|
| E1 e E2 | Árvore de decisão, profundidade 8 | `class_weight="balanced"` | `Modulos/classificadores.py` |
| E3 | MLP, 3 camadas de 2 × atributos | `sample_weight = n / (31 × contagem da classe)` em cada `partial_fit` | `Modulos/modelo_mlp.py`, `pesos_balanceados: true` |

Ponderar cada exemplo pelo inverso da frequência da classe dentro da entropia cruzada é
a Weighted Cross-Entropy. Ou seja, eu **já uso** Weighted Cross-Entropy na MLP e o
equivalente na árvore. Não há reamostragem (nem SMOTE, nem subamostragem) e não há
Focal Loss.

No treino do E3 há 24.500.089 registros em 31 classes. A classe benigna tem 15.562.823
registros (63,5 %) e a classe `worms` tem 130. A razão entre a maior e a menor classe
é de 119.714 para 1, e essa é também a razão entre os pesos: 0,051 por registro
benigno e 6.079 por registro de `worms`.

## 2. São três problemas diferentes

Eu vinha chamando tudo de "desbalanceamento". Olhando os arquivos, há três causas
distintas, e cada uma pede um remédio diferente.

### 2.1 Rótulos diferentes entre os datasets (afeta o cross-dataset do E1 e do E2)

Cada dataset tem as suas classes: UNSW com 10, ToN com 10 e CIC com 15. No treino
conjunto são 31. Só `benign` aparece nos três; `backdoor` e `dos` aparecem em dois.

No cross-dataset, o F1-macro é a soma dos F1 das classes em comum dividida pelo número
de rótulos que aparecem (os do teste e os que o modelo previu). As classes que o modelo
nunca viu entram na conta com F1 igual a 0. Na S2 do E2:

| Direção | Soma dos F1 das classes em comum | Rótulos | F1-macro | Limite se as classes em comum fossem perfeitas |
|---|---|---|---|---|
| UNSW→ToN | 0,255 | 11 | 0,023 | 0,273 |
| UNSW→CIC | 0,849 | 10 | 0,085 | 0,100 |
| ToN→UNSW | 0,790 | 10 | 0,079 | 0,300 |
| ToN→CIC | 0,547 | 11 | 0,050 | 0,091 |
| CIC→UNSW | 0,857 | 10 | 0,086 | 0,100 |
| CIC→ToN | 0,394 | 14 | 0,028 | 0,071 |

A média dos limites é 0,156 para a S2 e 0,152 para o baseline. O F1-macro cross de
0,035 (baseline) e 0,058 (S2) é baixo, em boa parte, porque a métrica cobra classes
que o modelo não tinha como conhecer. Isso não é desbalanceamento e nenhum SMOTE,
peso ou perda resolve: é preciso comparar em um nível de rótulo que os datasets
compartilhem (seção 5).

### 2.2 Compensação em excesso (afeta o E3 e a validação intra-dataset)

Com os pesos balanceados, o modelo ficou alarmista. No teste do E3:

| Solução | Atributos | F1-macro | Acurácia | Recall de ataque | Recall do benigno | Precisão de ataque | F1-macro binário | MCC |
|---|---|---|---|---|---|---|---|---|
| Baseline | 37 | 0,532 | 0,572 | 0,991 | 0,449 | 0,413 | 0,601 | 0,523 |
| S22 | 21 | 0,533 | 0,574 | 0,990 | 0,463 | 0,418 | 0,610 | 0,517 |
| S10 | 8 | 0,463 | 0,471 | 0,993 | 0,323 | 0,364 | 0,510 | 0,458 |

"Recall de ataque" conta como detectado o ataque previsto como qualquer ataque.
"Recall do benigno" é a parte do tráfego benigno reconhecida como benigna.

Quase todo ataque é detectado, mas mais da metade do tráfego benigno vira alarme:
no baseline, 2.063.566 dos 3.747.858 registros benignos do teste. A precisão de ataque
de 0,413 quer dizer que, de cada 1.000 alarmes, cerca de 587 são falsos.

Para onde vai o benigno (baseline, teste):

| Classe prevista | Benignos desviados | Parte dos falsos alarmes | Registros reais da classe | Recall da classe | Precisão da classe |
|---|---|---|---|---|---|
| `infilteration` | 1.237.352 | 60,0 % | 33.908 | 0,346 | 0,009 |
| `scanning` | 551.900 | 26,7 % | 43.570 | 0,587 | 0,043 |

Sem esses dois desvios, o recall do benigno seria 0,927. Por dataset de origem, o recall
do benigno é 0,777 no UNSW, 0,120 no ToN e 0,507 no CIC. No ToN, 74,1 % do benigno é
chamado de `scanning`; no CIC, 42,5 % é chamado de `infilteration`.

O peso de `infilteration` é cerca de 227 vezes o do benigno; o de `scanning`, 5,4
vezes. A hipótese dos pesos já estava na Entrada 006 do diário. Continua sendo
hipótese: eu ainda não treinei com outro esquema de pesos.

A acurácia engana nos dois sentidos. Na validação intra-dataset do E2 (baseline):

| Dataset | Benigno | Acurácia | Acurácia balanceada | F1-macro |
|---|---|---|---|---|
| UNSW | 96,2 % | 0,976 | 0,687 | 0,473 |
| ToN | 27,4 % | 0,873 | 0,814 | 0,720 |
| CIC | 88,0 % | 0,472 | 0,744 | 0,620 |

No UNSW, um classificador que respondesse sempre "benigno" teria acurácia 0,962. A
acurácia de 0,976 parece alta, mas o F1-macro de 0,473 mostra que as classes raras vão
mal. No CIC acontece o contrário: a acurácia é baixa (0,472) porque o benigno, que é
88,0 % do dataset, tem recall de 0,404.

No teste do E3, o classificador "sempre benigno" teria acurácia 0,719, acima da acurácia
binária do baseline (0,601). A acurácia sozinha não serve para avaliar estes modelos.

**Acurácia balanceada** é a média dos recalls das classes. Ela dá o mesmo peso a
todas as classes, mas só olha o recall, então não pune alarme falso. No teste do E3, o
baseline tem acurácia balanceada 0,728 e F1-macro 0,532. A classe `ransomware` mostra
por quê: com recall 0,947 e precisão 0,014, ela entra com 0,947 na acurácia balanceada
e com 0,028 no F1-macro. Serve de complemento ao F1-macro, não de substituta.

#### Erro por classe: o objetivo da busca, aberto em 31 partes

O objetivo que o NSGA-II minimiza no E3 é 1 − F1-macro, calculado pelo meu código de
avaliação na validação. Esse número é a média do erro de cada classe (1 − F1 da
classe). As figuras `08_e3_erro_por_classe_validacao` e `08_e3_erro_por_classe_teste`
mostram essa decomposição, com os dois tipos de erro ao lado: 1 − recall (o registro
da classe que passou) e 1 − precisão (o alarme falso da classe).

| Média das 31 classes | Baseline | S22 | S10 |
|---|---|---|---|
| Validação: 1 − F1 (= 1 − F1-macro) | 0,484 | 0,449 | 0,536 |
| Validação: 1 − recall | 0,255 | 0,259 | 0,316 |
| Validação: 1 − precisão | 0,507 | 0,467 | 0,552 |
| Teste: 1 − F1 (= 1 − F1-macro) | 0,468 | 0,467 | 0,537 |
| Teste: 1 − recall (= 1 − acurácia balanceada) | 0,272 | 0,278 | 0,330 |
| Teste: 1 − precisão | 0,492 | 0,484 | 0,565 |

O que a decomposição mostra:

- **O erro é principalmente de precisão.** No baseline, o erro de precisão é maior que
  o de recall em 30 das 31 classes, na validação e no teste. A exceção é `benign`, com
  erro de recall 0,551 e erro de precisão 0,008 no teste.
- **Médias iguais escondem perfis diferentes.** No teste, baseline e S22 têm o mesmo
  erro médio (0,468 e 0,467). A S22 erra menos em `ddos attack-loic-udp` (0,034 contra
  0,294) e em `fuzzers` (0,457 contra 0,673), e erra mais em `bot` (0,125 contra 0,004),
  em `reconnaissance` (0,695 contra 0,599) e em `injection` (0,498 contra 0,402).
- **A validação não avisou do erro em `scanning`.** No baseline, o erro da classe é
  0,363 na validação e 0,920 no teste.
- **As classes se dividem em dois blocos.** No teste, o baseline tem 10 classes com
  erro de 0,900 ou mais e 10 com erro de 0,100 ou menos.

Classe nunca prevista tem precisão 0 por convenção, e portanto erro de precisão 1.

### 2.3 Divisão por grupos sem estratificação (afeta o E3)

No E3, registros com os mesmos 37 atributos ficam no mesmo grupo e o grupo inteiro vai
para uma só partição. Isso evita vazamento, mas a divisão não é estratificada, e grupos
grandes desequilibram as partições:

| Classe | Treino | Validação | Teste |
|---|---|---|---|
| `ftp-bruteforce` | 12.086 | 1 | 13.846 |
| `bot` | 6.762 | 132.631 | 3.704 |
| `scanning` | 2.871.182 | 87.417 | 43.570 |
| `benign` do ToN | 2.616.128 | 244.509 | 740.557 |

A partição planejada era 70/15/15. O benigno do ToN ficou em 72,6 %, 6,8 % e 20,6 %.

Consequência que eu só vi agora: **validação e teste não mostram o mesmo problema**.
Na validação, o benigno do ToN é desviado para `scanning` em 12,3 % dos casos; no
teste, em 74,1 %. Na validação conjunta do baseline, `infilteration` responde por
78,7 % dos falsos alarmes e `scanning` não aparece entre os quatro maiores destinos.
Uma regra calibrada na validação pode não enxergar o desvio para `scanning`.

Indicadores de balanceamento das partições (calculados das contagens):

| Partição | Registros | Maior classe | Razão maior/menor | Entropia normalizada | Classes efetivas | Divergência JS contra o treino |
|---|---|---|---|---|---|---|
| Treino | 24.500.089 | 63,5 % | 119.714 | 0,407 | 4,048 | 0,000 |
| Validação | 4.304.724 | 65,9 % | 2.837.545 | 0,411 | 4,101 | 0,045 |
| Teste | 5.211.137 | 71,9 % | 624.643 | 0,353 | 3,367 | 0,045 |

Entropia normalizada igual a 1 seria um dataset perfeitamente equilibrado. São esses
indicadores que vão mostrar se uma nova divisão ou uma reamostragem deixou as partições
mais equilibradas e mais parecidas entre si.

## 3. O achado que muda a leitura do E2

No E2, a S2 (8 atributos) tem F1-macro cross médio de 0,058, contra 0,035 do baseline.
Na leitura binária, a média das seis direções é:

| Solução | Recall de ataque | Recall do benigno | Precisão de ataque | F1-macro binário | F1-macro (todas as classes) |
|---|---|---|---|---|---|
| Baseline | 0,698 | 0,281 | 0,286 | 0,356 | 0,035 |
| S1 | 0,548 | 0,390 | 0,290 | 0,369 | 0,046 |
| S2 | 0,205 | 0,609 | 0,237 | 0,396 | 0,058 |
| S3 | 0,428 | 0,552 | 0,264 | 0,392 | 0,059 |
| S4 | 0,501 | 0,525 | 0,284 | 0,422 | 0,062 |

A S2 detecta **menos** ataques que o baseline nas seis direções (0,368; 0,021; 0,174;
0,040; 0,229; 0,401 contra 0,608; 0,752; 0,520; 0,900; 0,446; 0,965) e reconhece
**mais** benigno nas seis. O ganho de F1-macro cross vem de acertar mais a classe
`benign`, que é quase a única em comum. O objetivo da busca premia isso.

Outra referência: um classificador que respondesse sempre "benigno" teria F1-macro
binário médio de 0,391 nessas seis direções. O baseline (0,356) fica abaixo, a S2
(0,396) fica no mesmo nível e a S4 (0,422) fica pouco acima. Na leitura binária, a
transferência entre datasets do E2 está perto do nível trivial.

No E1 acontece o mesmo: a S1 tem recall de ataque de 0,234 contra 0,564 do baseline, e
recall do benigno de 0,766 contra 0,361.

A figura `09_e2_cross_classe_por_direcao` mostra a causa, classe por classe. Somando as
seis direções, o destino tem 70 classes: 10 são em comum com a origem e 60 o modelo
nunca viu. Das 10 em comum, 6 são `benign`; as outras 4 são `backdoor` e `dos` entre
UNSW e ToN. `backdoor` tem F1 0,000 nas duas direções, no baseline e na S2. `dos` tem
0,038 e 0,064 no baseline. Com isso, `benign` responde por 95,6 % da soma dos F1 das
classes em comum no baseline, 98,7 % na S2 e 87,8 % na S4. O F1-macro cross é, na
prática, o F1 de `benign` dividido pelo número de rótulos. A única classe de ataque
com F1 relevante é `dos` em UNSW→ToN na S4 (0,461).

Isso não invalida o que apresentei, mas muda a frase. Eu não posso escrever que a
seleção de atributos "melhorou a generalização" sem dizer que a melhora veio do
reconhecimento do tráfego benigno e que a detecção de ataques caiu.

## 4. Focal Loss, Weighted Cross-Entropy ou SMOTE

| Opção | O que faz | Situação no meu código | Avaliação para este trabalho |
|---|---|---|---|
| Weighted Cross-Entropy | Multiplica a perda de cada exemplo pelo peso da classe | Já em uso, com peso inverso à frequência | O problema atual é excesso de peso, não falta. O caminho é calibrar: sem pesos, raiz do inverso, número efetivo de amostras, e o atual |
| Focal Loss | Reduz o peso dos exemplos fáceis e concentra o treino nos difíceis | Não disponível no `MLPClassifier` do scikit-learn, que não aceita perda própria | Exigiria migrar a MLP para PyTorch. Vale como etapa posterior, depois de calibrar os pesos |
| SMOTE | Cria exemplos sintéticos das classes raras, interpolando vizinhos | Não usado. Disponível no `imbalanced-learn` (`SMOTE`, `SMOTENC`, `RandomUnderSampler`) | Não recomendo como primeira opção (motivos abaixo) |

Por que SMOTE não é a primeira opção:

1. O modelo já favorece demais as classes raras. Criar mais exemplos delas empurra na
   mesma direção.
2. Para igualar as classes do E3 seria preciso gerar centenas de milhões de registros
   sintéticos (30 classes até 15.562.823 cada).
3. O SMOTE interpola atributos. Vários atributos NetFlow são códigos ou contagens
   inteiras (protocolo, flags TCP); a média de dois códigos não é um código válido. O
   `SMOTENC` trata atributos categóricos, mas exige declarar quais são.
4. Classes com poucos exemplos têm poucos vizinhos reais para interpolar (`worms` tem
   130 no treino).
5. No cross-dataset, o problema é a diferença de rótulos, e o SMOTE não mexe nisso.
6. Se for usado, o SMOTE entra só no treino, nunca na validação nem no teste.

O SMOTE vale tanto para a árvore quanto para a MLP, porque atua nos dados e não no
classificador. Se eu for testá-lo, o desenho razoável é subamostrar o benigno e
sobreamostrar até um teto modesto, comparando com os pesos calibrados.

## 5. Nível de rótulo: 31 classes, categorias-pai ou binário

| Nível | Classes | Classes em comum entre os datasets | Serve para |
|---|---|---|---|
| Original | 31 | só `benign` nos três | Desempenho no treino conjunto (E3) |
| Categorias-pai | 20 | UNSW–CIC: 2; ToN–CIC: 4; UNSW–ToN: 3 | Leitura complementar; melhora o cross-dataset só em parte |
| Binário | 2 | 2 em todas as direções | Generalização cross-dataset |

As categorias-pai seguem o agrupamento de Sarhan, Layeghy e Portmann: os subtipos do
CIC-IDS2018 (por exemplo `dos attacks-hulk`, `ddos attack-hoic`, `ftp-bruteforce`,
`sql injection`) passam a `dos`, `ddos`, `brute force` e `injection`.

Trocar o nível de rótulo **não melhora o modelo**. Muda a pergunta. Nos mesmos modelos
do E3, sem treinar nada:

| Solução | F1-macro, 31 classes | F1-macro, 20 categorias-pai | F1-macro binário |
|---|---|---|---|
| Baseline | 0,532 | 0,451 | 0,601 |
| S22 | 0,533 | 0,455 | 0,610 |
| S10 | 0,463 | 0,363 | 0,510 |

O F1-macro com categorias-pai é **menor** que o de 31 classes, porque várias classes
fáceis do CIC (com F1 perto de 1) viram uma só e deixam de puxar a média para cima.
Valores de níveis diferentes não são comparáveis entre si.

O critério para escolher o nível é a validade da comparação, e não o tamanho do número:

- para o desempenho no treino conjunto, 31 classes, com categorias-pai como leitura
  complementar;
- para a generalização cross-dataset, binário como nível principal, porque é o único
  que existe em todos os datasets, com categorias-pai onde houver classes em comum.

Essa escolha é uma decisão de método que eu ainda preciso levar aos orientadores.

## 6. HV (hipervolume)

| Experimento | Primeira geração | Última geração | Observação |
|---|---|---|---|
| E1 (árvore, 2 datasets, 2 objetivos) | 0,100 | 0,170 | 15 gerações, sem quedas |
| E2 (árvore, 3 datasets, 2 objetivos) | 0,106 | 0,146 | 15 gerações, sem quedas |
| E3 (MLP, treino conjunto, 3 objetivos) | 0,306 | 0,503 | 100 gerações; máximo de 0,504 na geração 84; 30 quedas |

O HV vem da busca do NSGA-II, não do classificador nem do nível de rótulo. Os valores
não são comparáveis entre experimentos, porque os objetivos e o ponto de referência são
diferentes. Se eu mudar o nível de rótulo do objetivo, o HV muda de escala e também
deixa de ser comparável com o atual.

## 7. O que proponho fazer, em ordem

| Etapa | O que é | Precisa treinar? | Situação |
|---|---|---|---|
| 0 | Medir melhor com o que já existe: leitura binária, acurácia balanceada, MCC, destino dos falsos alarmes | Não | Feito (`src/diagnostico_metricas.py`) |
| 1 | Medir rótulos em conflito entre registros idênticos (benigno contra `infilteration` e `scanning`) | Não | Script pronto (`src/diagnostico_conflitos_rotulos.py`); falta executar nos dados |
| 2 | Regra de decisão sem retreino: limiar por classe e correção de prior, calibrados na validação | Não | Script pronto (`src/limiar_por_classe.py`); falta executar com os modelos |
| 3 | Divisão por grupos estratificada por classe e por dataset | Sim | Proposta |
| 4 | Calibrar os pesos: sem pesos, raiz do inverso, número efetivo, atual | Sim | Proposta |
| 5 | Alinhar rótulos e refazer a busca com objetivo cross-dataset em nível comum | Sim | Proposta |
| 6 | Focal Loss (PyTorch), SMOTE-NC com teto, restrição de recall do benigno na busca, dois estágios | Sim | Só se as etapas anteriores não bastarem |

As etapas 1 e 2 dependem dos dados preparados e dos modelos do E3, que ficam só na
minha máquina (`Resultados/mlp_conjunto_v1/dados` e `modelos`). Os dois scripts foram
testados com dados sintéticos; ainda não têm resultado real.

Sobre a etapa 2, três cuidados:

1. Limiar e correção de prior não rebalanceiam o dataset e não mudam o modelo. Mudam o
   ponto de operação.
2. As escolhas são feitas só na validação e gravadas em `limiares_antes_do_teste.json`
   antes de o teste ser lido.
3. A ideia nasceu depois de eu já ter visto a matriz de confusão do teste. É uma análise
   exploratória, e assim deve ser descrita. O padrão de falso alarme, porém, já aparecia
   na validação da geração 73 (Entrada 006).

**Atualização de 01/12/2026.** Os orientadores indicaram random undersampling, com
uma seed, como técnica de balanceamento. Ele passa a ser a primeira técnica a testar,
antes da calibração dos pesos e do SMOTE. A primeira aplicação é refazer o cross-dataset
do E2 em binário, com undersampling de 1 para 1 no treino, nas máscaras já escolhidas
(`src/cross_binario_undersampling.py`, Entrada 011 do diário). Ainda sem resultado real.

## 8. Como executar

```bash
# Etapa 0: métricas e gráficos a partir dos resultados gravados
python src/diagnostico_metricas.py --saida Resultados/diagnosticos/2026-11-30_metricas

# Etapa 1: rótulos em conflito (treino e validação; --incluir-teste lê os rótulos do teste)
python src/diagnostico_conflitos_rotulos.py --saida Resultados/diagnosticos/conflitos_rotulos
python src/diagnostico_conflitos_rotulos.py --incluir-teste --saida Resultados/diagnosticos/conflitos_rotulos_com_teste

# Etapa 2: calibrar na validação (não lê o teste) e, depois, aplicar no teste
python src/limiar_por_classe.py --solucoes Baseline S22 S10
python src/limiar_por_classe.py --solucoes Baseline S22 S10 --testar
```

O `pareto_validacao.json` do E3 está em Git LFS. Sem `git lfs pull`, o primeiro script
avisa e gera tudo menos a curva de HV do E3; `--pareto-e3` aceita o caminho do arquivo.

## 9. Limites deste diagnóstico

- Uma única seed (42) em todos os experimentos.
- E1 e E2 usam árvore de decisão; E3 usa MLP. As conclusões de um não passam
  automaticamente para o outro.
- A relação entre pesos e falso alarme é hipótese compatível com os números, não causa
  demonstrada.
- Eu não encontrei fonte que descreva a classe `infilteration` do CIC-IDS2018 como
  problemática; não afirmo isso. A etapa 1 mede o que há nos meus dados.
- A leitura binária do cross-dataset foi calculada das matrizes gravadas; os modelos
  foram treinados com todas as classes, e não como classificadores binários.

## 10. Referências a conferir no original antes de citar

- Chawla, N. V.; Bowyer, K. W.; Hall, L. O.; Kegelmeyer, W. P. SMOTE: Synthetic Minority
  Over-sampling Technique. *Journal of Artificial Intelligence Research*, v. 16, 2002.
- Lemaître, G.; Nogueira, F.; Aridas, C. K. Imbalanced-learn: A Python Toolbox to Tackle
  the Curse of Imbalanced Datasets in Machine Learning. *Journal of Machine Learning
  Research*, v. 18, 2017. Documentação: https://imbalanced-learn.org
- Lin, T.-Y.; Goyal, P.; Girshick, R.; He, K.; Dollár, P. Focal Loss for Dense Object
  Detection. *ICCV*, 2017.
- Cui, Y.; Jia, M.; Lin, T.-Y.; Song, Y.; Belongie, S. Class-Balanced Loss Based on
  Effective Number of Samples. *CVPR*, 2019.
- Menon, A. K. et al. Long-tail learning via logit adjustment. *ICLR*, 2021.
- Sarhan, M.; Layeghy, S.; Portmann, M. Towards a Standard Feature Set for Network
  Intrusion Detection System Datasets. *Mobile Networks and Applications*, 2022.
- Chicco, D.; Jurman, G. The advantages of the Matthews correlation coefficient (MCC)
  over F1 score and accuracy in binary classification evaluation. *BMC Genomics*, 2020.
