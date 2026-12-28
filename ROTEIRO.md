# Roteiro da demonstração

Leia de cima para baixo. Cada linha é um passo: a pergunta que ele responde, onde está o
gráfico principal e o resultado em uma frase. A nota de cada passo tem o previsto, o obtido e
as verificações.

| Passo | Pergunta | Nota | Gráfico principal | Resultado | Situação |
|---|---|---|---|---|---|
| 1 | Como são os três datasets antes de qualquer tratamento? | [p01](passos/p01_retrato_dos_datasets/NOTA.md) | `p01_c_registros_repetidos.png` | Tamanhos e proporções confirmados; cópias repetidas em 88,1 % (UNSW), 81,2 % (ToN) e 53,2 % (CIC); 8,0 % do CIC com rótulos em conflito | validado em 04/12/2026 |
| 2 | Quanto de cada dataset sobra depois de retirar as cópias e os conflitos? | [p02](passos/p02_limpeza/NOTA.md) | `p02_a_antes_e_depois.png` | Ficam 11,9 % do UNSW (236.912 registros), 18,8 % do ToN (2.471.464) e 46,8 % do CIC (8.848.241); em cada dataset, um tipo de ataque passa a ser mais da metade dos ataques | validado em 04/12/2026 |
| 3 | A divisão em 70, 15 e 15 manteve a composição nas três partes? | [p03](passos/p03_divisao_70_15_15/NOTA.md) | `p03_a_partes.png` | Sim: cada dataset ficou com 70, 15 e 15 e com a mesma proporção de benigno nas três partes (84,3 % no UNSW, 24,6 % no ToN, 93,9 % no CIC); os 35 tipos aparecem nas três partes; o previsto bateu exatamente | validado em 04/12/2026 |
| 4 | Como fica o treino balanceado, com a mesma quantidade dos três datasets? | [p04](passos/p04_treino_balanceado/NOTA.md) | `p04_c_tipos_de_ataque_no_treino_balanceado.png` | 155.928 registros: 51.976 de cada dataset, metade benigno e metade ataque (tamanhos iguais ao previsto); o tipo mais presente tem 59,3 % dos ataques no UNSW, 50,4 % no ToN e 58,0 % no CIC; 2 dos 32 tipos ficaram de fora do treino | validado em 04/12/2026 |
| 5 | Quanto a referência, com todos os 37 atributos, atinge nos três objetivos? | [p05](passos/p05_linha_de_base/NOTA.md) | `arvore/academico/p05_desempenho_barras.png` e `arvore/academico/p05_generalizacao_barras.png` | Tudo medido na validação. Com o dataset conhecido (o treino tem registros dele): acurácia de 0,927, acurácia balanceada de 0,928 e F1-macro de 0,853. Com o dataset não conhecido (o treino não tem nenhum registro dele): 0,567, 0,406 e 0,383; a acurácia balanceada fica abaixo de 0,500 nos três datasets e o MCC é negativo. Melhor resposta fixa, para referência: 0,845, 0,500 e 0,457. Custo (só o tempo de inferência, com os 37 atributos): 0,272 microssegundo por registro. A métrica do erro fica a decidir com os orientadores | executado em 07/12/2026, validado em 08/12/2026 |
| 6 | Qual é a quantidade ótima de atributos? (NSGA-II, 1ª passada) | [p06](passos/p06_nsga2_1a_passada/NOTA.md) | `arvore/p06_a_fronteira.png` | A regra escolheu 3 atributos (IN_BYTES, LONGEST_FLOW_PKT e TCP_WIN_MAX_IN), com erro de 0,082, contra 0,147 da referência com os 37 atributos. A busca avaliou 2.126 seleções; a fronteira tem 13 soluções, de 1 a 9 atributos. O complemento de 17/12/2026 mediu as 703 seleções de 1 e de 2 atributos, e a quantidade não mudou. Nos 32 pares de seleções que só diferem pelo DNS_QUERY_ID, o erro é maior com ele. Só relatório: o erro de generalização da escolhida é 0,620 (0,617 na referência com os 37 atributos), e o recall de ataque com o dataset não conhecido caiu de 0,105 para 0,036 | validado em 17/12/2026 |
| 7 | Com 3 atributos, quais seleções são ótimas em erro de desempenho, erro de generalização e custo, com cada um dos nove classificadores? (NSGA-II, 2ª passada) | [p07](passos/p07_nsga2_2a_passada/NOTA.md), [regra do custo](passos/p07_nsga2_2a_passada/REGRA_DO_CUSTO.md) | | | em preparação: plano mudado em 27/12/2026 (nove classificadores; medida completa das seleções de 1, de 2 e de 3 atributos com seis deles); regra do custo validada por mim em 17/12/2026, a confirmar com os orientadores |
| 8 | A definir depois do Passo 7. Proposta: a leitura única do conjunto de teste | | | | a fazer |

## Regras do roteiro

- Um passo só começa depois que o anterior foi validado.
- Os passos 1 a 4, que preparam os dados, são mostrados aos orientadores antes dos passos 6 e 7.
- Os números da coluna "Resultado" são copiados da nota do passo, que os lê dos arquivos de
  resultado.

Três regras adotadas em 07/12/2026, a partir do Passo 5, para reduzir erros:

- **Número de resultado não é digitado.** As tabelas da nota são escritas pelo script do passo.
  Um teste confere que todo número do restante do texto existe nos arquivos de resultado ou
  em uma lista declarada de valores derivados, cada um com a sua conta.
- **Revisão independente antes de cada entrega.** Um segundo agente, que não viu o trabalho
  ser feito, refaz as contas a partir dos arquivos e procura falhas como um orientador faria.
  Os achados e o que foi feito com cada um ficam em `REVISAO.md`, na pasta do passo.
  A partir de 08/12/2026: revisão completa na entrega de um passo; revisão curta, só de
  números e afirmações, em mensagens e ajustes pequenos.
- **Materiais de estudo só depois da validação.** Enquanto o passo não está validado, só a
  nota, os resultados e os gráficos mudam. O Estúdio, os flashcards e os guias são
  atualizados uma vez, depois da validação.
