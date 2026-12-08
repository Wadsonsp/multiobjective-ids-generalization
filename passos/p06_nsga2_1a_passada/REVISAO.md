# Passo 6 — Revisões independentes

Cada revisão é feita por um segundo agente, que não participou da produção. Ele não altera o
repositório e não tem os datasets.

## Primeira revisão: o código, antes da execução (08/12/2026)

**O que foi revisado.** O script do passo, os módulos `ids/selecao.py` e `ids/cenarios.py`, os
testes, a nota escrita antes de haver resultado e as linhas novas do `ORIENTACOES.md`. O
objetivo foi achar erro que invalidasse uma execução de horas ou o resultado dela.

**Veredito do revisor.** Pode rodar: nenhum erro que invalide a execução ou o resultado.

**O que ele confirmou.**

- Com todos os atributos marcados, a medida de uma seleção é a do objetivo de desempenho do
  Passo 5: mesmas linhas de treino e ordem, mesma seed, mesma métrica e mesma média. A mesma
  seleção vale no treino, na validação e na amostra do tempo de inferência.
- As três funções levadas para `ids/cenarios.py` são idênticas às que estavam no Passo 5.
- Só o treino balanceado e as validações são lidos. O relatório de generalização treina cada
  cenário sem o dataset que mede.
- A dominância, a distância ao ponto ideal, os desempates e o HV (hipervolume) foram refeitos
  à mão, sem erro de sinal ou de normalização.
- A restrição de pelo menos um atributo está no sentido certo, e os objetivos vão na ordem
  certa para o pymoo.
- Três erros feitos de propósito (maximizar o erro, usar a seleção errada na validação e
  inverter a restrição) foram pegos pelos testes.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 1 | Risco | As versões do pymoo e do scikit-learn não são fixas. Com outra versão do pymoo, a busca pode seguir outro caminho com a mesma seed. Se o scikit-learn da máquina for diferente do que gerou o Passo 5, a conferência com a linha de base pode parar a execução | Não fixei versão, porque não sei quais estão na máquina virtual. As duas versões ficam gravadas no resumo do passo. Se a conferência parar, é preciso entender a diferença antes de seguir |
| 2 | Risco | As medidas guardadas para a retomada eram reconhecidas só pelas contagens dos dados. Um treino refeito com outro sorteio teria as mesmas contagens | A assinatura passou a incluir o conteúdo dos dados, os parâmetros do modelo e a versão do scikit-learn |
| 3 | Risco | A assinatura era gravada antes das medidas; uma queda entre as duas gravações deixaria medidas antigas com a assinatura nova | A ordem foi invertida |
| 4 | Risco | Nenhum teste conferia de forma direta que a busca minimiza os dois objetivos | Teste novo, com uma fronteira conhecida de antemão |
| 5 | Clareza | Duas verificações do passo eram sempre verdadeiras | Uma foi retirada. A outra passou a refazer o erro de generalização a partir das matrizes de confusão |
| 6 | Clareza | A nota dizia que a mutação faz "um atributo entrar ou sair"; no pymoo, cada atributo troca de estado com chance de 1 em 37. No `ORIENTACOES.md`, a decisão 8 apontava a decisão 18 para o erro de generalização, e o segundo desempate não estava lá | Corrigido nos dois arquivos |
| 7 | Clareza | Faltava um limite: o relatório de generalização tende a ser otimista, porque a seleção de atributos foi escolhida olhando a validação dos três datasets | Acrescentado aos limites da nota |
| 8 | Desempenho | A escolha das colunas de uma seleção fazia duas cópias da matriz | Passou a fazer uma. O resultado é o mesmo, e os testes continuam conferindo a igualdade com o Passo 5 |

**O que o revisor não conferiu.** Nada com os dados reais. Outras versões do pymoo e do
scikit-learn. A retomada com 37 atributos e treinos reais. Os Passos 1 a 4.

**Depois da revisão.** As correções acima não voltaram ao revisor. Eu rodei os testes de novo
e um ensaio com 37 atributos e dados sintéticos, com retomada.
