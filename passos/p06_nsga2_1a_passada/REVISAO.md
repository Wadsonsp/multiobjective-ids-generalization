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

## Segunda revisão (completa): os resultados, antes da entrega (08/12/2026)

**O que foi revisado.** Os resultados gravados pela execução na máquina virtual, as tabelas
geradas, as quatro figuras, as legendas, a nota do passo de "Obtido" em diante, a linha do
Passo 6 no `ROTEIRO.md` e os testes novos. O revisor refez as contas a partir dos arquivos
brutos e fez erros de propósito para ver se os testes pegavam.

**Veredito do revisor.** Nenhum erro de conta. O trecho da nota escrito antes da execução
está intacto. As figuras batem com os arquivos. Os 90 testes passam. Mas várias afirmações da
nota diziam mais do que os números sustentam, e os testes pegaram só 16 de 31 erros feitos de
propósito, quase todos os não pegos em números do texto.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 1 | Afirmação | A nota dizia que a generalização "não mudou, nem piorou". O erro de generalização é o mesmo (0,620 e 0,617), mas o recall de ataque com o dataset não conhecido caiu de 0,105 para 0,036, e o recall de benigno subiu de 0,707 para 0,884 | A frase foi reescrita com os dois recalls. A tabela do relatório de generalização ganhou a linha da linha de base e as duas colunas de recall. A linha do `ROTEIRO.md` foi corrigida |
| 2 | Afirmação | "Pior que o acaso" era lido da soma dos dois recalls, sem dizer o que isso significa nem comparar com a linha de base | A nota passou a dizer o que a soma mede e a dar os valores da solução escolhida e da linha de base, lado a lado |
| 3 | Afirmação | "A busca parece ter chegado perto do fim" era forte demais. A busca avaliou 18 das 37 seleções de 1 atributo e 117 das 666 de 2 atributos, e uma seleção de 2 atributos com erro abaixo de 0,102 mudaria a quantidade escolhida | Tabela nova, "O que a busca visitou das seleções pequenas". A frase foi trocada, e medir as 703 seleções de 1 e de 2 atributos virou pergunta em aberto |
| 4 | Método | A tabela dos atributos comparava o erro mediano das seleções com e sem cada atributo. As duas turmas diferem também nos outros atributos | Trocada pela comparação em pares: seleções avaliadas que só diferem por um atributo |
| 5 | Afirmação | O título "Poucos atributos erram menos do que os 37" atribuía o ganho à quantidade. Com o DNS_QUERY_ID, 12 de 125 seleções erram menos do que a linha de base; sem ele, 1.622 de 2.001 | A leitura foi reescrita em torno do DNS_QUERY_ID, com os 32 pares, e com o aviso de que falta o experimento direto |
| 6 | Afirmação | "Os dois atributos levam a mesma informação" (LONGEST_FLOW_PKT e MAX_IP_PKT_LEN) não foi medido. Das 43 trocas avaliadas nas duas formas, 37 têm erro idêntico e 6 não | Tabela nova com as trocas. A frase passou a dizer só o que foi medido; comparar as colunas virou pergunta em aberto |
| 7 | Falta | A nota citava as 7.770 seleções de 3 atributos sem estimar o tempo de medir todas | Estimativa acrescentada, a partir do tempo desta execução |
| 8 | Figura | O painel (b) da figura da fronteira cortava seleções sem avisar, não tinha rótulo no eixo do erro e a legenda encostava no título | A figura foi refeita em um painel só, a meu pedido (ver "Depois da revisão"). A legenda da figura diz quantas seleções ficam fora |
| 9 | Afirmação | Na tabela "Diferença", a linha da generalização dizia "Sim" sem citar a exceção (2 atributos, 0,542). Outra linha atribuía ao "Previsto" uma expectativa que não está lá | As duas linhas foram reescritas |
| 10 | Limite | A quantidade escolhida depende da escala dos eixos: 3 com a regra declarada, 2 com os atributos divididos por 24, 5 com o erro dividido pelo erro da linha de base | Tabela nova, "A regra com os eixos em outras escalas". Nas decisões da nota, o ponto ideal e a divisão por 37 ficaram marcados como "minha, a confirmar" |
| 11 | Clareza | O cabeçalho dizia que nada antes de "Previsto" tinha mudado, mas o próprio cabeçalho mudou | A frase foi ajustada. O teste passou a proteger o trecho de "Pergunta" até "Obtido" |
| 12 | Código | A última geração em que o HV (hipervolume) cresceu era achada sem tolerância numérica. O cenário com todos os datasets era achado pela posição, e não pelo nome | Corrigido nos dois pontos. Os números não mudaram |
| 13 | Testes | Os números do texto só eram conferidos por existirem em alguma fonte; trocar um número certo por outro número certo passava | Testes novos montam as frases principais da nota e a linha do `ROTEIRO.md` a partir dos arquivos de resultado |

**O que o revisor não conferiu.** Nada com os dados reais: ele não tem os datasets. O efeito
do DNS_QUERY_ID na linha de base, com os outros 36 atributos. As colunas LONGEST_FLOW_PKT e
MAX_IP_PKT_LEN nos dados. Outras seeds.

**Depois da revisão.** Eu pedi três mudanças na figura da fronteira: os dois painéis em um só,
o número de seleções avaliadas no título ("Busca da quantidade de atributos: 2.126 seleções
avaliadas pelo NSGA-II") e os dois valores da solução escolhida em negrito nos eixos. A linha
de base, que tem 37 atributos, passou a ser uma linha tracejada na altura do erro dela.

## Terceira revisão (curta): o texto reescrito e a figura nova (08/12/2026)

**O que foi revisado.** Só números e afirmações: a nota de "Obtido" em diante, a legenda da
figura da fronteira, a linha do Passo 6 no `ROTEIRO.md` e a figura da fronteira em um painel.
O revisor refez as contas a partir dos arquivos brutos, sem usar o script do passo.

**Veredito do revisor.** Nenhum erro de número nas tabelas nem nas frases. Quatro afirmações
ainda fortes demais, quatro pontos de precisão do texto e três de formato ou figura.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 1 | Afirmação | "Com o dataset não conhecido, nada melhorou" contradizia a tabela: 8 das 13 soluções da fronteira têm erro de generalização menor que o da linha de base, e na solução escolhida a soma dos dois recalls subiu nos três datasets | A frase passou a falar só da solução escolhida e do que não melhorou nela: o erro de generalização e o recall de ataque |
| 2 | Afirmação | "O erro de generalização não mudou" e "é o da linha de base": são 0,620 e 0,617 | "Quase não mudou", com os dois valores |
| 3 | Afirmação | "Quase toda seleção sem o DNS_QUERY_ID erra menos do que a linha de base": são 81,1 % | "A maior parte" |
| 4 | Afirmação | Os 32 pares só existem em seleções pequenas, e por isso não sustentam sozinhos a comparação com "ter poucos atributos" | Tabela nova, "Com e sem o DNS_QUERY_ID, por tamanho da seleção", e um item novo na leitura, com as seleções de 11 atributos ou mais |
| 5 | Clareza | Na tabela do menor erro por quantidade, a linha de 22 atributos tem 0,148 sem explicação | A nota diz que as 3 seleções de 22 atributos têm o DNS_QUERY_ID |
| 6 | Afirmação | "A diferença de erro de cada par vem desse atributo e de mais nada" era um pouco forte | "Vem da presença desse atributo: o treino é o mesmo, com a mesma seed" |
| 7 | Número | Nos limites, "acima de 12 atributos" há poucas seleções: a contagem só cai abaixo de 30 a partir de 16 atributos | "Acima de 15 atributos" |
| 8 | Número | Medianas de alarmes falsos terminadas em ,5 eram arredondadas ora para cima, ora para baixo | O meio vai sempre para cima. Cinco valores da tabela dos pares mudaram em 1 |
| 9 | Formato | O HV (hipervolume) aparece com quatro casas, e o limite do eixo do erro com duas | A nota declara o motivo das quatro casas. O limite do eixo ficou com duas, que é a regra dos eixos |
| 10 | Figura | Uma seleção com erro de 0,402 aparecia como um pedaço de ponto na borda de cima | A figura só desenha as seleções que cabem no eixo do erro. A legenda diz quantas ficam de fora (4) |
| 11 | Clareza | A descrição do `p06_atributos.csv` na nota não citava a comparação em pares | Acrescentado |

**O que o revisor não conferiu.** As 13 propostas sem atributo e o tempo de inferência da
linha de base medido neste passo, que só constam no resumo do passo. A estimativa de "três a
quatro vezes" para os cenários B, C e D.

**Depois da revisão.** Eu pedi também a figura do andamento em um gráfico só: o HV
(hipervolume) no eixo da esquerda, a quantidade de atributos da solução escolhida no eixo da
direita, e em negrito nos eixos as gerações 52 e 93, o HV (hipervolume) final e a quantidade
final. Esses quatro valores são os que o revisor já tinha conferido.

As correções acima, o título novo e os valores em negrito nos eixos das duas figuras
não voltaram ao revisor. As frases novas da nota são montadas de novo, a partir dos arquivos
de resultado, por um teste; os 91 testes passam.

## Quarta revisão: o script do complemento, antes da execução (11/12/2026)

**O que foi revisado.** O script `pequenas.py`, que mede todas as seleções de 1 e de 2
atributos, os testes dele e a nota `COMPLEMENTO.md`, escrita antes de qualquer resultado. O
revisor rodou os testes em uma cópia limpa do branch, só com os três arquivos novos, e fez 18
erros de propósito no script.

**Veredito do revisor.** Nada bloqueia a execução: o script mede como a busca e aplica a regra
corretamente nos cenários testados com os datasets de brinquedo. Os testes tinham três lacunas
e pegaram 11 dos 18 erros de propósito. A nota tinha duas frases a corrigir.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 1 | Testes | No teste principal a busca de brinquedo já avaliava todas as seleções pequenas, e o complemento não tinha nenhuma nova | O teste passou a usar uma busca de 1 geração (3 repetidas e 7 novas) e confere a ordem das novas e a origem de cada solução da fronteira |
| 2 | Testes | A resposta "a quantidade mudou" nunca acontecia nos testes | Teste novo com uma busca que só avaliou 3 e 4 atributos: a quantidade tem de mudar. O script ganhou uma verificação que cruza as duas contas |
| 3 | Testes | Nada conferia que as seleções repetidas eram medidas de novo, e não copiadas da busca | O teste confere o número de modelos treinados, e o script ganhou a verificação "cada seleção foi medida de novo" |
| 4 | Nota | "Nos dois casos, a fronteira pode ganhar soluções novas sem que a quantidade mude" se contradizia | A frase ficou só com o primeiro caso |
| 5 | Nota | Os limites 0,102 e 0,112 são arredondamentos | A nota diz isso e diz que vale a conta exata da regra. O script passou a contar pela distância ao ponto ideal, e não pelo limite |
| 6 | Nota | "Nem se 4 ou mais atributos passariam a ser escolhidos" dizia mais dúvida do que existe | Reescrito com os três fatos: 3 atributos muda a seleção e não a quantidade; 4 só com erro abaixo de 0,040; 5 ou mais, nunca |
| 7 | Nota | No "Previsto", "distância" estava no lugar de erro e limite | Corrigido |
| 8 | Nota | Faltava dizer, antes de rodar, o que acontece se uma verificação falhar e como as novas entram no desempate | As duas regras entraram na nota |
| 9 | Código | O limite era calculado também para quantidades que não são menores que a da escolhida, e a contagem podia incluir a própria escolhida | O limite só existe para quantidades menores, e a contagem usa a conta da regra |
| 10 | Testes | Nenhum teste separava "menor" de "menor ou igual" no limite | Teste novo com um empate exato de distância |
| 11 | Código | Uma verificação que falhasse não dizia o que diferia | A verificação das repetidas lista as seleções e as colunas diferentes; a da assinatura lista as chaves diferentes |
| 12 | Código | Os arquivos só eram gravados no fim: uma falha depois da medição perderia tudo | `p06_pequenas.csv` é gravado logo depois da medição |
| 13 | Código | `p06_pequenas_fronteira.csv` não tem todas as colunas de `p06_fronteira.csv` | Não mudei: o arquivo é coerente por dentro, e as figuras do passo saem dos arquivos da busca |
| 14 | Testes | Os números que a nota repete em frases não eram conferidos | O teste monta essas frases a partir dos arquivos da busca |

**O que o revisor não conferiu.** A execução com os dados reais. Se a assinatura que a busca
deixou ainda existe na máquina virtual. A versão do scikit-learn que está lá hoje: a busca
rodou com a 1.9.0, e uma versão diferente faria a verificação da assinatura falhar.

**Depois da revisão.** As correções não voltaram ao revisor. Os testes do complemento passam.

## Quinta revisão (curta): o resultado do complemento (17/12/2026)

**O que foi revisado.** Só números e afirmações: o `COMPLEMENTO.md` de "Obtido" em diante, o
que a nota do passo diz do complemento e a frase nova da linha do Passo 6 no `ROTEIRO.md`. O
revisor refez as contas a partir dos arquivos que a máquina virtual gravou, sem usar o script:
a regra com a busca e as 568 seleções novas, a fronteira, e as 135 seleções repetidas contra
as medidas da busca.

**Veredito do revisor.** Todos os números conferem com os arquivos. A resposta do complemento
se repete na conta dele: mesma solução escolhida, as mesmas 13 soluções na fronteira, nenhuma
seleção de 1 ou de 2 atributos mais perto do ponto ideal. Sete achados de redação.

| # | Tipo | Achado | O que foi feito |
|---|---|---|---|
| 1 | Afirmação | "A melhor seleção de 2 atributos não chega perto de trocar de lugar com a escolhida" dizia mais do que os números: faltam 0,016 de erro, e não há medida do ruído | Reescrito só com os números, e com a ressalva de que o passo usou uma seed só |
| 2 | Clareza | "Seleções pequenas" tinha dois sentidos: 1 e 2 atributos no complemento, 1 a 4 em uma tabela da nota | O texto novo diz sempre "seleções de 1 e de 2 atributos". No `COMPLEMENTO.md`, a dúvida fechada ganhou o alcance: esta regra, esta escala, esta seed e a árvore de decisão |
| 3 | Falta | "A quantidade para a 2ª passada é 3, se a regra for mantida" deixava de fora a quantidade 4 | Acrescentado o que falta para 4 atributos serem escolhidos |
| 4 | Clareza | "As de 3 e de 4 atributos continuam medidas só em parte" era vago | Acrescentados os números e o que cada caso mudaria |
| 5 | Afirmação | "A busca já tinha achado as melhores seleções pequenas" vale para as primeiras, não para todas | O título mudou, e o texto diz a posição da melhor seleção nova: 6ª com 1 atributo e 8ª com 2 |
| 6 | Falta | O complemento trouxe um indício para a pergunta sobre LONGEST_FLOW_PKT e MAX_IP_PKT_LEN, e o texto não dizia | Uma frase na pergunta em aberto 3, que continua aberta |
| 7 | Clareza | A tabela gerada dizia "de 1 a 2 atributos". As verificações dizem "3 atributo(s)" e "0 seleção(ões)" | Corrigido na tabela. O texto das verificações ficou como a máquina virtual gravou |

**O que o revisor não conferiu.** A comparação da assinatura dos dados, que fica na pasta de
dados da máquina virtual: as 135 medidas idênticas sustentam a frase de forma indireta. O
número de modelos treinados, que só consta no resumo.

**Depois da revisão.** As correções não voltaram ao revisor. As frases novas são montadas de
novo, a partir dos arquivos de resultado, pelos testes; os 103 testes passam.

## Validação (17/12/2026)

Validei o Passo 6 em 17/12/2026, com o complemento.

No mesmo dia pedi que a figura da fronteira passasse a contar tudo o que foi avaliado, porque
os orientadores querem tudo avaliado e descrito. O título agora diz 2.694 seleções, e as 568
novas do complemento aparecem em azul-claro, ao lado das 2.126 da busca. Com elas, o eixo do
erro foi de 0,40 para 0,50, e continuam 4 seleções acima dele; a legenda da figura diz isso.

Essa mudança não voltou ao revisor. Os dois totais são os que a quinta revisão conferiu. O
limite do eixo e as 4 seleções acima dele são refeitos por um teste, a partir dos arquivos.
