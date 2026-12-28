# Passo 7 — A regra do custo: como juntar o tempo de treino e o tempo de inferência

Situação: **regra validada por mim em 17/12/2026, a confirmar com os orientadores.** Eu a
validei antes de conhecer o primeiro limite da seção "O que esta regra não resolve", que a
revisão independente apontou depois.

## A pergunta

Os orientadores pediram, em 17/12/2026, que o custo computacional fosse além do tempo de
inferência, a partir do meu artigo do IWCMC 2026. Eu decidi usar os dois tempos que o artigo
mede, o de treino e o de inferência, juntados em um número só, que é o terceiro objetivo da
2ª passada. Qual regra junta os dois tempos?

## A resposta curta

Nos trabalhos que encontrei não há uma regra única para isso. O meu artigo relata os dois
tempos em colunas separadas, sem juntar. Há três famílias de regra para juntar, cada uma com
uma fonte que a sustenta. A que eu adotei é a **média geométrica das duas razões em relação
à linha de base**: das três, é a única em que a ordem das soluções não depende da referência
nem da unidade. Os pesos iguais dos dois tempos continuam sendo escolha minha.

## O que os trabalhos da área fazem

Os três trabalhos de detecção de intrusão que eu li para esta pergunta medem o custo, mas
nenhum junta tempo de treino e tempo de inferência em um número. O artigo que os orientadores indicaram
traz os dois tempos em colunas separadas e relata a redução percentual de cada um em relação
ao modelo com todos os atributos
([Pereira 2026](https://doi.org/10.1109/IWCMC69287.2026.11580096)). Um trabalho
dos orientadores com NSGA-II usa como objetivo de custo a energia da extração dos atributos
selecionados, em proporção à energia com todos os atributos
([Viegas 2017](https://doi.org/10.1109/TC.2016.2560839)); eu preciso reler o texto completo
antes de afirmar mais do que isso sobre ele. Uma proposta recente de detecção de intrusão
com otimização multiobjetivo usa a latência de inferência como objetivo; pelo relato que li,
o tempo de treino aparece só entre as métricas
([Yang 2025](https://doi.org/10.48550/arXiv.2511.08491), preprint).

O que eu aproveito do meu artigo e do trabalho dos orientadores: os dois comparam o custo com
o de um modelo de comparação. Neles, esse modelo é o que usa todos os atributos.

## As três famílias de regra

### Soma ponderada dos tempos normalizados

É a forma mais comum de reduzir vários objetivos a um. Como os dois tempos têm ordens de
grandeza muito diferentes, cada um precisa ser normalizado antes da soma. Um levantamento
muito citado de métodos multiobjetivo apresenta formas de normalizar e, pelo relato que li,
aponta como a mais robusta a que leva cada objetivo ao intervalo de 0 a 1 pelo menor e pelo
maior valor ([Marler 2004](https://doi.org/10.1007/s00158-003-0368-6)).

O problema para este projeto: o resultado depende da normalização. O menor e o maior tempo só
são conhecidos depois da busca, e mudam de um classificador para o outro. É a mesma
dependência de escala que apareceu na regra do ponto ideal do Passo 6.

Há uma versão que dispensa o menor e o maior valor: a média aritmética das duas razões em
relação à linha de base. Ela tem outro defeito: a ordem das soluções pode mudar quando se
troca o modelo de comparação. Um exemplo com números inventados: a solução X tem razões 4 e
0,25, e a Y, 1 e 1. Pela média aritmética, Y é melhor (1 contra 2,125). Se o modelo de
comparação tiver o dobro do tempo de treino e a metade do de inferência, as razões passam a
ser 2 e 0,5 para X e 0,5 e 2 para Y, e as duas empatam (1,25). Pela média geométrica, elas
empatam nos dois casos (1 e 1).

### Produto ponderado: a média geométrica das razões

O produto dos objetivos, cada um elevado a um peso, foi proposto justamente para objetivos de
ordens de grandeza diferentes, sem precisar transformá-los
([Marler 2004](https://doi.org/10.1007/s00158-003-0368-6)). Com pesos iguais, é a média
geométrica. Em medidas de desempenho de computadores, Fleming e Wallace defendem a média
geométrica para resultados normalizados por uma máquina de referência
([Fleming 1986](https://doi.org/10.1145/5666.5673), não lido na íntegra). Há um precedente
parcial de uso dentro de uma busca: a MnasNet junta acurácia e latência por um produto
ponderado, com a latência dividida por um valor-alvo
([Tan 2019](https://doi.org/10.1109/CVPR.2019.00293)). Lá o produto junta um ganho e um
custo, com expoente pequeno no custo; aqui ele junta dois custos, com pesos iguais.

A propriedade que importa aqui é matemática e não depende de fonte: **a ordem das soluções
pelo produto não muda quando se troca a referência ou a unidade de um dos tempos.** Trocar a
referência multiplica o custo de todas as soluções pela mesma constante. O mesmo vale para a
busca do NSGA-II: ela compara as soluções objetivo por objetivo, então a constante não muda
quem domina quem. O que muda com a referência é o valor do HV (hipervolume) e a aparência dos
gráficos; por isso o ponto de referência do HV e a escala do eixo do custo são declarados
antes de rodar.

O ponto fraco é o que a regra supõe: os dois tempos valem em proporção. Reduzir qualquer um
deles pela metade reduz o custo na mesma medida, seja o tempo de treino, que se paga uma vez,
seja o de inferência, que se paga a cada registro. Quem considera a inferência mais
importante em um detector em operação tem motivo para querer pesos diferentes. O levantamento
citado também faz ressalvas ao produto ponderado, que eu preciso ler no texto antes de
relatar ([Marler 2004](https://doi.org/10.1007/s00158-003-0368-6)).

### Tempo total em um horizonte de uso

A terceira forma soma os dois tempos na mesma unidade: o treino acontece uma vez e a
inferência se repete N vezes, então o tempo total é o tempo de treino mais N vezes o tempo de
inferência. Um estudo recente de custo de modelos faz uma conta parecida, em energia: quantas
inferências igualam o custo do treino de um modelo
([Luccioni 2024](https://doi.org/10.1145/3630106.3658542)). Não é o tempo total usado como
objetivo de uma busca; é o mesmo raciocínio de somar um custo pago uma vez com outro pago a
cada uso.

É a única das três com significado físico: o resultado é um tempo, em segundos. O preço é o
parâmetro N. Com N pequeno o treino domina; com N grande, a inferência. Escolher N é escolher
o peso, e N depende de onde o detector vai operar: quantos fluxos ele classifica entre um
treino e o seguinte.

## Como cada regra se comporta: os tempos do meu artigo

Para ver as regras funcionando com números reais, usei a Tabela II do artigo do IWCMC 2026,
linhas com todos os atributos. Supus que o tempo de inferência da tabela é por registro; o
artigo não diz.

| Classificador | Tempo de treino (s) | Tempo de inferência (ms) | Média geométrica das razões, com a floresta aleatória como referência |
|---|---:|---:|---:|
| Floresta aleatória (RF) | 71,556 | 0,203 | 1,000 |
| XGBoost | 24,134 | 0,039 | 0,255 |
| MLP | 251,256 | 0,002 | 0,186 |

- **Pela média geométrica,** a MLP sai mais barata que a floresta aleatória (0,186 contra
  1,000): ela leva 3,5 vezes mais para treinar, mas é cerca de 100 vezes mais rápida na
  inferência. A ordem dos sete classificadores que têm tempo de treino na tabela é a mesma
  com qualquer um deles como referência. O tempo de inferência da MLP aparece no artigo com um
  algarismo só (0,002 ms), então o 0,186 tem mais casas do que a medida sustenta.
- **Pelo tempo total,** a resposta depende de N. A MLP e a floresta aleatória empatam em cerca
  de 894 mil registros classificados por treino. Abaixo disso a floresta aleatória custa
  menos; acima, a MLP.

Esses números são dos classificadores do artigo: um só dataset, outro pré-processamento,
outros modelos e outra máquina. A árvore de decisão sozinha não está na tabela. Servem para mostrar as regras, e não para prever o
resultado do Passo 7.

## A regra

**Custo de uma solução = raiz quadrada de (tempo de treino dividido pelo tempo de treino da
linha de base) vezes (tempo de inferência dividido pelo tempo de inferência da linha de
base).**

- **O modelo de comparação é a linha de base:** a árvore de decisão com os 3 atributos do
  Passo 6. É o mesmo para todos os classificadores; com um modelo de comparação por
  classificador, os custos de um e de outro não poderiam ser comparados. No meu artigo e no trabalho
  dos orientadores, o modelo de comparação é o que usa todos os atributos. Aqui eu uso a linha
  de base porque é contra ela que as soluções da 2ª passada são comparadas; como a ordem não
  depende dessa escolha, ela só muda a leitura do número.
- **Leitura direta:** a linha de base tem custo 1. Abaixo de 1 a solução é mais barata que
  ela; acima de 1, mais cara.
- **Sem unidade.** Os dois tempos pesam o mesmo, em proporção; esse peso igual é escolha
  minha.
- **Os dois tempos continuam relatados em separado,** como no artigo, com a redução percentual
  de cada um. O número único é só o que entra no NSGA-II.

A alternativa que eu levaria aos orientadores é o tempo total, se eles quiserem um custo em
segundos e tiverem um valor de N que represente o uso real do detector.

## O que esta regra não resolve

- **Na MLP, o custo distingue as seleções só pelo tempo de treino.** Com 3 atributos, toda MLP
  tem a mesma arquitetura (3 entradas, três camadas de 6 neurônios, 115 pesos), e o tempo de
  inferência não depende da seleção. Na medida de 17/12/2026 na máquina virtual, com 10
  seleções, a mediana do tempo de inferência foi de 0,264 a 0,287 µs por registro; entre
  repetições da mesma seleção, ele mudou até 17,2 %. O tempo de treino muda com o número de
  épocas até a parada antecipada: foi de 1,662 a 5,716 s, com 6 a 30 épocas, e mudou até 8,4 %
  entre repetições. Na busca com a MLP, o terceiro objetivo mede, na prática, quantas épocas a
  MLP leva para parar de melhorar. O custo continua separando a MLP da árvore, que era a
  comparação pedida em 17/12/2026. A revisão independente apontou este limite depois da minha validação. A
  primeira redação deste item dizia que a diferença de custo entre as seleções da MLP seria
  quase toda ruído; a medida mostrou que isso vale para a inferência, e não para o treino.
- **Na árvore, o custo distingue as seleções, com ruído conhecido.** As 135 seleções de 1 e de
  2 atributos foram medidas duas vezes no Passo 6, na busca de 08/12 e no complemento de
  17/12. A diferença entre as duas medidas teve mediana de 6,5 % no tempo de treino e de 2,6 %
  no de inferência. Pelo custo desta regra, a razão entre as duas medidas ficou entre 0,98 e
  1,13 em 90 % das seleções, e a ordem quase não mudou (correlação de postos de 0,990). Entre
  as 223 seleções de 3 atributos da busca, o tempo de treino foi de 0,044 a 0,888 s e o de
  inferência, de 0,082 a 0,476 µs por registro. Leitura: com a árvore, duas soluções com custos
  a menos de uns 10 % uma da outra não se distinguem.
- **O tempo de treino é medido uma vez por modelo,** no cenário A, pelo relógio. O comando
  `medir_tempo.py` mede, na máquina virtual, quanto ele varia de uma repetição para outra.
- **A fronteira final pede nova medida.** Por causa do ruído, os tempos das soluções da
  fronteira devem ser medidos de novo, com repetições, antes de qualquer conclusão sobre
  custo.
- **Pesos iguais são uma escolha.** Se os orientadores considerarem a inferência mais
  importante que o treino, a regra aceita pesos diferentes, mas eles teriam de ser definidos.
- **O custo é da máquina em que foi medido.** Vale para comparar soluções entre si, e não como
  número absoluto.

Cobertura: os artigos de Marler, Tan, Luccioni, Viegas e Yang chegaram a mim como um resumo
automático do texto completo, e não como o próprio texto; confira um número exato no artigo
antes de reutilizá-lo. O artigo de Fleming e Wallace eu li só pelo resumo. A busca foi
dirigida a esta pergunta e não é um levantamento completo da área.
