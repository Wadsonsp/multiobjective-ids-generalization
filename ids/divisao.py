"""Divisão estratificada de um dataset em treino, validação e teste.

Por que estratificar
--------------------
Estratificar é fazer o sorteio dentro de cada grupo (estrato), e não no dataset inteiro.
Aqui o estrato é o tipo do registro: "benign" ou o nome do tipo de ataque. Como o tipo já
diz se o registro é benigno ou ataque, estratificar pelo tipo garante as duas coisas ao
mesmo tempo. Os motivos:

1. Cada parte precisa ser uma miniatura do dataset. Se a validação tiver 80 % de benigno e
   o teste 90 %, a mesma seleção de atributos recebe notas diferentes só por causa da
   composição, e eu não consigo comparar as duas.

2. A validação guia a busca do NSGA-II e o teste dá o número final. Se a validação não se
   parece com o teste, a busca otimiza para uma coisa e o resultado final mede outra.

3. Os tipos raros somem em um sorteio simples. Um tipo com 15 registros tem cerca de 17 % de
   chance de ficar sem nenhum registro na validação ou no teste. Estratificando, cada tipo
   com 3 registros ou mais aparece nas três partes.

4. O sorteio continua aleatório, só que dentro de cada estrato, e usa a seed da
   configuração. Rodar de novo dá exatamente a mesma divisão.
"""
import numpy as np
from scipy.stats import hypergeom

PARTES = ('treino', 'validacao', 'teste')


def repartir(n, proporcoes):
    """Reparte n registros de um estrato nas partes, respeitando as proporções.

    Usa o método dos maiores restos: cada parte recebe a parte inteira da sua cota e as
    sobras vão para as maiores frações. Se o estrato tem ao menos um registro por parte,
    nenhuma parte fica vazia.

    >>> repartir(100, (.70, .15, .15))
    [70, 15, 15]
    >>> repartir(15, (.70, .15, .15))
    [11, 2, 2]
    >>> repartir(3, (.70, .15, .15))
    [1, 1, 1]
    """
    cotas = np.array(proporcoes, dtype=float) / sum(proporcoes) * n
    partes = np.floor(cotas + 1e-9).astype(int)
    restos = cotas - partes
    for _ in range(n - int(partes.sum())):
        maior = int(np.argmax(restos))   # no empate, a primeira parte (treino) recebe
        partes[maior] += 1
        restos[maior] = -1
    # Garantia para os estratos pequenos: ninguém fica vazio se há registros para todos.
    while n >= len(partes) and (partes == 0).any():
        partes[int(np.argmax(partes))] -= 1
        partes[int(np.argmin(partes))] += 1
    return partes.tolist()


def dividir_estratificado(estrato, proporcoes, seed):
    """Sorteia a parte de cada registro, estrato por estrato.

    `estrato` tem um valor por registro (aqui, o tipo). Devolve um vetor com 0 (treino),
    1 (validação) ou 2 (teste) para cada registro.
    """
    estrato = np.asarray(estrato)
    gerador = np.random.default_rng(seed)
    parte = np.empty(len(estrato), dtype=np.int8)
    # Os estratos são percorridos em ordem alfabética para o resultado não depender da ordem
    # em que os tipos aparecem no arquivo.
    for valor in sorted(set(estrato.tolist())):
        posicoes = np.flatnonzero(estrato == valor)
        posicoes = posicoes[gerador.permutation(len(posicoes))]   # embaralha dentro do estrato
        inicio = 0
        for codigo, quantos in enumerate(repartir(len(posicoes), proporcoes)):
            parte[posicoes[inicio:inicio + quantos]] = codigo
            inicio += quantos
    return parte


def chance_de_parte_vazia(n_do_tipo, tamanhos):
    """Chance de um tipo ficar sem registros na validação ou no teste em um sorteio simples.

    Serve só para mostrar o risco que a estratificação elimina. Em um sorteio simples, o
    número de registros do tipo que cai em cada parte segue a distribuição hipergeométrica.
    `tamanhos` = (treino, validação, teste).
    """
    treino, validacao, teste = (int(t) for t in tamanhos)
    total = treino + validacao + teste
    sem_validacao = hypergeom.pmf(0, total, n_do_tipo, validacao)
    sem_teste = hypergeom.pmf(0, total, n_do_tipo, teste)
    sem_os_dois = hypergeom.pmf(n_do_tipo, total, n_do_tipo, treino)   # todos no treino
    return float(sem_validacao + sem_teste - sem_os_dois)
