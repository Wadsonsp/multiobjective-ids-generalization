"""Random undersampling: sortear, sem reposição, parte dos registros da classe maior.

O que é
-------
Undersampling é diminuir a classe que tem mais registros até ela ficar do tamanho da menor.
"Random" quer dizer que os registros que ficam são escolhidos por sorteio, e não por alguma
regra. "1 para 1" quer dizer que, no fim, há um benigno para cada ataque.

Por que fazer
-------------
Os algoritmos de aprendizado são estatísticos: aprendem mais da classe que aparece mais.
Com 94 % de benigno, um modelo que responde sempre "benigno" já acerta 94 % e não detecta
nenhum ataque. Com 1 para 1, as duas classes pesam igual no treino.

Como é feito aqui (orientação de 04/12/2026)
--------------------------------------------
Dois sorteios, só nos arquivos de treino:
  1. dentro de cada dataset, a classe maior é sorteada até o tamanho da menor (1 para 1);
  2. os três datasets são igualados ao tamanho do menor deles, mantendo o 1 para 1.

O sorteio é ao acaso, sem cota por tipo de ataque: a composição dos ataques sorteados
acompanha a do treino. Por isso, a participação de cada tipo é mostrada em tabela e em
gráfico, e o que se espera de um sorteio ao acaso é calculado em `esperado_no_sorteio`.

Sortear em duas etapas, sem reposição, equivale a sortear uma vez só: cada registro da
classe tem a mesma chance de ficar. As duas etapas são mantidas para a demonstração seguir a
ordem que os orientadores descreveram.
"""
import numpy as np
from scipy.stats import hypergeom


def sortear(posicoes, quantos, gerador):
    """Escolhe `quantos` itens de `posicoes`, sem reposição. Devolve em ordem crescente.

    Se `quantos` é o total disponível, todos ficam e nenhum sorteio é feito.
    """
    posicoes = np.asarray(posicoes)
    if quantos > len(posicoes):
        raise ValueError(f'pedi {quantos} registros e só há {len(posicoes)}')
    if quantos == len(posicoes):
        return np.sort(posicoes)
    return np.sort(gerador.choice(posicoes, size=quantos, replace=False))


def um_para_um(ataque, gerador):
    """1º sorteio: dentro de um dataset, iguala benigno e ataque pelo tamanho da classe menor.

    `ataque` tem True ou False para cada registro do treino. Devolve as posições que ficam.
    """
    ataque = np.asarray(ataque, dtype=bool)
    benignos, ataques = np.flatnonzero(~ataque), np.flatnonzero(ataque)
    quantos = min(len(benignos), len(ataques))
    return np.sort(np.concatenate([sortear(benignos, quantos, gerador),
                                   sortear(ataques, quantos, gerador)]))


def igualar(ataque, posicoes, por_classe, gerador):
    """2º sorteio: das posições que ficaram no 1º, mantém `por_classe` benignos e ataques."""
    ataque = np.asarray(ataque, dtype=bool)
    posicoes = np.asarray(posicoes)
    benignos, ataques = posicoes[~ataque[posicoes]], posicoes[ataque[posicoes]]
    return np.sort(np.concatenate([sortear(benignos, por_classe, gerador),
                                   sortear(ataques, por_classe, gerador)]))


def esperado_no_sorteio(do_tipo, da_classe, sorteados, confianca=.95):
    """Quantos registros de um tipo se espera em um sorteio ao acaso dentro da classe.

    Em um sorteio sem reposição de `sorteados` registros entre `da_classe`, o número de
    registros de um tipo que tem `do_tipo` registros segue a distribuição hipergeométrica.
    Devolve (média, mínimo, máximo), onde mínimo e máximo delimitam o intervalo que contém o
    resultado com a `confianca` dada.

    >>> esperado_no_sorteio(50, 100, 100)
    (50.0, 50, 50)
    """
    media = sorteados * do_tipo / da_classe
    sobra = (1 - confianca) / 2
    minimo = int(hypergeom.ppf(sobra, da_classe, do_tipo, sorteados))
    maximo = int(hypergeom.ppf(1 - sobra, da_classe, do_tipo, sorteados))
    return float(media), minimo, maximo
