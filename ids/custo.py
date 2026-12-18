"""Custo computacional: tempo de inferência por registro.

O que é medido: quanto tempo o modelo, já treinado, leva para classificar um registro. É o
custo que importa em um IDS em operação, onde cada fluxo de rede precisa de uma resposta.

Como é medido:
  - sempre os mesmos registros, na mesma ordem, para todos os modelos;
  - os registros são classificados em lotes, como chegariam em operação;
  - antes de medir, o modelo roda algumas vezes sem contar (aquecimento);
  - a medida é repetida, e fica a mediana, que não se abala com uma repetição lenta.

O tempo depende da máquina. Por isso só se comparam tempos medidos na mesma máquina, e o
resultado vai em microssegundos por registro (1 microssegundo = 1 milionésimo de segundo).
"""
import time

import numpy as np


def custo_relativo(treino, inferencia, treino_da_base, inferencia_da_base):
    """O custo de uma solução em relação à linha de base, em um número só.

    É a raiz quadrada do produto de duas razões: o tempo de treino dividido pelo da linha de
    base e o tempo de inferência dividido pelo da linha de base (média geométrica das duas
    razões). A linha de base tem custo 1; abaixo de 1, a solução é mais barata que ela.
    A regra, as fontes e os limites estão em passos/p07_nsga2_2a_passada/REGRA_DO_CUSTO.md.
    """
    if min(treino, inferencia) < 0 or min(treino_da_base, inferencia_da_base) <= 0:
        raise ValueError('Os tempos da linha de base precisam ser positivos, e os da solução, '
                         'não negativos.')
    return float(np.sqrt((treino / treino_da_base) * (inferencia / inferencia_da_base)))


def tempo_de_inferencia(modelo, X, lote=4096, aquecimentos=2, repeticoes=7):
    """Devolve a mediana, o mínimo e o máximo do tempo por registro, em microssegundos."""
    def uma_passada():
        inicio = time.perf_counter()
        for comeco in range(0, len(X), lote):
            modelo.predict(X[comeco:comeco + lote])
        return time.perf_counter() - inicio

    for _ in range(aquecimentos):
        uma_passada()
    por_registro = np.array([uma_passada() for _ in range(repeticoes)]) / len(X) * 1e6
    return {'registros': int(len(X)), 'lote': int(lote), 'repeticoes': int(repeticoes),
            'mediana_us': float(np.median(por_registro)), 'minimo_us': float(por_registro.min()),
            'maximo_us': float(por_registro.max())}
