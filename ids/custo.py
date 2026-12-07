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
