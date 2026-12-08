"""Leitura dos dados preparados e montagem dos cenários de treino.

Estas três funções nasceram no Passo 5 e vieram para cá sem mudança, para os passos seguintes
usarem exatamente a mesma leitura, os mesmos cenários e a mesma amostra do tempo de inferência
da linha de base.
"""
import numpy as np
import pyarrow.parquet as pq


def ler(caminho, atributos, extras=()):
    """Lê os atributos como uma matriz de números e as colunas extras como vetores."""
    tabela = pq.read_table(caminho, columns=atributos + list(extras))
    X = np.column_stack([tabela.column(nome).to_numpy() for nome in atributos])
    X = X.astype(np.float32, copy=False)
    resto = {nome: tabela.column(nome).to_numpy(zero_copy_only=False) for nome in extras}
    return X, resto


def montar_cenarios(datasets):
    """Cenário A com todos os datasets e um cenário para cada dataset deixado de fora."""
    cenarios = [{'id': 'A', 'treina_com': list(datasets), 'fica_de_fora': None}]
    for letra, fora in zip('BCDEFGHIJ', datasets):
        cenarios.append({'id': letra, 'treina_com': [d for d in datasets if d != fora],
                         'fica_de_fora': fora})
    return cenarios


def amostra_do_custo(validacoes, registros, seed):
    """Os registros usados para medir o tempo: partes iguais da validação de cada dataset.

    A mesma amostra, na mesma ordem, é usada para todos os modelos.
    """
    gerador = np.random.default_rng([seed, 5])
    por_dataset = registros // len(validacoes)
    partes = []
    for i, (X, _, _) in enumerate(validacoes.values()):
        quantos = min(len(X), por_dataset + (1 if i < registros % len(validacoes) else 0))
        partes.append(X[np.sort(gerador.choice(len(X), size=quantos, replace=False))])
    return np.ascontiguousarray(np.concatenate(partes))
