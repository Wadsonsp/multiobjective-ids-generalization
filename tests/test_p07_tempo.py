"""Passo 7, preparação: a medida do tempo de treino e de inferência da árvore e da MLP.

O teste de integração roda os Passos 2 a 6 em datasets de brinquedo e depois a medida. Ele
confere que a linha de base é a solução escolhida no Passo 6, que as seleções medidas têm a
mesma quantidade de atributos, que o erro da linha de base se repete e que o conjunto de
teste não é lido.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ids import cenarios
from ids.arquivos import ler_json
from test_p06_nsga2 import _csv, preparado, rodar  # noqa: F401

RAIZ = Path(__file__).resolve().parents[1]
PASSO = RAIZ / 'passos' / 'p07_nsga2_2a_passada'


@pytest.fixture(scope='module')
def medir():
    spec = importlib.util.spec_from_file_location('p07_medir_tempo', PASSO / 'medir_tempo.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_as_selecoes_medidas_tem_a_mesma_quantidade_e_nao_se_repetem(medir):
    base = np.array([1, 0, 1, 0, 0, 1, 0, 0], dtype=bool)
    mascaras = medir.selecoes_medidas(base, 8, 4, seed=42)
    assert len(mascaras) == 5 and np.array_equal(mascaras[0], base)
    assert all(m.sum() == 3 and len(m) == 8 for m in mascaras)
    assert len({tuple(m) for m in mascaras}) == 5
    # Com a mesma seed, o sorteio é o mesmo.
    de_novo = medir.selecoes_medidas(base, 8, 4, seed=42)
    assert all(np.array_equal(a, b) for a, b in zip(mascaras, de_novo))


def test_variacao(medir):
    assert medir.variacao([2, 2, 2]) == 0
    assert medir.variacao([1, 2, 3]) == pytest.approx(1.0)       # (3 − 1) / 2
    assert medir.variacao([10, 11]) == pytest.approx(1 / 10.5)
    # Tempo pequeno demais para o relógio: sem divisão por zero.
    assert medir.variacao([0, 0, 0.001]) is None
    assert medir.razao(3, 0) is None and medir.razao(3, 2) == 1.5
    assert medir.maior([None, .2, .1]) == .2 and medir.maior([None]) is None
    with pytest.raises(ValueError, match='Não há'):
        medir.selecoes_medidas(np.array([1, 1, 0], dtype=bool), 3, 3, seed=42)


def test_a_medida_usa_a_linha_de_base_do_passo6_e_nao_le_o_teste(preparado, medir, monkeypatch):
    rodar(preparado)
    lidos = []
    original = cenarios.pq.read_table
    monkeypatch.setattr(cenarios.pq, 'read_table',
                        lambda caminho, *a, **k: (lidos.append(str(caminho)),
                                                  original(caminho, *a, **k))[1])
    pasta = preparado['pasta'] / 'p07'
    resumo, medidas = medir.executar(preparado['config'], pasta, preparado['pasta'] / 'p06',
                                     repeticoes=2, outras=1)

    assert lidos and not any('teste' in Path(c).name for c in lidos)
    escolhida = ler_json(preparado['pasta'] / 'p06' / 'resultados' / 'arvore'
                         / 'p06_resumo.json')['escolhida']
    assert resumo['linha_de_base']['mascara'] == escolhida['mascara']
    assert resumo['atributos_por_selecao'] == escolhida['atributos']
    assert resumo['o_erro_da_linha_de_base_se_repete'] is True
    assert resumo['por_classificador']['arvore']['erro_da_linha_de_base'] == escolhida['erro']

    # 2 classificadores × 2 seleções × 2 repetições
    assert len(medidas) == 8
    assert {m['classificador'] for m in medidas} == {'arvore', 'mlp'}
    assert {m['selecao'] for m in medidas} == {'atributos da linha de base', 'sorteada 1'}
    assert all(m['atributos'] == escolhida['atributos'] for m in medidas)
    for m in medidas:
        assert m['segundos_de_treino'] >= 0 and m['inferencia_mediana_us'] > 0
        # A generalização é medida só na primeira repetição de cada seleção.
        assert (m['segundos_da_generalizacao'] is not None) == (m['repeticao'] == 1)

    # O erro não depende da repetição: mesma seed, mesmo modelo.
    for nome in ('arvore', 'mlp'):
        assert resumo['por_classificador'][nome]['o_erro_se_repete_entre_repeticoes'] is True
        for rotulo in ('atributos da linha de base', 'sorteada 1'):
            erros = {m['erro'] for m in medidas
                     if m['classificador'] == nome and m['selecao'] == rotulo}
            assert len(erros) == 1

    # As razões entre a MLP e a árvore, refeitas a partir das linhas gravadas.
    gravadas = _csv(pasta / 'resultados' / 'p07_tempo.csv')
    assert len(gravadas) == 8
    base = gravadas[gravadas['selecao'] == 'atributos da linha de base']
    mediana = base.groupby('classificador')[['segundos_de_treino',
                                             'inferencia_mediana_us']].median()
    razao = resumo['mlp_sobre_arvore']
    assert razao['inferencia'] == pytest.approx(
        mediana.loc['mlp', 'inferencia_mediana_us']
        / mediana.loc['arvore', 'inferencia_mediana_us'])
    if mediana.loc['arvore', 'segundos_de_treino'] > 0:
        assert razao['treino'] == pytest.approx(mediana.loc['mlp', 'segundos_de_treino']
                                                / mediana.loc['arvore', 'segundos_de_treino'])
    else:
        assert razao['treino'] is None
    assert resumo['maquina']['processadores'] >= 1
    assert resumo['por_classificador']['mlp']['epocas']
    assert ler_json(pasta / 'resultados' / 'p07_tempo_resumo.json')['selecoes_medidas'] == 2


def test_a_medida_nao_comeca_se_a_1a_passada_for_de_outra_seed(preparado, medir):
    rodar(preparado)
    caminho = preparado['pasta'] / 'p06' / 'resultados' / 'arvore' / 'p06_resumo.json'
    resumo = ler_json(caminho)
    resumo['seed'] += 1
    from ids.arquivos import salvar_json
    salvar_json(caminho, resumo)
    with pytest.raises(SystemExit, match='Nada foi medido'):
        medir.executar(preparado['config'], preparado['pasta'] / 'p07',
                       preparado['pasta'] / 'p06')
    assert not (preparado['pasta'] / 'p07' / 'resultados').exists()
