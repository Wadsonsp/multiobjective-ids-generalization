"""Passo 7, preparação: o diagnóstico dos dados (registros distintos e valores extremos)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ids.arquivos import ler_json
from test_p06_nsga2 import preparado, rodar  # noqa: F401

PASSO = Path(__file__).resolve().parents[1] / 'passos' / 'p07_nsga2_2a_passada'


@pytest.fixture(scope='module')
def diagnostico():
    spec = importlib.util.spec_from_file_location('p07_diagnostico',
                                                  PASSO / 'diagnostico_dos_dados.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_a_contagem_dos_distintos_bate_com_a_do_numpy(diagnostico):
    sorteio = np.random.default_rng(3)
    X = sorteio.integers(0, 4, size=(5000, 3)).astype(np.float32)
    assert diagnostico.contar_distintos(X) == len(np.unique(X, axis=0)) == 64
    assert diagnostico.contar_distintos(X[:, :2]) == 16
    assert diagnostico.contar_distintos(X[:, 0]) == 4          # um atributo só, como vetor
    assert diagnostico.contar_distintos(X[:, [1]]) == 4        # e como matriz de uma coluna
    assert diagnostico.contar_distintos(X[:0]) == 0
    assert diagnostico.contar_distintos(np.zeros((7, 2), dtype=np.float32)) == 1
    # Linhas que só diferem na última coluna contam como diferentes.
    assert diagnostico.contar_distintos(np.array([[1, 2, 3], [1, 2, 4], [1, 2, 3]])) == 2
    # Valores enormes em precisão simples não atrapalham a contagem.
    enorme = np.array([1e20, 2e20, 1e20, 3e37], dtype=np.float32)
    assert diagnostico.contar_distintos(enorme) == 3


def test_as_selecoes_do_diagnostico(diagnostico):
    base = np.zeros(37, dtype=bool)
    base[[2, 9, 30]] = True
    pares = diagnostico.selecoes_do_diagnostico(37, base, 42)
    quantidades = [int(mascara.sum()) for _, mascara in pares]
    # Todas as de 1 atributo, a da linha de base, 30 de 2, 30 de 3, 2 de 5, 10, 16 e 20, e todos.
    assert quantidades == [1] * 37 + [3] + [2] * 30 + [3] * 30 + [5] * 2 + [10] * 2 + [16] * 2 + [
        20] * 2 + [37]
    assert pares[37][0] == 'atributos da linha de base' and np.array_equal(pares[37][1], base)
    assert len({tuple(mascara) for _, mascara in pares}) == len(pares)
    # Cada atributo aparece sozinho uma vez, na ordem.
    assert [int(np.flatnonzero(mascara)[0]) for _, mascara in pares[:37]] == list(range(37))
    de_novo = diagnostico.selecoes_do_diagnostico(37, base, 42)
    assert all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(pares, de_novo))
    # Com poucos atributos: todas as que existem, sem repetir e sem travar.
    poucos = diagnostico.selecoes_do_diagnostico(4, np.array([1, 1, 0, 0], dtype=bool), 42)
    assert [int(m.sum()) for _, m in poucos] == [1] * 4 + [2] + [2] * 5 + [3] * 4 + [4]
    assert len({tuple(m) for _, m in poucos}) == len(poucos)


def test_o_diagnostico_de_um_atributo_com_poucos_valores_extremos(diagnostico):
    """Dez valores de 1e20 entre 200 mil: o estouro e o que a padronização faz com o resto."""
    sorteio = np.random.default_rng(1)
    comum = sorteio.integers(0, 2000, size=200_000).astype(np.float32)
    com_extremos = comum.copy()
    com_extremos[:10] = 1e20
    validacao = sorteio.integers(0, 2000, size=50_000).astype(np.float32)

    sem = diagnostico.diagnostico_do_atributo('COMUM', 1, comum, validacao)
    assert sem['acima_do_limite_no_treino'] == 0 and sem['maximo'] == 1999.0
    assert sem['distintos_no_treino'] == sem['distintos_no_treino_depois_da_padronizacao'] == 2000
    assert sem['parte_que_sobra_depois_da_padronizacao'] == 1.0
    assert sem['maior_valor_padronizado_no_treino'] < 2
    assert sem['nao_finitos_na_validacao_depois_da_padronizacao'] == 0

    com = diagnostico.diagnostico_do_atributo('EXTREMOS', 2, com_extremos, validacao)
    assert com['acima_do_limite_no_treino'] == 10 and com['acima_do_limite_na_validacao'] == 0
    assert com['maximo'] == pytest.approx(1e20, rel=1e-6) and com['maximo_na_validacao'] == 1999.0
    assert com['percentil_99_9_no_treino'] < 2000
    assert com['distintos_no_treino'] == 2001
    # A padronização espreme os 2.000 valores comuns em pouquíssimos valores distintos.
    assert com['distintos_no_treino_depois_da_padronizacao'] < 50
    assert com['parte_que_sobra_depois_da_padronizacao'] < 0.05
    assert com['maior_valor_padronizado_no_treino'] > 100

    # Treino com valores entre 0 e 1 e validação com um valor perto do máximo da precisão
    # simples: dividir pelo desvio do treino, menor que 1, passa do máximo e dá infinito.
    pequeno = sorteio.random(200_000).astype(np.float32)
    validacao_enorme = sorteio.random(50_000).astype(np.float32)
    validacao_enorme[0] = 3e38
    estoura = diagnostico.diagnostico_do_atributo('SO_NA_VALIDACAO', 3, pequeno, validacao_enorme)
    assert estoura['acima_do_limite_na_validacao'] == 1 and estoura['acima_do_limite_no_treino'] == 0
    assert estoura['nao_finitos_na_validacao_depois_da_padronizacao'] == 1
    # Com o treino na casa dos milhares, o mesmo valor ainda cabe depois da divisão.
    validacao_enorme = validacao.copy()
    validacao_enorme[0] = 3e38
    cabe = diagnostico.diagnostico_do_atributo('CABE', 4, comum, validacao_enorme)
    assert cabe['acima_do_limite_na_validacao'] == 1
    assert cabe['nao_finitos_na_validacao_depois_da_padronizacao'] == 0


def test_o_diagnostico_roda_e_grava_os_tres_arquivos(preparado, diagnostico, capsys):
    rodar(preparado)
    pasta = preparado['pasta'] / 'p07'
    resumo, linhas, dos_atributos = diagnostico.executar(preparado['config'], pasta,
                                                        preparado['pasta'] / 'p06')
    total = resumo['atributos']
    assert len(dos_atributos) == total and [a['numero'] for a in dos_atributos] == list(
        range(1, total + 1))
    conjuntos = list(resumo['registros'])
    assert conjuntos[0] == 'treino balanceado' and conjuntos[-1] == (
        'amostra da medida de inferência')
    da_validacao = [c for c in conjuntos if c.startswith('validação de ')]
    assert len(da_validacao) == 3
    assert resumo['registros_da_validacao'] == sum(resumo['registros'][c] for c in da_validacao)
    # Uma linha por seleção e por conjunto, com contagens coerentes.
    assert len(linhas) == resumo['selecoes_contadas'] * len(conjuntos)
    for linha in linhas:
        assert 1 <= linha['distintos'] <= linha['registros'] == resumo['registros'][
            linha['conjunto']]
        assert linha['parte_distinta'] == linha['distintos'] / linha['registros']
        assert len(linha['nomes'].split()) == linha['atributos'] == linha['mascara'].count('1')
    # Acrescentar atributos nunca diminui o número de registros distintos.
    for conjunto in conjuntos:
        do_conjunto = {l['mascara']: l for l in linhas if l['conjunto'] == conjunto}
        todos = do_conjunto['1' * total]['distintos']
        assert all(l['distintos'] <= todos for l in do_conjunto.values())
    # O resumo por quantidade, refeito a partir das linhas.
    for quantos, d in resumo['distintos_por_quantidade_de_atributos'].items():
        partes = []
        for rotulo in dict.fromkeys(l['selecao'] for l in linhas if l['atributos'] == int(quantos)):
            dela = [l for l in linhas if l['selecao'] == rotulo and l['conjunto'] in da_validacao]
            partes.append(sum(l['distintos'] for l in dela) / sum(l['registros'] for l in dela))
        assert d['selecoes'] == len(partes)
        assert d['menor_parte_distinta'] == pytest.approx(min(partes))
        assert d['parte_distinta_mediana'] == pytest.approx(np.median(partes))
        assert d['maior_parte_distinta'] == pytest.approx(max(partes))
    assert resumo['distintos_por_quantidade_de_atributos']['1']['selecoes'] == total
    # Os arquivos gravados são os devolvidos.
    resultados = pasta / 'resultados'
    assert ler_json(resultados / 'p07_diagnostico_resumo.json') == resumo
    assert len(pd.read_csv(resultados / 'p07_diagnostico_selecoes.csv')) == len(linhas)
    gravados = pd.read_csv(resultados / 'p07_diagnostico_atributos.csv')
    assert list(gravados['atributo']) == [a['atributo'] for a in dos_atributos]
    # Os dados de brinquedo não têm valores enormes.
    assert resumo['atributos_com_valor_acima_do_limite'] == []
    assert resumo['atributos_com_nao_finitos_depois_da_padronizacao'] == []
    tela = capsys.readouterr().out
    assert '1. Registros distintos na validação' in tela and '2. Valores extremos' in tela
    assert 'nenhum' in tela
    # O conjunto de teste não é lido: o script não tem nenhuma referência a ele.
    assert 'teste.parquet' not in (PASSO / 'diagnostico_dos_dados.py').read_text(encoding='utf-8')
