"""Passo 2: a limpeza retira cópias e conflitos e grava um arquivo sem nenhum dos dois."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ids import configuracao
from ids.limpeza import planejar

RAIZ = Path(__file__).resolve().parents[1]


def carregar_passo(nome):
    caminho = RAIZ / 'passos' / nome / 'executar.py'
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_planejar_escolhe_um_por_grupo_e_retira_conflitos():
    nomes = ['dos', 'ddos', 'benign', 'x', 'b', 'a']
    posto = np.argsort(np.argsort(nomes))
    # grupo 1: três ataques (dos, ddos, ddos); grupo 2: duas cópias benignas;
    # grupo 3: conflito (ataque e benigno); grupo 5: empate entre os tipos "b" e "a".
    assinatura = np.array([1, 1, 1, 2, 2, 3, 3, 5, 5], dtype=np.uint64)
    ataque = np.array([1, 1, 1, 0, 0, 1, 0, 1, 1], dtype=bool)
    tipo = np.array([0, 1, 1, 2, 2, 3, 2, 4, 5], dtype=np.int16)
    plano = planejar(assinatura, ataque, tipo, posto)
    assert plano['manter'].tolist() == [0, 3, 7]
    assert plano['copias'].tolist() == [3, 2, 2]
    assert [nomes[i] for i in plano['tipo']] == ['ddos', 'benign', 'a']
    c = plano['contagens']
    assert (c['benignos_sem_copias'], c['ataques_sem_copias'], c['grupos_em_conflito']) == (2, 3, 1)
    assert c['registros_originais_em_conflito'] == 2 and c['maior_grupo_de_copias'] == 3


@pytest.fixture
def resultado(projeto, tmp_path):
    passo1 = carregar_passo('p01_retrato_dos_datasets')
    passo1.executar(projeto, tmp_path / 'p01')
    passo2 = carregar_passo('p02_limpeza')
    resumos, tipos, verificacoes, falhas = passo2.executar(
        projeto, tmp_path / 'p02', tmp_path / 'p01' / 'resultados' / 'p01_resumo.json')
    return resumos, tipos, verificacoes, falhas, tmp_path


def test_contagens_da_limpeza(resultado):
    resumos = resultado[0]
    a = resumos['A']
    assert (a['registros_antes'], a['registros_sem_copias'], a['copias_retiradas']) == (7, 6, 1)
    assert (a['grupos_em_conflito'], a['conflitos_retirados']) == (1, 2)
    assert (a['registros_depois'], a['benignos_depois'], a['ataques_depois']) == (4, 2, 2)
    assert a['maior_grupo_de_copias'] == 2
    for apelido in ('B', 'C'):
        r = resumos[apelido]
        assert (r['registros_antes'], r['registros_depois'], r['copias_retiradas']) == (4, 4, 0)


def test_arquivo_limpo(resultado, projeto):
    config = configuracao.carregar(projeto)
    limpo = pd.read_parquet(Path(config['dados']['pasta']) / 'p02_limpo' / 'A.parquet')
    assert list(limpo.columns) == ['PROTOCOL', 'IN_BYTES', 'OUT_BYTES', 'TCP_FLAGS',
                                   'ataque', 'tipo', 'copias']
    assert limpo['IN_BYTES'].tolist() == [100.0, 101.0, 50.0, 51.0]
    assert limpo['ataque'].tolist() == [0, 0, 1, 1]
    assert limpo['tipo'].tolist() == ['benign', 'benign', 'exploits', 'fuzzers']
    assert limpo['copias'].tolist() == [2, 1, 1, 1]
    assert str(limpo['IN_BYTES'].dtype) == 'float32'


def test_tipos_antes_e_depois(resultado):
    tipos = {(t['dataset'], t['tipo']): t for t in resultado[1]}
    exploits = tipos[('A', 'exploits')]
    # Antes: 2 dos 3 ataques. Depois: o exploits em conflito saiu; sobra 1 de 2 ataques.
    assert (exploits['registros_antes'], exploits['registros_depois']) == (2, 1)
    assert exploits['parte_dos_ataques_antes'] == pytest.approx(2 / 3, abs=1e-6)
    assert exploits['parte_dos_ataques_depois'] == pytest.approx(.5)


def test_verificacoes_e_arquivos(resultado):
    _, _, verificacoes, falhas, pasta = resultado
    assert falhas == []
    assert all(v['situacao'] == 'ok' for v in verificacoes)
    for nome in ('p02_resumo.json', 'p02_resumo.csv', 'p02_tipos_de_ataque.csv',
                 'p02_verificacoes.json'):
        assert (pasta / 'p02' / 'resultados' / nome).stat().st_size > 0
    for nome in ('p02_a_antes_e_depois', 'p02_b_tipos_de_ataque_antes_e_depois'):
        assert (pasta / 'p02' / 'figuras' / f'{nome}.png').stat().st_size > 0
