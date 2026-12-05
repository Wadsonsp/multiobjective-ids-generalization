"""Passo 3: a divisão estratificada mantém a composição e não repete registros."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ids import configuracao
from ids.divisao import chance_de_parte_vazia, dividir_estratificado, repartir

RAIZ = Path(__file__).resolve().parents[1]
P = (.70, .15, .15)


def carregar_passo(nome):
    caminho = RAIZ / 'passos' / nome / 'executar.py'
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_repartir_segue_as_proporcoes_e_nao_perde_registros():
    assert repartir(100, P) == [70, 15, 15]
    assert repartir(200, P) == [140, 30, 30]
    assert repartir(25, P) == [17, 4, 4]
    assert repartir(15, P) == [11, 2, 2]
    for n in range(0, 200):
        assert sum(repartir(n, P)) == n


def test_repartir_nao_deixa_parte_vazia_quando_ha_registros_para_todas():
    for n in range(3, 60):
        assert min(repartir(n, P)) >= 1
    assert repartir(1, P) == [1, 0, 0]


def test_dividir_estratificado_respeita_cada_estrato_e_repete_com_a_mesma_seed():
    estrato = np.array(['benign'] * 200 + ['grande'] * 60 + ['raro'] * 15, dtype=object)
    parte = dividir_estratificado(estrato, P, seed=42)
    for nome, esperado in (('benign', [140, 30, 30]), ('grande', [42, 9, 9]), ('raro', [11, 2, 2])):
        assert np.bincount(parte[estrato == nome], minlength=3).tolist() == esperado
    assert (parte == dividir_estratificado(estrato, P, seed=42)).all()
    assert (parte != dividir_estratificado(estrato, P, seed=7)).any()


def test_chance_de_parte_vazia_no_sorteio_simples():
    # Com 15 registros em um dataset grande: cerca de 2 x 0,85^15 = 0,175, menos a sobreposição.
    assert chance_de_parte_vazia(15, (700_000, 150_000, 150_000)) == pytest.approx(.170, abs=.002)
    assert chance_de_parte_vazia(1000, (700_000, 150_000, 150_000)) < 1e-9


@pytest.fixture
def resultado(projeto_medio, tmp_path):
    passo2 = carregar_passo('p02_limpeza')
    passo2.executar(projeto_medio, tmp_path / 'p02', tmp_path / 'sem_passo_1.json')
    passo3 = carregar_passo('p03_divisao_70_15_15')
    resumos, tipos, verificacoes, falhas = passo3.executar(
        projeto_medio, tmp_path / 'p03', tmp_path / 'p02' / 'resultados' / 'p02_resumo.json')
    return resumos, tipos, verificacoes, falhas, tmp_path, projeto_medio


def test_tamanho_e_composicao_das_partes(resultado):
    for r in resultado[0].values():
        assert (r['treino_registros'], r['validacao_registros'], r['teste_registros']) == (210, 45, 45)
        assert (r['treino_benignos'], r['validacao_benignos'], r['teste_benignos']) == (140, 30, 30)
        assert r['registros_em_duas_partes'] == 0
    raro = next(t for t in resultado[1] if t['dataset'] == 'A' and t['tipo'] == 'raro')
    assert (raro['treino'], raro['validacao'], raro['teste']) == (11, 2, 2)
    assert raro['chance_de_parte_vazia_no_sorteio_simples'] > .1


def test_arquivos_das_partes(resultado):
    config = configuracao.carregar(resultado[5])
    pasta = Path(config['dados']['pasta'])
    limpo = pd.read_parquet(pasta / 'p02_limpo' / 'A.parquet')
    partes = [pd.read_parquet(pasta / 'p03_divisao' / 'A' / f'{nome}.parquet')
              for nome in ('treino', 'validacao', 'teste')]
    assert [len(p) for p in partes] == [210, 45, 45]
    juntas = pd.concat(partes)
    assert list(juntas.columns) == list(limpo.columns)
    # Todos os registros do dataset limpo aparecem, cada um uma única vez.
    assert sorted(juntas['IN_BYTES'].tolist()) == sorted(limpo['IN_BYTES'].tolist())
    assert juntas['IN_BYTES'].is_unique


def test_verificacoes_e_figuras(resultado):
    _, _, verificacoes, falhas, pasta, _ = resultado
    assert falhas == []
    assert all(v['situacao'] == 'ok' for v in verificacoes)
    for nome in ('p03_resumo.json', 'p03_resumo.csv', 'p03_tipos_por_parte.csv',
                 'p03_verificacoes.json'):
        assert (pasta / 'p03' / 'resultados' / nome).stat().st_size > 0
    for nome in ('p03_a_partes', 'p03_b_tipos_por_parte', 'p03_c_por_que_estratificar'):
        assert (pasta / 'p03' / 'figuras' / f'{nome}.png').stat().st_size > 0
