"""Passo 4: o treino balanceado fica em 1 para 1, com a mesma quantidade de cada dataset."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ids import configuracao
from ids.balanceamento import esperado_no_sorteio, igualar, sortear, um_para_um

RAIZ = Path(__file__).resolve().parents[1]


def carregar_passo(nome):
    caminho = RAIZ / 'passos' / nome / 'executar.py'
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_sortear_nao_repete_e_fica_com_todos_quando_pede_o_total():
    gerador = np.random.default_rng(42)
    posicoes = np.arange(10, 60)
    escolhidos = sortear(posicoes, 20, gerador)
    assert len(escolhidos) == len(set(escolhidos.tolist())) == 20
    assert set(escolhidos.tolist()) <= set(posicoes.tolist())
    assert (np.diff(escolhidos) > 0).all()                       # ordem crescente
    assert sortear(posicoes, 50, gerador).tolist() == posicoes.tolist()
    with pytest.raises(ValueError):
        sortear(posicoes, 51, gerador)


def test_um_para_um_usa_a_classe_menor_inteira():
    ataque = np.array([True] * 30 + [False] * 100)
    fica = um_para_um(ataque, np.random.default_rng(42))
    assert ataque[fica].sum() == 30 and (~ataque[fica]).sum() == 30
    assert set(np.flatnonzero(ataque).tolist()) <= set(fica.tolist())   # todos os ataques ficam
    # Com mais ataques do que benignos, quem fica inteiro é o benigno.
    fica = um_para_um(~ataque, np.random.default_rng(42))
    assert (~ataque)[fica].sum() == 30 and ataque[fica].sum() == 30


def test_igualar_mantem_o_um_para_um_e_so_usa_quem_passou_no_primeiro_sorteio():
    ataque = np.array([True] * 400 + [False] * 100)
    gerador = np.random.default_rng(42)
    etapa1 = um_para_um(ataque, gerador)
    fica = igualar(ataque, etapa1, 35, gerador)
    assert ataque[fica].sum() == 35 and (~ataque[fica]).sum() == 35
    assert set(fica.tolist()) <= set(etapa1.tolist())


def test_o_sorteio_repete_com_a_mesma_seed():
    ataque = np.array([True] * 400 + [False] * 100)
    a = um_para_um(ataque, np.random.default_rng([42, 0]))
    b = um_para_um(ataque, np.random.default_rng([42, 0]))
    c = um_para_um(ataque, np.random.default_rng([42, 1]))
    assert (a == b).all() and (a != c).any()


def test_esperado_no_sorteio():
    media, minimo, maximo = esperado_no_sorteio(500, 1000, 100)
    assert media == 50 and minimo < 50 < maximo and 38 <= minimo and maximo <= 62
    assert esperado_no_sorteio(15, 100, 100) == (15.0, 15, 15)   # sem sorteio, é exato
    # Um tipo raro pode ficar de fora: o mínimo esperado é zero.
    assert esperado_no_sorteio(11, 380_144, 25_988)[1] == 0


@pytest.fixture
def resultado(projeto_desigual, tmp_path):
    passo2 = carregar_passo('p02_limpeza')
    passo2.executar(projeto_desigual, tmp_path / 'p02', tmp_path / 'sem_passo_1.json')
    passo3 = carregar_passo('p03_divisao_70_15_15')
    passo3.executar(projeto_desigual, tmp_path / 'p03',
                    tmp_path / 'p02' / 'resultados' / 'p02_resumo.json')
    passo4 = carregar_passo('p04_treino_balanceado')
    resumo, tipos, verificacoes, falhas = passo4.executar(
        projeto_desigual, tmp_path / 'p04', tmp_path / 'p03' / 'resultados' / 'p03_resumo.json')
    return resumo, tipos, verificacoes, falhas, tmp_path, projeto_desigual


def test_tamanhos_das_etapas(resultado):
    resumo = resultado[0]
    # Treinos do Passo 3: A 140 benignos e 70 ataques; B 70 e 280; C 280 e 35.
    esperado = {'A': (210, 140, 70, 140), 'B': (350, 70, 280, 140), 'C': (315, 280, 35, 70)}
    for apelido, (treino, benignos, ataques, etapa1) in esperado.items():
        r = resumo['datasets'][apelido]
        assert (r['treino_registros'], r['treino_benignos'], r['treino_ataques']) == (
            treino, benignos, ataques)
        assert r['etapa1_registros'] == etapa1
        assert (r['balanceado_benignos'], r['balanceado_ataques']) == (35, 35)
    assert resumo['por_classe_em_cada_dataset'] == 35
    assert resumo['total_registros'] == 210
    assert (resumo['total_benignos'], resumo['total_ataques']) == (105, 105)
    assert resumo['dataset_que_define_o_tamanho'] == 'C'
    assert resumo['classe_que_define_o_tamanho'] == 'ataque'


def test_tabela_de_tipos(resultado):
    tipos = resultado[1]
    de = lambda apelido: {t['tipo']: t for t in tipos if t['dataset'] == apelido}  # noqa: E731
    # No C, os 35 ataques do treino entram todos: nada é sorteado.
    assert {nome: t['no_treino_balanceado'] for nome, t in de('C').items()} == {
        'grande': 28, 'raro': 7}
    for apelido in ('A', 'B', 'C'):
        assert sum(t['no_treino_balanceado'] for t in de(apelido).values()) == 35
        for t in de(apelido).values():
            assert t['no_treino_balanceado'] <= t['no_treino']
    # No B, 35 de 280 ataques: o esperado para "grande" (210 de 280) é 26,2.
    assert de('B')['grande']['esperado_ao_acaso'] == pytest.approx(26.2, abs=.05)


def test_arquivo_do_treino_balanceado(resultado):
    config = configuracao.carregar(resultado[5])
    pasta = Path(config['dados']['pasta'])
    treino = pd.read_parquet(pasta / 'p04_treino_balanceado' / 'treino.parquet')
    assert len(treino) == 210
    assert list(treino.columns)[-4:] == ['ataque', 'tipo', 'copias', 'dataset']
    assert treino.groupby(['dataset', 'ataque']).size().tolist() == [35] * 6
    for apelido in ('A', 'B', 'C'):
        do_dataset = treino[treino['dataset'] == apelido]
        origem = pd.read_parquet(pasta / 'p03_divisao' / apelido / 'treino.parquet')
        assert do_dataset['IN_BYTES'].is_unique
        assert set(do_dataset['IN_BYTES']) <= set(origem['IN_BYTES'])
        for parte in ('validacao', 'teste'):
            outra = pd.read_parquet(pasta / 'p03_divisao' / apelido / f'{parte}.parquet')
            assert not set(do_dataset['IN_BYTES']) & set(outra['IN_BYTES'])
    # A validação e o teste do Passo 3 continuam como estavam.
    assert len(pd.read_parquet(pasta / 'p03_divisao' / 'B' / 'validacao.parquet')) == 75


def test_verificacoes_e_figuras(resultado):
    _, _, verificacoes, falhas, pasta, _ = resultado
    assert falhas == []
    assert all(v['situacao'] == 'ok' for v in verificacoes)
    for nome in ('p04_resumo.json', 'p04_resumo.csv', 'p04_tipos_de_ataque.csv',
                 'p04_verificacoes.json'):
        assert (pasta / 'p04' / 'resultados' / nome).stat().st_size > 0
    for nome in ('p04_a_etapas_do_balanceamento', 'p04_b_treino_balanceado',
                 'p04_c_tipos_de_ataque_no_treino_balanceado'):
        assert (pasta / 'p04' / 'figuras' / f'{nome}.png').stat().st_size > 0
