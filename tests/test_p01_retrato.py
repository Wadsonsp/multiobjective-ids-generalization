"""Passo 1: as contagens do retrato batem com datasets de composição conhecida."""
import importlib.util
from pathlib import Path

import pytest

from ids import configuracao, dados
from ids.arquivos import ler_json
from ids.texto import br, milhar, pct

RAIZ = Path(__file__).resolve().parents[1]


def carregar_passo(nome):
    caminho = RAIZ / 'passos' / nome / 'executar.py'
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture
def resultado(projeto, tmp_path):
    passo = carregar_passo('p01_retrato_dos_datasets')
    retrato, verificacoes, falhas = passo.executar(projeto, tmp_path / 'saida')
    return retrato, verificacoes, falhas, tmp_path / 'saida'


def test_formatacao_de_numeros():
    assert milhar(1986745) == '1.986.745'
    assert br(0.96221) == '0,962'
    assert pct(1, 4) == '25,0 %'
    assert pct(1, 0) == '0,0 %'


def test_atributos_sao_as_colunas_numericas_comuns(projeto):
    config = configuracao.carregar(projeto)
    atributos, colunas = dados.descrever_colunas(config)
    assert atributos == ['PROTOCOL', 'IN_BYTES', 'OUT_BYTES', 'TCP_FLAGS']
    papel = {linha['coluna']: linha['papel'] for linha in colunas}
    assert papel['Attack'] == 'rótulo' and papel['Label'] == 'rótulo'
    assert papel['L4_SRC_PORT'] == 'fora dos atributos (configuração)'
    assert papel['MIN_TTL'] == 'fora dos atributos (configuração)'
    assert papel['SO_NESTE_DATASET'] == 'fora dos atributos (não existe nos três datasets)'


def test_contagens_por_dataset(resultado):
    datasets = resultado[0]['datasets']
    a, b, c = datasets['A'], datasets['B'], datasets['C']
    assert (a['registros'], a['benignos'], a['ataques'], a['tipos_de_ataque']) == (7, 4, 3, 2)
    assert (a['vetores_distintos'], a['copias_repetidas']) == (5, 2)
    assert (a['grupos_em_conflito'], a['registros_em_conflito']) == (1, 2)
    assert (a['vetores_distintos_benignos'], a['vetores_distintos_ataques']) == (3, 3)
    assert (a['benignos_em_conflito'], a['ataques_em_conflito']) == (1, 1)
    assert (b['registros_no_arquivo'], b['registros_invalidos'], b['registros']) == (6, 2, 4)
    assert (b['benignos'], b['ataques'], b['copias_repetidas']) == (2, 2, 0)
    assert b['discordancias_entre_rotulos'] == 1
    assert (c['registros'], c['benignos'], c['ataques']) == (4, 2, 2)
    assert a['discordancias_entre_rotulos'] == c['discordancias_entre_rotulos'] == 0


def test_tipos_de_ataque_sao_comparados_sem_maiusculas_nem_espacos(resultado):
    retrato = resultado[0]
    assert retrato['presenca'] == {'exploits': 2, 'fuzzers': 1, 'dos': 2, 'infilteration': 1}
    exploits_a = next(t for t in retrato['tipos']
                      if t['dataset'] == 'A' and t['tipo'] == 'exploits')
    assert exploits_a['registros'] == 2 and exploits_a['em_quantos_datasets'] == 2
    assert exploits_a['vetores_distintos'] == 2 and exploits_a['registros_em_conflito'] == 1


def test_quem_esta_nos_grupos_em_conflito(resultado):
    conflitos = {(c['dataset'], c['rotulo']): c['registros_em_conflito']
                 for c in resultado[0]['conflitos']}
    assert conflitos == {('A', 'benign'): 1, ('A', 'exploits'): 1}


def test_vetores_identicos_entre_datasets(resultado):
    pares = {item['datasets']: item['vetores_identicos'] for item in resultado[0]['compartilhados']}
    assert pares == {'A e B': 0, 'A e C': 1, 'B e C': 0}


def test_verificacoes_e_arquivos(resultado):
    _, verificacoes, falhas, pasta = resultado
    assert falhas == []
    atencao = [v for v in verificacoes if v['situacao'] == 'atenção']
    assert len(atencao) == 1 and atencao[0]['verificacao'].startswith('B:')
    resumo = ler_json(pasta / 'resultados' / 'p01_resumo.json')
    assert resumo['quantidade_de_atributos'] == 4
    for nome in ('p01_resumo.csv', 'p01_tipos_de_ataque.csv', 'p01_colunas.csv',
                 'p01_conflitos.csv', 'p01_verificacoes.json'):
        assert (pasta / 'resultados' / nome).stat().st_size > 0
    for nome in ('p01_a_benigno_e_ataque', 'p01_b_tipos_de_ataque', 'p01_c_registros_repetidos',
                 'p01_d_rotulos_em_conflito'):
        assert (pasta / 'figuras' / f'{nome}.png').stat().st_size > 0
        assert (pasta / 'figuras' / f'{nome}.pdf').stat().st_size > 0
