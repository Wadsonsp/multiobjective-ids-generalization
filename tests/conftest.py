"""Datasets pequenos, criados na hora, com contagens conhecidas de antemão."""
import numpy as np
import pandas as pd
import pytest
import yaml

ATRIBUTOS = ['PROTOCOL', 'IN_BYTES', 'OUT_BYTES', 'TCP_FLAGS']


def _tabela(linhas, tipo_numerico, rotulos, extra=False):
    """linhas: lista de (PROTOCOL, IN_BYTES, OUT_BYTES, TCP_FLAGS, Attack)."""
    df = pd.DataFrame([linha[:4] for linha in linhas], columns=ATRIBUTOS).astype(tipo_numerico)
    df.insert(0, 'IPV4_SRC_ADDR', '10.0.0.1')
    df.insert(1, 'L4_SRC_PORT', np.arange(len(df)) + 1000)
    df.insert(2, 'IPV4_DST_ADDR', '10.0.0.2')
    df.insert(3, 'L4_DST_PORT', 80)
    df['MIN_TTL'] = 64
    df['MAX_TTL'] = 64
    if extra:
        df['SO_NESTE_DATASET'] = 1.0
    df['Label'] = rotulos
    df['Attack'] = [linha[4] for linha in linhas]
    return df


@pytest.fixture
def projeto(tmp_path):
    """Cria três datasets e um config.yaml. Devolve o caminho do config."""
    pasta = tmp_path / 'Datasets'
    pasta.mkdir()
    # A: 7 registros; 1 cópia benigna; 1 conflito (benigno e ataque com os mesmos atributos).
    a = _tabela([(6, 100, 200, 2, 'Benign'), (6, 101, 200, 2, 'Benign'),
                 (6, 102, 200, 2, 'Benign'), (6, 100, 200, 2, 'Benign'),
                 (17, 50, 0, 0, 'Exploits'), (17, 51, 0, 0, 'Fuzzers'),
                 (6, 102, 200, 2, 'Exploits')], 'int64', [0, 0, 0, 0, 1, 1, 1])
    # B: 6 no arquivo; 2 inválidos (infinito e tipo vazio); 1 rótulo binário discordante.
    b = _tabela([(6, 1, 1, 1, 'Benign'), (6, 2, 1, 1, 'benign'), (6, 3, 1, 1, ' Exploits '),
                 (6, 4, 1, 1, 'DoS'), (np.inf, 5, 1, 1, 'DoS'), (6, 6, 1, 1, '')],
                'float64', [0, 0, 1, 0, 1, 0])
    # C: 4 registros; o primeiro tem os mesmos atributos do primeiro de A.
    c = _tabela([(6, 100, 200, 2, 'Benign'), (1, 9, 9, 9, 'Benign'),
                 (1, 8, 8, 8, 'Infilteration'), (1, 7, 7, 7, 'dos')],
                'float64', [0.0, 0.0, 1.0, 1.0], extra=True)
    arquivos = {}
    for apelido, df in (('A', a), ('B', b), ('C', c)):
        df.to_parquet(pasta / f'{apelido}.parquet', index=False)
        arquivos[apelido] = {'nome': f'dataset-{apelido}', 'arquivo': f'{apelido}.parquet'}
    config = {
        'seed': 42,
        'datasets': {'pasta': 'Datasets', 'arquivos': arquivos},
        'colunas': {'tipo_de_ataque': 'Attack', 'rotulo_binario': 'Label',
                    'nome_do_benigno': 'benign',
                    'fora_dos_atributos': ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'L4_SRC_PORT',
                                           'L4_DST_PORT', 'MIN_TTL', 'MAX_TTL']},
        'leitura': {'lote': 3},
        'dados': {'pasta': 'dados'},
    }
    caminho = tmp_path / 'config.yaml'
    caminho.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    return caminho


@pytest.fixture
def projeto_medio(tmp_path):
    """Três datasets de 300 registros, todos diferentes entre si, com tipos de vários tamanhos.

    Em cada dataset: 200 benignos e três tipos de ataque com 60, 25 e 15 registros.
    """
    pasta = tmp_path / 'Datasets'
    pasta.mkdir()
    arquivos = {}
    for k, apelido in enumerate(('A', 'B', 'C')):
        rotulos = ['Benign'] * 200 + ['grande'] * 60 + ['medio'] * 25 + ['raro'] * 15
        linhas = [(6, 1000 * k + i, i % 7, i % 3, rotulo) for i, rotulo in enumerate(rotulos)]
        df = _tabela(linhas, 'float64', [0 if r == 'Benign' else 1 for r in rotulos])
        df = df.sample(frac=1, random_state=k).reset_index(drop=True)   # mistura a ordem
        df.to_parquet(pasta / f'{apelido}.parquet', index=False)
        arquivos[apelido] = {'nome': f'dataset-{apelido}', 'arquivo': f'{apelido}.parquet'}
    config = {
        'seed': 42,
        'datasets': {'pasta': 'Datasets', 'arquivos': arquivos},
        'colunas': {'tipo_de_ataque': 'Attack', 'rotulo_binario': 'Label',
                    'nome_do_benigno': 'benign',
                    'fora_dos_atributos': ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'L4_SRC_PORT',
                                           'L4_DST_PORT', 'MIN_TTL', 'MAX_TTL']},
        'leitura': {'lote': 64},
        'dados': {'pasta': 'dados'},
        'divisao': {'treino': .70, 'validacao': .15, 'teste': .15},
    }
    caminho = tmp_path / 'config.yaml'
    caminho.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    return caminho


@pytest.fixture
def projeto_desigual(tmp_path):
    """Três datasets com tamanhos e proporções diferentes, para testar o balanceamento.

    A: 200 benignos e 100 ataques (60, 25 e 15). B: 100 benignos e 400 ataques (300, 80 e 20).
    C: 400 benignos e 50 ataques (40 e 10). Todos os registros são diferentes entre si.
    """
    pasta = tmp_path / 'Datasets'
    pasta.mkdir()
    composicao = {
        'A': ['Benign'] * 200 + ['grande'] * 60 + ['medio'] * 25 + ['raro'] * 15,
        'B': ['Benign'] * 100 + ['grande'] * 300 + ['medio'] * 80 + ['raro'] * 20,
        'C': ['Benign'] * 400 + ['grande'] * 40 + ['raro'] * 10,
    }
    arquivos = {}
    for k, (apelido, rotulos) in enumerate(composicao.items()):
        linhas = [(6, 1000 * k + i, i % 7, i % 3, rotulo) for i, rotulo in enumerate(rotulos)]
        df = _tabela(linhas, 'float64', [0 if r == 'Benign' else 1 for r in rotulos])
        df = df.sample(frac=1, random_state=k).reset_index(drop=True)   # mistura a ordem
        df.to_parquet(pasta / f'{apelido}.parquet', index=False)
        arquivos[apelido] = {'nome': f'dataset-{apelido}', 'arquivo': f'{apelido}.parquet'}
    config = {
        'seed': 42,
        'datasets': {'pasta': 'Datasets', 'arquivos': arquivos},
        'colunas': {'tipo_de_ataque': 'Attack', 'rotulo_binario': 'Label',
                    'nome_do_benigno': 'benign',
                    'fora_dos_atributos': ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'L4_SRC_PORT',
                                           'L4_DST_PORT', 'MIN_TTL', 'MAX_TTL']},
        'leitura': {'lote': 64},
        'dados': {'pasta': 'dados'},
        'divisao': {'treino': .70, 'validacao': .15, 'teste': .15},
    }
    caminho = tmp_path / 'config.yaml'
    caminho.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    return caminho


@pytest.fixture
def projeto_com_troca(tmp_path):
    """Três datasets em que mais atributos dão menos erro, para testar a seleção de atributos.

    Em cada dataset, 600 registros diferentes entre si. O registro é ataque quando a soma de
    IN_BYTES, OUT_BYTES e TCP_FLAGS passa de um limiar, que muda de um dataset para o outro.
    Um atributo sozinho diz pouco, dois dizem mais, os três dizem quase tudo. PROTOCOL é ruído.
    """
    pasta = tmp_path / 'Datasets'
    pasta.mkdir()
    arquivos = {}
    for k, (apelido, limiar) in enumerate((('A', 1500), ('B', 1400), ('C', 1600))):
        gerador = np.random.default_rng(100 + k)
        v1 = gerador.permutation(1000)[:600]          # sem repetição: registros todos diferentes
        v2, v3 = gerador.integers(0, 1000, 600), gerador.integers(0, 1000, 600)
        ruido = gerador.integers(0, 4, 600)
        ataque = (v1 + v2 + v3) > limiar
        tipos = np.where(~ataque, 'Benign', np.where(v2 % 4 == 0, 'raro', 'grande'))
        linhas = list(zip(ruido.tolist(), v1.tolist(), v2.tolist(), v3.tolist(), tipos.tolist()))
        df = _tabela(linhas, 'float64', ataque.astype(int).tolist())
        df.to_parquet(pasta / f'{apelido}.parquet', index=False)
        arquivos[apelido] = {'nome': f'dataset-{apelido}', 'arquivo': f'{apelido}.parquet'}
    config = {
        'seed': 42,
        'datasets': {'pasta': 'Datasets', 'arquivos': arquivos},
        'colunas': {'tipo_de_ataque': 'Attack', 'rotulo_binario': 'Label',
                    'nome_do_benigno': 'benign',
                    'fora_dos_atributos': ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'L4_SRC_PORT',
                                           'L4_DST_PORT', 'MIN_TTL', 'MAX_TTL']},
        'leitura': {'lote': 64},
        'dados': {'pasta': 'dados'},
        'divisao': {'treino': .70, 'validacao': .15, 'teste': .15},
    }
    caminho = tmp_path / 'config.yaml'
    caminho.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    return caminho
