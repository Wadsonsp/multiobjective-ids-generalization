"""Passo 7: NSGA-II, 2ª passada, com a quantidade de atributos fixa e três objetivos.

O teste de integração roda os Passos 2 a 6 em datasets de brinquedo e depois a 2ª passada, com
a árvore e com a MLP. O que ele confere é refeito por outro caminho: os erros, com o pandas e
o scikit-learn direto dos arquivos; a fronteira e o custo, com contas daqui.
"""
import importlib.util
from itertools import combinations
from math import comb, sqrt
from pathlib import Path

import numpy as np
import pytest

from ids import cenarios, custo, selecao
from ids.arquivos import ler_json, salvar_json
from test_p06_nsga2 import (ATRIBUTOS, _csv, _dados, _erro_por_outro_caminho,  # noqa: F401
                            preparado, rodar)

RAIZ = Path(__file__).resolve().parents[1]
PASSO = RAIZ / 'passos' / 'p07_nsga2_2a_passada'
OBJETIVOS = ('erro', 'erro_nao_conhecido', 'custo')


@pytest.fixture(scope='module')
def passo7():
    spec = importlib.util.spec_from_file_location('p07_executar', PASSO / 'executar.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


# ------------------------------------------------------------------------------------
# O custo
# ------------------------------------------------------------------------------------
def test_o_custo_e_a_media_geometrica_das_duas_razoes():
    assert custo.custo_relativo(2, 3, 2, 3) == 1                    # a linha de base
    assert custo.custo_relativo(8, 3, 2, 3) == pytest.approx(2)     # raiz de 4 × 1
    assert custo.custo_relativo(1, 1.5, 2, 3) == pytest.approx(.5)  # raiz de 0,5 × 0,5
    assert custo.custo_relativo(4, 0.75, 2, 3) == pytest.approx(sqrt(2 * .25))
    # Metade de qualquer um dos dois tempos reduz o custo na mesma medida.
    assert custo.custo_relativo(1, 3, 2, 3) == pytest.approx(custo.custo_relativo(2, 1.5, 2, 3))
    with pytest.raises(ValueError):
        custo.custo_relativo(1, 1, 0, 1)
    with pytest.raises(ValueError):
        custo.custo_relativo(-1, 1, 1, 1)


def test_a_ordem_pelo_custo_nao_depende_da_linha_de_base_nem_da_unidade():
    sorteio = np.random.default_rng(5)
    treinos, inferencias = sorteio.uniform(.01, 5, 40), sorteio.uniform(.05, 2, 40)
    def ordem(treino_da_base, inferencia_da_base, vezes=1):
        return np.argsort([custo.custo_relativo(t, i * vezes, treino_da_base,
                                                inferencia_da_base * vezes)
                           for t, i in zip(treinos, inferencias)]).tolist()
    assert ordem(1, 1) == ordem(.03, 7) == ordem(250, .002)
    assert ordem(1, 1) == ordem(1, 1, vezes=1000)                   # µs ou ns: tanto faz


# ------------------------------------------------------------------------------------
# O NSGA-II com a quantidade fixa
# ------------------------------------------------------------------------------------
def _busca_de_brinquedo(seed, atributos=10, quantos=3, geracoes=15):
    vistas = []

    def objetivos(mascara):
        vistas.append(selecao.texto_da_mascara(mascara))
        marcados = np.flatnonzero(mascara)
        return marcados.sum() / 30, (atributos - marcados.min()) / atributos, marcados.max() / 10

    saida = selecao.nsga2_de_quantidade_fixa(objetivos, atributos, quantos, 3, 8, geracoes, seed)
    return vistas, saida


def test_a_busca_so_propoe_selecoes_com_a_quantidade_fixa_e_se_repete_com_a_mesma_seed():
    vistas, saida = _busca_de_brinquedo(42)
    assert vistas and all(v.count('1') == 3 and len(v) == 10 for v in vistas)
    assert saida['selecoes_com_outra_quantidade'] == 0 and saida['geracoes_rodadas'] == 15
    # As probabilidades são lidas do pymoo: cruzamento em 90 % dos pares, mutação em todo filho.
    assert saida['operadores']['probabilidade_de_cruzamento'] == 0.9
    assert saida['operadores']['probabilidade_de_mutar_o_individuo'] == 1.0
    assert all(m.count('1') == 3 for m in saida['populacao_final'])
    assert len(set(saida['populacao_final'])) == len(saida['populacao_final'])   # sem repetidos
    de_novo, _ = _busca_de_brinquedo(42)
    assert de_novo == vistas
    outra, _ = _busca_de_brinquedo(7)
    assert outra != vistas


def test_a_busca_acha_solucoes_da_fronteira_verdadeira():
    # Com 10 atributos e 3 por seleção há 120 seleções: dá para medir todas e comparar.
    vistas, saida = _busca_de_brinquedo(42, geracoes=40)
    def objetivos(indices):
        return sum(indices) / 30, (10 - min(indices)) / 10, max(indices) / 10
    todas = list(combinations(range(10), 3))
    pontos = [objetivos(c) for c in todas]
    verdadeira = {''.join('1' if i in todas[n] else '0' for i in range(10))
                  for n in selecao.nao_dominadas(pontos)}
    assert len(todas) == comb(10, 3) == 120
    # A resposta do NSGA-II é o que não é dominado na população final, de 8 indivíduos: pode
    # ter uma solução que alguém de fora domina. O que se espera é que quase toda a fronteira
    # verdadeira, de 8 soluções, esteja nela.
    resposta = set(saida['resposta_do_nsga2'])
    assert len(verdadeira) == 8 and len(resposta & verdadeira) >= 6
    assert len(set(vistas) & verdadeira) >= 6


def test_os_operadores_mantem_a_quantidade():
    sorteio = np.random.default_rng(1)

    class Problema:
        n_var, quantos = 12, 4

    X = selecao._SorteioDeQuantidadeFixa()._do(Problema, 50, random_state=sorteio)
    assert X.shape == (50, 12) and (X.sum(axis=1) == 4).all()
    pais = np.stack([X[:25], X[25:]])
    filhos = selecao._CruzamentoDeQuantidadeFixa()._do(Problema, pais, random_state=sorteio)
    assert filhos.shape == (1, 25, 12) and (filhos[0].sum(axis=1) == 4).all()
    for k in range(25):
        em_comum, de_algum = pais[0, k] & pais[1, k], pais[0, k] | pais[1, k]
        assert (filhos[0, k][em_comum]).all()          # o que os dois têm, o filho tem
        assert not (filhos[0, k] & ~de_algum).any()    # nada que nenhum dos dois tem
    antes = X.copy()
    mudados = selecao._TrocaDeUmAtributo()._do(Problema, X, random_state=sorteio)
    assert (mudados.sum(axis=1) == 4).all()
    assert ((mudados != antes).sum(axis=1) == 2).all()  # saiu um atributo e entrou outro
    assert np.array_equal(X, antes)                     # a entrada não é alterada


# ------------------------------------------------------------------------------------
# A execução inteira, em datasets de brinquedo
# ------------------------------------------------------------------------------------
QUANTOS = 2   # nos datasets de brinquedo há 4 atributos; a linha de base do teste tem 2


def _preparar_o_passo6(preparado):
    """Roda a 1ª passada e força a escolhida a ter 2 atributos, para a 2ª ter o que buscar."""
    rodar(preparado)
    pasta = preparado['pasta'] / 'p06' / 'resultados' / 'arvore'
    resumo = ler_json(pasta / 'p06_resumo.json')
    avaliacoes = _csv(pasta / 'p06_avaliacoes.csv')
    de_dois = avaliacoes[avaliacoes['atributos'] == QUANTOS].sort_values(['erro', 'ordem'])
    assert len(de_dois), 'a busca de brinquedo não avaliou nenhuma seleção de 2 atributos'
    linha = de_dois.iloc[0]
    treino, validacoes = _dados(preparado['pasta'])
    nomes = [a for a, m in zip(ATRIBUTOS, linha['mascara']) if m == '1']
    resumo['escolhida'] = {
        'atributos': QUANTOS, 'erro': float(linha['erro']), 'mascara': linha['mascara'],
        'selecao': ' '.join(nomes),
        'erro_nao_conhecido': _erro_por_outro_caminho(treino, validacoes, nomes,
                                                      nao_conhecido=True)}
    salvar_json(pasta / 'p06_resumo.json', resumo)
    return resumo['escolhida']


@pytest.mark.parametrize('modelo', ['arvore', 'mlp', 'random_forest', 'extra_trees', 'xgboost',
                                    'lightgbm', 'regressao_logistica', 'lda', 'knn'])
def test_a_2a_passada_mede_os_tres_objetivos_e_nao_le_o_teste(preparado, passo7, modelo,
                                                             monkeypatch):
    da_base = _preparar_o_passo6(preparado)
    lidos = []
    original = cenarios.pq.read_table
    monkeypatch.setattr(cenarios.pq, 'read_table',
                        lambda caminho, *a, **k: (lidos.append(str(caminho)),
                                                  original(caminho, *a, **k))[1])
    pasta = preparado['pasta'] / 'p07'
    resumo, avaliadas, fronteira, verificacoes, falhas = passo7.executar(
        preparado['config'], pasta, modelo, 6, 4, '', preparado['pasta'] / 'p06',
        repeticoes_da_base=3, repeticoes_da_fronteira=2)

    assert not falhas, falhas
    assert lidos and not any('teste' in Path(c).name for c in lidos)
    assert resumo['atributos_por_selecao'] == QUANTOS
    assert resumo['selecoes_possiveis'] == comb(len(ATRIBUTOS), QUANTOS) == 6

    # A linha de base: a árvore com os atributos do Passo 6, custo 1, gravada à parte.
    base = ler_json(pasta / 'resultados' / 'p07_linha_de_base.json')
    assert base['erro'] == pytest.approx(da_base['erro'], abs=1e-12)
    assert base['custo'] == 1 and base['repeticoes'] == 3
    assert base['segundos_de_treino'] == np.median(base['segundos_de_treino_medidos'])
    assert base['inferencia_mediana_us'] == np.median(base['inferencia_mediana_us_medidas'])
    assert base['assinatura']['modelo'] == 'arvore'

    # Toda seleção avaliada tem 2 atributos, e nenhuma se repete.
    assert 1 <= len(avaliadas) <= 6
    assert all(l['mascara'].count('1') == QUANTOS for l in avaliadas)
    assert len({l['mascara'] for l in avaliadas}) == len(avaliadas)

    # Os dois erros, refeitos por outro caminho (só para a árvore, que é determinística aqui).
    treino, validacoes = _dados(preparado['pasta'])
    for l in avaliadas:
        nomes = [a for a, m in zip(ATRIBUTOS, l['mascara']) if m == '1']
        assert l['selecao'] == ' '.join(nomes)
        if modelo == 'arvore':
            assert l['erro'] == pytest.approx(
                _erro_por_outro_caminho(treino, validacoes, nomes), abs=1e-12)
            assert l['erro_nao_conhecido'] == pytest.approx(
                _erro_por_outro_caminho(treino, validacoes, nomes, nao_conhecido=True),
                abs=1e-12)
        # O custo, refeito pela definição.
        assert l['custo'] == pytest.approx(sqrt(
            (l['segundos_de_treino'] / base['segundos_de_treino'])
            * (l['inferencia_mediana_us'] / base['inferencia_mediana_us'])))

    # A fronteira, refeita aqui: ninguém de dentro é dominado, ninguém de fora deixa de ser.
    def domina(a, b):
        return (all(a[o] <= b[o] for o in OBJETIVOS) and any(a[o] < b[o] for o in OBJETIVOS))
    dentro = {l['mascara'] for l in fronteira}
    for l in avaliadas:
        dominada = any(domina(o, l) for o in avaliadas)
        assert (l['mascara'] in dentro) == (not dominada)
    for l in fronteira:
        assert l['custo_de_novo'] == pytest.approx(sqrt(
            (l['segundos_de_treino_de_novo'] / base['segundos_de_treino'])
            * (l['inferencia_mediana_us_de_novo'] / base['inferencia_mediana_us'])))
        assert l['o_erro_se_repetiu'] is True

    # O que foi gravado é o que foi devolvido.
    gravadas = _csv(pasta / 'resultados' / modelo / 'p07_avaliacoes.csv')
    assert gravadas['mascara'].tolist() == [l['mascara'] for l in avaliadas]
    assert gravadas['custo'].tolist() == pytest.approx([l['custo'] for l in avaliadas])
    assert len(_csv(pasta / 'resultados' / modelo / 'p07_fronteira.csv')) == len(fronteira)
    geracoes = _csv(pasta / 'resultados' / modelo / 'p07_geracoes.csv')
    # Com só 6 seleções possíveis, a busca pode parar antes da 4ª geração, sem nada novo a
    # propor; a verificação aceita isso só se todas as 6 tiverem sido avaliadas.
    rodadas = resumo['busca']['geracoes_rodadas']
    assert geracoes['geracao'].tolist() == list(range(1, rodadas + 1))
    assert rodadas == 4 or len(avaliadas) == 6
    assert geracoes['selecoes_avaliadas'].iloc[-1] == len(avaliadas)
    assert all(v['situacao'] in ('ok', 'atenção') for v in verificacoes)


def test_as_duas_buscas_dividem_pelos_mesmos_tempos_da_linha_de_base(preparado, passo7):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07'
    argumentos = dict(populacao=6, geracoes=2, pasta_do_passo6=preparado['pasta'] / 'p06',
                      repeticoes_da_base=2, repeticoes_da_fronteira=1)
    da_arvore, *_ = passo7.executar(preparado['config'], pasta, 'arvore', **argumentos)
    base = ler_json(pasta / 'resultados' / 'p07_linha_de_base.json')
    da_mlp, *_ = passo7.executar(preparado['config'], pasta, 'mlp', **argumentos)
    assert ler_json(pasta / 'resultados' / 'p07_linha_de_base.json') == base
    assert da_arvore['linha_de_base']['medida_nesta_execucao'] is True
    assert da_mlp['linha_de_base']['medida_nesta_execucao'] is False
    for chave in ('segundos_de_treino', 'inferencia_mediana_us', 'erro'):
        assert da_mlp['linha_de_base'][chave] == da_arvore['linha_de_base'][chave] == base[chave]


def test_a_execucao_interrompida_continua_e_da_o_mesmo_resultado(preparado, passo7):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07'
    argumentos = dict(populacao=6, pasta_do_passo6=preparado['pasta'] / 'p06',
                      repeticoes_da_base=2, repeticoes_da_fronteira=1)
    curta, avaliadas_curta, *_ = passo7.executar(preparado['config'], pasta, 'arvore',
                                                 geracoes=2, **argumentos)
    inteira, avaliadas, *_ = passo7.executar(preparado['config'], pasta, 'arvore', geracoes=4,
                                             **argumentos)
    # A segunda execução reaproveita as medidas da primeira: não treina de novo o que já mediu.
    assert [l['mascara'] for l in avaliadas[:len(avaliadas_curta)]] == \
        [l['mascara'] for l in avaliadas_curta]
    for antes, depois in zip(avaliadas_curta, avaliadas):
        assert antes['custo'] == depois['custo'] and antes['erro'] == depois['erro']
    novas = len(avaliadas) - len(avaliadas_curta)
    # 4 modelos por seleção nova, mais as medidas novas dos tempos da fronteira (1 cada).
    assert inteira['busca']['modelos_treinados_nesta_execucao'] == \
        4 * novas + inteira['busca']['solucoes_na_fronteira']


def test_so_uma_busca_de_cada_vez(preparado, passo7):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07'
    trava = pasta / 'resultados' / 'p07_busca_em_andamento.trava'
    with passo7.Trava(trava, 'busca com Árvore de decisão'):
        with pytest.raises(SystemExit, match='Só uma busca roda de cada vez'):
            passo7.executar(preparado['config'], pasta, 'mlp', 6, 2, '',
                            preparado['pasta'] / 'p06', repeticoes_da_base=2)
        assert trava.exists()                 # a segunda tentativa não apaga a trava da primeira
    assert not trava.exists()
    # Depois de uma execução que termina, ou que para com erro, a trava não fica.
    passo7.executar(preparado['config'], pasta, 'arvore', 6, 2, '', preparado['pasta'] / 'p06',
                    repeticoes_da_base=2, repeticoes_da_fronteira=1)
    assert not trava.exists()
    with pytest.raises(SystemExit, match='Classificador desconhecido'):
        passo7.executar(preparado['config'], pasta, 'floresta')
    assert not trava.exists()


def test_a_linha_de_base_nao_e_medida_de_novo_se_ja_ha_resultado(preparado, passo7):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07'
    argumentos = dict(populacao=6, geracoes=2, pasta_do_passo6=preparado['pasta'] / 'p06',
                      repeticoes_da_base=2, repeticoes_da_fronteira=1)
    passo7.executar(preparado['config'], pasta, 'arvore', **argumentos)
    arquivo = pasta / 'resultados' / 'p07_linha_de_base.json'
    base = ler_json(arquivo)
    arquivo.unlink()
    # Sem o arquivo, a MLP mediria outros divisores: o script para antes.
    with pytest.raises(SystemExit, match='já existe resultado de busca'):
        passo7.executar(preparado['config'], pasta, 'mlp', **argumentos)
    assert not arquivo.exists() and not (pasta / 'resultados' / 'mlp').exists()
    # Com o arquivo de volta, a MLP roda e confere que os divisores são os da árvore.
    salvar_json(arquivo, base)
    *_, verificacoes, falhas = passo7.executar(preparado['config'], pasta, 'mlp', **argumentos)
    assert not falhas
    assert any('são os mesmos da busca com Árvore de decisão' in v['verificacao']
               and v['situacao'] == 'ok' for v in verificacoes)
    # Outra quantidade de repetições é outra assinatura: também para.
    with pytest.raises(SystemExit, match='já existe resultado de busca'):
        passo7.executar(preparado['config'], pasta, 'mlp', **{**argumentos,
                                                              'repeticoes_da_base': 3})


def test_o_resumo_guarda_a_linha_de_base_medida_de_novo_no_fim(preparado, passo7):
    _preparar_o_passo6(preparado)
    resumo, *_, verificacoes, _ = passo7.executar(
        preparado['config'], preparado['pasta'] / 'p07', 'arvore', 6, 2, '',
        preparado['pasta'] / 'p06', repeticoes_da_base=2, repeticoes_da_fronteira=1)
    no_fim = resumo['linha_de_base']['medida_de_novo_no_fim']
    assert no_fim['segundos_de_treino'] > 0 and no_fim['inferencia_mediana_us'] > 0
    # O deslocamento dos tempos é só um aviso: nunca conta como falha.
    do_fim = next(v for v in verificacoes if 'medidos de novo no fim' in v['verificacao'])
    assert do_fim['situacao'] in ('ok', 'atenção')


def test_a_busca_nao_comeca_se_a_linha_de_base_nao_bate(preparado, passo7):
    _preparar_o_passo6(preparado)
    caminho = preparado['pasta'] / 'p06' / 'resultados' / 'arvore' / 'p06_resumo.json'
    resumo = ler_json(caminho)
    resumo['escolhida']['erro'] += .01
    salvar_json(caminho, resumo)
    with pytest.raises(SystemExit, match='não é o do Passo 6'):
        passo7.executar(preparado['config'], preparado['pasta'] / 'p07', 'arvore', 6, 2, '',
                        preparado['pasta'] / 'p06', repeticoes_da_base=2)
    assert not (preparado['pasta'] / 'p07' / 'resultados' / 'arvore').exists()


def test_a_linha_de_comando_passa_as_opcoes_certas(passo7, monkeypatch):
    chamadas = []
    monkeypatch.setattr(passo7, 'executar',
                        lambda *a, **k: (chamadas.append(a), (None, None, None, None, []))[1])
    monkeypatch.setattr('sys.argv', ['executar.py', '--modelo', 'mlp'])
    passo7.main()
    monkeypatch.setattr('sys.argv', ['executar.py', '--teste-rapido', '--config', 'x.yaml'])
    passo7.main()
    assert chamadas[0] == (None, passo7.PASTA, 'mlp', None, None, '')
    assert chamadas[1] == ('x.yaml', passo7.PASTA, 'arvore', 8, 3, '_teste_rapido')
