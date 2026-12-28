"""Passo 7: a medida de todas as seleções de 1 atributo até a quantidade da linha de base.

Os testes de integração rodam os Passos 2 a 6 em datasets de brinquedo (4 atributos, linha de
base com 2) e depois a medida completa: 4 seleções de 1 atributo e 6 de 2. O que eles conferem
é refeito por outro caminho: os erros da árvore, com o pandas e o scikit-learn direto dos
arquivos; o custo, pela definição; a ordem, pela contagem.
"""
import importlib.util
import subprocess
import sys
from itertools import combinations
from math import comb, sqrt
from pathlib import Path

import pytest

from ids import cenarios, selecao
from ids.arquivos import ler_json, salvar_json
from test_p06_nsga2 import (ATRIBUTOS, _csv, _dados, _erro_por_outro_caminho,  # noqa: F401
                            preparado)
from test_p07_nsga2 import QUANTOS, _preparar_o_passo6, passo7  # noqa: F401

RAIZ = Path(__file__).resolve().parents[1]
PASSO = RAIZ / 'passos' / 'p07_nsga2_2a_passada'
TODAS = comb(4, 1) + comb(4, 2)   # 10 seleções nos datasets de brinquedo
GENERALIZACAO = selecao.Avaliador.generalizacao   # a de verdade, antes de qualquer troca


@pytest.fixture(scope='module')
def completa():
    spec = importlib.util.spec_from_file_location('p07_completa', PASSO / 'medida_completa.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def _rodar(completa, preparado, classificadores=('arvore',), **outros):
    argumentos = dict(pasta_do_passo6=preparado['pasta'] / 'p06', repeticoes_da_base=2)
    return completa.executar(preparado['config'], preparado['pasta'] / 'p07',
                             list(classificadores), **{**argumentos, **outros})


def _contar_generalizacoes(monkeypatch, parar_na=None, falhar_em=None):
    """Conta as chamadas da generalização (uma por seleção medida); pode parar ou falhar."""
    chamadas = []

    def contada(self, mascara):
        chave = selecao.texto_da_mascara(mascara)
        if parar_na is not None and len(chamadas) + 1 == parar_na:
            raise KeyboardInterrupt
        if falhar_em is not None and chave == falhar_em:
            raise ValueError('não treina com esta seleção')
        chamadas.append((self.nome_do_modelo, chave))
        return GENERALIZACAO(self, mascara)

    monkeypatch.setattr(selecao.Avaliador, 'generalizacao', contada)
    return chamadas


# ------------------------------------------------------------------------------------
# A ordem das medidas
# ------------------------------------------------------------------------------------
def test_a_ordem_tem_cada_selecao_uma_vez_e_e_sorteada_dentro_de_cada_quantidade(completa):
    ordem = completa.selecoes_em_ordem(37, 3, 42)
    assert len(ordem) == 37 + 666 + 7770 == 8473 and len(set(ordem)) == 8473
    assert all(len(m) == 37 for m in ordem)
    # Primeiro as de 1 atributo, depois as de 2, depois as de 3.
    assert [m.count('1') for m in ordem] == [1] * 37 + [2] * 666 + [3] * 7770
    # Todas as possíveis, e nenhuma além delas.
    possiveis = {''.join('1' if i in marcados else '0' for i in range(37))
                 for k in (1, 2, 3) for marcados in combinations(range(37), k)}
    assert set(ordem) == possiveis
    # A ordem é sorteada, se repete com a mesma seed e muda com outra.
    na_ordem_de_contagem = sorted(ordem[703:], reverse=True)
    assert ordem[703:] != na_ordem_de_contagem
    assert completa.selecoes_em_ordem(37, 3, 42) == ordem
    assert completa.selecoes_em_ordem(37, 3, 7) != ordem
    # O teste rápido fica com as primeiras de cada quantidade.
    assert completa.selecoes_em_ordem(37, 3, 42, 2) == ordem[:2] + ordem[37:39] + ordem[703:705]


def test_os_classificadores_padrao_sao_os_seis_mais_rapidos(completa):
    assert completa.classificadores_pedidos() == ['lda', 'regressao_logistica', 'arvore',
                                                  'xgboost', 'mlp', 'lightgbm']
    assert completa.classificadores_pedidos(['knn', 'arvore', 'knn']) == ['knn', 'arvore']
    with pytest.raises(SystemExit, match='Classificador desconhecido: floresta'):
        completa.classificadores_pedidos(['arvore', 'floresta'])


# ------------------------------------------------------------------------------------
# A execução inteira, em datasets de brinquedo
# ------------------------------------------------------------------------------------
def test_a_medida_completa_mede_todas_as_selecoes_e_nao_le_o_teste(preparado, completa, passo7,
                                                                   monkeypatch):
    da_base = _preparar_o_passo6(preparado)
    lidos = []
    original = cenarios.pq.read_table
    monkeypatch.setattr(cenarios.pq, 'read_table',
                        lambda caminho, *a, **k: (lidos.append(str(caminho)),
                                                  original(caminho, *a, **k))[1])
    chamadas = _contar_generalizacoes(monkeypatch)
    resumos, falhas = _rodar(completa, preparado, ['lda', 'arvore'])
    pasta = preparado['pasta'] / 'p07' / 'resultados'

    assert not falhas, falhas
    assert lidos and not any('teste' in Path(c).name for c in lidos)
    assert not (pasta / passo7.TRAVA).exists()
    base = ler_json(pasta / 'p07_linha_de_base.json')
    assert base['erro'] == pytest.approx(da_base['erro'], abs=1e-12) and base['repeticoes'] == 2
    ordem = completa.selecoes_em_ordem(len(ATRIBUTOS), QUANTOS, 42)
    assert len(ordem) == TODAS == 10
    # Uma generalização para a linha de base e uma por seleção de cada classificador, na ordem.
    assert chamadas == ([('arvore', da_base['mascara'])] + [('lda', m) for m in ordem]
                        + [('arvore', m) for m in ordem])

    treino, validacoes = _dados(preparado['pasta'])
    for modelo in ('lda', 'arvore'):
        resumo = resumos[modelo]
        tabela = _csv(pasta / modelo / 'p07_completa.csv')
        assert tabela['mascara'].tolist() == ordem                     # todas, na ordem sorteada
        assert tabela['ordem'].tolist() == list(range(1, 11))
        assert tabela['atributos'].tolist() == [1] * 4 + [2] * 6
        assert resumo == ler_json(pasta / modelo / 'p07_completa_resumo.json')
        assert resumo['selecoes_medidas'] == resumo['selecoes_pedidas'] == 10
        assert resumo['selecoes_pedidas_por_quantidade'] == {'1': 4, '2': 6}
        assert resumo['selecoes_possiveis_por_quantidade'] == {'1': 4, '2': 6}
        assert resumo['selecoes_que_nao_treinaram'] == {}
        assert resumo['linha_de_base']['segundos_de_treino'] == base['segundos_de_treino']
        assert resumo['linha_de_base']['inferencia_mediana_us'] == base['inferencia_mediana_us']
        assert {'xgboost', 'lightgbm', 'scipy'} <= set(resumo['maquina'])
        for _, l in tabela.iterrows():
            nomes = [a for a, m in zip(ATRIBUTOS, l['mascara']) if m == '1']
            assert l['selecao'] == ' '.join(nomes)
            # O custo, refeito pela definição.
            assert l['custo'] == pytest.approx(sqrt(
                (l['segundos_de_treino'] / base['segundos_de_treino'])
                * (l['inferencia_mediana_us'] / base['inferencia_mediana_us'])))
            if modelo == 'arvore':     # os dois erros, refeitos por outro caminho
                assert l['erro'] == pytest.approx(
                    _erro_por_outro_caminho(treino, validacoes, nomes), abs=1e-12)
                assert l['erro_nao_conhecido'] == pytest.approx(
                    _erro_por_outro_caminho(treino, validacoes, nomes, nao_conhecido=True),
                    abs=1e-12)
        # As faixas do resumo, refeitas da tabela.
        for quantos, faixa in resumo['faixas_por_quantidade'].items():
            desta = tabela[tabela['atributos'] == int(quantos)]
            assert faixa['selecoes'] == len(desta)
            for objetivo in ('erro', 'erro_nao_conhecido', 'custo'):
                assert faixa[objetivo] == {'menor': desta[objetivo].min(),
                                           'maior': desta[objetivo].max()}
        # A linha de base conferida no começo da sessão e no fim do classificador.
        conferencias = resumo['linha_de_base']['conferencias']
        assert [c['selecoes_medidas_ate_aqui'] for c in conferencias] == [0, 10]
        assert all(c['o_erro_se_repetiu'] for c in conferencias)
        verificacoes = ler_json(pasta / modelo / 'p07_completa_verificacoes.json')
        assert all(v['situacao'] in ('ok', 'atenção') for v in verificacoes)
        assert next(v for v in verificacoes if 'cada uma uma vez' in v['verificacao'])[
            'situacao'] == 'ok'

    # Só a árvore é comparada com o Passo 6, e a comparação achou seleções em comum.
    da_arvore = ler_json(pasta / 'arvore' / 'p07_completa_verificacoes.json')
    com_o_passo6 = next(v for v in da_arvore if 'Passo 6 também mediu' in v['verificacao'])
    assert com_o_passo6['situacao'] == 'ok'
    assert int(com_o_passo6['detalhe'].split()[0]) >= 1
    da_lda = ler_json(pasta / 'lda' / 'p07_completa_verificacoes.json')
    assert not any('Passo 6 também mediu' in v['verificacao'] for v in da_lda)
    # A árvore é a segunda: confere que os divisores são os da medida do LDA.
    assert any(v['verificacao'].endswith('da medida completa com LDA') and v['situacao'] == 'ok'
               for v in da_arvore)


def test_os_seis_classificadores_padrao_rodam_um_depois_do_outro(preparado, completa):
    _preparar_o_passo6(preparado)
    resumos, falhas = completa.executar(preparado['config'], preparado['pasta'] / 'p07',
                                        pasta_do_passo6=preparado['pasta'] / 'p06',
                                        repeticoes_da_base=2)
    assert not falhas, falhas
    assert list(resumos) == ['lda', 'regressao_logistica', 'arvore', 'xgboost', 'mlp', 'lightgbm']
    pasta = preparado['pasta'] / 'p07' / 'resultados'
    ordem = completa.selecoes_em_ordem(len(ATRIBUTOS), QUANTOS, 42)
    for modelo, resumo in resumos.items():
        assert resumo['selecoes_medidas'] == 10
        assert _csv(pasta / modelo / 'p07_completa.csv')['mascara'].tolist() == ordem
    # Todos dividiram pelos mesmos tempos da linha de base, medidos uma vez só.
    assert len({(r['linha_de_base']['segundos_de_treino'],
                 r['linha_de_base']['inferencia_mediana_us']) for r in resumos.values()}) == 1
    assert [r['linha_de_base']['medida_nesta_execucao'] for r in resumos.values()] == [True] * 6


def test_a_execucao_interrompida_continua_de_onde_parou(preparado, completa, passo7, monkeypatch):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07' / 'resultados'
    dados_da_medida = preparado['pasta'] / 'dados' / 'p07_nsga2_2a_passada' / 'completa' / 'arvore'
    # A 1ª chamada é a da linha de base; a interrupção cai na 5ª seleção da árvore.
    _contar_generalizacoes(monkeypatch, parar_na=6)
    with pytest.raises(KeyboardInterrupt):
        _rodar(completa, preparado)
    assert not (pasta / passo7.TRAVA).exists()                  # a trava não fica
    assert not (pasta / 'arvore' / 'p07_completa_resumo.json').exists()
    parciais = _csv(dados_da_medida / 'avaliacoes_parciais.csv')
    ordem = completa.selecoes_em_ordem(len(ATRIBUTOS), QUANTOS, 42)
    assert parciais['mascara'].tolist() == ordem[:4]            # as 4 medidas foram gravadas
    sessoes = ler_json(dados_da_medida / 'andamento.json')['sessoes']
    assert len(sessoes) == 1 and sessoes[0]['selecoes_medidas'] == 4 and sessoes[0]['terminada_em']

    chamadas = _contar_generalizacoes(monkeypatch)
    resumos, falhas = _rodar(completa, preparado)
    assert not falhas, falhas
    assert chamadas == [('arvore', m) for m in ordem[4:]]       # só as 6 que faltavam
    tabela = _csv(pasta / 'arvore' / 'p07_completa.csv')
    assert tabela['mascara'].tolist() == ordem
    # As 4 primeiras são as medidas da primeira sessão, com os mesmos tempos: não foram refeitas.
    for coluna in ('erro', 'segundos_de_treino', 'inferencia_mediana_us'):
        assert tabela[coluna].tolist()[:4] == parciais[coluna].tolist()
    assert [s['selecoes_medidas'] for s in resumos['arvore']['sessoes']] == [4, 6]

    # Rodar de novo com tudo pronto não mede nada e não muda os arquivos.
    antes = (pasta / 'arvore' / 'p07_completa.csv').read_bytes()
    chamadas = _contar_generalizacoes(monkeypatch)
    de_novo, falhas = _rodar(completa, preparado)
    assert chamadas == [] and not falhas
    assert de_novo['arvore'] == resumos['arvore']
    assert (pasta / 'arvore' / 'p07_completa.csv').read_bytes() == antes


def test_a_selecao_que_nao_treina_fica_registrada_e_a_verificacao_acusa(preparado, completa,
                                                                        monkeypatch):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07' / 'resultados'
    ordem = completa.selecoes_em_ordem(len(ATRIBUTOS), QUANTOS, 42)
    com_defeito = ordem[2]
    monkeypatch.setattr(completa, 'FALHAS_TOLERADAS', 3)
    _contar_generalizacoes(monkeypatch, falhar_em=com_defeito)
    # A linha de base é da árvore; o defeito só aparece na medida do LDA.
    if com_defeito == ler_json(preparado['pasta'] / 'p06' / 'resultados' / 'arvore'
                               / 'p06_resumo.json')['escolhida']['mascara']:
        com_defeito = ordem[3]
        _contar_generalizacoes(monkeypatch, falhar_em=com_defeito)
    resumos, falhas = _rodar(completa, preparado, ['lda'])
    resumo = resumos['lda']
    assert list(resumo['selecoes_que_nao_treinaram']) == [com_defeito]
    assert 'não treina com esta seleção' in resumo['selecoes_que_nao_treinaram'][com_defeito]['erro']
    assert resumo['selecoes_medidas'] == 9 and resumo['selecoes_pedidas'] == 10
    tabela = _csv(pasta / 'lda' / 'p07_completa.csv')
    assert tabela['mascara'].tolist() == [m for m in ordem if m != com_defeito]
    assert tabela['ordem'].tolist() == list(range(1, 10))
    assert [titulo for titulo, _ in falhas] == ['LDA']
    assert 'cada uma uma vez' in falhas[0][1]['verificacao']
    assert '9 medidas de 10 pedidas; 1 que' in falhas[0][1]['detalhe']

    # Sem o defeito, a mesma chamada mede só a que faltou, e a verificação passa.
    chamadas = _contar_generalizacoes(monkeypatch)
    resumos, falhas = _rodar(completa, preparado, ['lda'])
    assert chamadas == [('lda', com_defeito)] and not falhas
    assert resumos['lda']['selecoes_que_nao_treinaram'] == {}
    assert _csv(pasta / 'lda' / 'p07_completa.csv')['mascara'].tolist() == ordem


def test_muitas_selecoes_que_nao_treinam_param_o_classificador_e_os_outros_seguem(
        preparado, completa, monkeypatch):
    _preparar_o_passo6(preparado)
    monkeypatch.setattr(completa, 'FALHAS_TOLERADAS', 2)
    original = selecao.Avaliador.desempenho

    def so_a_arvore(self, mascara):
        if self.nome_do_modelo == 'lda':
            raise ValueError('defeito em toda seleção')
        return original(self, mascara)

    monkeypatch.setattr(selecao.Avaliador, 'desempenho', so_a_arvore)
    resumos, falhas = _rodar(completa, preparado, ['lda', 'arvore'])
    pasta = preparado['pasta'] / 'p07' / 'resultados'
    # O LDA parou na terceira seleção com defeito, e os erros ficaram gravados.
    assert [(titulo, v['verificacao'][:60]) for titulo, v in falhas] == [
        ('LDA', 'A medida parou: mais de 2 seleções não puderam ser medidas. ')]
    assert sorted(p.name for p in (pasta / 'lda').iterdir()) == ['p07_completa_falhas.json']
    gravado = ler_json(pasta / 'lda' / 'p07_completa_falhas.json')
    assert gravado['selecoes_medidas'] == 0 and gravado['selecoes_pedidas'] == 10
    assert len(gravado['falhas']) == 3
    assert all('defeito em toda seleção' in f['erro'] and 'so_a_arvore' in f['onde']
               for f in gravado['falhas'].values())
    # A árvore, que vem depois, foi medida inteira.
    assert list(resumos) == ['arvore'] and resumos['arvore']['selecoes_medidas'] == 10

    # Sem o defeito, o LDA é medido e o arquivo dos erros sai.
    monkeypatch.setattr(selecao.Avaliador, 'desempenho', original)
    resumos, falhas = _rodar(completa, preparado, ['lda', 'arvore'])
    assert not falhas and resumos['lda']['selecoes_medidas'] == 10
    assert not (pasta / 'lda' / 'p07_completa_falhas.json').exists()


def test_um_classificador_que_nao_pode_ser_criado_para_antes_de_qualquer_medida(
        preparado, completa, monkeypatch):
    _preparar_o_passo6(preparado)
    original = completa.modelos.criar

    def sem_o_lightgbm(nome, seed):
        if nome == 'lightgbm':
            raise ImportError('No module named lightgbm')
        return original(nome, seed)

    monkeypatch.setattr(completa.modelos, 'criar', sem_o_lightgbm)
    chamadas = _contar_generalizacoes(monkeypatch)
    with pytest.raises(SystemExit, match='LightGBM não pôde ser criado nesta máquina'):
        _rodar(completa, preparado, ['arvore', 'lightgbm'])
    assert chamadas == []      # nem a linha de base foi medida
    assert not (preparado['pasta'] / 'p07' / 'resultados' / 'arvore').exists()


def test_a_arvore_que_nao_repete_o_passo6_e_acusada(preparado, completa):
    _preparar_o_passo6(preparado)
    # Uma contagem da matriz de confusão é trocada no arquivo do Passo 6, em uma seleção de 1
    # ou de 2 atributos que não é a linha de base.
    arquivo = preparado['pasta'] / 'p06' / 'resultados' / 'arvore' / 'p06_avaliacoes.csv'
    da_base = ler_json(arquivo.with_name('p06_resumo.json'))['escolhida']['mascara']
    tabela = _csv(arquivo)
    candidatas = tabela[(tabela['atributos'] <= QUANTOS) & (tabela['mascara'] != da_base)]
    assert len(candidatas), 'a busca de brinquedo não avaliou outra seleção pequena'
    tabela.loc[candidatas.index[0], 'vp_A'] += 1
    tabela.to_csv(arquivo, index=False)
    _, falhas = _rodar(completa, preparado)
    assert [(titulo, v['detalhe'].split('; ')[1]) for titulo, v in falhas] == [
        ('Árvore de decisão', '1 diferentes')]


# ------------------------------------------------------------------------------------
# A busca usa as medidas da medida completa
# ------------------------------------------------------------------------------------
def test_a_busca_usa_as_medidas_da_medida_completa_e_nao_treina_de_novo(preparado, completa,
                                                                        passo7, monkeypatch):
    da_base = _preparar_o_passo6(preparado)
    _rodar(completa, preparado)
    pasta = preparado['pasta'] / 'p07'
    medidas = _csv(pasta / 'resultados' / 'arvore' / 'p07_completa.csv').set_index('mascara')
    chamadas = _contar_generalizacoes(monkeypatch)
    resumo, avaliadas, fronteira, verificacoes, falhas = passo7.executar(
        preparado['config'], pasta, 'arvore', 6, 4, '', preparado['pasta'] / 'p06',
        repeticoes_da_base=2, repeticoes_da_fronteira=2)
    assert not falhas, falhas
    # Nenhuma seleção foi medida de novo: a única generalização é a da linha de base, que a
    # busca mede outra vez no fim.
    assert chamadas == [('arvore', da_base['mascara'])]
    assert resumo['busca']['selecoes_vindas_da_medida_completa'] == len(avaliadas) >= 1
    # Só as medidas novas dos tempos da fronteira treinaram modelos: 2 por solução.
    assert resumo['busca']['modelos_treinados_nesta_execucao'] == 2 * len(fronteira)
    for l in avaliadas:
        da_tabela = medidas.loc[l['mascara']]
        for coluna in ('erro', 'erro_nao_conhecido', 'segundos_de_treino',
                       'inferencia_mediana_us', 'custo', 'vp_A', 'fp_C'):
            assert l[coluna] == da_tabela[coluna]
    assert any(v['verificacao'].endswith('da medida completa com Árvore de decisão')
               and v['situacao'] == 'ok' for v in verificacoes)
    assert _situacao(verificacoes, 'veio da medida completa') == 'ok'
    # As medidas da medida completa não são copiadas para a pasta da busca.
    assert not (preparado['pasta'] / 'dados' / 'p07_nsga2_2a_passada' / 'arvore'
                / 'avaliacoes_parciais.csv').exists()
    # A mesma busca, rodada de novo, dá as mesmas seleções com os mesmos números.
    _, de_novo, *_ = passo7.executar(
        preparado['config'], pasta, 'arvore', 6, 4, '', preparado['pasta'] / 'p06',
        repeticoes_da_base=2, repeticoes_da_fronteira=2)
    assert de_novo == avaliadas

    # Sem medida completa (outro classificador), a busca mede por conta própria.
    resumo, avaliadas, *_ = passo7.executar(
        preparado['config'], pasta, 'lda', 6, 2, '', preparado['pasta'] / 'p06',
        repeticoes_da_base=2, repeticoes_da_fronteira=1)
    assert resumo['busca']['selecoes_vindas_da_medida_completa'] == 0
    assert [m for nome, m in chamadas if nome == 'lda'] == [l['mascara'] for l in avaliadas]


def test_a_busca_nao_comeca_com_a_medida_completa_pela_metade(preparado, completa, passo7,
                                                              monkeypatch):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07'
    busca = dict(pasta_do_passo6=preparado['pasta'] / 'p06', repeticoes_da_base=2,
                 repeticoes_da_fronteira=1)
    # A medida completa cai na 8ª seleção: ficam as 4 de 1 atributo e 3 das 6 de 2.
    _contar_generalizacoes(monkeypatch, parar_na=9)
    with pytest.raises(KeyboardInterrupt):
        _rodar(completa, preparado)
    monkeypatch.setattr(selecao.Avaliador, 'generalizacao', GENERALIZACAO)
    with pytest.raises(SystemExit, match='está pela metade: mediu 3 das 6 seleções de 2'):
        passo7.executar(preparado['config'], pasta, 'arvore', 6, 2, **busca)
    assert not (pasta / 'resultados' / 'arvore').exists()
    # Terminada a medida completa, a busca roda e todas as seleções vêm de lá.
    _rodar(completa, preparado)
    resumo, avaliadas, *_ = passo7.executar(preparado['config'], pasta, 'arvore', 6, 2, **busca)
    assert resumo['busca']['selecoes_vindas_da_medida_completa'] == len(avaliadas)
    # Com o resumo da medida completa na pasta e as medidas dela fora do lugar, a busca para.
    medidas = preparado['pasta'] / 'dados' / 'p07_nsga2_2a_passada' / 'completa' / 'arvore'
    medidas.rename(medidas.with_name('arvore_fora_do_lugar'))
    with pytest.raises(SystemExit, match='as medidas dela não foram achadas'):
        passo7.executar(preparado['config'], pasta, 'arvore', 6, 2, **busca)


def test_a_medida_completa_nao_comeca_se_ja_ha_busca_com_o_classificador(preparado, completa,
                                                                         passo7, monkeypatch):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07'
    passo7.executar(preparado['config'], pasta, 'lda', 6, 2, '', preparado['pasta'] / 'p06',
                    repeticoes_da_base=2, repeticoes_da_fronteira=1)
    chamadas = _contar_generalizacoes(monkeypatch)
    with pytest.raises(SystemExit, match='Já existe o resultado de uma busca com LDA'):
        _rodar(completa, preparado, ['arvore', 'lda'])
    assert chamadas == []                      # a árvore, que vinha antes, também não foi medida
    assert not (pasta / 'resultados' / 'arvore').exists()
    # Com outro classificador, a medida completa roda.
    resumos, falhas = _rodar(completa, preparado, ['arvore'])
    assert not falhas and resumos['arvore']['selecoes_medidas'] == 10


def test_a_medida_da_medida_completa_vale_antes_da_que_a_busca_guardou(passo7):
    class Avaliador:
        def desempenho(self, mascara):
            raise AssertionError('não era para medir')
        generalizacao = desempenho
    da_completa = {'110': {'erro': .1, 'erro_nao_conhecido': .2, 'segundos_de_treino': 4.0,
                           'inferencia_mediana_us': 9.0, 'mascara': '110'}}
    guardadas = {'110': {**da_completa['110'], 'segundos_de_treino': 16.0},
                 '011': {**da_completa['110'], 'mascara': '011', 'erro': .3}}
    base = {'segundos_de_treino': 1.0, 'inferencia_mediana_us': 1.0}
    busca = passo7.Busca(Avaliador(), list('abc'), base, guardadas, lambda linhas: None,
                         da_completa)
    assert busca.objetivos(selecao.mascara_do_texto('110')) == (.1, .2, 6.0)   # raiz de 4 × 9
    assert busca.objetivos(selecao.mascara_do_texto('011')) == (.3, .2, 6.0)
    assert busca.vindas_da_completa == 1
    assert busca.avaliadas['110']['segundos_de_treino'] == 4.0


# ------------------------------------------------------------------------------------
# A trava e a linha de base
# ------------------------------------------------------------------------------------
def test_so_uma_execucao_do_passo_7_de_cada_vez(preparado, completa, passo7):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07'
    trava = pasta / 'resultados' / passo7.TRAVA
    with passo7.Trava(trava, 'busca com Árvore de decisão'):
        with pytest.raises(SystemExit, match='Só uma execução roda de cada vez'):
            _rodar(completa, preparado)
        assert trava.exists()
    with pytest.raises(SystemExit, match='Classificador desconhecido'):
        _rodar(completa, preparado, ['floresta'])
    assert not trava.exists()
    # O teste rápido usa a mesma trava: também não roda junto com outra execução.
    with passo7.Trava(trava, 'medida completa (arvore)'):
        with pytest.raises(SystemExit, match='Só uma execução roda de cada vez'):
            passo7.executar(preparado['config'], pasta, 'arvore', 6, 2, '_teste_rapido',
                            preparado['pasta'] / 'p06', repeticoes_da_base=2)


def test_a_trava_de_um_processo_que_acabou_e_retirada(tmp_path, passo7, capsys):
    import platform
    acabado = subprocess.Popen([sys.executable, '-c', 'pass'])
    acabado.wait()
    trava = tmp_path / passo7.TRAVA
    no = platform.node() or '?'
    # Processo que não existe mais, nesta máquina: a trava é retirada e a execução segue.
    trava.write_text(f'busca com MLP\nprocesso {acabado.pid} em {no}, iniciado em 2026-12-27\n',
                     encoding='utf-8')
    with passo7.Trava(trava, 'medida completa (lda)'):
        assert 'medida completa (lda)' in trava.read_text(encoding='utf-8')
    assert not trava.exists() and 'não está mais rodando' in capsys.readouterr().out
    # Processo vivo (este), outra máquina ou trava sem o número do processo: continua valendo.
    import os
    for conteudo in (f'busca\nprocesso {os.getpid()} em {no}, iniciado em x\n',
                     f'busca\nprocesso {acabado.pid} em outra-maquina, iniciado em x\n',
                     'busca\nprocesso 123, iniciado em x\n', ''):
        trava.write_text(conteudo, encoding='utf-8')
        assert passo7.o_processo_acabou(conteudo) is False
        with pytest.raises(SystemExit, match='Já há uma execução do Passo 7 em andamento'):
            with passo7.Trava(trava, 'outra'):
                pass
        assert trava.read_text(encoding='utf-8') == conteudo
    assert passo7.o_processo_acabou(f'busca\nprocesso {acabado.pid} em {no}, iniciado em x') is True


def test_a_linha_de_base_nao_e_medida_de_novo_se_ja_ha_medida_completa(preparado, completa,
                                                                       passo7):
    _preparar_o_passo6(preparado)
    _rodar(completa, preparado, ['lda'])
    pasta = preparado['pasta'] / 'p07'
    arquivo = pasta / 'resultados' / 'p07_linha_de_base.json'
    base = ler_json(arquivo)
    arquivo.unlink()
    # Sem o arquivo, os próximos mediriam outros divisores: os dois scripts param antes.
    with pytest.raises(SystemExit, match='já existe resultado que usou'):
        _rodar(completa, preparado, ['arvore'])
    with pytest.raises(SystemExit, match='já existe resultado que usou'):
        passo7.executar(preparado['config'], pasta, 'arvore', 6, 2, '',
                        preparado['pasta'] / 'p06', repeticoes_da_base=2)
    assert not arquivo.exists() and not (pasta / 'resultados' / 'arvore').exists()
    salvar_json(arquivo, base)
    resumos, falhas = _rodar(completa, preparado, ['arvore'])
    assert not falhas and resumos['arvore']['linha_de_base']['medida_nesta_execucao'] is False
    assert resumos['arvore']['linha_de_base']['segundos_de_treino'] == base['segundos_de_treino']


def test_o_teste_rapido_grava_em_pastas_separadas(preparado, completa):
    _preparar_o_passo6(preparado)
    resumos, falhas = _rodar(completa, preparado, rotulo='_teste_rapido', por_quantidade=1)
    assert not falhas and resumos['arvore']['selecoes_medidas'] == 2
    assert resumos['arvore']['selecoes_pedidas_por_quantidade'] == {'1': 1, '2': 1}
    assert resumos['arvore']['selecoes_possiveis_por_quantidade'] == {'1': 4, '2': 6}
    pasta = preparado['pasta'] / 'p07' / 'resultados'
    assert sorted(p.name for p in pasta.iterdir()) == ['arvore_teste_rapido',
                                                       'p07_linha_de_base_teste_rapido.json']
    # A medida de verdade, depois, não aproveita nada do teste rápido.
    resumos, _ = _rodar(completa, preparado)
    assert resumos['arvore']['selecoes_medidas'] == 10
    assert [s['selecoes_medidas'] for s in resumos['arvore']['sessoes']] == [10]


def test_a_linha_de_base_e_conferida_a_cada_tantas_selecoes(preparado, completa):
    _preparar_o_passo6(preparado)
    resumos, _ = _rodar(completa, preparado, conferir_a_cada=4)
    conferencias = resumos['arvore']['linha_de_base']['conferencias']
    # No começo, depois de 4 e de 8 seleções, e no fim.
    assert [c['selecoes_medidas_ate_aqui'] for c in conferencias] == [0, 4, 8, 10]
    base = resumos['arvore']['linha_de_base']
    for c in conferencias:
        assert c['treino_sobre_o_do_comeco'] == c['segundos_de_treino'] / base['segundos_de_treino']
        assert c['inferencia_sobre_a_do_comeco'] == (c['inferencia_mediana_us']
                                                     / base['inferencia_mediana_us'])


# ------------------------------------------------------------------------------------
# Contas pequenas e a linha de comando
# ------------------------------------------------------------------------------------
def test_a_ocupacao_de_processadores_e_a_soma_das_sessoes(completa):
    sessoes = [{'segundos_medindo': 10.0, 'segundos_de_processador': 9.0,
                'maior_ocupacao_de_processadores': 1.02, 'selecoes_acima_do_teto': 0},
               {'segundos_medindo': 30.0, 'segundos_de_processador': 33.0,
                'maior_ocupacao_de_processadores': 1.4, 'selecoes_acima_do_teto': 3},
               {'segundos_medindo': 0.0, 'segundos_de_processador': 0.0,
                'maior_ocupacao_de_processadores': None, 'selecoes_acima_do_teto': 0}]
    assert completa.ocupacao_de_processadores(sessoes) == {
        'no_total': 42 / 40, 'maior_em_uma_selecao': 1.4, 'menor_em_uma_selecao': None,
        'selecoes_acima_do_teto': 3, 'selecoes_abaixo_do_piso': 0, 'teto': 1.05, 'piso': .95}
    com_as_menores = [{**sessoes[0], 'menor_ocupacao_de_processadores': .9,
                       'selecoes_abaixo_do_piso': 2},
                      {**sessoes[1], 'menor_ocupacao_de_processadores': .7,
                       'selecoes_abaixo_do_piso': 5}]
    resultado = completa.ocupacao_de_processadores(com_as_menores)
    assert resultado['menor_em_uma_selecao'] == .7 and resultado['selecoes_abaixo_do_piso'] == 7
    assert completa.ocupacao_de_processadores([])['no_total'] is None


def test_a_previsao_vem_da_medida_de_tempo_gravada(tmp_path, completa, capsys):
    completa.mostrar_a_previsao(tmp_path, ['lda', 'mlp'], None)       # sem o arquivo: nada
    assert capsys.readouterr().out == ''
    salvar_json(tmp_path / 'p07_tempo_resumo.json', {'por_classificador': {
        'lda': {'horas_da_medida_completa': {'horas': 1.125}},
        'mlp': {'horas_da_medida_completa': {'horas': 24.375}},
        'knn': {'horas_da_medida_completa': {'horas': None}}}})
    completa.mostrar_a_previsao(tmp_path, ['lda', 'mlp'], None)
    assert 'LDA 1,1 h; MLP 24,4 h. Soma: 25,5 h.' in capsys.readouterr().out
    completa.mostrar_a_previsao(tmp_path, ['lda', 'knn'], None)
    assert 'Soma: 1,1 h (sem contar os que não têm previsão).' in capsys.readouterr().out
    completa.mostrar_a_previsao(tmp_path, ['lda'], 2)                 # teste rápido: nada
    assert capsys.readouterr().out == ''


def test_a_linha_de_comando_passa_as_opcoes_certas(completa, monkeypatch):
    chamadas = []
    monkeypatch.setattr(completa, 'executar',
                        lambda *a, **k: (chamadas.append((a, k)), ({}, []))[1])
    monkeypatch.setattr(completa.signal, 'signal', lambda *a: None)
    monkeypatch.setattr('sys.argv', ['medida_completa.py'])
    completa.main()
    monkeypatch.setattr('sys.argv', ['medida_completa.py', '--teste-rapido', '--modelos', 'lda',
                                     'arvore', '--config', 'x.yaml'])
    completa.main()
    assert chamadas[0] == ((None, completa.PASTA, None, ''),
                           {'por_quantidade': None, 'recomecar': False})
    assert chamadas[1] == (('x.yaml', completa.PASTA, ['lda', 'arvore'], '_teste_rapido'),
                           {'por_quantidade': 2, 'recomecar': True})
    # Verificações que falham fazem o comando terminar com erro.
    monkeypatch.setattr(completa, 'executar', lambda *a, **k: ({}, [
        ('LDA', {'verificacao': 'Todas as seleções pedidas foram medidas'})]))
    with pytest.raises(SystemExit, match='1 verificação.*LDA: Todas as seleções'):
        completa.main()


# ------------------------------------------------------------------------------------
# A nota: os números da seção "Mudança de plano" saem dos arquivos e das contas
# ------------------------------------------------------------------------------------
def test_os_numeros_da_mudanca_de_plano_na_nota_sao_os_dos_arquivos(completa):
    import csv
    from ids.texto import br, milhar
    nota = (PASSO / 'NOTA.md').read_text(encoding='utf-8')
    secao = nota[nota.index('## Mudança de plano em 27/12/2026'):nota.index('## Obtido')]
    # As contagens das seleções.
    por_quantidade = [comb(37, k) for k in (1, 2, 3)]
    assert (f'{por_quantidade[0]} + {por_quantidade[1]} + {milhar(por_quantidade[2])} = '
            f'{milhar(sum(por_quantidade))} seleções por classificador') in secao
    assert len(completa.selecoes_em_ordem(37, 3, 42)) == sum(por_quantidade)
    # A ordem dos seis classificadores é a do script, com os nomes do registro.
    from ids import modelos
    titulos = [modelos.MODELOS[nome]['titulo'] for nome in completa.CLASSIFICADORES]
    assert titulos == ['LDA', 'Regressão logística', 'Árvore de decisão', 'XGBoost', 'MLP',
                       'LightGBM']
    assert 'Ordem: LDA, regressão logística, árvore de decisão, XGBoost, MLP e LightGBM' in secao
    assert f'a cada {milhar(completa.CONFERIR_A_BASE_A_CADA)} seleções' in secao
    # A previsão de horas e a ordem do mais rápido para o mais lento, pela medida de tempo.
    tempo = ler_json(PASSO / 'resultados' / 'p07_tempo_resumo.json')['por_classificador']
    horas = [tempo[nome]['horas_da_medida_completa']['horas']
             for nome in completa.CLASSIFICADORES]
    assert horas == sorted(horas)
    assert f'somam {br(sum(horas), 1)} horas de máquina' in secao
    # Os dois atributos de valores extremos, pelo diagnóstico.
    with open(PASSO / 'resultados' / 'p07_diagnostico_atributos.csv', encoding='utf-8') as arquivo:
        atributos = {l['atributo']: l for l in csv.DictReader(arquivo)}
    de_cada = [(milhar(atributos[a]['distintos_no_treino']),
                atributos[a]['distintos_no_treino_depois_da_padronizacao'])
               for a in ('DST_TO_SRC_SECOND_BYTES', 'SRC_TO_DST_SECOND_BYTES')]
    assert (f'caem de {de_cada[0][0]} para {de_cada[0][1]} e de {de_cada[1][0]} para '
            f'{de_cada[1][1]}') in ' '.join(secao.split())
    assert 'DST_TO_SRC_SECOND_BYTES e SRC_TO_DST_SECOND_BYTES' in secao
    # A variação do tempo de treino entre repetições, pela medida de tempo.
    variacoes = [br(100 * tempo[nome]['maior_variacao_do_treino_entre_repeticoes'], 1)
                 for nome in ('lda', 'regressao_logistica')]
    assert (f'variou até {variacoes[0]} % no LDA e até {variacoes[1]} % na regressão '
            'logística') in ' '.join(secao.split())
    assert ler_json(PASSO / 'resultados' / 'p07_tempo_resumo.json')['repeticoes'] == 3
    # Os dois pares de custo parecido: a diferença de custo é menor que a maior variação citada.
    sobre = ler_json(PASSO / 'resultados' / 'p07_tempo_resumo.json')['sobre_a_arvore']
    custos = {nome: sqrt(sobre[nome]['treino'] * sobre[nome]['inferencia'])
              for nome in ('lda', 'regressao_logistica', 'mlp', 'xgboost', 'lightgbm')}
    maior_variacao = tempo['regressao_logistica']['maior_variacao_do_treino_entre_repeticoes']
    for um, outro in (('lda', 'regressao_logistica'), ('mlp', 'xgboost')):
        assert max(custos[um], custos[outro]) / min(custos[um], custos[outro]) - 1 < maior_variacao
    assert 'o LDA e a regressão\nlogística, e a MLP e o XGBoost' in secao
    # Os outros pares, com a árvore em 1, diferem em mais do que isso.
    em_ordem = sorted([*custos.values(), 1.0])
    proximos = [b / a - 1 for a, b in zip(em_ordem, em_ordem[1:])]
    assert sum(1 for d in proximos if d < maior_variacao) == 2
    # As regras do script que a nota declara.
    assert f'Com mais de {completa.FALHAS_TOLERADAS} seleções assim' in secao
    assert (f'Acima de {br(completa.TETO_DE_PROCESSADORES, 2)} no total' in secao
            and f'Abaixo de {br(completa.PISO_DE_PROCESSADORES, 2)}' in secao)
    assert completa.CONFERIR_A_BASE_A_CADA_SEGUNDOS == 3600 and 'ou a cada hora' in secao


# ------------------------------------------------------------------------------------
# Cada verificação acusa quando deve
# ------------------------------------------------------------------------------------
def _situacao(itens, trecho):
    achados = [v['situacao'] for v in itens if trecho in v['verificacao']]
    assert len(achados) == 1, (trecho, [v['verificacao'] for v in itens])
    return achados[0]


def test_cada_verificacao_acusa_quando_deve(preparado, completa):
    import copy
    from test_p06_nsga2 import carregar_passo
    da_base = _preparar_o_passo6(preparado)
    _rodar(completa, preparado)
    pasta = preparado['pasta']
    passo6 = carregar_passo('p06_nsga2_1a_passada')
    ordem = completa.selecoes_em_ordem(len(ATRIBUTOS), QUANTOS, 42)
    medidas = pasta / 'dados' / 'p07_nsga2_2a_passada' / 'completa' / 'arvore'
    base = ler_json(pasta / 'p07' / 'resultados' / 'p07_linha_de_base.json')
    guardadas = passo6.ler_parciais(medidas, ler_json(medidas / 'assinatura.json'))
    certas = completa.tabela_de(guardadas, ordem, base)
    andamento = ler_json(medidas / 'andamento.json')
    # Os tempos de brinquedo variam muito: as conferências ficam com deslocamento zero, para
    # o caso sem adulteração não depender da carga da máquina dos testes.
    for conferencia in andamento['conferencias_da_linha_de_base']:
        conferencia.update(treino_sobre_o_do_comeco=1.0, inferencia_sobre_a_do_comeco=1.0)
    do_passo6 = completa.medidas_do_passo6(pasta / 'p06')
    resumo_do_lda = pasta / 'outro' / 'p07_completa_resumo.json'
    salvar_json(resumo_do_lda, {'titulo_do_modelo': 'LDA', 'linha_de_base': {
        'segundos_de_treino': base['segundos_de_treino'],
        'inferencia_mediana_us': base['inferencia_mediana_us']}})

    def verificar(linhas=certas, base=base, andamento=andamento, do_passo6=do_passo6,
                  processadores={'no_total': .99, 'maior_em_uma_selecao': 1.0,
                                 'menor_em_uma_selecao': .98, 'selecoes_acima_do_teto': 0,
                                 'selecoes_abaixo_do_piso': 0}, da_base=da_base, nome='arvore'):
        return completa.verificar(nome, linhas, ordem, base, andamento, ['A', 'B', 'C'], da_base,
                                  passo6._erro_refeito, do_passo6, [resumo_do_lda], processadores)

    def mudada(posicao, **valores):
        linhas = copy.deepcopy(certas)
        linhas[posicao].update(valores)
        return linhas

    # Sem mexer em nada, tudo passa (em uma máquina de um processador, uma não se aplica).
    assert {v['situacao'] for v in verificar()} <= {'ok', 'não se aplica: a máquina tem um '
                                                    'processador só'}
    assert len(certas) == 10 and len(do_passo6) >= 1

    # 1. Todas as seleções, uma vez cada, na ordem sorteada.
    todas = 'cada uma uma vez'
    assert _situacao(verificar(certas[:-1]), todas) == 'falhou'                  # falta uma
    assert _situacao(verificar([certas[1], certas[0]] + certas[2:]), todas) == 'falhou'  # ordem
    assert _situacao(verificar(certas[:-1] + [certas[0]]), todas) == 'falhou'    # repetida

    # 2. Os erros se refazem pelas matrizes de confusão.
    refazem = 'se refazem pelas matrizes'
    assert _situacao(verificar(mudada(3, erro=certas[3]['erro'] + 1e-6)), refazem) == 'falhou'
    assert _situacao(verificar(mudada(3, erro_nao_conhecido=certas[3]['erro_nao_conhecido']
                                      + 1e-6)), refazem) == 'falhou'
    assert _situacao(verificar(mudada(3, vp_B=certas[3]['vp_B'] + 1)), refazem) == 'falhou'

    # 3. O custo se refaz pelos tempos e pela linha de base.
    do_custo = 'O custo de cada seleção se refaz'
    assert _situacao(verificar(mudada(5, custo=certas[5]['custo'] * 1.001)), do_custo) == 'falhou'
    assert _situacao(verificar(base={**base, 'segundos_de_treino':
                                     base['segundos_de_treino'] * 2}), do_custo) == 'falhou'
    assert _situacao(verificar([]), do_custo) == 'falhou'

    # 4. O erro da linha de base é o do Passo 6.
    do_passo = 'é o da solução escolhida no Passo 6'
    assert _situacao(verificar(base={**base, 'erro': base['erro'] + 1e-6}), do_passo) == 'falhou'
    assert _situacao(verificar(da_base={**da_base, 'erro_nao_conhecido':
                                        da_base['erro_nao_conhecido'] + 1e-6}),
                     do_passo) == 'falhou'

    # 5. Só para a árvore: a seleção da linha de base e as seleções em comum com o Passo 6.
    da_selecao = 'tem os erros da linha de base'
    onde = next(i for i, l in enumerate(certas) if l['mascara'] == da_base['mascara'])
    assert _situacao(verificar(mudada(onde, erro=certas[onde]['erro'] + 1e-6)),
                     da_selecao) == 'falhou'
    assert _situacao(verificar(mudada(onde, erro_nao_conhecido=certas[onde]['erro_nao_conhecido']
                                      + 1e-6)), da_selecao) == 'falhou'
    com_o_passo6 = 'Passo 6 também mediu'
    uma = next(iter(do_passo6))
    assert _situacao(verificar(do_passo6={**do_passo6, uma: {
        **do_passo6[uma], 'erro': do_passo6[uma]['erro'] + 1e-6}}), com_o_passo6) == 'falhou'
    assert _situacao(verificar(do_passo6={**do_passo6, uma: {
        **do_passo6[uma], 'fn_C': do_passo6[uma]['fn_C'] + 1}}), com_o_passo6) == 'falhou'
    assert _situacao(verificar(do_passo6={}), com_o_passo6) == 'falhou'   # nada em comum
    de_outro = verificar(nome='lda')
    assert not any(trecho in v['verificacao'] for v in de_outro
                   for trecho in (da_selecao, com_o_passo6))

    # 6. Os divisores são os mesmos dos outros resultados gravados.
    dos_outros = 'da medida completa com LDA'
    assert _situacao(verificar(), dos_outros) == 'ok'
    assert _situacao(verificar(base={**base, 'inferencia_mediana_us':
                                     base['inferencia_mediana_us'] * 1.01}),
                     dos_outros) == 'falhou'

    # 7. A linha de base conferida ao longo da medida: o deslocamento é aviso, o erro é falha.
    def com_conferencia(**valores):
        outro = copy.deepcopy(andamento)
        outro['conferencias_da_linha_de_base'][-1].update(valores)
        return outro
    do_desvio, do_erro = 'ficaram a menos de 10 %', 'se repetiu em todas as conferências'
    calmo = {'treino_sobre_o_do_comeco': 1.05, 'inferencia_sobre_a_do_comeco': .95}
    assert _situacao(verificar(andamento=com_conferencia(**calmo)), do_desvio) == 'ok'
    for chave, valor in (('treino_sobre_o_do_comeco', 1.11), ('treino_sobre_o_do_comeco', .89),
                         ('inferencia_sobre_a_do_comeco', 1.11)):
        assert _situacao(verificar(andamento=com_conferencia(**{**calmo, chave: valor})),
                         do_desvio) == 'atenção'
    assert _situacao(verificar(andamento={**andamento, 'conferencias_da_linha_de_base': []}),
                     do_desvio) == 'atenção'
    assert _situacao(verificar(andamento=com_conferencia(**calmo)), do_erro) == 'ok'
    assert _situacao(verificar(andamento=com_conferencia(o_erro_se_repetiu=False)),
                     do_erro) == 'falhou'

    # 8. As sessões somam as seleções medidas: se não somam, é aviso.
    das_sessoes = 'As sessões registradas somam'
    assert _situacao(verificar(), das_sessoes) == 'ok'
    assert _situacao(verificar(andamento={**andamento, 'sessoes': []}), das_sessoes) == 'atenção'

    # 9. Os processadores: mais de um é falha; bem menos de um é aviso.
    import os

    def ocupando(no_total):
        return {'no_total': no_total, 'maior_em_uma_selecao': 2.0, 'menor_em_uma_selecao': .4,
                'selecoes_acima_do_teto': 4, 'selecoes_abaixo_do_piso': 3}
    mais_de_um, esperando = 'não ocupou mais de um processador', 'não ficou esperando'
    assert _situacao(verificar(), esperando) == 'ok'
    assert _situacao(verificar(processadores=ocupando(.94)), esperando) == 'atenção'
    assert _situacao(verificar(processadores=ocupando(.95)), esperando) == 'ok'
    assert _situacao(verificar(processadores=ocupando(None)), esperando) == 'atenção'
    if (os.cpu_count() or 1) > 1:
        assert _situacao(verificar(), mais_de_um) == 'ok'
        assert _situacao(verificar(processadores=ocupando(1.05)), mais_de_um) == 'ok'
        assert _situacao(verificar(processadores=ocupando(1.06)), mais_de_um) == 'falhou'
        assert _situacao(verificar(processadores=ocupando(None)), mais_de_um) == 'atenção'


# ------------------------------------------------------------------------------------
# A medida de um classificador, com um avaliador de mentira e relógios controlados
# ------------------------------------------------------------------------------------
class _AvaliadorDeMentira:
    """Devolve medidas prontas; falha nas máscaras pedidas."""

    def __init__(self, falham=(), erro=.25):
        self.falham, self.erro, self.chamadas = set(falham), erro, []

    def desempenho(self, mascara):
        chave = selecao.texto_da_mascara(mascara)
        self.chamadas.append(chave)
        if chave in self.falham:
            raise ValueError(f'não treina com {chave}')
        return {'erro': self.erro, 'segundos_de_treino': 2.0, 'inferencia_mediana_us': 3.0}

    def generalizacao(self, mascara):
        return {'erro_nao_conhecido': .5}


def _medida_de_mentira(completa, tmp_path, monkeypatch, falham=(), relogios=(10.0, 5.0),
                       **opcoes):
    """Uma Medida com 6 seleções de 4 atributos. Cada leitura do relógio avança um passo fixo."""
    from types import SimpleNamespace
    ordem = completa.selecoes_em_ordem(4, 2, 42)[:6]
    marcados = {'relogio': 0.0, 'processador': 0.0}

    def relogio():
        marcados['relogio'] += relogios[0]
        return marcados['relogio']

    def processador():
        marcados['processador'] += relogios[1]
        return marcados['processador']

    monkeypatch.setattr(completa.time, 'perf_counter', relogio)
    monkeypatch.setattr(completa.time, 'process_time', processador)
    lido = SimpleNamespace(atributos=list('abcd'),
                           mascara_da_base=selecao.mascara_do_texto('1100'))
    base = {'erro': .25, 'segundos_de_treino': 2.0, 'inferencia_mediana_us': 3.0}
    medida = completa.Medida('lda', _AvaliadorDeMentira(falham), _AvaliadorDeMentira(), lido, base,
                             ordem, tmp_path / 'medidas', {'assinatura': 1}, {},
                             completa.andamento_novo(), 2, **opcoes)
    gravacoes = []
    original = medida.gravar
    monkeypatch.setattr(medida, 'gravar', lambda: (gravacoes.append(len(medida.guardadas)),
                                                   original())[1])
    return medida, ordem, gravacoes


def test_a_ocupacao_de_cada_selecao_e_o_processador_dividido_pelo_relogio(completa, tmp_path,
                                                                          monkeypatch):
    # Em cada seleção o relógio anda 10 e o processador anda 5: ocupação de 0,5.
    medida, ordem, _ = _medida_de_mentira(completa, tmp_path, monkeypatch, gravar_a_cada=10**9)
    medida.rodar()
    sessao = medida.andamento['sessoes'][0]
    assert sessao['selecoes_medidas'] == 6 and sessao['terminada_em']
    assert sessao['segundos_medindo'] == 60 and sessao['segundos_de_processador'] == 30
    assert sessao['maior_ocupacao_de_processadores'] == .5
    assert sessao['menor_ocupacao_de_processadores'] == .5
    assert sessao['selecoes_acima_do_teto'] == 0 and sessao['selecoes_abaixo_do_piso'] == 6
    assert list(medida.guardadas) == ordem
    assert medida.guardadas[ordem[0]] == {
        'atributos': ordem[0].count('1'), 'erro': .25, 'segundos_de_treino': 2.0,
        'inferencia_mediana_us': 3.0, 'erro_nao_conhecido': .5, 'mascara': ordem[0],
        'selecao': ' '.join(a for a, m in zip('abcd', ordem[0]) if m == '1')}
    # Com o processador andando mais que o relógio, toda seleção passa do teto.
    medida, _, _ = _medida_de_mentira(completa, tmp_path / 'b', monkeypatch, relogios=(10.0, 12.0),
                                      gravar_a_cada=10**9)
    medida.rodar()
    sessao = medida.andamento['sessoes'][0]
    assert sessao['maior_ocupacao_de_processadores'] == 1.2
    assert sessao['selecoes_acima_do_teto'] == 6 and sessao['selecoes_abaixo_do_piso'] == 0
    assert completa.ocupacao_de_processadores(medida.andamento['sessoes'])['no_total'] == 1.2


def test_as_medidas_sao_gravadas_de_tempos_em_tempos_e_sempre_ao_sair(completa, tmp_path,
                                                                      monkeypatch):
    # Intervalo de zero: grava depois de cada seleção, e mais uma vez ao sair.
    medida, _, gravacoes = _medida_de_mentira(completa, tmp_path, monkeypatch, gravar_a_cada=0)
    medida.rodar()
    assert gravacoes == [1, 2, 3, 4, 5, 6, 6]
    # Intervalo enorme: só a gravação da saída.
    medida, _, gravacoes = _medida_de_mentira(completa, tmp_path / 'b', monkeypatch,
                                              gravar_a_cada=10**9)
    medida.rodar()
    assert gravacoes == [6]
    # Cada leitura do relógio anda 10, e há 3 leituras por seleção: com intervalo de 50, a
    # gravação acontece a cada duas seleções.
    medida, _, gravacoes = _medida_de_mentira(completa, tmp_path / 'c', monkeypatch,
                                              gravar_a_cada=50)
    medida.rodar()
    assert gravacoes[-1] == 6 and 2 <= len(gravacoes) <= 4 and gravacoes[0] < 6


def test_o_limite_de_selecoes_que_nao_treinam_e_contado_certo(completa, tmp_path, monkeypatch):
    ordem = completa.selecoes_em_ordem(4, 2, 42)[:6]
    monkeypatch.setattr(completa, 'FALHAS_TOLERADAS', 2)
    # Exatamente o limite: a medida segue até o fim e registra as duas.
    medida, _, _ = _medida_de_mentira(completa, tmp_path, monkeypatch, falham=ordem[1:3])
    medida.rodar()
    assert list(medida.andamento['falhas']) == ordem[1:3]
    assert list(medida.guardadas) == [ordem[0]] + ordem[3:]
    assert medida.faltam() == ordem[1:3]
    # Uma a mais: para na terceira, e o que foi medido antes fica gravado.
    medida, _, gravacoes = _medida_de_mentira(completa, tmp_path / 'b', monkeypatch,
                                              falham=ordem[1:4])
    with pytest.raises(completa.MuitasFalhas, match='mais de 2 seleções não puderam ser'):
        medida.rodar()
    assert list(medida.guardadas) == [ordem[0]] and gravacoes[-1] == 1
    assert medida.andamento['sessoes'][0]['terminada_em']
    # Na retomada, a seleção que falhou e agora treina sai da lista de falhas.
    medida.avaliador.falham = set()
    medida.rodar()
    assert medida.andamento['falhas'] == {} and medida.faltam() == []


def test_a_assinatura_so_e_gravada_depois_das_medidas(completa, tmp_path, monkeypatch):
    medida, _, _ = _medida_de_mentira(completa, tmp_path, monkeypatch, gravar_a_cada=10**9)
    monkeypatch.setattr(completa, 'salvar_csv',
                        lambda *a, **k: (_ for _ in ()).throw(OSError('disco cheio')))
    with pytest.raises(OSError, match='disco cheio'):
        medida.rodar()
    assert not (tmp_path / 'medidas' / 'assinatura.json').exists()
    assert not (tmp_path / 'medidas' / 'avaliacoes_parciais.csv').exists()
    # Sem nenhuma medida, nada é gravado: um arquivo vazio não poderia ser lido na retomada.
    completa.gravar_medidas(tmp_path / 'vazia', {'a': 1}, {}, completa.andamento_novo())
    assert not (tmp_path / 'vazia').exists()


def test_a_conferencia_da_linha_de_base_compara_os_tempos_e_o_erro(completa):
    mascara = selecao.mascara_do_texto('1100')
    base = {'erro': .25, 'segundos_de_treino': 4.0, 'inferencia_mediana_us': 1.5}
    conferencia = completa.conferir_a_linha_de_base(_AvaliadorDeMentira(), mascara, base, 3, 7)
    assert conferencia['selecoes_medidas_ate_aqui'] == 7
    assert conferencia['segundos_de_treino'] == 2.0 and conferencia['inferencia_mediana_us'] == 3.0
    assert conferencia['treino_sobre_o_do_comeco'] == .5
    assert conferencia['inferencia_sobre_a_do_comeco'] == 2.0
    assert conferencia['o_erro_se_repetiu'] is True
    outra = completa.conferir_a_linha_de_base(_AvaliadorDeMentira(erro=.26), mascara, base, 3, 0)
    assert outra['o_erro_se_repetiu'] is False


def test_o_pedido_de_parada_vira_uma_saida_que_grava(completa, monkeypatch):
    registrados = {}
    monkeypatch.setattr(completa.signal, 'signal',
                        lambda sinal, funcao: registrados.update({sinal: funcao}))
    monkeypatch.setattr(completa, 'executar', lambda *a, **k: ({}, []))
    monkeypatch.setattr('sys.argv', ['medida_completa.py'])
    completa.main()
    assert list(registrados) == [completa.signal.SIGTERM]
    with pytest.raises(SystemExit, match='continua de onde parou'):
        registrados[completa.signal.SIGTERM](15, None)


# ------------------------------------------------------------------------------------
# O teste rápido recomeça do zero; arquivos danificados; conferência por tempo
# ------------------------------------------------------------------------------------
def test_o_teste_rapido_apaga_o_que_o_anterior_deixou_e_mede_de_novo(preparado, completa, passo7,
                                                                     monkeypatch):
    _preparar_o_passo6(preparado)
    pasta = preparado['pasta'] / 'p07'
    rapido = dict(rotulo='_teste_rapido', por_quantidade=1, recomecar=True)
    # Sobra de um teste rápido da busca, de antes: sem a limpeza ela barraria a linha de base.
    passo7.executar(preparado['config'], pasta, 'arvore', 6, 2, '_teste_rapido',
                    preparado['pasta'] / 'p06', repeticoes_da_base=3, repeticoes_da_fronteira=1)
    assert (pasta / 'resultados' / 'arvore_teste_rapido' / 'p07_resumo.json').exists()
    # Um resultado de verdade, que a limpeza não pode tocar.
    _rodar(completa, preparado, ['lda'])
    de_verdade = (pasta / 'resultados' / 'lda' / 'p07_completa.csv').read_bytes()
    base_de_verdade = (pasta / 'resultados' / 'p07_linha_de_base.json').read_bytes()

    chamadas = _contar_generalizacoes(monkeypatch)
    resumos, falhas = _rodar(completa, preparado, **rapido)
    assert not falhas and resumos['arvore']['selecoes_medidas'] == 2
    assert not (pasta / 'resultados' / 'arvore_teste_rapido' / 'p07_resumo.json').exists()
    assert len(chamadas) == 3                    # a linha de base e as 2 seleções
    # O segundo teste rápido mede tudo de novo, em vez de dizer que já estava pronto.
    chamadas = _contar_generalizacoes(monkeypatch)
    resumos, falhas = _rodar(completa, preparado, **rapido)
    assert not falhas and len(chamadas) == 3
    assert [s['selecoes_medidas'] for s in resumos['arvore']['sessoes']] == [2]
    assert (pasta / 'resultados' / 'lda' / 'p07_completa.csv').read_bytes() == de_verdade
    assert (pasta / 'resultados' / 'p07_linha_de_base.json').read_bytes() == base_de_verdade
    # A medida de verdade nunca recomeça do zero.
    with pytest.raises(SystemExit, match='Só o teste rápido recomeça do zero'):
        _rodar(completa, preparado, recomecar=True)
    for rotulo in ('', '/..', '_outro'):
        with pytest.raises(ValueError, match='Só o teste rápido pode ser apagado'):
            completa.apagar_o_teste_rapido(passo7, None, pasta / 'resultados', rotulo)
        with pytest.raises(SystemExit, match='Só o teste rápido recomeça do zero'):
            _rodar(completa, preparado, rotulo=rotulo, recomecar=True)
    assert (pasta / 'resultados' / 'lda' / 'p07_completa.csv').read_bytes() == de_verdade
    # O teste rápido da busca, depois do da medida completa, roda e mede por conta própria.
    resumo, avaliadas, *_ = passo7.executar(
        preparado['config'], pasta, 'arvore', 6, 2, '_teste_rapido', preparado['pasta'] / 'p06',
        repeticoes_da_base=2, repeticoes_da_fronteira=1)
    assert resumo['busca']['selecoes_vindas_da_medida_completa'] == 0 and len(avaliadas) >= 1


@pytest.mark.parametrize('dano', ['cortado', 'vazio', 'andamento'])
def test_as_medidas_danificadas_param_a_execucao_antes_de_medir(preparado, completa, monkeypatch,
                                                                dano):
    _preparar_o_passo6(preparado)
    _contar_generalizacoes(monkeypatch, parar_na=6)
    with pytest.raises(KeyboardInterrupt):
        _rodar(completa, preparado)
    medidas = preparado['pasta'] / 'dados' / 'p07_nsga2_2a_passada' / 'completa' / 'arvore'
    arquivo = medidas / 'avaliacoes_parciais.csv'
    if dano == 'cortado':                         # a última linha fica pela metade
        texto = arquivo.read_text(encoding='utf-8')
        arquivo.write_text(texto[:len(texto) - len(texto.splitlines()[-1]) // 2 - 1],
                           encoding='utf-8')
    elif dano == 'vazio':
        arquivo.write_text('', encoding='utf-8')
    else:
        (medidas / 'andamento.json').write_text('', encoding='utf-8')
    chamadas = _contar_generalizacoes(monkeypatch)
    with pytest.raises(SystemExit, match='Nada foi medido. Se o arquivo ficou danificado'):
        _rodar(completa, preparado)
    assert chamadas == []
    assert not (preparado['pasta'] / 'p07' / 'resultados' / 'arvore').exists()


def test_a_linha_de_base_tambem_e_conferida_por_tempo(completa, tmp_path, monkeypatch):
    # Por contagem: no começo e a cada 2 seleções.
    medida, _, _ = _medida_de_mentira(completa, tmp_path, monkeypatch, gravar_a_cada=10**9,
                                      conferir_a_cada=2, conferir_a_cada_segundos=0)
    medida.rodar()
    assert [c['selecoes_medidas_ate_aqui']
            for c in medida.andamento['conferencias_da_linha_de_base']] == [0, 2, 4, 6]
    # Por tempo: cada leitura do relógio anda 10; com 1 segundo de intervalo, toda seleção.
    medida, _, _ = _medida_de_mentira(completa, tmp_path / 'b', monkeypatch, gravar_a_cada=10**9,
                                      conferir_a_cada=0, conferir_a_cada_segundos=1)
    medida.rodar()
    assert [c['selecoes_medidas_ate_aqui']
            for c in medida.andamento['conferencias_da_linha_de_base']] == [0, 1, 2, 3, 4, 5, 6]
    # Sem contagem e com intervalo enorme: só a do começo.
    medida, _, _ = _medida_de_mentira(completa, tmp_path / 'c', monkeypatch, gravar_a_cada=10**9,
                                      conferir_a_cada=0, conferir_a_cada_segundos=10**9)
    medida.rodar()
    assert len(medida.andamento['conferencias_da_linha_de_base']) == 1


def test_as_medidas_do_passo6_vem_da_busca_e_do_complemento(completa, tmp_path):
    pasta = tmp_path / 'resultados' / 'arvore'
    pasta.mkdir(parents=True)
    (pasta / 'p06_avaliacoes.csv').write_text('mascara,erro,vp_A\n0011,0.25,7\n0100,0.5,3\n',
                                              encoding='utf-8')
    assert completa.medidas_do_passo6(tmp_path) == {
        '0011': {'mascara': '0011', 'erro': .25, 'vp_A': 7},
        '0100': {'mascara': '0100', 'erro': .5, 'vp_A': 3}}
    (pasta / 'p06_pequenas.csv').write_text('mascara,erro,vp_A\n0100,0.9,1\n1000,0.75,2\n',
                                            encoding='utf-8')
    juntas = completa.medidas_do_passo6(tmp_path)
    assert sorted(juntas) == ['0011', '0100', '1000']
    assert juntas['1000']['erro'] == .75 and juntas['0100']['erro'] == .5   # vale a da busca
    assert completa.medidas_do_passo6(tmp_path / 'sem_nada') == {}


def test_a_trava_vale_quando_o_sistema_nao_deixa_perguntar_pelo_processo(passo7, monkeypatch):
    import platform
    conteudo = f"busca\nprocesso 4321 em {platform.node() or '?'}, iniciado em x"

    def negado(pid, sinal):
        raise PermissionError
    monkeypatch.setattr(passo7.os, 'kill', negado)
    assert passo7.o_processo_acabou(conteudo) is False        # existe, de outro usuário

    def sumiu(pid, sinal):
        raise ProcessLookupError
    monkeypatch.setattr(passo7.os, 'kill', sumiu)
    assert passo7.o_processo_acabou(conteudo) is True
    monkeypatch.setattr(passo7.os, 'kill', lambda pid, sinal: None)
    assert passo7.o_processo_acabou(conteudo) is False        # existe
