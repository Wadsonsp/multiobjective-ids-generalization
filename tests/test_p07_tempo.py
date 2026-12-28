"""Passo 7, preparação: a medida do tempo de treino e de inferência de cada classificador.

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
                                     repeticoes=2, outras=1, classificadores=['lda', 'mlp'])

    assert lidos and not any('teste' in Path(c).name for c in lidos)
    escolhida = ler_json(preparado['pasta'] / 'p06' / 'resultados' / 'arvore'
                         / 'p06_resumo.json')['escolhida']
    assert resumo['linha_de_base']['mascara'] == escolhida['mascara']
    assert resumo['atributos_por_selecao'] == escolhida['atributos']
    assert resumo['o_erro_da_linha_de_base_se_repete'] is True
    assert resumo['por_classificador']['arvore']['erro_da_linha_de_base'] == escolhida['erro']

    # As seleções de outras quantidades de atributos são conferidas em outro teste; aqui
    # ficam as da quantidade da linha de base.
    todas_as_medidas = medidas
    medidas = [m for m in medidas if m['atributos'] == escolhida['atributos']]
    # 3 classificadores × 2 seleções × 2 repetições. A árvore não foi pedida e é medida
    # mesmo assim, em primeiro lugar, porque é a linha de base.
    assert len(medidas) == 12
    assert list(dict.fromkeys(m['classificador'] for m in medidas)) == ['arvore', 'lda', 'mlp']
    assert {m['selecao'] for m in medidas} == {'atributos da linha de base', 'sorteada 1'}
    assert all(m['atributos'] == escolhida['atributos'] for m in medidas)
    for m in medidas:
        assert m['segundos_de_treino'] >= 0 and m['inferencia_mediana_us'] > 0
        # A generalização é medida só na primeira repetição de cada seleção.
        assert (m['segundos_da_generalizacao'] is not None) == (m['repeticao'] == 1)
        # Tempo de processador ÷ tempo de relógio: um processador dá perto de 1. Os dois
        # relógios são conferidos com valores conhecidos em outro teste, mais abaixo.
        assert 0 < m['processadores_ocupados'] < 2
        assert (m['processadores_ocupados_na_generalizacao'] is not None) == (m['repeticao'] == 1)

    # O erro não depende da repetição: mesma seed, mesmo modelo.
    for nome in ('arvore', 'lda', 'mlp'):
        assert resumo['por_classificador'][nome]['o_erro_se_repete_entre_repeticoes'] is True
        # A maior e a menor contam as medidas do desempenho e as da generalização, em todas
        # as quantidades de atributos.
        dele = [m for m in todas_as_medidas if m['classificador'] == nome]
        todas = ([m['processadores_ocupados'] for m in dele]
                 + [m['processadores_ocupados_na_generalizacao'] for m in dele
                    if m['repeticao'] == 1])
        assert len(todas) >= 6
        assert resumo['por_classificador'][nome]['maior_ocupacao_de_processadores'] == max(todas)
        assert resumo['por_classificador'][nome]['menor_ocupacao_de_processadores'] == min(todas)
        for rotulo in ('atributos da linha de base', 'sorteada 1'):
            erros = {m['erro'] for m in medidas
                     if m['classificador'] == nome and m['selecao'] == rotulo}
            assert len(erros) == 1

    assert resumo['todos_ocuparam_um_processador'] == all(
        d['maior_ocupacao_de_processadores'] <= resumo['teto_de_processadores']
        for d in resumo['por_classificador'].values())

    # As razões entre cada classificador e a árvore, refeitas a partir das linhas gravadas.
    gravadas = _csv(pasta / 'resultados' / 'p07_tempo.csv')
    assert len(gravadas) == len(todas_as_medidas)
    assert (gravadas['atributos'] == escolhida['atributos']).sum() == 12
    base = gravadas[gravadas['selecao'] == 'atributos da linha de base']
    mediana = base.groupby('classificador')[['segundos_de_treino',
                                             'inferencia_mediana_us']].median()
    assert set(resumo['sobre_a_arvore']) == {'lda', 'mlp'}
    for nome, razao in resumo['sobre_a_arvore'].items():
        assert razao['inferencia'] == pytest.approx(
            mediana.loc[nome, 'inferencia_mediana_us']
            / mediana.loc['arvore', 'inferencia_mediana_us'])
        if mediana.loc['arvore', 'segundos_de_treino'] > 0:
            assert razao['treino'] == pytest.approx(
                mediana.loc[nome, 'segundos_de_treino']
                / mediana.loc['arvore', 'segundos_de_treino'])
        else:
            assert razao['treino'] is None
    assert resumo['maquina']['processadores'] >= 1
    assert {'xgboost', 'lightgbm', 'threadpoolctl'} <= set(resumo['maquina'])
    # O que fica gravado como evidência do limite: cada biblioteca de cálculo, em 1.
    assert resumo['bibliotecas_dentro_do_limite']
    assert all(b['processadores'] == 1 for b in resumo['bibliotecas_dentro_do_limite'])
    # O tempo de treino não é arredondado para o milésimo de segundo.
    assert any(round(m['segundos_de_treino'], 3) != m['segundos_de_treino'] for m in medidas)
    assert resumo['por_classificador']['mlp']['epocas']
    gravado = ler_json(pasta / 'resultados' / 'p07_tempo_resumo.json')
    assert gravado['selecoes_medidas'] == 2
    # A medida terminou: o que foi gravado por último é o resumo inteiro.
    assert gravado['medida_completa'] is True and resumo['medida_completa'] is True
    assert gravado['classificadores_medidos'] == gravado['classificadores_pedidos'] == [
        'arvore', 'lda', 'mlp']
    assert set(gravado['por_classificador']) == {'arvore', 'lda', 'mlp'}
    assert gravado['segundos'] == resumo['segundos']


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
    # A pasta dos resultados pode existir, por causa da trava, mas nada fica nela.
    assert not list((preparado['pasta'] / 'p07' / 'resultados').glob('*'))


def test_a_arvore_e_sempre_medida_em_primeiro_lugar_e_o_knn_por_ultimo(medir):
    from ids import modelos
    # Sem pedido, todos os classificadores do registro.
    assert medir.classificadores_medidos() == medir.CLASSIFICADORES
    assert set(medir.CLASSIFICADORES) == set(modelos.MODELOS) and len(medir.CLASSIFICADORES) == 9
    assert medir.CLASSIFICADORES[0] == 'arvore' and medir.CLASSIFICADORES[-1] == 'knn'
    # O kNN vai para o fim onde quer que seja pedido; os outros ficam na ordem pedida.
    assert medir.classificadores_medidos(['knn', 'lda', 'knn']) == ('arvore', 'lda', 'knn')
    assert medir.classificadores_medidos(['knn', 'xgboost', 'arvore', 'lda']) == (
        'arvore', 'xgboost', 'lda', 'knn')
    assert medir.classificadores_medidos(['knn']) == ('arvore', 'knn')
    assert medir.classificadores_medidos(['mlp', 'arvore']) == ('arvore', 'mlp')
    assert medir.classificadores_medidos([]) == ('arvore',)
    with pytest.raises(SystemExit, match='Classificador desconhecido: svm'):
        medir.classificadores_medidos(['svm'])


def test_a_linha_de_comando_da_medida_escolhe_os_classificadores(medir, monkeypatch):
    chamadas = []
    monkeypatch.setattr(medir, 'executar', lambda *a, **k: chamadas.append((a, k)))
    monkeypatch.setattr('sys.argv', ['medir_tempo.py'])
    medir.main()
    monkeypatch.setattr('sys.argv', ['medir_tempo.py', '--modelos', 'lda', 'xgboost'])
    medir.main()
    monkeypatch.setattr('sys.argv', ['medir_tempo.py', '--quantidades', '1', '2', '10'])
    medir.main()
    monkeypatch.setattr('sys.argv', ['medir_tempo.py', '--quantidades'])
    medir.main()
    assert chamadas == [
        ((None,), {'classificadores': None, 'quantidades': None}),
        ((None,), {'classificadores': ['lda', 'xgboost'], 'quantidades': None}),
        ((None,), {'classificadores': None, 'quantidades': [1, 2, 10]}),
        # Sem nenhum número: só 1, 2, 3, a quantidade da linha de base e o total.
        ((None,), {'classificadores': None, 'quantidades': []})]


def test_a_medida_roda_com_os_nove_classificadores(preparado, medir, capsys):
    rodar(preparado)
    resumo, medidas = medir.executar(preparado['config'], preparado['pasta'] / 'p07',
                                     preparado['pasta'] / 'p06', repeticoes=1, outras=1)
    # 9 classificadores × 2 seleções × 1 repetição na quantidade da linha de base, na ordem do
    # registro, com a árvore primeiro e o kNN por último.
    da_base = resumo['atributos_por_selecao']
    assert sum(1 for m in medidas if m['atributos'] == da_base) == 18
    assert tuple(dict.fromkeys(m['classificador'] for m in medidas)) == medir.CLASSIFICADORES
    assert set(resumo['sobre_a_arvore']) == set(medir.CLASSIFICADORES) - {'arvore'}
    assert resumo['o_erro_da_linha_de_base_se_repete'] is True
    # O tamanho que cada classificador informa chega às linhas gravadas.
    por_nome = {m['classificador']: m for m in medidas}
    assert por_nome['random_forest']['arvores'] == por_nome['xgboost']['arvores'] == 100
    assert por_nome['knn']['registros_guardados'] > 0 and por_nome['mlp']['epocas'] >= 1
    assert 1 <= por_nome['regressao_logistica']['iteracoes'] <= 100
    tela = capsys.readouterr().out
    for d in resumo['por_classificador'].values():
        assert f"  {d['titulo']}: treino de" in tela
    assert 'ocuparam um processador' in tela or 'ocupou mais de um processador' in tela


def _medida(nome, ocupados, na_generalizacao=None, selecao='atributos da linha de base'):
    return {'classificador': nome, 'selecao': selecao, 'repeticao': 1, 'atributos': 2,
            'erro': 0.1, 'segundos_de_treino': 0.5, 'inferencia_mediana_us': 2.0,
            'segundos_do_desempenho': 1.0, 'processadores_ocupados': ocupados,
            'processadores_ocupados_na_generalizacao': na_generalizacao,
            'segundos_da_generalizacao': 1.0, 'erro_nao_conhecido': 0.2, 'nomes': 'a b'}


def test_o_resumo_acusa_quem_ocupa_mais_de_um_processador(medir, monkeypatch, capsys):
    """Com medidas inventadas: o teto, a maior e a menor razão e o aviso na tela."""
    escolhida = {'atributos': 2, 'erro': 0.1, 'selecao': 'a b', 'mascara': '11'}
    monkeypatch.setattr(medir.os, 'cpu_count', lambda: 88)
    assert medir.TETO_DE_PROCESSADORES == 1.05

    def resumo_de(medidas):
        return medir.resumir(medidas, escolhida, 1, 1, 42, 2, ('arvore', 'lda'))

    dentro = resumo_de([_medida('arvore', 0.99, 1.00), _medida('lda', 1.01, 1.04)])
    assert dentro['todos_ocuparam_um_processador'] is True
    assert dentro['a_conferencia_dos_processadores_vale'] is True
    assert dentro['por_classificador']['lda']['maior_ocupacao_de_processadores'] == 1.04
    assert dentro['por_classificador']['lda']['menor_ocupacao_de_processadores'] == 1.01
    medir.mostrar(dentro)
    assert 'Todos os classificadores ocuparam um processador.' in capsys.readouterr().out

    # Um classificador que ocupa um processador e meio no desempenho.
    fora = resumo_de([_medida('arvore', 0.99, 1.00), _medida('lda', 1.5, 1.0)])
    assert fora['todos_ocuparam_um_processador'] is False
    medir.mostrar(fora)
    assert 'ocupou mais de um processador' in capsys.readouterr().out
    # E um que só passa do teto na generalização.
    so_na_generalizacao = resumo_de([_medida('arvore', 0.99, 1.00), _medida('lda', 1.0, 1.06)])
    assert so_na_generalizacao['todos_ocuparam_um_processador'] is False
    # Exatamente no teto ainda é um processador.
    assert resumo_de([_medida('arvore', 1.0, 1.0),
                      _medida('lda', 1.05, 1.0)])['todos_ocuparam_um_processador'] is True

    # Em máquina de um processador a conta não distingue nada, e a tela diz isso.
    monkeypatch.setattr(medir.os, 'cpu_count', lambda: 1)
    de_um = resumo_de([_medida('arvore', 0.99, 1.00), _medida('lda', 1.0, 1.0)])
    assert de_um['a_conferencia_dos_processadores_vale'] is False
    medir.mostrar(de_um)
    assert 'não prova nada aqui' in capsys.readouterr().out


def test_a_razao_e_o_tempo_de_processador_dividido_pelo_de_relogio(preparado, medir, monkeypatch):
    """Com um relógio de processador que anda duas vezes mais rápido, a razão tem de dar 2.

    Pega a conta invertida (relógio ÷ processador), que daria 0,5, e a conta que devolve
    sempre 1. O relógio é trocado, em vez de ocupar dois processadores de verdade, para o
    teste não depender de a máquina estar livre.
    """
    relogio = medir.time.perf_counter
    monkeypatch.setattr(medir.time, 'process_time', lambda: 2 * relogio())
    rodar(preparado)
    resumo, medidas = medir.executar(preparado['config'], preparado['pasta'] / 'p07',
                                     preparado['pasta'] / 'p06', repeticoes=1, outras=0,
                                     classificadores=['lda'])
    assert medidas
    for m in medidas:
        assert m['processadores_ocupados'] == pytest.approx(2, rel=.05)
        assert m['processadores_ocupados_na_generalizacao'] == pytest.approx(2, rel=.05)
    assert resumo['todos_ocuparam_um_processador'] is False
    for d in resumo['por_classificador'].values():
        assert d['maior_ocupacao_de_processadores'] == pytest.approx(2, rel=.05)
        assert d['menor_ocupacao_de_processadores'] == pytest.approx(2, rel=.05)


def test_a_medida_interrompida_guarda_os_classificadores_que_terminaram(preparado, medir,
                                                                       monkeypatch):
    """Se a execução para no meio de um classificador, as medidas dos anteriores ficam."""
    from sklearn.tree import DecisionTreeClassifier

    from ids import modelos

    class Interrompido(DecisionTreeClassifier):
        def fit(self, X, y):
            raise KeyboardInterrupt   # como um Ctrl+C durante o treino

    monkeypatch.setitem(modelos.MODELOS, 'interrompido', {
        'titulo': 'Interrompido', 'configuracao': '',
        'criar': lambda seed: Interrompido(random_state=seed)})
    rodar(preparado)
    pasta = preparado['pasta'] / 'p07'
    with pytest.raises(KeyboardInterrupt):
        medir.executar(preparado['config'], pasta, preparado['pasta'] / 'p06', repeticoes=2,
                       outras=1, classificadores=['lda', 'interrompido', 'knn'])

    resumo = ler_json(pasta / 'resultados' / 'p07_tempo_resumo.json')
    assert resumo['medida_completa'] is False
    assert resumo['classificadores_pedidos'] == ['arvore', 'lda', 'interrompido', 'knn']
    assert resumo['classificadores_medidos'] == ['arvore', 'lda']
    assert resumo['classificadores_que_faltam'] == ['interrompido', 'knn']
    assert resumo['iniciada_em']
    assert not (pasta / 'resultados' / 'p07_tempo.csv.novo').exists()
    assert set(resumo['por_classificador']) == {'arvore', 'lda'}
    assert set(resumo['sobre_a_arvore']) == {'lda'}
    gravadas = _csv(pasta / 'resultados' / 'p07_tempo.csv')
    # 2 classificadores terminados × 2 seleções × 2 repetições; nada do que foi interrompido.
    assert (gravadas['atributos'] == resumo['atributos_por_selecao']).sum() == 8
    assert set(gravadas['classificador']) == {'arvore', 'lda'}


def test_as_selecoes_de_outras_quantidades(medir):
    """Com 37 atributos e a linha de base de 3: 1, 2, 5, 10, 16, 20 e todos os 37."""
    assert medir.QUANTIDADES == (1, 2, 5, 10, 16, 20) and medir.SELECOES_POR_QUANTIDADE == 2
    pares = medir.selecoes_de_outras_quantidades(37, medir.QUANTIDADES, 2, 42, da_base=3)
    quantidades = [quantos for quantos, _ in pares]
    # Da menor para a maior, duas de cada; com todos os atributos só existe uma seleção.
    assert quantidades == [1, 1, 2, 2, 5, 5, 10, 10, 16, 16, 20, 20, 37]
    assert all(mascara.sum() == quantos and len(mascara) == 37 for quantos, mascara in pares)
    assert len({tuple(mascara) for _, mascara in pares}) == 13
    # O mesmo sorteio com a mesma seed, e outro com outra.
    de_novo = medir.selecoes_de_outras_quantidades(37, medir.QUANTIDADES, 2, 42, da_base=3)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(pares, de_novo))
    outra = medir.selecoes_de_outras_quantidades(37, medir.QUANTIDADES, 2, 7, da_base=3)
    assert not all(np.array_equal(a[1], b[1]) for a, b in zip(pares, outra))
    # A quantidade da linha de base fica de fora, mesmo se pedida; as acima do total também.
    assert [q for q, _ in medir.selecoes_de_outras_quantidades(37, (3, 5, 99), 1, 42, 3)] == [
        5, 37]
    # Com poucos atributos: só as quantidades que existem, e quantas seleções houver.
    assert [q for q, _ in medir.selecoes_de_outras_quantidades(4, medir.QUANTIDADES, 2, 42, 2)
            ] == [1, 1, 4]
    assert [q for q, _ in medir.selecoes_de_outras_quantidades(4, (), 2, 42, 2)] == [4]
    assert [q for q, _ in medir.selecoes_de_outras_quantidades(4, (), 2, 42, 4)] == []
    assert [q for q, _ in medir.selecoes_de_outras_quantidades(2, (1,), 5, 42, 2)] == [1, 1]


def test_as_horas_da_medida_completa_saem_das_selecoes_possiveis(medir):
    """37 de 1 atributo, 666 de 2 e 7.770 de 3, cada uma pelo tempo medido na sua quantidade."""
    def medida(atributos, desempenho, generalizacao, selecao):
        return {**_medida('lda', 1.0, 1.0, selecao), 'atributos': atributos,
                'segundos_do_desempenho': desempenho, 'segundos_da_generalizacao': generalizacao}

    medidas = [medida(1, 1.0, 1.0, 'a'), medida(1, 2.0, 2.0, 'b'),      # média de 3 s
               medida(2, 2.0, 3.0, 'c'),                                # 5 s
               medida(3, 4.0, 6.0, 'd'), medida(3, 5.0, None, 'd'),     # 10 s; sem generalização
               medida(10, 50.0, 50.0, 'e')]                            # não entra na conta
    horas = medir.horas_da_medida_completa(medidas, 37)
    assert horas['selecoes_possiveis'] == 37 + 666 + 7770 == 8473
    assert horas['por_quantidade']['1'] == {'selecoes_possiveis': 37,
                                           'horas': pytest.approx(37 * 3 / 3600)}
    assert horas['por_quantidade']['2']['horas'] == pytest.approx(666 * 5 / 3600)
    assert horas['por_quantidade']['3']['horas'] == pytest.approx(7770 * 10 / 3600)
    assert horas['horas'] == pytest.approx((37 * 3 + 666 * 5 + 7770 * 10) / 3600)
    por_quantidade = medir.por_quantidade_de(medidas)
    assert list(por_quantidade) == ['1', '2', '3', '10']
    assert por_quantidade['1']['selecoes'] == 2 and por_quantidade['3']['selecoes'] == 1
    assert por_quantidade['10']['segundos_por_selecao_completa'] == 100.0
    # Faltando uma das três quantidades, não há total.
    sem_a_de_2 = medir.horas_da_medida_completa([m for m in medidas if m['atributos'] != 2], 37)
    assert sem_a_de_2['horas'] is None and sem_a_de_2['por_quantidade']['2']['horas'] is None
    assert sem_a_de_2['por_quantidade']['3']['horas'] == pytest.approx(7770 * 10 / 3600)
    # Com menos de 3 atributos no total, a conta fica nas quantidades que existem.
    assert list(medir.horas_da_medida_completa(medidas, 2)['por_quantidade']) == ['1', '2']


def test_a_medida_inclui_outras_quantidades_de_atributos(preparado, medir, capsys):
    rodar(preparado)
    resumo, medidas = medir.executar(preparado['config'], preparado['pasta'] / 'p07',
                                     preparado['pasta'] / 'p06', repeticoes=2, outras=1,
                                     classificadores=['lda'])
    da_base, total = resumo['atributos_por_selecao'], resumo['atributos']
    esperadas = [q for q, _ in medir.selecoes_de_outras_quantidades(
        total, medir.quantidades_medidas(), 2, resumo['seed'], da_base)]
    assert esperadas and resumo['selecoes_de_outras_quantidades'] == len(esperadas)
    for nome in ('arvore', 'lda'):
        dele = [m for m in medidas if m['classificador'] == nome]
        # Primeiro as da quantidade da linha de base, com repetições; depois as outras, da
        # menor para a maior, uma vez cada, com a generalização medida.
        assert [m['atributos'] for m in dele] == [da_base] * 4 + esperadas
        outras = dele[4:]
        assert all(m['repeticao'] == 1 and m['segundos_da_generalizacao'] is not None
                   for m in outras)
        assert all(m['selecao'].startswith(f"{m['atributos']} atributos, sorteada ")
                   for m in outras)
        assert all(len(m['nomes'].split()) == m['atributos'] for m in dele)
        d = resumo['por_classificador'][nome]
        assert list(d['por_quantidade']) == [str(q) for q in sorted({da_base, *esperadas})]
        # Os números de sempre continuam sendo os da quantidade da linha de base.
        da_quantidade_da_base = dele[:4]
        treinos = [m['segundos_de_treino'] for m in da_quantidade_da_base]
        inferencias = [m['inferencia_mediana_us'] for m in da_quantidade_da_base]
        completas = [m['segundos_do_desempenho'] + m['segundos_da_generalizacao']
                     for m in da_quantidade_da_base if m['repeticao'] == 1]
        assert d['treino_mediano_s'] == pytest.approx(np.median(treinos))
        assert d['treino_minimo_s'] == min(treinos) and d['treino_maximo_s'] == max(treinos)
        assert d['inferencia_mediana_us'] == pytest.approx(np.median(inferencias))
        assert d['segundos_por_selecao_completa'] == pytest.approx(np.mean(completas))
        assert d['segundos_por_selecao_completa_minimo'] == min(completas)
        assert d['segundos_por_selecao_completa_maximo'] == max(completas)
        assert d['horas_estimadas_da_busca'] == pytest.approx(
            np.mean(completas) * resumo['avaliacoes_da_busca'] / 3600)
        maiores = [(max(v) - min(v)) / np.median(v) for v in (treinos[:2], treinos[2:])]
        assert d['maior_variacao_do_treino_entre_repeticoes'] == pytest.approx(max(maiores))
        assert d['treino_por_selecao_s'] == {
            'menor': pytest.approx(min(np.median(treinos[:2]), np.median(treinos[2:]))),
            'maior': pytest.approx(max(np.median(treinos[:2]), np.median(treinos[2:])))}
        assert d['por_quantidade'][str(da_base)]['selecoes'] == 2
        # 1, 2 e 3 atributos são sempre medidos (até o total), para a estimativa das horas.
        assert {str(k) for k in (1, 2, 3) if k <= total} <= set(d['por_quantidade'])
        assert d['horas_da_medida_completa']['horas'] is not None
    tela = capsys.readouterr().out
    assert f'{total} atributos (1 seleção)' in tela and '(1 seleções)' not in tela
    assert medir.nome_da_quantidade('1', 1) == '1 atributo (1 seleção)'
    assert medir.nome_da_quantidade(5, 2) == '5 atributos (2 seleções)'
    assert medir.quantidades_medidas() == (1, 2, 3, 5, 10, 16, 20)
    assert medir.quantidades_medidas([]) == (1, 2, 3) and medir.quantidades_medidas([10]) == (
        1, 2, 3, 10)


def test_a_medida_interrompida_no_comeco_nao_deixa_os_arquivos_da_execucao_anterior(
        preparado, medir, monkeypatch):
    """Uma execução completa e, depois, outra que cai já na árvore: nada da primeira sobra."""
    from ids import selecao
    rodar(preparado)
    pasta = preparado['pasta'] / 'p07'
    medir.executar(preparado['config'], pasta, preparado['pasta'] / 'p06', repeticoes=1,
                   outras=0, classificadores=['lda'])
    anterior = ler_json(pasta / 'resultados' / 'p07_tempo_resumo.json')
    assert anterior['medida_completa'] is True and anterior['classificadores_que_faltam'] == []
    assert len(_csv(pasta / 'resultados' / 'p07_tempo.csv')) > 0

    def cair(*argumentos, **opcoes):
        raise KeyboardInterrupt

    monkeypatch.setattr(selecao.Avaliador, 'desempenho', cair)
    with pytest.raises(KeyboardInterrupt):
        medir.executar(preparado['config'], pasta, preparado['pasta'] / 'p06', repeticoes=1,
                       outras=0, classificadores=['lda', 'knn'])
    resumo = ler_json(pasta / 'resultados' / 'p07_tempo_resumo.json')
    assert resumo['medida_completa'] is False
    assert resumo['classificadores_pedidos'] == ['arvore', 'lda', 'knn']
    assert resumo['classificadores_medidos'] == []
    assert resumo['classificadores_que_faltam'] == ['arvore', 'lda', 'knn']
    assert 'por_classificador' not in resumo
    assert len(_csv_vazio(pasta / 'resultados' / 'p07_tempo.csv')) == 0


def _csv_vazio(caminho):
    """As linhas de um CSV que pode estar sem nenhuma coluna."""
    return [linha for linha in Path(caminho).read_text(encoding='utf-8').splitlines()
            if linha.strip()]


def test_a_medida_de_tempo_usa_a_trava_do_passo_7(preparado, medir):
    """Com uma busca ou medida completa em andamento, a medida de tempo não começa nem regrava."""
    from test_p07_nsga2 import _preparar_o_passo6
    _preparar_o_passo6(preparado)
    busca = medir.carregar_a_busca()
    pasta = preparado['pasta'] / 'p07'
    resultados = pasta / 'resultados'
    resultados.mkdir(parents=True)
    (resultados / 'p07_tempo_resumo.json').write_text('{"de_antes": true}', encoding='utf-8')
    with busca.Trava(resultados / busca.TRAVA, 'medida completa (lda)'):
        with pytest.raises(SystemExit, match='Só uma execução roda de cada vez'):
            medir.executar(preparado['config'], pasta, preparado['pasta'] / 'p06', repeticoes=1,
                           outras=1, classificadores=['arvore'], quantidades=())
        # O resumo que estava na pasta não foi regravado.
        assert (resultados / 'p07_tempo_resumo.json').read_text(encoding='utf-8') == \
            '{"de_antes": true}'
    assert not (resultados / busca.TRAVA).exists()
    medir.executar(preparado['config'], pasta, preparado['pasta'] / 'p06', repeticoes=1,
                   outras=1, classificadores=['arvore'], quantidades=())
    assert not (resultados / busca.TRAVA).exists()        # a trava sai no fim
