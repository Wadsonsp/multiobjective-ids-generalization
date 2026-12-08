"""Passo 6: a 1ª passada do NSGA-II mede cada seleção como a linha de base e escolhe pela regra.

Os testes de integração rodam os Passos 2 a 5 em datasets de brinquedo, em que mais atributos
dão menos erro, e depois uma busca pequena. O que eles conferem é refeito por outro caminho: o erro de uma seleção, com o pandas
e o scikit-learn direto dos arquivos; a fronteira e a escolha, com contas escritas aqui.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from ids import cenarios, selecao
from ids.arquivos import ler_json, salvar_json

RAIZ = Path(__file__).resolve().parents[1]
ATRIBUTOS = ['PROTOCOL', 'IN_BYTES', 'OUT_BYTES', 'TCP_FLAGS']
DATASETS = ['A', 'B', 'C']
POPULACAO, GERACOES = 8, 5


def carregar_passo(nome):
    caminho = RAIZ / 'passos' / nome / 'executar.py'
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


# ---------------------------------------------------------------------------------------
# 1. Fronteira, distância, escolha e HV (hipervolume), com contas feitas à mão
# ---------------------------------------------------------------------------------------
def test_nao_dominadas():
    pontos = [(.1, 5), (.2, 3), (.2, 4), (.3, 3), (.1, 5), (.05, 9), (.5, 1)]
    # (.2, 4) perde para (.2, 3); (.3, 3) perde para (.2, 3). Os dois (.1, 5) são iguais: ficam.
    assert selecao.nao_dominadas(pontos) == [0, 1, 4, 5, 6]
    assert selecao.nao_dominadas([(.4, 2)]) == [0]


def test_distancia_e_escolha_com_desempate():
    assert selecao.distancia_ao_ideal(.3, 4, 10) == pytest.approx(.5)
    assert selecao.distancia_ao_ideal(0, 10, 10) == 1
    # Mesma distância (0,5) nos dois: fica o de menor erro.
    empate = [{'erro': .4, 'atributos': 3, 'ordem': 1}, {'erro': .3, 'atributos': 4, 'ordem': 2}]
    assert selecao.distancia_ao_ideal(.4, 3, 10) == selecao.distancia_ao_ideal(.3, 4, 10)
    assert selecao.escolher(empate, 10)['ordem'] == 2
    # Mesmo erro e mesma quantidade: fica a que a busca avaliou primeiro.
    iguais = [{'erro': .3, 'atributos': 4, 'ordem': 7}, {'erro': .3, 'atributos': 4, 'ordem': 5}]
    assert selecao.escolher(iguais, 10)['ordem'] == 5
    # Sem empate, vence a menor distância, mesmo com erro maior.
    assert selecao.escolher([{'erro': .10, 'atributos': 9, 'ordem': 1},
                             {'erro': .20, 'atributos': 2, 'ordem': 2}], 10)['ordem'] == 2


def test_hipervolume():
    assert selecao.hipervolume([(.5, 5)], 10) == pytest.approx(.25)
    # O segundo ponto acrescenta (1 - 0,8) x (0,5 - 0,2) = 0,06.
    assert selecao.hipervolume([(.5, 5), (.8, 2)], 10) == pytest.approx(.31)
    # Um ponto dominado, um repetido e um com todos os atributos não acrescentam área.
    assert selecao.hipervolume([(.5, 5), (.8, 2), (.9, 6), (.5, 5), (.1, 10)], 10) == (
        pytest.approx(.31))
    assert selecao.hipervolume([(0, 0)], 10) == 1


def test_mascara_ida_e_volta():
    mascara = np.array([True, False, False, True])
    assert selecao.texto_da_mascara(mascara) == '1001'
    assert selecao.mascara_do_texto('1001').tolist() == mascara.tolist()
    X = np.arange(12, dtype=np.float32).reshape(3, 4)
    so_as_marcadas = selecao.colunas(X, mascara)
    assert so_as_marcadas.tolist() == X[:, [0, 3]].tolist()
    assert so_as_marcadas.flags['C_CONTIGUOUS'] and so_as_marcadas.dtype == np.float32


# ---------------------------------------------------------------------------------------
# 2. O NSGA-II, com uma função de objetivos de brinquedo (sem treinar nada)
# ---------------------------------------------------------------------------------------
def _busca_de_brinquedo(seed):
    vistas = []

    def objetivos(mascara):
        vistas.append(selecao.texto_da_mascara(mascara))
        return 1 / (1 + mascara[:3].sum()), int(mascara.sum())

    geracoes = []
    saida = selecao.nsga2(objetivos, 10, 12, 6, seed, geracoes.append)
    return vistas, geracoes, saida


def test_o_nsga2_nunca_pede_selecao_vazia_e_se_repete_com_a_mesma_seed():
    vistas, geracoes, saida = _busca_de_brinquedo(42)
    assert geracoes == [1, 2, 3, 4, 5, 6] and saida['geracoes_rodadas'] == 6
    assert all('1' in m and len(m) == 10 for m in vistas)
    assert len(vistas) + saida['selecoes_sem_atributo'] <= 12 * 6
    assert set(saida['resposta_do_nsga2']) <= set(saida['populacao_final']) <= set(vistas)
    assert len(saida['populacao_final']) == 12
    # A mesma seed dá a mesma busca; outra seed, outra busca.
    assert _busca_de_brinquedo(42)[0] == vistas
    assert _busca_de_brinquedo(7)[0] != vistas
    operadores = saida['operadores']
    assert (operadores['populacao_inicial'], operadores['cruzamento'], operadores['mutacao']) == (
        'BinaryRandomSampling', 'TwoPointCrossover', 'BitflipMutation')


def test_o_nsga2_minimiza_os_dois_objetivos_e_acha_uma_fronteira_conhecida():
    """Doze atributos, só os três primeiros servem: cada um deles a mais reduz o erro.

    A fronteira é conhecida de antemão: (1/2; 1), (1/3; 2) e (1/4; 3), só com atributos úteis.
    Se a busca maximizasse um dos objetivos, ou trocasse a ordem deles, não chegaria a ela.
    """
    def objetivos(mascara):
        return 1 / (1 + mascara[:3].sum()), int(mascara.sum())

    saida = selecao.nsga2(objetivos, 12, 16, 40, 42)
    resposta = [selecao.mascara_do_texto(m) for m in saida['resposta_do_nsga2']]
    assert sorted({(int(m.sum()), round(objetivos(m)[0], 12)) for m in resposta}) == [
        (1, round(1 / 2, 12)), (2, round(1 / 3, 12)), (3, round(1 / 4, 12))]
    assert all(not m[3:].any() for m in resposta)


# ---------------------------------------------------------------------------------------
# 3. O passo inteiro, em datasets de brinquedo
# ---------------------------------------------------------------------------------------
@pytest.fixture
def preparado(projeto_com_troca, tmp_path):
    """Roda os Passos 2 a 5 e devolve o que o Passo 6 precisa."""
    passo2 = carregar_passo('p02_limpeza')
    passo2.executar(projeto_com_troca, tmp_path / 'p02', tmp_path / 'sem_passo_1.json')
    passo3 = carregar_passo('p03_divisao_70_15_15')
    passo3.executar(projeto_com_troca, tmp_path / 'p03',
                    tmp_path / 'p02' / 'resultados' / 'p02_resumo.json')
    passo4 = carregar_passo('p04_treino_balanceado')
    passo4.executar(projeto_com_troca, tmp_path / 'p04',
                    tmp_path / 'p03' / 'resultados' / 'p03_resumo.json')
    passo5 = carregar_passo('p05_linha_de_base')
    passo5.executar(projeto_com_troca, tmp_path / 'p05', None,
                    tmp_path / 'p03' / 'resultados' / 'p03_resumo.json',
                    tmp_path / 'p04' / 'resultados' / 'p04_resumo.json')
    return {'config': projeto_com_troca, 'pasta': tmp_path,
            'passo5': tmp_path / 'p05' / 'resultados' / 'arvore' / 'p05_resumo.json',
            'passo3': tmp_path / 'p03' / 'resultados' / 'p03_resumo.json',
            'passo4': tmp_path / 'p04' / 'resultados' / 'p04_resumo.json'}


def rodar(preparado, geracoes=GERACOES, rotulo='', passo5=None):
    passo6 = carregar_passo('p06_nsga2_1a_passada')
    return passo6.executar(
        preparado['config'], preparado['pasta'] / 'p06', None, POPULACAO, geracoes, rotulo,
        passo5 or preparado['passo5'], preparado['passo3'], preparado['passo4'])


def _csv(caminho):
    # round_trip: cada número volta exatamente como foi gravado.
    return pd.read_csv(caminho, dtype={'mascara': str}, float_precision='round_trip')


def _dados(pasta):
    """O treino balanceado e as validações, lidos direto dos arquivos, com o pandas."""
    treino = pd.read_parquet(pasta / 'dados' / 'p04_treino_balanceado' / 'treino.parquet')
    validacoes = {d: pd.read_parquet(pasta / 'dados' / 'p03_divisao' / d / 'validacao.parquet')
                  for d in DATASETS}
    return treino, validacoes


def _erro_por_outro_caminho(treino, validacoes, colunas, nao_conhecido=False):
    """1 - média do F1-macro dos datasets, com o scikit-learn direto dos arquivos.

    Dataset conhecido: um modelo só, treinado com os três datasets. Dataset não conhecido: um
    modelo para cada dataset, treinado sem ele.
    """
    def treinar(linhas):
        return DecisionTreeClassifier(random_state=42).fit(
            linhas[colunas].to_numpy(np.float32), linhas['ataque'].to_numpy(bool))

    com_todos = None if nao_conhecido else treinar(treino)
    f1 = []
    for d in DATASETS:
        modelo = treinar(treino[treino['dataset'] != d]) if nao_conhecido else com_todos
        previsto = modelo.predict(validacoes[d][colunas].to_numpy(np.float32))
        f1.append(f1_score(validacoes[d]['ataque'].to_numpy(bool), previsto.astype(bool),
                           average='macro'))
    return 1 - float(np.mean(f1))


def test_a_busca_mede_como_a_linha_de_base_e_escolhe_pela_regra(preparado, monkeypatch):
    lidos = []
    ler_de_verdade = cenarios.pq.read_table
    monkeypatch.setattr(cenarios.pq, 'read_table',
                        lambda caminho, **k: lidos.append(str(caminho)) or ler_de_verdade(
                            caminho, **k))
    resumo, avaliadas, fronteira, verificacoes, falhas = rodar(preparado)
    pasta = preparado['pasta']
    resultados = pasta / 'p06' / 'resultados' / 'arvore'

    # O teste não é lido, e as verificações do próprio passo passam.
    assert lidos and not any('teste' in caminho for caminho in lidos)
    assert falhas == [] and all(v['situacao'] == 'ok' for v in verificacoes), verificacoes

    # A régua: com os quatro atributos, o erro é exatamente o da linha de base.
    passo5 = ler_json(preparado['passo5'])
    conferencia = resumo['conferencia_com_a_linha_de_base']
    assert conferencia['confere']
    assert conferencia['erro_com_todos_os_atributos'] == (
        passo5['objetivos']['desempenho']['erro_pelo_f1_macro'])

    # Os arquivos gravados dizem o mesmo que a função devolveu.
    tabela = _csv(resultados / 'p06_avaliacoes.csv')
    da_fronteira = _csv(resultados / 'p06_fronteira.csv')
    geracoes = _csv(resultados / 'p06_geracoes.csv')
    assert ler_json(resultados / 'p06_resumo.json') == resumo
    assert tabela['mascara'].tolist() == [l['mascara'] for l in avaliadas]
    assert tabela['ordem'].tolist() == list(range(1, len(tabela) + 1))
    assert tabela['geracao'].is_monotonic_increasing and tabela['geracao'].iloc[0] == 1
    assert tabela['mascara'].is_unique and (tabela['mascara'].str.len() == 4).all()
    assert (tabela['atributos'] == tabela['mascara'].str.count('1')).all()
    assert (tabela['atributos'] >= 1).all()
    assert [' '.join(a for a, c in zip(ATRIBUTOS, m) if c == '1') for m in tabela['mascara']] == (
        tabela['selecao'].tolist())
    assert resumo['busca']['selecoes_avaliadas'] == len(tabela) <= POPULACAO * GERACOES

    # O erro de cada seleção, refeito direto dos arquivos com o scikit-learn.
    treino, validacoes = _dados(pasta)
    for _, linha in tabela.iterrows():
        colunas = linha['selecao'].split(' ')
        assert linha['erro'] == pytest.approx(
            _erro_por_outro_caminho(treino, validacoes, colunas), abs=1e-12), linha['selecao']
        assert linha['erro'] == pytest.approx(1 - linha['f1_macro'], abs=1e-15)
        assert linha['f1_macro'] == pytest.approx(
            np.mean([linha[f'f1_macro_{d}'] for d in DATASETS]), abs=1e-15)

    # A fronteira, refeita aqui: fica quem não perde para ninguém nos dois objetivos.
    def perde(l):
        return ((tabela['erro'] <= l['erro']) & (tabela['atributos'] <= l['atributos'])
                & ((tabela['erro'] < l['erro']) | (tabela['atributos'] < l['atributos']))).any()

    esperada = {l['mascara'] for _, l in tabela.iterrows() if not perde(l)}
    assert set(da_fronteira['mascara']) == esperada == {l['mascara'] for l in fronteira}
    assert da_fronteira['atributos'].is_monotonic_increasing
    assert resumo['busca']['solucoes_na_fronteira'] == len(esperada)

    # A escolha: a menor distância ao ponto ideal, com os atributos divididos pelo total (4).
    distancia = np.sqrt(da_fronteira['erro'] ** 2 + (da_fronteira['atributos'] / 4) ** 2)
    assert da_fronteira['distancia_ao_ideal'].tolist() == pytest.approx(distancia.tolist())
    assert da_fronteira['escolhida'].sum() == 1
    escolhida = da_fronteira[da_fronteira['escolhida']].iloc[0]
    assert escolhida['distancia_ao_ideal'] == distancia.min()
    assert resumo['escolhida']['mascara'] == escolhida['mascara']
    assert resumo['escolhida']['atributos'] == escolhida['atributos']
    assert resumo['escolhida']['erro'] == escolhida['erro']

    # O relatório: o erro de generalização de cada solução da fronteira, refeito por fora.
    for _, linha in da_fronteira.iterrows():
        colunas = linha['selecao'].split(' ')
        assert linha['erro_nao_conhecido'] == pytest.approx(
            _erro_por_outro_caminho(treino, validacoes, colunas, nao_conhecido=True),
            abs=1e-12)
    assert resumo['escolhida']['erro_nao_conhecido'] == escolhida['erro_nao_conhecido']
    # O tempo de inferência fica gravado para toda seleção avaliada.
    assert (tabela['inferencia_minimo_us'] > 0).all()
    assert (tabela['inferencia_minimo_us'] <= tabela['inferencia_mediana_us']).all()
    assert (tabela['inferencia_mediana_us'] <= tabela['inferencia_maximo_us']).all()

    # Uma linha por geração; o HV (hipervolume) nunca diminui.
    assert geracoes['geracao'].tolist() == list(range(1, GERACOES + 1))
    assert (geracoes['hipervolume'].diff().dropna() >= 0).all()
    assert geracoes['selecoes_avaliadas'].iloc[-1] == len(tabela)
    assert geracoes['selecoes_novas'].sum() == len(tabela)
    assert geracoes['atributos_da_mais_proxima_do_ideal'].iloc[-1] == escolhida['atributos']
    # Nos datasets de brinquedo há troca de verdade: a fronteira tem mais de uma solução, e
    # ao longo dela o erro cai quando a quantidade de atributos sobe.
    assert len(da_fronteira) >= 3
    assert da_fronteira['erro'].is_monotonic_decreasing and da_fronteira['erro'].is_unique
    # PROTOCOL é ruído: a solução com menor erro não precisa dele.
    assert 'PROTOCOL' not in da_fronteira.iloc[-1]['selecao'].split(' ')


def test_execucao_interrompida_continua_de_onde_parou(preparado):
    inteira, *_ = rodar(preparado, rotulo='_inteira')
    rodar(preparado, geracoes=2, rotulo='_em_duas')            # "interrompida" na geração 2
    retomada, _, fronteira, _, falhas = rodar(preparado, rotulo='_em_duas')
    assert falhas == []
    pasta = preparado['pasta'] / 'p06' / 'resultados'

    def sem_o_tempo(nome, rotulo):
        tabela = _csv(pasta / f'arvore{rotulo}' / nome)
        return tabela[[c for c in tabela.columns
                       if not c.startswith(('inferencia_', 'segundos_'))]]

    # A busca retomada chega exatamente ao mesmo lugar da busca feita de uma vez.
    for nome in ('p06_avaliacoes.csv', 'p06_fronteira.csv', 'p06_geracoes.csv'):
        pd.testing.assert_frame_equal(sem_o_tempo(nome, '_inteira'), sem_o_tempo(nome, '_em_duas'))
    assert retomada['escolhida']['mascara'] == inteira['escolhida']['mascara']
    # E treina menos: o que as duas primeiras gerações mediram não é treinado de novo.
    assert (retomada['busca']['modelos_treinados_nesta_execucao']
            < inteira['busca']['modelos_treinados_nesta_execucao'])
    # Medidas guardadas de outros dados não são reaproveitadas: a assinatura muda se um único
    # número do treino mudar, mesmo com as mesmas contagens.
    passo6 = carregar_passo('p06_nsga2_1a_passada')
    X = np.arange(12, dtype=np.float32).reshape(4, 3)
    y, origem = np.array([True, False, True, False]), np.array(['A', 'A', 'B', 'B'], dtype=object)
    validacoes = {'A': (X, y, None)}
    uma = passo6.assinatura('arvore', 42, ['a', 'b', 'c'], (X, y, None, origem), validacoes, {})
    X2 = X.copy()
    X2[2, 1] += 1
    outra = passo6.assinatura('arvore', 42, ['a', 'b', 'c'], (X2, y, None, origem), validacoes, {})
    assert uma != outra and uma['registros_no_treino'] == outra['registros_no_treino']
    assert uma == passo6.assinatura('arvore', 42, ['a', 'b', 'c'], (X.copy(), y, None, origem),
                                    validacoes, {})
    # Rodar de novo sem mudar nada só treina os modelos do relatório de generalização.
    de_novo, *_ = rodar(preparado, rotulo='_em_duas')
    assert de_novo['busca']['modelos_treinados_nesta_execucao'] == len(fronteira) * len(DATASETS)
    assert de_novo['escolhida'] == retomada['escolhida']


def test_a_busca_nao_comeca_se_a_regua_nao_bate(preparado):
    passo5 = ler_json(preparado['passo5'])
    passo5['objetivos']['desempenho']['erro_pelo_f1_macro'] += .01
    adulterado = preparado['pasta'] / 'p05_adulterado.json'
    salvar_json(adulterado, passo5)
    with pytest.raises(SystemExit, match='não é o da linha de base'):
        rodar(preparado, passo5=adulterado)
    assert not (preparado['pasta'] / 'p06' / 'resultados').exists()


def test_o_teste_rapido_grava_em_pasta_separada(preparado):
    passo6 = carregar_passo('p06_nsga2_1a_passada')
    resumo, *_ = passo6.executar(
        preparado['config'], preparado['pasta'] / 'p06', resumo_do_passo5=preparado['passo5'],
        resumo_do_passo3=preparado['passo3'], resumo_do_passo4=preparado['passo4'],
        **passo6.TESTE_RAPIDO)
    assert (resumo['busca']['populacao'], resumo['busca']['geracoes']) == (8, 3)
    assert (preparado['pasta'] / 'p06' / 'resultados' / 'arvore_teste_rapido'
            / 'p06_resumo.json').exists()
    assert not (preparado['pasta'] / 'p06' / 'resultados' / 'arvore').exists()


def test_a_linha_de_comando_passa_as_opcoes_certas(monkeypatch):
    passo6 = carregar_passo('p06_nsga2_1a_passada')
    chamadas = []
    monkeypatch.setattr(passo6, 'executar',
                        lambda *a, **k: chamadas.append((a, k)) or (None, None, None, None, []))
    monkeypatch.setattr('sys.argv', ['executar.py'])
    passo6.main()
    monkeypatch.setattr('sys.argv', ['executar.py', '--teste-rapido', '--config', 'x.yaml'])
    passo6.main()
    assert chamadas[0] == ((None,), {'nome_do_modelo': None})
    assert chamadas[1] == (('x.yaml',), {'nome_do_modelo': None, 'populacao': 8, 'geracoes': 3,
                                         'rotulo': '_teste_rapido'})
    # Sem opção nenhuma, valem a população e as gerações do config.yaml: 24 e 100.
    assert (passo6.POPULACAO, passo6.GERACOES) == (24, 100)
