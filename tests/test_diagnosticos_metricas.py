"""Eu verifico as contas e a execução dos três scripts de diagnóstico de métricas."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from Modulos.busca_mlp import escolher_solucoes
from Modulos.dados_mlp import preparar, salvar_json
from Modulos.modelo_mlp import treinar
import diagnostico_conflitos_rotulos as conflitos
import diagnostico_metricas as dm
import limiar_por_classe as limiar

CLASSES = ['benign', 'dos attacks-hulk', 'dos', 'scanning']


def rotulos_da_matriz(cm):
    cm = np.asarray(cm)
    pares = [(i, j) for i in range(len(cm)) for j in range(len(cm)) for _ in range(cm[i, j])]
    return np.array(pares).T


def test_metricas_conferem_com_o_sklearn():
    cm = np.array([[50, 5, 3, 2], [1, 8, 4, 0], [2, 6, 9, 1], [7, 0, 0, 3]])
    y, p = rotulos_da_matriz(cm)
    r = dm.resumo_matriz(cm, CLASSES)
    assert r['f1_macro'] == pytest.approx(f1_score(y, p, average='macro'))
    assert r['acuracia_balanceada'] == pytest.approx(balanced_accuracy_score(y, p))
    assert r['mcc'] == pytest.approx(matthews_corrcoef(y, p))
    # Ataque confundido com outro ataque continua detectado na leitura binária.
    assert r['recall_ataque'] == pytest.approx((8+4+6+9+1+3)/41)
    assert r['recall_benigno'] == pytest.approx(50/60)
    assert r['f1_macro_binario'] == pytest.approx(f1_score(y > 0, p > 0, average='macro'))


def test_categorias_pai_juntam_subtipos():
    cm = np.array([[50, 5, 3, 2], [1, 8, 4, 0], [2, 6, 9, 1], [7, 0, 0, 3]])
    pais, nomes = dm.colapsar(cm, CLASSES, lambda c: dm.CATEGORIAS_PAI.get(c, c))
    assert nomes == ['benign', 'dos', 'scanning']
    assert pais[1, 1] == 8+4+6+9 and pais.sum() == cm.sum()
    assert dm.resumo_matriz(cm, CLASSES)['categorias_pai'] == 3


def test_falsos_alarmes_somam_os_erros_do_benigno():
    cm = np.array([[50, 5, 3, 2], [1, 8, 4, 0], [2, 6, 9, 1], [7, 0, 0, 3]])
    d = dm.destinos_do_benigno(cm, CLASSES)
    assert [x['classe_prevista'] for x in d] == ['dos attacks-hulk', 'dos', 'scanning']
    assert sum(x['parte_dos_falsos_alarmes'] for x in d) == pytest.approx(1)
    assert d[0]['precisao_da_classe'] == pytest.approx(8/19)


def test_decomposicao_do_f1_macro_cross():
    # Teste com benign e scanning; o treino só conhecia benign. A última coluna são as
    # previsões de classes que não existem no teste.
    diag = dict(classes_treino=['benign', 'dos'], classes_teste=['benign', 'scanning'],
                matriz_confusao=[[6, 0, 4], [3, 0, 7]])
    f1_benign = 2*6/(10+9)
    r = dm.decompor_cross(diag, f1_benign/3)
    assert (r['classes_em_comum'], r['rotulos']) == (1, 3)
    assert r['soma_f1_comuns'] == pytest.approx(f1_benign)
    assert r['limite'] == pytest.approx(1/3)
    assert r['recall_benigno'] == pytest.approx(.6) and r['recall_ataque'] == pytest.approx(.7)


def test_indicadores_de_balanceamento():
    igual = dm.indicadores_balanceamento([10, 10, 10, 10])
    assert igual['entropia_normalizada'] == pytest.approx(1) and igual['classes_efetivas'] == pytest.approx(4)
    torto = dm.indicadores_balanceamento([970, 10, 10, 10, 0])
    assert torto['classes'] == 4 and torto['razao_maior_menor'] == pytest.approx(97)
    assert torto['entropia_normalizada'] < .2
    assert dm.divergencia_js([1, 1], [1, 1]) == pytest.approx(0)
    assert dm.divergencia_js([1, 0], [0, 1]) == pytest.approx(1)


def test_ponteiro_do_git_lfs_e_recusado(tmp_path):
    (tmp_path/'a.json').write_text('version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n')
    with pytest.raises(RuntimeError, match='git lfs pull'):
        dm.ler_json(tmp_path/'a.json')


def test_conflitos_em_registros_identicos():
    classes, bases = ['benign', 'infilteration', 'scanning'], ['A', 'B']
    # Grupo 7: 8 benignos e 2 infilteration idênticos. Grupo 9: só benignos. Grupo 5: só scanning.
    grupo = np.array([7]*10 + [9]*5 + [5]*3, dtype='uint64')
    y = np.array([0]*8 + [1]*2 + [0]*5 + [2]*3)
    origem = np.array([0]*6 + [1]*4 + [1]*5 + [0]*3)
    sem_peso = conflitos.analisar(grupo, y, origem, classes, bases, np.ones(3))
    resumo, por_classe, por_base, maiores = sem_peso
    assert resumo['grupos'] == 3 and resumo['grupos_com_mais_de_um_rotulo'] == 1
    assert resumo['benignos_identicos_a_algum_ataque'] == 8 and resumo['ataques_identicos_a_benigno'] == 2
    assert resumo['acuracia_maxima'] == pytest.approx(16/18)
    assert resumo['regra_da_maioria']['recall_benigno'] == pytest.approx(1)
    infil = por_classe[1]
    assert infil['benignos_identicos_a_esta_classe'] == 8 and infil['recall_regra_maioria'] == 0
    assert {(l['base'], l['benignos_identicos_a_esta_classe']) for l in por_base} == {('A', 6), ('B', 2)}
    assert maiores[0]['registros'] == 10 and maiores[0]['rotulos'] == 'benign=8; infilteration=2'
    # Com peso alto na classe rara, a regra entrega os 8 benignos à infilteration.
    com_peso = conflitos.analisar(grupo, y, origem, classes, bases, np.array([.1, 5., 1.]))
    assert com_peso[0]['regra_da_maioria_com_pesos']['recall_benigno'] == pytest.approx(5/13)
    assert com_peso[1][1]['benignos_que_a_regra_com_pesos_entrega_a_esta_classe'] == 8


def test_regras_de_decisao():
    P = np.array([[.40, .45, .15], [.02, .95, .03], [.30, .30, .40]])
    assert limiar.aplicar(P).tolist() == [1, 1, 2]
    # A classe 1 só é anunciada com probabilidade a partir de 0,8.
    assert limiar.aplicar(P, {1: .8}).tolist() == [0, 1, 2]
    assert limiar.aplicar(P, {'1': .8, '2': .9}).tolist() == [0, 1, 0]
    # A correção de prior devolve a decisão às classes frequentes.
    log_freq = np.log([.90, .05, .05])
    assert limiar.aplicar(P, alfa=1., log_freq=log_freq).tolist() == [0, 1, 0]


def test_regras_aceitam_probabilidades_float32_com_zeros():
    import warnings
    P = np.array([[0., .6, .4], [1., 0., 0.], [.2, 0., .8]], dtype='float32')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert limiar.aplicar(P).tolist() == [1, 0, 2]
        assert limiar.aplicar(P, {1: .9}, alfa=.5, log_freq=np.log([.5, .25, .25])).tolist() == [2, 0, 2]


def test_escolha_respeita_o_recall_de_ataque():
    medidas = {'atual': dict(f1_macro=.50, recall_ataque=.99), 'a': dict(f1_macro=.60, recall_ataque=.90),
               'b': dict(f1_macro=.55, recall_ataque=.985), 'c': dict(f1_macro=.49, recall_ataque=.99)}
    assert limiar.escolher(medidas, ['a', 'b', 'c'], 'atual', 'f1_macro', .01) == 'b'
    assert limiar.escolher(medidas, ['a', 'c'], 'atual', 'f1_macro', .01) == 'atual'


@pytest.fixture
def experimento(tmp_path):
    """Um E3 em miniatura: três bases, benigno idêntico a um ataque raro, uma MLP treinada."""
    raiz = Path(__file__).resolve().parents[1]
    c = yaml.safe_load((raiz/'src/config_mlp_conjunto.yaml').read_text())
    (tmp_path/'originais').mkdir()
    c['datasets'] = {'pasta_local': str(tmp_path/'originais'), 'bases': {}}
    rng = np.random.default_rng(42)
    for i, nome in enumerate(['A', 'B', 'C']):
        y = np.repeat(['benign', 'dos', 'infilteration'], [600, 150, 30])
        X = rng.normal(size=(len(y), 4))
        X[y == 'dos'] += 3
        # A classe rara fica no meio do benigno, e parte dela repete registros benignos.
        X[-10:] = X[:10]
        df = pd.DataFrame(X, columns=['a', 'b', 'c', 'd']).assign(Attack=y)
        df.to_parquet(tmp_path/'originais'/f'{nome}.parquet')
        c['datasets']['bases'][nome] = {'arquivo': f'{nome}.parquet'}
    pasta = tmp_path/'resultado'
    c['recursos'].update(lote_dados=257, threads=1)
    c['mlp'].update(epocas_maximas=3, paciencia=2, batch_size=32)
    dados = preparar(c, pasta/'dados', 'teste')
    mascara = [1, 1, 1, 1]
    treinar(dados, mascara, c, pasta/'modelos'/'1111')
    salvar_json(pasta/'escolhas_antes_do_teste.json', [dict(id='Baseline', mascara=mascara, criterios=['baseline'])])
    return pasta


def test_conflitos_rodam_nos_dados_preparados(experimento, tmp_path):
    resumo = conflitos.gerar(experimento/'dados', tmp_path/'c', ['treino', 'validacao'])
    assert set(resumo['particoes']) == {'treino', 'validacao'}
    total = sum(p['benignos_identicos_a_algum_ataque'] for p in resumo['particoes'].values())
    assert 0 < total <= 30
    for nome in ['conflitos_resumo.json', 'conflitos_por_classe.csv', 'maiores_grupos.csv',
                 'conflitos_benigno_por_classe.png', 'conflitos_regra_da_maioria.pdf']:
        assert (tmp_path/'c'/nome).stat().st_size > 0
    # Com menos atributos, mais registros passam a ser idênticos (aqui, pelo menos os mesmos).
    menor = conflitos.gerar(experimento/'dados', tmp_path/'c2', ['treino'], mascara='1100')
    assert menor['atributos_usados'] == 2
    assert (menor['particoes']['treino']['benignos_identicos_a_algum_ataque']
            >= resumo['particoes']['treino']['benignos_identicos_a_algum_ataque'])
    with pytest.raises(ValueError, match='máscara'):
        conflitos.gerar(experimento/'dados', tmp_path/'c3', ['treino'], mascara='11')


def test_limiar_fixa_escolhas_antes_do_teste(experimento, tmp_path):
    saida = tmp_path/'l'
    gravado = limiar.executar(experimento, saida, lote=200)
    assert not (saida/'teste_com_limiar.json').exists()
    sol = gravado['solucoes']['Baseline']
    assert set(sol['regras']) == {'atual', 'limiar por classe', 'correção de prior'}
    atual = sol['validacao']['atual']
    for regra in ('limiar por classe', 'correção de prior'):
        # A regra escolhida nunca piora o critério nem derruba o recall de ataque além do limite.
        assert sol['validacao'][regra]['f1_macro'] >= atual['f1_macro']
        assert sol['validacao'][regra]['recall_ataque'] >= atual['recall_ataque'] - .01 - 1e-12
    antes = (saida/'limiares_antes_do_teste.json').read_text()
    resultado = limiar.executar(experimento, saida, testar=True, lote=200)
    assert (saida/'limiares_antes_do_teste.json').read_text() == antes
    assert resultado['Baseline']['regras'] == sol['regras']
    assert set(resultado['Baseline']['teste']) == set(sol['regras'])
    assert np.array(resultado['Baseline']['matrizes']['atual']).sum() > 0
    for nome in ['limiar_curvas_Baseline.csv', 'limiar_curvas_Baseline.png',
                 'limiar_antes_depois_Baseline_teste.png', 'limiar_f1_por_classe_Baseline_teste.png',
                 'teste_com_limiar.csv']:
        assert (saida/nome).stat().st_size > 0
    # Mudar o protocolo na mesma pasta é recusado: as escolhas já foram fixadas.
    with pytest.raises(ValueError, match='protocolo'):
        limiar.executar(experimento, saida, perda_maxima=.2, lote=200)


def test_regra_atual_reproduz_a_avaliacao_original(experimento):
    import joblib
    from Modulos.dados_mlp import DadosMLP
    from Modulos.modelo_mlp import avaliar
    dados = DadosMLP(experimento/'dados')
    modelo = joblib.load(experimento/'modelos'/'1111'/'modelo.joblib')['melhor_modelo']
    indices = np.arange(4)
    cm = limiar.matrizes(modelo, dados, indices, 'validacao', {'atual': {}}, lote=100)['atual']
    original = avaliar(modelo, dados, indices, 'validacao', 100)
    assert cm.sum(axis=0).tolist() == original['geral']['matriz_confusao']
    assert cm[1].tolist() == original['por_base']['B']['matriz_confusao']


def test_graficos_de_metricas_no_repositorio(tmp_path):
    raiz = Path(__file__).resolve().parents[1]/'Resultados'
    e2 = sorted((raiz/'tres_datasets_v1/metricas').glob('pareto_*'))
    if not e2 or not (raiz/'mlp_conjunto_v1/teste').exists():
        pytest.skip('resultados gravados ausentes')
    resumo = dm.gerar(tmp_path, raiz/'metricas/pareto_20260907_000921_decision_tree',
                      raiz/'figuras/orientadores_final/convergencia_nsga2.csv', e2[0],
                      raiz/'tres_datasets_v1/figuras/convergencia_nsga2.csv', raiz/'mlp_conjunto_v1')
    assert resumo['e3_teste']['Baseline']['f1_macro'] == pytest.approx(0.532489, abs=1e-6)
    assert resumo['E2_cross_medias']['S2']['recall_ataque'] < resumo['E2_cross_medias']['Baseline']['recall_ataque']
    assert (tmp_path/'05_e2_cross_binario.png').stat().st_size > 0
    for nome in ['08_e3_erro_por_classe_validacao.png', '08_e3_erro_por_classe_teste.png',
                 '09_e2_cross_classe_por_direcao.png', 'erros_por_classe_e3.csv', 'classes_e2_cross.csv']:
        assert (tmp_path/nome).stat().st_size > 0


def test_erro_por_classe_decompoe_o_objetivo():
    raiz = Path(__file__).resolve().parents[1]/'Resultados'
    if not (raiz/'mlp_conjunto_v1/teste').exists():
        pytest.skip('resultados gravados ausentes')
    testes, prep, _ = dm.ler_e3(raiz/'mlp_conjunto_v1')
    linhas = dm.erros_por_classe_e3(testes, prep)
    for parte, chave in [('teste', 'medidas'), ('validacao', 'validacao')]:
        sel = [l for l in linhas if l['particao'] == parte and l['solucao'] == 'Baseline']
        medidas = testes[0]['medidas']['geral'] if parte == 'teste' else testes[0]['validacao']['validacao']['geral']
        # A média dos erros por classe é exatamente o 1 - F1-macro.
        assert np.mean([l['erro'] for l in sel]) == pytest.approx(1 - medidas['f1_macro'])
        assert len(sel) == 31
    grupos = {l['classe']: l['datasets'] for l in linhas}
    assert grupos['benign'] == 'UNSW, ToN e CIC' and grupos['dos'] == 'UNSW e ToN' and grupos['worms'] == 'UNSW'


def test_classes_do_cross_fecham_a_conta_dos_rotulos():
    raiz = Path(__file__).resolve().parents[1]/'Resultados'
    e2 = sorted((raiz/'tres_datasets_v1/metricas').glob('pareto_*'))
    if not e2:
        pytest.skip('resultados gravados ausentes')
    linhas = dm.classes_cross(e2[0])
    for sol in ('Baseline', 'S2'):
        for direcao in {l['direcao'] for l in linhas}:
            sel = [l for l in linhas if l['solucao'] == sol and l['direcao'] == direcao]
            comuns = [l for l in sel if l['em_comum']]
            assert len(comuns) == sel[0]['classes_em_comum']
            # Soma dos F1 das classes em comum / rótulos = F1-macro gravado para a direção.
            assert sum(l['f1'] for l in comuns)/sel[0]['rotulos'] == pytest.approx(sel[0]['f1_macro_da_direcao'])
            assert all(l['f1'] == 0 for l in sel if not l['em_comum'])
            assert sel[0]['previstas_ausentes_no_destino'] >= 0


def test_nomes_e_ordem_dos_grupos():
    assert dm.nome_do_grupo(['CIC', 'UNSW', 'ToN']) == 'UNSW, ToN e CIC'
    assert dm.nome_do_grupo(['ToN']) == 'ToN'
    assert dm.ordem_dos_grupos(['CIC', 'UNSW e ToN', 'UNSW', 'UNSW, ToN e CIC', 'ToN']) == \
        ['UNSW, ToN e CIC', 'UNSW e ToN', 'UNSW', 'ToN', 'CIC']
