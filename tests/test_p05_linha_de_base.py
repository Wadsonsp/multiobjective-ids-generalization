"""Passo 5: a linha de base treina em quatro cenários e mede os três objetivos."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk

from ids import custo, metricas, modelos

RAIZ = Path(__file__).resolve().parents[1]


def carregar_passo(nome):
    caminho = RAIZ / 'passos' / nome / 'executar.py'
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_metricas_iguais_as_do_scikit_learn():
    gerador = np.random.default_rng(0)
    y = gerador.random(4000) < .2
    p = np.where(gerador.random(4000) < .85, y, ~y)
    m = metricas.calcular(y, p)
    assert m['registros'] == 4000 == m['vp'] + m['fn'] + m['vn'] + m['fp']
    esperado = {'recall_ataque': sk.recall_score(y, p), 'recall_benigno': sk.recall_score(~y, ~p),
                'precisao': sk.precision_score(y, p), 'f1_macro': sk.f1_score(y, p, average='macro'),
                'acuracia_balanceada': sk.balanced_accuracy_score(y, p),
                'mcc': sk.matthews_corrcoef(y, p), 'acuracia': sk.accuracy_score(y, p)}
    for nome, valor in esperado.items():
        assert m[nome] == pytest.approx(valor, abs=1e-12), nome


def test_referencia_sem_modelo():
    y = np.array([True] * 6 + [False] * 94)
    benigno = metricas.sem_modelo(y, 'sempre_benigno')
    assert benigno['acuracia'] == .94 and benigno['acuracia_balanceada'] == .5
    assert benigno['recall_ataque'] == 0 and benigno['precisao'] == 0 and benigno['mcc'] == 0
    ataque = metricas.sem_modelo(y, 'sempre_ataque')
    assert ataque['acuracia'] == .06 and ataque['acuracia_balanceada'] == .5


def test_recall_por_tipo():
    tipo = np.array(['benign', 'a', 'a', 'a', 'b', 'b'], dtype=object)
    y = np.array([False, True, True, True, True, True])
    p = np.array([True, True, True, False, False, False])
    por_tipo = metricas.recall_por_tipo(tipo, y, p)
    assert por_tipo['a'] == {'registros': 3, 'detectados': 2, 'recall': pytest.approx(2 / 3)}
    assert por_tipo['b']['recall'] == 0 and 'benign' not in por_tipo


def test_modelo_trocavel_e_tempo_de_inferencia():
    with pytest.raises(ValueError):
        modelos.criar('nao_existe', 42)
    X = np.random.default_rng(1).random((500, 4)).astype(np.float32)
    y = X[:, 0] > .5
    modelo = modelos.criar('arvore', 42).fit(X, y)
    assert set(modelos.descrever(modelo)) == {'profundidade', 'folhas', 'nos'}
    # Os parâmetros do título e da nota são lidos do modelo, e não digitados.
    lidos = modelos.parametros('arvore', 42)
    assert lidos == {chave: modelo.get_params()[chave] for chave in lidos}
    assert lidos['max_depth'] is None and lidos['random_state'] == 42
    assert modelos.descrever_parametros({'max_depth': None, 'ccp_alpha': 0.0}) == (
        'max_depth=None, ccp_alpha=0.0')
    # A frase do título do gráfico diz o mesmo que os parâmetros lidos do modelo.
    frase = modelos.frase_dos_parametros('arvore', 42)
    assert 'índice de Gini' in frase and lidos['criterion'] == 'gini'
    assert 'sem limite de profundidade' in frase and lidos['max_depth'] is None
    assert 'sem poda' in frase and lidos['ccp_alpha'] == 0
    assert 'sem peso de classe' in frase and lidos['class_weight'] is None
    assert frase.endswith('=42.') and lidos['random_state'] == 42
    # "Padrões do scikit-learn": fora a seed, nada difere de um modelo criado sem argumentos.
    padrao = type(modelo)().get_params()
    assert {c: v for c, v in modelo.get_params().items() if c != 'random_state'} == {
        c: v for c, v in padrao.items() if c != 'random_state'}
    tempo = custo.tempo_de_inferencia(modelo, X, lote=128, aquecimentos=1, repeticoes=3)
    assert tempo['registros'] == 500
    assert 0 < tempo['minimo_us'] <= tempo['mediana_us'] <= tempo['maximo_us']


@pytest.fixture
def resultado(projeto_desigual, tmp_path):
    passo2 = carregar_passo('p02_limpeza')
    passo2.executar(projeto_desigual, tmp_path / 'p02', tmp_path / 'sem_passo_1.json')
    passo3 = carregar_passo('p03_divisao_70_15_15')
    passo3.executar(projeto_desigual, tmp_path / 'p03',
                    tmp_path / 'p02' / 'resultados' / 'p02_resumo.json')
    passo4 = carregar_passo('p04_treino_balanceado')
    passo4.executar(projeto_desigual, tmp_path / 'p04',
                    tmp_path / 'p03' / 'resultados' / 'p03_resumo.json')
    passo5 = carregar_passo('p05_linha_de_base')
    saida = passo5.executar(
        projeto_desigual, tmp_path / 'p05', None,
        tmp_path / 'p03' / 'resultados' / 'p03_resumo.json',
        tmp_path / 'p04' / 'resultados' / 'p04_resumo.json')
    return (*saida, tmp_path)


def test_quatro_cenarios_com_os_treinos_certos(resultado):
    resumo = resultado[0]
    cenarios = {c['cenario']: c for c in resumo['cenarios']}
    assert list(cenarios) == ['A', 'B', 'C', 'D']
    # Treino balanceado do conjunto de teste: 70 registros de cada dataset (35 e 35).
    assert cenarios['A']['registros_no_treino'] == 210
    assert (cenarios['A']['treina_com'], cenarios['A']['fica_de_fora']) == ('A + B + C', '')
    for letra, fora, com in (('B', 'A', 'B + C'), ('C', 'B', 'A + C'), ('D', 'C', 'A + B')):
        assert (cenarios[letra]['fica_de_fora'], cenarios[letra]['treina_com']) == (fora, com)
        assert cenarios[letra]['registros_no_treino'] == 140
        assert cenarios[letra]['benignos_no_treino'] == cenarios[letra]['ataques_no_treino'] == 70
    assert resumo['modelo'] == 'arvore' and 'teste não foi lido' in resumo['partes_lidas']


def test_medidas_na_validacao_e_no_treino(resultado):
    linhas = pd.DataFrame(resultado[1])
    validacao = linhas[linhas['parte'] == 'validacao']
    # 4 cenários x 3 datasets; em 3 dessas medidas o dataset está fora do treino.
    assert len(validacao) == 12 and int((~validacao['no_treino']).sum()) == 3
    # Validações do conjunto de teste: A 45 registros, B 75 e C 68.
    assert validacao.groupby('dataset')['registros'].first().to_dict() == {'A': 45, 'B': 75, 'C': 68}
    fora = validacao[~validacao['no_treino']]
    assert sorted(zip(fora['cenario'], fora['dataset'])) == [('B', 'A'), ('C', 'B'), ('D', 'C')]
    # No treino, cada cenário é medido só nos datasets que viu: 3 + 2 + 2 + 2.
    assert int((linhas['parte'] == 'treino').sum()) == 9
    assert (linhas['vp'] + linhas['fn'] + linhas['vn'] + linhas['fp'] == linhas['registros']).all()


def test_tres_objetivos(resultado):
    resumo, linhas = resultado[0], pd.DataFrame(resultado[1])
    validacao = linhas[linhas['parte'] == 'validacao']
    objetivos = resumo['objetivos']
    do_a = validacao[validacao['cenario'] == 'A']
    fora = validacao[~validacao['no_treino']]
    for nome, grupo in (('desempenho', do_a), ('generalizacao', fora)):
        assert objetivos[nome]['acuracia_balanceada'] == pytest.approx(
            grupo['acuracia_balanceada'].mean())
        assert objetivos[nome]['erro_pelo_f1_macro'] == pytest.approx(1 - grupo['f1_macro'].mean())
        assert objetivos[nome]['erro_pela_acuracia_balanceada'] == pytest.approx(
            1 - grupo['acuracia_balanceada'].mean())
        assert objetivos[nome]['erro_pela_acuracia'] == pytest.approx(1 - grupo['acuracia'].mean())
    menor = validacao[validacao['no_treino'] & (validacao['cenario'] != 'A')]
    assert len(menor) == 6
    assert objetivos['no_treino_com_um_dataset_a_menos']['f1_macro'] == pytest.approx(
        menor['f1_macro'].mean())
    assert objetivos['custo']['inferencia_mediana_us'] > 0


def test_recall_por_tipo_e_arquivos(resultado):
    _, _, tipos, verificacoes, falhas, pasta = resultado
    assert falhas == []
    assert all(v['situacao'] in ('ok', 'atenção') for v in verificacoes)
    tipos = pd.DataFrame(tipos)
    # Na validação do B, o tipo "grande" tem 45 registros e entra no gráfico; o "raro", com 3, não.
    do_b = tipos[tipos['dataset'] == 'B'].set_index('tipo')
    assert do_b.loc['grande', 'registros_na_validacao'] == 45 and do_b.loc['grande', 'entra_no_grafico']
    assert do_b.loc['raro', 'registros_na_validacao'] == 3 and not do_b.loc['raro', 'entra_no_grafico']
    for nome in ('p05_resumo.json', 'p05_metricas.csv', 'p05_cenarios.csv',
                 'p05_referencias_sem_modelo.csv', 'p05_recall_por_tipo_de_ataque.csv',
                 'p05_verificacoes.json'):
        assert (pasta / 'p05' / 'resultados' / 'arvore' / nome).stat().st_size > 0
    for nome in ('p05_b_conhecido_e_nao_conhecido', 'p05_c_recall_de_ataque_e_de_benigno',
                 'p05_d_recall_por_tipo_de_ataque', 'p05_e_custo',
                 'academico/p05_desempenho_barras', 'academico/p05_desempenho_matrizes',
                 'academico/p05_generalizacao_barras', 'academico/p05_generalizacao_matrizes'):
        assert (pasta / 'p05' / 'figuras' / 'arvore' / f'{nome}.png').stat().st_size > 0
    for nome in ('p05_tabela_academica.md', 'p05_tabela_academica.tex',
                 'p05_legendas_academicas.md'):
        assert (pasta / 'p05' / 'resultados' / 'arvore' / nome).stat().st_size > 0
    assert (pasta / 'dados' / 'p05_linha_de_base' / 'arvore' / 'cenario_A.joblib').exists()


def test_melhor_resposta_fixa_e_o_piso_de_cada_metrica(resultado):
    resumo, _, _, _, _, pasta = resultado
    referencias = pd.read_csv(pasta / 'p05' / 'resultados' / 'arvore'
                              / 'p05_referencias_sem_modelo.csv')
    sem_modelo = resumo['sem_modelo']
    for apelido, do_dataset in referencias.groupby('dataset'):
        pisos = sem_modelo['por_dataset'][apelido]
        # Na acurácia, a melhor resposta fixa é a da classe mais frequente.
        assert pisos['acuracia']['valor'] == pytest.approx(do_dataset['acuracia'].max())
        assert pisos['acuracia']['valor'] >= .5
        assert pisos['acuracia_balanceada']['valor'] == pytest.approx(.5)
        assert pisos['f1_macro']['valor'] == pytest.approx(do_dataset['f1_macro'].max())
    assert sem_modelo['media_dos_datasets']['acuracia_balanceada'] == pytest.approx(.5)


def test_redesenhar_nao_muda_os_numeros(resultado, projeto_desigual):
    resumo, _, _, _, _, pasta = resultado
    figuras = pasta / 'p05' / 'figuras' / 'arvore'
    for figura in figuras.glob('*.png'):
        figura.unlink()
    passo5 = carregar_passo('p05_linha_de_base')
    refeito = passo5.redesenhar(projeto_desigual, pasta / 'p05')
    assert list(refeito['objetivos']) == list(resumo['objetivos'])
    for nome, valores in resumo['objetivos'].items():
        assert refeito['objetivos'][nome] == pytest.approx(valores)
    assert refeito['cenarios'] == resumo['cenarios']
    assert refeito['sem_modelo']['media_dos_datasets'] == pytest.approx(
        resumo['sem_modelo']['media_dos_datasets'])
    assert sorted(f.stem for f in figuras.glob('*.png')) == [
        'p05_b_conhecido_e_nao_conhecido', 'p05_c_recall_de_ataque_e_de_benigno',
        'p05_d_recall_por_tipo_de_ataque', 'p05_e_custo']
    # As figuras da linha de base (barras e matrizes) saem no padrão acadêmico, na subpasta.
    assert len(list((figuras / 'academico').glob('*.png'))) == 2 * (2 + len(resumo['cenarios']) - 1)
