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
    for nome in ('p05_a1_linha_de_base_desempenho', 'p05_a2_linha_de_base_generalizacao',
                 'p05_b_conhecido_e_nao_conhecido',
                 'p05_c_recall_de_ataque_e_de_benigno', 'p05_d_recall_por_tipo_de_ataque',
                 'p05_e_custo', 'p05_f_matrizes_de_confusao'):
        assert (pasta / 'p05' / 'figuras' / 'arvore' / f'{nome}.png').stat().st_size > 0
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
        'p05_a1_linha_de_base_desempenho', 'p05_a2_linha_de_base_generalizacao',
        'p05_b_conhecido_e_nao_conhecido',
        'p05_c_recall_de_ataque_e_de_benigno', 'p05_d_recall_por_tipo_de_ataque', 'p05_e_custo',
        'p05_f_matrizes_de_confusao']


def test_o_grupo_da_media_do_grafico_vem_dos_objetivos(resultado):
    """No gráfico da linha de base, o último grupo de cada painel é a média dos datasets, lida
    de resumo['objetivos']: o gráfico não calcula nem digita esse número."""
    import matplotlib.pyplot as plt
    passo5 = carregar_passo('p05_linha_de_base')
    resumo, linhas = resultado[0], resultado[1]
    datasets = sorted({l['dataset'] for l in linhas})
    metricas = list(passo5.METRICAS_DOS_GRAFICOS)
    for nome in ('desempenho', 'generalizacao'):
        fig, ax = plt.subplots()
        passo5._barras_de_metricas(ax, lambda d, m: .5, datasets, metricas,
                                   [f'Validação do {d}' for d in datasets],
                                   media=resumo['objetivos'][nome])
        alturas = [barra.get_height() for barra in ax.patches]
        assert len(alturas) == len(metricas) * (len(datasets) + 1)
        assert alturas[:-len(metricas)] == [.5] * len(metricas) * len(datasets)
        assert alturas[-len(metricas):] == pytest.approx(
            [resumo['objetivos'][nome][m] for m in metricas])
        rotulos = [r.get_text() for r in ax.get_xticklabels()]
        assert len(rotulos) == len(datasets) + 1 and rotulos[-1].startswith('Média dos ')
        # Os números escritos sobre o grupo da média são os dos objetivos, com três casas.
        escritos = [texto.get_text() for texto in ax.texts][-len(metricas):]
        assert escritos == [passo5.br(resumo['objetivos'][nome][m]) for m in metricas]
        plt.close(fig)


def test_as_duas_figuras_da_linha_de_base_mostram_o_que_o_nome_diz(resultado):
    """A figura de desempenho traz o cenário A e a média de desempenho; a de generalização traz
    o cenário que não treinou com cada dataset e a média de generalização. Nada trocado."""
    passo5 = carregar_passo('p05_linha_de_base')
    resumo, linhas = resultado[0], resultado[1]
    datasets = sorted({l['dataset'] for l in linhas})
    por_cenario, objetivos = resumo['cenarios'], resumo['objetivos']
    assert objetivos['desempenho'] != objetivos['generalizacao']
    desempenho, generalizacao = passo5.paineis_da_linha_de_base(por_cenario, objetivos, datasets)

    assert desempenho['arquivo'] == 'p05_a1_linha_de_base_desempenho'
    assert desempenho['titulo'].startswith('Desempenho: dataset conhecido')
    assert desempenho['cenario_de'] == {d: 'A' for d in datasets}
    assert desempenho['media'] == objetivos['desempenho'] and not desempenho['fundo']

    assert generalizacao['arquivo'] == 'p05_a2_linha_de_base_generalizacao'
    assert generalizacao['titulo'].startswith('Generalização: dataset não conhecido')
    de_fora = {c['fica_de_fora']: c['cenario'] for c in por_cenario if c['fica_de_fora']}
    assert generalizacao['cenario_de'] == de_fora and 'A' not in de_fora.values()
    assert generalizacao['media'] == objetivos['generalizacao'] and generalizacao['fundo']

    # A média de cada figura é a média das barras dos datasets que ela mostra.
    validacao = {(l['cenario'], l['dataset']): l for l in linhas if l['parte'] == 'validacao'}
    for painel in (desempenho, generalizacao):
        for metrica in passo5.METRICAS_DOS_GRAFICOS:
            barras = [validacao[painel['cenario_de'][d], d][metrica] for d in datasets]
            assert painel['media'][metrica] == pytest.approx(np.mean(barras))


def test_as_duas_figuras_desenhadas_batem_com_as_medidas(resultado, monkeypatch, tmp_path):
    """Confere as figuras como elas saem de figura_linha_de_base, e não só as suas peças: nome
    do arquivo, título, rótulos, altura, cor e número de cada barra, média, escala e tamanho."""
    from matplotlib.colors import to_hex
    passo5 = carregar_passo('p05_linha_de_base')
    resumo, linhas = resultado[0], resultado[1]
    datasets = sorted({l['dataset'] for l in linhas})
    por_cenario, objetivos = resumo['cenarios'], resumo['objetivos']
    metricas = list(passo5.METRICAS_DOS_GRAFICOS)
    desenhadas = []
    monkeypatch.setattr(passo5, 'salvar',
                        lambda fig, pasta, nome: desenhadas.append((nome, fig)) or nome)
    passo5.figura_linha_de_base(linhas, por_cenario, objetivos, datasets, 'Árvore de decisão',
                                resumo['atributos'], 'frase do modelo', tmp_path)
    assert [nome for nome, _ in desenhadas] == ['p05_a1_linha_de_base_desempenho',
                                                'p05_a2_linha_de_base_generalizacao']
    # A acurácia balanceada fica só nas tabelas da nota: não aparece nos gráficos.
    assert 'acuracia_balanceada' not in metricas and 'acuracia_balanceada' in passo5.METRICAS_DO_ERRO
    assert metricas == ['recall_ataque', 'recall_benigno', 'precisao', 'acuracia', 'f1_macro']

    # O que cada figura deve mostrar, tirado direto das medidas, sem passar pelo código do passo.
    validacao = [l for l in linhas if l['parte'] == 'validacao']
    do_a = {l['dataset']: l for l in validacao if l['cenario'] == 'A'}
    de_fora = {l['dataset']: l for l in validacao if not l['no_treino']}
    assert sorted(do_a) == sorted(de_fora) == datasets
    esperado = (('Desempenho: dataset conhecido', do_a, objetivos['desempenho']),
                ('Generalização: dataset não conhecido', de_fora, objetivos['generalizacao']))

    for (nome, fig), (titulo, medidas, media) in zip(desenhadas, esperado):
        ax, = fig.axes
        assert ax.get_title(loc='left').startswith(titulo)
        barras = [barra for grupo in ax.containers for barra in grupo]
        alturas = [m[metrica] for m in (*[medidas[d] for d in datasets], media)
                   for metrica in metricas]
        assert [b.get_height() for b in barras] == pytest.approx(alturas)
        assert [to_hex(b.get_facecolor()) for b in barras] == [
            passo5.CORES_DAS_METRICAS[m].lower() for m in metricas] * (len(datasets) + 1)
        # O número escrito sobre cada barra é o da própria barra; os da média, em negrito.
        escritos = [texto for texto in ax.texts]
        assert [texto.get_text() for texto in escritos] == [passo5.br(a) for a in alturas]
        assert [texto.get_fontweight() == 'bold' for texto in escritos] == (
            [False] * len(metricas) * len(datasets) + [True] * len(metricas))
        rotulos = [r.get_text() for r in ax.get_xticklabels()]
        for d, rotulo in zip(datasets, rotulos):
            assert rotulo.startswith(f'Validação do {d}\ncenário {medidas[d]["cenario"]}: ')
        assert rotulos[-1].startswith('Média dos ') and len(rotulos) == len(datasets) + 1
        assert any(texto.get_text() == passo5.RODAPE_DA_MEDIA for texto in fig.texts)
        assert any(texto.get_text() == 'frase do modelo' for texto in fig.texts)

    # As duas figuras têm o mesmo tamanho e a mesma escala nos dois eixos.
    (_, uma), (_, outra) = desenhadas
    assert tuple(uma.get_size_inches()) == tuple(outra.get_size_inches())
    assert uma.axes[0].get_ylim() == outra.axes[0].get_ylim()
    assert uma.axes[0].get_xlim() == outra.axes[0].get_xlim()
