"""Eu verifico o cross-dataset binário com random undersampling no treino."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import cross_binario_undersampling as cb


def base(n_benigno, n_ataque, seed, desloc=0.):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (n_benigno, 6)), rng.normal(1.5 + desloc, 1, (n_ataque, 6))]).astype('float32')
    y = np.repeat([0, 1], [n_benigno, n_ataque]).astype(np.int8)
    ordem = rng.permutation(len(y))
    return X[ordem], y[ordem]


@pytest.fixture
def tres():
    # A e C com benigno em maioria; B com ataque em maioria, como o ToN.
    return {'A': base(900, 100, 1), 'B': base(200, 600, 2, .3), 'C': base(700, 300, 3, -.2)}


MASCARAS = {'Baseline': [1]*6, 'S1': [1, 0, 1, 0, 0, 0]}
NOMES = {'A': ['benign', 'dos', 'worms'], 'B': ['benign', 'dos', 'scanning'],
         'C': ['benign', 'bot', 'dos attacks-hulk']}


@pytest.fixture
def classes(tres):
    """Cada dataset com dois tipos de ataque; só 'dos' se repete pelo nome (em A e B)."""
    saida = {}
    for nome, (_, y) in tres.items():
        rng = np.random.default_rng(len(nome) + int(y.sum()))
        cod = np.where(y == 0, 0, rng.integers(1, 3, len(y))).astype(np.int16)
        saida[nome] = (cod, NOMES[nome])
    return saida


def test_quebra_em_conhecidos_e_nunca_vistos(tres, classes, tmp_path):
    resumo = cb.executar(tres, MASCARAS, tmp_path, seed=42, condicoes=['undersampling 1:1'], classes=classes)
    linhas = {(l['solucao'], l['origem'], l['destino']): l
              for l in map(json.loads, (tmp_path/'resultados.jsonl').read_text().splitlines())}
    por_classe = [json.loads(l) for l in (tmp_path/'por_classe.jsonl').read_text().splitlines()]
    # A -> B: 'dos' existia no treino; 'scanning' nunca foi visto.
    l = linhas[('Baseline', 'A', 'B')]
    (Xa, ya), (Xb, yb) = tres['A'], tres['B']
    idx, _ = cb.subamostrar(ya, 42)
    pred = DecisionTreeClassifier(max_depth=8, random_state=42).fit(Xa[idx], ya[idx]).predict(Xb)
    cod = classes['B'][0]
    assert l['recall_ataque_conhecidos'] == pytest.approx(pred[cod == 1].mean())
    assert l['recall_ataque_nunca_vistos'] == pytest.approx(pred[cod == 2].mean())
    assert (l['ataques_conhecidos'], l['ataques_nunca_vistos']) == (int((cod == 1).sum()), int((cod == 2).sum()))
    for l in linhas.values():
        # As duas partes somam todos os ataques do destino e recompõem o recall de ataque.
        total = l['ataques_conhecidos'] + l['ataques_nunca_vistos']
        assert total == l['vp'] + l['fn']
        soma = (l['recall_ataque_conhecidos'] or 0)*l['ataques_conhecidos'] + \
            (l['recall_ataque_nunca_vistos'] or 0)*l['ataques_nunca_vistos']
        assert soma/total == pytest.approx(l['recall_ataque'])
    # A -> C: nenhum ataque em comum pelo nome; pela categoria-pai, 'dos attacks-hulk' é conhecido.
    l = linhas[('Baseline', 'A', 'C')]
    assert l['recall_ataque_conhecidos'] is None and l['classes_conhecidos'] == 0
    assert l['classes_conhecidos_pai'] == 1 and l['recall_ataque_conhecidos_pai'] is not None
    sel = [x for x in por_classe if (x['solucao'], x['origem'], x['destino']) == ('Baseline', 'A', 'C')]
    assert {(x['classe'], x['conhecida'], x['conhecida_pela_categoria_pai']) for x in sel} == \
        {('bot', False, False), ('dos attacks-hulk', False, True)}
    m = resumo['medias_cross'][0]
    # 'dos' só é comum entre A e B: duas direções com ataques conhecidos pelo nome.
    assert m['direcoes_com_conhecidos'] == 2 and m['direcoes_com_nunca_vistos'] == 6
    for nome in ['05_ataques_conhecidos_e_nunca_vistos.png',
                 '06_ataques_conhecidos_e_nunca_vistos_categoria_pai.png', 'recall_por_classe.csv']:
        assert (tmp_path/nome).stat().st_size > 0


def test_binarizar():
    assert cb.binarizar(np.array(['benign', 'dos', 'Benign', 'scanning'], dtype=object)).tolist() == [0, 1, 0, 1]
    assert cb.binarizar(np.array([0, 1, 1])).tolist() == [0, 1, 1]


def test_undersampling_iguala_e_e_reproduzivel():
    _, y = base(900, 100, 1)
    idx, info = cb.subamostrar(y, 42)
    assert (info['benignos_depois'], info['ataques_depois'], info['classe_reduzida']) == (100, 100, 'benigno')
    assert (info['benignos_antes'], info['ataques_antes']) == (900, 100)
    # Toda a classe menor fica; nenhum índice se repete.
    assert set(np.flatnonzero(y == 1)) <= set(idx) and len(set(idx)) == len(idx) == 200
    outra, info2 = cb.subamostrar(y, 42)
    assert outra.tolist() == idx.tolist() and info2['sha256_dos_indices'] == info['sha256_dos_indices']
    assert cb.subamostrar(y, 7)[1]['sha256_dos_indices'] != info['sha256_dos_indices']


def test_undersampling_reduz_o_ataque_quando_ele_e_a_maioria():
    _, y = base(200, 600, 2)
    idx, info = cb.subamostrar(y, 42)
    assert info['classe_reduzida'] == 'ataque' and (info['benignos_depois'], info['ataques_depois']) == (200, 200)
    _, parcial = cb.subamostrar(y, 42, proporcao=.5)
    assert (parcial['benignos_depois'], parcial['ataques_depois']) == (200, 400)
    with pytest.raises(ValueError, match='benignos e de ataque'):
        cb.subamostrar(np.zeros(10, dtype=np.int8), 42)


def test_medidas_conferem_com_o_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    cm = cb.matriz(y, p)
    assert cm.tolist() == confusion_matrix(y, p).tolist()
    m = cb.medidas(cm)
    assert m['f1_macro_binario'] == pytest.approx(f1_score(y, p, average='macro'))
    assert m['mcc'] == pytest.approx(matthews_corrcoef(y, p))
    # Responder sempre "benigno" e sempre "ataque", medidos de verdade.
    assert m['trivial_sempre_benigno'] == pytest.approx(f1_score(y, np.zeros(500, int), average='macro'))
    assert m['trivial_sempre_ataque'] == pytest.approx(f1_score(y, np.ones(500, int), average='macro'))


def test_execucao_completa_e_retomada(tres, tmp_path):
    resumo = cb.executar(tres, MASCARAS, tmp_path, seed=42, intra=True)
    linhas = [json.loads(l) for l in (tmp_path/'resultados.jsonl').read_text().splitlines()]
    cross = [l for l in linhas if l['tipo'] == 'cross']
    assert len(cross) == 3*6*2 and len([l for l in linhas if l['tipo'] == 'intra']) == 3*3*2
    for l in cross:
        # O teste é o dataset de destino inteiro, na distribuição natural.
        assert l['vn'] + l['fp'] + l['fn'] + l['vp'] == len(tres[l['destino']][1])
        esperado = {'A': 200, 'B': 400, 'C': 600}[l['origem']] if l['condicao'] == 'undersampling 1:1' \
            else len(tres[l['origem']][1])
        assert l['registros_de_treino'] == esperado
    assert resumo['amostragem']['B']['classe_reduzida'] == 'ataque'
    assert len(resumo['medias_cross']) == 3*2 and resumo['medias_cross'][0]['avaliacoes'] == 6
    for nome in ['01_medias_por_condicao.png', '02_por_direcao_undersampling_1para1.png',
                 '03_balanceamento_do_treino.png', '04_intra_dataset.pdf', 'resultados.csv', 'medias.csv',
                 'resumo.json', 'protocolo.json']:
        assert (tmp_path/nome).stat().st_size > 0
    # Rodar de novo não repete nenhuma avaliação e dá os mesmos números.
    antes = (tmp_path/'resultados.jsonl').read_text()
    de_novo = cb.executar(tres, MASCARAS, tmp_path, seed=42, intra=True)
    assert (tmp_path/'resultados.jsonl').read_text() == antes
    assert de_novo['medias_cross'] == resumo['medias_cross']
    with pytest.raises(ValueError, match='pasta nova'):
        cb.executar(tres, MASCARAS, tmp_path, seed=7)


def test_condicoes_reproduzem_o_treino_direto(tres, tmp_path):
    cb.executar(tres, MASCARAS, tmp_path, seed=42, condicoes=['pesos balanceados', 'undersampling 1:1'])
    linhas = [json.loads(l) for l in (tmp_path/'resultados.jsonl').read_text().splitlines()]
    (Xa, ya), (Xb, yb) = tres['A'], tres['B']
    direto = DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42).fit(Xa, ya)
    l = next(x for x in linhas if (x['condicao'], x['solucao'], x['origem'], x['destino']) ==
             ('pesos balanceados', 'Baseline', 'A', 'B'))
    assert [[l['vn'], l['fp']], [l['fn'], l['vp']]] == confusion_matrix(yb, direto.predict(Xb)).tolist()
    idx, _ = cb.subamostrar(ya, 42)
    sub = DecisionTreeClassifier(max_depth=8, random_state=42).fit(Xa[idx][:, [0, 2]], ya[idx])
    l = next(x for x in linhas if (x['condicao'], x['solucao'], x['origem'], x['destino']) ==
             ('undersampling 1:1', 'S1', 'A', 'B'))
    assert [[l['vn'], l['fp']], [l['fn'], l['vp']]] == confusion_matrix(yb, sub.predict(Xb[:, [0, 2]])).tolist()


def test_mascaras_e_referencia_do_e2_gravado():
    raiz = Path(__file__).resolve().parents[1]/'Resultados/tres_datasets_v1/metricas'
    pastas = sorted(raiz.glob('pareto_*'))
    if not pastas:
        pytest.skip('resultados gravados ausentes')
    ordem = json.loads((pastas[0]/'avaliacao_baseline.json').read_text())['atributos']
    mascaras = cb.ler_mascaras(pastas[0], ordem)
    assert list(mascaras) == ['Baseline', 'S1', 'S2', 'S3', 'S4']
    assert [sum(m) for m in mascaras.values()] == [37, 7, 8, 11, 12]
    with pytest.raises(ValueError, match='não coincidem'):
        cb.ler_mascaras(pastas[0], ordem[::-1])
    linhas, por_classe = cb.referencia_original(pastas[0])
    for l in linhas:
        # A quebra lida da matriz gravada recompõe o recall de ataque já calculado.
        total = l['ataques_conhecidos'] + l['ataques_nunca_vistos']
        soma = (l['recall_ataque_conhecidos'] or 0)*l['ataques_conhecidos'] + \
            (l['recall_ataque_nunca_vistos'] or 0)*l['ataques_nunca_vistos']
        assert soma/total == pytest.approx(l['recall_ataque'])
    # De UNSW para CIC não há classe de ataque em comum: todo ataque sinalizado é de classe nunca vista.
    l = next(x for x in linhas if (x['solucao'], x['origem'], x['destino']) == ('Baseline', 'UNSW', 'CIC'))
    assert l['recall_ataque_conhecidos'] is None and l['classes_conhecidos'] == 0
    assert l['recall_ataque_nunca_vistos'] == pytest.approx(0.752, abs=5e-4)
    assert {x['classe'] for x in por_classe if x['conhecida'] and x['origem'] == 'UNSW' and x['destino'] == 'ToN'} \
        == {'backdoor', 'dos'}
    med = {(m['condicao'], m['solucao']): m for m in cb.medias(linhas)}
    assert med[(cb.ORIGINAL, 'Baseline')]['direcoes_com_conhecidos'] == 2
    assert med[(cb.ORIGINAL, 'S2')]['recall_ataque'] == pytest.approx(0.205, abs=5e-4)
    assert med[(cb.ORIGINAL, 'Baseline')]['f1_macro_binario'] == pytest.approx(0.356, abs=5e-4)
    assert med[(cb.ORIGINAL, 'Baseline')]['trivial_sempre_benigno'] == pytest.approx(0.391, abs=5e-4)


def test_linha_de_comando_com_parquets(tmp_path, monkeypatch):
    """O caminho real: Parquet NF-v2, pré-processamento do E2 e as máscaras gravadas."""
    rng = np.random.default_rng(42)
    pasta = tmp_path/'Datasets'
    pasta.mkdir()
    bases = {}
    for i, nome in enumerate(['NF-UNSW-NB15-v2', 'NF-ToN-IoT-v2', 'NF-CSE-CIC-IDS2018-v2']):
        n = 400
        ataque = rng.random(n) < [.1, .7, .2][i]
        df = pd.DataFrame({c: rng.normal(ataque*1.5, 1) for c in
                           ['PROTOCOL', 'IN_BYTES', 'OUT_BYTES', 'FLOW_DURATION_MILLISECONDS', 'TCP_FLAGS']})
        df['L4_SRC_PORT'], df['L4_DST_PORT'], df['MIN_TTL'], df['MAX_TTL'] = 1, 2, 3, 4
        df['Label'] = ataque.astype(int)
        df['Attack'] = np.where(ataque, ['DoS', 'scanning', 'Bot'][i], 'Benign')
        df.to_parquet(pasta/f'{nome}.parquet')
        bases[nome] = {'arquivo': f'{nome}.parquet'}
    raiz = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((raiz/'src/config_tres_datasets.yaml').read_text())
    config['datasets'] = {'pasta_local': str(pasta), 'bases': bases}
    (tmp_path/'config.yaml').write_text(yaml.safe_dump(config))
    ordem = ['PROTOCOL', 'IN_BYTES', 'OUT_BYTES', 'FLOW_DURATION_MILLISECONDS', 'TCP_FLAGS']
    metricas = tmp_path/'pareto_x'
    metricas.mkdir()
    for nome, mascara in [('avaliacao_baseline.json', [1]*5), ('avaliacao_solucao_00.json', [0, 1, 1, 0, 0])]:
        (metricas/nome).write_text(json.dumps(dict(atributos=ordem, avaliacoes=[dict(mascara=mascara)])))
    monkeypatch.setattr(sys, 'argv', ['x', '--config', str(tmp_path/'config.yaml'), '--metricas', str(metricas),
                                     '--saida', str(tmp_path/'saida'), '--linhas', '400',
                                     '--condicoes', 'undersampling 1:1'])
    cb.main()
    resumo = json.loads((tmp_path/'saida/resumo.json').read_text())
    assert list(resumo['protocolo']['mascaras']) == ['Baseline', 'S1']
    assert resumo['amostragem']['NF-ToN-IoT-v2']['classe_reduzida'] == 'ataque'
    assert len(resumo['medias_cross']) == 2 and (tmp_path/'saida/01_medias_por_condicao.png').exists()
    # Cada dataset sintético tem um tipo de ataque diferente: todos os ataques do destino são nunca vistos.
    assert resumo['medias_cross'][0]['recall_ataque_conhecidos'] is None
    assert resumo['medias_cross'][0]['direcoes_com_nunca_vistos'] == 6
    assert (tmp_path/'saida/05_ataques_conhecidos_e_nunca_vistos.png').exists()
