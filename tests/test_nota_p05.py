"""A nota do Passo 5 só cita números que existem nos arquivos de resultado.

Regra do projeto: número de resultado não é digitado. São três proteções, da mais forte para
a mais fraca:

1. As tabelas da nota são escritas pelo script. O teste gera as tabelas de novo, a partir dos
   arquivos de resultado, e exige que a nota tenha exatamente esse texto.
2. As frases com números são refeitas aqui, uma a uma, a partir das medidas: cada frase fica
   amarrada ao cenário, ao dataset e à métrica de onde o número vem.
3. Como rede de segurança, todo número com três ou quatro casas e toda contagem grande do
   texto digitado precisam existir em algum arquivo de resultado, ou na lista de derivados.
   Esta proteção é fraca: um número trocado por outro que também existe nos resultados passa.

Se um teste falhar, há duas saídas honestas: corrigir a nota, ou declarar aqui a conta.
"""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ids import conferencia
from ids.texto import br, milhar, pct

RAIZ = Path(__file__).resolve().parents[1]
PASSO = RAIZ / 'passos' / 'p05_linha_de_base'
RESULTADOS = PASSO / 'resultados' / 'arvore'
P3 = RAIZ / 'passos' / 'p03_divisao_70_15_15' / 'resultados' / 'p03_resumo.json'
P4 = RAIZ / 'passos' / 'p04_treino_balanceado' / 'resultados'
FONTES = [RESULTADOS / nome for nome in (
    'p05_resumo.json', 'p05_metricas.csv', 'p05_cenarios.csv', 'p05_referencias_sem_modelo.csv',
    'p05_recall_por_tipo_de_ataque.csv')] + [P3, P4 / 'p04_resumo.json']
DATASETS = ('UNSW', 'ToN', 'CIC')
NAO_VISTO = {'UNSW': 'B', 'ToN': 'C', 'CIC': 'D'}
METRICAS = ('acuracia', 'acuracia_balanceada', 'f1_macro')
# Limiares escolhidos no texto ("abaixo de 0,100", "abaixo de 0,800"). Não são medidas.
LIMIARES = {'0,100', '0,800'}


def ler(nome):
    return pd.read_csv(RESULTADOS / nome, float_precision='round_trip', keep_default_na=False)


@pytest.fixture(scope='module')
def nota():
    return (PASSO / 'NOTA.md').read_text(encoding='utf-8')


@pytest.fixture(scope='module')
def frases(nota):
    """A nota em uma linha só, sem negrito, para procurar frases que quebram de linha."""
    return ' '.join(nota.replace('**', '').split())


@pytest.fixture(scope='module')
def medidas():
    return ler('p05_metricas.csv')


@pytest.fixture(scope='module')
def tipos():
    return ler('p05_recall_por_tipo_de_ataque.csv')


@pytest.fixture(scope='module')
def resumo():
    return json.loads((RESULTADOS / 'p05_resumo.json').read_text(encoding='utf-8'))


def linha(medidas, cenario, dataset, parte='validacao'):
    return medidas[(medidas['cenario'] == cenario) & (medidas['dataset'] == dataset)
                   & (medidas['parte'] == parte)].iloc[0]


def tres(valores):
    a, b, c = (br(v).replace('-', '−') for v in valores)
    return f'{a}, {b} e {c}'


def melhor_fixa(dataset, metrica):
    referencias = ler('p05_referencias_sem_modelo.csv')
    return referencias[referencias['dataset'] == dataset][metrica].max()


# ---------------------------------------------------------------------------------------
# 1. As tabelas são as que o script escreve
# ---------------------------------------------------------------------------------------
def test_as_tabelas_da_nota_sao_geradas_dos_arquivos_de_resultado(nota, resumo):
    caminho = PASSO / 'executar.py'
    spec = importlib.util.spec_from_file_location('p05', caminho)
    passo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(passo)
    geradas = passo.tabelas_da_nota(
        resumo, ler('p05_metricas.csv').to_dict('records'),
        ler('p05_referencias_sem_modelo.csv').to_dict('records'), list(DATASETS)).strip()
    aviso = 'rode: python passos/p05_linha_de_base/executar.py --redesenhar'
    assert (RESULTADOS / 'p05_tabelas.md').read_text(encoding='utf-8').strip() == geradas, aviso
    assert geradas in nota, aviso


# ---------------------------------------------------------------------------------------
# 2. As frases com números, refeitas a partir das medidas
# ---------------------------------------------------------------------------------------
def test_frases_sobre_o_dataset_conhecido(frases, medidas):
    a = {d: linha(medidas, 'A', d) for d in DATASETS}
    do_unsw_e_ton = [a[d][m] for d in ('UNSW', 'ToN') for m in METRICAS]
    assert f'entre {br(min(do_unsw_e_ton))} e {br(max(do_unsw_e_ton))}' in frases
    cic = a['CIC']
    assert f"a precisão é {br(cic['precisao'])}" in frases
    falsos_por_mil = round(1000 * cic['fp'] / (cic['fp'] + cic['vp']))
    assert (f"de cada 1.000 alarmes, {falsos_por_mil} são falsos ({milhar(cic['fp'])} alarmes "
            f"falsos contra {milhar(cic['vp'])} detecções)") in frases
    alarme_falso = [pct(a[d]['fp'], a[d]['fp'] + a[d]['vn']) for d in DATASETS]
    assert (f'é {alarme_falso[0]} no UNSW, {alarme_falso[1]} no ToN e {alarme_falso[2]} no CIC'
            in frases)
    acima = sum(a[d][m] > melhor_fixa(d, m) for d in DATASETS for m in METRICAS)
    assert f'acima da melhor resposta fixa em {acima} das 9 comparações' in frases
    assert (f"acurácia no CIC: {br(cic['acuracia'])} contra {br(melhor_fixa('CIC', 'acuracia'))}"
            in frases)
    assert f"detecte {round(1000 * cic['recall_ataque'])} de cada 1.000 ataques" in frases
    assert ('a acurácia balanceada é ' + tres(a[d]['acuracia_balanceada'] for d in DATASETS)
            in frases)


def test_frases_sobre_o_dataset_nao_conhecido(frases, medidas):
    fora = {d: linha(medidas, NAO_VISTO[d], d) for d in DATASETS}
    balanceadas = [fora[d]['acuracia_balanceada'] for d in DATASETS]
    assert 'a árvore ficou em ' + tres(balanceadas) in frases
    assert all(v < .5 for v in balanceadas)
    assert 'negativo nos três: ' + tres(fora[d]['mcc'] for d in DATASETS) in frases
    assert all(fora[d]['mcc'] < 0 for d in DATASETS)
    assert 'seria ' + tres(1 - v for v in balanceadas) in frases
    por_mil = [round(1000 * fora[d]['recall_ataque']) for d in DATASETS]
    assert f'detecta {por_mil[0]} no UNSW, {por_mil[1]} no ToN e {por_mil[2]} no CIC' in frases
    assert 'recall de ataque de ' + tres(fora[d]['recall_ataque'] for d in DATASETS) in frases
    alarme_falso = [pct(fora[d]['fp'], fora[d]['fp'] + fora[d]['vn']) for d in DATASETS]
    assert f'de {alarme_falso[0]}, {alarme_falso[1]} e {alarme_falso[2]}' in frases
    # Contra a melhor resposta fixa: empate é ser igual com três casas.
    situacao = {'abaixo': 0, 'empate': 0, 'acima': 0}
    for d in DATASETS:
        for m in METRICAS:
            valor, fixa = fora[d][m], melhor_fixa(d, m)
            situacao['empate' if br(valor) == br(fixa) else
                     'abaixo' if valor < fixa else 'acima'] += 1
    assert situacao['acima'] == 0
    assert (f"abaixo em {situacao['abaixo']} comparações e empata em {situacao['empate']}"
            in frases)
    unsw = fora['UNSW']['f1_macro']
    assert f"{br(unsw, 4)} contra {br(melhor_fixa('UNSW', 'f1_macro'), 4)}" in frases


def test_frases_sobre_o_treino_e_o_tamanho(frases, medidas, resumo):
    cenarios = {c['cenario']: c for c in resumo['cenarios']}
    a = cenarios['A']
    assert (f"A queda não vem de o treino ter {milhar(cenarios['B']['registros_no_treino'])} "
            f"registros em vez de {milhar(a['registros_no_treino'])}") in frases
    o = resumo['objetivos']
    assert (tres(o['no_treino_com_um_dataset_a_menos'][m] for m in METRICAS) + ' contra '
            + tres(o['desempenho'][m] for m in METRICAS)) in frases
    do_treino = medidas[(medidas['parte'] == 'treino')]
    erros = {c: int(g['fn'].sum() + g['fp'].sum()) for c, g in do_treino.groupby('cenario')}
    assert int(do_treino['fp'].sum()) == 0
    assert f"ela erra {erros['A']} dos {milhar(a['registros_no_treino'])}" in frases
    do_a = do_treino[do_treino['cenario'] == 'A'].set_index('dataset')['fn']
    assert (f"{erros['A']} no cenário A ({do_a['UNSW']} no UNSW e {do_a['CIC']} no CIC), "
            f"{erros['C']} no cenário C, {erros['D']} no cenário D e nenhum no cenário B"
            in frases)
    assert erros['B'] == 0 and do_a['ToN'] == 0
    assert f"profundidade {a['profundidade']} e {milhar(a['folhas'])} folhas" in frases
    # Custo: medianas com as folhas, e as faixas de cada cenário.
    assert ', '.join(f"{br(cenarios[c]['inferencia_mediana_us'])} ({milhar(cenarios[c]['folhas'])}"
                     + (' folhas)' if c == 'A' else ')') for c in 'ABC') in frases
    for c in 'ABCD':
        assert (f"({br(cenarios[c]['inferencia_minimo_us'])} a "
                f"{br(cenarios[c]['inferencia_maximo_us'])})") in frases
    assert a['inferencia_maximo_us'] / a['inferencia_minimo_us'] == pytest.approx(2, abs=.05)
    verificacoes = json.loads((RESULTADOS / 'p05_verificacoes.json').read_text(encoding='utf-8'))
    assert f'As {len(verificacoes)} verificações passaram na execução' in frases
    assert all(v['situacao'] == 'ok' for v in verificacoes)


def test_frases_sobre_os_tipos_de_ataque(frases, tipos, medidas):
    conhecido = 'recall_com_o_dataset_no_treino'
    nao_conhecido = 'recall_com_o_dataset_fora_do_treino'
    no_grafico = tipos[tipos['entra_no_grafico']]
    assert f'Dos {len(no_grafico)} tipos do gráfico' in frases
    assert (f"{int((no_grafico[nao_conhecido] < .1).sum())} têm recall abaixo de 0,100 e só "
            f"{int((no_grafico[nao_conhecido] > .5).sum())} passam de 0,500") in frases

    def do_tipo(dataset, nome):
        return tipos[(tipos['dataset'] == dataset) & (tipos['tipo'] == nome)].iloc[0]

    for dataset, nome in (('UNSW', 'exploits'), ('ToN', 'xss'), ('CIC', 'dos attacks-hulk')):
        t = do_tipo(dataset, nome)
        assert f'`{nome}` de {br(t[conhecido])} para {br(t[nao_conhecido])}' in frases
    inf = do_tipo('CIC', 'infilteration')
    assert (f'recall de {br(inf[conhecido])} com o CIC conhecido e de '
            f'{br(inf[nao_conhecido])} com o '
            'CIC não conhecido') in frases
    fracos = no_grafico[no_grafico[conhecido] < .8]
    assert f'{len(fracos)} dos {len(no_grafico)} tipos do gráfico ficam abaixo de 0,800' in frases
    for _, t in fracos.iterrows():
        assert f"`{t['tipo']}` ({br(t[conhecido])})" in frases
    assert f"Contando os {len(tipos)} tipos, são {int((tipos[conhecido] < .8).sum())}" in frases
    backdoor, sql = do_tipo('ToN', 'backdoor'), do_tipo('CIC', 'sql injection')
    assert (f"({br(backdoor[conhecido])}, com {backdoor['registros_na_validacao']} registros)"
            in frases)
    assert f"({br(sql[conhecido])}, com {sql['registros_na_validacao']})" in frases
    assert (f"o `analysis` tem {do_tipo('UNSW', 'analysis')['registros_na_validacao']} registros"
            in frases)
    # A infilteration entre os ataques que passaram no CIC conhecido.
    cic = linha(medidas, 'A', 'CIC')
    detectados = round(inf[conhecido] * inf['registros_na_validacao'])
    passaram = inf['registros_na_validacao'] - detectados
    assert f"{milhar(passaram)} dos {milhar(cic['fn'])} ataques que passaram" in frases
    sem_ela = (cic['vp'] - detectados) / (cic['vp'] + cic['fn'] - inf['registros_na_validacao'])
    assert f'o recall de ataque do CIC seria {br(sem_ela)}' in frases


def test_frases_que_vem_dos_passos_anteriores(frases, medidas):
    passo3 = json.loads(P3.read_text(encoding='utf-8'))['datasets']
    passo4 = json.loads((P4 / 'p04_resumo.json').read_text(encoding='utf-8'))
    por_classe = passo4['por_classe_em_cada_dataset']
    mantidos = [100 * por_classe / passo3[d]['treino_benignos'] for d in DATASETS]
    assert (f'manteve {br(mantidos[0], 1)} % dos benignos de treino do UNSW, '
            f'{br(mantidos[1], 1)} % dos do ToN e {br(mantidos[2], 2)} % dos do CIC') in frases
    do_treino = pd.read_csv(P4 / 'p04_tipos_de_ataque.csv')
    for dataset, nome in (('UNSW', 'exploits'), ('ToN', 'xss'), ('CIC', 'dos attacks-hulk')):
        parte = do_treino[(do_treino['dataset'] == dataset) & (do_treino['tipo'] == nome)].iloc[0][
            'parte_dos_ataques_no_treino_balanceado']
        assert f'`{nome}` no {dataset} ({br(parte, 1)} %)' in frases
    vezes = linha(medidas, 'A', 'CIC')['registros'] / linha(medidas, 'A', 'UNSW')['registros']
    certo = f'{round(vezes)} vezes maior que a do UNSW'
    # A frase aparece em dois lugares da nota; as duas cópias precisam estar certas.
    assert frases.count(certo) == frases.count('vezes maior que a do UNSW') >= 1


# ---------------------------------------------------------------------------------------
# 3. Rede de segurança: nenhum número do texto digitado fica sem fonte
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def texto_digitado(nota):
    inicio, fim = nota.index('<!-- tabelas-arvore:inicio -->'), nota.index(
        '<!-- tabelas-arvore:fim -->')
    return nota[:inicio] + nota[fim:]


@pytest.fixture(scope='module')
def valores(medidas, tipos):
    config = yaml.safe_load((RAIZ / 'config.yaml').read_text(encoding='utf-8'))
    derivados = [1 - linha(medidas, NAO_VISTO[d], d)['acuracia_balanceada'] for d in DATASETS]
    inf = tipos[tipos['tipo'] == 'infilteration'].iloc[0]
    detectados = round(inf['recall_com_o_dataset_no_treino'] * inf['registros_na_validacao'])
    cic = linha(medidas, 'A', 'CIC')
    derivados += [inf['registros_na_validacao'] - detectados,
                  (cic['vp'] - detectados)
                  / (cic['vp'] + cic['fn'] - inf['registros_na_validacao'])]
    return (conferencia.valores_dos_arquivos(FONTES) + list(conferencia._valores(config))
            + [float(v) for v in derivados])


def test_todo_decimal_do_texto_digitado_tem_fonte(texto_digitado, valores):
    conhecidos = conferencia.formas_decimais(valores) | LIMIARES
    sem_fonte = sorted(conferencia.decimais_do_texto(texto_digitado) - conhecidos)
    assert not sem_fonte, f'números da nota sem fonte nos resultados: {sem_fonte}'


def test_toda_contagem_grande_do_texto_digitado_tem_fonte(texto_digitado, valores):
    # "1.000" aparece em "de cada 1.000 ataques": é a base da conta, não uma medida.
    conhecidos = conferencia.formas_de_milhar(valores) | {'1.000'}
    sem_fonte = sorted(conferencia.milhares_do_texto(texto_digitado) - conhecidos)
    assert not sem_fonte, f'contagens da nota sem fonte nos resultados: {sem_fonte}'


def test_o_roteiro_repete_os_numeros_da_nota(resumo):
    roteiro = (RAIZ / 'ROTEIRO.md').read_text(encoding='utf-8')
    do_passo = next(l for l in roteiro.splitlines() if l.startswith('| 5 |'))
    o, fixa = resumo['objetivos'], resumo['sem_modelo']['media_dos_datasets']
    for nome, grupo in (('desempenho', o['desempenho']), ('generalizacao', o['generalizacao']),
                        ('melhor resposta fixa', fixa)):
        for metrica in METRICAS:
            assert br(grupo[metrica]) in do_passo, (nome, metrica)
    assert br(o['custo']['inferencia_mediana_us']) in do_passo


def test_trocar_bloco():
    texto = 'a\n<!-- t:inicio -->\nvelho\n<!-- t:fim -->\nb'
    assert conferencia.trocar_bloco(texto, 't', 'novo') == (
        'a\n<!-- t:inicio -->\nnovo\n<!-- t:fim -->\nb')
    with pytest.raises(ValueError):
        conferencia.trocar_bloco('sem marcador', 't', 'novo')
    assert br(0.4569, 4) in conferencia.formas_decimais([0.4569])
