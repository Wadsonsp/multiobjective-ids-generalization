"""Passo 6: as figuras, as tabelas e as legendas mostram o que está nos arquivos de resultado.

O teste copia os resultados gravados para uma pasta temporária, manda o passo refazer o
relatório ali e confere: os arquivos gerados são iguais aos que estão no repositório, e cada
figura desenha exatamente os números dos CSV, lidos aqui por um caminho independente.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from ids import academico
from ids.graficos import plt

RAIZ = Path(__file__).resolve().parents[1]
PASSO = RAIZ / 'passos' / 'p06_nsga2_1a_passada'
RESULTADOS = PASSO / 'resultados' / 'arvore'
GERADOS = ('p06_tabelas.md', 'p06_tabela_academica.md', 'p06_tabela_academica.tex',
           'p06_legendas.md', 'p06_atributos.csv')
NOMES = ['p06_a_fronteira', 'p06_b_fronteira_e_generalizacao', 'p06_c_atributos_da_fronteira',
         'p06_d_andamento_da_busca']
CM = 2.54


@pytest.fixture(scope='module')
def passo6():
    spec = importlib.util.spec_from_file_location('p06', PASSO / 'executar.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def _csv(nome):
    return pd.read_csv(RESULTADOS / nome, dtype={'mascara': str}, float_precision='round_trip')


@pytest.fixture(scope='module')
def gravados():
    resumo = json.loads((RESULTADOS / 'p06_resumo.json').read_text(encoding='utf-8'))
    return resumo, _csv('p06_avaliacoes.csv'), _csv('p06_fronteira.csv'), _csv('p06_geracoes.csv')


@pytest.fixture
def copia(tmp_path):
    destino = tmp_path / 'resultados' / 'arvore'
    destino.mkdir(parents=True)
    for arquivo in RESULTADOS.glob('p06_*'):
        if arquivo.name not in GERADOS:
            shutil.copy(arquivo, destino / arquivo.name)
    return tmp_path


@pytest.fixture
def desenhadas(passo6, copia, monkeypatch):
    figuras = {}
    monkeypatch.setattr(academico, 'salvar',
                        lambda fig, pasta, nome: figuras.__setitem__(nome, fig) or nome)
    passo6.gravar_relatorio(copia, 'arvore')
    yield figuras
    for fig in figuras.values():
        plt.close(fig)


def test_os_arquivos_gravados_sao_os_que_o_script_gera(passo6, copia):
    passo6.gravar_relatorio(copia, 'arvore')
    for nome in GERADOS:
        gerado = (copia / 'resultados' / 'arvore' / nome).read_text(encoding='utf-8')
        assert (RESULTADOS / nome).read_text(encoding='utf-8') == gerado, nome
    for nome in NOMES:
        for extensao in ('png', 'pdf'):
            assert (PASSO / 'figuras' / 'arvore' / f'{nome}.{extensao}').exists(), nome
            assert (copia / 'figuras' / 'arvore' / f'{nome}.{extensao}').stat().st_size > 0


def test_saem_as_quatro_figuras_com_16_cm(desenhadas):
    assert list(desenhadas) == NOMES
    for fig in desenhadas.values():
        assert fig.get_size_inches()[0] * CM == pytest.approx(16)
        textos = ' '.join(t.get_text() for t in fig.findobj(plt.Text)).lower()
        assert 'balanceada' not in textos and 'não visto' not in textos


def _fronteira_unica(fronteira):
    return fronteira.sort_values(['atributos', 'ordem']).drop_duplicates('atributos')


def test_figura_da_fronteira(desenhadas, gravados):
    resumo, avaliacoes, fronteira, _ = gravados
    unica = _fronteira_unica(fronteira)
    escolhida = fronteira[fronteira['escolhida']].iloc[0]
    assert (unica['atributos'].tolist() == sorted(fronteira['atributos'].unique())
            and unica['erro'].is_monotonic_decreasing)
    ax, = desenhadas['p06_a_fronteira'].axes
    todas, do_complemento, da_escolhida = ax.collections
    # Estão desenhadas as seleções que cabem no eixo do erro, e só elas.
    dentro = avaliacoes[avaliacoes['erro'] <= ax.get_ylim()[1]]
    assert sorted(map(tuple, todas.get_offsets().tolist())) == sorted(
        zip(dentro['atributos'].astype(float), dentro['erro']))
    # As seleções novas do complemento, lidas aqui direto do arquivo dele: as de 1 e de 2
    # atributos que a busca não tinha avaliado, em outra cor e à direita da coluna.
    pequenas = pd.read_csv(RESULTADOS / 'p06_pequenas.csv', dtype={'mascara': str},
                           float_precision='round_trip')
    novas = pequenas[~pequenas['mascara'].isin(set(avaliacoes['mascara']))]
    assert len(novas) == int((~pequenas['ja_avaliada_na_busca']).sum()) > 0
    novas_dentro = novas[novas['erro'] <= ax.get_ylim()[1]]
    desenhadas_do_complemento = np.asarray(do_complemento.get_offsets())
    assert sorted(desenhadas_do_complemento[:, 1].tolist()) == sorted(novas_dentro['erro'])
    deslocamento = desenhadas_do_complemento[:, 0] - np.round(desenhadas_do_complemento[:, 0])
    assert np.allclose(deslocamento, deslocamento[0]) and 0 < deslocamento[0] < .5
    assert sorted(np.round(desenhadas_do_complemento[:, 0]).astype(int).tolist()) == sorted(
        novas_dentro['atributos'])
    assert to_hex(do_complemento.get_facecolor()[0]) == '#9ecae1'
    assert to_hex(todas.get_facecolor()[0]) != to_hex(do_complemento.get_facecolor()[0])
    linha, da_base, curva, guia = ax.lines
    assert linha.get_xdata().tolist() == unica['atributos'].tolist()
    assert linha.get_ydata().tolist() == unica['erro'].tolist()
    assert to_hex(linha.get_color()) == '#08519c'
    assert da_escolhida.get_offsets().tolist() == [[escolhida['atributos'], escolhida['erro']]]
    assert to_hex(da_escolhida.get_facecolor()[0]) == '#b2182b'
    assert ax.get_xlabel() == 'Número de atributos' and ax.get_ylabel() == 'Erro (1 − F1-macro)'
    # A linha de base é uma linha horizontal na altura do erro dela, que é o do Passo 5.
    assert set(da_base.get_ydata()) == {resumo['linha_de_base']['erro']}
    assert da_base.get_linestyle() == '--'
    assert resumo['linha_de_base']['erro'] == json.loads(
        (RAIZ / 'passos/p05_linha_de_base/resultados/arvore/p05_resumo.json').read_text(
            encoding='utf-8'))['objetivos']['desempenho']['erro_pelo_f1_macro']
    # O título diz quantas seleções foram avaliadas.
    # O título conta tudo o que foi avaliado: a busca e o complemento.
    assert ax.get_title() == ('Busca da quantidade de atributos: '
                              + f'{len(avaliacoes) + len(novas):,}'.replace(',', '.')
                              + ' seleções avaliadas')
    # Os dois valores da solução escolhida estão nos eixos, em negrito, e só eles; uma linha
    # fina liga o ponto a cada eixo.
    desenhadas['p06_a_fronteira'].canvas.draw()
    for eixo, valor, texto in ((ax.xaxis, escolhida['atributos'], str(escolhida['atributos'])),
                               (ax.yaxis, escolhida['erro'],
                                f"{escolhida['erro']:.3f}".replace('.', ','))):
        em_negrito = [(m.get_loc(), m.label1.get_text()) for m in eixo.get_major_ticks()
                      if m.label1.get_fontweight() == 'bold']
        assert em_negrito == [(valor, texto)]
    assert guia.get_xdata().tolist() == [escolhida['atributos'], escolhida['atributos'], 0]
    assert guia.get_ydata().tolist() == [0, escolhida['erro'], escolhida['erro']]
    # A janela: todas as quantidades avaliadas cabem; no erro, ficam de fora as seleções que a
    # legenda da figura conta, e nenhuma solução da fronteira.
    assert ax.get_xlim()[0] == 0 and ax.get_xlim()[1] > avaliacoes['atributos'].max()
    assert ax.get_ylim()[0] == 0 and ax.get_ylim()[1] > fronteira['erro'].max()
    fora = int((avaliacoes['erro'] > ax.get_ylim()[1]).sum()
               + (novas['erro'] > ax.get_ylim()[1]).sum())
    assert 0 < fora <= .005 * (len(avaliacoes) + len(novas))
    legenda = (RESULTADOS / 'p06_legendas.md').read_text(encoding='utf-8')
    limite = f"{ax.get_ylim()[1]:.2f}".replace('.', ',')
    assert f'O eixo do erro vai até {limite}; ficam acima disso {fora} das seleções' in legenda
    rotulos = [t.get_text() for t in ax.get_legend().get_texts()]
    assert (f"As {len(avaliacoes) + len(novas):,} seleções avaliadas e a fronteira: "
            f"{len(avaliacoes):,} pelo NSGA-II e {len(novas)} por um complemento"
            ).replace(',', '.') in legenda
    assert rotulos == [f'Avaliada pelo NSGA-II ({len(avaliacoes):,})'.replace(',', '.'),
                       f'Avaliada no complemento ({len(novas)})', 'Fronteira', f"Escolhida ({escolhida['atributos']} atributos)",
                       'Referência (37 atributos): erro de '
                       + f"{resumo['linha_de_base']['erro']:.3f}".replace('.', ','),
                       'Mesma distância do ponto ideal']
    # A curva pontilhada: todos os seus pontos estão à mesma distância do ponto ideal que a
    # solução escolhida, com os atributos divididos por 37.
    distancias = np.hypot(curva.get_ydata(), np.asarray(curva.get_xdata()) / 37)
    esperada = np.hypot(escolhida['erro'], escolhida['atributos'] / 37)
    assert distancias == pytest.approx(esperada) and curva.get_linestyle() == ':'
    assert escolhida['distancia_ao_ideal'] == pytest.approx(esperada)
    # E nenhuma solução da fronteira fica mais perto do ponto ideal do que a escolhida.
    assert (np.hypot(fronteira['erro'], fronteira['atributos'] / 37) >= esperada - 1e-15).all()


def test_figura_dos_dois_erros(desenhadas, gravados):
    resumo, _, fronteira, _ = gravados
    unica = _fronteira_unica(fronteira)
    ax, = desenhadas['p06_b_fronteira_e_generalizacao'].axes
    desempenho, base_do_desempenho, generalizacao, base_da_generalizacao = ax.lines
    assert desempenho.get_xdata().tolist() == generalizacao.get_xdata().tolist() == (
        unica['atributos'].tolist())
    assert desempenho.get_ydata().tolist() == unica['erro'].tolist()
    assert generalizacao.get_ydata().tolist() == unica['erro_nao_conhecido'].tolist()
    base = resumo['linha_de_base']
    assert set(base_do_desempenho.get_ydata()) == {base['erro']}
    assert set(base_da_generalizacao.get_ydata()) == {base['erro_de_generalizacao']}
    assert desempenho.get_color() == base_do_desempenho.get_color()
    assert generalizacao.get_color() == base_da_generalizacao.get_color() != desempenho.get_color()
    escolhida = fronteira[fronteira['escolhida']].iloc[0]
    assert [c.get_offsets().tolist() for c in ax.collections] == [
        [[escolhida['atributos'], escolhida['erro']]],
        [[escolhida['atributos'], escolhida['erro_nao_conhecido']]]]
    rotulos = [t.get_text() for t in desenhadas['p06_b_fronteira_e_generalizacao'].legends[0]
               .get_texts()]
    assert rotulos == ['Erro de desempenho (usado na busca)', 'Referência (37 atributos): desempenho',
                       'Erro de generalização (só relatório)', 'Referência (37 atributos): generalização',
                       'Quantidade escolhida']
    assert ax.get_ylim()[0] == 0 and ax.get_ylim()[1] > unica['erro_nao_conhecido'].max()


def test_figura_dos_atributos(desenhadas, gravados):
    resumo, _, fronteira, _ = gravados
    nomes = resumo['nomes_dos_atributos']
    ax, = desenhadas['p06_c_atributos_da_fronteira'].axes
    matriz = np.asarray(ax.images[0].get_array())
    linhas = [t.get_text() for t in ax.get_yticklabels()]
    assert [t.get_text() for t in ax.get_xticklabels()] == [str(k) for k in fronteira['atributos']]
    assert matriz.shape == (len(linhas), len(fronteira))
    for j, (_, solucao) in enumerate(fronteira.iterrows()):
        usados = {nomes[i] for i, c in enumerate(solucao['mascara']) if c == '1'}
        assert usados == set(solucao['selecao'].split(' '))
        assert {linhas[i] for i in np.flatnonzero(matriz[:, j])} == usados
        # 2 marca a coluna da solução escolhida; 1, as outras.
        assert set(matriz[:, j]) - {0} == {2 if solucao['escolhida'] else 1}
    # Só aparecem os atributos que alguma solução da fronteira usa.
    assert set(linhas) == {a for s in fronteira['selecao'] for a in s.split(' ')}


def test_figura_do_andamento(desenhadas, gravados):
    *_, geracoes = gravados
    fig = desenhadas['p06_d_andamento_da_busca']
    do_hv, da_regra = fig.axes          # um painel só, com um eixo de cada lado
    assert do_hv.get_position().bounds == da_regra.get_position().bounds
    curva, *verticais = do_hv.lines
    assert curva.get_xdata().tolist() == geracoes['geracao'].tolist()
    assert curva.get_ydata().tolist() == geracoes['hipervolume'].tolist()
    assert da_regra.lines[0].get_xdata().tolist() == geracoes['geracao'].tolist()
    assert da_regra.lines[0].get_ydata().tolist() == (
        geracoes['atributos_da_mais_proxima_do_ideal'].tolist())
    assert do_hv.get_ylabel() == 'HV (hipervolume) da fronteira'
    assert da_regra.get_ylabel() == 'Quantidade de atributos da solução escolhida'
    assert do_hv.get_title() == f"Andamento da busca do NSGA-II em {len(geracoes)} gerações"
    # Cada curva tem a cor do seu eixo.
    assert to_hex(curva.get_color()) == to_hex(do_hv.yaxis.label.get_color()) == '#08519c'
    assert to_hex(da_regra.lines[0].get_color()) == to_hex(
        da_regra.yaxis.label.get_color()) == '#b2182b'
    assert do_hv.get_ylim()[1] == 1 and do_hv.get_ylim()[0] <= geracoes['hipervolume'].min()
    assert da_regra.get_ylim()[0] == 0 and da_regra.get_ylim()[1] > (
        geracoes['atributos_da_mais_proxima_do_ideal'].max())
    # As duas gerações marcadas, refeitas aqui: a última em que a quantidade mudou e a última
    # em que o HV (hipervolume) cresceu.
    da_quantidade = geracoes['atributos_da_mais_proxima_do_ideal']
    parou = int(geracoes['geracao'][da_quantidade.diff().fillna(0) != 0].max())
    avancou = int(geracoes['geracao'][geracoes['hipervolume'].diff().fillna(0) > 1e-12].max())
    assert [set(v.get_xdata()) for v in verticais] == [{parou}, {avancou}]
    assert all(v.get_linestyle() == ':' for v in verticais)
    assert sorted(t.get_text().replace('\n', ' ') for t in do_hv.texts) == [
        'última mudança da quantidade', 'último avanço do HV (hipervolume)']
    # Em negrito nos eixos, e só eles: as duas gerações, o HV final e a quantidade final.
    fig.canvas.draw()

    def em_negrito(eixo, lado='label1'):
        return [(m.get_loc(), getattr(m, lado).get_text()) for m in eixo.get_major_ticks()
                if getattr(m, lado).get_fontweight() == 'bold']

    assert em_negrito(do_hv.xaxis) == [(parou, str(parou)), (avancou, str(avancou))]
    hv_final = geracoes['hipervolume'].iloc[-1]
    assert em_negrito(do_hv.yaxis) == [(hv_final, f'{hv_final:.3f}'.replace('.', ','))]
    final = int(da_quantidade.iloc[-1])
    assert em_negrito(da_regra.yaxis, 'label2') == [(final, str(final))]
    # Nenhum número de marca encosta no HV final: a marca comum vizinha fica sem número.
    vizinhos = [m.label1.get_text() for m in do_hv.yaxis.get_major_ticks()
                if 0 < abs(m.get_loc() - hv_final) < .03]
    assert set(vizinhos) <= {''}
    legenda = (RESULTADOS / 'p06_legendas.md').read_text(encoding='utf-8')
    assert (f'marcam a geração {parou}, a última em que essa quantidade mudou, e a geração '
            f'{avancou}, a última em que o HV (hipervolume) cresceu') in legenda


def test_tabela_dos_atributos_refeita_por_fora(gravados):
    resumo, avaliacoes, fronteira, _ = gravados
    tabela = pd.read_csv(RESULTADOS / 'p06_atributos.csv', float_precision='round_trip')
    assert sorted(tabela['atributo']) == sorted(resumo['nomes_dos_atributos'])
    # Ordem: onde a presença do atributo mais aumenta o erro, nos pares, vem primeiro.
    assert tabela['diferenca_mediana_do_erro_nos_pares'].is_monotonic_decreasing
    por_mascara = avaliacoes.set_index('mascara')
    for _, linha in tabela.iterrows():
        posicao = resumo['nomes_dos_atributos'].index(linha['atributo'])
        com = avaliacoes['mascara'].str[posicao] == '1'
        # Os pares, refeitos por fora: a mesma seleção com o atributo e sem ele.
        pares = [(m, m[:posicao] + '0' + m[posicao + 1:]) for m in avaliacoes.loc[com, 'mascara']
                 if m[:posicao] + '0' + m[posicao + 1:] in por_mascara.index]
        diferenca = np.array([por_mascara.at[a, 'erro'] - por_mascara.at[b, 'erro']
                              for a, b in pares])
        assert linha['pares'] == len(pares)
        assert linha['pares_com_erro_maior_com'] == (diferenca > 0).sum()
        assert linha['diferenca_mediana_do_erro_nos_pares'] == pytest.approx(np.median(diferenca))
        assert linha['fp_mediano_CIC_nos_pares_com'] == pytest.approx(
            np.median([por_mascara.at[a, 'fp_CIC'] for a, _ in pares]))
        assert linha['fp_mediano_CIC_nos_pares_sem'] == pytest.approx(
            np.median([por_mascara.at[b, 'fp_CIC'] for _, b in pares]))
        assert linha['selecoes_com'] == com.sum() and linha['selecoes_sem'] == (~com).sum()
        assert linha['erro_mediano_com'] == pytest.approx(avaliacoes.loc[com, 'erro'].median())
        assert linha['erro_mediano_sem'] == pytest.approx(avaliacoes.loc[~com, 'erro'].median())
        assert linha['f1_macro_mediano_CIC_com'] == pytest.approx(
            avaliacoes.loc[com, 'f1_macro_CIC'].median())
        assert linha['solucoes_da_fronteira_com'] == (
            fronteira['mascara'].str[posicao] == '1').sum()


def test_tabela_academica_bate_com_a_fronteira(gravados):
    _, _, fronteira, _ = gravados

    def br(valor):
        return f'{valor:.3f}'.replace('.', ',')

    esperadas = [[str(l['atributos']), br(l['erro']), br(l['distancia_ao_ideal']),
                  br(l['erro_nao_conhecido']), br(l['inferencia_mediana_us']),
                  l['selecao'].replace(' ', ', ')] for _, l in fronteira.iterrows()]
    markdown = (RESULTADOS / 'p06_tabela_academica.md').read_text(encoding='utf-8').splitlines()
    assert [[c.strip() for c in linha.strip('|').split('|')] for linha in markdown[2:]] == esperadas
    latex = (RESULTADOS / 'p06_tabela_academica.tex').read_text(encoding='utf-8')
    do_latex = [[c.strip().replace('\\_', '_') for c in linha.strip().removesuffix('\\\\').split('&')]
                for linha in latex.splitlines()
                if linha.count('&') == 5 and not linha.strip().startswith('Atributos &')]
    assert do_latex == esperadas
    for marca in ('\\toprule', '\\midrule', '\\bottomrule', 'Fonte: autoria própria.'):
        assert marca in latex
