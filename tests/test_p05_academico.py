"""Passo 5: as figuras, a tabela e as legendas no padrão acadêmico mostram o que foi medido.

O que se confere aqui, sempre contra os arquivos de resultado gravados no repositório
(p05_metricas.csv e p05_resumo.json), lidos por um caminho que não passa pelo código do passo:

  - cada célula das matrizes: a taxa por classe real, a contagem e a cor;
  - cada barra: a altura, a cor, a ordem, e a média vinda de resumo['objetivos'];
  - a tabela e as legendas gravadas são exatamente as que o script gera, e a tabela bate,
    célula a célula, com as medidas;
  - o estilo pedido: fonte, tamanhos, eixos, o que não pode aparecer na figura.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from ids import academico
from ids.graficos import plt

RAIZ = Path(__file__).resolve().parents[1]
PASSO = RAIZ / 'passos' / 'p05_linha_de_base'
RESULTADOS = PASSO / 'resultados' / 'arvore'
FIGURAS = PASSO / 'figuras' / 'arvore' / 'academico'
DATASETS = ['UNSW', 'ToN', 'CIC']
BARRAS = ['recall_ataque', 'recall_benigno', 'precisao', 'f1_macro']
# As cores pedidas na especificação, escritas aqui e não lidas do módulo que é testado.
CORES = {'recall_ataque': '#08519c', 'recall_benigno': '#4292c6', 'precisao': '#9ecae1',
         'f1_macro': '#b2182b'}
NOMES_DAS_METRICAS = ['Recall de ataque', 'Recall de benigno', 'Precisão', 'F1-macro']
CM = 2.54
NOMES = [f'p05_{objetivo}_{peca}' for objetivo in ('desempenho', 'generalizacao')
         for peca in ('matrizes', 'matriz_unsw', 'matriz_ton', 'matriz_cic', 'barras')]


@pytest.fixture(scope='module')
def passo5():
    spec = importlib.util.spec_from_file_location('p05', PASSO / 'executar.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope='module')
def resumo():
    return json.loads((RESULTADOS / 'p05_resumo.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def medidas():
    """dataset -> medida na validação, para as duas situações, direto do CSV."""
    tabela = pd.read_csv(RESULTADOS / 'p05_metricas.csv', float_precision='round_trip')
    validacao = tabela[tabela['parte'] == 'validacao']
    conhecido = validacao[validacao['cenario'] == 'A'].set_index('dataset')
    nao_conhecido = validacao[~validacao['no_treino'].astype(bool)].set_index('dataset')
    assert sorted(conhecido.index) == sorted(nao_conhecido.index) == sorted(DATASETS)
    assert set(nao_conhecido['cenario']) == {'B', 'C', 'D'}
    return {'desempenho': conhecido, 'generalizacao': nao_conhecido}


@pytest.fixture
def desenhadas(passo5, resumo, monkeypatch, tmp_path):
    """Roda o passo com os resultados gravados e guarda as figuras, sem gravar arquivo."""
    figuras = {}
    monkeypatch.setattr(academico, 'salvar',
                        lambda fig, pasta, nome: figuras.__setitem__(nome, fig) or nome)
    linhas = passo5._ler_tabela(RESULTADOS, 'p05_metricas.csv')
    passo5.gravar_material_academico(tmp_path, 'arvore', resumo, linhas, DATASETS)
    yield figuras
    for fig in figuras.values():
        plt.close(fig)


def taxas_esperadas(m):
    ataques, benignos = m['vp'] + m['fn'], m['fp'] + m['vn']
    return [[100 * m['vp'] / ataques, 100 * m['fn'] / ataques],
            [100 * m['fp'] / benignos, 100 * m['vn'] / benignos]]


def textos_esperados(m):
    """Na ordem em que as células são escritas: linha a linha, a taxa e depois a contagem."""
    contagens = [[m['vp'], m['fn']], [m['fp'], m['vn']]]
    saida = []
    for linha_de_taxas, linha_de_contagens in zip(taxas_esperadas(m), contagens):
        for taxa, quantos in zip(linha_de_taxas, linha_de_contagens):
            saida += [f'{taxa:.1f}'.replace('.', ',') + '%',
                      '(' + f'{int(quantos):,}'.replace(',', '.') + ')']
    return saida


# ---------------------------------------------------------------------------------------
# 1. Números no padrão brasileiro e a conta das taxas
# ---------------------------------------------------------------------------------------
def test_formatos_brasileiros():
    assert academico.porcento(95.78) == '95,8%'
    assert academico.decimal(0.8531) == '0,853'
    assert academico.decimal(0.85, 2) == '0,85'
    assert academico.contagem(263431) == '263.431'
    assert academico.contagem(931) == '931'


def test_a_taxa_e_por_classe_real_e_nao_pela_contagem():
    pequeno = academico.contagens_da_matriz({'vp': 9, 'fn': 1, 'fp': 2, 'vn': 8})
    grande = academico.contagens_da_matriz({'vp': 9000, 'fn': 1000, 'fp': 200000, 'vn': 800000})
    assert academico.taxas_por_classe_real(pequeno).tolist() == [[90, 10], [20, 80]]
    # Um dataset mil vezes maior, com as mesmas proporções, tem as mesmas taxas (e cores).
    assert academico.taxas_por_classe_real(grande) == pytest.approx(
        academico.taxas_por_classe_real(pequeno))
    sem_ataques = academico.contagens_da_matriz({'vp': 0, 'fn': 0, 'fp': 1, 'vn': 3})
    assert academico.taxas_por_classe_real(sem_ataques).tolist() == [[0, 0], [25, 75]]


def test_cor_do_texto_das_celulas():
    # A razão de contraste, contra valores conhecidos da definição (WCAG).
    assert academico._contraste('white', 'black') == pytest.approx(21)
    assert academico._contraste('#777777', 'white') == pytest.approx(4.48, abs=.01)
    assert academico._contraste('red', 'white') == pytest.approx(4.0, abs=.01)
    assert academico._contraste('#00ff00', 'black') == pytest.approx(15.3, abs=.01)
    assert academico.cor_do_texto(0) == academico.TEXTO
    assert academico.cor_do_texto(100) == 'white'
    # Padrão: a cor com mais contraste sobre a cor da célula, para qualquer taxa.
    for taxa in range(0, 101):
        fundo = plt.colormaps['Blues'](taxa / 100)[:3]
        branco, escuro = (academico._contraste(cor, fundo) for cor in ('white', academico.TEXTO))
        assert academico.cor_do_texto(taxa) == ('white' if branco >= escuro else academico.TEXTO)
        assert max(branco, escuro) >= 4, taxa  # legível em toda a escala
    # A regra fixa da especificação continua disponível.
    assert academico.cor_do_texto(50, limiar=50) == 'white'
    assert academico.cor_do_texto(49.9, limiar=50) == academico.TEXTO


# ---------------------------------------------------------------------------------------
# 2. As figuras, como saem do passo
# ---------------------------------------------------------------------------------------
def test_saem_as_dez_figuras_com_os_nomes_certos(desenhadas):
    assert list(desenhadas) == NOMES


@pytest.mark.parametrize('objetivo', ['desempenho', 'generalizacao'])
def test_matrizes_de_confusao_batem_com_as_medidas(desenhadas, medidas, objetivo):
    painel = desenhadas[f'p05_{objetivo}_matrizes']
    assert tuple(painel.get_size_inches() * CM) == pytest.approx((16, 5.4))
    *eixos, barra = painel.axes
    assert [ax.get_title() for ax in eixos] == ['(a) UNSW', '(b) ToN', '(c) CIC']
    assert [ax.get_ylabel() for ax in eixos] == ['Classe real', '', '']
    assert barra.get_ylabel() == 'Taxa por classe real (%)'
    assert barra.get_ylim() == (0, 100)
    # Nenhum título geral, rodapé ou texto solto na figura.
    assert painel._suptitle is None and not painel.texts and not painel.legends

    individuais = [desenhadas[f'p05_{objetivo}_matriz_{d.lower()}'] for d in DATASETS]
    for d, ax, individual in zip(DATASETS, eixos, individuais):
        m = medidas[objetivo].loc[d]
        assert tuple(individual.get_size_inches() * CM) == pytest.approx((7.5, 6.0))
        sozinho, barra_do_individual = individual.axes
        assert sozinho.get_title() == d and sozinho.get_ylabel() == 'Classe real'
        assert barra_do_individual.get_ylim() == (0, 100)
        for eixo in (ax, sozinho):
            imagem, = eixo.images
            assert np.allclose(imagem.get_array(), taxas_esperadas(m), rtol=1e-12, atol=0)
            assert np.allclose(imagem.get_array().sum(axis=1), 100)
            assert imagem.get_clim() == (0, 100) and imagem.get_cmap().name == 'Blues'
            assert [t.get_text() for t in eixo.texts] == textos_esperados(m)
            # Cada texto está na célula certa: x é a coluna (classe prevista) e y, a linha
            # (classe real); a taxa fica acima do centro da célula e a contagem, abaixo.
            posicoes = [t.get_position() for t in eixo.texts]
            assert [x for x, _ in posicoes] == [0, 0, 1, 1, 0, 0, 1, 1]
            assert [round(y) for _, y in posicoes] == [0, 0, 0, 0, 1, 1, 1, 1]
            assert all(taxa[1] < round(taxa[1]) < quantos[1]
                       for taxa, quantos in zip(posicoes[0::2], posicoes[1::2]))
            assert [(t.get_fontsize(), t.get_fontweight()) for t in eixo.texts] == [
                (9, 'bold'), (7.5, 'normal')] * 4
            taxas = np.array(taxas_esperadas(m)).ravel()
            assert [t.get_color() for t in eixo.texts] == [
                academico.cor_do_texto(taxa) for taxa in taxas for _ in range(2)]
            assert eixo.get_xlabel() == 'Classe prevista'
            assert [t.get_text() for t in eixo.get_xticklabels()] == ['Ataque', 'Benigno']
            # No painel, só a matriz da esquerda mostra os rótulos do eixo compartilhado.
            mostra_o_eixo_y = eixo is sozinho or eixo is eixos[0]
            assert [t.get_text() for t in eixo.get_yticklabels()] == (
                ['Ataque', 'Benigno'] if mostra_o_eixo_y else [])
            assert eixo.title.get_fontsize() == 10 and eixo.title.get_fontweight() == 'bold'
            assert eixo.xaxis.label.get_fontsize() == 9.5
            assert {t.get_fontsize() for t in eixo.get_xticklabels()} == {8.5}


@pytest.mark.parametrize('objetivo', ['desempenho', 'generalizacao'])
def test_barras_batem_com_as_medidas_e_com_os_objetivos(desenhadas, medidas, resumo, objetivo):
    fig = desenhadas[f'p05_{objetivo}_barras']
    assert tuple(fig.get_size_inches() * CM) == pytest.approx((16, 6.8))
    ax, = fig.axes
    media = resumo['objetivos'][objetivo]
    # A média do gráfico é a do resumo, e o resumo é a média simples dos três datasets.
    for metrica in BARRAS:
        assert media[metrica] == pytest.approx(
            np.mean([medidas[objetivo].loc[d, metrica] for d in DATASETS]))
    alturas = [[*(medidas[objetivo].loc[d, metrica] for d in DATASETS), media[metrica]]
               for metrica in BARRAS]
    # Um grupo de barras por métrica: cor lisa, sem hachura, com o contorno escuro.
    preenchimentos = ax.containers
    assert len(preenchimentos) == len(BARRAS)
    for metrica, esperadas, cheias in zip(BARRAS, alturas, preenchimentos):
        assert [b.get_height() for b in cheias] == pytest.approx(esperadas)
        assert {to_hex(b.get_facecolor()) for b in cheias} == {CORES[metrica]}
        assert {b.get_hatch() for b in cheias} == {None}
        assert {to_hex(b.get_edgecolor()) for b in cheias} == {'#222222'}
        assert {b.get_linewidth() for b in cheias} == {0.6}
    # As barras de um dataset ficam em volta do rótulo desse dataset, na ordem das métricas.
    centros = np.array([[b.get_x() + b.get_width() / 2 for b in cheias]
                        for cheias in preenchimentos])
    assert centros.mean(axis=0) == pytest.approx(ax.get_xticks())
    assert (np.diff(centros, axis=0) > 0).all()

    assert [t.get_text() for t in ax.get_xticklabels()] == [*DATASETS, 'Média']
    assert [t.get_fontweight() for t in ax.get_xticklabels()] == ['normal'] * 3 + ['bold']
    assert ax.get_ylim() == (0, 1) and ax.get_ylabel() == 'Valor da métrica'
    assert [t.get_text() for t in ax.get_yticklabels()] == ['0,0', '0,2', '0,4', '0,6', '0,8',
                                                            '1,0']
    assert not ax.spines['top'].get_visible() and not ax.spines['right'].get_visible()
    # Sem título, sem números sobre as barras, sem rodapé.
    assert ax.get_title() == '' and fig._suptitle is None and not ax.texts and not fig.texts
    legenda = ax.get_legend()
    assert [t.get_text() for t in legenda.get_texts()] == NOMES_DAS_METRICAS
    assert [to_hex(p.get_facecolor()) for p in legenda.get_patches()] == [
        CORES[m] for m in BARRAS]
    assert legenda._ncols == 4 and not legenda.get_frame_on()
    # A linha pontilhada separa os datasets do grupo da média.
    separador, = ax.lines
    assert separador.get_linestyle() == ':' and ax.get_xticks()[2] < separador.get_xdata()[0] < (
        ax.get_xticks()[3])


def test_as_duas_figuras_de_barras_tem_o_mesmo_tamanho_e_a_mesma_escala(desenhadas):
    """Para comparar o desempenho e a generalização uma sobre a outra."""
    uma, outra = desenhadas['p05_desempenho_barras'], desenhadas['p05_generalizacao_barras']
    assert tuple(uma.get_size_inches()) == tuple(outra.get_size_inches())
    assert uma.axes[0].get_ylim() == outra.axes[0].get_ylim()
    assert uma.axes[0].get_xlim() == outra.axes[0].get_xlim()
    assert list(uma.axes[0].get_xticks()) == list(outra.axes[0].get_xticks())


def test_a_acuracia_so_entra_no_grafico_quando_pedida(medidas, resumo, monkeypatch, tmp_path):
    figuras = []
    monkeypatch.setattr(academico, 'salvar', lambda fig, pasta, nome: figuras.append(fig))
    valores = {d: medidas['desempenho'].loc[d].to_dict() for d in DATASETS}
    for incluir in (False, True):
        academico.figura_barras(valores, resumo['objetivos']['desempenho'], tmp_path, 'x',
                                incluir_acuracia=incluir)
    sem, com = ([t.get_text() for t in fig.axes[0].get_legend().get_texts()] for fig in figuras)
    assert 'Acurácia' not in sem and len(sem) == 4
    assert com == ['Recall de ataque', 'Recall de benigno', 'Precisão', 'Acurácia', 'F1-macro']
    cheias = figuras[1].axes[0].containers[3]  # a quarta métrica, a acurácia
    assert [b.get_height() for b in cheias] == pytest.approx(
        [*(valores[d]['acuracia'] for d in DATASETS), resumo['objetivos']['desempenho']['acuracia']])
    for fig in figuras:
        plt.close(fig)


def test_a_hachura_so_entra_quando_pedida(medidas, resumo, monkeypatch, tmp_path):
    figuras = []
    monkeypatch.setattr(academico, 'salvar', lambda fig, pasta, nome: figuras.append(fig))
    valores = {d: medidas['desempenho'].loc[d].to_dict() for d in DATASETS}
    academico.figura_barras(valores, resumo['objetivos']['desempenho'], tmp_path, 'x',
                            com_hachura=True)
    ax, = figuras[0].axes
    cheias, contornos = ax.containers[0::2], ax.containers[1::2]
    assert [{b.get_hatch() for b in grupo} for grupo in cheias] == [
        {academico.BARRAS[m]['hachura']} for m in BARRAS]
    for grupo, contorno, metrica in zip(cheias, contornos, BARRAS):
        esperadas = [*(valores[d][metrica] for d in DATASETS),
                     resumo['objetivos']['desempenho'][metrica]]
        assert [b.get_height() for b in grupo] == pytest.approx(esperadas)
        assert [b.get_height() for b in contorno] == pytest.approx(esperadas)
    plt.close(figuras[0])


def test_nenhum_texto_das_figuras_fala_da_acuracia_balanceada_nem_de_cenario(desenhadas):
    for nome, fig in desenhadas.items():
        textos = ' '.join(t.get_text() for t in fig.findobj(plt.Text)).lower()
        for proibido in ('balanceada', 'cenário', 'treina', 'detectados', 'alarmes', 'resposta'):
            assert proibido not in textos, (nome, proibido)


def test_o_estilo_academico_nao_vaza_para_as_outras_figuras(desenhadas):
    assert desenhadas
    assert plt.rcParams['font.family'] != ['serif']
    assert not plt.rcParams['figure.constrained_layout.use']


def test_arquivos_em_pdf_e_em_png_com_300_dpi_e_16_cm(medidas, resumo, tmp_path):
    from PIL import Image
    valores = {d: medidas['desempenho'].loc[d].to_dict() for d in DATASETS}
    academico.figura_barras(valores, resumo['objetivos']['desempenho'], tmp_path, 'barras')
    academico.figura_matrizes(
        {d: academico.contagens_da_matriz(valores[d]) for d in DATASETS}, tmp_path, 'matrizes')
    for nome in ('barras', 'matrizes'):
        assert (tmp_path / f'{nome}.pdf').read_bytes().startswith(b'%PDF')
        imagem = Image.open(tmp_path / f'{nome}.png')
        assert imagem.info['dpi'][0] == pytest.approx(300, abs=1)
        assert imagem.size[0] / 300 * CM == pytest.approx(16, abs=.05)


# ---------------------------------------------------------------------------------------
# 3. A tabela e as legendas: geradas, e não digitadas
# ---------------------------------------------------------------------------------------
def test_os_arquivos_gravados_sao_os_que_o_script_gera(passo5, resumo, tmp_path):
    linhas = passo5._ler_tabela(RESULTADOS, 'p05_metricas.csv')
    passo5.gravar_material_academico(tmp_path, 'arvore', resumo, linhas, DATASETS)
    for nome in ('p05_tabela_academica.md', 'p05_tabela_academica.tex',
                 'p05_legendas_academicas.md'):
        gerado = (tmp_path / 'resultados' / 'arvore' / nome).read_text(encoding='utf-8')
        assert (RESULTADOS / nome).read_text(encoding='utf-8') == gerado, nome
    for nome in NOMES:
        for extensao in ('png', 'pdf'):
            assert (FIGURAS / f'{nome}.{extensao}').exists(), nome
            assert (tmp_path / 'figuras' / 'arvore' / 'academico' / f'{nome}.{extensao}').exists()


def test_a_tabela_bate_celula_a_celula_com_as_medidas(medidas, resumo):
    def br(valor):
        return f'{valor:.3f}'.replace('.', ',')

    def milhar(valor):
        return f'{int(valor):,}'.replace(',', '.')

    colunas = ['recall_ataque', 'recall_benigno', 'precisao', 'f1_macro', 'acuracia']
    esperadas = []
    for objetivo in ('desempenho', 'generalizacao'):
        for d in DATASETS:
            m = medidas[objetivo].loc[d]
            assert m['vp'] + m['fn'] + m['vn'] + m['fp'] == m['registros']
            esperadas.append([d, m['cenario'], milhar(m['registros']), milhar(m['vp'] + m['fn']),
                              milhar(m['vn'] + m['fp'])] + [br(m[c]) for c in colunas])
        esperadas.append(['Média', '—', '—', '—', '—']
                         + [br(resumo['objetivos'][objetivo][c]) for c in colunas])

    markdown = (RESULTADOS / 'p05_tabela_academica.md').read_text(encoding='utf-8')
    do_markdown = [[c.strip() for c in linha.strip('|').split('|')]
                   for linha in markdown.splitlines()
                   if linha.startswith('| ') and not linha.startswith('| Dataset')]
    assert do_markdown == esperadas
    cabecalho = ['Dataset', 'Cenário', 'Registros', 'Ataques', 'Benignos', *NOMES_DAS_METRICAS,
                 'Acurácia']
    assert [[c.strip() for c in linha.strip('|').split('|')] for linha in markdown.splitlines()
            if linha.startswith('| Dataset')] == [cabecalho, cabecalho]

    latex = (RESULTADOS / 'p05_tabela_academica.tex').read_text(encoding='utf-8')
    do_latex = [[c.strip().replace('\\textbf{', '').replace('}', '').replace('---', '—')
                 for c in linha.strip().removesuffix('\\\\').split('&')]
                for linha in latex.splitlines()
                if linha.count('&') == 9 and 'Dataset &' not in linha]
    assert do_latex == esperadas
    do_cabecalho, = [linha for linha in latex.splitlines() if 'Dataset &' in linha]
    sem_quebra = do_cabecalho.replace('\\begin{tabular}[b]{@{}r@{}}', '').replace(
        '\\end{tabular}', '').replace(' de\\\\', ' de ').strip().removesuffix('\\\\')
    assert [c.strip() for c in sem_quebra.split('&')] == cabecalho
    for marca in ('\\toprule', '\\midrule', '\\bottomrule', 'Fonte: autoria própria.'):
        assert marca in latex


def test_legendas_citam_so_o_que_esta_no_resumo(resumo):
    legendas = (RESULTADOS / 'p05_legendas_academicas.md').read_text(encoding='utf-8')
    assert legendas.count('Fonte: autoria própria.') == 5
    for numero in range(1, 5):
        assert f'**Figura {numero} – ' in legendas
    por_cenario = {c['cenario']: c for c in resumo['cenarios']}
    assert f"{por_cenario['A']['registros_no_treino']:,}".replace(',', '.') in legendas
    assert f"{por_cenario['B']['registros_no_treino']:,}".replace(',', '.') in legendas
    assert legendas.count(f"os {resumo['atributos']} atributos") == 5
    assert legendas.count(' atributos') == 5
    assert legendas.count('recall de ataque, recall de benigno, precisão e F1-macro.') == 2
    assert f"random_state={resumo['seed']}" in legendas
    for chave, valor in resumo['parametros_do_modelo'].items():
        assert f'{chave}={valor}' in legendas
    for d, cenario in (('UNSW', 'B'), ('ToN', 'C'), ('CIC', 'D')):
        assert por_cenario[cenario]['fica_de_fora'] == d
        assert f'{d}, cenário {cenario}, treino com ' in legendas
    textos = legendas + (RESULTADOS / 'p05_tabela_academica.md').read_text(encoding='utf-8') + (
        RESULTADOS / 'p05_tabela_academica.tex').read_text(encoding='utf-8')
    # Termos do projeto: nada de acurácia balanceada, "não visto", "base" ou "rede".
    for proibido in ('balanceada', 'não visto', 'fora do treino', ' base ', ' bases ', ' rede'):
        assert proibido not in textos.lower().replace('linha de base', ''), proibido
