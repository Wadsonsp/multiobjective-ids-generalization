"""Padrão acadêmico de figuras e tabelas, para a dissertação.

Especificação pedida pelo Wadson em 08/12/2026. Este módulo tem um único bloco de estilo
(`ESTILO`), aplicado a todas as figuras daqui, e três peças que servem para qualquer passo e
qualquer classificador:

    figura_matrizes   matrizes de confusão por dataset, em painel único e uma por arquivo
    figura_barras     métricas por dataset e a média entre os datasets
    tabela_markdown   a tabela com os valores exatos, em Markdown
    tabela_latex      a mesma tabela, em LaTeX (pacote booktabs)

Nenhuma delas calcula métrica nem lê arquivo: recebem os valores prontos de quem chama. Assim o
número desenhado é sempre o número medido, e nunca um número digitado aqui.

O estilo vale só dentro destas funções (`plt.rc_context`). As figuras antigas dos passos, que
usam `ids/graficos.py`, não mudam.
"""
import functools
import string
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from ids.graficos import plt
from ids.texto import br, milhar

# --------------------------------------------------------------------------------------
# 1. Sistema visual: um bloco só, para todas as figuras
# --------------------------------------------------------------------------------------
CM = 1 / 2.54                      # um centímetro, em polegadas
LARGURA_DA_PAGINA = 16 * CM        # largura útil da página da dissertação
TEXTO = '#1A1A1A'                  # títulos de painel e rótulos dos eixos
TEXTO_SECUNDARIO = '#222222'       # ticks e legenda
BORDA = '#222222'                  # bordas das barras e molduras
GRADE = '#D9D9D9'
SEPARADOR = '#888888'
ESPESSURA = 0.6

TAMANHO_DO_TITULO = 10
TAMANHO_DOS_EIXOS = 9.5
TAMANHO_DOS_TICKS = 8.5
TAMANHO_DA_TAXA = 9                # dentro das matrizes: a porcentagem, em negrito
TAMANHO_DA_CONTAGEM = 7.5          # dentro das matrizes: a contagem, regular

ESTILO = {
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': TAMANHO_DOS_TICKS,
    'text.color': TEXTO,
    'axes.titlesize': TAMANHO_DO_TITULO,
    'axes.titleweight': 'bold',
    'axes.titlecolor': TEXTO,
    'axes.labelsize': TAMANHO_DOS_EIXOS,
    'axes.labelcolor': TEXTO,
    'axes.edgecolor': BORDA,
    'axes.linewidth': ESPESSURA,
    'axes.spines.top': True,
    'axes.spines.right': True,
    'xtick.labelsize': TAMANHO_DOS_TICKS,
    'ytick.labelsize': TAMANHO_DOS_TICKS,
    'xtick.color': TEXTO_SECUNDARIO,
    'ytick.color': TEXTO_SECUNDARIO,
    'xtick.major.width': ESPESSURA,
    'ytick.major.width': ESPESSURA,
    'legend.fontsize': TAMANHO_DOS_TICKS,
    'legend.labelcolor': TEXTO_SECUNDARIO,
    'legend.frameon': False,
    'patch.linewidth': ESPESSURA,
    'hatch.linewidth': 0.5,
    'grid.color': GRADE,
    'grid.linestyle': '--',
    'grid.linewidth': 0.5,
    # O conteúdo ocupa a figura inteira, para o arquivo gravado ter a largura pedida (16 cm) e
    # as letras saírem no tamanho nominal quando a figura entra na página nessa largura.
    'figure.constrained_layout.use': True,
    'figure.constrained_layout.w_pad': 0.02,
    'figure.constrained_layout.h_pad': 0.02,
    'savefig.pad_inches': 0.02,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,            # texto do PDF continua texto, editável e pesquisável
    'ps.fonttype': 42,
}

# Matriz de confusão: mapa sequencial, sempre de 0 a 100 %, para comparar um dataset com outro.
MAPA_DA_MATRIZ = 'Blues'
ROTULO_DA_BARRA_DE_CORES = 'Taxa por classe real (%)'
CLASSES = ('Ataque', 'Benigno')

# Gráfico de barras: tons do mesmo mapa 'Blues' e um único destaque, em vermelho, para a
# métrica-síntese. Por decisão do Wadson (08/12/2026), as barras saem lisas, sem hachura.
# A hachura fica disponível com `com_hachura=True`, para impressão em preto e branco, em que o
# azul escuro e o vermelho viram quase o mesmo cinza. `cor_da_hachura`: clara sobre fundo
# escuro, escura sobre claro.
BARRAS = {
    'recall_ataque': {'nome': 'Recall de ataque', 'cor': '#08519C', 'hachura': None,
                      'cor_da_hachura': BORDA},
    'recall_benigno': {'nome': 'Recall de benigno', 'cor': '#4292C6', 'hachura': '//',
                       'cor_da_hachura': 'white'},
    'precisao': {'nome': 'Precisão', 'cor': '#9ECAE1', 'hachura': '..',
                 'cor_da_hachura': BORDA},
    # A acurácia só entra com incluir_acuracia=True. A cor dela não veio na especificação:
    # é o tom mais claro do mesmo mapa, escolha deste módulo.
    'acuracia': {'nome': 'Acurácia', 'cor': '#DEEBF7', 'hachura': 'xx',
                 'cor_da_hachura': BORDA},
    'f1_macro': {'nome': 'F1-macro', 'cor': '#B2182B', 'hachura': '///',
                 'cor_da_hachura': 'white'},
}
METRICAS_DAS_BARRAS = ('recall_ataque', 'recall_benigno', 'precisao', 'f1_macro')
ROTULO_DA_MEDIA = 'Média'
# As mesmas cores, com nome, para as figuras dos outros passos.
AZUL_ESCURO, AZUL_MEDIO, AZUL_CLARO = '#08519C', '#4292C6', '#9ECAE1'
DESTAQUE = '#B2182B'               # o único vermelho: o que a figura quer que se veja primeiro
CINZA = '#BDBDBD'                  # o que fica de fundo
DISTANCIA_DA_MEDIA = 0.25          # espaço a mais antes do grupo da média
EXTENSOES = ('pdf', 'png')


def com_estilo(funcao):
    """Roda a função inteira, do desenho à gravação, dentro do bloco de estilo."""
    @functools.wraps(funcao)
    def embrulhada(*argumentos, **opcoes):
        with plt.rc_context(ESTILO):
            return funcao(*argumentos, **opcoes)
    return embrulhada


# --------------------------------------------------------------------------------------
# 2. Números no padrão brasileiro
# --------------------------------------------------------------------------------------
def decimal(valor, casas=3):
    """0.8531 -> '0,853'. Vírgula decimal."""
    return br(valor, casas)


def porcento(valor, casas=1):
    """95.78 -> '95,8%'. Recebe o valor já em porcentagem."""
    return br(valor, casas) + '%'


def contagem(valor):
    """263431 -> '263.431'. Ponto de milhar."""
    return milhar(valor)


def salvar(fig, pasta, nome):
    """Grava em PDF vetorial e em PNG com 300 dpi, com fundo branco e sem margem sobrando."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    for extensao in EXTENSOES:
        # Sem a data de criação, o PDF sai igual a cada execução e o git não o vê como mudado.
        extras = {'metadata': {'CreationDate': None}} if extensao == 'pdf' else {}
        fig.savefig(pasta / f'{nome}.{extensao}', dpi=300, bbox_inches='tight',
                    facecolor='white', **extras)
    plt.close(fig)
    return pasta / f'{nome}.png'


# --------------------------------------------------------------------------------------
# 3. Matrizes de confusão
# --------------------------------------------------------------------------------------
def contagens_da_matriz(medida):
    """Linhas: a classe real. Colunas: a classe prevista. Ataque vem primeiro nas duas."""
    return np.array([[medida['vp'], medida['fn']], [medida['fp'], medida['vn']]], dtype=float)


def taxas_por_classe_real(contagens):
    """Cada célula em porcentagem do total da sua linha, isto é, da classe real.

    É esta taxa que dá a cor da célula, e nunca a contagem: assim um dataset com um milhão de
    registros e outro com trinta mil ficam na mesma escala.
    """
    totais = contagens.sum(axis=1, keepdims=True)
    return 100 * np.divide(contagens, totais, out=np.zeros_like(contagens), where=totais > 0)


def _luminancia(cor):
    canais = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(cor)]
    return 0.2126 * canais[0] + 0.7152 * canais[1] + 0.0722 * canais[2]


def _contraste(uma, outra):
    clara, escura = sorted((_luminancia(uma), _luminancia(outra)), reverse=True)
    return (clara + 0.05) / (escura + 0.05)


def cor_do_texto(taxa, limiar=None):
    """Branco ou quase preto, o que for mais legível sobre a cor da célula.

    A especificação pedia branco a partir de 50 %. Nessa faixa o azul do mapa ainda é claro, e
    o branco sobre ele fica com contraste baixo (perto de 2,6 para 1 em 52 %). Por isso o
    padrão aqui é escolher pela razão de contraste (WCAG) contra a cor de fato desenhada; a
    troca acontece perto de 70 %. Para a regra fixa da especificação, passe `limiar=50`.
    """
    if limiar is not None:
        return 'white' if taxa >= limiar else TEXTO
    fundo = colormaps[MAPA_DA_MATRIZ](taxa / 100)[:3]
    return 'white' if _contraste('white', fundo) >= _contraste(TEXTO, fundo) else TEXTO


def _desenhar_matriz(ax, contagens, titulo, com_rotulo_y=True, limiar=None):
    taxas = taxas_por_classe_real(contagens)
    imagem = ax.imshow(taxas, cmap=MAPA_DA_MATRIZ, vmin=0, vmax=100, aspect='auto')
    for r in range(2):
        for c in range(2):
            cor = cor_do_texto(taxas[r, c], limiar)
            ax.text(c, r - .10, porcento(taxas[r, c]), ha='center', va='center', color=cor,
                    fontsize=TAMANHO_DA_TAXA, fontweight='bold')
            ax.text(c, r + .17, f'({contagem(contagens[r, c])})', ha='center', va='center',
                    color=cor, fontsize=TAMANHO_DA_CONTAGEM)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(CLASSES)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(CLASSES, rotation=90, va='center')
    ax.set_xlabel('Classe prevista')
    if com_rotulo_y:
        ax.set_ylabel('Classe real')
    ax.tick_params(length=0)
    ax.set_title(titulo)
    return imagem


def _barra_de_cores(fig, imagem, eixo):
    barra = fig.colorbar(imagem, cax=eixo, ticks=[0, 25, 50, 75, 100])
    barra.set_label(ROTULO_DA_BARRA_DE_CORES)
    barra.outline.set_linewidth(ESPESSURA)
    barra.outline.set_edgecolor(BORDA)
    barra.ax.tick_params(length=2, width=ESPESSURA)
    return barra


@com_estilo
def figura_matrizes(matrizes, pasta, nome_do_painel, nome_de_cada=None, limiar=None):
    """Matrizes de confusão por dataset: um painel único e um arquivo para cada dataset.

    `matrizes` é um dicionário dataset -> contagens (ver `contagens_da_matriz`), na ordem dos
    painéis. `nome_de_cada(dataset)` dá o nome do arquivo individual; sem ele, só o painel sai.
    Todas usam a mesma escala, de 0 a 100 %, e o mesmo mapa de cores.
    """
    datasets = list(matrizes)
    n = len(datasets)
    fig = plt.figure(figsize=(LARGURA_DA_PAGINA, 5.4 * CM))
    grade = fig.add_gridspec(1, n + 1, width_ratios=[1] * n + [.07])
    eixos = []
    for j, dataset in enumerate(datasets):
        ax = fig.add_subplot(grade[0, j], sharey=eixos[0] if eixos else None)
        imagem = _desenhar_matriz(ax, matrizes[dataset],
                                  f'({string.ascii_lowercase[j]}) {dataset}',
                                  com_rotulo_y=j == 0, limiar=limiar)
        if j:
            ax.tick_params(labelleft=False)
        eixos.append(ax)
    _barra_de_cores(fig, imagem, fig.add_subplot(grade[0, n]))
    arquivos = [salvar(fig, pasta, nome_do_painel)]

    for dataset in datasets if nome_de_cada else ():
        fig = plt.figure(figsize=(7.5 * CM, 6.0 * CM))
        grade = fig.add_gridspec(1, 2, width_ratios=[1, .07])
        imagem = _desenhar_matriz(fig.add_subplot(grade[0, 0]), matrizes[dataset], dataset,
                                  limiar=limiar)
        _barra_de_cores(fig, imagem, fig.add_subplot(grade[0, 1]))
        arquivos.append(salvar(fig, pasta, nome_de_cada(dataset)))
    return arquivos


# --------------------------------------------------------------------------------------
# 4. Gráfico de barras das métricas
# --------------------------------------------------------------------------------------
def metricas_das_barras(incluir_acuracia=False):
    """As métricas do gráfico, na ordem das barras. A acurácia entra antes do F1-macro."""
    if not incluir_acuracia:
        return list(METRICAS_DAS_BARRAS)
    return [*METRICAS_DAS_BARRAS[:-1], 'acuracia', METRICAS_DAS_BARRAS[-1]]


@com_estilo
def figura_barras(valores, media, pasta, nome, incluir_acuracia=False, com_hachura=False):
    """Um grupo de barras por dataset e, depois de uma linha pontilhada, o grupo da média.

    `valores` é um dicionário dataset -> {métrica: valor}; `media`, um dicionário
    {métrica: valor} com a média simples entre os datasets, calculada por quem chama.

    incluir_acuracia: por padrão a acurácia fica fora do gráfico e só na tabela. Em um dataset
    desbalanceado, como o CIC, ela é dominada pela classe mais frequente: responder sempre
    "benigno" já dá acurácia alta sem detectar nenhum ataque, e a barra alta passaria uma
    impressão de qualidade que os recalls e a precisão não confirmam. Passe True para mostrá-la.

    com_hachura: por padrão as barras são lisas, só com a cor e o contorno. Com True, cada
    métrica ganha também uma hachura, para a figura continuar legível em preto e branco.
    """
    metricas = metricas_das_barras(incluir_acuracia)
    datasets = list(valores)
    grupos = [(j, valores[d]) for j, d in enumerate(datasets)]
    posicao_da_media = len(datasets) + DISTANCIA_DA_MEDIA
    grupos.append((posicao_da_media, media))
    largura = .8 / len(metricas)

    fig, ax = plt.subplots(figsize=(LARGURA_DA_PAGINA, 6.8 * CM))
    for i, metrica in enumerate(metricas):
        barra = BARRAS[metrica]
        xs = [x + (i - (len(metricas) - 1) / 2) * largura for x, _ in grupos]
        alturas = [grupo[metrica] for _, grupo in grupos]
        if com_hachura:
            # Duas camadas: o preenchimento com a hachura na cor dela, e por cima o contorno.
            ax.bar(xs, alturas, largura * .9, color=barra['cor'], hatch=barra['hachura'],
                   edgecolor=barra['cor_da_hachura'], linewidth=0, zorder=2)
            ax.bar(xs, alturas, largura * .9, facecolor='none', edgecolor=BORDA,
                   linewidth=ESPESSURA, zorder=3)
        else:
            ax.bar(xs, alturas, largura * .9, color=barra['cor'], edgecolor=BORDA,
                   linewidth=ESPESSURA, zorder=2)
    ax.axvline(len(datasets) - .5 + DISTANCIA_DA_MEDIA / 2, color=SEPARADOR, linestyle=':',
               linewidth=.8, zorder=1)

    ax.set_xlim(-.6, posicao_da_media + .6)
    ax.set_xticks([x for x, _ in grupos])
    ax.set_xticklabels([*datasets, ROTULO_DA_MEDIA])
    ax.get_xticklabels()[-1].set_fontweight('bold')
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_yticklabels([decimal(v, 1) for v in np.linspace(0, 1, 6)])
    ax.set_ylabel('Valor da métrica')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)

    if com_hachura:
        entradas = [(Patch(facecolor=BARRAS[m]['cor'], hatch=BARRAS[m]['hachura'],
                           edgecolor=BARRAS[m]['cor_da_hachura'], linewidth=0),
                     Patch(facecolor='none', edgecolor=BORDA, linewidth=ESPESSURA))
                    for m in metricas]
    else:
        entradas = [Patch(facecolor=BARRAS[m]['cor'], edgecolor=BORDA, linewidth=ESPESSURA)
                    for m in metricas]
    ax.legend(entradas, [BARRAS[m]['nome'] for m in metricas], loc='center',
              bbox_to_anchor=(.5, 1.12), ncol=len(metricas), frameon=False,
              handlelength=1.8, handleheight=.9, columnspacing=1.6)
    return salvar(fig, pasta, nome)


# --------------------------------------------------------------------------------------
# 5. Tabela com os valores exatos
# --------------------------------------------------------------------------------------
# `blocos` é uma lista de dicionários, um por situação:
#   {'titulo': ..., 'linhas': [{'dataset', 'cenario', 'registros', 'ataques', 'benignos',
#                               <métricas>}, ...], 'media': {<métricas>}}
METRICAS_DA_TABELA = ('recall_ataque', 'recall_benigno', 'precisao', 'f1_macro', 'acuracia')
CABECALHO_DA_TABELA = ('Dataset', 'Cenário', 'Registros', 'Ataques', 'Benignos',
                       *(BARRAS[m]['nome'] for m in METRICAS_DA_TABELA))
SEM_VALOR = '—'


def _celulas(blocos):
    """As linhas da tabela já em texto, iguais para o Markdown e para o LaTeX."""
    for bloco in blocos:
        linhas = [[l['dataset'], l['cenario'], contagem(l['registros']), contagem(l['ataques']),
                   contagem(l['benignos'])] + [decimal(l[m]) for m in METRICAS_DA_TABELA]
                  for l in bloco['linhas']]
        linhas.append([ROTULO_DA_MEDIA, SEM_VALOR, SEM_VALOR, SEM_VALOR, SEM_VALOR]
                      + [decimal(bloco['media'][m]) for m in METRICAS_DA_TABELA])
        yield bloco['titulo'], linhas


def tabela_markdown(blocos):
    partes = []
    for titulo, linhas in _celulas(blocos):
        partes += [f'**{titulo}**', '',
                   '| ' + ' | '.join(CABECALHO_DA_TABELA) + ' |',
                   '|---|---|' + '---:|' * (len(CABECALHO_DA_TABELA) - 2)]
        partes += ['| ' + ' | '.join(linha) + ' |' for linha in linhas]
        partes.append('')
    return '\n'.join(partes)


def _latex(texto):
    """Protege os caracteres que o LaTeX trata como comando: 'a_b 5%' -> 'a\\_b 5\\%'."""
    for caractere in '&%$#_':
        texto = texto.replace(caractere, '\\' + caractere)
    # O sinal de menos tipográfico não existe nas fontes padrão do pdflatex.
    return texto.replace('−', '$-$')


def _cabecalho_em_duas_linhas(nome):
    """'Recall de ataque' -> duas linhas, para a tabela caber na largura da página."""
    if ' de ' not in nome:
        return nome
    antes, depois = nome.split(' de ', 1)
    return f'\\begin{{tabular}}[b]{{@{{}}r@{{}}}}{antes} de\\\\{depois}\\end{{tabular}}'


def tabela_latex(blocos, legenda, rotulo, fonte='autoria própria'):
    """Tabela no formato booktabs (\\usepackage{booktabs}), com a fonte sob ela.

    Para caber em 16 cm de largura de texto: letra \\footnotesize, cabeçalhos em duas linhas e
    colunas mais juntas. Conferido com pdflatex, classe article a 12 pt, nas fontes Computer
    Modern e Times. Com uma fonte mais larga, como a Arial, pode ser preciso \\resizebox.
    """
    colunas = len(CABECALHO_DA_TABELA)
    partes = ['% Gerada pelo script do passo. Não editar à mão: os números vêm dos resultados.',
              '% No preâmbulo: \\usepackage{booktabs}',
              '\\begin{table}[htb]', '  \\centering', f'  \\caption{{{_latex(legenda)}}}',
              f'  \\label{{{rotulo}}}', '  \\footnotesize', '  \\setlength{\\tabcolsep}{3pt}',
              '  \\begin{tabular}{ll' + 'r' * (colunas - 2) + '}', '    \\toprule',
              '    ' + ' & '.join(_cabecalho_em_duas_linhas(c) for c in CABECALHO_DA_TABELA)
              + ' \\\\']
    for titulo, linhas in _celulas(blocos):
        linhas = [[_latex(celula).replace(SEM_VALOR, '---') for celula in linha]
                  for linha in linhas]
        partes += ['    \\midrule',
                   f'    \\multicolumn{{{colunas}}}{{l}}{{\\textit{{{_latex(titulo)}}}}} \\\\']
        partes += ['    ' + ' & '.join(linha) + ' \\\\' for linha in linhas[:-1]]
        partes += ['    \\addlinespace',
                   '    ' + ' & '.join([f'\\textbf{{{linhas[-1][0]}}}'] + linhas[-1][1:]) + ' \\\\']
    partes += ['    \\bottomrule', '  \\end{tabular}', '', '  \\smallskip',
               f'  {{\\footnotesize Fonte: {fonte}.}}', '\\end{table}', '']
    return '\n'.join(partes)


def tabela_simples_markdown(cabecalho, linhas, alinhamento=None):
    """Uma tabela em Markdown. `alinhamento`: uma letra por coluna, 'l' ou 'r' (padrão: 'l')."""
    alinhamento = alinhamento or 'l' * len(cabecalho)
    return '\n'.join(['| ' + ' | '.join(cabecalho) + ' |',
                      '|' + '|'.join('---:' if lado == 'r' else '---' for lado in alinhamento)
                      + '|',
                      *('| ' + ' | '.join(str(c) for c in linha) + ' |' for linha in linhas)])


def tabela_simples_latex(cabecalho, linhas, legenda, rotulo, alinhamento=None,
                         fonte='autoria própria'):
    """A mesma tabela em LaTeX (booktabs). `alinhamento` é o do tabular, por exemplo 'rrrp{6cm}'.

    Os cabeçalhos com " de " saem em duas linhas, para a tabela caber na largura da página.
    """
    alinhamento = alinhamento or 'l' * len(cabecalho)
    partes = ['% Gerada pelo script do passo. Não editar à mão: os números vêm dos resultados.',
              '% No preâmbulo: \\usepackage{booktabs} e \\usepackage{array}',
              '\\begin{table}[htb]', '  \\centering', f'  \\caption{{{_latex(legenda)}}}',
              f'  \\label{{{rotulo}}}', '  \\footnotesize', '  \\setlength{\\tabcolsep}{3pt}',
              f'  \\begin{{tabular}}{{{alinhamento}}}', '    \\toprule',
              '    ' + ' & '.join(_cabecalho_em_duas_linhas(_latex(c)) for c in cabecalho)
              + ' \\\\', '    \\midrule']
    partes += ['    ' + ' & '.join(_latex(str(c)) for c in linha) + ' \\\\' for linha in linhas]
    partes += ['    \\bottomrule', '  \\end{tabular}', '', '  \\smallskip',
               f'  {{\\footnotesize Fonte: {fonte}.}}', '\\end{table}', '']
    return '\n'.join(partes)
