"""Padrão visual das figuras: as mesmas cores para as mesmas coisas, em todos os passos."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# Paleta de Okabe e Ito, legível para quem tem daltonismo.
BENIGNO = '#0072B2'   # azul
ATAQUE = '#E69F00'    # laranja
CORES_DOS_DATASETS = {'UNSW': '#009E73', 'ToN': '#CC79A7', 'CIC': '#D55E00'}
CINZA = '#8C8C8C'
GRADE = '#DDDDDD'

plt.rcParams.update({
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 9.5,
    'axes.titleweight': 'bold',
    'figure.titlesize': 11,
    'figure.titleweight': 'bold',
})


def grade(ax, eixo='y'):
    ax.grid(axis=eixo, color=GRADE, lw=.6)
    ax.set_axisbelow(True)


def salvar(fig, pasta, nome):
    """Grava a figura em PNG (para ver) e em PDF (para a dissertação)."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    for extensao in ('png', 'pdf'):
        fig.savefig(pasta / f'{nome}.{extensao}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return pasta / f'{nome}.png'
