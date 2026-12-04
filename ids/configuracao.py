"""Leitura do config.yaml e caminhos do projeto."""
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent


def carregar(caminho=None):
    """Lê a configuração. Sem argumento, usa o config.yaml da raiz do projeto.

    A pasta dos datasets é resolvida a partir da pasta onde o arquivo de configuração está,
    para o projeto funcionar de qualquer diretório.
    """
    caminho = Path(caminho) if caminho else RAIZ / 'config.yaml'
    config = yaml.safe_load(caminho.read_text(encoding='utf-8'))
    pasta = Path(config['datasets']['pasta'])
    config['datasets']['pasta'] = str(pasta if pasta.is_absolute() else caminho.parent / pasta)
    return config
