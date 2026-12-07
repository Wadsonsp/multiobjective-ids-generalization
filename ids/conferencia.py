"""Conferência de uma nota contra os arquivos de resultado.

Regra do projeto: número de resultado não é digitado. As tabelas da nota são escritas pelo
script do passo, e um teste confere que todo número citado no texto existe nos arquivos de
resultado, ou está em uma lista declarada de valores derivados, cada um com a sua conta.

Este módulo tem as três peças que o teste usa:
  - achar os números de um texto (decimais como 0,928 e inteiros como 155.928);
  - juntar os números de arquivos JSON e CSV, já no formato em que aparecem no texto;
  - trocar, em uma nota, o bloco de tabelas que fica entre dois marcadores.
"""
import json
import re
from pathlib import Path

import pandas as pd

from ids.texto import br, milhar

# 0,928 ou 0,4569: vírgula e três ou quatro casas. Não pega datas, versões nem percentuais.
DECIMAL = re.compile(r'(?<![\d.,])\d+,\d{3,4}(?![\d,])')
# 155.928 ou 1.327.236: grupos de três dígitos separados por ponto.
MILHAR = re.compile(r'(?<![\d.,])\d{1,3}(?:\.\d{3})+(?![\d.,])')


def decimais_do_texto(texto):
    return set(DECIMAL.findall(texto))


def milhares_do_texto(texto):
    return set(MILHAR.findall(texto))


def _valores(objeto):
    if isinstance(objeto, dict):
        for valor in objeto.values():
            yield from _valores(valor)
    elif isinstance(objeto, (list, tuple)):
        for valor in objeto:
            yield from _valores(valor)
    elif isinstance(objeto, bool):
        return
    elif isinstance(objeto, (int, float)):
        yield objeto


def valores_dos_arquivos(caminhos):
    """Todos os números dos arquivos JSON e CSV dados, sem formatação."""
    valores = []
    for caminho in map(Path, caminhos):
        if caminho.suffix == '.json':
            valores.extend(_valores(json.loads(caminho.read_text(encoding='utf-8'))))
        elif caminho.suffix == '.csv':
            tabela = pd.read_csv(caminho, float_precision='round_trip')
            for coluna in tabela.select_dtypes('number'):
                valores.extend(tabela[coluna].dropna().tolist())
        else:
            raise ValueError(f'não sei ler {caminho}')
    return valores


def formas_decimais(valores):
    """Cada número nas formas em que pode aparecer no texto: três e quatro casas, sem sinal."""
    formas = set()
    for valor in valores:
        for casas in (3, 4):
            formas.add(br(abs(float(valor)), casas))
    return formas


def formas_de_milhar(valores):
    return {milhar(valor) for valor in valores
            if float(valor).is_integer() and abs(valor) >= 1000}


def trocar_bloco(texto, nome, conteudo):
    """Troca o que está entre <!-- nome:inicio --> e <!-- nome:fim --> pelo conteúdo dado."""
    inicio, fim = f'<!-- {nome}:inicio -->', f'<!-- {nome}:fim -->'
    if texto.count(inicio) != 1 or texto.count(fim) != 1:
        raise ValueError(f'a nota precisa ter uma vez cada marcador de "{nome}"')
    antes, resto = texto.split(inicio)
    _, depois = resto.split(fim)
    return f'{antes}{inicio}\n{conteudo.strip()}\n{fim}{depois}'
