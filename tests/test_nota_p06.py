"""Passo 6: os números da nota têm fonte.

Enquanto o passo não roda, a nota só pode citar números da configuração e da linha de base
(Passo 5). Depois da execução, entram também os arquivos de resultado do próprio passo.
"""
import json
import re
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
NOTA = RAIZ / 'passos' / 'p06_nsga2_1a_passada' / 'NOTA.md'
RESULTADOS = RAIZ / 'passos' / 'p06_nsga2_1a_passada' / 'resultados' / 'arvore'
PASSO5 = RAIZ / 'passos' / 'p05_linha_de_base' / 'resultados' / 'arvore' / 'p05_resumo.json'
DECIMAL = re.compile(r'(?<![\d,.])\d+,\d{3,4}(?!\d)')
MILHAR = re.compile(r'(?<![\d,.])\d{1,3}(?:\.\d{3})+(?![\d,])')


def _numeros(valor):
    """Todos os números de uma estrutura lida de um JSON ou de um YAML."""
    if isinstance(valor, dict):
        for item in valor.values():
            yield from _numeros(item)
    elif isinstance(valor, (list, tuple)):
        for item in valor:
            yield from _numeros(item)
    elif isinstance(valor, (int, float)) and not isinstance(valor, bool):
        yield valor


def _fontes():
    config = yaml.safe_load((RAIZ / 'config.yaml').read_text(encoding='utf-8'))
    estruturas = [config, json.loads(PASSO5.read_text(encoding='utf-8'))]
    for arquivo in ('p06_resumo.json',):
        if (RESULTADOS / arquivo).exists():
            estruturas.append(json.loads((RESULTADOS / arquivo).read_text(encoding='utf-8')))
    numeros = [n for estrutura in estruturas for n in _numeros(estrutura)]
    # Valor derivado, com a conta: o máximo de seleções avaliadas é população x gerações.
    da_passada = config['nsga2_1a_passada']
    numeros.append(da_passada['populacao'] * da_passada['geracoes'])
    decimais = {f'{n:.{casas}f}'.replace('.', ',') for n in numeros for casas in (3, 4)}
    milhares = {f'{int(n):,}'.replace(',', '.') for n in numeros if float(n).is_integer()}
    return decimais, milhares


def test_todo_numero_da_nota_tem_fonte():
    texto = NOTA.read_text(encoding='utf-8')
    decimais, milhares = _fontes()
    citados = DECIMAL.findall(texto)
    assert citados, 'a nota deveria citar ao menos o erro da linha de base'
    assert [n for n in citados if n not in decimais] == []
    assert [n for n in MILHAR.findall(texto) if n not in milhares] == []


def test_a_nota_diz_a_configuracao_que_o_script_usa():
    texto = NOTA.read_text(encoding='utf-8')
    config = yaml.safe_load((RAIZ / 'config.yaml').read_text(encoding='utf-8'))
    da_passada = config['nsga2_1a_passada']
    assert f"| População | {da_passada['populacao']} soluções |" in texto
    assert f"| Gerações | {da_passada['geracoes']} |" in texto
    assert f"| Seed | {config['seed']} |" in texto
    passo5 = json.loads(PASSO5.read_text(encoding='utf-8'))
    assert f"dividido por {passo5['atributos']}" in texto
    # Vocabulário do projeto.
    for proibido in ('não visto', 'fora do treino', ' base ', ' rede', 'balanceada'):
        assert proibido not in texto.lower().replace('linha de base', ''), proibido
    # Enquanto não houver resultado, a nota não pode dar resultado.
    if not (RESULTADOS / 'p06_resumo.json').exists():
        assert 'Aguardando a execução na máquina virtual.' in texto
        assert 'ainda não executado' in texto
