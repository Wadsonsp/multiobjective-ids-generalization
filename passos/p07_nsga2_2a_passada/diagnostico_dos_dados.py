"""Passo 7, preparação: diagnóstico dos dados que os classificadores recebem.

Não treina nenhum modelo e não lê o conjunto de teste. Lê o treino balanceado (Passo 4) e a
validação de cada dataset (Passo 3), e responde a duas perguntas:

  1. Quantos registros DISTINTOS há quando só alguns atributos são olhados?
     Registros idênticos nos atributos da seleção recebem a mesma classificação. Se a
     validação tiver poucos registros distintos, calcular os erros classificando cada registro
     distinto uma vez dá o mesmo resultado em menos tempo. O script conta os distintos em
     todas as seleções de 1 atributo, na seleção da linha de base, em seleções sorteadas de 2
     e de 3 atributos e em algumas seleções maiores, e mede quanto tempo leva achar os
     distintos.

  2. Que atributos têm valores enormes, e o que sobra deles depois da padronização?
     Os dados chegam aos classificadores em precisão simples. Um valor acima de cerca de
     1,8e19 tem o quadrado fora dessa precisão. E poucos valores extremos fazem a padronização
     espremer todos os outros valores do atributo em uma faixa mínima. Para cada atributo, o
     script dá o maior valor, o percentil 99,9, quantos valores passam do limite e quantos
     valores distintos existem antes e depois da padronização.

Como rodar, na máquina virtual, com nenhuma medida de tempo ou busca rodando:
    python passos/p07_nsga2_2a_passada/diagnostico_dos_dados.py
"""
import argparse
import importlib.util
import sys
import time
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import configuracao, dados, selecao  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.cenarios import amostra_do_custo, ler  # noqa: E402
from ids.texto import br, milhar  # noqa: E402

PASTA = Path(__file__).resolve().parent
PASSO6 = RAIZ / 'passos' / 'p06_nsga2_1a_passada'

# Seleções sorteadas em cada quantidade. Com 1 atributo são medidas todas.
SORTEADAS = {2: 30, 3: 30, 5: 2, 10: 2, 16: 2, 20: 2}
# Acima disto, o quadrado do valor não cabe na precisão simples.
LIMITE_DO_QUADRADO = float(np.sqrt(float(np.finfo(np.float32).max)))
SELECAO_DA_BASE = 'atributos da linha de base'


def carregar_o_passo6():
    """O script da 1ª passada, de onde vêm os nomes das pastas e os padrões do custo."""
    spec = importlib.util.spec_from_file_location('p06_executar', PASSO6 / 'executar.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def contar_distintos(X):
    """Quantas linhas diferentes há em X (matriz de registros por atributos).

    Ordena as linhas e conta as trocas de uma linha para a seguinte. Duas linhas são a mesma
    quando todos os atributos têm o mesmo valor.
    """
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None]
    if len(X) == 0:
        return 0
    ordenado = X[np.lexsort(X.T[::-1])]
    return 1 + int(np.any(ordenado[1:] != ordenado[:-1], axis=1).sum())


def selecoes_do_diagnostico(total, linha_de_base, seed, sorteadas=None):
    """As seleções em que os registros distintos são contados: pares (rótulo, máscara).

    Todas as de 1 atributo, a da linha de base, as sorteadas de cada quantidade (com a seed do
    projeto, então sempre as mesmas) e a seleção com todos os atributos.
    """
    sorteadas = SORTEADAS if sorteadas is None else sorteadas
    pares = []
    for indice in range(total):
        mascara = np.zeros(total, dtype=bool)
        mascara[indice] = True
        pares.append((f'1 atributo, número {indice + 1}', mascara))
    linha_de_base = np.asarray(linha_de_base, dtype=bool)
    vistas = {tuple(linha_de_base)}
    if linha_de_base.sum() > 1:
        pares.append((SELECAO_DA_BASE, linha_de_base))
    for quantos, quantas in sorted(sorteadas.items()):
        if not 1 < quantos < total:
            continue
        sorteio = np.random.default_rng([seed, 71, quantos])
        feitas = 0
        while feitas < min(quantas, comb(total, quantos) - (quantos == linha_de_base.sum())):
            mascara = np.zeros(total, dtype=bool)
            mascara[sorteio.choice(total, size=quantos, replace=False)] = True
            if tuple(mascara) not in vistas:
                vistas.add(tuple(mascara))
                feitas += 1
                pares.append((f'{quantos} atributos, sorteada {feitas}', mascara))
    if total > 1 and tuple(np.ones(total, dtype=bool)) not in vistas:
        pares.append((f'todos os {total} atributos', np.ones(total, dtype=bool)))
    return pares


def distintos_da_selecao(rotulo, mascara, conjuntos, nomes):
    """Uma linha por conjunto de dados: registros, registros distintos e o tempo da contagem."""
    linhas = []
    for conjunto, X in conjuntos.items():
        antes = time.perf_counter()
        distintos = contar_distintos(X[:, mascara])
        linhas.append({
            'selecao': rotulo, 'atributos': int(mascara.sum()), 'conjunto': conjunto,
            'registros': len(X), 'distintos': distintos,
            'parte_distinta': distintos / len(X),
            'segundos_da_contagem': round(time.perf_counter() - antes, 3),
            'nomes': ' '.join(n for n, m in zip(nomes, mascara) if m),
            'mascara': selecao.texto_da_mascara(mascara)})
    return linhas


def resumo_por_quantidade(linhas, conjuntos_da_validacao):
    """Em cada quantidade de atributos: que parte da validação é de registros distintos.

    A parte é a soma dos distintos de cada dataset dividida pela soma dos registros, porque
    cada dataset é classificado em separado.
    """
    saida = {}
    for quantos in sorted({l['atributos'] for l in linhas}):
        partes, segundos = [], []
        for rotulo in dict.fromkeys(l['selecao'] for l in linhas if l['atributos'] == quantos):
            dela = [l for l in linhas if l['selecao'] == rotulo
                    and l['conjunto'] in conjuntos_da_validacao]
            partes.append(sum(l['distintos'] for l in dela) / sum(l['registros'] for l in dela))
            segundos.append(sum(l['segundos_da_contagem'] for l in dela))
        saida[str(quantos)] = {
            'selecoes': len(partes), 'menor_parte_distinta': float(min(partes)),
            'parte_distinta_mediana': float(np.median(partes)),
            'maior_parte_distinta': float(max(partes)),
            'segundos_da_contagem_mediana': float(np.median(segundos))}
    return saida


def diagnostico_do_atributo(nome, numero, do_treino, da_validacao):
    """Os valores de um atributo, antes e depois da padronização ajustada com o treino."""
    escala = StandardScaler().fit(do_treino[:, None])
    treino_padronizado = escala.transform(do_treino[:, None])[:, 0]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        validacao_padronizada = escala.transform(da_validacao[:, None])[:, 0]
    distintos_no_treino = contar_distintos(do_treino)
    distintos_depois = contar_distintos(treino_padronizado)
    todos = np.concatenate([do_treino, da_validacao]).astype(np.float64)
    return {
        'numero': numero, 'atributo': nome,
        'minimo': float(todos.min()), 'maximo': float(todos.max()),
        'percentil_99_9_no_treino': float(np.percentile(do_treino.astype(np.float64), 99.9)),
        'maximo_no_treino': float(do_treino.max()),
        'maximo_na_validacao': float(da_validacao.max()),
        'acima_do_limite_no_treino': int((np.abs(do_treino) > LIMITE_DO_QUADRADO).sum()),
        'acima_do_limite_na_validacao': int((np.abs(da_validacao) > LIMITE_DO_QUADRADO).sum()),
        'distintos_no_treino': distintos_no_treino,
        'distintos_no_treino_depois_da_padronizacao': distintos_depois,
        'parte_que_sobra_depois_da_padronizacao': distintos_depois / distintos_no_treino,
        'maior_valor_padronizado_no_treino': float(np.abs(treino_padronizado).max()),
        'nao_finitos_na_validacao_depois_da_padronizacao':
            int((~np.isfinite(validacao_padronizada)).sum()),
    }


def executar(caminho_config=None, pasta=PASTA, pasta_do_passo6=PASSO6, sorteadas=None):
    inicio = time.perf_counter()
    passo6 = carregar_o_passo6()
    config = configuracao.carregar(caminho_config)
    seed = config['seed']
    parametros_do_custo = {**passo6.CUSTO_PADRAO, **config.get('custo', {})}
    atributos, _ = dados.descrever_colunas(config)
    pasta_dos_dados = Path(config['dados']['pasta'])
    datasets = list(config['datasets']['arquivos'])
    total = len(atributos)

    modelo_da_1a = config.get('nsga2_1a_passada', {}).get('modelo', passo6.MODELO_PADRAO)
    resumo_da_1a = ler_json(Path(pasta_do_passo6) / 'resultados' / modelo_da_1a
                            / 'p06_resumo.json')
    if resumo_da_1a['nomes_dos_atributos'] != list(atributos) or resumo_da_1a['seed'] != seed:
        raise SystemExit('Os atributos ou a seed não são os da 1ª passada gravada. Nada foi '
                         'medido.')
    linha_de_base = selecao.mascara_do_texto(resumo_da_1a['escolhida']['mascara'])

    print('Lendo o treino balanceado e as validações...', flush=True)
    X_treino, _ = ler(pasta_dos_dados / passo6.TREINO / 'treino.parquet', atributos)
    validacoes = {}
    for apelido in datasets:
        X_val, resto = ler(pasta_dos_dados / passo6.DIVISAO / apelido / 'validacao.parquet',
                           atributos, extras=('ataque', 'tipo'))
        validacoes[apelido] = (X_val, resto['ataque'].astype(bool), resto['tipo'])
    amostra = amostra_do_custo(validacoes, parametros_do_custo['registros'], seed)
    conjuntos_da_validacao = [f'validação de {apelido}' for apelido in datasets]
    conjuntos = {'treino balanceado': X_treino,
                 **{nome: validacoes[apelido][0]
                    for nome, apelido in zip(conjuntos_da_validacao, datasets)},
                 'amostra da medida de inferência': amostra}

    # ---- 1. Registros distintos por seleção
    selecoes = selecoes_do_diagnostico(total, linha_de_base, seed, sorteadas)
    print(f'Contando os registros distintos em {len(selecoes)} seleções...', flush=True)
    linhas = []
    for rotulo, mascara in selecoes:
        linhas.extend(distintos_da_selecao(rotulo, mascara, conjuntos, atributos))
    por_quantidade = resumo_por_quantidade(linhas, conjuntos_da_validacao)

    # ---- 2. Valores extremos por atributo
    print('Medindo os valores extremos de cada atributo...', flush=True)
    toda_a_validacao = np.concatenate([validacoes[a][0] for a in datasets])
    dos_atributos = [diagnostico_do_atributo(nome, i + 1, X_treino[:, i], toda_a_validacao[:, i])
                     for i, nome in enumerate(atributos)]

    da_base = [l for l in linhas if l['selecao'] == SELECAO_DA_BASE
               and l['conjunto'] in conjuntos_da_validacao]
    resumo = {
        'passo': 'NSGA-II, 2ª passada: diagnóstico dos dados',
        'feito_em': datetime.now().isoformat(timespec='seconds'),
        'seed': seed, 'atributos': total,
        'registros': {nome: len(X) for nome, X in conjuntos.items()},
        'registros_da_validacao': int(sum(len(validacoes[a][0]) for a in datasets)),
        'selecoes_contadas': len(selecoes),
        'distintos_por_quantidade_de_atributos': por_quantidade,
        'linha_de_base': None if not da_base else {
            'nomes': da_base[0]['nomes'],
            'registros_da_validacao': sum(l['registros'] for l in da_base),
            'distintos_na_validacao': sum(l['distintos'] for l in da_base)},
        'limite_do_quadrado_em_precisao_simples': LIMITE_DO_QUADRADO,
        'atributos_com_valor_acima_do_limite': [
            a['atributo'] for a in dos_atributos
            if a['acima_do_limite_no_treino'] or a['acima_do_limite_na_validacao']],
        'atributos_com_nao_finitos_depois_da_padronizacao': [
            a['atributo'] for a in dos_atributos
            if a['nao_finitos_na_validacao_depois_da_padronizacao']],
        'segundos': round(time.perf_counter() - inicio, 1),
    }
    resultados = Path(pasta) / 'resultados'
    salvar_csv(resultados / 'p07_diagnostico_selecoes.csv', linhas)
    salvar_csv(resultados / 'p07_diagnostico_atributos.csv', dos_atributos)
    salvar_json(resultados / 'p07_diagnostico_resumo.json', resumo)
    mostrar(resumo, dos_atributos)
    print(f"\nResultados em {resultados}")
    return resumo, linhas, dos_atributos


def mostrar(resumo, dos_atributos):
    print('\n1. Registros distintos na validação '
          f"({milhar(resumo['registros_da_validacao'])} registros), por quantidade de atributos")
    for quantos, d in resumo['distintos_por_quantidade_de_atributos'].items():
        print(f"  {quantos} atributo{'' if quantos == '1' else 's'} ({d['selecoes']} "
              f"seleç{'ão' if d['selecoes'] == 1 else 'ões'}): de "
              f"{br(100 * d['menor_parte_distinta'], 2)} % a "
              f"{br(100 * d['maior_parte_distinta'], 2)} % dos registros são distintos "
              f"(mediana {br(100 * d['parte_distinta_mediana'], 2)} %); a contagem leva "
              f"{br(d['segundos_da_contagem_mediana'], 2)} s")
    base = resumo['linha_de_base']
    if base:
        print(f"  Linha de base ({base['nomes']}): {milhar(base['distintos_na_validacao'])} "
              f"registros distintos em {milhar(base['registros_da_validacao'])}")

    print('\n2. Valores extremos, por atributo (os 10 de maior valor)')
    for a in sorted(dos_atributos, key=lambda a: -a['maximo'])[:10]:
        print(f"  {a['atributo']}: maior valor {a['maximo']:.3g}; percentil 99,9 no treino "
              f"{a['percentil_99_9_no_treino']:.3g}; valores distintos no treino "
              f"{milhar(a['distintos_no_treino'])}, depois da padronização "
              f"{milhar(a['distintos_no_treino_depois_da_padronizacao'])}; maior valor "
              f"padronizado {br(a['maior_valor_padronizado_no_treino'], 1)}")
    acima = resumo['atributos_com_valor_acima_do_limite']
    print(f"  Atributos com valor acima de {resumo['limite_do_quadrado_em_precisao_simples']:.3g}"
          f" (o quadrado não cabe na precisão simples): "
          f"{', '.join(acima) if acima else 'nenhum'}")
    nao_finitos = resumo['atributos_com_nao_finitos_depois_da_padronizacao']
    print('  Atributos que ficam com valor infinito na validação depois da padronização: '
          f"{', '.join(nao_finitos) if nao_finitos else 'nenhum'}")
    print(f"\nTempo total: {br(resumo['segundos'], 1)} s")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    argumentos.add_argument('--config', default=None, help='caminho do config.yaml')
    opcoes = argumentos.parse_args()
    executar(opcoes.config)


if __name__ == '__main__':
    main()
