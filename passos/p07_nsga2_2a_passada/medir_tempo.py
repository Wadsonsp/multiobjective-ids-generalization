"""Passo 7, preparação: mede o tempo de treino e o de inferência da árvore e da MLP.

A 2ª passada do NSGA-II vai rodar uma vez com a árvore de decisão e uma vez com a MLP, e o
custo vai juntar o tempo de treino e o tempo de inferência. Antes de escrever a busca, este
script responde a três perguntas, na máquina em que a busca vai rodar:

  1. Quanto tempo leva treinar e medir uma seleção de 3 atributos com cada classificador?
     Isso diz quanto dura uma busca inteira.
  2. Quanto o tempo de treino varia quando o mesmo modelo é treinado de novo? O tempo de
     treino vai entrar no custo, e uma medida que varia muito atrapalha a busca.
  3. O erro da linha de base (a árvore com os 3 atributos do Passo 6) se repete aqui?

Ele não é a 2ª passada: mede poucas seleções, não faz busca e não escolhe nada. O conjunto de
teste não é lido.

Como rodar, na máquina virtual:
    python passos/p07_nsga2_2a_passada/medir_tempo.py

Arquivos gravados em passos/p07_nsga2_2a_passada/resultados/:
    p07_tempo.csv           uma linha por medida
    p07_tempo_resumo.json   os números por classificador e a estimativa da duração da busca
"""
import argparse
import importlib.util
import os
import platform
import sys
import time
from pathlib import Path

from math import comb

import numpy as np
import sklearn

PASTA = Path(__file__).resolve().parent
RAIZ = PASTA.parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import configuracao, dados, modelos, selecao  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.cenarios import amostra_do_custo, ler  # noqa: E402
from ids.texto import br, milhar  # noqa: E402

PASSO6 = PASTA.parent / 'p06_nsga2_1a_passada'
CLASSIFICADORES = ('arvore', 'mlp')
REPETICOES = 3            # quantas vezes cada seleção é treinada e medida de novo
OUTRAS_SELECOES = 9       # seleções sorteadas, além da linha de base, com a mesma quantidade
AVALIACOES_DA_BUSCA = 2400   # população de 24 e 100 gerações (decisão 10): é o teto, porque
                             # a busca não mede duas vezes a mesma seleção
ATRIBUTOS_DA_BASE = 'atributos da linha de base'   # a linha de base é a árvore com eles


def carregar_o_passo6():
    """O script da 1ª passada, para usar as mesmas pastas e a mesma medida do custo."""
    spec = importlib.util.spec_from_file_location('p06_executar', PASSO6 / 'executar.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def selecoes_medidas(linha_de_base, total, outras, seed):
    """A linha de base e mais `outras` seleções sorteadas com a mesma quantidade de atributos.

    As sorteadas servem para ver se o tempo muda muito de uma seleção para outra. O sorteio
    usa a seed do projeto, então é sempre o mesmo.
    """
    quantos = int(np.sum(linha_de_base))
    if 1 + outras > comb(total, quantos):
        raise ValueError(f'Não há {1 + outras} seleções diferentes de {quantos} atributos em '
                         f'{total}.')
    sorteio = np.random.default_rng(seed)
    mascaras, vistas = [np.asarray(linha_de_base, dtype=bool)], {tuple(linha_de_base)}
    while len(mascaras) < 1 + outras:
        mascara = np.zeros(total, dtype=bool)
        mascara[sorteio.choice(total, size=quantos, replace=False)] = True
        if tuple(mascara) not in vistas:
            vistas.add(tuple(mascara))
            mascaras.append(mascara)
    return mascaras


def variacao(valores):
    """(maior − menor) dividido pela mediana: quanto a medida muda de uma repetição para outra.

    Devolve None quando a mediana é zero (tempo pequeno demais para o relógio).
    """
    valores = np.asarray(valores, dtype=float)
    mediana = float(np.median(valores))
    return float((valores.max() - valores.min()) / mediana) if mediana > 0 else None


def razao(parte, todo):
    """parte ÷ todo, ou None quando o divisor é zero."""
    return float(parte / todo) if todo > 0 else None


def maior(valores):
    """O maior valor, sem contar os None; None se não sobrar nenhum."""
    valores = [v for v in valores if v is not None]
    return max(valores) if valores else None


def executar(caminho_config=None, pasta=PASTA, pasta_do_passo6=PASSO6, repeticoes=REPETICOES,
             outras=OUTRAS_SELECOES):
    inicio = time.perf_counter()
    passo6 = carregar_o_passo6()
    config = configuracao.carregar(caminho_config)
    seed = config['seed']
    parametros_do_custo = {**passo6.CUSTO_PADRAO, **config.get('custo', {})}
    atributos, _ = dados.descrever_colunas(config)
    pasta_dos_dados = Path(config['dados']['pasta'])
    datasets = list(config['datasets']['arquivos'])
    total = len(atributos)

    # A linha de base é a solução escolhida na 1ª passada, com a árvore.
    modelo_da_1a = config.get('nsga2_1a_passada', {}).get('modelo', passo6.MODELO_PADRAO)
    resumo_da_1a = ler_json(Path(pasta_do_passo6) / 'resultados' / modelo_da_1a
                            / 'p06_resumo.json')
    if resumo_da_1a['nomes_dos_atributos'] != list(atributos) or resumo_da_1a['seed'] != seed:
        raise SystemExit('Os atributos ou a seed não são os da 1ª passada gravada. Nada foi '
                         'medido.')
    escolhida = resumo_da_1a['escolhida']
    linha_de_base = selecao.mascara_do_texto(escolhida['mascara'])
    mascaras = selecoes_medidas(linha_de_base, total, outras, seed)

    print('Lendo o treino balanceado e as validações...', flush=True)
    X, resto = ler(pasta_dos_dados / passo6.TREINO / 'treino.parquet', atributos,
                   extras=('ataque', 'tipo', 'dataset'))
    treino = (X, resto['ataque'].astype(bool), resto['tipo'], resto['dataset'])
    validacoes = {}
    for apelido in datasets:
        X_val, resto = ler(pasta_dos_dados / passo6.DIVISAO / apelido / 'validacao.parquet',
                           atributos, extras=('ataque', 'tipo'))
        validacoes[apelido] = (X_val, resto['ataque'].astype(bool), resto['tipo'])
    amostra = amostra_do_custo(validacoes, parametros_do_custo['registros'], seed)
    do_tempo = {k: parametros_do_custo[k] for k in ('lote', 'aquecimentos', 'repeticoes')}

    medidas = []
    for nome in CLASSIFICADORES:
        avaliador = selecao.Avaliador(nome, seed, treino, validacoes, amostra, do_tempo)
        for numero, mascara in enumerate(mascaras):
            rotulo = ATRIBUTOS_DA_BASE if numero == 0 else f'sorteada {numero}'
            for repeticao in range(1, repeticoes + 1):
                antes = time.perf_counter()
                desempenho = avaliador.desempenho(mascara)
                do_desempenho = time.perf_counter() - antes
                linha = {
                    'classificador': nome, 'selecao': rotulo, 'repeticao': repeticao,
                    'atributos': int(mascara.sum()), 'erro': desempenho['erro'],
                    'segundos_de_treino': desempenho['segundos_de_treino'],
                    'inferencia_mediana_us': desempenho['inferencia_mediana_us'],
                    'segundos_do_desempenho': round(do_desempenho, 3),
                    'segundos_da_generalizacao': None, 'erro_nao_conhecido': None,
                    **{c: desempenho[c] for c in ('folhas', 'epocas', 'melhor_epoca',
                                                  'pesos_da_mlp') if c in desempenho},
                    'nomes': ' '.join(a for a, m in zip(atributos, mascara) if m)}
                # A generalização (três modelos, um por dataset deixado de fora) é medida uma
                # vez por seleção: aqui ela só interessa pelo tempo que toma.
                if repeticao == 1:
                    antes = time.perf_counter()
                    generalizacao = avaliador.generalizacao(mascara)
                    linha['segundos_da_generalizacao'] = round(time.perf_counter() - antes, 3)
                    linha['erro_nao_conhecido'] = generalizacao['erro_nao_conhecido']
                medidas.append(linha)
                print(f"  {modelos.MODELOS[nome]['titulo']}, {rotulo}, repetição {repeticao}: "
                      f"treino {br(linha['segundos_de_treino'])} s, inferência "
                      f"{br(linha['inferencia_mediana_us'])} µs por registro", flush=True)

    resumo = resumir(medidas, escolhida, repeticoes, len(mascaras), seed, total)
    resumo['segundos'] = round(time.perf_counter() - inicio, 1)
    resultados = Path(pasta) / 'resultados'
    colunas = list(dict.fromkeys(c for linha in medidas for c in linha))
    salvar_csv(resultados / 'p07_tempo.csv', medidas, colunas)
    salvar_json(resultados / 'p07_tempo_resumo.json', resumo)
    mostrar(resumo)
    print(f"\nResultados em {resultados}\nTempo total: {br(resumo['segundos'] / 60, 1)} min")
    return resumo, medidas


def resumir(medidas, escolhida, repeticoes, selecoes, seed, total):
    """Os números por classificador, a conferência da linha de base e a duração estimada."""
    por_classificador = {}
    for nome in CLASSIFICADORES:
        dele = [m for m in medidas if m['classificador'] == nome]
        da_base = [m for m in dele if m['selecao'] == ATRIBUTOS_DA_BASE]
        completas = [m['segundos_do_desempenho'] + m['segundos_da_generalizacao']
                     for m in dele if m['segundos_da_generalizacao'] is not None]
        # A variação é medida dentro de cada seleção (o mesmo modelo, treinado de novo); fica a
        # maior entre as seleções.
        por_selecao = {}
        for m in dele:
            por_selecao.setdefault(m['selecao'], []).append(m)
        por_classificador[nome] = {
            'titulo': modelos.MODELOS[nome]['titulo'],
            'treino_mediano_s': float(np.median([m['segundos_de_treino'] for m in dele])),
            'treino_minimo_s': min(m['segundos_de_treino'] for m in dele),
            'treino_maximo_s': max(m['segundos_de_treino'] for m in dele),
            'inferencia_mediana_us': float(np.median([m['inferencia_mediana_us']
                                                      for m in dele])),
            'maior_variacao_do_treino_entre_repeticoes': maior(
                variacao([m['segundos_de_treino'] for m in grupo])
                for grupo in por_selecao.values()) if repeticoes > 1 else None,
            'maior_variacao_da_inferencia_entre_repeticoes': maior(
                variacao([m['inferencia_mediana_us'] for m in grupo])
                for grupo in por_selecao.values()) if repeticoes > 1 else None,
            # Entre as seleções: a mediana de cada uma, da menor à maior. É o quanto o tempo
            # muda com a seleção, para comparar com o quanto muda de uma repetição para outra.
            'treino_por_selecao_s': _faixa(por_selecao, 'segundos_de_treino'),
            'inferencia_por_selecao_us': _faixa(por_selecao, 'inferencia_mediana_us'),
            'epocas': sorted({m['epocas'] for m in dele if 'epocas' in m}) or None,
            'o_erro_se_repete_entre_repeticoes': all(
                len({m['erro'] for m in grupo}) == 1 for grupo in por_selecao.values()),
            'erro_da_linha_de_base': da_base[0]['erro'],
            'treino_da_linha_de_base_s': float(np.median([m['segundos_de_treino']
                                                          for m in da_base])),
            'inferencia_da_linha_de_base_us': float(np.median([m['inferencia_mediana_us']
                                                               for m in da_base])),
            'segundos_por_selecao_completa': float(np.mean(completas)),
            'segundos_por_selecao_completa_minimo': float(min(completas)),
            'segundos_por_selecao_completa_maximo': float(max(completas)),
            'horas_estimadas_da_busca': float(np.mean(completas)) * AVALIACOES_DA_BUSCA / 3600,
        }
    arvore, mlp = (por_classificador[nome] for nome in CLASSIFICADORES)
    return {
        'passo': 'NSGA-II, 2ª passada: medida do tempo antes da busca',
        'seed': seed, 'atributos': total, 'atributos_por_selecao': escolhida['atributos'],
        'selecoes_medidas': selecoes, 'repeticoes': repeticoes,
        'partes_lidas': 'treino balanceado (Passo 4) e validação (Passo 3); o teste não foi '
                        'lido',
        'linha_de_base': {c: escolhida[c] for c in ('atributos', 'erro', 'selecao', 'mascara')},
        'o_erro_da_linha_de_base_se_repete': arvore['erro_da_linha_de_base'] == escolhida['erro'],
        'por_classificador': por_classificador,
        # Quantas vezes a MLP leva o tempo da árvore, na linha de base.
        'mlp_sobre_arvore': {
            'treino': razao(mlp['treino_da_linha_de_base_s'],
                            arvore['treino_da_linha_de_base_s']),
            'inferencia': razao(mlp['inferencia_da_linha_de_base_us'],
                                arvore['inferencia_da_linha_de_base_us'])},
        'avaliacoes_da_busca': AVALIACOES_DA_BUSCA,
        'maquina': {'python': platform.python_version(), 'scikit_learn': sklearn.__version__,
                    'numpy': np.__version__, 'processadores': os.cpu_count(),
                    'sistema': platform.platform()},
    }


def _faixa(por_selecao, coluna):
    medianas = [float(np.median([m[coluna] for m in grupo])) for grupo in por_selecao.values()]
    return {'menor': min(medianas), 'maior': max(medianas)}


def mostrar(resumo):
    print('\nO que as medidas mostram:')
    for d in resumo['por_classificador'].values():
        variou = d['maior_variacao_do_treino_entre_repeticoes']
        print(f"  {d['titulo']}: treino de {br(d['treino_minimo_s'])} a "
              f"{br(d['treino_maximo_s'])} s (mediana {br(d['treino_mediano_s'])}); inferência "
              f"{br(d['inferencia_mediana_us'])} µs por registro; "
              f"{br(d['segundos_por_selecao_completa'], 1)} s por seleção completa; busca de "
              f"até {milhar(resumo['avaliacoes_da_busca'])} avaliações em cerca de "
              f"{br(d['horas_estimadas_da_busca'], 1)} h"
              + ('' if variou is None else
                 f"; o treino variou até {br(100 * variou, 1)} % entre repetições"))
        print(f"    entre as seleções, a mediana do treino vai de "
              f"{br(d['treino_por_selecao_s']['menor'])} a "
              f"{br(d['treino_por_selecao_s']['maior'])} s, e a da inferência, de "
              f"{br(d['inferencia_por_selecao_us']['menor'])} a "
              f"{br(d['inferencia_por_selecao_us']['maior'])} µs"
              + (f"; épocas: {', '.join(str(e) for e in d['epocas'])}" if d['epocas'] else ''))
    vezes = resumo['mlp_sobre_arvore']
    if None not in vezes.values():
        print(f"\n  Com os atributos da linha de base, a MLP leva {br(vezes['treino'], 1)} vezes "
              f"o tempo de treino da árvore e {br(vezes['inferencia'], 1)} vezes o tempo de "
              f"inferência.")
    print('  O erro da linha de base é o mesmo do Passo 6.'
          if resumo['o_erro_da_linha_de_base_se_repete']
          else '  ATENÇÃO: o erro da linha de base NÃO é o mesmo do Passo 6.')


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument('--config', default=None, help='caminho do config.yaml')
    opcoes = argumentos.parse_args()
    executar(opcoes.config)


if __name__ == '__main__':
    main()
