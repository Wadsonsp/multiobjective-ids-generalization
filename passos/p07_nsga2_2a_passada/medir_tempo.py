"""Passo 7, preparação: mede o tempo de treino e o de inferência de cada classificador.

A 2ª passada do NSGA-II roda uma vez com cada classificador, e o custo junta o tempo de treino
e o tempo de inferência. Antes da busca, este script responde a cinco perguntas, na máquina
em que a busca vai rodar:

  1. Quanto tempo leva treinar e medir uma seleção de 3 atributos com cada classificador?
     Isso diz quanto dura uma busca inteira.
  2. Quanto o tempo de treino varia quando o mesmo modelo é treinado de novo? O tempo de
     treino entra no custo, e uma medida que varia muito atrapalha a busca.
  3. O erro da linha de base (a árvore com os 3 atributos do Passo 6) se repete aqui?
  4. Como o tempo muda com a quantidade de atributos? Além das seleções de 3 atributos, são
     medidas algumas de outras quantidades, de 1 atributo até todos. Isso diz quanto duraria
     medir todas as seleções de 1, de 2 e de 3 atributos, e quanto custa uma seleção grande.
  5. Cada classificador ocupa mesmo um processador só? A conta é o tempo de processador
     dividido pelo tempo de relógio, em cada medida do desempenho e da generalização: perto
     de 1, um processador. Em uma máquina de um processador essa conta não prova nada, e o
     resumo diz isso. Bem abaixo de 1, a máquina estava ocupada com outra coisa.

Ele não é a 2ª passada: mede poucas seleções, não faz busca e não escolhe nada. O conjunto de
teste não é lido.

Como rodar, na máquina virtual (a árvore é sempre medida, porque é a linha de base):
    python passos/p07_nsga2_2a_passada/medir_tempo.py
    python passos/p07_nsga2_2a_passada/medir_tempo.py --modelos lda xgboost
    python passos/p07_nsga2_2a_passada/medir_tempo.py --quantidades 1 2 10

A ordem é sempre: a árvore primeiro e o kNN por último, porque o kNN é o que mais pode demorar.
Os dois arquivos são gravados logo no começo, ainda sem medidas, e de novo ao fim de cada
classificador. Se a execução for interrompida, ficam as medidas dos classificadores que
terminaram, e o resumo diz que a medida está incompleta e quais classificadores faltam. As
medidas do classificador que estava no meio se perdem. Arquivos de uma execução anterior não
ficam na pasta como se fossem desta.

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
from datetime import datetime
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
MODELO_DA_LINHA_DE_BASE = 'arvore'
# Medido por último: classificar com o kNN é lento, e uma interrupção nele não pode custar as
# medidas dos outros.
POR_ULTIMO = 'knn'


def em_ordem(nomes):
    """A árvore primeiro, o kNN por último e os outros na ordem dada, sem repetição."""
    nomes = list(dict.fromkeys(nomes))
    meio = [nome for nome in nomes if nome not in (MODELO_DA_LINHA_DE_BASE, POR_ULTIMO)]
    return ((MODELO_DA_LINHA_DE_BASE,) + tuple(meio)
            + ((POR_ULTIMO,) if POR_ULTIMO in nomes else ()))


# Todos os classificadores do registro, na ordem em que são medidos.
CLASSIFICADORES = em_ordem(modelos.MODELOS)
# Acima disto, a medida ocupou mais de um processador. O valor é uma escolha minha: deixa uma
# folga de 5 % para a imprecisão dos dois relógios, e ainda não foi conferido na máquina
# virtual.
TETO_DE_PROCESSADORES = 1.05
# O tamanho do modelo que cada classificador informa (ids/modelos.py, descrever).
TAMANHO = ('folhas', 'nos', 'arvores', 'epocas', 'melhor_epoca', 'pesos_da_mlp', 'iteracoes',
           'registros_guardados')
REPETICOES = 3            # quantas vezes cada seleção é treinada e medida de novo
OUTRAS_SELECOES = 9       # seleções sorteadas, além da linha de base, com a mesma quantidade
AVALIACOES_DA_BUSCA = 2400   # população de 24 e 100 gerações (decisão 10): é o teto, porque
                             # a busca não mede duas vezes a mesma seleção
# Outras quantidades de atributos medidas, além da quantidade da linha de base. 16 está na
# lista porque é onde o kNN do scikit-learn troca a busca dos vizinhos por árvore pela busca
# completa. A quantidade total de atributos e as quantidades 1, 2 e 3 são sempre medidas.
QUANTIDADES = (1, 2, 5, 10, 16, 20)
SELECOES_POR_QUANTIDADE = 2   # sorteadas em cada uma dessas quantidades, medidas uma vez
# As quantidades em que todas as seleções podem ser medidas (decisão 32): o resumo estima
# quanto tempo isso leva.
QUANTIDADES_DA_MEDIDA_COMPLETA = (1, 2, 3)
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


def selecoes_de_outras_quantidades(total, quantidades, por_quantidade, seed, da_base):
    """Seleções sorteadas de outras quantidades de atributos, da menor para a maior.

    Devolve pares (quantidade, máscara). A quantidade da linha de base fica de fora, porque já
    é medida por selecoes_medidas(). Quantidades acima do total são ignoradas, e a seleção com
    todos os atributos entra sempre. O sorteio de cada quantidade usa a seed do projeto e a
    própria quantidade, então é sempre o mesmo.
    """
    escolhidas = sorted(({k for k in quantidades if 1 <= k <= total} | {total}) - {da_base})
    pares = []
    for quantos in escolhidas:
        sorteio = np.random.default_rng([seed, quantos])
        vistas = set()
        while len(vistas) < min(por_quantidade, comb(total, quantos)):
            mascara = np.zeros(total, dtype=bool)
            mascara[sorteio.choice(total, size=quantos, replace=False)] = True
            if tuple(mascara) not in vistas:
                vistas.add(tuple(mascara))
                pares.append((quantos, mascara))
    return pares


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


def classificadores_medidos(pedidos=None):
    """Os classificadores a medir: a árvore sempre, em primeiro lugar, e o kNN por último."""
    pedidos = list(CLASSIFICADORES if pedidos is None else pedidos)
    desconhecidos = [nome for nome in pedidos if nome not in modelos.MODELOS]
    if desconhecidos:
        raise SystemExit(f"Classificador desconhecido: {', '.join(desconhecidos)}. Disponíveis: "
                         f"{', '.join(CLASSIFICADORES)}.")
    return em_ordem(pedidos)


def gravar(resultados, medidas, resumo):
    """Grava as medidas e o resumo. É chamada no começo e ao fim de cada classificador.

    Os dois arquivos são gravados ao lado e trocados de uma vez, para uma queda no meio da
    gravação não deixar um arquivo pela metade.
    """
    colunas = list(dict.fromkeys(c for linha in medidas for c in linha))
    provisorio = Path(resultados) / 'p07_tempo.csv.novo'
    salvar_csv(provisorio, medidas, colunas)
    provisorio.replace(Path(resultados) / 'p07_tempo.csv')
    salvar_json(Path(resultados) / 'p07_tempo_resumo.json', resumo)


def quantidades_medidas(pedidas=None):
    """As outras quantidades de atributos a medir: as pedidas e sempre 1, 2 e 3.

    As três entram sempre porque a estimativa da medida completa precisa do tempo de cada
    uma. A quantidade da linha de base e o total de atributos são tratados à parte.
    """
    pedidas = QUANTIDADES if pedidas is None else pedidas
    return tuple(sorted(set(pedidas) | set(QUANTIDADES_DA_MEDIDA_COMPLETA)))


def nome_da_quantidade(quantos, selecoes):
    """(1, 1) -> '1 atributo (1 seleção)'; (5, 2) -> '5 atributos (2 seleções)'."""
    return (f"{quantos} atributo{'' if int(quantos) == 1 else 's'} "
            f"({selecoes} {'seleção' if selecoes == 1 else 'seleções'})")


def carregar_a_busca():
    """O script da busca, para usar a mesma trava: só uma execução do Passo 7 de cada vez."""
    spec = importlib.util.spec_from_file_location('p07_executar', PASTA / 'executar.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def executar(caminho_config=None, pasta=PASTA, pasta_do_passo6=PASSO6, repeticoes=REPETICOES,
             outras=OUTRAS_SELECOES, classificadores=None, quantidades=None,
             por_quantidade=SELECOES_POR_QUANTIDADE):
    classificadores = classificadores_medidos(classificadores)
    busca = carregar_a_busca()
    # A trava vem antes de tudo: a medida de tempo regrava os próprios arquivos logo no começo,
    # e os tempos dela e os de uma busca ou medida completa em andamento se estragariam.
    with busca.Trava(Path(pasta) / 'resultados' / busca.TRAVA,
                     f"medida de tempo ({', '.join(classificadores)})"):
        return _executar(caminho_config, pasta, pasta_do_passo6, repeticoes, outras,
                         classificadores, quantidades, por_quantidade)


def _executar(caminho_config, pasta, pasta_do_passo6, repeticoes, outras, classificadores,
              quantidades, por_quantidade):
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
    # O que é medido, na ordem: a linha de base e as sorteadas da mesma quantidade, com
    # repetições; depois as de outras quantidades, da menor para a maior, uma vez cada.
    da_base = int(linha_de_base.sum())
    a_medir = [(ATRIBUTOS_DA_BASE if numero == 0 else f'sorteada {numero}', mascara, repeticoes)
               for numero, mascara in enumerate(mascaras)]
    vistos_por_quantidade = {}
    for quantos, mascara in selecoes_de_outras_quantidades(
            total, quantidades_medidas(quantidades), por_quantidade, seed, da_base):
        vistos_por_quantidade[quantos] = vistos_por_quantidade.get(quantos, 0) + 1
        a_medir.append((f'{quantos} atributos, sorteada {vistos_por_quantidade[quantos]}',
                        mascara, 1))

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

    resultados = Path(pasta) / 'resultados'
    medidas = []
    # O que identifica esta execução em todo resumo gravado.
    desta_execucao = {'iniciada_em': datetime.now().isoformat(timespec='seconds'),
                      'classificadores_pedidos': list(classificadores)}
    # Antes de medir: os dois arquivos são gravados vazios, com a marca de incompleta. Assim,
    # se a execução cair já no primeiro classificador, não sobram na pasta os arquivos de uma
    # execução anterior.
    gravar(resultados, [], {
        'passo': 'NSGA-II, 2ª passada: medida do tempo antes da busca', **desta_execucao,
        'classificadores_medidos': [], 'classificadores_que_faltam': list(classificadores),
        'medida_completa': False})
    for nome in classificadores:
        # O tempo de treino fica como o relógio mediu, sem arredondar, como na busca: com um
        # classificador rápido, arredondar para o milésimo de segundo mudaria a medida.
        avaliador = selecao.Avaliador(nome, seed, treino, validacoes, amostra, do_tempo,
                                      casas_do_tempo_de_treino=None)
        for rotulo, mascara, vezes in a_medir:
            for repeticao in range(1, vezes + 1):
                antes, antes_no_processador = time.perf_counter(), time.process_time()
                desempenho = avaliador.desempenho(mascara)
                do_desempenho = time.perf_counter() - antes
                no_processador = time.process_time() - antes_no_processador
                linha = {
                    'classificador': nome, 'selecao': rotulo, 'repeticao': repeticao,
                    'atributos': int(mascara.sum()), 'erro': desempenho['erro'],
                    'segundos_de_treino': desempenho['segundos_de_treino'],
                    'inferencia_mediana_us': desempenho['inferencia_mediana_us'],
                    'segundos_do_desempenho': round(do_desempenho, 3),
                    # Tempo de processador ÷ tempo de relógio da medida inteira (treino,
                    # classificação da validação e medida da inferência).
                    'processadores_ocupados': razao(no_processador, do_desempenho),
                    'processadores_ocupados_na_generalizacao': None,
                    'segundos_da_generalizacao': None, 'erro_nao_conhecido': None,
                    **{c: desempenho[c] for c in TAMANHO if c in desempenho},
                    'nomes': ' '.join(a for a, m in zip(atributos, mascara) if m)}
                # A generalização (três modelos, um por dataset deixado de fora) é medida uma
                # vez por seleção: aqui ela só interessa pelo tempo que toma.
                if repeticao == 1:
                    antes, antes_no_processador = time.perf_counter(), time.process_time()
                    generalizacao = avaliador.generalizacao(mascara)
                    da_generalizacao = time.perf_counter() - antes
                    linha['processadores_ocupados_na_generalizacao'] = razao(
                        time.process_time() - antes_no_processador, da_generalizacao)
                    linha['segundos_da_generalizacao'] = round(da_generalizacao, 3)
                    linha['erro_nao_conhecido'] = generalizacao['erro_nao_conhecido']
                medidas.append(linha)
                print(f"  {modelos.MODELOS[nome]['titulo']}, {rotulo}, repetição {repeticao}: "
                      f"treino {br(linha['segundos_de_treino'])} s, inferência "
                      f"{br(linha['inferencia_mediana_us'])} µs por registro", flush=True)

        # Fim de um classificador: grava o que há até aqui. Se a execução for interrompida no
        # próximo, as medidas deste e dos anteriores já estão nos arquivos.
        terminados = classificadores[:classificadores.index(nome) + 1]
        resumo = resumir(medidas, escolhida, repeticoes, len(mascaras), seed, total, terminados)
        resumo['selecoes_de_outras_quantidades'] = len(a_medir) - len(mascaras)
        resumo.update(**desta_execucao,
                      classificadores_medidos=list(terminados),
                      classificadores_que_faltam=[c for c in classificadores
                                                  if c not in terminados],
                      medida_completa=len(terminados) == len(classificadores),
                      segundos=round(time.perf_counter() - inicio, 1))
        gravar(resultados, medidas, resumo)
        if not resumo['medida_completa']:
            print(f"  {modelos.MODELOS[nome]['titulo']} terminou; medidas gravadas até aqui "
                  f"({len(terminados)} de {len(classificadores)} classificadores).", flush=True)

    mostrar(resumo)
    print(f"\nResultados em {resultados}\nTempo total: {br(resumo['segundos'] / 60, 1)} min")
    return resumo, medidas


def resumir(medidas, escolhida, repeticoes, selecoes, seed, total, classificadores):
    """Os números por classificador, a conferência da linha de base e a duração estimada."""
    por_classificador = {}
    for nome in classificadores:
        de_todas = [m for m in medidas if m['classificador'] == nome]
        # Os números abaixo são das seleções com a quantidade de atributos da linha de base,
        # como sempre foram. As outras quantidades vão em 'por_quantidade'.
        dele = [m for m in de_todas if m['atributos'] == escolhida['atributos']]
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
            # Das medidas do desempenho e das da generalização, juntas, em todas as
            # quantidades de atributos.
            'maior_ocupacao_de_processadores': maior(ocupacoes_de(de_todas)),
            'menor_ocupacao_de_processadores': menor(ocupacoes_de(de_todas)),
            'por_quantidade': por_quantidade_de(de_todas),
            'horas_da_medida_completa': horas_da_medida_completa(de_todas, total),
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
    arvore = por_classificador[MODELO_DA_LINHA_DE_BASE]
    ocupacoes = [d['maior_ocupacao_de_processadores'] for d in por_classificador.values()]
    # Com um processador só, o tempo de processador nunca passa do de relógio: a conta não
    # distingue nada.
    a_conferencia_vale = (os.cpu_count() or 1) > 1
    return {
        'passo': 'NSGA-II, 2ª passada: medida do tempo antes da busca',
        'seed': seed, 'atributos': total, 'atributos_por_selecao': escolhida['atributos'],
        'selecoes_medidas': selecoes, 'repeticoes': repeticoes,
        'partes_lidas': 'treino balanceado (Passo 4) e validação (Passo 3); o teste não foi '
                        'lido',
        'linha_de_base': {c: escolhida[c] for c in ('atributos', 'erro', 'selecao', 'mascara')},
        'o_erro_da_linha_de_base_se_repete': arvore['erro_da_linha_de_base'] == escolhida['erro'],
        'por_classificador': por_classificador,
        # Quantas vezes cada classificador leva o tempo da árvore, com os atributos da linha de
        # base. O custo é a raiz do produto das duas razões (ids/custo.py).
        'sobre_a_arvore': {
            nome: {'treino': razao(d['treino_da_linha_de_base_s'],
                                   arvore['treino_da_linha_de_base_s']),
                   'inferencia': razao(d['inferencia_da_linha_de_base_us'],
                                       arvore['inferencia_da_linha_de_base_us'])}
            for nome, d in por_classificador.items() if nome != MODELO_DA_LINHA_DE_BASE},
        'teto_de_processadores': TETO_DE_PROCESSADORES,
        'a_conferencia_dos_processadores_vale': a_conferencia_vale,
        'todos_ocuparam_um_processador': all(
            o is not None and o <= TETO_DE_PROCESSADORES for o in ocupacoes),
        'bibliotecas_dentro_do_limite': bibliotecas_dentro_do_limite(),
        'avaliacoes_da_busca': AVALIACOES_DA_BUSCA,
        'maquina': {'python': platform.python_version(), 'scikit_learn': sklearn.__version__,
                    'numpy': np.__version__, 'processadores': os.cpu_count(),
                    'sistema': platform.platform(), **versoes_dos_outros_pacotes()},
    }


def por_quantidade_de(medidas):
    """Os tempos de um classificador em cada quantidade de atributos medida."""
    saida = {}
    for quantos in sorted({m['atributos'] for m in medidas}):
        dela = [m for m in medidas if m['atributos'] == quantos]
        completas = [m['segundos_do_desempenho'] + m['segundos_da_generalizacao']
                     for m in dela if m['segundos_da_generalizacao'] is not None]
        saida[str(quantos)] = {
            'selecoes': len({m['selecao'] for m in dela}),
            'treino_mediano_s': float(np.median([m['segundos_de_treino'] for m in dela])),
            'inferencia_mediana_us': float(np.median([m['inferencia_mediana_us']
                                                      for m in dela])),
            'segundos_por_selecao_completa': float(np.mean(completas)),
        }
    return saida


def horas_da_medida_completa(medidas, total):
    """Quanto levaria medir TODAS as seleções de 1, de 2 e de 3 atributos.

    Para cada quantidade: o número de seleções possíveis vezes os segundos de uma seleção
    completa (desempenho e generalização) nessa quantidade. Fica None na quantidade que não
    foi medida, e o total só é dado quando as três foram.
    """
    por_quantidade = por_quantidade_de(medidas)
    horas = {}
    for quantos in QUANTIDADES_DA_MEDIDA_COMPLETA:
        if quantos > total:
            continue
        medido = por_quantidade.get(str(quantos))
        horas[str(quantos)] = {
            'selecoes_possiveis': comb(total, quantos),
            'horas': None if medido is None else
            medido['segundos_por_selecao_completa'] * comb(total, quantos) / 3600}
    todas = [h['horas'] for h in horas.values()]
    return {'por_quantidade': horas,
            'selecoes_possiveis': sum(h['selecoes_possiveis'] for h in horas.values()),
            'horas': None if None in todas else float(sum(todas))}


def ocupacoes_de(medidas):
    """As razões de processador ÷ relógio das medidas, do desempenho e da generalização."""
    return [m[chave] for m in medidas
            for chave in ('processadores_ocupados', 'processadores_ocupados_na_generalizacao')
            if m.get(chave) is not None]


def menor(valores):
    """O menor valor, sem contar os None; None se não sobrar nenhum."""
    valores = [v for v in valores if v is not None]
    return min(valores) if valores else None


def bibliotecas_dentro_do_limite():
    """As bibliotecas de cálculo carregadas e quantos processadores cada uma pode usar no limite."""
    from threadpoolctl import threadpool_info
    with modelos.um_processador():
        return [{'biblioteca': b['internal_api'], 'arquivo': Path(b['filepath']).name,
                 'processadores': b['num_threads']} for b in threadpool_info()]


def versoes_dos_outros_pacotes():
    """As versões do XGBoost, do LightGBM e do threadpoolctl, quando estão instalados."""
    versoes = {}
    for pacote in ('xgboost', 'lightgbm', 'threadpoolctl'):
        try:
            versoes[pacote] = __import__(pacote).__version__
        except ImportError:
            versoes[pacote] = None
    return versoes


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
                 f"; o treino variou até {br(100 * variou, 1)} % entre repetições")
              + ('' if d['maior_ocupacao_de_processadores'] is None else
                 f"; processadores ocupados: de {br(d['menor_ocupacao_de_processadores'], 2)} "
                 f"a {br(d['maior_ocupacao_de_processadores'], 2)}"))
        print(f"    entre as seleções, a mediana do treino vai de "
              f"{br(d['treino_por_selecao_s']['menor'])} a "
              f"{br(d['treino_por_selecao_s']['maior'])} s, e a da inferência, de "
              f"{br(d['inferencia_por_selecao_us']['menor'])} a "
              f"{br(d['inferencia_por_selecao_us']['maior'])} µs"
              + (f"; épocas: {', '.join(str(e) for e in d['epocas'])}" if d['epocas'] else ''))
        for quantos, q in d['por_quantidade'].items():
            print(f"    {nome_da_quantidade(quantos, q['selecoes'])}: treino "
                  f"{br(q['treino_mediano_s'])} s, inferência {br(q['inferencia_mediana_us'])} "
                  f"µs, {br(q['segundos_por_selecao_completa'], 1)} s por seleção completa")
        completa = d['horas_da_medida_completa']
        if completa['horas'] is not None:
            print(f"    medir todas as {milhar(completa['selecoes_possiveis'])} seleções de até "
                  f"{max(int(k) for k in completa['por_quantidade'])} atributos: cerca de "
                  f"{br(completa['horas'], 1)} h")
    print()
    for nome, vezes in resumo['sobre_a_arvore'].items():
        if None not in vezes.values():
            print(f"  Com os atributos da linha de base, {resumo['por_classificador'][nome]['titulo']} "
                  f"leva {br(vezes['treino'], 1)} vezes o tempo de treino da árvore e "
                  f"{br(vezes['inferencia'], 1)} vezes o tempo de inferência.")
    if not resumo['a_conferencia_dos_processadores_vale']:
        print('  ATENÇÃO: esta máquina tem um processador só; a conferência de que cada '
              'classificador ocupa um processador não prova nada aqui.')
    elif resumo['todos_ocuparam_um_processador']:
        print('  Todos os classificadores ocuparam um processador.')
    else:
        print('  ATENÇÃO: algum classificador ocupou mais de um processador (acima de '
              f"{br(resumo['teto_de_processadores'], 2)}).")
    print('  O erro da linha de base é o mesmo do Passo 6.'
          if resumo['o_erro_da_linha_de_base_se_repete']
          else '  ATENÇÃO: o erro da linha de base NÃO é o mesmo do Passo 6.')


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument('--config', default=None, help='caminho do config.yaml')
    argumentos.add_argument('--modelos', nargs='+', default=None, choices=CLASSIFICADORES,
                            help='classificadores a medir, além da árvore (padrão: todos)')
    argumentos.add_argument('--quantidades', nargs='*', type=int, default=None,
                            help='outras quantidades de atributos a medir, além de 1, 2, 3, da '
                                 'quantidade da linha de base e do total (padrão: '
                                 f"{' '.join(map(str, QUANTIDADES))})")
    opcoes = argumentos.parse_args()
    executar(opcoes.config, classificadores=opcoes.modelos, quantidades=opcoes.quantidades)


if __name__ == '__main__':
    main()
