"""Passo 6, complemento: mede todas as seleções de 1 e de 2 atributos.

A busca do Passo 6 escolheu 3 atributos, mas não esgotou as seleções pequenas, que são as que
decidem a quantidade: avaliou só uma parte das seleções de 1 atributo e de 2 atributos. Este
script mede todas elas, do mesmo jeito que a busca mediu (mesmo treino, mesma validação, mesma
árvore, mesma seed), junta com o que a busca já avaliou e aplica de novo a mesma regra de
escolha. Ele responde a uma pergunta só: a quantidade escolhida continua a mesma?

Nada aqui muda os arquivos da busca. O conjunto de teste não é lido.

Como rodar, na máquina virtual, depois do Passo 6:
    python passos/p06_nsga2_1a_passada/pequenas.py

Para refazer só as tabelas da nota, a partir dos resultados gravados e sem ler os datasets:
    python passos/p06_nsga2_1a_passada/pequenas.py --tabelas

Arquivos gravados em passos/p06_nsga2_1a_passada/resultados/<modelo>/:
    p06_pequenas.csv               uma linha por seleção medida
    p06_pequenas_fronteira.csv     a fronteira da busca junto com o complemento
    p06_pequenas_resumo.json       a resposta e os números principais
    p06_pequenas_verificacoes.json as conferências do próprio script
    p06_pequenas_tabelas.md        as tabelas que a nota COMPLEMENTO.md copia
"""
import argparse
import importlib.util
import sys
import time
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

PASTA = Path(__file__).resolve().parent
RAIZ = PASTA.parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import academico, configuracao, dados, selecao  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.cenarios import amostra_do_custo, ler  # noqa: E402
from ids.texto import br, milhar  # noqa: E402

ATE = 2            # mede as seleções de 1 até este número de atributos
AVISO_A_CADA = 50  # de quantas em quantas seleções o andamento é mostrado
MENORES_NA_TABELA = 5   # quantas seleções de menor erro a nota mostra, de cada quantidade
# O que identifica uma medida, fora o tempo (que muda de uma execução para outra).
SEM_COMPARAR = ('segundos_de_treino', 'inferencia_mediana_us', 'inferencia_minimo_us',
                'inferencia_maximo_us', 'ordem', 'geracao', 'selecao')


def carregar_o_passo():
    """O script da busca, para usar as mesmas constantes e as mesmas contas."""
    spec = importlib.util.spec_from_file_location('p06_executar', PASTA / 'executar.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def selecoes_pequenas(total, ate=ATE):
    """Todas as máscaras com 1, 2, ... até `ate` atributos marcados, em ordem."""
    for quantos in range(1, ate + 1):
        for marcados in combinations(range(total), quantos):
            mascara = np.zeros(total, dtype=bool)
            mascara[list(marcados)] = True
            yield mascara


def erro_que_muda_a_quantidade(quantos, distancia_da_escolhida, total):
    """Abaixo de que erro uma seleção com `quantos` atributos fica mais perto do ponto ideal.

    None quando nenhum erro bastaria (a parte dos atributos, sozinha, já passa da distância).
    """
    folga = distancia_da_escolhida ** 2 - (quantos / total) ** 2
    return float(np.sqrt(folga)) if folga > 0 else None


def mais_perto_do_ideal(erro, quantos, distancia_da_escolhida, total):
    """Uma seleção com esse erro e essa quantidade tomaria o lugar da escolhida?

    É a conta da regra, e não a do limite arredondado: a distância ao ponto ideal tem de ser
    menor. Na distância igual a escolhida fica, porque o desempate é pelo menor erro e, com
    menos atributos e a mesma distância, o erro da outra é maior.
    """
    return selecao.distancia_ao_ideal(erro, quantos, total) < distancia_da_escolhida


def _linhas_do_csv(caminho):
    tabela = pd.read_csv(caminho, dtype={'mascara': str, 'selecao': str}, keep_default_na=False,
                         float_precision='round_trip')
    # Valores do Python puro (e não do numpy), para irem iguais para o JSON e para o CSV.
    return [{chave: valor.item() if hasattr(valor, 'item') else valor
             for chave, valor in linha.items()} for linha in tabela.to_dict('records')]


def colunas_diferentes(uma, outra):
    """As colunas em que duas medidas da mesma seleção não são iguais. O tempo fica de fora.

    Compara tudo o que as duas têm em comum: o erro, as métricas, as matrizes de confusão e o
    tamanho da árvore. O erro tem de estar entre as colunas comparadas.
    """
    chaves = [c for c in uma if c in outra and c not in SEM_COMPARAR]
    if 'erro' not in chaves or not any(c.startswith('vp_') for c in chaves):
        return ['(sem erro ou sem matriz de confusão para comparar)']
    return [c for c in chaves if uma[c] != outra[c]]


def mesma_medida(uma, outra):
    return not colunas_diferentes(uma, outra)


def executar(caminho_config=None, pasta=PASTA, nome_do_modelo=None, rotulo='', ate=ATE):
    inicio = time.perf_counter()
    passo6 = carregar_o_passo()
    pasta = Path(pasta)
    config = configuracao.carregar(caminho_config)
    nome_do_modelo = nome_do_modelo or config.get('nsga2_1a_passada', {}).get(
        'modelo', passo6.MODELO_PADRAO)
    parametros_do_custo = {**passo6.CUSTO_PADRAO, **config.get('custo', {})}
    atributos, _ = dados.descrever_colunas(config)
    pasta_dos_dados = Path(config['dados']['pasta'])
    datasets = list(config['datasets']['arquivos'])
    total = len(atributos)

    # O que a busca gravou. Sem isso não há com o que juntar.
    resultados = pasta / 'resultados' / f'{nome_do_modelo}{rotulo}'
    resumo_da_busca = ler_json(resultados / 'p06_resumo.json')
    da_busca = _linhas_do_csv(resultados / 'p06_avaliacoes.csv')
    fronteira_da_busca = {l['mascara']: l
                          for l in _linhas_do_csv(resultados / 'p06_fronteira.csv')}
    if (resumo_da_busca['nomes_dos_atributos'] != list(atributos)
            or resumo_da_busca['modelo'] != nome_do_modelo
            or resumo_da_busca['seed'] != config['seed']):
        raise SystemExit('Os atributos, o modelo ou a seed não são os da busca gravada em '
                         f'{resultados}. Nada foi medido.')

    print('Lendo o treino balanceado e as validações...', flush=True)
    X, resto = ler(pasta_dos_dados / passo6.TREINO / 'treino.parquet', atributos,
                   extras=('ataque', 'tipo', 'dataset'))
    treino = (X, resto['ataque'].astype(bool), resto['tipo'], resto['dataset'])
    validacoes = {}
    for apelido in datasets:
        X_val, resto = ler(pasta_dos_dados / passo6.DIVISAO / apelido / 'validacao.parquet',
                           atributos, extras=('ataque', 'tipo'))
        validacoes[apelido] = (X_val, resto['ataque'].astype(bool), resto['tipo'])
    amostra = amostra_do_custo(validacoes, parametros_do_custo['registros'], config['seed'])
    do_tempo = {k: parametros_do_custo[k] for k in ('lote', 'aquecimentos', 'repeticoes')}
    avaliador = selecao.Avaliador(nome_do_modelo, config['seed'], treino, validacoes, amostra,
                                  do_tempo)

    # Os dados e o modelo são os da busca? A busca deixou a assinatura junto das parciais.
    marca = pasta_dos_dados / passo6.SAIDA / f'{nome_do_modelo}{rotulo}' / 'assinatura.json'
    assinatura_atual = passo6.assinatura(nome_do_modelo, config['seed'], atributos, treino,
                                         validacoes, parametros_do_custo)
    # None: a busca não deixou a assinatura. Lista vazia: igual. Senão, o que difere.
    difere_na_assinatura = None
    if marca.exists():
        da_busca_gravada = ler_json(marca)
        difere_na_assinatura = sorted(
            chave for chave in {*da_busca_gravada, *assinatura_atual}
            if da_busca_gravada.get(chave) != assinatura_atual.get(chave))

    # 1. Mede todas, de novo, inclusive as que a busca já tinha avaliado.
    mascaras = list(selecoes_pequenas(total, ate))
    por_mascara_na_busca = {l['mascara']: l for l in da_busca}
    print(f'Medindo {milhar(len(mascaras))} seleções de 1 a {ate} atributos...', flush=True)
    medidas = []
    for i, mascara in enumerate(mascaras, start=1):
        chave = selecao.texto_da_mascara(mascara)
        medidas.append({
            'atributos': int(mascara.sum()), **avaliador.desempenho(mascara),
            'ja_avaliada_na_busca': chave in por_mascara_na_busca, 'mascara': chave,
            'selecao': ' '.join(a for a, marcado in zip(atributos, mascara) if marcado)})
        if i % AVISO_A_CADA == 0 or i == len(mascaras):
            minutos = (time.perf_counter() - inicio) / 60
            print(f'  {i} de {len(mascaras)} ({br(minutos, 1)} min)', flush=True)

    treinos_das_medidas = avaliador.treinos
    # Gravado já: se algo falhar daqui para a frente, a medição não se perde.
    salvar_csv(resultados / 'p06_pequenas.csv', medidas)

    # 2. Junta com a busca. As seleções novas entram depois das da busca, na ordem.
    ultima_ordem = max(l['ordem'] for l in da_busca)
    novas = [m for m in medidas if not m['ja_avaliada_na_busca']]
    juntas = ([{**l, 'origem': 'busca'} for l in da_busca]
              + [{**m, 'ordem': ultima_ordem + i, 'origem': 'complemento'}
                 for i, m in enumerate(novas, start=1)])
    fronteira = passo6.fronteira_de(juntas)
    escolhida = selecao.escolher(fronteira, total)

    # 3. Só relatório, como na busca: o erro de generalização das soluções novas da fronteira.
    tabela_da_fronteira = []
    for l in fronteira:
        antiga = fronteira_da_busca.get(l['mascara'])
        generalizacao = ({c: v for c, v in antiga.items() if '_nao_conhecido' in c} if antiga
                         else avaliador.generalizacao(selecao.mascara_do_texto(l['mascara'])))
        tabela_da_fronteira.append({
            'atributos': l['atributos'], 'erro': l['erro'],
            'distancia_ao_ideal': selecao.distancia_ao_ideal(l['erro'], l['atributos'], total),
            'escolhida': l['mascara'] == escolhida['mascara'], 'origem': l['origem'],
            'estava_na_fronteira_da_busca': antiga is not None,
            **{c: l[c] for c in l if c.startswith(('f1_macro_', 'vp_', 'fn_', 'vn_', 'fp_'))},
            **generalizacao, 'ordem': l['ordem'], 'mascara': l['mascara'],
            'selecao': l['selecao']})
    da_escolhida = next(l for l in tabela_da_fronteira if l['escolhida'])

    # 4. Os números principais.
    antes = resumo_da_busca['escolhida']
    por_quantidade = {}
    for quantos in range(1, ate + 1):
        com_k = [m for m in medidas if m['atributos'] == quantos]
        na_busca = [l for l in da_busca if l['atributos'] == quantos]
        melhor = min(com_k, key=lambda m: (m['erro'], m['mascara']))
        # O limite só faz sentido para quantidades menores que a da escolhida na busca.
        menor_que_a_escolhida = quantos < antes['atributos']
        limite = (erro_que_muda_a_quantidade(quantos, antes['distancia_ao_ideal'], total)
                  if menor_que_a_escolhida else None)
        por_quantidade[str(quantos)] = {
            'selecoes_possiveis': comb(total, quantos), 'selecoes_medidas': len(com_k),
            'ja_avaliadas_na_busca': len(na_busca),
            'menor_erro_na_busca': min((l['erro'] for l in na_busca), default=None),
            'menor_erro': melhor['erro'], 'selecao_de_menor_erro': melhor['selecao'],
            'distancia_ao_ideal_da_de_menor_erro': selecao.distancia_ao_ideal(
                melhor['erro'], quantos, total),
            'erro_abaixo_do_qual_a_quantidade_mudaria': limite,
            # Contadas pela conta da regra (a distância), e não pelo limite arredondado.
            'selecoes_mais_perto_do_ideal_que_a_escolhida_na_busca':
                sum(mais_perto_do_ideal(m['erro'], quantos, antes['distancia_ao_ideal'], total)
                    for m in com_k) if menor_que_a_escolhida else None}

    mudou = da_escolhida['atributos'] != antes['atributos']
    verificacoes = verificar(passo6, medidas, da_busca, juntas, tabela_da_fronteira,
                             da_escolhida, validacoes, total, ate, difere_na_assinatura,
                             treinos_das_medidas, antes, por_quantidade, mudou)
    resumo = {
        'passo': 'NSGA-II, 1ª passada: complemento com todas as seleções pequenas',
        'modelo': nome_do_modelo, 'seed': config['seed'], 'atributos': total,
        'mede_de_1_ate': ate,
        'partes_lidas': 'treino balanceado (Passo 4) e validação (Passo 3); o teste não foi '
                        'lido',
        'selecoes_medidas': len(medidas),
        'ja_avaliadas_na_busca': len(medidas) - len(novas),
        'novas': len(novas),
        'por_quantidade': por_quantidade,
        'escolhida_na_busca': {c: antes[c] for c in ('atributos', 'erro', 'distancia_ao_ideal',
                                                     'selecao', 'mascara')},
        'escolhida_com_o_complemento': {
            **{c: da_escolhida[c] for c in ('atributos', 'erro', 'distancia_ao_ideal', 'selecao',
                                            'mascara', 'origem')},
            'erro_nao_conhecido': da_escolhida.get('erro_nao_conhecido')},
        'a_quantidade_escolhida_mudou': mudou,
        'a_selecao_escolhida_mudou': da_escolhida['mascara'] != antes['mascara'],
        'fronteira': {
            'solucoes_na_busca': len(fronteira_da_busca),
            'solucoes_com_o_complemento': len(tabela_da_fronteira),
            'solucoes_novas': [l['selecao'] for l in tabela_da_fronteira
                               if not l['estava_na_fronteira_da_busca']],
            'solucoes_da_busca_que_sairam': [
                l['selecao'] for m, l in fronteira_da_busca.items()
                if m not in {f['mascara'] for f in tabela_da_fronteira}]},
        'modelos_treinados_nesta_execucao': avaliador.treinos,
        'segundos': round(time.perf_counter() - inicio, 1),
    }
    colunas = list(dict.fromkeys(c for l in tabela_da_fronteira for c in l))
    salvar_csv(resultados / 'p06_pequenas_fronteira.csv', tabela_da_fronteira, colunas)
    salvar_json(resultados / 'p06_pequenas_resumo.json', resumo)
    salvar_json(resultados / 'p06_pequenas_verificacoes.json', verificacoes)
    gravar_tabelas(resultados)
    mostrar(resumo)
    print('\nVerificações:')
    for item in verificacoes:
        print(f"  [{item['situacao']}] {item['verificacao']} ({item['detalhe']})")
    falhas = [item for item in verificacoes if item['situacao'] == 'falhou']
    print(f"\nResultados em {resultados}\nTempo total: {br(resumo['segundos'] / 60, 1)} min; "
          f"{milhar(avaliador.treinos)} modelos treinados nesta execução")
    return resumo, medidas, tabela_da_fronteira, verificacoes, falhas


def verificar(passo6, medidas, da_busca, juntas, fronteira, escolhida, validacoes, total, ate,
              difere_na_assinatura, treinos_das_medidas, antes, por_quantidade, mudou):
    itens = []

    def registrar(texto, passou, detalhe, falha_interrompe=True):
        situacao = 'ok' if passou else ('falhou' if falha_interrompe else 'atenção')
        itens.append({'verificacao': texto, 'situacao': situacao, 'detalhe': detalhe})

    esperadas = sum(comb(total, k) for k in range(1, ate + 1))
    registrar(f'Foram medidas todas as seleções de 1 a {ate} atributos, cada uma uma vez',
              len(medidas) == esperadas == len({m['mascara'] for m in medidas})
              and all(1 <= m['atributos'] <= ate and m['atributos'] == m['mascara'].count('1')
                      and len(m['mascara']) == total for m in medidas),
              f'{len(medidas)} medidas; {esperadas} possíveis')
    registrar('Cada seleção foi medida de novo, com um modelo treinado só para ela',
              treinos_das_medidas == len(medidas),
              f'{treinos_das_medidas} modelos treinados para {len(medidas)} seleções')
    if difere_na_assinatura is None:
        registrar('Os dados e o modelo são os mesmos da busca', False,
                  'não encontrei a assinatura que a busca deixou na pasta de dados',
                  falha_interrompe=False)
    else:
        registrar('Os dados e o modelo são os mesmos da busca', not difere_na_assinatura,
                  'assinatura igual' if not difere_na_assinatura
                  else 'a assinatura difere em: ' + ', '.join(difere_na_assinatura))
    na_busca = {l['mascara']: l for l in da_busca}
    repetidas = [m for m in medidas if m['mascara'] in na_busca]
    diferentes = [(m['selecao'], colunas_diferentes(m, na_busca[m['mascara']]))
                  for m in repetidas if not mesma_medida(m, na_busca[m['mascara']])]
    registrar('As seleções que a busca já tinha avaliado dão a mesma medida quando medidas de '
              'novo: erro, métricas, matrizes de confusão e tamanho da árvore', not diferentes,
              f'{len(repetidas)} seleções medidas duas vezes; {len(diferentes)} diferentes'
              + ''.join(f"; {nome}: {', '.join(colunas[:6])}" for nome, colunas in diferentes[:5]))
    datasets = list(validacoes)
    registrar('O erro de cada seleção é 1 menos a média do F1-macro dos datasets, e o F1-macro '
              'de cada dataset sai da matriz de confusão gravada',
              all(passo6._erro_refeito(m, datasets) for m in medidas), f'{len(medidas)} seleções')
    registrar('Em toda medida, a matriz de confusão soma o total de registros da validação',
              all(sum(m[f'{c}_{d}'] for c in selecao.CONTAGENS) == len(v[1])
                  for m in medidas for d, v in validacoes.items()),
              f'{len(medidas) * len(validacoes)} medidas')

    # A fronteira, refeita aqui por outro caminho: comparação direta de cada par.
    def dominada(l):
        return any(o['erro'] <= l['erro'] and o['atributos'] <= l['atributos']
                   and (o['erro'] < l['erro'] or o['atributos'] < l['atributos'])
                   for o in juntas)

    registrar('A fronteira tem todas as soluções não dominadas da busca e do complemento, e só '
              'elas',
              {l['mascara'] for l in fronteira} == {l['mascara'] for l in juntas
                                                    if not dominada(l)},
              f'{len(fronteira)} soluções entre {len(juntas)} seleções')
    menor = min(l['distancia_ao_ideal'] for l in fronteira)
    registrar('A solução escolhida é a mais próxima do ponto ideal; no empate, a de menor erro',
              escolhida['distancia_ao_ideal'] == menor
              and escolhida['erro'] == min(l['erro'] for l in fronteira
                                           if l['distancia_ao_ideal'] == menor),
              f"{escolhida['atributos']} atributo(s), erro {br(escolhida['erro'])}, distância "
              f'{br(menor)}')
    # As duas contas têm de dizer o mesmo: a regra, aplicada à fronteira inteira, e a
    # contagem das seleções pequenas mais perto do ponto ideal do que a escolhida na busca.
    if antes['atributos'] > ate:
        mais_perto = sum(d['selecoes_mais_perto_do_ideal_que_a_escolhida_na_busca']
                         for d in por_quantidade.values())
        registrar('A quantidade escolhida muda se, e só se, alguma seleção pequena fica mais '
                  'perto do ponto ideal do que a escolhida na busca', mudou == (mais_perto > 0),
                  f"{mais_perto} seleção(ões) mais perto; a quantidade "
                  + ('mudou' if mudou else 'não mudou'))
    return itens


# ---------------------------------------------------------------------------------------
# As tabelas da nota: saem dos arquivos gravados, sem ler os datasets
# ---------------------------------------------------------------------------------------
def tabelas_da_nota(resumo, medidas, fronteira, verificacoes, da_busca):
    """As tabelas que a nota COMPLEMENTO.md copia, em Markdown: {título: tabela}."""
    md = academico.tabela_simples_markdown
    total = resumo['atributos']
    tabelas = {}
    tabelas['O complemento'] = md(['', 'Valor'], [
        ['Seleções de 1 e de 2 atributos, todas medidas' if resumo['mede_de_1_ate'] == 2
         else f"Seleções de 1 a {resumo['mede_de_1_ate']} atributos, todas medidas",
         milhar(resumo['selecoes_medidas'])],
        ['Dessas, já avaliadas na busca (medidas de novo, como conferência)',
         milhar(resumo['ja_avaliadas_na_busca'])],
        ['Dessas, novas', milhar(resumo['novas'])],
        ['Seleções avaliadas ao todo, com as da busca', milhar(len(da_busca) + resumo['novas'])],
        ['Modelos treinados', milhar(resumo['modelos_treinados_nesta_execucao'])],
        ['Tempo total', f"{br(resumo['segundos'] / 60, 1)} min"]], 'lr')

    linhas = []
    for quantos, d in resumo['por_quantidade'].items():
        novas = [m['erro'] for m in medidas
                 if m['atributos'] == int(quantos) and not m['ja_avaliada_na_busca']]
        limite = d['erro_abaixo_do_qual_a_quantidade_mudaria']
        linhas.append([
            quantos, milhar(d['selecoes_possiveis']), milhar(d['selecoes_medidas']),
            milhar(d['ja_avaliadas_na_busca']),
            br(d['menor_erro_na_busca']) if d['menor_erro_na_busca'] is not None else '—',
            br(min(novas)) if novas else '—', br(d['menor_erro']),
            br(limite) if limite is not None else '—',
            d['selecoes_mais_perto_do_ideal_que_a_escolhida_na_busca']])
    tabelas['As seleções de 1 e de 2 atributos'] = md(
        ['Atributos', 'Seleções possíveis', 'Medidas', 'Já avaliadas na busca',
         'Menor erro na busca', 'Menor erro entre as novas', 'Menor erro de todas',
         'Erro abaixo do qual a quantidade mudaria',
         'Mais perto do ponto ideal que a escolhida'], linhas, 'r' * 9)

    linhas = []
    for quantos in sorted({m['atributos'] for m in medidas}):
        com_k = sorted((m for m in medidas if m['atributos'] == quantos),
                       key=lambda m: (m['erro'], m['mascara']))
        linhas += [[quantos, m['selecao'].replace(' ', ' e '), br(m['erro']),
                    br(selecao.distancia_ao_ideal(m['erro'], quantos, total)),
                    'sim' if m['ja_avaliada_na_busca'] else 'não']
                   for m in com_k[:MENORES_NA_TABELA]]
    tabelas['As seleções de menor erro, de cada quantidade'] = md(
        ['Atributos', 'Seleção', 'Erro', 'Distância ao ponto ideal', 'Já avaliada na busca'],
        linhas, 'rlrrl')

    antes, depois = resumo['escolhida_na_busca'], resumo['escolhida_com_o_complemento']
    tabelas['A solução escolhida, antes e depois'] = md(
        ['', 'Atributos', 'Erro', 'Distância ao ponto ideal', 'Seleção'],
        [[rotulo, d['atributos'], br(d['erro']), br(d['distancia_ao_ideal']),
          d['selecao'].replace(' ', ', ')]
         for rotulo, d in (('Na busca', antes), ('Com o complemento', depois))], 'lrrrl')

    da_fronteira = resumo['fronteira']
    tabelas['A fronteira, antes e depois'] = md(['', 'Valor'], [
        ['Soluções na fronteira da busca', da_fronteira['solucoes_na_busca']],
        ['Soluções na fronteira com o complemento', da_fronteira['solucoes_com_o_complemento']],
        ['Soluções novas, vindas do complemento', len(da_fronteira['solucoes_novas'])],
        ['Soluções da busca que saíram da fronteira',
         len(da_fronteira['solucoes_da_busca_que_sairam'])],
        ['Soluções da fronteira com origem na busca',
         sum(l['origem'] == 'busca' for l in fronteira)]], 'lr')

    tabelas['Verificações'] = md(
        ['Verificação', 'Situação', 'Detalhe'],
        [[v['verificacao'], v['situacao'], v['detalhe']] for v in verificacoes])
    return tabelas


def gravar_tabelas(resultados):
    """Grava p06_pequenas_tabelas.md a partir dos quatro arquivos do complemento e da busca."""
    resultados = Path(resultados)
    tabelas = tabelas_da_nota(
        ler_json(resultados / 'p06_pequenas_resumo.json'),
        _linhas_do_csv(resultados / 'p06_pequenas.csv'),
        _linhas_do_csv(resultados / 'p06_pequenas_fronteira.csv'),
        ler_json(resultados / 'p06_pequenas_verificacoes.json'),
        _linhas_do_csv(resultados / 'p06_avaliacoes.csv'))
    texto = ('<!-- Gerado por pequenas.py. Não editar: a nota COMPLEMENTO.md copia estas '
             'tabelas e um teste confere. -->\n\n'
             + '\n\n'.join(f'## {titulo}\n\n{tabela}' for titulo, tabela in tabelas.items())
             + '\n')
    (resultados / 'p06_pequenas_tabelas.md').write_text(texto, encoding='utf-8')
    return tabelas


def mostrar(resumo):
    print('\nO que as seleções pequenas mostram:')
    for quantos, d in resumo['por_quantidade'].items():
        limite = d['erro_abaixo_do_qual_a_quantidade_mudaria']
        print(f"  {quantos} atributo(s): {milhar(d['selecoes_medidas'])} medidas "
              f"({d['ja_avaliadas_na_busca']} já avaliadas na busca). Menor erro: "
              f"{br(d['menor_erro'])} ({d['selecao_de_menor_erro']}). "
              + ('' if limite is None else
                 f"Mudaria a quantidade abaixo de {br(limite, 6)}: "
                 f"{d['selecoes_mais_perto_do_ideal_que_a_escolhida_na_busca']} seleção(ões)."))
    antes, depois = resumo['escolhida_na_busca'], resumo['escolhida_com_o_complemento']
    print(f"\n  Escolhida na busca:          {antes['atributos']} atributo(s), erro "
          f"{br(antes['erro'])}, distância {br(antes['distancia_ao_ideal'])}")
    print(f"  Escolhida com o complemento: {depois['atributos']} atributo(s), erro "
          f"{br(depois['erro'])}, distância {br(depois['distancia_ao_ideal'])} "
          f"({depois['selecao']})")
    print('  A QUANTIDADE ESCOLHIDA MUDOU.' if resumo['a_quantidade_escolhida_mudou']
          else '  A quantidade escolhida continua a mesma.')


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument('--config', default=None, help='caminho do config.yaml')
    argumentos.add_argument('--modelo', default=None, help='classificador da busca')
    argumentos.add_argument('--tabelas', action='store_true',
                            help='só refaz as tabelas da nota, sem ler os datasets')
    opcoes = argumentos.parse_args()
    if opcoes.tabelas:
        config = configuracao.carregar(opcoes.config)
        modelo = opcoes.modelo or config.get('nsga2_1a_passada', {}).get(
            'modelo', carregar_o_passo().MODELO_PADRAO)
        gravar_tabelas(PASTA / 'resultados' / modelo)
        print(f"Tabelas refeitas em {PASTA / 'resultados' / modelo / 'p06_pequenas_tabelas.md'}")
        return
    *_, falhas = executar(opcoes.config, nome_do_modelo=opcoes.modelo)
    if falhas:
        raise SystemExit(f'{len(falhas)} verificação(ões) falharam. Veja a lista acima.')


if __name__ == '__main__':
    main()
