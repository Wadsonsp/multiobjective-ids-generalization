"""Passo 7: mede todas as seleções de 1 atributo até a quantidade da linha de base (3).

A busca do NSGA-II avalia só uma parte das seleções possíveis. Esta medida avalia todas as de
1, de 2 e de 3 atributos: 37 + 666 + 7.770 = 8.473 seleções, com cada classificador. Cada
seleção é medida como na busca, pelo mesmo código (ids/selecao.py), com os mesmos dados, a
mesma seed e um processador: o erro com o dataset conhecido, o erro com o dataset não
conhecido, o tempo de treino e o tempo de inferência.

Para que serve:
  - de cada classificador fica conhecida a fronteira entre todas as seleções medidas, e não
    só entre as que a busca avaliou;
  - a busca (executar.py), quando roda depois com o mesmo classificador, usa estas medidas e
    não mede as seleções de novo;
  - as seleções de 1 e de 2 atributos ficam medidas desde já, sem um complemento depois.

Regras declaradas antes de rodar:
  - os classificadores são medidos um depois do outro, do mais rápido para o mais lento
    pela medida de tempo de 27/12/2026: LDA, regressão logística, árvore de decisão,
    XGBoost, MLP e LightGBM. Random Forest e Extra Trees não entram por padrão, porque
    levariam dias cada um; o kNN também não, porque a medida de tempo dele não terminou
    (decisão 33). Eles podem ser pedidos com --modelos;
  - dentro de cada quantidade de atributos, a ordem das seleções é sorteada com a seed do
    projeto, a mesma para todos os classificadores. O custo é tempo medido: com a ordem
    sorteada, uma mudança lenta nos tempos da máquina não se confunde com os atributos
    dentro de uma quantidade. Entre as quantidades e entre os classificadores, o que mostra
    uma mudança assim é a conferência da linha de base;
  - os divisores do custo são os tempos da linha de base (a árvore com os 3 atributos do
    Passo 6), medidos uma vez e gravados em resultados/p07_linha_de_base.json: os mesmos das
    buscas. Eles são conferidos, sem serem trocados, no começo de cada sessão, a cada 1.000
    seleções ou a cada hora (o que vier primeiro) e no fim de cada classificador;
  - cada tempo de cada seleção é medido uma vez, como na busca;
  - uma seleção que um classificador não consegue treinar fica registrada, com o erro que
    deu, e a medida segue; a verificação do fim acusa a falta. Com mais de 50 seleções assim,
    a medida desse classificador para, e a execução passa para o classificador seguinte;
  - este script não tira fronteira e não escolhe nada.

O conjunto de teste não é lido.

Como rodar, na máquina virtual:
    python passos/p07_nsga2_2a_passada/medida_completa.py
    python passos/p07_nsga2_2a_passada/medida_completa.py --modelos lda arvore
    python passos/p07_nsga2_2a_passada/medida_completa.py --teste-rapido

Se a execução for interrompida, o mesmo comando continua de onde parou: as medidas são
gravadas na pasta de dados a cada 2 minutos, e o que já foi medido não é medido de novo.

O custo é tempo medido. Por isso só uma execução do Passo 7 roda de cada vez (busca ou medida
completa), e nada mais pesado pode rodar na máquina enquanto isso. A trava é a mesma das
buscas.

Arquivos gravados em passos/p07_nsga2_2a_passada/resultados/:
    p07_linha_de_base.json                    os tempos e os erros da linha de base
    <modelo>/p07_completa.csv                 uma linha por seleção medida, na ordem sorteada
    <modelo>/p07_completa_resumo.json         a configuração e os números principais
    <modelo>/p07_completa_verificacoes.json   as conferências feitas no fim
    <modelo>/p07_completa_falhas.json         só se a medida do classificador parou: os erros
"""
import argparse
import importlib.util
import os
import shutil
import signal
import sys
import time
import traceback
from datetime import datetime
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

PASTA = Path(__file__).resolve().parent
RAIZ = PASTA.parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import custo, modelos, selecao  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.texto import br, milhar  # noqa: E402

PASSO6 = PASTA.parent / 'p06_nsga2_1a_passada'
MODELO_DA_LINHA_DE_BASE = 'arvore'
# Do mais rápido para o mais lento, pela medida de tempo de 27/12/2026 (p07_tempo_resumo.json).
CLASSIFICADORES = ('lda', 'regressao_logistica', 'arvore', 'xgboost', 'mlp', 'lightgbm')
GRAVAR_A_CADA_SEGUNDOS = 120     # as medidas vão para o disco de 2 em 2 minutos
CONFERIR_A_BASE_A_CADA = 1000    # de quantas em quantas seleções a linha de base é conferida
CONFERIR_A_BASE_A_CADA_SEGUNDOS = 3600   # ou depois deste tempo, o que vier primeiro
# Acima disto, a medida ocupou mais de um processador. O mesmo teto de medir_tempo.py.
TETO_DE_PROCESSADORES = 1.05
# Abaixo disto, o processo ficou parte do tempo esperando: a máquina pode ter estado ocupada
# com outra coisa. O valor é uma escolha minha; na medida de tempo de 27/12/2026 a menor
# ocupação foi de 0,97.
PISO_DE_PROCESSADORES = .95
DESVIO_DA_BASE = .10             # acima disto, o deslocamento dos tempos vira um aviso
FALHAS_TOLERADAS = 50            # seleções que não treinam; acima disto, o classificador para
TESTE_RAPIDO = {'por_quantidade': 2, 'rotulo': '_teste_rapido'}
TABELA, RESUMO, VERIFICACOES = 'p07_completa.csv', 'p07_completa_resumo.json', \
    'p07_completa_verificacoes.json'
FALHAS = 'p07_completa_falhas.json'
PARCIAIS, ANDAMENTO = 'avaliacoes_parciais.csv', 'andamento.json'
OBJETIVOS = ('erro', 'erro_nao_conhecido', 'custo')
TOLERANCIA = 1e-9
TOLERANCIA_COM_O_PASSO6 = 1e-12  # diferença aceita entre o erro daqui e o do Passo 6


def carregar(caminho, nome):
    """Um script de passo, carregado como módulo."""
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def agora():
    return datetime.now().isoformat(timespec='seconds')


class MuitasFalhas(Exception):
    """O classificador não conseguiu treinar com mais seleções do que o limite."""


# --------------------------------------------------------------------------------------
# 1. O que é medido, e em que ordem
# --------------------------------------------------------------------------------------
def selecoes_em_ordem(total, ate, seed, por_quantidade=None):
    """As máscaras, em texto, de 1 até `ate` atributos, na ordem em que são medidas.

    Primeiro todas as de 1 atributo, depois as de 2, e assim por diante. Dentro de cada
    quantidade a ordem é sorteada com a seed, e é a mesma em toda execução. Com
    `por_quantidade`, ficam só as primeiras de cada quantidade (teste rápido).
    """
    ordem = []
    for quantos in range(1, ate + 1):
        desta = []
        for marcados in combinations(range(total), quantos):
            mascara = np.zeros(total, dtype=bool)
            mascara[list(marcados)] = True
            desta.append(selecao.texto_da_mascara(mascara))
        sorteio = np.random.default_rng([seed, 7, quantos])
        desta = [desta[i] for i in sorteio.permutation(len(desta))]
        ordem.extend(desta if por_quantidade is None else desta[:por_quantidade])
    return ordem


def classificadores_pedidos(pedidos=None):
    """Os classificadores a medir, na ordem pedida, sem repetição."""
    pedidos = list(dict.fromkeys(CLASSIFICADORES if pedidos is None else pedidos))
    desconhecidos = [nome for nome in pedidos if nome not in modelos.MODELOS]
    if desconhecidos:
        raise SystemExit(f"Classificador desconhecido: {', '.join(desconhecidos)}. Disponíveis: "
                         f"{', '.join(modelos.MODELOS)}.")
    return pedidos


# --------------------------------------------------------------------------------------
# 2. A linha de base, conferida ao longo da medida
# --------------------------------------------------------------------------------------
def conferir_a_linha_de_base(avaliador_da_base, mascara, base, repeticoes, medidas_ate_aqui):
    """Mede de novo os tempos da linha de base e compara com os do começo. Não troca nada."""
    medidas = [avaliador_da_base.desempenho(mascara) for _ in range(repeticoes)]
    treino = float(np.median([m['segundos_de_treino'] for m in medidas]))
    inferencia = float(np.median([m['inferencia_mediana_us'] for m in medidas]))
    return {'quando': agora(), 'selecoes_medidas_ate_aqui': medidas_ate_aqui,
            'segundos_de_treino': treino, 'inferencia_mediana_us': inferencia,
            'treino_sobre_o_do_comeco': treino / base['segundos_de_treino'],
            'inferencia_sobre_a_do_comeco': inferencia / base['inferencia_mediana_us'],
            'o_erro_se_repetiu': all(m['erro'] == base['erro'] for m in medidas)}


# --------------------------------------------------------------------------------------
# 3. A gravação das medidas, para retomar uma execução interrompida
# --------------------------------------------------------------------------------------
def gravar_medidas(pasta, assinatura, guardadas, andamento):
    """Grava as medidas, o andamento e, por último, a assinatura.

    Cada arquivo é gravado ao lado e trocado de uma vez. A assinatura vai por último: se a
    execução cair no meio, as medidas novas ficam com a assinatura antiga e são ignoradas, em
    vez do contrário. Sem nenhuma medida não há o que retomar, e nada é gravado.
    """
    pasta = Path(pasta)
    linhas = list(guardadas.values())
    if not linhas:
        return
    pasta.mkdir(parents=True, exist_ok=True)
    colunas = list(dict.fromkeys(c for linha in linhas for c in linha))
    provisorio = pasta / (PARCIAIS + '.novo')
    salvar_csv(provisorio, linhas, colunas)
    with open(provisorio, 'rb') as arquivo:   # garante o conteúdo no disco antes da troca
        os.fsync(arquivo.fileno())
    provisorio.replace(pasta / PARCIAIS)
    salvar_json(pasta / ANDAMENTO, andamento)
    salvar_json(pasta / 'assinatura.json', assinatura)


def ler_medidas(passo6, pasta, assinatura, total):
    """As medidas e o andamento gravados por uma execução anterior, conferidos antes do uso.

    Um arquivo danificado (por uma queda do sistema no meio da gravação) faria a execução
    medir tudo o que falta e só quebrar no fim. Por isso a leitura para aqui, com o nome do
    arquivo, se alguma linha não tiver a forma de uma medida.
    """
    pasta = Path(pasta)
    try:
        guardadas = passo6.ler_parciais(pasta, assinatura)
        andamento = andamento_novo()
        if guardadas and (pasta / ANDAMENTO).exists():
            andamento = {**andamento, **ler_json(pasta / ANDAMENTO)}
    except Exception as erro:
        raise SystemExit(
            f'Não foi possível ler as medidas guardadas em {pasta} ({erro!r}). Nada foi medido. '
            'Se o arquivo ficou danificado por uma queda, apague essa pasta: as seleções desse '
            'classificador serão medidas de novo.') from erro
    numeros = ('erro', 'erro_nao_conhecido', 'segundos_de_treino', 'inferencia_mediana_us')
    for chave, medida in guardadas.items():
        boa = (isinstance(chave, str) and len(chave) == total and set(chave) <= {'0', '1'}
               and medida.get('atributos') == chave.count('1')
               and all(isinstance(medida.get(n), (int, float)) and not isinstance(medida.get(n), bool)
                       and np.isfinite(medida[n]) for n in numeros))
        if not boa:
            raise SystemExit(
                f'O arquivo {pasta / PARCIAIS} tem uma linha que não é uma medida (seleção '
                f'{chave!r}). Nada foi medido. Se o arquivo ficou danificado por uma queda, '
                'apague essa pasta: as seleções desse classificador serão medidas de novo.')
    return guardadas, andamento


def andamento_novo():
    return {'sessoes': [], 'conferencias_da_linha_de_base': [], 'falhas': {}}


# --------------------------------------------------------------------------------------
# 4. A medida de um classificador
# --------------------------------------------------------------------------------------
class Medida:
    """Mede, com um classificador, as seleções que faltam e guarda o andamento."""

    def __init__(self, nome, avaliador, avaliador_da_base, lido, base, ordem, pasta_das_medidas,
                 assinatura, guardadas, andamento, repeticoes_da_base,
                 gravar_a_cada=GRAVAR_A_CADA_SEGUNDOS, conferir_a_cada=CONFERIR_A_BASE_A_CADA,
                 conferir_a_cada_segundos=CONFERIR_A_BASE_A_CADA_SEGUNDOS):
        self.nome, self.titulo = nome, modelos.MODELOS[nome]['titulo']
        self.avaliador, self.avaliador_da_base = avaliador, avaliador_da_base
        self.lido, self.base, self.ordem = lido, base, ordem
        self.pasta_das_medidas, self.assinatura = Path(pasta_das_medidas), assinatura
        self.guardadas, self.andamento = guardadas, andamento
        self.repeticoes_da_base = repeticoes_da_base
        self.gravar_a_cada, self.conferir_a_cada = gravar_a_cada, conferir_a_cada
        self.conferir_a_cada_segundos = conferir_a_cada_segundos

    def faltam(self):
        return [m for m in self.ordem if m not in self.guardadas]

    def medidas(self):
        """Quantas das seleções pedidas já têm medida."""
        return sum(1 for m in self.ordem if m in self.guardadas)

    def conferir_a_base(self):
        conferencia = conferir_a_linha_de_base(
            self.avaliador_da_base, self.lido.mascara_da_base, self.base,
            self.repeticoes_da_base, self.medidas())
        self.andamento['conferencias_da_linha_de_base'].append(conferencia)
        print(f"  linha de base conferida com {milhar(conferencia['selecoes_medidas_ate_aqui'])} "
              f"seleções medidas: treino {br(conferencia['treino_sobre_o_do_comeco'], 2)} do "
              f"tempo do começo; inferência {br(conferencia['inferencia_sobre_a_do_comeco'], 2)}",
              flush=True)
        return conferencia

    def gravar(self):
        gravar_medidas(self.pasta_das_medidas, self.assinatura, self.guardadas, self.andamento)

    def medir_uma(self, chave):
        """As medidas de uma seleção, iguais às da busca, e a ocupação de processadores."""
        mascara = selecao.mascara_do_texto(chave)
        antes, antes_no_processador = time.perf_counter(), time.process_time()
        medida = {'atributos': int(mascara.sum()),
                  **self.avaliador.desempenho(mascara),
                  **self.avaliador.generalizacao(mascara),
                  'mascara': chave,
                  'selecao': ' '.join(a for a, marcado in zip(self.lido.atributos, mascara)
                                      if marcado)}
        return (medida, time.perf_counter() - antes,
                time.process_time() - antes_no_processador)

    def rodar(self):
        """Mede o que falta. Grava de tempos em tempos e sempre ao sair, mesmo com erro."""
        faltam = self.faltam()
        if not faltam:
            return
        sessao = {'iniciada_em': agora(), 'terminada_em': None, 'selecoes_medidas': 0,
                  'segundos_medindo': 0.0, 'segundos_de_processador': 0.0,
                  'maior_ocupacao_de_processadores': None,
                  'menor_ocupacao_de_processadores': None,
                  'selecoes_acima_do_teto': 0, 'selecoes_abaixo_do_piso': 0}
        self.andamento['sessoes'].append(sessao)
        print(f'{self.titulo}: {milhar(len(faltam))} seleções a medir, de '
              f'{milhar(len(self.ordem))}.', flush=True)
        self.conferir_a_base()
        ultima_gravacao = ultima_conferencia = time.perf_counter()
        desde_a_conferencia = 0
        try:
            for chave in faltam:
                try:
                    medida, segundos, no_processador = self.medir_uma(chave)
                except Exception as erro:   # o classificador não treinou com esta seleção
                    self.andamento['falhas'][chave] = {
                        'quando': agora(), 'erro': repr(erro),
                        'onde': traceback.format_exc(limit=-6)}
                    print(f'  {self.titulo} não mediu a seleção {chave}: {erro!r}', flush=True)
                    if len(self.andamento['falhas']) > FALHAS_TOLERADAS:
                        raise MuitasFalhas(
                            f'mais de {FALHAS_TOLERADAS} seleções não puderam ser medidas. A '
                            'medida deste classificador parou; é preciso entender o erro antes '
                            'de continuar') from erro
                    continue
                self.andamento['falhas'].pop(chave, None)
                self.guardadas[chave] = medida
                ocupacao = no_processador / segundos if segundos > 0 else None
                sessao['selecoes_medidas'] += 1
                sessao['segundos_medindo'] += segundos
                sessao['segundos_de_processador'] += no_processador
                if ocupacao is not None:
                    for chave_da_sessao, escolher in (('maior_ocupacao_de_processadores', max),
                                                      ('menor_ocupacao_de_processadores', min)):
                        anterior = sessao[chave_da_sessao]
                        sessao[chave_da_sessao] = (ocupacao if anterior is None
                                                   else escolher(ocupacao, anterior))
                    sessao['selecoes_acima_do_teto'] += ocupacao > TETO_DE_PROCESSADORES
                    sessao['selecoes_abaixo_do_piso'] += ocupacao < PISO_DE_PROCESSADORES
                desde_a_conferencia += 1
                if ((self.conferir_a_cada and desde_a_conferencia >= self.conferir_a_cada)
                        or (self.conferir_a_cada_segundos and time.perf_counter()
                            - ultima_conferencia >= self.conferir_a_cada_segundos)):
                    self.conferir_a_base()
                    ultima_conferencia, desde_a_conferencia = time.perf_counter(), 0
                if time.perf_counter() - ultima_gravacao >= self.gravar_a_cada:
                    self.gravar()
                    ultima_gravacao = time.perf_counter()
                    self.mostrar_o_andamento(sessao)
        finally:
            sessao['terminada_em'] = agora()
            self.gravar()

    def mostrar_o_andamento(self, sessao):
        medidas, total = self.medidas(), len(self.ordem)
        por_selecao = sessao['segundos_medindo'] / max(sessao['selecoes_medidas'], 1)
        horas = (total - medidas) * por_selecao / 3600
        print(f'  {self.titulo}: {milhar(medidas)} de {milhar(total)} seleções '
              f'({br(100 * medidas / total, 1)} %); {br(por_selecao, 2)} s por seleção; faltam '
              f'cerca de {br(horas, 1)} h para este classificador ({agora()})', flush=True)


def tabela_de(guardadas, ordem, base):
    """Uma linha por seleção medida, na ordem sorteada, com o custo."""
    linhas = []
    for chave in ordem:
        if chave in guardadas:
            medida = guardadas[chave]
            linhas.append({'ordem': len(linhas) + 1,
                           'custo': custo.custo_relativo(
                               medida['segundos_de_treino'], medida['inferencia_mediana_us'],
                               base['segundos_de_treino'], base['inferencia_mediana_us']),
                           **medida})
    return linhas


# --------------------------------------------------------------------------------------
# 5. Verificações
# --------------------------------------------------------------------------------------
def medidas_do_passo6(pasta_do_passo6):
    """O erro e as matrizes de confusão que o Passo 6 gravou para a árvore, por máscara."""
    import pandas as pd
    pasta = Path(pasta_do_passo6) / 'resultados' / MODELO_DA_LINHA_DE_BASE
    saida = {}
    for arquivo in ('p06_avaliacoes.csv', 'p06_pequenas.csv'):
        if (pasta / arquivo).exists():
            tabela = pd.read_csv(pasta / arquivo, dtype={'mascara': str},
                                 keep_default_na=False, float_precision='round_trip')
            for linha in tabela.to_dict('records'):
                saida.setdefault(linha['mascara'], linha)
    return saida


def verificar(nome, linhas, ordem, base, andamento, datasets, da_base_no_passo6, erro_refeito,
              do_passo6=None, outros_resumos=(), processadores=None):
    itens = []

    def item(verificacao, passou, detalhe, se_falhar='falhou'):
        itens.append({'verificacao': verificacao, 'situacao': 'ok' if passou else se_falhar,
                      'detalhe': detalhe})

    mascaras = [l['mascara'] for l in linhas]
    falhas = andamento['falhas']
    item('Todas as seleções pedidas foram medidas, cada uma uma vez, na ordem sorteada',
         mascaras == list(ordem) and len(set(mascaras)) == len(mascaras),
         f'{len(mascaras)} medidas de {len(ordem)} pedidas; {len(falhas)} que o classificador '
         'não conseguiu treinar')
    refazem = [bool(erro_refeito(l, datasets) and erro_refeito(l, datasets, '_nao_conhecido'))
               for l in linhas]
    item('Os dois erros de cada seleção se refazem pelas matrizes de confusão gravadas',
         all(refazem), f'{sum(refazem)} de {len(refazem)} seleções')
    refeitos = [abs(l['custo'] - custo.custo_relativo(
        l['segundos_de_treino'], l['inferencia_mediana_us'], base['segundos_de_treino'],
        base['inferencia_mediana_us'])) for l in linhas]
    item('O custo de cada seleção se refaz pelos dois tempos e pelos tempos da linha de base',
         bool(linhas) and max(refeitos) <= TOLERANCIA and all(l['custo'] > 0 for l in linhas),
         f'maior diferença: {max(refeitos, default=0):.2e}')
    item('O erro da linha de base é o da solução escolhida no Passo 6',
         abs(base['erro'] - da_base_no_passo6['erro']) <= TOLERANCIA
         and abs(base['erro_nao_conhecido'] - da_base_no_passo6['erro_nao_conhecido'])
         <= TOLERANCIA,
         f"erro {base['erro']!r} aqui e {da_base_no_passo6['erro']!r} no Passo 6; com o "
         f"dataset não conhecido, {base['erro_nao_conhecido']!r} e "
         f"{da_base_no_passo6['erro_nao_conhecido']!r}")
    if nome == MODELO_DA_LINHA_DE_BASE:
        # A árvore daqui é a do Passo 6: mesma configuração, mesma seed, mesmos dados.
        achada = next((l for l in linhas if l['mascara'] == da_base_no_passo6['mascara']), None)
        item('A seleção da linha de base, medida aqui com a árvore, tem os erros da linha de '
             'base',
             achada is None or all(abs(achada[k] - base[k]) <= TOLERANCIA
                                   for k in ('erro', 'erro_nao_conhecido')),
             'essa seleção não está entre as medidas' if achada is None
             else f"erro {achada['erro']!r} e {achada['erro_nao_conhecido']!r}; custo "
                  f"{achada['custo']:.3f} em uma medida")
        em_comum = [(l, do_passo6[l['mascara']]) for l in linhas
                    if do_passo6 and l['mascara'] in do_passo6]
        contagens = [f'{c}_{d}' for d in datasets for c in selecao.CONTAGENS]
        diferentes = [l['mascara'] for l, la in em_comum
                      if abs(l['erro'] - la['erro']) > TOLERANCIA_COM_O_PASSO6
                      or any(int(l[c]) != int(la[c]) for c in contagens)]
        item('As seleções que o Passo 6 também mediu com a árvore têm aqui o mesmo erro e as '
             'mesmas matrizes de confusão', bool(em_comum) and not diferentes,
             f'{len(em_comum)} seleções em comum; {len(diferentes)} diferentes')
    for caminho in outros_resumos:
        outro = ler_json(caminho)
        iguais = all(outro['linha_de_base'][k] == base[k]
                     for k in ('segundos_de_treino', 'inferencia_mediana_us'))
        de_que = 'da medida completa' if Path(caminho).name == RESUMO else 'da busca'
        item(f"Os tempos da linha de base são os mesmos {de_que} com "
             f"{outro['titulo_do_modelo']}", iguais,
             f"treino {base['segundos_de_treino']!r} s aqui e "
             f"{outro['linha_de_base']['segundos_de_treino']!r} s lá")
    conferencias = andamento['conferencias_da_linha_de_base']
    desvios = [abs(c[k] - 1) for c in conferencias
               for k in ('treino_sobre_o_do_comeco', 'inferencia_sobre_a_do_comeco')]
    # Não é erro: mostra quanto os tempos da máquina se deslocaram durante a medida.
    item(f'Os tempos da linha de base, conferidos ao longo da medida, ficaram a menos de '
         f'{100 * DESVIO_DA_BASE:.0f} % dos do começo',
         bool(desvios) and max(desvios) < DESVIO_DA_BASE,
         f'{len(conferencias)} conferências; maior deslocamento: '
         f'{br(100 * max(desvios, default=0), 1)} %', se_falhar='atenção')
    item('O erro da linha de base se repetiu em todas as conferências',
         all(c['o_erro_se_repetiu'] for c in conferencias), f'{len(conferencias)} conferências')
    nas_sessoes = sum(s['selecoes_medidas'] for s in andamento['sessoes'])
    # Se uma queda apagou o registro de uma sessão, a conta dos processadores fica incompleta.
    item('As sessões registradas somam as seleções medidas', nas_sessoes == len(linhas),
         f'{nas_sessoes} nas sessões e {len(linhas)} medidas', se_falhar='atenção')
    if processadores is not None:
        vale = (os.cpu_count() or 1) > 1
        total = processadores['no_total']
        detalhe = 'nenhuma seleção medida' if total is None else (
            f"tempo de processador ÷ tempo de relógio: {br(total)} no total; em uma seleção, "
            f"de {br(processadores['menor_em_uma_selecao'])} a "
            f"{br(processadores['maior_em_uma_selecao'])}; "
            f"{processadores['selecoes_acima_do_teto']} seleções acima de "
            f"{br(TETO_DE_PROCESSADORES, 2)} e {processadores['selecoes_abaixo_do_piso']} abaixo "
            f"de {br(PISO_DE_PROCESSADORES, 2)}")
        # Mais de um processador fere a regra da medida (decisão 34): é falha.
        item('A medida não ocupou mais de um processador',
             vale and total is not None and total <= TETO_DE_PROCESSADORES, detalhe,
             se_falhar=('falhou' if vale and total is not None else 'atenção') if vale
             else 'não se aplica: a máquina tem um processador só')
        # Bem abaixo de um processador, o processo esperou: é aviso, e não erro.
        item('O processo não ficou esperando: a máquina não estava ocupada com outra coisa',
             total is not None and total >= PISO_DE_PROCESSADORES, detalhe, se_falhar='atenção')
    return itens


def ocupacao_de_processadores(sessoes):
    relogio = sum(s['segundos_medindo'] for s in sessoes)
    maiores = [s['maior_ocupacao_de_processadores'] for s in sessoes
               if s.get('maior_ocupacao_de_processadores') is not None]
    menores = [s['menor_ocupacao_de_processadores'] for s in sessoes
               if s.get('menor_ocupacao_de_processadores') is not None]
    return {'no_total': (sum(s['segundos_de_processador'] for s in sessoes) / relogio
                         if relogio > 0 else None),
            'maior_em_uma_selecao': max(maiores) if maiores else None,
            'menor_em_uma_selecao': min(menores) if menores else None,
            'selecoes_acima_do_teto': sum(s['selecoes_acima_do_teto'] for s in sessoes),
            'selecoes_abaixo_do_piso': sum(s.get('selecoes_abaixo_do_piso', 0) for s in sessoes),
            'teto': TETO_DE_PROCESSADORES, 'piso': PISO_DE_PROCESSADORES}


def faixas_por_quantidade(linhas):
    """Em cada quantidade de atributos: quantas seleções, e o menor e o maior de cada objetivo."""
    saida = {}
    for quantos in sorted({l['atributos'] for l in linhas}):
        desta = [l for l in linhas if l['atributos'] == quantos]
        saida[str(quantos)] = {'selecoes': len(desta),
                               **{o: {'menor': min(l[o] for l in desta),
                                      'maior': max(l[o] for l in desta)} for o in OBJETIVOS}}
    return saida


# --------------------------------------------------------------------------------------
# 6. A execução
# --------------------------------------------------------------------------------------
def apagar_o_teste_rapido(busca, lido, resultados_da_passada, rotulo):
    """Apaga o que um teste rápido anterior deixou, para o teste de agora rodar de verdade.

    Só mexe em pastas e arquivos com o rótulo do teste rápido: os resultados e as medidas
    guardadas de cada classificador, da medida completa e da busca, e a linha de base do teste.
    """
    if rotulo != TESTE_RAPIDO['rotulo']:
        raise ValueError(f"Só o teste rápido pode ser apagado: o rótulo tem de ser "
                         f"{TESTE_RAPIDO['rotulo']!r}, e veio {rotulo!r}.")
    resultados_da_passada = Path(resultados_da_passada)
    sobras = [resultados_da_passada / f'p07_linha_de_base{rotulo}.json']
    for nome in modelos.MODELOS:
        sobras += [resultados_da_passada / f'{nome}{rotulo}',
                   busca.pasta_das_medidas_da_completa(lido, nome, rotulo),
                   lido.pasta_dos_dados / busca.SAIDA / f'{nome}{rotulo}']
    for sobra in sobras:
        if sobra.is_dir():
            shutil.rmtree(sobra)
        elif sobra.exists():
            sobra.unlink()


def executar(caminho_config=None, pasta=PASTA, classificadores=None, rotulo='',
             pasta_do_passo6=PASSO6, por_quantidade=None, repeticoes_da_base=None,
             gravar_a_cada=GRAVAR_A_CADA_SEGUNDOS, conferir_a_cada=CONFERIR_A_BASE_A_CADA,
             conferir_a_cada_segundos=CONFERIR_A_BASE_A_CADA_SEGUNDOS, recomecar=False):
    pasta = Path(pasta)
    classificadores = classificadores_pedidos(classificadores)
    if recomecar and rotulo != TESTE_RAPIDO['rotulo']:
        raise SystemExit('Só o teste rápido recomeça do zero. A medida de verdade nunca apaga '
                         'o que já mediu.')
    busca = carregar(PASTA / 'executar.py', 'p07_executar')
    with busca.Trava(pasta / 'resultados' / busca.TRAVA,
                     f"medida completa ({', '.join(classificadores)})"):
        return _executar(busca, caminho_config, pasta, classificadores, rotulo, pasta_do_passo6,
                         por_quantidade, repeticoes_da_base or busca.REPETICOES_DA_LINHA_DE_BASE,
                         gravar_a_cada, conferir_a_cada, conferir_a_cada_segundos, recomecar)


def _executar(busca, caminho_config, pasta, classificadores, rotulo, pasta_do_passo6,
              por_quantidade, repeticoes_da_base, gravar_a_cada, conferir_a_cada,
              conferir_a_cada_segundos, recomecar):
    passo6 = busca.carregar_o_passo6()
    lido = busca.preparar(caminho_config, pasta_do_passo6, passo6)
    resultados_da_passada = pasta / 'resultados'
    if recomecar:
        apagar_o_teste_rapido(busca, lido, resultados_da_passada, rotulo)
    ordem = selecoes_em_ordem(lido.total, lido.quantos, lido.seed, por_quantidade)
    por_quantos = {q: sum(1 for m in ordem if m.count('1') == q)
                   for q in range(1, lido.quantos + 1)}
    print(f"Seleções a medir com cada classificador: {milhar(len(ordem))} ("
          + ', '.join(f'{milhar(n)} de {q}' for q, n in por_quantos.items())
          + f" atributos), de {lido.total} atributos.", flush=True)
    mostrar_a_previsao(resultados_da_passada, classificadores, por_quantidade)

    # Antes de medir qualquer coisa: cada classificador pedido tem de poder ser criado, as
    # medidas guardadas têm de estar inteiras, e não pode haver busca já gravada com um
    # classificador que ainda tem seleção a medir (os números dela não seriam os daqui).
    preparados = {}
    for nome in classificadores:
        titulo = modelos.MODELOS[nome]['titulo']
        try:
            modelos.criar(nome, lido.seed)
            assinatura = busca.assinatura_da_completa(passo6, nome, lido)
        except Exception as erro:
            raise SystemExit(f'{titulo} não pôde ser criado nesta máquina ({erro!r}). Nada foi '
                             'medido.') from erro
        pasta_das_medidas = busca.pasta_das_medidas_da_completa(lido, nome, rotulo)
        guardadas, andamento = ler_medidas(passo6, pasta_das_medidas, assinatura, lido.total)
        da_busca = resultados_da_passada / f'{nome}{rotulo}' / busca.RESUMO_DA_BUSCA
        if da_busca.exists() and any(m not in guardadas for m in ordem):
            raise SystemExit(
                f'Já existe o resultado de uma busca com {titulo} ({da_busca}), e a medida '
                'completa desse classificador ainda tem seleções a medir. Os números dessa '
                'busca não seriam os da medida completa. Nada foi medido. Apague a pasta '
                f'{da_busca.parent} e rode de novo; a busca é refeita depois da medida completa.')
        preparados[nome] = (titulo, assinatura, pasta_das_medidas, guardadas, andamento)

    base, medida_agora = busca.obter_a_linha_de_base(passo6, lido, resultados_da_passada, rotulo,
                                                     repeticoes_da_base)
    avaliador_da_base = lido.avaliador_de(MODELO_DA_LINHA_DE_BASE)
    do_passo6 = medidas_do_passo6(pasta_do_passo6)
    resumos, todas_as_falhas = {}, []
    for nome in classificadores:
        titulo, assinatura, pasta_das_medidas, guardadas, andamento = preparados[nome]
        resultados = resultados_da_passada / f'{nome}{rotulo}'
        medida = Medida(nome, lido.avaliador_de(nome), avaliador_da_base, lido, base, ordem,
                        pasta_das_medidas, assinatura, guardadas, andamento, repeticoes_da_base,
                        gravar_a_cada, conferir_a_cada, conferir_a_cada_segundos)
        if not medida.faltam() and (resultados / RESUMO).exists() \
                and ler_json(resultados / RESUMO).get('selecoes_medidas') == len(ordem):
            print(f'{titulo}: as {milhar(len(ordem))} seleções já estavam medidas e gravadas.',
                  flush=True)
            resumos[nome] = ler_json(resultados / RESUMO)
            continue
        if guardadas:
            print(f'{titulo}: {milhar(medida.medidas())} seleções já medidas em uma execução '
                  'anterior serão reaproveitadas.', flush=True)
        try:
            medida.rodar()
        except MuitasFalhas as erro:
            # Este classificador para aqui, com os erros gravados; os seguintes são medidos.
            salvar_json(resultados / FALHAS, {
                'modelo': nome, 'titulo_do_modelo': titulo, 'quando': agora(),
                'o_que_houve': str(erro), 'selecoes_medidas': medida.medidas(),
                'selecoes_pedidas': len(ordem), 'falhas': andamento['falhas']})
            print(f'{titulo}: {erro}. Os erros estão em {resultados / FALHAS}. A execução segue '
                  'com o próximo classificador.', flush=True)
            todas_as_falhas.append((titulo, {'verificacao': f'A medida parou: {erro}',
                                             'situacao': 'falhou', 'detalhe': str(erro)}))
            continue
        (resultados / FALHAS).unlink(missing_ok=True)

        # Fim do classificador: a linha de base conferida mais uma vez, e os arquivos.
        medida.conferir_a_base()
        medida.gravar()
        linhas = tabela_de(guardadas, ordem, base)
        processadores = ocupacao_de_processadores(andamento['sessoes'])
        outros = [c for (arquivo, outro), c in
                  busca.resultados_que_usam_a_linha_de_base(resultados_da_passada, rotulo).items()
                  if (arquivo, outro) != (RESUMO, nome) and c.exists()]
        verificacoes = verificar(nome, linhas, ordem, base, andamento, lido.datasets,
                                 lido.da_base_no_passo6, passo6._erro_refeito, do_passo6, outros,
                                 processadores)
        resumo = {
            'passo': 'NSGA-II, 2ª passada: medida de todas as seleções de 1 atributo até a '
                     'quantidade da linha de base',
            'modelo': nome,
            'titulo_do_modelo': titulo,
            'configuracao_do_modelo': modelos.MODELOS[nome]['configuracao'],
            'parametros_do_modelo': modelos.parametros(nome, lido.seed),
            'maquina': busca.maquina(),
            'seed': lido.seed,
            'atributos': lido.total,
            'quantidades_de_atributos': list(por_quantos),
            'selecoes_pedidas': len(ordem),
            'selecoes_pedidas_por_quantidade': {str(q): n for q, n in por_quantos.items()},
            'selecoes_possiveis_por_quantidade': {str(q): comb(lido.total, q)
                                                  for q in por_quantos},
            'selecoes_medidas': len(linhas),
            'selecoes_que_nao_treinaram': andamento['falhas'],
            'nomes_dos_atributos': list(lido.atributos),
            'partes_lidas': 'treino balanceado (Passo 4) e validação (Passo 3); o teste não foi '
                            'lido',
            'objetivos': {
                'erro': '1 - F1-macro com o dataset conhecido: cenário A, média simples da '
                        'validação dos datasets',
                'erro_nao_conhecido': '1 - F1-macro com o dataset não conhecido: cenários com um '
                                      'dataset deixado de fora, média simples da validação deles',
                'custo': 'raiz de (tempo de treino do cenário A ÷ o da linha de base) × (tempo de '
                         'inferência ÷ o da linha de base); uma medida de cada tempo'},
            'ordem_das_medidas': 'da menor quantidade de atributos para a maior; dentro de cada '
                                 'quantidade, sorteada com a seed do projeto, a mesma para todos '
                                 'os classificadores',
            'linha_de_base': {
                'modelo': MODELO_DA_LINHA_DE_BASE,
                'selecao': lido.da_base_no_passo6['selecao'],
                'mascara': lido.da_base_no_passo6['mascara'],
                **{k: base[k] for k in ('erro', 'erro_nao_conhecido', 'segundos_de_treino',
                                        'inferencia_mediana_us', 'custo', 'repeticoes')},
                'medida_em': base.get('medida_em'),
                'medida_nesta_execucao': medida_agora,
                'conferencias': andamento['conferencias_da_linha_de_base']},
            'faixas_por_quantidade': faixas_por_quantidade(linhas),
            'sessoes': andamento['sessoes'],
            'segundos_medindo': sum(s['segundos_medindo'] for s in andamento['sessoes']),
            'processadores_ocupados': processadores,
            'terminada_em': agora(),
        }
        salvar_csv(resultados / TABELA, linhas,
                   list(dict.fromkeys(c for linha in linhas for c in linha)))
        salvar_json(resultados / VERIFICACOES, verificacoes)
        salvar_json(resultados / RESUMO, resumo)   # por último: marca o classificador como pronto
        resumos[nome] = resumo
        mostrar(resumo, verificacoes)
        todas_as_falhas += [(titulo, v) for v in verificacoes if v['situacao'] == 'falhou']

    print(f'\nMedida completa terminada em {agora()}. Resultados em {resultados_da_passada}')
    for titulo, falha in todas_as_falhas:
        print(f"  [falhou] {titulo}: {falha['verificacao']}")
    return resumos, todas_as_falhas


def mostrar_a_previsao(resultados_da_passada, classificadores, por_quantidade):
    """Quanto a medida deve durar, pela medida de tempo gravada. Só informa; nada depende disso."""
    arquivo = Path(resultados_da_passada) / 'p07_tempo_resumo.json'
    if por_quantidade is not None or not arquivo.exists():
        return
    por_classificador = ler_json(arquivo).get('por_classificador', {})
    horas = {nome: (por_classificador.get(nome, {}).get('horas_da_medida_completa') or {})
             .get('horas') for nome in classificadores}
    conhecidas = {nome: h for nome, h in horas.items() if h is not None}
    if conhecidas:
        print('Duração prevista pela medida de tempo: '
              + '; '.join(f"{modelos.MODELOS[nome]['titulo']} {br(h, 1)} h"
                          for nome, h in conhecidas.items())
              + f'. Soma: {br(sum(conhecidas.values()), 1)} h'
              + ('' if len(conhecidas) == len(horas) else ' (sem contar os que não têm previsão)')
              + '.', flush=True)


def mostrar(resumo, verificacoes):
    print(f"\n{resumo['titulo_do_modelo']}: {milhar(resumo['selecoes_medidas'])} seleções "
          f"medidas, de {milhar(resumo['selecoes_pedidas'])}, em "
          f"{br(resumo['segundos_medindo'] / 3600, 1)} h.")
    for quantos, faixa in resumo['faixas_por_quantidade'].items():
        print(f"  {quantos} atributo{'' if quantos == '1' else 's'}, "
              f"{milhar(faixa['selecoes'])} seleções: menor erro "
              f"{br(faixa['erro']['menor'])}; menor erro com o dataset não conhecido "
              f"{br(faixa['erro_nao_conhecido']['menor'])}; menor custo "
              f"{br(faixa['custo']['menor'])}")
    print('Verificações:')
    for item in verificacoes:
        print(f"  [{item['situacao']}] {item['verificacao']} ({item['detalhe']})")
    print('', flush=True)


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument('--config', default=None, help='caminho do config.yaml')
    argumentos.add_argument('--modelos', nargs='+', default=None, metavar='MODELO',
                            help='classificadores a medir, na ordem dada (padrão: '
                                 f"{' '.join(CLASSIFICADORES)})")
    argumentos.add_argument('--teste-rapido', action='store_true',
                            help=f"mede só {TESTE_RAPIDO['por_quantidade']} seleções de cada "
                                 'quantidade, para ver se tudo roda; grava em pastas separadas e '
                                 'apaga o que um teste rápido anterior deixou')
    opcoes = argumentos.parse_args()
    rapido = TESTE_RAPIDO if opcoes.teste_rapido else {}

    def parar(*_):   # um pedido de parada vira uma saída normal: as medidas são gravadas
        raise SystemExit('Execução interrompida por um pedido de parada. As medidas feitas '
                         'foram gravadas; o mesmo comando continua de onde parou.')
    signal.signal(signal.SIGTERM, parar)
    _, falhas = executar(opcoes.config, PASTA, opcoes.modelos, rapido.get('rotulo', ''),
                         por_quantidade=rapido.get('por_quantidade'), recomecar=bool(rapido))
    if falhas:
        raise SystemExit(f'{len(falhas)} verificação(ões) falharam: '
                         + '; '.join(f"{titulo}: {v['verificacao']}" for titulo, v in falhas))


if __name__ == '__main__':
    main()
