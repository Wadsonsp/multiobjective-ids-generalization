"""Passo 6 — NSGA-II, 1ª passada: qual é a quantidade ótima de atributos?

A 1ª passada procura a quantidade de atributos que vai para a 2ª passada. Ela não escolhe a
seleção final: na 2ª passada, com a quantidade fixa, a busca recomeça com os três objetivos.

Cada solução candidata é uma seleção de atributos, com pelo menos um. Os dois objetivos, os
dois a minimizar:

    erro                 1 - F1-macro com o dataset conhecido: o classificador é treinado no
                         cenário A (os três datasets) só com os atributos da seleção e medido
                         na validação de cada dataset; fica a média simples dos três
    número de atributos  quantos atributos a seleção tem

A fronteira são as soluções que nenhuma outra supera nos dois objetivos ao mesmo tempo, entre
todas as que a busca avaliou.

A regra de escolha, declarada antes de rodar: fica a solução da fronteira mais próxima do
ponto ideal (erro 0 e nenhum atributo), com os dois eixos de 0 a 1. No empate, a de menor
erro. A quantidade de atributos dessa solução é o resultado do passo.

O que é medido só como relatório, sem entrar na busca nem na regra de escolha:

    erro de generalização  das soluções da fronteira: os cenários B, C e D treinados com a
                           mesma seleção, cada um medido na validação do dataset que ele não
                           conhece
    tempo de inferência    de toda solução avaliada, medido como na linha de base

Antes da busca, o script confere a régua: com os 37 atributos marcados, o erro tem de ser o
da linha de base (Passo 5). Se não for, ele para.

O que este script lê: o treino balanceado (Passo 4) e a validação de cada dataset (Passo 3).
O teste não é lido: ele fica guardado para o fim do projeto.

Como rodar, a partir da raiz do projeto:
    python passos/p06_nsga2_1a_passada/executar.py --teste-rapido     (poucos minutos)
    python passos/p06_nsga2_1a_passada/executar.py                    (a busca inteira)

Se a execução for interrompida, é só rodar de novo o mesmo comando: as seleções já medidas
ficam guardadas a cada geração e não são treinadas de novo.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pymoo
import sklearn

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import configuracao, dados, metricas, modelos, selecao  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.cenarios import amostra_do_custo, ler  # noqa: E402
from ids.texto import br, milhar  # noqa: E402

PASTA = Path(__file__).resolve().parent
TREINO = 'p04_treino_balanceado'
DIVISAO = 'p03_divisao'
SAIDA = 'p06_nsga2_1a_passada'
LINHA_DE_BASE = 'p05_linha_de_base'

# Valores usados quando o config.yaml não traz a seção correspondente.
MODELO_PADRAO = 'arvore'
POPULACAO = 24
GERACOES = 100
CUSTO_PADRAO = {'registros': 65536, 'lote': 4096, 'aquecimentos': 2, 'repeticoes': 7}
TESTE_RAPIDO = {'populacao': 8, 'geracoes': 3, 'rotulo': '_teste_rapido'}
# Diferença aceita entre o erro com todos os atributos e o da linha de base. A conta é a
# mesma, com os mesmos dados e a mesma seed; a folga é só para o arredondamento do arquivo.
TOLERANCIA_DA_CONFERENCIA = 1e-9
PARCIAIS = 'avaliacoes_parciais.csv'


def enumerar(partes):
    """['a', 'b', 'c'] -> 'a, b e c'."""
    partes = list(partes)
    return partes[0] if len(partes) == 1 else ', '.join(partes[:-1]) + ' e ' + partes[-1]


def tantos(quantos, singular, plural=None):
    """tantos(1, 'atributo') -> '1 atributo'; tantos(3, 'atributo') -> '3 atributos'."""
    return f"{quantos} {singular if quantos == 1 else (plural or singular + 's')}"


# --------------------------------------------------------------------------------------
# 1. Seleções já medidas (para retomar uma execução interrompida)
# --------------------------------------------------------------------------------------
def impressao_digital(*vetores):
    """Um resumo curto do conteúdo: muda se qualquer número dos vetores mudar."""
    resumo = hashlib.sha256()
    for vetor in vetores:
        vetor = np.asarray(vetor)
        if vetor.dtype == object:          # nomes: viram texto antes de entrar na conta
            vetor = vetor.astype(str)
        resumo.update(memoryview(np.ascontiguousarray(vetor)).cast('B'))
    return resumo.hexdigest()[:16]


def assinatura(nome_do_modelo, seed, atributos, treino, validacoes, parametros_do_custo):
    """O que precisa ser igual para uma medida guardada continuar valendo.

    Inclui o conteúdo dos dados, e não só as contagens: um treino refeito com outro sorteio
    tem as mesmas contagens e outros registros.
    """
    X, y, _, origem = treino
    return {'modelo': nome_do_modelo, 'seed': seed, 'atributos': list(atributos),
            'parametros_do_modelo': {chave: valor for chave, valor in
                                     modelos.parametros(nome_do_modelo, seed).items()},
            'versao_do_scikit_learn': sklearn.__version__,
            'registros_no_treino': int(len(y)), 'ataques_no_treino': int(y.sum()),
            'treino': impressao_digital(X, y, origem),
            'validacoes': {d: [int(len(v[1])), int(v[1].sum()), impressao_digital(v[0], v[1])]
                           for d, v in validacoes.items()},
            'custo': dict(parametros_do_custo)}


def ler_parciais(pasta, assinatura_atual):
    """As medidas guardadas por uma execução anterior, se forem dos mesmos dados e modelo."""
    arquivo, marca = pasta / PARCIAIS, pasta / 'assinatura.json'
    if not (arquivo.exists() and marca.exists()):
        return {}
    if ler_json(marca) != assinatura_atual:
        print('  As medidas guardadas são de outra configuração e não serão usadas.', flush=True)
        return {}
    tabela = pd.read_csv(arquivo, dtype={'mascara': str, 'selecao': str},
                         keep_default_na=False, float_precision='round_trip')
    # Valores do Python puro (e não do numpy), para irem iguais para o JSON e para o CSV.
    return {linha['mascara']: {chave: valor.item() if hasattr(valor, 'item') else valor
                               for chave, valor in linha.items()}
            for linha in tabela.to_dict('records')}


def gravar_parciais(pasta, assinatura_atual, linhas):
    pasta.mkdir(parents=True, exist_ok=True)
    provisorio = pasta / (PARCIAIS + '.novo')
    salvar_csv(provisorio, linhas)
    provisorio.replace(pasta / PARCIAIS)  # troca de uma vez: o arquivo nunca fica pela metade
    # A assinatura vai depois das medidas. Se a execução cair entre as duas gravações, as
    # medidas novas ficam com a assinatura antiga e são ignoradas, em vez do contrário.
    salvar_json(pasta / 'assinatura.json', assinatura_atual)


# --------------------------------------------------------------------------------------
# 2. A busca
# --------------------------------------------------------------------------------------
class Busca:
    """Liga o NSGA-II ao avaliador e guarda cada seleção medida, na ordem em que apareceu."""

    def __init__(self, avaliador, atributos, guardadas, ao_gravar):
        self.avaliador = avaliador
        self.atributos = list(atributos)
        self.guardadas = dict(guardadas)   # medidas de uma execução anterior, por máscara
        self.ao_gravar = ao_gravar
        self.avaliadas = {}                # máscara -> linha, na ordem desta busca
        self.geracao = 1                   # a geração que está sendo avaliada agora
        self.geracoes = []
        self.inicio = time.perf_counter()

    def medir(self, mascara):
        """A medida de desempenho de uma seleção, sem número de ordem. Usa o que já existe."""
        chave = selecao.texto_da_mascara(mascara)
        if chave not in self.guardadas:
            medida = self.avaliador.desempenho(mascara)
            self.guardadas[chave] = {
                'atributos': int(np.sum(mascara)), **medida, 'mascara': chave,
                'selecao': ' '.join(a for a, marcado in zip(self.atributos, mascara) if marcado)}
        return self.guardadas[chave]

    def objetivos(self, mascara):
        """Os dois objetivos de uma seleção. É o que o NSGA-II chama."""
        chave = selecao.texto_da_mascara(mascara)
        if chave not in self.avaliadas:
            medida = {k: v for k, v in self.medir(mascara).items()
                      if k not in ('ordem', 'geracao')}
            self.avaliadas[chave] = {'ordem': len(self.avaliadas) + 1,
                                     'geracao': self.geracao, **medida}
        linha = self.avaliadas[chave]
        return linha['erro'], linha['atributos']

    def fim_da_geracao(self, geracao):
        linhas = list(self.avaliadas.values())
        self.geracao = geracao + 1
        if not linhas:   # só aconteceria se toda a população viesse sem atributo
            return
        fronteira = fronteira_de(linhas)
        escolhida = selecao.escolher(fronteira, len(self.atributos))
        self.geracoes.append({
            'geracao': geracao,
            'selecoes_novas': sum(1 for l in linhas if l['geracao'] == geracao),
            'selecoes_avaliadas': len(linhas),
            'solucoes_na_fronteira': len(fronteira),
            'menor_erro': min(l['erro'] for l in fronteira),
            'menor_quantidade_de_atributos': min(l['atributos'] for l in fronteira),
            'hipervolume': selecao.hipervolume([(l['erro'], l['atributos']) for l in fronteira],
                                               len(self.atributos)),
            'atributos_da_mais_proxima_do_ideal': escolhida['atributos'],
            'erro_da_mais_proxima_do_ideal': escolhida['erro'],
        })
        self.ao_gravar(list(self.guardadas.values()))
        minutos = (time.perf_counter() - self.inicio) / 60
        print(f"  geração {geracao}: {len(linhas)} seleções avaliadas, {len(fronteira)} na "
              f"fronteira, mais próxima do ideal com {tantos(escolhida['atributos'], 'atributo')} "
              f"e erro {br(escolhida['erro'])} ({br(minutos, 1)} min)", flush=True)


def fronteira_de(linhas):
    """As soluções não dominadas, em ordem crescente de atributos."""
    ficam = selecao.nao_dominadas([(l['erro'], l['atributos']) for l in linhas])
    return sorted((linhas[i] for i in ficam), key=lambda l: (l['atributos'], l['erro'], l['ordem']))


# --------------------------------------------------------------------------------------
# 3. Verificações
# --------------------------------------------------------------------------------------
def verificar(avaliadas, fronteira, escolhida, conferencia, resultado_da_busca, treino,
              validacoes, atributos, populacao, geracoes, passo3, passo4):
    itens = []

    def registrar(texto, passou, detalhe, falha_interrompe=True):
        situacao = 'ok' if passou else ('falhou' if falha_interrompe else 'atenção')
        itens.append({'verificacao': texto, 'situacao': situacao, 'detalhe': detalhe})

    _, y, _, _ = treino
    total = len(atributos)
    if passo4 is None:
        registrar('O treino é o do Passo 4', False, 'não encontrei o resumo do Passo 4',
                  falha_interrompe=False)
    else:
        registrar('O treino é o do Passo 4', len(y) == passo4['total_registros']
                  and int(y.sum()) == passo4['total_ataques'],
                  f'{len(y)} registros e {int(y.sum())} ataques')
    for apelido, (_, y_val, _) in validacoes.items():
        p3 = (passo3 or {}).get(apelido)
        if p3 is None:
            registrar(f'{apelido}: a validação é a do Passo 3', False,
                      'não encontrei o resumo do Passo 3', falha_interrompe=False)
        else:
            registrar(f'{apelido}: a validação é a do Passo 3',
                      (len(y_val), int(y_val.sum())) == (p3['validacao_registros'],
                                                         p3['validacao_ataques']),
                      f'{len(y_val)} registros e {int(y_val.sum())} ataques')
    if conferencia['erro_da_linha_de_base'] is None:
        registrar('Com todos os atributos, o erro é o da linha de base (Passo 5)', False,
                  'não encontrei o resumo do Passo 5', falha_interrompe=False)
    else:
        registrar('Com todos os atributos, o erro é o da linha de base (Passo 5)',
                  conferencia['confere'],
                  f"{br(conferencia['erro_com_todos_os_atributos'], 6)} aqui e "
                  f"{br(conferencia['erro_da_linha_de_base'], 6)} no Passo 5")

    registrar('Toda seleção avaliada tem pelo menos um atributo, e a contagem bate com a máscara',
              all(l['atributos'] >= 1 and l['atributos'] == l['mascara'].count('1')
                  and len(l['mascara']) == total for l in avaliadas),
              f'{len(avaliadas)} seleções')
    registrar('A busca avaliou no máximo população x gerações seleções',
              len(avaliadas) + resultado_da_busca['selecoes_sem_atributo']
              <= populacao * geracoes
              and resultado_da_busca['geracoes_rodadas'] == geracoes,
              f"{len(avaliadas)} seleções em {resultado_da_busca['geracoes_rodadas']} gerações; "
              f"{resultado_da_busca['selecoes_sem_atributo']} propostas sem atributo, descartadas")
    registrar('O erro de cada seleção é 1 menos a média do F1-macro dos datasets, e o F1-macro '
              'de cada dataset sai da matriz de confusão gravada',
              all(_erro_refeito(l, list(validacoes)) for l in avaliadas),
              f'{len(avaliadas)} seleções')
    registrar('Em toda medida, a matriz de confusão soma o total de registros da validação',
              all(sum(l[f'{c}_{d}'] for c in selecao.CONTAGENS) == len(v[1])
                  for l in avaliadas for d, v in validacoes.items()),
              f'{len(avaliadas) * len(validacoes)} medidas')

    # A fronteira, refeita aqui por outro caminho: comparação direta de cada par.
    def dominada(l):
        return any(o['erro'] <= l['erro'] and o['atributos'] <= l['atributos']
                   and (o['erro'] < l['erro'] or o['atributos'] < l['atributos'])
                   for o in avaliadas)

    na_fronteira = {l['mascara'] for l in fronteira}
    registrar('A fronteira tem todas as soluções não dominadas, e só elas',
              na_fronteira == {l['mascara'] for l in avaliadas if not dominada(l)},
              tantos(len(fronteira), 'solução', 'soluções'))
    # Não é falha: a população tem tamanho fixo, e o NSGA-II pode ter largado no caminho uma
    # solução que continuou não dominada. Por isso a fronteira usa todas as avaliadas.
    fora = [m for m in resultado_da_busca['resposta_do_nsga2'] if m not in na_fronteira]
    registrar('Toda solução da resposta do NSGA-II está na fronteira', not fora,
              f"{len(resultado_da_busca['resposta_do_nsga2'])} soluções na resposta do NSGA-II; "
              f"{len(fora)} delas são superadas por uma solução avaliada antes",
              falha_interrompe=False)
    distancias = {l['mascara']: selecao.distancia_ao_ideal(l['erro'], l['atributos'], total)
                  for l in fronteira}
    menor = min(distancias.values())
    registrar('A solução escolhida é a mais próxima do ponto ideal; no empate, a de menor erro',
              distancias[escolhida['mascara']] == menor
              and escolhida['erro'] == min(l['erro'] for l in fronteira
                                           if distancias[l['mascara']] == menor),
              f"{tantos(escolhida['atributos'], 'atributo')}, erro {br(escolhida['erro'])}, "
              f"distância {br(menor)}")
    registrar('Na fronteira, o erro de generalização é 1 menos a média do F1-macro com o dataset '
              'não conhecido, e cada matriz de confusão soma a validação do dataset',
              all(_erro_refeito(l, list(validacoes), '_nao_conhecido') for l in fronteira)
              and all(sum(l[f'{c}_nao_conhecido_{d}'] for c in selecao.CONTAGENS) == len(v[1])
                      for l in fronteira for d, v in validacoes.items()),
              tantos(len(fronteira), 'solução', 'soluções'))
    return itens


def _erro_refeito(linha, datasets, sufixo=''):
    """Refaz o erro de uma seleção a partir das matrizes de confusão gravadas."""
    por_dataset = [metricas.da_matriz(**{c: linha[f'{c}{sufixo}_{d}']
                                         for c in selecao.CONTAGENS})['f1_macro']
                   for d in datasets]
    return (all(abs(f1 - linha[f'f1_macro{sufixo}_{d}']) < 1e-12
                for f1, d in zip(por_dataset, datasets))
            and abs(1 - float(np.mean(por_dataset)) - linha[f'erro{sufixo}']) < 1e-12)


# --------------------------------------------------------------------------------------
# 4. Execução
# --------------------------------------------------------------------------------------
def mostrar(resumo, fronteira):
    escolhida, base = resumo['escolhida'], resumo['linha_de_base']
    print(f"\nFronteira: {tantos(len(fronteira), 'solução', 'soluções')}, entre "
          f"{resumo['busca']['selecoes_avaliadas']} seleções avaliadas")
    print(f"  {'atributos':>9}  {'erro':>6}  {'distância':>9}  {'erro de generalização':>21}")
    for l in fronteira:
        marca = '  <- escolhida' if l['escolhida'] else ''
        print(f"  {l['atributos']:>9}  {br(l['erro']):>6}  {br(l['distancia_ao_ideal']):>9}  "
              f"{br(l['erro_nao_conhecido']):>21}{marca}")
    print(f"\nQuantidade escolhida: {tantos(escolhida['atributos'], 'atributo')} (erro "
          f"{br(escolhida['erro'])}; erro de generalização, só relatório: "
          f"{br(escolhida['erro_nao_conhecido'])})")
    print(f"  atributos: {escolhida['selecao']}")
    if base['erro'] is not None:
        print(f"Linha de base: {base['atributos']} atributos, erro {br(base['erro'])}")


def executar(caminho_config=None, pasta=PASTA, nome_do_modelo=None, populacao=None,
             geracoes=None, rotulo='', resumo_do_passo5=None, resumo_do_passo3=None,
             resumo_do_passo4=None):
    inicio = time.perf_counter()
    pasta = Path(pasta)
    config = configuracao.carregar(caminho_config)
    da_passada = config.get('nsga2_1a_passada', {})
    nome_do_modelo = nome_do_modelo or da_passada.get('modelo', MODELO_PADRAO)
    populacao = populacao or da_passada.get('populacao', POPULACAO)
    geracoes = geracoes or da_passada.get('geracoes', GERACOES)
    parametros_do_custo = {**CUSTO_PADRAO, **config.get('custo', {})}
    titulo_do_modelo = modelos.MODELOS[nome_do_modelo]['titulo']
    atributos, _ = dados.descrever_colunas(config)
    pasta_dos_dados = Path(config['dados']['pasta'])
    datasets = list(config['datasets']['arquivos'])
    total = len(atributos)

    print('Lendo o treino balanceado e as validações...', flush=True)
    X, resto = ler(pasta_dos_dados / TREINO / 'treino.parquet', atributos,
                   extras=('ataque', 'tipo', 'dataset'))
    treino = (X, resto['ataque'].astype(bool), resto['tipo'], resto['dataset'])
    validacoes = {}
    for apelido in datasets:
        X_val, resto = ler(pasta_dos_dados / DIVISAO / apelido / 'validacao.parquet', atributos,
                           extras=('ataque', 'tipo'))
        validacoes[apelido] = (X_val, resto['ataque'].astype(bool), resto['tipo'])
    # A mesma amostra do tempo de inferência da linha de base: mesmos registros, mesma ordem.
    amostra = amostra_do_custo(validacoes, parametros_do_custo['registros'], config['seed'])
    do_tempo = {k: parametros_do_custo[k] for k in ('lote', 'aquecimentos', 'repeticoes')}
    avaliador = selecao.Avaliador(nome_do_modelo, config['seed'], treino, validacoes, amostra,
                                  do_tempo)

    pasta_das_parciais = pasta_dos_dados / SAIDA / f'{nome_do_modelo}{rotulo}'
    assinatura_atual = assinatura(nome_do_modelo, config['seed'], atributos, treino, validacoes,
                                  parametros_do_custo)
    guardadas = ler_parciais(pasta_das_parciais, assinatura_atual)
    if guardadas:
        print(f'  {len(guardadas)} seleções já medidas em uma execução anterior serão '
              'reaproveitadas.', flush=True)
    busca = Busca(avaliador, atributos, guardadas,
                  lambda linhas: gravar_parciais(pasta_das_parciais, assinatura_atual, linhas))

    # A régua, antes de gastar horas: com todos os atributos, o erro é o da linha de base?
    def resumo_de(caminho, padrao):
        caminho = Path(caminho or padrao)
        return ler_json(caminho) if caminho.exists() else None

    passo5 = resumo_de(resumo_do_passo5, PASTA.parent / LINHA_DE_BASE / 'resultados'
                       / nome_do_modelo / 'p05_resumo.json')
    print(f'Conferindo a régua com a linha de base ({total} atributos)...', flush=True)
    com_todos = busca.medir(np.ones(total, dtype=bool))
    erro_do_passo5 = passo5['objetivos']['desempenho']['erro_pelo_f1_macro'] if passo5 else None
    conferencia = {
        'erro_com_todos_os_atributos': com_todos['erro'],
        'erro_da_linha_de_base': erro_do_passo5,
        'confere': erro_do_passo5 is not None
        and abs(com_todos['erro'] - erro_do_passo5) <= TOLERANCIA_DA_CONFERENCIA,
    }
    if erro_do_passo5 is None:
        print('  Não encontrei o resumo do Passo 5: a conferência não foi feita.', flush=True)
    elif not conferencia['confere']:
        raise SystemExit(
            f"O erro com todos os atributos ({com_todos['erro']!r}) não é o da linha de base "
            f"({erro_do_passo5!r}). A busca não foi iniciada: é preciso entender a diferença "
            'antes.')
    else:
        print(f"  Confere: erro {br(com_todos['erro'])}.", flush=True)

    print(f'Buscando ({titulo_do_modelo}; população {populacao}, {geracoes} gerações, seed '
          f"{config['seed']})...", flush=True)
    resultado_da_busca = selecao.nsga2(busca.objetivos, total, populacao, geracoes,
                                       config['seed'], busca.fim_da_geracao)
    avaliadas = list(busca.avaliadas.values())
    fronteira = fronteira_de(avaliadas)
    escolhida = selecao.escolher(fronteira, total)

    print('Medindo o erro de generalização de cada solução da fronteira '
          f"({tantos(len(fronteira), 'solução', 'soluções')}; só relatório)...", flush=True)
    na_resposta = set(resultado_da_busca['resposta_do_nsga2'])
    tabela_da_fronteira = []
    for l in fronteira:
        mascara = selecao.mascara_do_texto(l['mascara'])
        medida = {k: v for k, v in l.items() if k not in ('mascara', 'selecao')}
        tabela_da_fronteira.append({
            **medida,
            'distancia_ao_ideal': selecao.distancia_ao_ideal(l['erro'], l['atributos'], total),
            'escolhida': l['mascara'] == escolhida['mascara'],
            'na_resposta_do_nsga2': l['mascara'] in na_resposta,
            **avaliador.generalizacao(mascara),
            'mascara': l['mascara'], 'selecao': l['selecao']})
    da_escolhida = next(l for l in tabela_da_fronteira if l['escolhida'])

    passo3 = resumo_de(resumo_do_passo3, PASTA.parent / 'p03_divisao_70_15_15'
                       / 'resultados' / 'p03_resumo.json')
    passo4 = resumo_de(resumo_do_passo4, PASTA.parent / 'p04_treino_balanceado'
                       / 'resultados' / 'p04_resumo.json')
    verificacoes = verificar(avaliadas, tabela_da_fronteira, da_escolhida, conferencia,
                             resultado_da_busca, treino, validacoes, atributos, populacao,
                             geracoes, passo3['datasets'] if passo3 else None, passo4)

    resumo = {
        'passo': 'NSGA-II, 1ª passada',
        'modelo': nome_do_modelo,
        'titulo_do_modelo': titulo_do_modelo,
        'configuracao_do_modelo': modelos.MODELOS[nome_do_modelo]['configuracao'],
        'parametros_do_modelo': modelos.parametros(nome_do_modelo, config['seed']),
        'versao_do_scikit_learn': sklearn.__version__,
        'versao_do_pymoo': pymoo.__version__,
        'seed': config['seed'],
        'atributos': total,
        'nomes_dos_atributos': list(atributos),
        'partes_lidas': 'treino balanceado (Passo 4) e validação (Passo 3); o teste não foi '
                        'lido',
        'objetivos': {
            'erro': '1 - F1-macro com o dataset conhecido: cenário A, média simples da '
                    'validação dos datasets',
            'atributos': 'número de atributos da seleção'},
        'regra_de_escolha': 'a solução da fronteira mais próxima do ponto ideal (erro 0 e '
                            'nenhum atributo), com os dois eixos de 0 a 1; no empate, a de '
                            'menor erro',
        'fronteira_o_que_e': 'as soluções não dominadas entre todas as seleções avaliadas na '
                             'busca',
        'so_relatorio': 'o erro de generalização (cenários B, C e D) e o tempo de inferência '
                        'não entram na busca nem na regra de escolha',
        'busca': {'populacao': populacao, 'geracoes': geracoes,
                  'operadores': resultado_da_busca['operadores'],
                  'selecoes_avaliadas': len(avaliadas),
                  'selecoes_sem_atributo_descartadas': resultado_da_busca['selecoes_sem_atributo'],
                  'solucoes_na_fronteira': len(fronteira),
                  'solucoes_na_resposta_do_nsga2': len(resultado_da_busca['resposta_do_nsga2']),
                  'modelos_treinados_nesta_execucao': avaliador.treinos,
                  'segundos': round(time.perf_counter() - inicio, 1)},
        'conferencia_com_a_linha_de_base': conferencia,
        'linha_de_base': {
            'atributos': total, 'erro': erro_do_passo5,
            'distancia_ao_ideal': None if erro_do_passo5 is None
            else selecao.distancia_ao_ideal(erro_do_passo5, total, total),
            'erro_de_generalizacao': passo5['objetivos']['generalizacao']['erro_pelo_f1_macro']
            if passo5 else None,
            'inferencia_mediana_us_no_passo5':
                passo5['objetivos']['custo']['inferencia_mediana_us'] if passo5 else None,
            'inferencia_mediana_us_aqui': com_todos.get('inferencia_mediana_us')},
        'escolhida': {k: da_escolhida[k] for k in (
            'atributos', 'erro', 'distancia_ao_ideal', 'erro_nao_conhecido', 'ordem', 'geracao',
            'selecao', 'mascara', *(c for c in ('inferencia_mediana_us', 'inferencia_minimo_us',
                                                'inferencia_maximo_us') if c in da_escolhida))},
    }
    resultados = pasta / 'resultados' / f'{nome_do_modelo}{rotulo}'
    salvar_json(resultados / 'p06_resumo.json', resumo)
    salvar_csv(resultados / 'p06_avaliacoes.csv', avaliadas)
    salvar_csv(resultados / 'p06_fronteira.csv', tabela_da_fronteira)
    salvar_csv(resultados / 'p06_geracoes.csv', busca.geracoes)
    salvar_json(resultados / 'p06_verificacoes.json', verificacoes)
    mostrar(resumo, tabela_da_fronteira)
    print('\nVerificações:')
    for item in verificacoes:
        print(f"  [{item['situacao']}] {item['verificacao']} ({item['detalhe']})")
    falhas = [item for item in verificacoes if item['situacao'] == 'falhou']
    print(f"\nResultados em {resultados}\nTempo total: "
          f"{br(resumo['busca']['segundos'] / 60, 1)} min; {milhar(avaliador.treinos)} modelos "
          'treinados nesta execução')
    return resumo, avaliadas, tabela_da_fronteira, verificacoes, falhas


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument('--config', default=None, help='caminho do config.yaml')
    argumentos.add_argument('--modelo', default=None,
                            help=f'classificador ({enumerar(modelos.MODELOS)})')
    argumentos.add_argument('--teste-rapido', action='store_true',
                            help=f"busca pequena (população {TESTE_RAPIDO['populacao']}, "
                                 f"{TESTE_RAPIDO['geracoes']} gerações), só para ver se tudo "
                                 'roda; grava em uma pasta separada')
    opcoes = argumentos.parse_args()
    extras = TESTE_RAPIDO if opcoes.teste_rapido else {}
    *_, falhas = executar(opcoes.config, nome_do_modelo=opcoes.modelo, **extras)
    if falhas:
        raise SystemExit(f'{len(falhas)} verificação(ões) falharam. Veja a lista acima.')


if __name__ == '__main__':
    main()
