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

Para refazer só as figuras, as tabelas e as legendas, com os resultados já gravados (não lê os
datasets e não treina nada):
    python passos/p06_nsga2_1a_passada/executar.py --redesenhar
"""
import argparse
import hashlib
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pymoo
import sklearn

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import academico, configuracao, dados, metricas, modelos, selecao  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.cenarios import amostra_do_custo, ler  # noqa: E402
from ids.graficos import plt  # noqa: E402
from ids.texto import br, milhar, pct  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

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
SEM_MEDIDA = '—'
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
# 4. Figuras, tabelas e legendas, a partir dos arquivos gravados
# --------------------------------------------------------------------------------------
# Nada aqui treina ou lê os datasets: tudo sai de p06_resumo.json e dos CSV do passo. O estilo
# das figuras é o padrão acadêmico de ids/academico.py.
FIGURAS = {'fronteira': 'p06_a_fronteira',
           'generalizacao': 'p06_b_fronteira_e_generalizacao',
           'atributos': 'p06_c_atributos_da_fronteira',
           'andamento': 'p06_d_andamento_da_busca'}
# Desde 17/12/2026 o Passo 5 (o classificador com todos os atributos) é a "referência"; o nome
# "linha de base" ficou para a solução escolhida neste passo. Os arquivos gravados e os textos
# das verificações guardam o nome antigo.
REFERENCIA = 'referência com os {n} atributos'
GERACOES_DA_TABELA = (1, 10, 25, 50, 75, 100)
ATRIBUTOS_NA_TABELA = 5            # de cada ponta: onde o erro mais sobe e onde mais cai
MINIMO_DE_PARES = 10               # para um atributo entrar na comparação em pares
QUANTIDADES_PEQUENAS = (1, 2, 3, 4)
CRESCEU = 1e-12                    # aumento mínimo do HV (hipervolume) para contar como avanço
FAIXAS_DE_TAMANHO = ((1, 5), (6, 10), (11, None))   # None: sem limite de cima
DESLOCAMENTO_DAS_NOVAS = .22       # as seleções do complemento ficam à direita da coluna
PARTE_NA_JANELA = .995             # o gráfico da fronteira mostra pelo menos esta parte das seleções


def ler_resultados(resultados):
    """O que o passo gravou: resumo, seleções avaliadas, fronteira, gerações e verificações."""
    def tabela(nome):
        return pd.read_csv(resultados / nome, dtype={'mascara': str, 'selecao': str},
                           keep_default_na=False, float_precision='round_trip')

    return (ler_json(resultados / 'p06_resumo.json'), tabela('p06_avaliacoes.csv'),
            tabela('p06_fronteira.csv'), tabela('p06_geracoes.csv'),
            ler_json(resultados / 'p06_verificacoes.json'))


def ler_complemento(resultados):
    """As seleções novas do complemento (pequenas.py), ou None se ele ainda não rodou.

    O complemento mede todas as seleções de 1 e de 2 atributos. As que a busca já tinha
    avaliado estão em `p06_avaliacoes.csv`; aqui ficam só as outras.
    """
    caminho = Path(resultados) / 'p06_pequenas.csv'
    if not caminho.exists():
        return None
    tabela = pd.read_csv(caminho, dtype={'mascara': str, 'selecao': str}, keep_default_na=False,
                         float_precision='round_trip')
    return tabela[~tabela['ja_avaliada_na_busca'].astype(bool)].reset_index(drop=True)


def todas_as_avaliadas(avaliacoes, novas=None):
    """Erro e quantidade de tudo o que foi avaliado: a busca e, se houver, o complemento."""
    colunas = ['atributos', 'erro']
    if novas is None or not len(novas):
        return avaliacoes[colunas]
    return pd.concat([avaliacoes[colunas], novas[colunas]], ignore_index=True)


def pontos_da_fronteira(fronteira):
    """Um ponto por quantidade de atributos.

    Duas seleções diferentes podem estar na fronteira com a mesma quantidade e o mesmo erro.
    No gráfico elas são um ponto só. Fica a que a busca avaliou primeiro, que é também a que
    a regra de escolha prefere.
    """
    return (fronteira.sort_values(['atributos', 'ordem']).drop_duplicates('atributos')
            .reset_index(drop=True))


def tabela_dos_atributos(avaliacoes, fronteira, nomes, datasets):
    """O que acontece com o erro quando um atributo entra em uma seleção.

    Duas contas para cada atributo, as duas só com o que a busca avaliou:

    medianas  o erro mediano das seleções com o atributo e das seleções sem ele. As duas
              turmas diferem também nos outros atributos, então esta conta diz pouco.
    pares     só os pares de seleções avaliadas que são iguais em tudo, menos no atributo:
              uma tem o atributo e a outra não. A diferença de erro de cada par vem da
              presença do atributo: o treino é o mesmo, com a mesma seed. É a comparação
              mais limpa que os arquivos permitem,
              mas os pares não foram sorteados: são os que a busca encontrou.
    """
    marcas = np.array([[c == '1' for c in m] for m in avaliacoes['mascara']])
    da_fronteira = np.array([[c == '1' for c in m] for m in fronteira['mascara']])
    por_mascara = avaliacoes.set_index('mascara')
    linhas = []
    for j, nome in enumerate(nomes):
        com, sem = avaliacoes[marcas[:, j]], avaliacoes[~marcas[:, j]]
        com_ele = [m for m in com['mascara'] if m[:j] + '0' + m[j + 1:] in por_mascara.index]
        sem_ele = [m[:j] + '0' + m[j + 1:] for m in com_ele]
        do_par_com, do_par_sem = por_mascara.loc[com_ele], por_mascara.loc[sem_ele]
        diferenca = do_par_com['erro'].to_numpy() - do_par_sem['erro'].to_numpy()
        linha = {'atributo': nome, 'selecoes_com': len(com), 'selecoes_sem': len(sem),
                 'erro_mediano_com': com['erro'].median(), 'erro_mediano_sem': sem['erro'].median(),
                 'pares': len(com_ele), 'pares_com_erro_maior_com': int((diferenca > 0).sum()),
                 'diferenca_mediana_do_erro_nos_pares': float(np.median(diferenca))
                 if len(diferenca) else float('nan')}
        for d in datasets:
            linha[f'f1_macro_mediano_{d}_com'] = com[f'f1_macro_{d}'].median()
            linha[f'f1_macro_mediano_{d}_sem'] = sem[f'f1_macro_{d}'].median()
            if len(com_ele):
                linha[f'diferenca_mediana_do_f1_macro_{d}_nos_pares'] = float(np.median(
                    do_par_com[f'f1_macro_{d}'].to_numpy() - do_par_sem[f'f1_macro_{d}'].to_numpy()))
                linha[f'fp_mediano_{d}_nos_pares_com'] = float(do_par_com[f'fp_{d}'].median())
                linha[f'fp_mediano_{d}_nos_pares_sem'] = float(do_par_sem[f'fp_{d}'].median())
            else:
                linha.update({f'diferenca_mediana_do_f1_macro_{d}_nos_pares': float('nan'),
                              f'fp_mediano_{d}_nos_pares_com': float('nan'),
                              f'fp_mediano_{d}_nos_pares_sem': float('nan')})
        linha['solucoes_da_fronteira_com'] = int(da_fronteira[:, j].sum())
        linhas.append(linha)
    return (pd.DataFrame(linhas)
            .sort_values('diferenca_mediana_do_erro_nos_pares', ascending=False, kind='stable',
                         na_position='last').reset_index(drop=True))


def trocas_entre_empatadas(avaliacoes, fronteira, nomes):
    """Soluções da fronteira com a mesma quantidade e o mesmo erro, que diferem em dois atributos.

    Para cada dupla de atributos trocados (um no lugar do outro), conta em quantas seleções
    avaliadas a troca foi medida nas duas formas e em quantas o erro saiu idêntico.
    """
    duplas = set()
    for _, grupo in fronteira.groupby(['atributos', 'erro']):
        mascaras = list(grupo['mascara'])
        for a in range(len(mascaras)):
            for b in range(a + 1, len(mascaras)):
                diferentes = [j for j in range(len(nomes)) if mascaras[a][j] != mascaras[b][j]]
                if len(diferentes) == 2:
                    duplas.add(tuple(diferentes))
    por_mascara = avaliacoes.set_index('mascara')['erro']
    linhas = []
    for i, j in sorted(duplas):
        diferencas = []
        for m in avaliacoes['mascara']:
            if m[i] == '1' and m[j] == '0':
                trocada = list(m)
                trocada[i], trocada[j] = '0', '1'
                trocada = ''.join(trocada)
                if trocada in por_mascara.index:
                    diferencas.append(abs(por_mascara[m] - por_mascara[trocada]))
        linhas.append({'atributos': f'{nomes[i]} e {nomes[j]}', 'trocas': len(diferencas),
                       'com_erro_identico': sum(d == 0 for d in diferencas),
                       'maior_diferenca': max(diferencas, default=0.0)})
    return linhas


def escolha_com_outra_escala(fronteira, do_erro, dos_atributos):
    """A quantidade que a regra escolheria com os eixos em outra escala, com os mesmos desempates."""
    ordem = np.lexsort((fronteira['ordem'].to_numpy(), fronteira['erro'].to_numpy(),
                        np.hypot(do_erro, dos_atributos)))
    return int(fronteira['atributos'].to_numpy()[ordem[0]])


def janela_do_grafico(avaliacoes):
    """Até onde vai o gráfico da fronteira: (atributos, erro).

    No eixo dos atributos, até a maior quantidade avaliada. No eixo do erro, o menor múltiplo
    de 0,05 que deixa dentro do gráfico pelo menos PARTE_NA_JANELA das seleções avaliadas: as
    poucas seleções de erro muito alto achatariam a região da fronteira.
    """
    erros = avaliacoes['erro'].to_numpy()
    ate_erro = next(limite for limite in np.arange(1, 21) / 20
                    if (erros <= limite).mean() >= PARTE_NA_JANELA)
    return int(avaliacoes['atributos'].max()) + 1, float(ate_erro)


def marcos_da_busca(geracoes):
    """(última geração em que a quantidade escolhida mudou, última em que o HV cresceu)."""
    numero = geracoes['geracao'].to_numpy()
    mudou = np.flatnonzero(np.diff(geracoes['atributos_da_mais_proxima_do_ideal'].to_numpy()) != 0)
    cresceu = np.flatnonzero(np.diff(geracoes['hipervolume'].to_numpy()) > CRESCEU)
    return (int(numero[mudou[-1] + 1]) if len(mudou) else int(numero[0]),
            int(numero[cresceu[-1] + 1]) if len(cresceu) else int(numero[0]))


def fatos(resumo, avaliacoes, fronteira, geracoes, atributos=None, novas=None):
    """Os números derivados que as tabelas e as legendas usam, calculados em um lugar só."""
    base = resumo['linha_de_base']
    parou, avancou = marcos_da_busca(geracoes)
    todas = todas_as_avaliadas(avaliacoes, novas)
    ate_atributos, ate_erro = janela_do_grafico(todas)
    saida = {
        'melhores_que_a_linha_de_base': None if base['erro'] is None
        else int((avaliacoes['erro'] < base['erro']).sum()),
        'menor_quantidade_visitada': int(avaliacoes['atributos'].min()),
        'maior_quantidade_visitada': int(avaliacoes['atributos'].max()),
        'quantidades_na_fronteira': int(fronteira['atributos'].nunique()),
        'ultima_geracao_em_que_o_hv_cresceu': avancou,
        'ultima_geracao_em_que_a_quantidade_mudou': parou,
        # Correlação de postos (Spearman): 1 quando as duas medidas sobem sempre juntas.
        'tempo_e_atributos': float(avaliacoes['inferencia_mediana_us'].corr(
            avaliacoes['atributos'], method='spearman')),
        'tempo_e_folhas': float(avaliacoes['inferencia_mediana_us'].corr(
            avaliacoes['folhas'], method='spearman')),
        'janela': (ate_atributos, ate_erro),
        'fora_da_janela': int(((todas['atributos'] > ate_atributos)
                               | (todas['erro'] > ate_erro)).sum()),
        'novas_do_complemento': 0 if novas is None else len(novas),
    }
    # O atributo cuja presença mais aumenta o erro, na comparação em pares.
    if atributos is not None:
        candidatos = atributos[atributos['pares'] >= MINIMO_DE_PARES]
        if len(candidatos) and base['erro'] is not None:
            pior = candidatos.iloc[0]
            com = avaliacoes['mascara'].str[resumo['nomes_dos_atributos'].index(pior['atributo'])] == '1'
            saida['pior_atributo'] = {
                'nome': pior['atributo'],
                'com': int(com.sum()), 'sem': int((~com).sum()),
                'melhores_com': int((avaliacoes.loc[com, 'erro'] < base['erro']).sum()),
                'melhores_sem': int((avaliacoes.loc[~com, 'erro'] < base['erro']).sum())}
    return saida


# ---- figuras -------------------------------------------------------------------------
def _eixos_limpos(ax):
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)


def _virgula(casas):
    return FuncFormatter(lambda valor, _: br(valor, casas))


@academico.com_estilo
def figura_fronteira(avaliacoes, fronteira, resumo, pasta, novas=None):
    """Um painel só: as seleções avaliadas, a fronteira, a escolhida e a regra de escolha.

    A referência com todos os atributos ficaria longe, à direita; entra como uma linha
    horizontal na altura do erro dela. `novas`: as seleções que só o complemento avaliou;
    entram em outra cor, um pouco à direita da coluna, para não cobrir as da busca.
    """
    total, base, escolhida = resumo['atributos'], resumo['linha_de_base'], resumo['escolhida']
    pontos = pontos_da_fronteira(fronteira)
    com_complemento = novas is not None and len(novas) > 0
    ate_atributos, ate_erro = janela_do_grafico(todas_as_avaliadas(avaliacoes, novas))
    fig, ax = plt.subplots(figsize=(academico.LARGURA_DA_PAGINA, 10.4 * academico.CM))
    # Só as seleções que cabem no eixo do erro: uma seleção logo acima do limite apareceria
    # como um pedaço de ponto na borda. A legenda da figura diz quantas ficam de fora.
    dentro = avaliacoes[avaliacoes['erro'] <= ate_erro]
    ax.scatter(dentro['atributos'], dentro['erro'], s=7, color=academico.CINZA,
               linewidths=0, zorder=2,
               label=f'Avaliada pelo NSGA-II ({milhar(len(avaliacoes))})' if com_complemento
               else 'Seleção avaliada')
    if com_complemento:
        novas_dentro = novas[novas['erro'] <= ate_erro]
        ax.scatter(novas_dentro['atributos'] + DESLOCAMENTO_DAS_NOVAS, novas_dentro['erro'],
                   s=7, color=academico.AZUL_CLARO, linewidths=0, zorder=2,
                   label=f'Avaliada no complemento ({milhar(len(novas))})')
    ax.plot(pontos['atributos'], pontos['erro'], color=academico.AZUL_ESCURO, marker='o',
            markersize=4, linewidth=1, zorder=3, label='Fronteira')
    ax.scatter([escolhida['atributos']], [escolhida['erro']], marker='D', s=36,
               color=academico.DESTAQUE, edgecolor=academico.BORDA, linewidths=.6, zorder=5,
               label=f"Escolhida ({escolhida['atributos']} atributos)")
    if base['erro'] is not None:
        ax.axhline(base['erro'], color=academico.BORDA, linestyle='--', linewidth=.8, zorder=1,
                   label=f"Referência ({base['atributos']} atributos): erro de "
                         f"{br(base['erro'])}")
    # A regra de escolha, desenhada: todos os pontos desta curva estão à mesma distância do
    # ponto ideal que a solução escolhida. Nenhuma solução da fronteira fica do lado de dentro.
    distancia = escolhida['distancia_ao_ideal']
    erros = np.linspace(0, distancia, 300)
    ax.plot(total * np.sqrt(distancia ** 2 - erros ** 2), erros, color=academico.SEPARADOR,
            linestyle=':', linewidth=1, zorder=1, label='Mesma distância do ponto ideal')
    # Com o complemento, o título conta tudo o que foi avaliado, e a legenda separa as origens.
    ax.set_title('Busca da quantidade de atributos: '
                 + (f'{milhar(len(avaliacoes) + len(novas))} seleções avaliadas' if com_complemento
                    else f'{milhar(len(avaliacoes))} seleções avaliadas pelo NSGA-II'), pad=8)
    ax.set_xlim(0, ate_atributos + .5)
    ax.set_ylim(0, ate_erro)
    ax.set_xlabel('Número de atributos')
    ax.set_ylabel('Erro (1 − F1-macro)')
    _eixos_limpos(ax)
    # Os dois valores da solução escolhida entram nos eixos, em negrito e na cor dela, com uma
    # linha fina do ponto até cada eixo. No eixo do erro, o valor dela vai com três casas.
    k, erro = escolhida['atributos'], escolhida['erro']
    ax.plot([k, k, 0], [0, erro, erro], color=academico.DESTAQUE, linewidth=.6, zorder=1.5)
    ax.set_xticks(sorted({*range(0, ate_atributos + 1, 5), k}))
    ax.set_xticks(range(0, ate_atributos + 1), minor=True)
    ax.set_yticks(sorted({*(round(v, 2) for v in np.arange(0, ate_erro + .001, .05)), erro}))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda valor, _: br(valor, 3) if valor == erro else br(valor, 2)))
    for eixo, valor in ((ax.xaxis, k), (ax.yaxis, erro)):
        # A posição de cada marca só é gravada nela quando a figura é desenhada; por isso as
        # posições vêm do eixo, na mesma ordem das marcas.
        for posicao, marca in zip(eixo.get_majorticklocs(), eixo.get_major_ticks()):
            if posicao == valor:
                marca.label1.set_fontweight('bold')
                marca.label1.set_color(academico.DESTAQUE)
                # A linha de grade deste valor sairia fora do passo das outras.
                marca.gridline.set_visible(valor in range(0, ate_atributos + 1, 5))
    ax.legend(loc='upper right', frameon=False, handletextpad=.5, borderaxespad=.2)
    return academico.salvar(fig, pasta, FIGURAS['fronteira'])


@academico.com_estilo
def figura_fronteira_e_generalizacao(fronteira, resumo, pasta):
    """Os dois erros de cada quantidade da fronteira: o da busca e o do relatório."""
    base, escolhida = resumo['linha_de_base'], resumo['escolhida']
    pontos = pontos_da_fronteira(fronteira)
    fig, ax = plt.subplots(figsize=(academico.LARGURA_DA_PAGINA, 7.2 * academico.CM))
    series = (('erro', 'erro', academico.AZUL_ESCURO, 'o', 'Erro de desempenho (usado na busca)'),
              ('erro_nao_conhecido', 'erro_de_generalizacao', academico.AZUL_MEDIO, 's',
               'Erro de generalização (só relatório)'))
    for coluna, da_base, cor, marcador, rotulo in series:
        ax.plot(pontos['atributos'], pontos[coluna], color=cor, marker=marcador, markersize=4,
                linewidth=1, zorder=3, label=rotulo)
        if base[da_base] is not None:
            ax.axhline(base[da_base], color=cor, linestyle='--', linewidth=.8, zorder=2,
                       label=f"Referência ({base['atributos']} atributos): "
                             + ('desempenho' if coluna == 'erro' else 'generalização'))
        ax.scatter([escolhida['atributos']], [escolhida[coluna]], marker='D', s=34,
                   color=academico.DESTAQUE, edgecolor=academico.BORDA, linewidths=.6, zorder=5,
                   label='Quantidade escolhida' if coluna == 'erro' else None)
    ax.set_xlabel('Número de atributos da solução da fronteira')
    ax.set_ylabel('Erro (1 − F1-macro)')
    ax.set_xticks(pontos['atributos'])
    ax.set_xlim(pontos['atributos'].min() - .5, pontos['atributos'].max() + .5)
    ax.set_ylim(0, np.ceil(max(pontos['erro_nao_conhecido'].max(),
                               base['erro_de_generalizacao'] or 0) * 10 + .5) / 10)
    ax.yaxis.set_major_formatter(_virgula(1))
    _eixos_limpos(ax)
    # Legenda: cada série ao lado da sua referência, que tem a mesma cor e é tracejada.
    entradas, rotulos = ax.get_legend_handles_labels()
    ordem = [i for i in (0, 1, 3, 4, 2) if i < len(entradas)]
    fig.legend([entradas[i] for i in ordem], [rotulos[i] for i in ordem],
               loc='outside upper center', ncol=3, frameon=False, columnspacing=1.6,
               handletextpad=.5)
    return academico.salvar(fig, pasta, FIGURAS['generalizacao'])


@academico.com_estilo
def figura_atributos_da_fronteira(fronteira, resumo, pasta):
    """Quais atributos cada solução da fronteira usa. A coluna em vermelho é a escolhida."""
    nomes = resumo['nomes_dos_atributos']
    marcas = np.array([[c == '1' for c in m] for m in fronteira['mascara']])
    # Só os atributos que aparecem na fronteira, dos mais usados para os menos usados.
    usados = sorted(np.flatnonzero(marcas.any(axis=0)), key=lambda j: (-marcas[:, j].sum(), j))
    matriz = marcas[:, usados].T.astype(int)
    matriz[:, (fronteira['mascara'] == resumo['escolhida']['mascara']).to_numpy()] *= 2
    fig, ax = plt.subplots(figsize=(academico.LARGURA_DA_PAGINA,
                                    (2.2 + .52 * len(usados)) * academico.CM))
    ax.imshow(matriz, cmap=ListedColormap(['white', academico.AZUL_MEDIO, academico.DESTAQUE]),
              vmin=0, vmax=2, aspect='auto')
    ax.set_xticks(range(len(fronteira)))
    ax.set_xticklabels(fronteira['atributos'])
    ax.set_yticks(range(len(usados)))
    ax.set_yticklabels([nomes[j] for j in usados])
    ax.set_xlabel('Soluções da fronteira, pelo número de atributos')
    # Linhas finas entre as células.
    ax.set_xticks(np.arange(-.5, len(fronteira)), minor=True)
    ax.set_yticks(np.arange(-.5, len(usados)), minor=True)
    ax.grid(which='minor', color=academico.GRADE, linestyle='-', linewidth=.5)
    ax.tick_params(which='both', length=0)
    fig.legend([Patch(facecolor=academico.AZUL_MEDIO, edgecolor=academico.BORDA, linewidth=.6),
                Patch(facecolor=academico.DESTAQUE, edgecolor=academico.BORDA, linewidth=.6)],
               ['Atributo usado pela solução', 'Atributo usado pela solução escolhida'],
               loc='outside upper center', ncol=2, frameon=False)
    return academico.salvar(fig, pasta, FIGURAS['atributos'])


@academico.com_estilo
def figura_andamento(geracoes, pasta):
    """Um painel só: o HV (hipervolume) da fronteira e a quantidade escolhida, pelas gerações.

    As duas curvas olham a mesma fronteira: o HV mede a fronteira inteira (eixo da esquerda)
    e a quantidade é a da solução mais próxima do ponto ideal (eixo da direita). Juntas, com
    o mesmo eixo das gerações, mostram quando cada uma parou de mudar.
    """
    parou, avancou = marcos_da_busca(geracoes)
    ultima = int(geracoes['geracao'].max())
    hv, da_regra = geracoes['hipervolume'], geracoes['atributos_da_mais_proxima_do_ideal']
    azul, vermelho = academico.AZUL_ESCURO, academico.DESTAQUE
    fig, ax = plt.subplots(figsize=(academico.LARGURA_DA_PAGINA, 8.6 * academico.CM))
    direita = ax.twinx()
    ax.plot(geracoes['geracao'], hv, color=azul, linewidth=1.3, zorder=3)
    direita.step(geracoes['geracao'], da_regra, where='post', color=vermelho, linewidth=1.3,
                 zorder=3)
    ax.set_title(f'Andamento da busca do NSGA-II em {ultima} gerações', pad=8)
    ax.set_xlabel('Geração')
    ax.set_ylabel('HV (hipervolume) da fronteira', color=azul)
    direita.set_ylabel('Quantidade de atributos da solução escolhida', color=vermelho)
    ax.set_xlim(0, ultima * 1.02)

    # Os dois eixos verticais têm o mesmo número de marcas, na mesma altura: assim as linhas
    # da grade valem para os dois.
    partes = 5
    piso = np.floor(hv.min() * 10) / 10
    comuns_do_hv = np.linspace(piso, 1, partes + 1)
    passo = int(np.ceil((da_regra.max() + 1) / partes))
    ax.set_ylim(piso, 1)
    direita.set_ylim(0, passo * partes)
    direita.set_yticks(range(0, passo * partes + 1, passo))
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    direita.grid(False)
    ax.spines['top'].set_visible(False)
    direita.spines['top'].set_visible(False)
    ax.tick_params(axis='y', colors=azul)
    direita.tick_params(axis='y', colors=vermelho)

    # Os valores fundamentais entram nos eixos, em negrito: as duas gerações, o HV final e a
    # quantidade final. Uma marca comum colada em um deles perde o número (o traço fica).
    marcos = sorted({parou, avancou})
    comuns = [g for g in np.arange(0, ultima + 1, max(ultima // 4, 1))
              if all(abs(g - m) > .05 * ultima for m in marcos)]
    ax.set_xticks(sorted({*map(int, comuns), *marcos}))
    hv_final, quantidade_final = float(hv.iloc[-1]), int(da_regra.iloc[-1])
    ax.set_yticks(sorted({*comuns_do_hv, hv_final}))
    colado = (1 - piso) * .06
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda valor, _: br(valor, 3) if valor == hv_final
        else '' if abs(valor - hv_final) < colado else br(valor, 1)))
    if quantidade_final not in direita.get_yticks():
        direita.set_yticks(sorted({*direita.get_yticks(), quantidade_final}))
    for eixo, valores in ((ax.xaxis, marcos), (ax.yaxis, [hv_final]),
                          (direita.yaxis, [quantidade_final])):
        for posicao, marca in zip(eixo.get_majorticklocs(), eixo.get_major_ticks()):
            if posicao in valores:
                for rotulo in (marca.label1, marca.label2):
                    rotulo.set_fontweight('bold')
                if eixo is ax.yaxis:
                    marca.gridline.set_visible(False)
    # As duas gerações atravessam o gráfico. O texto de cada uma fica entre as duas curvas, à
    # esquerda da linha, sem encostar nela.
    meio = piso + (1 - piso) * .5
    for geracao, texto in ((parou, 'última mudança\nda quantidade'),
                           (avancou, 'último avanço do\nHV (hipervolume)')):
        ax.axvline(geracao, color=academico.SEPARADOR, linestyle=':', linewidth=.9, zorder=1)
        ax.annotate(texto, (geracao, meio), xytext=(-5, 0), textcoords='offset points',
                    ha='right', va='center', fontsize=8, color=academico.TEXTO_SECUNDARIO)
    return academico.salvar(fig, pasta, FIGURAS['andamento'])


# ---- tabelas -------------------------------------------------------------------------
def inteiro(valor):
    """Arredonda para o inteiro mais próximo; o meio (,5) vai sempre para cima."""
    return int(np.floor(valor + .5))


def _cenario_com_todos(passo5):
    return next(c for c in passo5['cenarios'] if not c['fica_de_fora'])


def tabelas_da_nota(resumo, avaliacoes, fronteira, geracoes, verificacoes, atributos,
                    passo5=None, metricas_do_passo5=None):
    """As tabelas da nota, em Markdown, na ordem em que aparecem. Devolve {título: tabela}."""
    md = academico.tabela_simples_markdown
    base, escolhida, busca = resumo['linha_de_base'], resumo['escolhida'], resumo['busca']
    datasets = [c[len('f1_macro_'):] for c in avaliacoes.columns
                if c.startswith('f1_macro_') and 'nao_conhecido' not in c]
    f = fatos(resumo, avaliacoes, fronteira, geracoes, atributos)
    total = len(avaliacoes)
    n = resumo['atributos']
    tabelas = {}

    linhas = [['Seleções avaliadas', milhar(total)],
              ['Propostas sem nenhum atributo, descartadas',
               milhar(busca['selecoes_sem_atributo_descartadas'])],
              ['Menor quantidade de atributos avaliada', f['menor_quantidade_visitada']],
              ['Maior quantidade de atributos avaliada', f['maior_quantidade_visitada']]]
    if f['melhores_que_a_linha_de_base'] is not None:
        linhas.append([f"Seleções com erro menor que o da {REFERENCIA.format(n=n)} "
                       f"({br(base['erro'])})",
                       f"{milhar(f['melhores_que_a_linha_de_base'])} "
                       f"({pct(f['melhores_que_a_linha_de_base'], total)})"])
    if 'pior_atributo' in f:
        pior = f['pior_atributo']
        linhas += [[f"Seleções com {pior['nome']} e erro menor que o da "
                    f"{REFERENCIA.format(n=n)}",
                    f"{milhar(pior['melhores_com'])} de {milhar(pior['com'])} "
                    f"({pct(pior['melhores_com'], pior['com'])})"],
                   [f"Seleções sem {pior['nome']} e erro menor que o da "
                    f"{REFERENCIA.format(n=n)}",
                    f"{milhar(pior['melhores_sem'])} de {milhar(pior['sem'])} "
                    f"({pct(pior['melhores_sem'], pior['sem'])})"]]
    linhas += [['Soluções na fronteira', len(fronteira)],
               ['Quantidades de atributos diferentes na fronteira', f['quantidades_na_fronteira']],
               ['Soluções na resposta do NSGA-II', busca['solucoes_na_resposta_do_nsga2']],
               ['Última geração em que a quantidade escolhida pela regra mudou',
                f['ultima_geracao_em_que_a_quantidade_mudou']],
               ['Última geração em que o HV (hipervolume) cresceu',
                f['ultima_geracao_em_que_o_hv_cresceu']],
               ['Tempo da execução', f"{br(busca['segundos'] / 60, 1)} min"],
               ['Versões', f"scikit-learn {resumo['versao_do_scikit_learn']} e pymoo "
                           f"{resumo['versao_do_pymoo']}"]]
    tabelas['A busca'] = md(['Item', 'Valor'], linhas, 'lr')

    tabelas['A fronteira'] = md(
        ['Atributos', 'Erro', 'Distância ao ponto ideal', 'Escolhida',
         'Erro de generalização (relatório)', 'Tempo de inferência (µs)', 'Folhas', 'Seleção'],
        [[l['atributos'], br(l['erro']), br(l['distancia_ao_ideal']),
          'sim' if l['escolhida'] else '', br(l['erro_nao_conhecido']),
          br(l['inferencia_mediana_us']), milhar(l['folhas']), l['selecao'].replace(' ', ', ')]
         for _, l in fronteira.iterrows()], 'rrrlrrrl')

    da_escolhida = fronteira[fronteira['escolhida']].iloc[0]
    linhas = [['Atributos', base['atributos'], escolhida['atributos']],
              ['Erro (1 − F1-macro com o dataset conhecido)', br(base['erro']),
               br(escolhida['erro'])]]
    if metricas_do_passo5 is not None:
        do_a = metricas_do_passo5[(metricas_do_passo5['parte'] == 'validacao')
                                  & (metricas_do_passo5['cenario'] == 'A')].set_index('dataset')
        linhas += [[f'F1-macro no {d}', br(do_a.loc[d, 'f1_macro']),
                    br(da_escolhida[f'f1_macro_{d}'])] for d in datasets]
    linhas += [['Erro de generalização (relatório)', br(base['erro_de_generalizacao']),
                br(escolhida['erro_nao_conhecido'])],
               ['Tempo de inferência (µs por registro), medido neste passo',
                br(base['inferencia_mediana_us_aqui']), br(escolhida['inferencia_mediana_us'])]]
    if passo5 is not None:
        linhas.append(['Folhas da árvore', milhar(_cenario_com_todos(passo5)['folhas']),
                       milhar(da_escolhida['folhas'])])
    tabelas[f'A solução escolhida e a {REFERENCIA.format(n=n)}'] = md(
        ['Medida', f'Referência ({n} atributos)', 'Escolhida'], linhas, 'lrr')

    # Com o dataset não conhecido: os dois recalls (média dos datasets) e, por dataset, a soma
    # dos dois. Uma resposta que não olha o registro tem soma 1; abaixo disso, o modelo separa
    # as classes pior do que ela.
    def soma_dos_recalls(l, d):
        vp, fn, vn, fp = (l[f'{c}_nao_conhecido_{d}'] for c in selecao.CONTAGENS)
        return vp / (vp + fn) + vn / (vn + fp)

    somas = [[soma_dos_recalls(l, d) for d in datasets] for _, l in fronteira.iterrows()]
    abaixo = sum(valor < 1 for linha in somas for valor in linha)
    linhas = []
    if passo5 is not None and metricas_do_passo5 is not None:
        fora = metricas_do_passo5[(metricas_do_passo5['parte'] == 'validacao')
                                  & ~metricas_do_passo5['no_treino'].astype(bool)].set_index(
            'dataset')
        da_base = passo5['objetivos']['generalizacao']
        linhas.append([f"Referência ({passo5['atributos']} atributos)", '',
                       br(da_base['erro_pelo_f1_macro']), br(da_base['recall_ataque']),
                       br(da_base['recall_benigno']),
                       *(br(fora.loc[d, 'recall_ataque'] + fora.loc[d, 'recall_benigno'])
                         for d in datasets)])
    linhas += [[l['atributos'], 'sim' if l['escolhida'] else '', br(l['erro_nao_conhecido']),
                br(l['recall_ataque_nao_conhecido']), br(l['recall_benigno_nao_conhecido']),
                *(br(valor) for valor in linha)]
               for (_, l), linha in zip(fronteira.iterrows(), somas)]
    linhas.append([f'Soluções da fronteira com soma abaixo de 1: {abaixo} de '
                   f'{len(somas) * len(datasets)} medidas', '', '', '', '',
                   *(str(sum(linha[j] < 1 for linha in somas)) for j in range(len(datasets)))])
    tabelas['O relatório de generalização, por dataset'] = md(
        ['Atributos', 'Escolhida', 'Erro de generalização', 'Recall de ataque (média)',
         'Recall de benigno (média)',
         *(f'Recall de ataque + recall de benigno no {d}' for d in datasets)],
        linhas, 'rlrrr' + 'r' * len(datasets))

    # Quanto das seleções pequenas a busca visitou, e que erro mudaria a quantidade escolhida.
    distancia = escolhida['distancia_ao_ideal']
    linhas = []
    for k in QUANTIDADES_PEQUENAS:
        if k > n:
            continue
        com_k = avaliacoes[avaliacoes['atributos'] == k]
        folga = distancia ** 2 - (k / n) ** 2
        linhas.append([k, milhar(comb(n, k)), milhar(len(com_k)),
                       br(com_k['erro'].min()) if len(com_k) else SEM_MEDIDA,
                       'é a quantidade escolhida' if k == escolhida['atributos']
                       else (br(float(np.sqrt(folga))) if folga > 0 else 'nenhum erro bastaria')])
    tabelas['O que a busca visitou das seleções pequenas'] = md(
        ['Atributos', 'Seleções possíveis', 'Seleções avaliadas', 'Menor erro encontrado',
         'Erro abaixo do qual a quantidade escolhida mudaria'], linhas, 'rrrrr')

    por_quantidade = avaliacoes.groupby('atributos')['erro'].agg(['size', 'min'])
    tabelas['O menor erro de cada quantidade de atributos'] = md(
        ['Atributos', 'Seleções avaliadas', 'Menor erro'],
        [[k, int(l['size']), br(l['min'])] for k, l in por_quantidade.iterrows()], 'rrr')

    # A mesma regra com os eixos em outras escalas, só para mostrar o quanto ela depende disso.
    erro, quantos = fronteira['erro'].to_numpy(), fronteira['atributos'].to_numpy()
    linhas = [[f'Atributos divididos por {n}, o total (é a regra declarada)',
               escolha_com_outra_escala(fronteira, erro, quantos / n)],
              [f"Atributos divididos por {f['maior_quantidade_visitada']}, a maior quantidade "
               'avaliada', escolha_com_outra_escala(
                   fronteira, erro, quantos / f['maior_quantidade_visitada'])]]
    if len(set(erro)) > 1 and len(set(quantos)) > 1:
        linhas.append(['Os dois eixos entre o menor e o maior valor da fronteira',
                       escolha_com_outra_escala(
                           fronteira, (erro - erro.min()) / (erro.max() - erro.min()),
                           (quantos - quantos.min()) / (quantos.max() - quantos.min()))])
    if base['erro']:
        linhas.append([f'Erro dividido pelo erro da {REFERENCIA.format(n=n)}; atributos '
                       f'divididos por {n}',
                       escolha_com_outra_escala(fronteira, erro / base['erro'], quantos / n)])
    tabelas['A regra com os eixos em outras escalas'] = md(
        ['Escala dos eixos', 'Quantidade que a regra escolheria'], linhas, 'lr')

    marcos = geracoes[geracoes['geracao'].isin(GERACOES_DA_TABELA)]
    tabelas['O andamento da busca'] = md(
        ['Geração', 'Seleções avaliadas', 'Soluções na fronteira', 'HV (hipervolume)',
         'Quantidade que a regra escolheria', 'Erro dessa solução'],
        [[int(l['geracao']), milhar(l['selecoes_avaliadas']), int(l['solucoes_na_fronteira']),
          br(l['hipervolume'], 4), int(l['atributos_da_mais_proxima_do_ideal']),
          br(l['erro_da_mais_proxima_do_ideal'])] for _, l in marcos.iterrows()], 'rrrrrr')

    tabelas['O tempo de inferência'] = md(
        ['Relação, entre todas as seleções avaliadas', 'Correlação de postos (Spearman)'],
        [['Tempo de inferência e número de atributos', br(f['tempo_e_atributos'])],
         ['Tempo de inferência e número de folhas da árvore', br(f['tempo_e_folhas'])]], 'lr')

    # A comparação em pares: os atributos em que o erro mais sobe e os em que mais cai.
    com_pares = atributos[atributos['pares'] >= MINIMO_DE_PARES]
    if len(com_pares):
        primeiro = com_pares.iloc[0]
        d = min(datasets, key=lambda d: primeiro[f'diferenca_mediana_do_f1_macro_{d}_nos_pares'])
        pontas = pd.concat([com_pares.head(ATRIBUTOS_NA_TABELA),
                            com_pares.tail(ATRIBUTOS_NA_TABELA)]).drop_duplicates('atributo')

        def com_sinal(valor):
            return ('+' if valor > 0 else '−' if valor < 0 else '') + br(abs(valor))

        tabelas['O efeito de cada atributo, em pares de seleções'] = md(
            ['Atributo', 'Pares', 'Pares em que o erro é maior com ele',
             'Diferença mediana do erro (com ele menos sem ele)',
             f'Diferença mediana do F1-macro no {d}',
             f'Alarmes falsos no {d}, mediana sem ele', f'Alarmes falsos no {d}, mediana com ele',
             'Soluções da fronteira que o usam'],
            [[l['atributo'], l['pares'], l['pares_com_erro_maior_com'],
              com_sinal(l['diferenca_mediana_do_erro_nos_pares']),
              com_sinal(l[f'diferenca_mediana_do_f1_macro_{d}_nos_pares']),
              milhar(inteiro(l[f'fp_mediano_{d}_nos_pares_sem'])),
              milhar(inteiro(l[f'fp_mediano_{d}_nos_pares_com'])), l['solucoes_da_fronteira_com']]
             for _, l in pontas.iterrows()], 'lrrrrrrr')

    # O atributo em que o erro mais sobe, olhado por tamanho da seleção: os pares só existem
    # onde a busca avaliou as duas formas, e esta conta usa todas as seleções.
    if 'pior_atributo' in f:
        nome = f['pior_atributo']['nome']
        tem = avaliacoes['mascara'].str[resumo['nomes_dos_atributos'].index(nome)] == '1'
        linhas = []
        for de, ate in FAIXAS_DE_TAMANHO:
            na_faixa = avaliacoes['atributos'] >= de
            if ate is not None:
                na_faixa &= avaliacoes['atributos'] <= ate
            for rotulo, quais in ((f'sem {nome}', ~tem), (f'com {nome}', tem)):
                parte = avaliacoes[na_faixa & quais]
                if len(parte):
                    melhores = int((parte['erro'] < base['erro']).sum())
                    linhas.append([f'{de} a {ate}' if ate is not None else f'{de} ou mais',
                                   rotulo, milhar(len(parte)),
                                   f'{milhar(melhores)} ({pct(melhores, len(parte))})',
                                   br(parte['erro'].median()), br(parte['erro'].min())])
        tabelas[f'Com e sem o {nome}, por tamanho da seleção'] = md(
            ['Atributos na seleção', 'Seleções', 'Avaliadas',
             f'Com erro menor que o da {REFERENCIA.format(n=n)}', 'Erro mediano',
             'Menor erro'],
            linhas, 'llrrrr')

    trocas = trocas_entre_empatadas(avaliacoes, fronteira, resumo['nomes_dos_atributos'])
    if trocas:
        tabelas['Trocas entre atributos das soluções empatadas'] = md(
            ['Atributos trocados um pelo outro', 'Trocas avaliadas nas duas formas',
             'Com erro idêntico', 'Maior diferença de erro'],
            [[l['atributos'], l['trocas'], l['com_erro_identico'], br(l['maior_diferenca'], 6)]
             for l in trocas], 'lrrr')

    tabelas['Verificações'] = md(
        ['Verificação', 'Situação', 'Detalhe'],
        [[v['verificacao'], v['situacao'], v['detalhe']] for v in verificacoes])
    return tabelas


def legendas(resumo, avaliacoes, fronteira, geracoes, novas=None):
    """As legendas das quatro figuras e da tabela, com o que não está escrito dentro delas."""
    base, escolhida, busca = resumo['linha_de_base'], resumo['escolhida'], resumo['busca']
    modelo = f"{resumo['titulo_do_modelo'].lower()}"
    comum = (f"NSGA-II com {modelo}, população de {busca['populacao']} e {busca['geracoes']} "
             f"gerações, seed {resumo['seed']}. Erro: 1 − F1-macro com o dataset conhecido "
             '(cenário A, média simples da validação dos datasets).')
    fonte = 'Fonte: autoria própria.'
    f = fatos(resumo, avaliacoes, fronteira, geracoes, novas=novas)
    ate_atributos, ate_erro = f['janela']
    quantas = f['novas_do_complemento']
    avaliadas = (f"As {milhar(len(avaliacoes))} seleções avaliadas e a fronteira." if not quantas
                 else f"As {milhar(len(avaliacoes) + quantas)} seleções avaliadas e a fronteira: "
                      f"{milhar(len(avaliacoes))} pelo NSGA-II e {milhar(quantas)} por um "
                      f"complemento, que mediu todas as seleções de 1 e de 2 atributos que a "
                      f"busca não tinha avaliado. As do complemento estão em azul-claro, um "
                      f"pouco à direita da coluna, para não cobrir as outras.")
    textos = [
        f"**Figura 1 – Fronteira da 1ª passada do NSGA-II: erro e número de atributos.** "
        f"{comum} {avaliadas} O eixo do erro "
        f"vai até {br(ate_erro, 2)}; ficam acima disso {milhar(f['fora_da_janela'])} das "
        f"seleções avaliadas. A linha tracejada marca o erro da "
        f"{REFERENCIA.format(n=base['atributos'])} ({br(base['erro'])}), que ficaria à direita do "
        f"gráfico. Os dois valores da "
        f"solução escolhida estão destacados nos eixos. Ela "
        f"é a mais próxima do ponto ideal (erro 0 e nenhum atributo), com os dois eixos de 0 a "
        f"1: tem {tantos(escolhida['atributos'], 'atributo')} e erro de "
        f"{br(escolhida['erro'])}. A curva pontilhada reúne os pontos à mesma distância do "
        f"ponto ideal que ela.\n\n{fonte}\n\nArquivo: `{FIGURAS['fronteira']}`",
        f"**Figura 2 – Erro de desempenho e erro de generalização das soluções da fronteira.** "
        f"{comum} O erro de generalização (1 − F1-macro com o dataset não conhecido, cenários "
        f"B, C e D) foi medido depois da busca, só como relatório: não entrou na busca nem na "
        f"escolha da quantidade. As linhas tracejadas são os valores da "
        f"{REFERENCIA.format(n=base['atributos'])}.\n\n{fonte}\n\nArquivo: `{FIGURAS['generalizacao']}`",
        f"**Figura 3 – Atributos usados por cada solução da fronteira.** {comum} Cada coluna é "
        f"uma solução, identificada pelo número de atributos; só aparecem os atributos usados "
        f"por pelo menos uma solução. Duas colunas com o mesmo número são seleções diferentes "
        f"com o mesmo erro.\n\n{fonte}\n\nArquivo: `{FIGURAS['atributos']}`",
        f"**Figura 4 – Andamento da busca: HV (hipervolume) da fronteira e quantidade de "
        f"atributos da solução escolhida.** {comum} Em azul, no eixo da esquerda, o HV "
        f"(hipervolume) da fronteira a cada geração, com os eixos de 0 a 1 e o ponto de "
        f"referência no pior canto. Em vermelho, no eixo da direita, a quantidade de atributos "
        f"da solução que seria escolhida se a busca parasse naquela geração. As linhas "
        f"pontilhadas marcam a geração {f['ultima_geracao_em_que_a_quantidade_mudou']}, a última "
        f"em que essa quantidade mudou, e a geração {f['ultima_geracao_em_que_o_hv_cresceu']}, a "
        f"última em que o HV (hipervolume) cresceu. Os valores finais estão destacados nos "
        f"eixos: HV (hipervolume) de {br(float(geracoes['hipervolume'].iloc[-1]))} e "
        f"{tantos(escolhida['atributos'], 'atributo')}.\n\n{fonte}\n\n"
        f"Arquivo: `{FIGURAS['andamento']}`",
        f"**Tabela 1 – {legenda_da_tabela_academica(resumo)}**\n\n{fonte}\n\n"
        'Arquivos: `p06_tabela_academica.md` e `p06_tabela_academica.tex`',
    ]
    return ('# Legendas das figuras e da tabela do Passo 6\n\n'
            'Geradas pelo script do passo, a partir dos resultados. A numeração é a desta lista; '
            'na dissertação, vale a do capítulo.\n\n' + '\n\n'.join(textos) + '\n')


def legenda_da_tabela_academica(resumo):
    return (f"Soluções da fronteira da 1ª passada do NSGA-II ({resumo['titulo_do_modelo'].lower()}"
            f", {resumo['atributos']} atributos disponíveis). Erro: 1 − F1-macro com o dataset "
            'conhecido. Distância: ao ponto ideal, com os dois eixos de 0 a 1. O erro de '
            'generalização (dataset não conhecido) é só relatório.')


def gravar_relatorio(pasta, nome_do_modelo, rotulo='', resumo_do_passo5=None):
    """Figuras, tabelas da nota, tabela acadêmica e legendas, dos arquivos já gravados."""
    resultados = pasta / 'resultados' / f'{nome_do_modelo}{rotulo}'
    figuras = pasta / 'figuras' / f'{nome_do_modelo}{rotulo}'
    resumo, avaliacoes, fronteira, geracoes, verificacoes = ler_resultados(resultados)
    datasets = [c[len('f1_macro_'):] for c in avaliacoes.columns
                if c.startswith('f1_macro_') and 'nao_conhecido' not in c]
    atributos = tabela_dos_atributos(avaliacoes, fronteira, resumo['nomes_dos_atributos'],
                                     datasets)
    salvar_csv(resultados / 'p06_atributos.csv', atributos.to_dict('records'))

    novas = ler_complemento(resultados)
    figura_fronteira(avaliacoes, fronteira, resumo, figuras, novas)
    figura_fronteira_e_generalizacao(fronteira, resumo, figuras)
    figura_atributos_da_fronteira(fronteira, resumo, figuras)
    figura_andamento(geracoes, figuras)

    caminho_do_passo5 = Path(resumo_do_passo5 or PASTA.parent / LINHA_DE_BASE / 'resultados'
                             / nome_do_modelo / 'p05_resumo.json')
    passo5 = ler_json(caminho_do_passo5) if caminho_do_passo5.exists() else None
    das_metricas = caminho_do_passo5.with_name('p05_metricas.csv')
    metricas_do_passo5 = pd.read_csv(das_metricas, float_precision='round_trip') \
        if das_metricas.exists() else None
    tabelas = tabelas_da_nota(resumo, avaliacoes, fronteira, geracoes, verificacoes, atributos,
                              passo5, metricas_do_passo5)
    (resultados / 'p06_tabelas.md').write_text(
        '# Passo 6 — tabelas geradas pelo script\n\nNão editar à mão. A nota do passo copia '
        'estas tabelas, e um teste confere a cópia.\n\n'
        + '\n\n'.join(f'## {titulo}\n\n{tabela}' for titulo, tabela in tabelas.items()) + '\n',
        encoding='utf-8')

    cabecalho = ['Atributos', 'Erro', 'Distância', 'Erro de generalização',
                 'Tempo de inferência (µs)', 'Seleção']
    linhas = [[l['atributos'], br(l['erro']), br(l['distancia_ao_ideal']),
               br(l['erro_nao_conhecido']), br(l['inferencia_mediana_us']),
               l['selecao'].replace(' ', ', ')] for _, l in fronteira.iterrows()]
    (resultados / 'p06_tabela_academica.md').write_text(
        academico.tabela_simples_markdown(cabecalho, linhas, 'rrrrrl') + '\n', encoding='utf-8')
    (resultados / 'p06_tabela_academica.tex').write_text(
        academico.tabela_simples_latex(cabecalho, linhas, legenda_da_tabela_academica(resumo),
                                       'tab:p06-fronteira',
                                       'rrrrr>{\\raggedright\\arraybackslash}p{6.6cm}'),
        encoding='utf-8')
    (resultados / 'p06_legendas.md').write_text(
        legendas(resumo, avaliacoes, fronteira, geracoes, novas), encoding='utf-8')
    return figuras, tabelas


# --------------------------------------------------------------------------------------
# 5. Execução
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
    gravar_relatorio(pasta, nome_do_modelo, rotulo, resumo_do_passo5)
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
    argumentos.add_argument('--redesenhar', action='store_true',
                            help='refaz só as figuras, as tabelas e as legendas, com os '
                                 'resultados já gravados; não lê os datasets nem treina')
    opcoes = argumentos.parse_args()
    if opcoes.redesenhar:
        config = configuracao.carregar(opcoes.config)
        nome = opcoes.modelo or config.get('nsga2_1a_passada', {}).get('modelo', MODELO_PADRAO)
        figuras, _ = gravar_relatorio(
            PASTA, nome, TESTE_RAPIDO['rotulo'] if opcoes.teste_rapido else '')
        print(f'Figuras em {figuras}\nTabelas e legendas em '
              f"{PASTA / 'resultados' / nome}")
        return
    extras = TESTE_RAPIDO if opcoes.teste_rapido else {}
    *_, falhas = executar(opcoes.config, nome_do_modelo=opcoes.modelo, **extras)
    if falhas:
        raise SystemExit(f'{len(falhas)} verificação(ões) falharam. Veja a lista acima.')


if __name__ == '__main__':
    main()
