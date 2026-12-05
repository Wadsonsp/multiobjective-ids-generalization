"""Passo 4 — Treino balanceado: 1 para 1 em cada dataset e a mesma quantidade dos três.

Pergunta: como fica o treino balanceado, com a mesma quantidade dos três datasets?

O que os orientadores pediram (04/12/2026):
  - random undersampling em cada dataset e, depois, de novo, para formar uma base única a
    partir das três;
  - a mesma quantidade de eventos de cada dataset, e balanceado;
  - só no treinamento: a validação e o teste ficam como saíram do Passo 3.

O que este script faz:
  1. lê, do treino de cada dataset (Passo 3), se cada registro é benigno ou ataque e o tipo;
  2. 1º sorteio (1 para 1): dentro de cada dataset, a classe maior é sorteada até o tamanho
     da menor;
  3. 2º sorteio (mesma quantidade): os três datasets são igualados ao menor deles, mantendo
     o 1 para 1;
  4. grava um único arquivo, dados/p04_treino_balanceado/treino.parquet, com os atributos, o
     rótulo, o tipo e uma coluna "dataset" que diz de onde veio cada registro;
  5. relê o arquivo e confere tamanhos, o 1 para 1 e que nenhum registro veio da validação ou
     do teste;
  6. monta a tabela dos tipos de ataque: quantos havia no treino, quantos foram sorteados e
     quantos se esperava de um sorteio ao acaso.

O sorteio é ao acaso, sem cota por tipo de ataque (decisão de 04/12/2026). A explicação do
random undersampling está em ids/balanceamento.py.

Como rodar, a partir da raiz do projeto:
    python passos/p04_treino_balanceado/executar.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import balanceamento, configuracao, dados  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.graficos import ATAQUE, BENIGNO, CINZA, plt, salvar  # noqa: E402
from ids.texto import br, milhar, pct  # noqa: E402

PASTA = Path(__file__).resolve().parent
ENTRADA = 'p03_divisao'
SAIDA = 'p04_treino_balanceado'
ETAPAS = ('treino', 'etapa1', 'balanceado')
NOMES_DAS_ETAPAS = {'treino': 'Treino\n(Passo 3)', 'etapa1': '1 para 1',
                    'balanceado': 'Mesma\nquantidade'}
CONFIANCA_DA_TABELA = .95      # intervalo mostrado na tabela de tipos
CONFIANCA_DA_VERIFICACAO = .999   # intervalo usado para avisar de um sorteio estranho


def parte_em_texto(percentual):
    """Percentual com uma casa; valores pequenos, mas não nulos, viram 'menos de 0,1 %'."""
    return 'menos de 0,1 %' if 0 < percentual < .05 else br(percentual, 1) + ' %'


def enumerar(partes):
    """['a', 'b', 'c'] -> 'a, b e c'."""
    partes = list(partes)
    return partes[0] if len(partes) == 1 else ', '.join(partes[:-1]) + ' e ' + partes[-1]


# --------------------------------------------------------------------------------------
# 1. Sorteios
# --------------------------------------------------------------------------------------
def ler_rotulos(caminho):
    """Lê só as duas colunas necessárias para o sorteio: ataque (0 ou 1) e tipo."""
    tabela = pq.read_table(caminho, columns=['ataque', 'tipo'])
    ataque = tabela.column('ataque').to_numpy().astype(bool)
    tipo = tabela.column('tipo').to_numpy(zero_copy_only=False)
    return ataque, tipo


def sortear_todos(config, pasta_dos_dados):
    """Faz os dois sorteios. Devolve, por dataset, os rótulos e as posições que ficam."""
    planos = {}
    for ordem, apelido in enumerate(config['datasets']['arquivos']):
        ataque, tipo = ler_rotulos(pasta_dos_dados / ENTRADA / apelido / 'treino.parquet')
        # Um gerador por dataset, com a seed da configuração: o sorteio de um dataset não
        # depende de quantos registros os outros têm.
        gerador = np.random.default_rng([config['seed'], ordem])
        planos[apelido] = {'ataque': ataque, 'tipo': tipo, 'gerador': gerador,
                           'etapa1': balanceamento.um_para_um(ataque, gerador)}
    # O menor dataset depois do 1 para 1 define quantos registros de cada classe ficam.
    por_classe = min(len(plano['etapa1']) for plano in planos.values()) // 2
    for plano in planos.values():
        plano['balanceado'] = balanceamento.igualar(plano['ataque'], plano['etapa1'],
                                                    por_classe, plano['gerador'])
    return planos, por_classe


# --------------------------------------------------------------------------------------
# 2. Gravação e conferência
# --------------------------------------------------------------------------------------
def gravar_treino(planos, atributos, pasta_dos_dados, lote):
    """Lê o treino de cada dataset em lotes e grava só os registros sorteados, em um arquivo."""
    colunas = atributos + ['ataque', 'tipo', 'copias']
    destino = pasta_dos_dados / SAIDA / 'treino.parquet'
    destino.parent.mkdir(parents=True, exist_ok=True)
    esquema = pa.schema([(nome, pa.float32()) for nome in atributos]
                        + [('ataque', pa.int8()), ('tipo', pa.string()), ('copias', pa.int32()),
                           ('dataset', pa.string())])
    with pq.ParquetWriter(destino, esquema, compression='zstd') as escritor:
        for apelido, plano in planos.items():
            fica = np.zeros(len(plano['ataque']), dtype=bool)
            fica[plano['balanceado']] = True
            origem = pq.ParquetFile(pasta_dos_dados / ENTRADA / apelido / 'treino.parquet')
            inicio = 0
            for bloco in origem.iter_batches(batch_size=lote, columns=colunas):
                fim = inicio + bloco.num_rows
                escolhidos = np.flatnonzero(fica[inicio:fim])
                if len(escolhidos):
                    tabela = pa.Table.from_batches([bloco.take(escolhidos)]).select(colunas)
                    tabela = tabela.append_column(
                        'dataset', pa.array([apelido] * tabela.num_rows, pa.string()))
                    escritor.write_table(tabela.cast(esquema))
                inicio = fim
            assert inicio == len(fica), f'o treino de {apelido} mudou entre a leitura e a gravação'
    return destino


def assinaturas_do_arquivo(caminho, atributos, lote, extras=()):
    """Relê um arquivo em lotes. Devolve a assinatura de cada registro e as colunas extras."""
    assinaturas, colunas = [], {nome: [] for nome in extras}
    for bloco in pq.ParquetFile(caminho).iter_batches(batch_size=lote,
                                                      columns=atributos + list(extras)):
        tabela = bloco.to_pandas()
        assinaturas.append(dados.assinaturas(tabela[atributos].to_numpy(dtype=np.float32)))
        for nome in extras:
            colunas[nome].append(tabela[nome].to_numpy(dtype=object))
    junta = lambda partes, tipo: np.concatenate(partes) if partes else np.array([], tipo)  # noqa: E731
    return junta(assinaturas, np.uint64), {nome: junta(partes, object)
                                           for nome, partes in colunas.items()}


def conferir(destino, planos, atributos, pasta_dos_dados, lote):
    """Relê o treino balanceado e compara com a validação e o teste de cada dataset."""
    assinatura, extras = assinaturas_do_arquivo(destino, atributos, lote,
                                                extras=('ataque', 'tipo', 'dataset'))
    lido = pd.DataFrame({'assinatura': assinatura, 'ataque': extras['ataque'].astype(bool),
                         'tipo': extras['tipo'], 'dataset': extras['dataset']})
    conferencia = {}
    for apelido in planos:
        do_dataset = lido[lido['dataset'] == apelido]
        fora = 0
        for parte in ('validacao', 'teste'):
            outra, _ = assinaturas_do_arquivo(pasta_dos_dados / ENTRADA / apelido
                                              / f'{parte}.parquet', atributos, lote)
            fora += int(np.isin(do_dataset['assinatura'].to_numpy(), outra).sum())
        conferencia[apelido] = {
            'registros': len(do_dataset),
            'benignos': int((~do_dataset['ataque']).sum()),
            'ataques': int(do_dataset['ataque'].sum()),
            'repetidos': int(len(do_dataset) - do_dataset['assinatura'].nunique()),
            'na_validacao_ou_no_teste': fora,
            'tipos': do_dataset.loc[do_dataset['ataque'], 'tipo'].value_counts().to_dict(),
        }
    # Informação: a mesma combinação de atributos em mais de um dataset, dentro do treino único.
    grupos = lido.groupby('assinatura').agg(datasets=('dataset', 'nunique'),
                                            rotulos=('ataque', 'nunique'))
    em_varios = grupos[grupos['datasets'] > 1]
    conferencia['_entre_datasets'] = {
        'combinacoes_em_mais_de_um_dataset': int(len(em_varios)),
        'com_rotulos_diferentes': int((em_varios['rotulos'] > 1).sum()),
    }
    return conferencia, len(lido), list(pq.ParquetFile(destino).schema_arrow.names)


# --------------------------------------------------------------------------------------
# 3. Resumo e tabela de tipos
# --------------------------------------------------------------------------------------
def resumir(planos, por_classe, conferencia, total_lido):
    por_dataset, tipos = {}, []
    for apelido, plano in planos.items():
        ataque, tipo = plano['ataque'], plano['tipo']
        r = {'dataset': apelido}
        for etapa in ETAPAS:
            fica = np.arange(len(ataque)) if etapa == 'treino' else plano[etapa]
            r[f'{etapa}_registros'] = len(fica)
            r[f'{etapa}_benignos'] = int((~ataque[fica]).sum())
            r[f'{etapa}_ataques'] = int(ataque[fica].sum())
        r['classe_menor_no_treino'] = ('ataque' if r['treino_ataques'] <= r['treino_benignos']
                                       else 'benigno')
        r['registros_repetidos'] = conferencia[apelido]['repetidos']
        r['registros_da_validacao_ou_do_teste'] = conferencia[apelido]['na_validacao_ou_no_teste']
        por_dataset[apelido] = r

        # Tabela de tipos de ataque: disponível no treino, sorteado e esperado ao acaso.
        ataques_no_treino = r['treino_ataques']
        for nome in sorted(set(tipo[ataque].tolist())):
            disponivel = int((tipo == nome).sum())
            media, minimo, maximo = balanceamento.esperado_no_sorteio(
                disponivel, ataques_no_treino, por_classe, CONFIANCA_DA_TABELA)
            _, minimo_largo, maximo_largo = balanceamento.esperado_no_sorteio(
                disponivel, ataques_no_treino, por_classe, CONFIANCA_DA_VERIFICACAO)
            sorteado = int((tipo[plano['balanceado']] == nome).sum())
            tipos.append({
                'dataset': apelido, 'tipo': nome,
                'no_treino': disponivel,
                'parte_dos_ataques_no_treino': round(100 * disponivel / ataques_no_treino, 2),
                'no_treino_balanceado': sorteado,
                'parte_dos_ataques_no_treino_balanceado': round(100 * sorteado / por_classe, 2),
                'esperado_ao_acaso': round(media, 1),
                'minimo_95': minimo, 'maximo_95': maximo,
                'dentro_do_intervalo_de_99_9': bool(minimo_largo <= sorteado <= maximo_largo),
            })
    tipos.sort(key=lambda t: (list(planos).index(t['dataset']), -t['no_treino']))
    menor = min(por_dataset.values(), key=lambda r: r['etapa1_registros'])
    resumo = {
        'por_classe_em_cada_dataset': por_classe,
        'registros_por_dataset': 2 * por_classe,
        'total_registros': total_lido,
        'total_benignos': sum(c['benignos'] for nome, c in conferencia.items()
                              if not nome.startswith('_')),
        'total_ataques': sum(c['ataques'] for nome, c in conferencia.items()
                             if not nome.startswith('_')),
        'dataset_que_define_o_tamanho': menor['dataset'],
        'classe_que_define_o_tamanho': menor['classe_menor_no_treino'],
        'entre_datasets': conferencia['_entre_datasets'],
        'datasets': por_dataset,
    }
    return resumo, tipos


# --------------------------------------------------------------------------------------
# 4. Verificações
# --------------------------------------------------------------------------------------
def verificar(resumo, tipos, conferencia, colunas_do_arquivo, atributos, passo3):
    itens = []

    def registrar(texto, passou, detalhe, falha_interrompe=True):
        situacao = 'ok' if passou else ('falhou' if falha_interrompe else 'atenção')
        itens.append({'verificacao': texto, 'situacao': situacao, 'detalhe': detalhe})

    n = resumo['por_classe_em_cada_dataset']
    for apelido, r in resumo['datasets'].items():
        p3 = (passo3 or {}).get(apelido)
        if p3 is None:
            registrar(f'{apelido}: confere com o Passo 3', False,
                      'não encontrei o resumo do Passo 3', falha_interrompe=False)
        else:
            registrar(f'{apelido}: a entrada é o treino do Passo 3',
                      (r['treino_registros'], r['treino_benignos'], r['treino_ataques'])
                      == (p3['treino_registros'], p3['treino_benignos'], p3['treino_ataques']),
                      f"{r['treino_registros']} registros, {r['treino_benignos']} benignos e "
                      f"{r['treino_ataques']} ataques")
        menor = min(r['treino_benignos'], r['treino_ataques'])
        registrar(f'{apelido}: depois do 1º sorteio, benigno e ataque têm o tamanho da classe '
                  'menor do treino',
                  r['etapa1_benignos'] == r['etapa1_ataques'] == menor,
                  f"{r['etapa1_benignos']} benignos e {r['etapa1_ataques']} ataques "
                  f"(classe menor: {menor})")
        c = conferencia[apelido]
        registrar(f'{apelido}: no arquivo gravado, benigno e ataque estão em 1 para 1',
                  c['benignos'] == c['ataques'] == n,
                  f"{c['benignos']} benignos e {c['ataques']} ataques")
        registrar(f'{apelido}: nenhum registro foi sorteado duas vezes',
                  c['repetidos'] == 0, f"{c['repetidos']} registros")
        registrar(f'{apelido}: nenhum registro do treino balanceado está na validação ou no teste',
                  c['na_validacao_ou_no_teste'] == 0, f"{c['na_validacao_ou_no_teste']} registros")
        do_dataset = [t for t in tipos if t['dataset'] == apelido]
        gravados_iguais = all(c['tipos'].get(t['tipo'], 0) == t['no_treino_balanceado']
                              for t in do_dataset)
        registrar(f'{apelido}: os tipos de ataque do arquivo gravado são os do sorteio',
                  gravados_iguais and sum(c['tipos'].values()) == n,
                  f"{len([t for t in do_dataset if t['no_treino_balanceado']])} de "
                  f"{len(do_dataset)} tipos presentes")
        estranhos = [t['tipo'] for t in do_dataset if not t['dentro_do_intervalo_de_99_9']]
        registrar(f'{apelido}: cada tipo de ataque ficou dentro do que se espera de um sorteio '
                  'ao acaso (intervalo de 99,9 %)', not estranhos,
                  'todos dentro' if not estranhos else 'fora: ' + ', '.join(estranhos),
                  falha_interrompe=False)

    tamanhos = [conferencia[apelido]['registros'] for apelido in resumo['datasets']]
    registrar('Os datasets entram com a mesma quantidade de registros',
              len(set(tamanhos)) == 1 and tamanhos[0] == 2 * n,
              enumerar(str(t) for t in tamanhos))
    menor_grupo = min(min(r['treino_benignos'], r['treino_ataques'])
                      for r in resumo['datasets'].values())
    registrar('A quantidade por classe é a do menor grupo entre os treinos (nada foi '
              'descartado além do necessário)', n == menor_grupo, f'{n} = {menor_grupo}')
    registrar('O arquivo tem 2 x (quantidade por classe) x (número de datasets) registros',
              resumo['total_registros'] == 2 * n * len(resumo['datasets']),
              f"{resumo['total_registros']} = 2 x {n} x {len(resumo['datasets'])}")
    esperadas = atributos + ['ataque', 'tipo', 'copias', 'dataset']
    registrar(f'O arquivo tem os {len(atributos)} atributos, o rótulo, o tipo e o dataset de '
              'origem', colunas_do_arquivo == esperadas, f'{len(colunas_do_arquivo)} colunas')
    entre = resumo['entre_datasets']
    registrar('Nenhuma combinação de atributos aparece como benigno em um dataset e como ataque '
              'em outro', entre['com_rotulos_diferentes'] == 0,
              f"{entre['com_rotulos_diferentes']} combinações com rótulos diferentes; "
              f"{entre['combinacoes_em_mais_de_um_dataset']} combinações em mais de um dataset",
              falha_interrompe=False)
    return itens


# --------------------------------------------------------------------------------------
# 5. Figuras
# --------------------------------------------------------------------------------------
def figura_etapas(resumo, pasta):
    """Um painel por dataset: o treino do Passo 3, depois do 1 para 1 e depois de igualar."""
    datasets = resumo['datasets']
    fig, eixos = plt.subplots(1, len(datasets), figsize=(3.9 * len(datasets), 4.3), squeeze=False)
    for ax, (apelido, r) in zip(eixos[0], datasets.items()):
        topo = r['treino_registros']
        for i, etapa in enumerate(ETAPAS):
            ben, atq = r[f'{etapa}_benignos'], r[f'{etapa}_ataques']
            ax.bar(i, ben, .62, color=BENIGNO, label='Benigno' if i == 0 else None)
            ax.bar(i, atq, .62, bottom=ben, color=ATAQUE, label='Ataque' if i == 0 else None)
            ax.text(i, ben + atq + topo * .02,
                    f"{milhar(ben + atq)}\n{pct(ben, ben + atq)} benigno",
                    ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(len(ETAPAS)))
        ax.set_xticklabels([NOMES_DAS_ETAPAS[etapa] for etapa in ETAPAS])
        ax.set_ylim(0, topo * 1.2)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_title(f"{apelido}: fica {pct(r['balanceado_registros'], r['treino_registros'])} "
                     'do treino', loc='left')
    fig.suptitle('Depois dos dois sorteios, cada dataset entra com '
                 f"{milhar(resumo['registros_por_dataset'])} registros, metade benigno e metade "
                 'ataque', x=.01, ha='left')
    fig.legend(*eixos[0][0].get_legend_handles_labels(), ncol=2, loc='lower right',
               bbox_to_anchor=(.99, 0), fontsize=8, frameon=False)
    fig.text(.01, .0, 'Cada painel tem a própria escala. 1 para 1: sorteio da classe maior dentro '
             'do dataset.\nMesma quantidade: novo sorteio até o tamanho do menor dataset. '
             'Validação e teste não mudam.', fontsize=8, color=CINZA)
    fig.tight_layout(rect=[0, .09, 1, 1])
    return salvar(fig, pasta, 'p04_a_etapas_do_balanceamento')


def figura_treino_balanceado(resumo, pasta):
    """O dataset único de treino: uma barra por dataset de origem, todas do mesmo tamanho."""
    datasets = resumo['datasets']
    n = resumo['por_classe_em_cada_dataset']
    fig, ax = plt.subplots(figsize=(1.9 * len(datasets) + 2.2, 4.0))
    for i, apelido in enumerate(datasets):
        ax.bar(i, n, .6, color=BENIGNO, label='Benigno' if i == 0 else None)
        ax.bar(i, n, .6, bottom=n, color=ATAQUE, label='Ataque' if i == 0 else None)
        ax.text(i, n / 2, milhar(n), ha='center', va='center', color='white', fontsize=9)
        ax.text(i, 1.5 * n, milhar(n), ha='center', va='center', color='black', fontsize=9)
        ax.text(i, 2 * n * 1.02, milhar(2 * n), ha='center', va='bottom', fontsize=9)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(list(datasets))
    ax.set_ylim(0, 2 * n * 1.15)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    fig.suptitle(f"O treino balanceado tem {milhar(resumo['total_registros'])} registros: "
                 f"{milhar(2 * n)} de cada dataset", x=.01, ha='left')
    ax.legend(ncol=2, loc='upper center', bbox_to_anchor=(.5, -.08), fontsize=8, frameon=False)
    fig.tight_layout()
    return salvar(fig, pasta, 'p04_b_treino_balanceado')


def figura_tipos(tipos, resumo, pasta):
    """Parte de cada tipo nos ataques: no treino do Passo 3 e no treino balanceado."""
    datasets = resumo['datasets']
    n = resumo['por_classe_em_cada_dataset']
    por_dataset = {apelido: [t for t in tipos if t['dataset'] == apelido][::-1]
                   for apelido in datasets}
    maior = max((len(linhas) for linhas in por_dataset.values()), default=1)
    fig, eixos = plt.subplots(1, len(datasets), figsize=(4.9 * len(datasets), .5 * maior + 2.0),
                              squeeze=False)
    destaques = []
    for ax, (apelido, linhas) in zip(eixos[0], por_dataset.items()):
        posicoes = np.arange(len(linhas))
        antes = [t['parte_dos_ataques_no_treino'] for t in linhas]
        depois = [t['parte_dos_ataques_no_treino_balanceado'] for t in linhas]
        ax.barh(posicoes + .2, antes, .36, color=CINZA, label='Treino do Passo 3')
        ax.barh(posicoes - .2, depois, .36, color=ATAQUE, label='Treino balanceado')
        topo = max(antes + depois + [1])
        for y, t, a, d in zip(posicoes, linhas, antes, depois):
            ax.text(max(a, d) + topo * .02, y,
                    f"{milhar(t['no_treino'])} → {milhar(t['no_treino_balanceado'])} "
                    f"({parte_em_texto(d)})", va='center', fontsize=7)
        ax.set_yticks(posicoes)
        ax.set_yticklabels([t['tipo'] for t in linhas], fontsize=8)
        ax.set_xlim(0, topo * 1.8)
        ax.xaxis.set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ausentes = sum(1 for t in linhas if t['no_treino_balanceado'] == 0)
        ax.set_title(f"{apelido}: {len(linhas) - ausentes} de {len(linhas)} tipos presentes",
                     loc='left')
        if linhas:
            lider = max(linhas, key=lambda t: t['no_treino_balanceado'])
            destaques.append(f"{lider['tipo']} ({pct(lider['no_treino_balanceado'], n)}) "
                             f"no {apelido}")
    fig.suptitle('O tipo de ataque mais presente em cada dataset do treino balanceado: '
                 + enumerar(destaques), x=.01, ha='left')
    fig.legend(*eixos[0][0].get_legend_handles_labels(), ncol=2, loc='lower right',
               bbox_to_anchor=(.99, 0), fontsize=8, frameon=False)
    fig.text(.01, .0, 'Barras: parte do tipo no total de ataques. Números: registros no treino '
             'do Passo 3 → registros sorteados (parte dos ataques do treino balanceado).\n'
             'Sorteio ao acaso, sem cota por tipo.', fontsize=8, color=CINZA)
    fig.tight_layout(rect=[0, .07, 1, 1])
    return salvar(fig, pasta, 'p04_c_tipos_de_ataque_no_treino_balanceado')


# --------------------------------------------------------------------------------------
# 6. Execução
# --------------------------------------------------------------------------------------
def executar(caminho_config=None, pasta=PASTA, resumo_do_passo3=None):
    pasta = Path(pasta)
    config = configuracao.carregar(caminho_config)
    atributos, _ = dados.descrever_colunas(config)
    pasta_dos_dados = Path(config['dados']['pasta'])
    lote = config['leitura']['lote']

    print('Sorteando...', flush=True)
    planos, por_classe = sortear_todos(config, pasta_dos_dados)
    print('Gravando o treino balanceado...', flush=True)
    destino = gravar_treino(planos, atributos, pasta_dos_dados, lote)
    print('Conferindo...', flush=True)
    conferencia, total_lido, colunas_do_arquivo = conferir(destino, planos, atributos,
                                                          pasta_dos_dados, lote)
    resumo, tipos = resumir(planos, por_classe, conferencia, total_lido)
    resumo = {'seed': config['seed'],
              'regra': 'random undersampling ao acaso, sem cota por tipo de ataque: 1 para 1 em '
                       'cada dataset e, depois, a mesma quantidade dos datasets',
              **resumo}

    if resumo_do_passo3 is None:
        resumo_do_passo3 = (PASTA.parent / 'p03_divisao_70_15_15' / 'resultados'
                            / 'p03_resumo.json')
    passo3 = (ler_json(resumo_do_passo3)['datasets'] if Path(resumo_do_passo3).exists() else None)
    verificacoes = verificar(resumo, tipos, conferencia, colunas_do_arquivo, atributos, passo3)

    resultados = pasta / 'resultados'
    salvar_json(resultados / 'p04_resumo.json', resumo)
    salvar_csv(resultados / 'p04_resumo.csv', list(resumo['datasets'].values()))
    salvar_csv(resultados / 'p04_tipos_de_ataque.csv', tipos)
    salvar_json(resultados / 'p04_verificacoes.json', verificacoes)
    figuras = pasta / 'figuras'
    figura_etapas(resumo, figuras)
    figura_treino_balanceado(resumo, figuras)
    figura_tipos(tipos, resumo, figuras)

    print()
    for apelido, r in resumo['datasets'].items():
        print(f"{apelido}: treino {milhar(r['treino_registros'])} -> 1 para 1 "
              f"{milhar(r['etapa1_registros'])} -> mesma quantidade "
              f"{milhar(r['balanceado_registros'])}")
    print(f"Treino balanceado: {milhar(resumo['total_registros'])} registros "
          f"({milhar(resumo['total_benignos'])} benignos e {milhar(resumo['total_ataques'])} "
          'ataques)')
    print('\nTipo de ataque mais presente em cada dataset do treino balanceado:')
    for apelido in resumo['datasets']:
        lider = max((t for t in tipos if t['dataset'] == apelido),
                    key=lambda t: t['no_treino_balanceado'])
        print(f"  {apelido}: {lider['tipo']} com {milhar(lider['no_treino_balanceado'])} "
              f"({br(lider['parte_dos_ataques_no_treino_balanceado'], 1)} % dos ataques)")
    print('\nVerificações:')
    for item in verificacoes:
        print(f"  [{item['situacao']}] {item['verificacao']} ({item['detalhe']})")
    falhas = [item for item in verificacoes if item['situacao'] == 'falhou']
    print(f"\nTreino balanceado em {destino}\nResultados em {resultados}\nFiguras em {figuras}")
    return resumo, tipos, verificacoes, falhas


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    argumentos.add_argument('--config', default=None, help='caminho de outro config.yaml')
    opcoes = argumentos.parse_args()
    *_, falhas = executar(opcoes.config)
    if falhas:
        print(f'\n{len(falhas)} verificação(ões) falharam. Confira antes de seguir.')
        sys.exit(1)


if __name__ == '__main__':
    main()
