"""Passo 1 — Retrato dos três datasets.

Pergunta: como são os três datasets antes de qualquer tratamento?

O que este script faz, na ordem:
  1. lê o cabeçalho dos três arquivos e separa as colunas em atributos, rótulos e colunas
     que ficam de fora;
  2. lê cada dataset em lotes, descarta os registros inválidos e conta benignos, ataques e
     tipos de ataque;
  3. mede quantos registros são cópias idênticas de outro (mesmos atributos), quantos
     grupos de cópias têm rótulos em conflito (um benigno e um ataque idênticos) e quais
     rótulos estão nesses grupos;
  4. mede quantos registros idênticos aparecem em mais de um dataset;
  5. grava as tabelas em resultados/, as figuras em figuras/ e confere as contas.

Como rodar, a partir da raiz do projeto:
    python passos/p01_retrato_dos_datasets/executar.py
"""
import argparse
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import configuracao, dados  # noqa: E402
from ids.arquivos import salvar_csv, salvar_json  # noqa: E402
from ids.graficos import ATAQUE, BENIGNO, CINZA, grade, plt, salvar  # noqa: E402
from ids.texto import milhar, pct  # noqa: E402

PASTA = Path(__file__).resolve().parent


def enumerar(partes):
    """['a', 'b', 'c'] -> 'a, b e c'."""
    partes = list(partes)
    return partes[0] if len(partes) == 1 else ', '.join(partes[:-1]) + ' e ' + partes[-1]
# Cor de cada tipo de ataque conforme o número de datasets em que o nome aparece.
COR_POR_PRESENCA = {1: CINZA, 2: '#56B4E9', 3: '#009E73'}


# --------------------------------------------------------------------------------------
# 1. Medidas
# --------------------------------------------------------------------------------------
def retratar_dataset(config, apelido, atributos):
    """Lê um dataset inteiro e devolve o resumo, a contagem por tipo e as assinaturas."""
    info = config['datasets']['arquivos'][apelido]
    lidos = discordancias = 0
    codigo_do_tipo = {}   # nome do tipo -> número, para guardar o tipo de cada registro
    partes_assinatura, partes_ataque, partes_tipo = [], [], []
    for lote in dados.ler_em_lotes(config, apelido, atributos):
        lidos += lote['lidos']
        codigos, nomes = pd.factorize(lote['tipo'])
        globais = np.array([codigo_do_tipo.setdefault(nome, len(codigo_do_tipo))
                            for nome in nomes], dtype=np.int16)
        partes_tipo.append(globais[codigos] if len(codigos) else np.array([], np.int16))
        # A coluna binária original deve dizer o mesmo que o tipo de ataque.
        discordancias += int(((lote['rotulo'] != 0) != lote['ataque']).sum())
        partes_assinatura.append(dados.assinaturas(lote['X']))
        partes_ataque.append(lote['ataque'])
    assinatura = np.concatenate(partes_assinatura) if partes_assinatura else np.array([], np.uint64)
    ataque = np.concatenate(partes_ataque) if partes_ataque else np.array([], bool)
    tipo = np.concatenate(partes_tipo) if partes_tipo else np.array([], np.int16)

    benigno_nome = config['colunas']['nome_do_benigno'].casefold()
    registros = len(assinatura)
    ataques = int(ataque.sum())

    # Registros repetidos: mesma assinatura, ou seja, os mesmos valores em todos os atributos.
    distintos = np.unique(assinatura)
    so_benigno = np.unique(assinatura[~ataque])
    so_ataque = np.unique(assinatura[ataque])
    # Conflito: o mesmo vetor de atributos aparece como benigno e como ataque.
    em_conflito = np.intersect1d(so_benigno, so_ataque, assume_unique=True)
    no_conflito = np.isin(assinatura, em_conflito)

    # Por rótulo (benigno e cada tipo de ataque): registros, vetores distintos e conflitos.
    por_rotulo = {}
    for nome, codigo in codigo_do_tipo.items():
        deste = tipo == codigo
        por_rotulo[nome] = {'registros': int(deste.sum()),
                            'vetores_distintos': len(np.unique(assinatura[deste])),
                            'registros_em_conflito': int((deste & no_conflito).sum())}
    tipos_de_ataque = {nome: medidas for nome, medidas in por_rotulo.items()
                       if nome != benigno_nome}
    conflitos = [{'dataset': apelido, 'rotulo': nome,
                  'registros_em_conflito': medidas['registros_em_conflito']}
                 for nome, medidas in por_rotulo.items() if medidas['registros_em_conflito']]

    resumo = {
        'dataset': apelido,
        'nome': info['nome'],
        'arquivo': info['arquivo'],
        'registros_no_arquivo': lidos,
        'registros_invalidos': lidos - registros,
        'registros': registros,
        'benignos': registros - ataques,
        'ataques': ataques,
        'tipos_de_ataque': len(tipos_de_ataque),
        'discordancias_entre_rotulos': discordancias,
        'vetores_distintos': len(distintos),
        'copias_repetidas': registros - len(distintos),
        'vetores_distintos_benignos': len(so_benigno),
        'vetores_distintos_ataques': len(so_ataque),
        'grupos_em_conflito': len(em_conflito),
        'registros_em_conflito': int(no_conflito.sum()),
        'benignos_em_conflito': int((no_conflito & ~ataque).sum()),
        'ataques_em_conflito': int((no_conflito & ataque).sum()),
    }
    return resumo, tipos_de_ataque, distintos, conflitos


def retratar(config):
    """Mede os três datasets. Devolve tudo o que as tabelas e as figuras precisam."""
    atributos, colunas = dados.descrever_colunas(config)
    resumos, tipos, distintos, conflitos = {}, {}, {}, []
    for apelido in config['datasets']['arquivos']:
        print(f'Lendo {apelido}...', flush=True)
        resumos[apelido], tipos[apelido], distintos[apelido], do_dataset = retratar_dataset(
            config, apelido, atributos)
        conflitos += sorted(do_dataset, key=lambda item: -item['registros_em_conflito'])

    # Vetores de atributos idênticos que aparecem em dois datasets diferentes.
    compartilhados = [{'datasets': f'{a} e {b}',
                       'vetores_identicos': len(np.intersect1d(distintos[a], distintos[b],
                                                                assume_unique=True))}
                      for a, b in combinations(resumos, 2)]

    # Em quantos datasets cada nome de tipo de ataque aparece.
    presenca = Counter(tipo for contagem in tipos.values() for tipo in contagem)
    tabela_tipos = [{'dataset': apelido, 'tipo': tipo, 'registros': m['registros'],
                     'parte_dos_ataques': round(m['registros'] / resumos[apelido]['ataques'], 6),
                     'vetores_distintos': m['vetores_distintos'],
                     'registros_em_conflito': m['registros_em_conflito'],
                     'em_quantos_datasets': presenca[tipo]}
                    for apelido, contagem in tipos.items()
                    for tipo, m in sorted(contagem.items(), key=lambda item: -item[1]['registros'])]
    return {'atributos': atributos, 'colunas': colunas, 'datasets': resumos,
            'tipos': tabela_tipos, 'compartilhados': compartilhados,
            'conflitos': conflitos, 'presenca': dict(presenca),
            'nome_do_benigno': config['colunas']['nome_do_benigno'].casefold()}


# --------------------------------------------------------------------------------------
# 2. Verificações
# --------------------------------------------------------------------------------------
def verificar(retrato):
    """Confere as contas do passo. Cada item diz se passou e mostra os números usados."""
    itens = []

    def registrar(texto, passou, detalhe, falha_interrompe=True):
        situacao = 'ok' if passou else ('falhou' if falha_interrompe else 'atenção')
        itens.append({'verificacao': texto, 'situacao': situacao, 'detalhe': detalhe})

    registrar('Existe ao menos um atributo numérico comum aos três datasets',
              len(retrato['atributos']) > 0, f"{len(retrato['atributos'])} atributos")
    for apelido, r in retrato['datasets'].items():
        soma_tipos = sum(t['registros'] for t in retrato['tipos'] if t['dataset'] == apelido)
        registrar(f'{apelido}: benignos + ataques = registros válidos',
                  r['benignos'] + r['ataques'] == r['registros'],
                  f"{r['benignos']} + {r['ataques']} = {r['registros']}")
        registrar(f'{apelido}: a soma dos tipos de ataque = ataques',
                  soma_tipos == r['ataques'], f"{soma_tipos} = {r['ataques']}")
        registrar(f'{apelido}: vetores distintos + cópias repetidas = registros válidos',
                  r['vetores_distintos'] + r['copias_repetidas'] == r['registros'],
                  f"{r['vetores_distintos']} + {r['copias_repetidas']} = {r['registros']}")
        registrar(f'{apelido}: distintos benignos + distintos de ataque - grupos em conflito = '
                  'vetores distintos',
                  r['vetores_distintos_benignos'] + r['vetores_distintos_ataques']
                  - r['grupos_em_conflito'] == r['vetores_distintos'],
                  f"{r['vetores_distintos_benignos']} + {r['vetores_distintos_ataques']} - "
                  f"{r['grupos_em_conflito']} = {r['vetores_distintos']}")
        registrar(f'{apelido}: benignos em conflito + ataques em conflito = registros em conflito',
                  r['benignos_em_conflito'] + r['ataques_em_conflito'] == r['registros_em_conflito'],
                  f"{r['benignos_em_conflito']} + {r['ataques_em_conflito']} = "
                  f"{r['registros_em_conflito']}")
        registrar(f'{apelido}: tem benignos e tem ataques',
                  r['benignos'] > 0 and r['ataques'] > 0,
                  f"{r['benignos']} benignos, {r['ataques']} ataques")
        registrar(f'{apelido}: a coluna binária concorda com o tipo de ataque',
                  r['discordancias_entre_rotulos'] == 0,
                  f"{r['discordancias_entre_rotulos']} registros discordam",
                  falha_interrompe=False)
    return itens


# --------------------------------------------------------------------------------------
# 3. Figuras
# --------------------------------------------------------------------------------------
def figura_benigno_e_ataque(retrato, pasta):
    """Um painel por dataset, cada um com a própria escala: benignos e ataques."""
    resumos = retrato['datasets']
    fig, eixos = plt.subplots(1, len(resumos), figsize=(3.6 * len(resumos), 3.9), squeeze=False)
    for ax, (apelido, r) in zip(eixos[0], resumos.items()):
        valores = [r['benignos'], r['ataques']]
        ax.bar(['Benigno', 'Ataque'], valores, .6, color=[BENIGNO, ATAQUE])
        for i, valor in enumerate(valores):
            ax.text(i, valor, f"{milhar(valor)}\n{pct(valor, r['registros'])}",
                    ha='center', va='bottom', fontsize=8)
        ax.set_ylim(0, max(valores) * 1.22)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_title(f"{apelido}: {milhar(r['registros'])} registros", loc='left')
    partes = [f"{pct(r['benignos'], r['registros'])} no {apelido}" for apelido, r in resumos.items()]
    fig.suptitle('Tráfego benigno: ' + enumerar(partes), x=.01, ha='left')
    fig.text(.01, -.02, 'Cada painel tem a própria escala. Registros válidos, antes de '
             'qualquer undersampling.', fontsize=8, color=CINZA)
    fig.tight_layout()
    return salvar(fig, pasta, 'p01_a_benigno_e_ataque')


def figura_tipos_de_ataque(retrato, pasta):
    """Tipos de ataque de cada dataset, coloridos pelo número de datasets em que aparecem."""
    resumos = retrato['datasets']
    maior = max((r['tipos_de_ataque'] for r in resumos.values()), default=1)
    fig, eixos = plt.subplots(1, len(resumos), figsize=(4.4 * len(resumos), .3 * maior + 1.8),
                              squeeze=False)
    for ax, apelido in zip(eixos[0], resumos):
        linhas = [t for t in retrato['tipos'] if t['dataset'] == apelido][::-1]
        nomes = [t['tipo'] for t in linhas]
        valores = [t['registros'] for t in linhas]
        cores = [COR_POR_PRESENCA.get(t['em_quantos_datasets'], COR_POR_PRESENCA[3])
                 for t in linhas]
        ax.barh(nomes, valores, color=cores)
        for i, valor in enumerate(valores):
            ax.text(valor * 1.15, i, milhar(valor), va='center', fontsize=7.5)
        ax.set_xscale('log')
        ax.set_xlim(.8, max(valores, default=1) * 40)
        ax.xaxis.set_visible(False)   # o comprimento é só visual; o número está escrito
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(axis='y', labelsize=8)
        ax.set_title(f"{apelido}: {len(linhas)} tipos de ataque", loc='left')
    presenca = Counter(retrato['presenca'].values())
    fig.suptitle(f"Dos {len(retrato['presenca'])} nomes de tipo de ataque, {presenca.get(3, 0)} "
                 f"aparecem nos três datasets, {presenca.get(2, 0)} em dois e "
                 f"{presenca.get(1, 0)} em um só", x=.01, ha='left')
    legenda = [plt.Rectangle((0, 0), 1, 1, color=COR_POR_PRESENCA[n]) for n in (3, 2, 1)]
    fig.legend(legenda, ['nome presente nos três datasets', 'em dois', 'em um só'],
               ncol=3, loc='lower right', bbox_to_anchor=(.99, 0), fontsize=8, frameon=False)
    fig.text(.01, .0, 'Comprimento das barras em escala logarítmica; o número é a contagem '
             'de registros.', fontsize=8, color=CINZA)
    fig.tight_layout(rect=[0, .07, 1, 1])
    return salvar(fig, pasta, 'p01_b_tipos_de_ataque')


def figura_registros_repetidos(retrato, pasta):
    """Quanto de cada dataset é cópia idêntica de outro registro do mesmo dataset."""
    resumos = retrato['datasets']
    fig, eixos = plt.subplots(1, len(resumos), figsize=(3.6 * len(resumos), 3.9), squeeze=False)
    for ax, (apelido, r) in zip(eixos[0], resumos.items()):
        valores = [r['vetores_distintos'], r['copias_repetidas']]
        ax.bar(['Registros\ndistintos', 'Cópias\nrepetidas'], valores, .6, color=[BENIGNO, CINZA])
        for i, valor in enumerate(valores):
            ax.text(i, valor, f"{milhar(valor)}\n{pct(valor, r['registros'])}",
                    ha='center', va='bottom', fontsize=8)
        ax.set_ylim(0, max(max(valores), 1) * 1.22)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_title(f"{apelido}: {milhar(r['registros'])} registros", loc='left')
        ax.set_xlabel(f"Rótulos em conflito: {milhar(r['grupos_em_conflito'])} grupos, "
                      f"{milhar(r['registros_em_conflito'])} registros", fontsize=8)
    partes = [f"{pct(r['copias_repetidas'], r['registros'])} no {apelido}"
              for apelido, r in resumos.items()]
    fig.suptitle('Cópias repetidas: ' + enumerar(partes), x=.01, ha='left')
    fig.text(.01, -.02, 'Cópia repetida: registro com os mesmos valores de outro em todos os '
             'atributos. Conflito: cópias idênticas com rótulos diferentes (benigno e ataque).',
             fontsize=8, color=CINZA)
    fig.tight_layout()
    return salvar(fig, pasta, 'p01_c_registros_repetidos')


def figura_rotulos_em_conflito(retrato, pasta):
    """Quem está nos grupos em conflito: benignos e cada tipo de ataque, por dataset."""
    resumos = retrato['datasets']
    benigno_nome = retrato['nome_do_benigno']
    linhas_por_dataset = {apelido: [c for c in retrato['conflitos'] if c['dataset'] == apelido][::-1]
                          for apelido in resumos}
    maior = max((len(linhas) for linhas in linhas_por_dataset.values()), default=1)
    fig, eixos = plt.subplots(1, len(resumos), figsize=(4.4 * len(resumos), .32 * max(maior, 3) + 1.9),
                              squeeze=False)
    for ax, (apelido, r) in zip(eixos[0], resumos.items()):
        linhas = linhas_por_dataset[apelido]
        nomes = ['benigno' if c['rotulo'] == benigno_nome else c['rotulo'] for c in linhas]
        valores = [c['registros_em_conflito'] for c in linhas]
        cores = [BENIGNO if c['rotulo'] == benigno_nome else ATAQUE for c in linhas]
        ax.barh(nomes, valores, color=cores)
        for i, valor in enumerate(valores):
            ax.text(valor * 1.15, i, milhar(valor), va='center', fontsize=7.5)
        ax.set_xscale('log')
        ax.set_xlim(.8, max(valores, default=1) * 40)
        ax.xaxis.set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(axis='y', labelsize=8)
        ax.set_title(f"{apelido}: {milhar(r['registros_em_conflito'])} registros em conflito "
                     f"({pct(r['registros_em_conflito'], r['registros'], 2)})", loc='left')
    # Duas casas: no UNSW e no ToN a parte em conflito é menor que 0,1 %.
    partes = [f"{pct(r['registros_em_conflito'], r['registros'], 2)} no {apelido}"
              for apelido, r in resumos.items()]
    fig.suptitle('Registros com rótulos em conflito: ' + enumerar(partes), x=.01, ha='left')
    fig.text(.01, .0, 'Conflito: registros com os mesmos atributos, uns rotulados como benigno e '
             'outros como ataque. Comprimento das barras em escala logarítmica.',
             fontsize=8, color=CINZA)
    fig.tight_layout(rect=[0, .05, 1, 1])
    return salvar(fig, pasta, 'p01_d_rotulos_em_conflito')


# --------------------------------------------------------------------------------------
# 4. Execução
# --------------------------------------------------------------------------------------
def executar(caminho_config=None, pasta=PASTA):
    pasta = Path(pasta)
    config = configuracao.carregar(caminho_config)
    retrato = retratar(config)
    verificacoes = verificar(retrato)

    resultados = pasta / 'resultados'
    salvar_json(resultados / 'p01_resumo.json', {
        'atributos': retrato['atributos'],
        'quantidade_de_atributos': len(retrato['atributos']),
        'datasets': retrato['datasets'],
        'vetores_identicos_entre_datasets': retrato['compartilhados'],
    })
    salvar_csv(resultados / 'p01_resumo.csv', list(retrato['datasets'].values()))
    salvar_csv(resultados / 'p01_tipos_de_ataque.csv', retrato['tipos'],
               ['dataset', 'tipo', 'registros', 'parte_dos_ataques', 'vetores_distintos',
                'registros_em_conflito', 'em_quantos_datasets'])
    salvar_csv(resultados / 'p01_conflitos.csv', retrato['conflitos'],
               ['dataset', 'rotulo', 'registros_em_conflito'])
    salvar_csv(resultados / 'p01_colunas.csv', retrato['colunas'])
    salvar_json(resultados / 'p01_verificacoes.json', verificacoes)

    figuras = pasta / 'figuras'
    figura_benigno_e_ataque(retrato, figuras)
    figura_tipos_de_ataque(retrato, figuras)
    figura_registros_repetidos(retrato, figuras)
    figura_rotulos_em_conflito(retrato, figuras)

    print(f"\nAtributos comuns aos três datasets: {len(retrato['atributos'])}")
    for apelido, r in retrato['datasets'].items():
        print(f"{apelido}: {milhar(r['registros'])} registros válidos "
              f"({milhar(r['registros_invalidos'])} inválidos descartados); "
              f"benigno {pct(r['benignos'], r['registros'])}; "
              f"{r['tipos_de_ataque']} tipos de ataque; "
              f"cópias repetidas {pct(r['copias_repetidas'], r['registros'])}; "
              f"{milhar(r['grupos_em_conflito'])} grupos em conflito, com "
              f"{milhar(r['benignos_em_conflito'])} benignos e "
              f"{milhar(r['ataques_em_conflito'])} ataques; vetores distintos: "
              f"{milhar(r['vetores_distintos_benignos'])} benignos e "
              f"{milhar(r['vetores_distintos_ataques'])} de ataque")
    for item in retrato['compartilhados']:
        print(f"Vetores idênticos entre {item['datasets']}: {milhar(item['vetores_identicos'])}")
    print('\nVerificações:')
    for item in verificacoes:
        print(f"  [{item['situacao']}] {item['verificacao']} ({item['detalhe']})")
    falhas = [item for item in verificacoes if item['situacao'] == 'falhou']
    print(f"\nResultados em {resultados}\nFiguras em {figuras}")
    return retrato, verificacoes, falhas


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    argumentos.add_argument('--config', default=None, help='caminho de outro config.yaml')
    opcoes = argumentos.parse_args()
    _, _, falhas = executar(opcoes.config)
    if falhas:
        print(f'\n{len(falhas)} verificação(ões) falharam. Confira antes de seguir.')
        sys.exit(1)


if __name__ == '__main__':
    main()
