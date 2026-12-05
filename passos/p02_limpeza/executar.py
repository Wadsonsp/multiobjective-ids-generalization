"""Passo 2 — Limpeza: retirar cópias repetidas e rótulos em conflito.

Pergunta: quanto de cada dataset sobra depois de retirar as cópias e os conflitos?

O que este script faz, em cada dataset:
  1. primeira leitura: calcula a assinatura de cada registro (um número igual para registros
     com os mesmos 37 atributos) e guarda o rótulo e o tipo de ataque;
  2. decide quais registros ficam:
       a. cópias: registros com os mesmos atributos e o mesmo rótulo viram um só;
       b. conflitos: combinações que aparecem como benigno e como ataque saem por inteiro;
  3. segunda leitura: grava em dados/p02_limpo/ só os registros que ficam, com o tipo de
     ataque mais frequente do grupo e o número de cópias que cada um representa;
  4. relê o arquivo gravado e confere que não sobrou cópia nem conflito;
  5. grava as tabelas em resultados/ e as figuras em figuras/.

Como rodar, a partir da raiz do projeto:
    python passos/p02_limpeza/executar.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import configuracao, dados, limpeza  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.graficos import ATAQUE, BENIGNO, CINZA, plt, salvar  # noqa: E402
from ids.texto import br, milhar, pct  # noqa: E402

PASTA = Path(__file__).resolve().parent
SUBPASTA_DOS_DADOS = 'p02_limpo'


def enumerar(partes):
    """['a', 'b', 'c'] -> 'a, b e c'."""
    partes = list(partes)
    return partes[0] if len(partes) == 1 else ', '.join(partes[:-1]) + ' e ' + partes[-1]


# --------------------------------------------------------------------------------------
# 1. Limpeza de um dataset
# --------------------------------------------------------------------------------------
def gravar_limpo(config, apelido, atributos, plano, nomes, destino):
    """Segunda leitura: grava só os registros escolhidos, na ordem em que aparecem."""
    total = plano['total']
    fica = np.zeros(total, dtype=bool)
    fica[plano['manter']] = True
    copias = np.zeros(total, dtype=np.int32)
    copias[plano['manter']] = plano['copias']
    tipo = np.zeros(total, dtype=np.int16)
    tipo[plano['manter']] = plano['tipo']
    nomes = np.array(nomes, dtype=object)

    esquema = pa.schema([(nome, pa.float32()) for nome in atributos]
                        + [('ataque', pa.int8()), ('tipo', pa.string()), ('copias', pa.int32())])
    destino.parent.mkdir(parents=True, exist_ok=True)
    inicio = 0
    with pq.ParquetWriter(destino, esquema, compression='zstd') as escritor:
        for lote in dados.ler_em_lotes(config, apelido, atributos):
            fim = inicio + len(lote['X'])
            escolhidos = fica[inicio:fim]
            if escolhidos.any():
                X = lote['X'][escolhidos]
                colunas = [pa.array(X[:, j]) for j in range(len(atributos))]
                colunas.append(pa.array(lote['ataque'][escolhidos].astype(np.int8)))
                colunas.append(pa.array(nomes[tipo[inicio:fim][escolhidos]].tolist(), pa.string()))
                colunas.append(pa.array(copias[inicio:fim][escolhidos]))
                escritor.write_table(pa.Table.from_arrays(colunas, schema=esquema))
            inicio = fim
    assert inicio == total, 'a segunda leitura não encontrou os mesmos registros da primeira'


def conferir_arquivo(caminho, atributos, lote):
    """Relê o arquivo limpo e conta registros, classes, cópias e conflitos que sobraram."""
    assinaturas, ataques = [], []
    for parte in pq.ParquetFile(caminho).iter_batches(batch_size=lote,
                                                      columns=atributos + ['ataque']):
        tabela = parte.to_pandas()
        assinaturas.append(dados.assinaturas(tabela[atributos].to_numpy(dtype=np.float32)))
        ataques.append(tabela['ataque'].to_numpy().astype(bool))
    assinatura = np.concatenate(assinaturas) if assinaturas else np.array([], np.uint64)
    ataque = np.concatenate(ataques) if ataques else np.array([], bool)
    distintas = len(np.unique(assinatura))
    conflitos = len(np.intersect1d(np.unique(assinatura[~ataque]), np.unique(assinatura[ataque]),
                                   assume_unique=True))
    return {'registros': len(assinatura), 'benignos': int((~ataque).sum()),
            'ataques': int(ataque.sum()), 'copias_que_sobraram': len(assinatura) - distintas,
            'conflitos_que_sobraram': conflitos}


def limpar_dataset(config, apelido, atributos, pasta_dos_dados):
    benigno_nome = config['colunas']['nome_do_benigno'].casefold()
    assinatura, ataque, tipo, nomes, lidos = dados.ler_assinaturas(config, apelido, atributos)
    posto = np.argsort(np.argsort(nomes)) if nomes else np.array([], int)
    plano = limpeza.planejar(assinatura, ataque, tipo, posto)
    plano['total'] = len(assinatura)

    destino = pasta_dos_dados / f'{apelido}.parquet'
    gravar_limpo(config, apelido, atributos, plano, nomes, destino)
    conferido = conferir_arquivo(destino, atributos, config['leitura']['lote'])

    c = plano['contagens']
    sem_copias = c['benignos_sem_copias'] + c['ataques_sem_copias']
    resumo = {
        'dataset': apelido,
        'registros_no_arquivo_original': lidos,
        'registros_antes': c['registros_antes'],
        'benignos_antes': c['benignos_antes'],
        'ataques_antes': c['ataques_antes'],
        'copias_retiradas': c['registros_antes'] - sem_copias,
        'maior_grupo_de_copias': c['maior_grupo_de_copias'],
        'registros_sem_copias': sem_copias,
        'benignos_sem_copias': c['benignos_sem_copias'],
        'ataques_sem_copias': c['ataques_sem_copias'],
        'grupos_em_conflito': c['grupos_em_conflito'],
        'conflitos_retirados': 2 * c['grupos_em_conflito'],
        'registros_depois': conferido['registros'],
        'benignos_depois': conferido['benignos'],
        'ataques_depois': conferido['ataques'],
        'copias_que_sobraram': conferido['copias_que_sobraram'],
        'conflitos_que_sobraram': conferido['conflitos_que_sobraram'],
        'arquivo': f'{SUBPASTA_DOS_DADOS}/{destino.name}',
        'tamanho_mb': round(destino.stat().st_size / 1e6, 1),
    }
    # Tipos de ataque antes e depois (depois: o tipo mais frequente de cada grupo que ficou).
    antes = np.bincount(tipo, minlength=len(nomes))
    depois = np.bincount(plano['tipo'], minlength=len(nomes))
    ataques_depois = int(sum(depois[i] for i, nome in enumerate(nomes) if nome != benigno_nome))
    tipos = [{'dataset': apelido, 'tipo': nome,
              'registros_antes': int(antes[i]), 'registros_depois': int(depois[i]),
              'parte_dos_ataques_antes': round(antes[i] / max(c['ataques_antes'], 1), 6),
              'parte_dos_ataques_depois': round(depois[i] / max(ataques_depois, 1), 6)}
             for i, nome in enumerate(nomes) if nome != benigno_nome]
    tipos.sort(key=lambda linha: -linha['registros_depois'])
    return resumo, tipos


# --------------------------------------------------------------------------------------
# 2. Verificações
# --------------------------------------------------------------------------------------
def verificar(resumos, passo1):
    itens = []

    def registrar(texto, passou, detalhe, falha_interrompe=True):
        situacao = 'ok' if passou else ('falhou' if falha_interrompe else 'atenção')
        itens.append({'verificacao': texto, 'situacao': situacao, 'detalhe': detalhe})

    for apelido, r in resumos.items():
        registrar(f'{apelido}: registros sem cópias - conflitos retirados = registros depois',
                  r['registros_sem_copias'] - r['conflitos_retirados'] == r['registros_depois'],
                  f"{r['registros_sem_copias']} - {r['conflitos_retirados']} = {r['registros_depois']}")
        registrar(f'{apelido}: benignos + ataques = registros depois',
                  r['benignos_depois'] + r['ataques_depois'] == r['registros_depois'],
                  f"{r['benignos_depois']} + {r['ataques_depois']} = {r['registros_depois']}")
        registrar(f'{apelido}: o arquivo limpo não tem cópias repetidas',
                  r['copias_que_sobraram'] == 0, f"{r['copias_que_sobraram']} cópias")
        registrar(f'{apelido}: o arquivo limpo não tem rótulos em conflito',
                  r['conflitos_que_sobraram'] == 0, f"{r['conflitos_que_sobraram']} conflitos")
        registrar(f'{apelido}: sobraram benignos e ataques',
                  r['benignos_depois'] > 0 and r['ataques_depois'] > 0,
                  f"{r['benignos_depois']} benignos, {r['ataques_depois']} ataques")
        p1 = (passo1 or {}).get(apelido)
        if p1 is None:
            registrar(f'{apelido}: confere com o Passo 1', False,
                      'não encontrei o resumo do Passo 1', falha_interrompe=False)
            continue
        registrar(f'{apelido}: os registros de entrada são os do Passo 1',
                  r['registros_antes'] == p1['registros'],
                  f"{r['registros_antes']} = {p1['registros']}")
        esperado = p1['vetores_distintos'] - p1['grupos_em_conflito']
        registrar(f'{apelido}: registros depois = distintos - grupos em conflito do Passo 1',
                  r['registros_depois'] == esperado, f"{r['registros_depois']} = {esperado}")
    return itens


# --------------------------------------------------------------------------------------
# 3. Figuras
# --------------------------------------------------------------------------------------
def figura_antes_e_depois(resumos, pasta):
    """Um painel por dataset: benignos e ataques antes e depois da limpeza."""
    fig, eixos = plt.subplots(1, len(resumos), figsize=(3.7 * len(resumos), 4.2), squeeze=False)
    for ax, (apelido, r) in zip(eixos[0], resumos.items()):
        topo = r['registros_antes']
        for i, sufixo in enumerate(('antes', 'depois')):
            ben, atq = r[f'benignos_{sufixo}'], r[f'ataques_{sufixo}']
            ax.bar(i, ben, .6, color=BENIGNO, label='Benigno' if i == 0 else None)
            ax.bar(i, atq, .6, bottom=ben, color=ATAQUE, label='Ataque' if i == 0 else None)
            ax.text(i, ben + atq + topo * .02,
                    f"{milhar(ben + atq)} registros\n{pct(ben, ben + atq)} benigno",
                    ha='center', va='bottom', fontsize=8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Antes', 'Depois da limpeza'])
        ax.set_xlim(-.6, 1.6)
        ax.set_ylim(0, topo * 1.2)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_title(f"{apelido}: ficam {pct(r['registros_depois'], r['registros_antes'])} "
                     'dos registros', loc='left')
    partes = [f"{pct(r['registros_depois'], r['registros_antes'])} do {apelido}"
              for apelido, r in resumos.items()]
    fig.suptitle('Depois de retirar cópias e conflitos ficam ' + enumerar(partes), x=.01, ha='left')
    conflitos = [f"{milhar(r['conflitos_retirados'])} no {apelido}" for apelido, r in resumos.items()]
    fig.legend(*eixos[0][0].get_legend_handles_labels(), ncol=2, loc='lower right',
               bbox_to_anchor=(.99, 0), fontsize=8, frameon=False)
    fig.text(.01, .0, 'Cada painel tem a própria escala. Registros em conflito retirados depois '
             'das cópias: ' + enumerar(conflitos) + '.', fontsize=8, color=CINZA)
    fig.tight_layout(rect=[0, .06, 1, 1])
    return salvar(fig, pasta, 'p02_a_antes_e_depois')


def figura_tipos_de_ataque(tipos, resumos, pasta):
    """Parte de cada tipo de ataque no total de ataques, antes e depois da limpeza."""
    por_dataset = {apelido: [t for t in tipos if t['dataset'] == apelido][::-1]
                   for apelido in resumos}
    maior = max((len(linhas) for linhas in por_dataset.values()), default=1)
    fig, eixos = plt.subplots(1, len(resumos), figsize=(4.6 * len(resumos), .42 * maior + 1.9),
                              squeeze=False)
    lideres = []
    for ax, (apelido, linhas) in zip(eixos[0], por_dataset.items()):
        posicoes = np.arange(len(linhas))
        antes = [100 * t['parte_dos_ataques_antes'] for t in linhas]
        depois = [100 * t['parte_dos_ataques_depois'] for t in linhas]
        ax.barh(posicoes + .2, antes, .38, color=CINZA, label='Antes')
        ax.barh(posicoes - .2, depois, .38, color=ATAQUE, label='Depois da limpeza')
        for y, valor in zip(posicoes + .2, antes):
            ax.text(valor + 1, y, br(valor, 1) + ' %', va='center', fontsize=7, color=CINZA)
        for y, valor in zip(posicoes - .2, depois):
            ax.text(valor + 1, y, br(valor, 1) + ' %', va='center', fontsize=7)
        ax.set_yticks(posicoes)
        ax.set_yticklabels([t['tipo'] for t in linhas], fontsize=8)
        ax.set_xlim(0, 118)
        ax.xaxis.set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_title(f"{apelido}: {milhar(resumos[apelido]['ataques_depois'])} ataques depois "
                     'da limpeza', loc='left')
        if linhas:
            lider = linhas[-1]
            lideres.append(f"{lider['tipo']} no {apelido} "
                           f"({br(100 * lider['parte_dos_ataques_depois'], 1)} %)")
    fig.suptitle('Tipo de ataque mais presente depois da limpeza: ' + enumerar(lideres),
                 x=.01, ha='left')
    fig.legend(*eixos[0][0].get_legend_handles_labels(), ncol=2, loc='lower right',
               bbox_to_anchor=(.99, 0), fontsize=8, frameon=False)
    fig.text(.01, .0, 'Parte de cada tipo no total de ataques do dataset. Depois da limpeza, '
             'cada combinação de atributos conta uma vez.', fontsize=8, color=CINZA)
    fig.tight_layout(rect=[0, .05, 1, 1])
    return salvar(fig, pasta, 'p02_b_tipos_de_ataque_antes_e_depois')


# --------------------------------------------------------------------------------------
# 4. Execução
# --------------------------------------------------------------------------------------
def executar(caminho_config=None, pasta=PASTA, resumo_do_passo1=None):
    pasta = Path(pasta)
    config = configuracao.carregar(caminho_config)
    atributos, _ = dados.descrever_colunas(config)
    pasta_dos_dados = Path(config['dados']['pasta']) / SUBPASTA_DOS_DADOS

    resumos, tipos = {}, []
    for apelido in config['datasets']['arquivos']:
        print(f'Limpando {apelido}...', flush=True)
        resumos[apelido], do_dataset = limpar_dataset(config, apelido, atributos, pasta_dos_dados)
        tipos += do_dataset

    # O Passo 1 já contou os registros distintos e os conflitos; os números têm de bater.
    if resumo_do_passo1 is None:
        resumo_do_passo1 = (PASTA.parent / 'p01_retrato_dos_datasets' / 'resultados'
                            / 'p01_resumo.json')
    passo1 = (ler_json(resumo_do_passo1)['datasets'] if Path(resumo_do_passo1).exists() else None)
    verificacoes = verificar(resumos, passo1)

    resultados = pasta / 'resultados'
    salvar_json(resultados / 'p02_resumo.json', {'atributos': atributos, 'datasets': resumos})
    salvar_csv(resultados / 'p02_resumo.csv', list(resumos.values()))
    salvar_csv(resultados / 'p02_tipos_de_ataque.csv', tipos)
    salvar_json(resultados / 'p02_verificacoes.json', verificacoes)
    figuras = pasta / 'figuras'
    figura_antes_e_depois(resumos, figuras)
    figura_tipos_de_ataque(tipos, resumos, figuras)

    print()
    for apelido, r in resumos.items():
        print(f"{apelido}: {milhar(r['registros_antes'])} registros antes; "
              f"{milhar(r['copias_retiradas'])} cópias retiradas; "
              f"{milhar(r['conflitos_retirados'])} registros em conflito retirados; "
              f"ficam {milhar(r['registros_depois'])} "
              f"({pct(r['registros_depois'], r['registros_antes'])}): "
              f"{milhar(r['benignos_depois'])} benignos e {milhar(r['ataques_depois'])} ataques; "
              f"arquivo de {r['tamanho_mb']} MB")
    print('\nVerificações:')
    for item in verificacoes:
        print(f"  [{item['situacao']}] {item['verificacao']} ({item['detalhe']})")
    falhas = [item for item in verificacoes if item['situacao'] == 'falhou']
    print(f"\nDatasets limpos em {pasta_dos_dados}\nResultados em {resultados}\nFiguras em {figuras}")
    return resumos, tipos, verificacoes, falhas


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
