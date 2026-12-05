"""Passo 3 — Divisão de cada dataset limpo em 70 % treino, 15 % validação e 15 % teste.

Pergunta: a divisão em 70, 15 e 15 manteve a composição nas três partes?

Papel de cada parte:
  treino      o modelo aprende com ela (e só ela será balanceada, no Passo 4);
  validação   o NSGA-II usa para dar nota a cada seleção de atributos;
  teste       fica guardada e é lida uma única vez, no fim.

A divisão é estratificada pelo tipo do registro (benigno ou o nome do tipo de ataque).
Estratificar é sortear dentro de cada tipo, e não no dataset inteiro. Faço assim porque:
  1. cada parte precisa ser uma miniatura do dataset, com a mesma proporção de benigno e
     de ataque, para as notas da validação e do teste serem comparáveis;
  2. a validação guia a busca e o teste dá o número final; se as duas não se parecem, a
     busca otimiza para uma coisa e o resultado mede outra;
  3. em um sorteio simples, um tipo raro pode ficar sem nenhum registro na validação ou no
     teste, e aí não há como medir o modelo naquele tipo.
A explicação completa e a conta do item 3 estão em ids/divisao.py.

O que este script faz, em cada dataset:
  1. lê o tipo de cada registro do dataset limpo (Passo 2);
  2. sorteia a parte de cada registro, tipo por tipo, com a seed da configuração;
  3. grava treino, validação e teste em dados/p03_divisao/<dataset>/;
  4. relê os três arquivos e confere tamanhos, composição e que nenhum registro aparece em
     duas partes;
  5. calcula, para comparação, o risco que um sorteio simples traria aos tipos raros.

Como rodar, a partir da raiz do projeto:
    python passos/p03_divisao_70_15_15/executar.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import configuracao, dados, divisao  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.graficos import ATAQUE, BENIGNO, CINZA, plt, salvar  # noqa: E402
from ids.texto import br, milhar, pct  # noqa: E402

PASTA = Path(__file__).resolve().parent
ENTRADA = 'p02_limpo'
SAIDA = 'p03_divisao'
NOMES = {'treino': 'Treino', 'validacao': 'Validação', 'teste': 'Teste'}
CORES_DAS_PARTES = {'treino': '#444444', 'validacao': '#56B4E9', 'teste': '#009E73'}


def enumerar(partes):
    """['a', 'b', 'c'] -> 'a, b e c'."""
    partes = list(partes)
    return partes[0] if len(partes) == 1 else ', '.join(partes[:-1]) + ' e ' + partes[-1]


# --------------------------------------------------------------------------------------
# 1. Divisão de um dataset
# --------------------------------------------------------------------------------------
def gravar_partes(origem, parte, pasta, lote):
    """Lê o dataset limpo em lotes e escreve cada registro no arquivo da sua parte."""
    pasta.mkdir(parents=True, exist_ok=True)
    arquivo = pq.ParquetFile(origem)
    escritores = [pq.ParquetWriter(pasta / f'{nome}.parquet', arquivo.schema_arrow,
                                   compression='zstd') for nome in divisao.PARTES]
    inicio = 0
    try:
        for bloco in arquivo.iter_batches(batch_size=lote):
            fim = inicio + bloco.num_rows
            desta = parte[inicio:fim]
            for codigo, escritor in enumerate(escritores):
                escolhidos = np.flatnonzero(desta == codigo)
                if len(escolhidos):
                    escritor.write_batch(bloco.take(escolhidos))
            inicio = fim
    finally:
        for escritor in escritores:
            escritor.close()
    assert inicio == len(parte), 'o arquivo limpo mudou entre a leitura e a gravação'


def conferir_partes(pasta, atributos, lote):
    """Relê os três arquivos: tamanho, classes, tipos e assinaturas de cada parte."""
    lidas = {}
    for nome in divisao.PARTES:
        assinaturas, ataques, tipos = [], [], []
        for bloco in pq.ParquetFile(pasta / f'{nome}.parquet').iter_batches(
                batch_size=lote, columns=atributos + ['ataque', 'tipo']):
            tabela = bloco.to_pandas()
            assinaturas.append(dados.assinaturas(tabela[atributos].to_numpy(dtype=np.float32)))
            ataques.append(tabela['ataque'].to_numpy().astype(bool))
            tipos.append(tabela['tipo'].to_numpy(dtype=object))
        lidas[nome] = {
            'assinatura': np.concatenate(assinaturas) if assinaturas else np.array([], np.uint64),
            'ataque': np.concatenate(ataques) if ataques else np.array([], bool),
            'tipo': np.concatenate(tipos) if tipos else np.array([], object),
        }
    return lidas


def dividir_dataset(config, apelido, atributos, pasta_dos_dados):
    benigno_nome = config['colunas']['nome_do_benigno'].casefold()
    proporcoes = [config['divisao'][nome] for nome in divisao.PARTES]
    origem = pasta_dos_dados / ENTRADA / f'{apelido}.parquet'
    tipo = pq.read_table(origem, columns=['tipo']).column('tipo').to_numpy(zero_copy_only=False)

    parte = divisao.dividir_estratificado(tipo, proporcoes, config['seed'])
    destino = pasta_dos_dados / SAIDA / apelido
    gravar_partes(origem, parte, destino, config['leitura']['lote'])
    lidas = conferir_partes(destino, atributos, config['leitura']['lote'])

    total = len(tipo)
    resumo = {'dataset': apelido, 'registros': total,
              'benignos': int((tipo == benigno_nome).sum()),
              'ataques': int((tipo != benigno_nome).sum())}
    for nome in divisao.PARTES:
        ataque = lidas[nome]['ataque']
        resumo[f'{nome}_registros'] = len(ataque)
        resumo[f'{nome}_benignos'] = int((~ataque).sum())
        resumo[f'{nome}_ataques'] = int(ataque.sum())
    # Nenhum registro pode aparecer em duas partes (o Passo 2 já tirou as cópias).
    pares = [('treino', 'validacao'), ('treino', 'teste'), ('validacao', 'teste')]
    resumo['registros_em_duas_partes'] = int(sum(
        len(np.intersect1d(lidas[a]['assinatura'], lidas[b]['assinatura'])) for a, b in pares))

    # Tabela por tipo: quantos registros em cada parte e o risco de um sorteio simples.
    tamanhos = [resumo[f'{nome}_registros'] for nome in divisao.PARTES]
    tipos = []
    for nome_do_tipo in sorted(set(tipo.tolist())):
        linha = {'dataset': apelido, 'tipo': nome_do_tipo,
                 'registros': int((tipo == nome_do_tipo).sum())}
        for nome in divisao.PARTES:
            linha[nome] = int((lidas[nome]['tipo'] == nome_do_tipo).sum())
        linha['chance_de_parte_vazia_no_sorteio_simples'] = round(
            divisao.chance_de_parte_vazia(linha['registros'], tamanhos), 6)
        tipos.append(linha)
    tipos.sort(key=lambda linha: -linha['registros'])
    return resumo, tipos


# --------------------------------------------------------------------------------------
# 2. Verificações
# --------------------------------------------------------------------------------------
def verificar(resumos, tipos, passo2, proporcoes):
    itens = []

    def registrar(texto, passou, detalhe, falha_interrompe=True):
        situacao = 'ok' if passou else ('falhou' if falha_interrompe else 'atenção')
        itens.append({'verificacao': texto, 'situacao': situacao, 'detalhe': detalhe})

    for apelido, r in resumos.items():
        tamanhos = [r[f'{nome}_registros'] for nome in divisao.PARTES]
        registrar(f'{apelido}: treino + validação + teste = registros do dataset limpo',
                  sum(tamanhos) == r['registros'],
                  f"{' + '.join(str(t) for t in tamanhos)} = {r['registros']}")
        partes = [t / r['registros'] for t in tamanhos]
        registrar(f'{apelido}: as partes têm 70 %, 15 % e 15 % (tolerância de 0,1 ponto)',
                  all(abs(p - alvo) <= .001 for p, alvo in zip(partes, proporcoes)),
                  ', '.join(br(100 * p, 2) + ' %' for p in partes))
        benigno = [r[f'{nome}_benignos'] / max(r[f'{nome}_registros'], 1) for nome in divisao.PARTES]
        geral = r['benignos'] / r['registros']
        registrar(f'{apelido}: a proporção de benigno é a mesma nas três partes '
                  '(tolerância de 0,1 ponto)',
                  all(abs(b - geral) <= .001 for b in benigno),
                  ', '.join(br(100 * b, 2) + ' %' for b in benigno)
                  + f' (dataset: {br(100 * geral, 2)} %)')
        registrar(f'{apelido}: nenhum registro aparece em duas partes',
                  r['registros_em_duas_partes'] == 0, f"{r['registros_em_duas_partes']} registros")
        faltando = [t['tipo'] for t in tipos if t['dataset'] == apelido and t['registros'] >= 3
                    and min(t[nome] for nome in divisao.PARTES) == 0]
        registrar(f'{apelido}: todo tipo com 3 registros ou mais aparece nas três partes',
                  not faltando, 'todos aparecem' if not faltando else 'faltam: ' + ', '.join(faltando))
        p2 = (passo2 or {}).get(apelido)
        if p2 is None:
            registrar(f'{apelido}: confere com o Passo 2', False,
                      'não encontrei o resumo do Passo 2', falha_interrompe=False)
        else:
            registrar(f'{apelido}: os registros de entrada são os do Passo 2',
                      r['registros'] == p2['registros_depois'],
                      f"{r['registros']} = {p2['registros_depois']}")
    return itens


# --------------------------------------------------------------------------------------
# 3. Figuras
# --------------------------------------------------------------------------------------
def figura_partes(resumos, pasta):
    """Um painel por dataset: tamanho e composição de treino, validação e teste."""
    fig, eixos = plt.subplots(1, len(resumos), figsize=(3.9 * len(resumos), 4.2), squeeze=False)
    for ax, (apelido, r) in zip(eixos[0], resumos.items()):
        topo = r['treino_registros']
        for i, nome in enumerate(divisao.PARTES):
            ben, atq = r[f'{nome}_benignos'], r[f'{nome}_ataques']
            ax.bar(i, ben, .62, color=BENIGNO, label='Benigno' if i == 0 else None)
            ax.bar(i, atq, .62, bottom=ben, color=ATAQUE, label='Ataque' if i == 0 else None)
            ax.text(i, ben + atq + topo * .02,
                    f"{milhar(ben + atq)}\n{pct(ben, ben + atq)} benigno",
                    ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(len(divisao.PARTES)))
        ax.set_xticklabels([NOMES[nome] for nome in divisao.PARTES])
        ax.set_ylim(0, topo * 1.2)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_title(f"{apelido}: {milhar(r['registros'])} registros", loc='left')
    partes = [f"{pct(r['benignos'], r['registros'])} no {apelido}" for apelido, r in resumos.items()]
    fig.suptitle('As três partes mantêm a proporção de benigno de cada dataset: '
                 + enumerar(partes), x=.01, ha='left')
    fig.legend(*eixos[0][0].get_legend_handles_labels(), ncol=2, loc='lower right',
               bbox_to_anchor=(.99, 0), fontsize=8, frameon=False)
    fig.text(.01, .0, 'Cada painel tem a própria escala. Divisão estratificada pelo tipo do '
             'registro. Nenhuma parte foi balanceada.', fontsize=8, color=CINZA)
    fig.tight_layout(rect=[0, .06, 1, 1])
    return salvar(fig, pasta, 'p03_a_partes')


def figura_tipos_por_parte(tipos, resumos, benigno_nome, pasta):
    """Parte de cada tipo de ataque no total de ataques, em cada uma das três partes."""
    por_dataset = {apelido: [t for t in tipos if t['dataset'] == apelido
                             and t['tipo'] != benigno_nome][::-1] for apelido in resumos}
    maior = max((len(linhas) for linhas in por_dataset.values()), default=1)
    fig, eixos = plt.subplots(1, len(resumos), figsize=(4.6 * len(resumos), .5 * maior + 1.9),
                              squeeze=False)
    for ax, (apelido, linhas) in zip(eixos[0], por_dataset.items()):
        posicoes = np.arange(len(linhas))
        for k, nome in enumerate(divisao.PARTES):
            total = max(resumos[apelido][f'{nome}_ataques'], 1)
            valores = [100 * t[nome] / total for t in linhas]
            ax.barh(posicoes + (1 - k) * .27, valores, .25, color=CORES_DAS_PARTES[nome],
                    label=NOMES[nome])
        topo = max((100 * t['treino'] / max(resumos[apelido]['treino_ataques'], 1)
                    for t in linhas), default=1)
        for y, t in zip(posicoes, linhas):
            maior_barra = max(100 * t[nome] / max(resumos[apelido][f'{nome}_ataques'], 1)
                              for nome in divisao.PARTES)
            ax.text(maior_barra + topo * .02, y,
                    ' / '.join(milhar(t[nome]) for nome in divisao.PARTES),
                    va='center', fontsize=7)
        ax.set_yticks(posicoes)
        ax.set_yticklabels([t['tipo'] for t in linhas], fontsize=8)
        ax.set_xlim(0, topo * 1.75)
        ax.xaxis.set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_title(f"{apelido}: {len(linhas)} tipos de ataque", loc='left')
    fig.suptitle('Cada tipo de ataque tem a mesma participação no treino, na validação e no '
                 'teste', x=.01, ha='left')
    fig.legend(*eixos[0][0].get_legend_handles_labels(), ncol=3, loc='lower right',
               bbox_to_anchor=(.99, 0), fontsize=8, frameon=False)
    fig.text(.01, .0, 'Barras: parte do tipo no total de ataques de cada parte. Números: '
             'registros no treino / na validação / no teste.', fontsize=8, color=CINZA)
    fig.tight_layout(rect=[0, .05, 1, 1])
    return salvar(fig, pasta, 'p03_b_tipos_por_parte')


def figura_por_que_estratificar(tipos, pasta, quantos=8):
    """Os tipos mais raros: risco em um sorteio simples e o que a estratificação entregou."""
    # Só entram tipos com 3 registros ou mais: abaixo disso não há um registro para cada parte.
    raros = sorted((t for t in tipos if t['registros'] >= 3),
                   key=lambda t: t['registros'])[:quantos][::-1]
    fig, ax = plt.subplots(figsize=(9.5, .5 * len(raros) + 1.9))
    posicoes = np.arange(len(raros))
    chances = [100 * t['chance_de_parte_vazia_no_sorteio_simples'] for t in raros]
    ax.barh(posicoes, chances, .55, color=CINZA)
    topo = max(max(chances, default=1), 1)
    for y, chance, t in zip(posicoes, chances, raros):
        ax.text(chance + topo * .02, y,
                f"{br(chance, 1)} % no sorteio simples  |  estratificado: "
                + ' / '.join(milhar(t[nome]) for nome in divisao.PARTES),
                va='center', fontsize=8)
    ax.set_yticks(posicoes)
    ax.set_yticklabels([f"{t['tipo']} ({t['dataset']}, {milhar(t['registros'])})" for t in raros],
                       fontsize=8)
    ax.set_xlim(0, topo * 3.2)
    ax.xaxis.set_visible(False)
    ax.spines['bottom'].set_visible(False)
    pior = max(raros, key=lambda t: t['chance_de_parte_vazia_no_sorteio_simples'], default=None)
    if pior:
        fig.suptitle(f"Sem estratificar, {pior['tipo']} teria "
                     f"{br(100 * pior['chance_de_parte_vazia_no_sorteio_simples'], 1)} % de chance "
                     'de ficar fora da validação ou do teste', x=.01, ha='left')
    fig.text(.01, .0, 'Barra: chance de o tipo ficar sem nenhum registro na validação ou no teste '
             'em um sorteio simples.\nÀ direita: registros no treino / na validação / no teste '
             'com a divisão estratificada.', fontsize=8, color=CINZA)
    fig.tight_layout(rect=[0, .08, 1, 1])
    return salvar(fig, pasta, 'p03_c_por_que_estratificar')


# --------------------------------------------------------------------------------------
# 4. Execução
# --------------------------------------------------------------------------------------
def executar(caminho_config=None, pasta=PASTA, resumo_do_passo2=None):
    pasta = Path(pasta)
    config = configuracao.carregar(caminho_config)
    atributos, _ = dados.descrever_colunas(config)
    pasta_dos_dados = Path(config['dados']['pasta'])
    benigno_nome = config['colunas']['nome_do_benigno'].casefold()
    proporcoes = [config['divisao'][nome] for nome in divisao.PARTES]

    resumos, tipos = {}, []
    for apelido in config['datasets']['arquivos']:
        print(f'Dividindo {apelido}...', flush=True)
        resumos[apelido], do_dataset = dividir_dataset(config, apelido, atributos, pasta_dos_dados)
        tipos += do_dataset

    if resumo_do_passo2 is None:
        resumo_do_passo2 = PASTA.parent / 'p02_limpeza' / 'resultados' / 'p02_resumo.json'
    passo2 = (ler_json(resumo_do_passo2)['datasets'] if Path(resumo_do_passo2).exists() else None)
    verificacoes = verificar(resumos, tipos, passo2, proporcoes)

    resultados = pasta / 'resultados'
    salvar_json(resultados / 'p03_resumo.json', {
        'seed': config['seed'], 'proporcoes': dict(zip(divisao.PARTES, proporcoes)),
        'estratificado_por': 'tipo do registro (benigno ou tipo de ataque)',
        'datasets': resumos})
    salvar_csv(resultados / 'p03_resumo.csv', list(resumos.values()))
    salvar_csv(resultados / 'p03_tipos_por_parte.csv', tipos)
    salvar_json(resultados / 'p03_verificacoes.json', verificacoes)
    figuras = pasta / 'figuras'
    figura_partes(resumos, figuras)
    figura_tipos_por_parte(tipos, resumos, benigno_nome, figuras)
    figura_por_que_estratificar([t for t in tipos if t['tipo'] != benigno_nome], figuras)

    print()
    for apelido, r in resumos.items():
        print(f"{apelido}: " + '; '.join(
            f"{NOMES[nome].lower()} {milhar(r[f'{nome}_registros'])} "
            f"({pct(r[f'{nome}_benignos'], r[f'{nome}_registros'])} benigno)"
            for nome in divisao.PARTES))
    print('\nVerificações:')
    for item in verificacoes:
        print(f"  [{item['situacao']}] {item['verificacao']} ({item['detalhe']})")
    falhas = [item for item in verificacoes if item['situacao'] == 'falhou']
    print(f"\nPartes em {pasta_dos_dados / SAIDA}\nResultados em {resultados}\nFiguras em {figuras}")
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
