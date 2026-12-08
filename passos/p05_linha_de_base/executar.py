"""Passo 5 — Linha de base: o classificador com todos os atributos, sem seleção.

Pergunta: quanto a linha de base, com todos os atributos, atinge nos três objetivos?

A linha de base é o ponto de partida. Ela mostra o que o classificador consegue com todos os
atributos, antes de qualquer seleção. Os resultados do NSGA-II serão comparados com ela.

O mesmo classificador é treinado em quatro cenários, um para cada pergunta:

    cenário  treina com               é medido para
    A        os três datasets         desempenho (domínios conhecidos) e custo
    B        todos menos o primeiro   generalização: o primeiro dataset nunca foi visto
    C        todos menos o segundo    generalização: o segundo dataset nunca foi visto
    D        todos menos o terceiro   generalização: o terceiro dataset nunca foi visto

Não dá para medir generalização com o cenário A: ele já viu registros dos três datasets.

Dois termos, usados em todo o passo:
    dataset conhecido   o treino do cenário tem registros de treino desse dataset
    dataset não conhecido   o treino do cenário não tem nenhum registro desse dataset
Nos dois casos a medida é feita na VALIDAÇÃO do dataset, em registros que o modelo nunca viu.
"Conhecido" e "não conhecido" falam do dataset, e não dos registros medidos.

Os três objetivos da linha de base:
    desempenho     média, entre os datasets, do erro do cenário A na validação de cada um
    generalização  média, entre os datasets, do erro do cenário que não viu aquele dataset
    custo          tempo de inferência do cenário A, por registro

O erro é calculado de três formas, lado a lado: 1 - acurácia, 1 - acurácia balanceada e
1 - F1-macro. Nenhuma delas foi escolhida como o erro do projeto: a escolha é dos orientadores.
Cada métrica vem com a melhor resposta fixa, sem modelo: o maior valor entre responder sempre
benigno e responder sempre ataque, sem olhar nenhum atributo. Ela é uma referência, e não um
piso para toda métrica. Nos gráficos entram a acurácia e o F1-macro; a acurácia balanceada fica
só nas tabelas da nota.

O que este script lê: o treino balanceado (Passo 4) e a validação de cada dataset (Passo 3).
O teste não é lido: ele fica guardado para o fim do projeto.

O classificador é uma peça trocável (ids/modelos.py). Os dados, os cenários, as métricas e os
gráficos são os mesmos para qualquer modelo; cada modelo grava os resultados na própria pasta.

Como rodar, a partir da raiz do projeto:
    python passos/p05_linha_de_base/executar.py
    python passos/p05_linha_de_base/executar.py --modelo arvore

Para refazer só o resumo e as figuras, a partir dos resultados já gravados (não lê os datasets
e não treina nada; serve para mudar a apresentação sem mudar os números):
    python passos/p05_linha_de_base/executar.py --redesenhar

Para gerar só as figuras, a tabela e as legendas no padrão acadêmico (ids/academico.py), também
a partir dos resultados já gravados, sem tocar no resumo, na nota nem nas outras figuras:
    python passos/p05_linha_de_base/executar.py --academico
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import academico, conferencia, configuracao, custo, dados, metricas, modelos  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.graficos import ATAQUE, BENIGNO, CINZA, grade, plt, salvar  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from ids.texto import br, milhar, pct  # noqa: E402

PASTA = Path(__file__).resolve().parent
TREINO = 'p04_treino_balanceado'
DIVISAO = 'p03_divisao'
SAIDA = 'p05_linha_de_base'

# Valores usados quando o config.yaml não traz a seção correspondente.
MODELO_PADRAO = 'arvore'
MINIMO_POR_TIPO = 30
CUSTO_PADRAO = {'registros': 65536, 'lote': 4096, 'aquecimentos': 2, 'repeticoes': 7}

# As figuras da linha de base (barras e matrizes de confusão) seguem o padrão acadêmico de
# ids/academico.py e são geradas na seção 6. Os outros gráficos do passo (b, c, d, e) seguem o
# padrão abaixo:
#   - a cor de uma barra diz qual é a métrica, sempre a mesma cor para a mesma métrica;
#   - o fundo colorido diz que o dataset é não conhecido; sem fundo, o dataset é conhecido;
#   - a legenda fica embaixo, centralizada, em uma linha; o rodapé, quando há, vem sob ela.
COR_FORA = '#D55E00'          # fundo do dataset não conhecido (com transparência)
TRANSPARENCIA_DO_FUNDO = .10
# No gráfico do tempo de inferência, cada cenário tem uma cor, tirada da mesma paleta das
# métricas. Ali a cor diz o cenário, e a legenda avisa.
CORES_DOS_CENARIOS = ('#E69F00', '#0072B2', '#009E73', '#56B4E9', '#4C4C4C', '#CC79A7')
CORES_DAS_METRICAS = {'recall_ataque': ATAQUE, 'recall_benigno': BENIGNO, 'precisao': '#009E73',
                      'acuracia': '#56B4E9', 'acuracia_balanceada': '#4C4C4C',
                      'f1_macro': '#CC79A7'}
# As três métricas candidatas a virar o erro do NSGA-II. Nenhuma foi escolhida ainda.
METRICAS_DO_ERRO = ('acuracia', 'acuracia_balanceada', 'f1_macro')
# As métricas que aparecem nos gráficos. A acurácia balanceada fica só nas tabelas da nota:
# ela ainda não foi tratada com os orientadores e não entra em nenhum objetivo.
METRICAS_DOS_GRAFICOS = ('recall_ataque', 'recall_benigno', 'precisao', 'acuracia', 'f1_macro')
ERRO_DE = {'acuracia': 'erro_pela_acuracia', 'acuracia_balanceada': 'erro_pela_acuracia_balanceada',
           'f1_macro': 'erro_pelo_f1_macro'}
NOMES_DAS_METRICAS = {'recall_ataque': 'Recall de ataque', 'recall_benigno': 'Recall de benigno',
                      'precisao': 'Precisão', 'f1_macro': 'F1-macro',
                      'acuracia_balanceada': 'Acurácia balanceada', 'mcc': 'MCC',
                      'acuracia': 'Acurácia'}


def enumerar(partes):
    """['a', 'b', 'c'] -> 'a, b e c'."""
    partes = list(partes)
    return partes[0] if len(partes) == 1 else ', '.join(partes[:-1]) + ' e ' + partes[-1]


# --------------------------------------------------------------------------------------
# 1. Leitura
# --------------------------------------------------------------------------------------
def ler(caminho, atributos, extras=()):
    """Lê os atributos como uma matriz de números e as colunas extras como vetores."""
    tabela = pq.read_table(caminho, columns=atributos + list(extras))
    X = np.column_stack([tabela.column(nome).to_numpy() for nome in atributos])
    X = X.astype(np.float32, copy=False)
    resto = {nome: tabela.column(nome).to_numpy(zero_copy_only=False) for nome in extras}
    return X, resto


def montar_cenarios(datasets):
    """Cenário A com todos os datasets e um cenário para cada dataset deixado de fora."""
    cenarios = [{'id': 'A', 'treina_com': list(datasets), 'fica_de_fora': None}]
    for letra, fora in zip('BCDEFGHIJ', datasets):
        cenarios.append({'id': letra, 'treina_com': [d for d in datasets if d != fora],
                         'fica_de_fora': fora})
    return cenarios


def amostra_do_custo(validacoes, registros, seed):
    """Os registros usados para medir o tempo: partes iguais da validação de cada dataset.

    A mesma amostra, na mesma ordem, é usada para todos os modelos.
    """
    gerador = np.random.default_rng([seed, 5])
    por_dataset = registros // len(validacoes)
    partes = []
    for i, (X, _, _) in enumerate(validacoes.values()):
        quantos = min(len(X), por_dataset + (1 if i < registros % len(validacoes) else 0))
        partes.append(X[np.sort(gerador.choice(len(X), size=quantos, replace=False))])
    return np.ascontiguousarray(np.concatenate(partes))


# --------------------------------------------------------------------------------------
# 2. Treino e medida
# --------------------------------------------------------------------------------------
def treinar_e_medir(nome_do_modelo, config, treino, validacoes, amostra, pasta_dos_modelos):
    """Treina o modelo em cada cenário e mede tudo. Devolve as tabelas de resultados."""
    X, y, tipo, origem = treino
    datasets = list(validacoes)
    parametros_do_custo = {**CUSTO_PADRAO, **config.get('custo', {})}
    linhas, por_cenario, previsoes = [], [], {}
    for cenario in montar_cenarios(datasets):
        no_cenario = np.isin(origem, cenario['treina_com'])
        modelo = modelos.criar(nome_do_modelo, config['seed'])
        inicio = time.perf_counter()
        modelo.fit(X[no_cenario], y[no_cenario])
        segundos = time.perf_counter() - inicio
        pasta_dos_modelos.mkdir(parents=True, exist_ok=True)
        joblib.dump(modelo, pasta_dos_modelos / f"cenario_{cenario['id']}.joblib")

        comum = {'cenario': cenario['id'], 'treina_com': ' + '.join(cenario['treina_com'])}
        # No próprio treino: mostra se o modelo decorou os registros que viu.
        for apelido in cenario['treina_com']:
            do_dataset = origem == apelido
            linhas.append({**comum, 'dataset': apelido, 'parte': 'treino', 'no_treino': True,
                           **metricas.calcular(y[do_dataset], modelo.predict(X[do_dataset]))})
        # Na validação de cada dataset: é a medida que vale.
        for apelido, (X_val, y_val, _) in validacoes.items():
            previsto = modelo.predict(X_val).astype(bool)
            previsoes[cenario['id'], apelido] = previsto
            linhas.append({**comum, 'dataset': apelido, 'parte': 'validacao',
                           'no_treino': apelido in cenario['treina_com'],
                           **metricas.calcular(y_val, previsto)})

        tempo = custo.tempo_de_inferencia(
            modelo, amostra, lote=parametros_do_custo['lote'],
            aquecimentos=parametros_do_custo['aquecimentos'],
            repeticoes=parametros_do_custo['repeticoes'])
        por_cenario.append({**comum, 'fica_de_fora': cenario['fica_de_fora'] or '',
                            'registros_no_treino': int(no_cenario.sum()),
                            'benignos_no_treino': int((~y[no_cenario]).sum()),
                            'ataques_no_treino': int(y[no_cenario].sum()),
                            'segundos_de_treino': round(segundos, 3),
                            'inferencia_mediana_us': tempo['mediana_us'],
                            'inferencia_minimo_us': tempo['minimo_us'],
                            'inferencia_maximo_us': tempo['maximo_us'],
                            'registros_medidos': tempo['registros'],
                            **modelos.descrever(modelo)})
        print(f"  cenário {cenario['id']} ({comum['treina_com']}): treino em "
              f"{br(segundos, 1)} s", flush=True)
    return linhas, por_cenario, previsoes


def referencias(validacoes):
    """O que se obtém sem modelo nenhum, respondendo sempre a mesma coisa."""
    linhas = []
    for apelido, (_, y_val, _) in validacoes.items():
        for resposta in ('sempre_benigno', 'sempre_ataque'):
            linhas.append({'dataset': apelido, 'referencia': resposta,
                           **metricas.sem_modelo(y_val, resposta)})
    return linhas


def tabela_por_tipo(validacoes, previsoes, treino, minimo):
    """Recall de cada tipo de ataque, com o dataset conhecido (cenário A) e não conhecido."""
    _, y, tipo, origem = treino
    cenario_de_fora = {c['fica_de_fora']: c['id'] for c in montar_cenarios(list(validacoes))[1:]}
    linhas = []
    for apelido, (_, y_val, tipo_val) in validacoes.items():
        dentro = metricas.recall_por_tipo(tipo_val, y_val, previsoes['A', apelido])
        fora = metricas.recall_por_tipo(tipo_val, y_val,
                                        previsoes[cenario_de_fora[apelido], apelido])
        for nome, d in sorted(dentro.items(), key=lambda par: -par[1]['registros']):
            linhas.append({
                'dataset': apelido, 'tipo': nome,
                'registros_na_validacao': d['registros'],
                'registros_no_treino_balanceado': int(((origem == apelido) & (tipo == nome)).sum()),
                'entra_no_grafico': d['registros'] >= minimo,
                'recall_com_o_dataset_no_treino': d['recall'],
                'recall_com_o_dataset_fora_do_treino': fora[nome]['recall'],
            })
    return linhas


def resumir_objetivos(linhas, por_cenario, datasets):
    """Os três números da linha de base, com o erro nas três formas."""
    de_fora = {c['fica_de_fora']: c['cenario'] for c in por_cenario if c['fica_de_fora']}

    def validacao(cenario, apelido):
        return next(l for l in linhas if l['parte'] == 'validacao'
                    and l['cenario'] == cenario and l['dataset'] == apelido)

    def media(grupo, metrica):
        return float(np.mean([l[metrica] for l in grupo]))

    grupos = {
        'desempenho': [validacao('A', d) for d in datasets],
        'generalizacao': [validacao(de_fora[d], d) for d in datasets],
        # O dataset está no treino, mas o treino tem um dataset a menos. Serve para separar
        # o efeito do domínio não conhecido do efeito de treinar com menos registros.
        'no_treino_com_um_dataset_a_menos': [
            validacao(c['cenario'], d) for d in datasets for c in por_cenario
            if c['fica_de_fora'] and c['fica_de_fora'] != d],
    }
    objetivos = {}
    for nome, grupo in grupos.items():
        objetivos[nome] = {metrica: media(grupo, metrica)
                           for metrica in ('f1_macro', 'acuracia_balanceada', 'acuracia',
                                           'recall_ataque', 'recall_benigno', 'precisao', 'mcc')}
        for metrica in METRICAS_DO_ERRO:
            objetivos[nome][ERRO_DE[metrica]] = 1 - objetivos[nome][metrica]
    cenario_a = next(c for c in por_cenario if c['cenario'] == 'A')
    objetivos['custo'] = {'inferencia_mediana_us': cenario_a['inferencia_mediana_us'],
                          'inferencia_minimo_us': cenario_a['inferencia_minimo_us'],
                          'inferencia_maximo_us': cenario_a['inferencia_maximo_us'],
                          'registros_medidos': cenario_a['registros_medidos']}
    return objetivos


def melhor_resposta_fixa(linhas_de_referencia, datasets):
    """A melhor resposta fixa de cada métrica: o maior valor entre responder sempre benigno e
    responder sempre ataque. É uma referência, e não um piso para toda métrica."""
    por_dataset = {}
    for apelido in datasets:
        do_dataset = [r for r in linhas_de_referencia if r['dataset'] == apelido]
        por_dataset[apelido] = {}
        for metrica in METRICAS_DO_ERRO:
            melhor = max(do_dataset, key=lambda r: r[metrica])
            empatam = all(r[metrica] == melhor[metrica] for r in do_dataset)
            por_dataset[apelido][metrica] = {
                'valor': float(melhor[metrica]),
                'resposta': 'qualquer uma das duas' if empatam else melhor['referencia']}
    media = {metrica: float(np.mean([por_dataset[d][metrica]['valor'] for d in datasets]))
             for metrica in METRICAS_DO_ERRO}
    return {'o_que_e': 'a melhor resposta fixa: o maior valor entre responder sempre benigno e '
                       'responder sempre ataque, sem olhar nenhum atributo',
            'por_dataset': por_dataset, 'media_dos_datasets': media}


# --------------------------------------------------------------------------------------
# 3. Verificações
# --------------------------------------------------------------------------------------
def verificar(linhas, por_cenario, linhas_de_referencia, treino, validacoes, passo3, passo4):
    itens = []

    def registrar(texto, passou, detalhe, falha_interrompe=True):
        situacao = 'ok' if passou else ('falhou' if falha_interrompe else 'atenção')
        itens.append({'verificacao': texto, 'situacao': situacao, 'detalhe': detalhe})

    _, y, _, origem = treino
    datasets = list(validacoes)
    por_dataset = {d: int((origem == d).sum()) for d in datasets}
    if passo4 is None:
        registrar('O treino é o do Passo 4', False, 'não encontrei o resumo do Passo 4',
                  falha_interrompe=False)
    else:
        registrar('O treino é o do Passo 4', len(y) == passo4['total_registros']
                  and int(y.sum()) == passo4['total_ataques'],
                  f"{len(y)} registros e {int(y.sum())} ataques")
    registrar('O treino tem a mesma quantidade de cada dataset, metade benigno e metade ataque',
              len(set(por_dataset.values())) == 1
              and all(int(y[origem == d].sum()) * 2 == por_dataset[d] for d in datasets),
              enumerar(f'{d}: {n}' for d, n in por_dataset.items()))
    for apelido, (X_val, y_val, _) in validacoes.items():
        p3 = (passo3 or {}).get(apelido)
        if p3 is None:
            registrar(f'{apelido}: a validação é a do Passo 3', False,
                      'não encontrei o resumo do Passo 3', falha_interrompe=False)
        else:
            registrar(f'{apelido}: a validação é a do Passo 3',
                      (len(y_val), int(y_val.sum())) == (p3['validacao_registros'],
                                                         p3['validacao_ataques']),
                      f"{len(y_val)} registros e {int(y_val.sum())} ataques")
    for c in por_cenario:
        esperado = sum(por_dataset[d] for d in c['treina_com'].split(' + '))
        registrar(f"Cenário {c['cenario']}: treinou só com {c['treina_com']}",
                  c['registros_no_treino'] == esperado
                  and c['benignos_no_treino'] == c['ataques_no_treino'],
                  f"{c['registros_no_treino']} registros")
    tamanhos = {(l['parte'], l['dataset']): l['registros'] for l in linhas}
    fecha = all(l['vp'] + l['fn'] + l['vn'] + l['fp'] == l['registros'] for l in linhas) and all(
        tamanhos['validacao', d] == len(validacoes[d][1]) for d in datasets)
    registrar('Em toda medida, a matriz de confusão soma o total de registros avaliados', fecha,
              f'{len(linhas)} medidas')
    metricas_de_0_a_1 = ('recall_ataque', 'recall_benigno', 'precisao', 'f1_macro',
                         'acuracia_balanceada', 'acuracia')
    registrar('As métricas estão entre 0 e 1 (o MCC, entre -1 e 1)',
              all(0 <= l[m] <= 1 for l in linhas for m in metricas_de_0_a_1)
              and all(-1 <= l['mcc'] <= 1 for l in linhas), f'{len(linhas)} medidas')
    registrar('Sem modelo, a acurácia balanceada é 0,500 em todos os datasets',
              all(abs(r['acuracia_balanceada'] - .5) < 1e-12 for r in linhas_de_referencia),
              f'{len(linhas_de_referencia)} referências')
    # Com o dataset conhecido, cada uma das três métricas contra a melhor resposta fixa dela.
    sem_modelo = melhor_resposta_fixa(linhas_de_referencia, datasets)
    comparacoes = [(l, m) for l in linhas if l['parte'] == 'validacao' and l['no_treino']
                   for m in METRICAS_DO_ERRO]
    fracos = [f"cenário {l['cenario']} em {l['dataset']}, {NOMES_DAS_METRICAS[m].lower()} "
              f"({br(l[m])} contra {br(sem_modelo['por_dataset'][l['dataset']][m]['valor'])})"
              for l, m in comparacoes
              if l[m] <= sem_modelo['por_dataset'][l['dataset']][m]['valor']]
    registrar('Com o dataset conhecido, o modelo fica acima da melhor resposta fixa nas três '
              'métricas', not fracos,
              f'acima em {len(comparacoes) - len(fracos)} de {len(comparacoes)} comparações'
              + ('' if not fracos else '; não fica acima em: ' + enumerar(fracos)),
              falha_interrompe=False)
    return itens


# --------------------------------------------------------------------------------------
# 4. Figuras
# --------------------------------------------------------------------------------------
def _linha(linhas, cenario, apelido, parte='validacao'):
    return next(l for l in linhas if l['cenario'] == cenario and l['dataset'] == apelido
                and l['parte'] == parte)


def _rotular(ax, x, valor, evitar=None, **estilo):
    """Escreve o valor acima da barra. Se ele fosse encostar na linha de referência que passa
    em `evitar`, escreve dentro da barra, em branco, para a linha ficar inteira e legível."""
    if evitar is not None and valor - .01 < evitar < valor + .085:
        ax.text(x, valor - .02, br(valor), ha='center', va='top', fontsize=7, color='white',
                fontweight='bold', zorder=5, **estilo)
        return
    ax.text(x, valor + .015, br(valor), ha='center', va='bottom', fontsize=7, **estilo)


def _eixo_de_0_a_1(ax, rotulo):
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_yticklabels(['0', '0,25', '0,50', '0,75', '1,00'])  # duas casas em todo eixo
    ax.set_ylabel(rotulo)
    grade(ax)


def _barras_de_metricas(ax, valor, datasets, metricas, rotulos, fundo=False, referencia=None):
    """Um painel no padrão do passo: um grupo por dataset, uma barra por métrica.

    `valor(dataset, metrica)` devolve a altura da barra. `referencia`, quando dada, devolve a
    melhor resposta fixa daquela métrica naquele dataset, desenhada como linha pontilhada.
    """
    largura = .8 / len(metricas)
    for j, apelido in enumerate(datasets):
        if fundo:
            ax.axvspan(j - .47, j + .47, color=COR_FORA, alpha=TRANSPARENCIA_DO_FUNDO, lw=0)
        for i, metrica in enumerate(metricas):
            v = valor(apelido, metrica)
            x = j + (i - (len(metricas) - 1) / 2) * largura
            ax.bar(x, v, largura * .92, color=CORES_DAS_METRICAS[metrica],
                   label=NOMES_DAS_METRICAS[metrica] if j == 0 else None)
            base_do_rotulo = v
            if referencia is not None:
                r = referencia(apelido, metrica)
                meia = largura * .46
                ax.plot([x - meia, x + meia], [r, r], color='white', lw=2.6, zorder=3)
                ax.plot([x - meia, x + meia], [r, r], color='black', lw=1.1, ls=':', zorder=4,
                        label='Melhor resposta fixa, sem modelo' if (i, j) == (0, 0) else None)
                if v - .01 < r < v + .12:  # o número iria cruzar a linha: fica acima dela
                    base_do_rotulo = r
            ax.text(x, base_do_rotulo + .015, br(v), ha='center', va='bottom', fontsize=6.5,
                    rotation=90)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(list(rotulos), fontsize=8)


def _legenda_e_rodape(fig, entradas, ncol, rodape='', topo=1.0):
    """Legenda embaixo, centralizada, em uma linha; sob ela, o rodapé em cinza."""
    altura = fig.get_figheight()
    pe = (rodape.count('\n') + 1) * .15 + .1 if rodape else 0
    if rodape:
        fig.text(.01, .02 / altura, rodape, fontsize=7.5, color=CINZA, va='bottom')
    fig.legend(*entradas, ncol=ncol, loc='lower center', bbox_to_anchor=(.5, pe / altura),
               fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, (pe + .29) / altura, 1, topo])


def _paineis_conhecido_e_nao_conhecido(por_cenario, datasets):
    """Os dois painéis do padrão: título, cenário de cada dataset, rótulos e se tem fundo."""
    do_cenario = {c['cenario']: c for c in por_cenario}
    de_fora = {c['fica_de_fora']: c['cenario'] for c in por_cenario if c['fica_de_fora']}

    def rotulos(cenario_de):
        return [f"Validação do {d}\ncenário {cenario_de[d]}: treina com "
                f"{enumerar(do_cenario[cenario_de[d]]['treina_com'].split(' + '))}"
                for d in datasets]

    do_a = {d: 'A' for d in datasets}
    return (('Desempenho: dataset conhecido\nCenário A, treinado com ' + enumerar(datasets),
             do_a, rotulos(do_a), False),
            ('Generalização: dataset não conhecido\nCenários '
             + enumerar(sorted(de_fora.values()))
             + ', cada um medido no dataset que não entrou no treino',
             de_fora, rotulos(de_fora), True))


def figura_conhecido_e_nao_conhecido(linhas, por_cenario, sem_modelo, datasets, pasta):
    """A acurácia e o F1-macro, com a melhor resposta fixa de cada uma."""
    metricas = [m for m in METRICAS_DO_ERRO if m in METRICAS_DOS_GRAFICOS]
    de_fora = {c['fica_de_fora']: c['cenario'] for c in por_cenario if c['fica_de_fora']}
    conhecido, nao_conhecido = _paineis_conhecido_e_nao_conhecido(por_cenario, datasets)

    def com_dois(apelido, metrica):
        return float(np.mean([_linha(linhas, c, apelido)[metrica]
                              for d, c in de_fora.items() if d != apelido]))

    controle = ('Controle: dataset conhecido, com dois datasets no treino\n'
                'Média dos dois cenários que treinam com o dataset medido',
                None,
                [f"Validação do {d}\ncenários "
                 f"{enumerar(sorted(c for f, c in de_fora.items() if f != d))} (média)"
                 for d in datasets], False)
    fig, eixos = plt.subplots(1, 3, figsize=(2.6 * len(datasets) * 3 + 1.4, 4.9), sharey=True)
    paineis = (conhecido, controle, nao_conhecido)
    for ax, (titulo, cenario_de, rotulos, fundo) in zip(eixos, paineis):
        valor = com_dois if cenario_de is None else (
            lambda d, m, c=cenario_de: _linha(linhas, c[d], d)[m])
        _barras_de_metricas(ax, valor, datasets, metricas, rotulos, fundo,
                            referencia=lambda d, m: sem_modelo['por_dataset'][d][m]['valor'])
        ax.set_title(titulo, loc='left', fontsize=9.5)
        _eixo_de_0_a_1(ax, 'Valor na validação' if ax is eixos[0] else '')
        ax.set_ylim(0, 1.28)
    fig.suptitle(f'{enumerar([NOMES_DAS_METRICAS[m] for m in metricas])}, com a melhor '
                 'resposta fixa de cada uma', x=.01, ha='left')
    _legenda_e_rodape(
        fig, eixos[0].get_legend_handles_labels(), len(metricas) + 1,
        'Linha pontilhada: a melhor resposta fixa, que é o maior valor entre responder sempre '
        'benigno e responder sempre ataque. Ela é escolhida conhecendo a proporção do dataset.')
    return salvar(fig, pasta, 'p05_b_conhecido_e_nao_conhecido')


def figura_recalls(linhas, por_cenario, datasets, pasta):
    """Recall de ataque e de benigno, com o dataset conhecido e com o dataset não conhecido."""
    fig, eixos = plt.subplots(1, 2, figsize=(3.3 * len(datasets) * 2 + 1.4, 4.9), sharey=True)
    paineis = _paineis_conhecido_e_nao_conhecido(por_cenario, datasets)
    for ax, (titulo, cenario_de, rotulos, fundo) in zip(eixos, paineis):
        _barras_de_metricas(ax, lambda d, m, c=cenario_de: _linha(linhas, c[d], d)[m], datasets,
                            ('recall_ataque', 'recall_benigno'), rotulos, fundo)
        ax.set_title(titulo, loc='left', fontsize=9.5)
        _eixo_de_0_a_1(ax, 'Valor na validação' if ax is eixos[0] else '')
        ax.set_ylim(0, 1.28)
    fig.suptitle('O erro vem de deixar passar ataque ou de dar alarme falso?', x=.01, ha='left')
    _legenda_e_rodape(fig, eixos[0].get_legend_handles_labels(), 2,
                      'Recall de ataque baixo: ataques passam. Recall de benigno baixo: alarme '
                      'falso.')
    return salvar(fig, pasta, 'p05_c_recall_de_ataque_e_de_benigno')


def figura_por_tipo(tipos, datasets, minimo, pasta):
    """Recall de cada tipo de ataque, com o dataset conhecido e com o dataset não conhecido."""
    por_dataset = {d: [t for t in tipos if t['dataset'] == d and t['entra_no_grafico']][::-1]
                   for d in datasets}
    maior = max((len(linhas) for linhas in por_dataset.values()), default=1) or 1
    fig, eixos = plt.subplots(1, len(datasets), figsize=(5.6 * len(datasets), .5 * maior + 2.1),
                              squeeze=False)
    for ax, (apelido, linhas) in zip(eixos[0], por_dataset.items()):
        posicoes = np.arange(len(linhas))
        dentro = [t['recall_com_o_dataset_no_treino'] for t in linhas]
        fora = [t['recall_com_o_dataset_fora_do_treino'] for t in linhas]
        cor = CORES_DAS_METRICAS['recall_ataque']
        # Faixa de fundo na linha do dataset não conhecido, como nos outros gráficos do passo.
        ax.barh(posicoes - .2, [1] * len(linhas), .4, color=COR_FORA,
                alpha=TRANSPARENCIA_DO_FUNDO, lw=0)
        ax.barh(posicoes + .2, dentro, .36, color=cor)
        ax.barh(posicoes - .2, fora, .36, color=cor)
        for y, t, d, f in zip(posicoes, linhas, dentro, fora):
            ax.text(1.03, y, f"{br(d)} e {br(f)}   "
                    f"({milhar(t['registros_na_validacao'])} na validação, "
                    f"{milhar(t['registros_no_treino_balanceado'])} no treino)",
                    va='center', fontsize=6.5)
        ax.set_yticks(posicoes)
        ax.set_yticklabels([t['tipo'] for t in linhas], fontsize=8)
        ax.set_xlim(0, 2.6)
        ax.set_xticks([0, .5, 1])
        ax.set_xticklabels(['0', '0,50', '1,00'])
        ax.spines['bottom'].set_bounds(0, 1)
        ax.set_title(f'Validação do {apelido}: {len(linhas)} tipos de ataque', loc='left',
                     fontsize=9.5)
    fig.suptitle('Recall de cada tipo de ataque na validação, com o dataset conhecido e com o '
                 'dataset não conhecido', x=.01, ha='left')
    entradas = ([Patch(color=CORES_DAS_METRICAS['recall_ataque']),
                 Patch(color=COR_FORA, alpha=TRANSPARENCIA_DO_FUNDO * 2.5)],
                [NOMES_DAS_METRICAS['recall_ataque'],
                 'Barra com fundo colorido: dataset não conhecido. Barra sem fundo: dataset '
                 'conhecido'])
    _legenda_e_rodape(
        fig, entradas, 2,
        f'Só os tipos com {minimo} registros ou mais na validação. Números: recall com o '
        'dataset conhecido e com o dataset não conhecido;\nentre parênteses, os registros do '
        'tipo '
        'na validação e no treino balanceado.')
    return salvar(fig, pasta, 'p05_d_recall_por_tipo_de_ataque')


def figura_custo(por_cenario, pasta, mostrar_tamanho=False):
    """Tempo de inferência de cada cenário.

    O painel com o tamanho do modelo (folhas e profundidade) está desligado por enquanto; os
    números dele continuam nas tabelas da nota. Para voltar, basta `mostrar_tamanho=True`.
    """
    tem_tamanho = mostrar_tamanho and all('profundidade' in c for c in por_cenario)
    fig, eixos = plt.subplots(1, 2 if tem_tamanho else 1, squeeze=False,
                              figsize=(10.4 if tem_tamanho else 7.4, 4.4))
    nomes = [f"Cenário {c['cenario']}\ntreina com {enumerar(c['treina_com'].split(' + '))}"
             for c in por_cenario]
    cores = [CORES_DOS_CENARIOS[i % len(CORES_DOS_CENARIOS)] for i in range(len(por_cenario))]
    ax = eixos[0][0]
    medianas = [c['inferencia_mediana_us'] for c in por_cenario]
    ax.bar(range(len(por_cenario)), medianas, .6, color=cores)
    ax.errorbar(range(len(por_cenario)), medianas,
                yerr=[[m - c['inferencia_minimo_us'] for m, c in zip(medianas, por_cenario)],
                      [c['inferencia_maximo_us'] - m for m, c in zip(medianas, por_cenario)]],
                fmt='none', ecolor='black', elinewidth=.9, capsize=4)
    # Escala: começa em zero, vai até um pouco acima da maior haste, com marcas a cada 0,100
    # e três casas, como todos os outros números do projeto.
    topo = max(c['inferencia_maximo_us'] for c in por_cenario)
    passo = .1 if topo > .25 else .05
    limite = (int(topo / passo) + 2) * passo
    for i, c in enumerate(por_cenario):
        ax.text(i, c['inferencia_maximo_us'] + limite * .065,
                f"{br(c['inferencia_mediana_us'])}", ha='center', va='bottom', fontsize=9,
                fontweight='bold')
        ax.text(i, c['inferencia_maximo_us'] + limite * .02,
                f"de {br(c['inferencia_minimo_us'])} a {br(c['inferencia_maximo_us'])}",
                ha='center', va='bottom', fontsize=7.5, color=CINZA)
    ax.set_ylim(0, limite)
    ax.set_yticks(np.arange(0, limite + passo / 2, passo))
    ax.yaxis.set_major_formatter(lambda valor, _: '0' if valor == 0 else br(valor, 2))
    ax.set_xticks(range(len(por_cenario)))
    ax.set_xticklabels(nomes, fontsize=8)
    ax.set_ylabel('Microssegundo por registro')
    grade(ax)
    if tem_tamanho:
        ax = eixos[0][1]
        folhas = [c['folhas'] for c in por_cenario]
        ax.bar(range(len(por_cenario)), folhas, .6, color=cores)
        for i, c in enumerate(por_cenario):
            ax.text(i, c['folhas'] + max(folhas) * .03,
                    f"{milhar(c['folhas'])} folhas\nprofundidade {c['profundidade']}",
                    ha='center', va='bottom', fontsize=8)
        ax.set_ylim(0, max(folhas) * 1.28)
        ax.set_xticks(range(len(por_cenario)))
        ax.set_xticklabels(nomes, fontsize=8)
        ax.set_ylabel('Folhas')
        ax.yaxis.set_major_formatter(lambda valor, _: milhar(valor))
        ax.set_title('Tamanho da árvore (número de folhas)', loc='left')
        grade(ax)
    cenario_a = por_cenario[0]
    fig.suptitle('Tempo de inferência da linha de base em cada cenário', x=.01, ha='left')
    entradas = ([Patch(color=cor) for cor in cores]
                + [Line2D([0], [0], color='black', lw=.9, marker='_', markersize=7)],
                [f"Cenário {c['cenario']}" for c in por_cenario] + ['Do mínimo ao máximo'])
    _legenda_e_rodape(
        fig, entradas, len(por_cenario) + 1,
        'Barra e número em negrito: mediana das repetições. Números em cinza: do mínimo ao '
        f"máximo.\nMedido em {milhar(cenario_a['registros_medidos'])} registros da validação, "
        'os mesmos para todos os cenários. O tempo depende da máquina.')
    return salvar(fig, pasta, 'p05_e_custo')


# --------------------------------------------------------------------------------------
# 5. Tabelas da nota, escritas pelo script
# --------------------------------------------------------------------------------------
# Regra do projeto: número de resultado não é digitado na nota. O script escreve as tabelas
# em resultados/<modelo>/p05_tabelas.md e as coloca na NOTA.md, entre dois marcadores.
def _tabela(cabecalho, linhas_da_tabela):
    partes = ['| ' + ' | '.join(cabecalho) + ' |', '|' + '---|' * len(cabecalho)]
    partes += ['| ' + ' | '.join(linha) + ' |' for linha in linhas_da_tabela]
    return '\n'.join(partes)


def _n(valor):
    """Número com três casas e sinal de menos tipográfico, como na nota."""
    return br(valor).replace('-', '−')


def tabelas_da_nota(resumo, linhas, linhas_de_referencia, datasets):
    objetivos, sem_modelo, por_cenario = resumo['objetivos'], resumo['sem_modelo'], resumo[
        'cenarios']
    de_fora = {c['fica_de_fora']: c['cenario'] for c in por_cenario if c['fica_de_fora']}
    nomes = [NOMES_DAS_METRICAS[m] for m in METRICAS_DO_ERRO]
    resposta = {'sempre_benigno': ' (sempre benigno)', 'sempre_ataque': ' (sempre ataque)'}

    def tres(grupo):
        return [_n(grupo[m]) for m in METRICAS_DO_ERRO]

    blocos = [f"**Modelo:** {resumo['titulo_do_modelo'].lower()} "
              f"({resumo['configuracao_do_modelo']}). Parâmetros, lidos do próprio modelo: "
              f"`{modelos.descrever_parametros(resumo['parametros_do_modelo'])}`.",
              '**A linha de base nas três métricas** (média dos três datasets, na '
              'validação):',
              _tabela([''] + nomes, [
                  ['Dataset conhecido, treino com os três datasets (cenário A)']
                  + tres(objetivos['desempenho']),
                  ['Dataset conhecido, treino com dois datasets (média de 6 medidas)']
                  + tres(objetivos['no_treino_com_um_dataset_a_menos']),
                  ['Dataset não conhecido'] + tres(objetivos['generalizacao']),
                  ['Melhor resposta fixa, sem modelo (média das três, uma por dataset)']
                  + tres(sem_modelo['media_dos_datasets']),
                  ['Erro de desempenho (1 − a métrica, com o dataset conhecido)']
                  + [_n(objetivos['desempenho'][ERRO_DE[m]]) for m in METRICAS_DO_ERRO],
                  ['Erro de generalização (1 − a métrica, com o dataset não conhecido)']
                  + [_n(objetivos['generalizacao'][ERRO_DE[m]]) for m in METRICAS_DO_ERRO]])]
    custo_a = objetivos['custo']
    blocos.append(f"**Custo:** {_n(custo_a['inferencia_mediana_us'])} microssegundo por registro "
                  f"(mínimo {_n(custo_a['inferencia_minimo_us'])} e máximo "
                  f"{_n(custo_a['inferencia_maximo_us'])}, em "
                  f"{milhar(custo_a['registros_medidos'])} registros).")

    blocos.append('**Dataset por dataset, com a melhor resposta fixa de cada métrica:**')
    blocos.append(_tabela(
        ['Dataset', 'Métrica', 'Dataset conhecido (cenário A)', 'Dataset não conhecido',
         'Melhor resposta fixa'],
        [[d, NOMES_DAS_METRICAS[m], _n(_linha(linhas, 'A', d)[m]),
          _n(_linha(linhas, de_fora[d], d)[m]),
          _n(sem_modelo['por_dataset'][d][m]['valor'])
          + resposta.get(sem_modelo['por_dataset'][d][m]['resposta'], '')]
         for d in datasets for m in METRICAS_DO_ERRO]))

    colunas = ('recall_ataque', 'recall_benigno', 'precisao', 'acuracia', 'acuracia_balanceada',
               'f1_macro', 'mcc')
    titulos = [NOMES_DAS_METRICAS[c] for c in colunas]
    blocos.append('**Dataset conhecido (cenário A), medido na validação:**')
    blocos.append(_tabela(['Dataset'] + titulos, [
        [d] + [_n(_linha(linhas, 'A', d)[c]) for c in colunas] for d in datasets]
        + [['Média'] + [_n(objetivos['desempenho'][c]) for c in colunas]]))
    blocos.append('**Dataset não conhecido, medido na validação:**')
    blocos.append(_tabela(['Dataset medido', 'Cenário'] + titulos, [
        [d, de_fora[d]] + [_n(_linha(linhas, de_fora[d], d)[c]) for c in colunas]
        for d in datasets]
        + [['Média', ''] + [_n(objetivos['generalizacao'][c]) for c in colunas]]))

    blocos.append('**Matriz de confusão na validação** (ataque é a classe positiva). A taxa de '
                  'alarme falso é a parte dos benignos que virou alarme; a última coluna é a '
                  'parte dos alarmes que era falsa:')
    blocos.append(_tabela(
        ['Dataset', 'Situação', 'Cenário', 'Ataques detectados', 'Ataques que passaram',
         'Benignos acertados', 'Alarmes falsos', 'Taxa de alarme falso',
         'Alarmes falsos em cada 1.000 alarmes'],
        [[d, situacao, cenario] + [milhar(l[c]) for c in ('vp', 'fn', 'vn', 'fp')]
         + [pct(l['fp'], l['fp'] + l['vn']),
            str(round(1000 * l['fp'] / (l['fp'] + l['vp']))) if l['fp'] + l['vp'] else '—']
         for d in datasets
         for situacao, cenario in (('conhecido', 'A'), ('não conhecido', de_fora[d]))
         for l in [_linha(linhas, cenario, d)]]))

    blocos.append('**Referências sem modelo, em cada dataset.** As duas respostas fixas são '
                  'medidas na validação. Os dois chutes são valores esperados, calculados só '
                  'com a proporção de ataques do dataset:')
    referencia = {(r['dataset'], r['referencia']): r for r in linhas_de_referencia}
    linhas_das_referencias = []
    for d in datasets:
        fixa = referencia[d, 'sempre_ataque']
        parte = (fixa['vp'] + fixa['fn']) / fixa['registros']
        chutes = (('Sempre benigno', referencia[d, 'sempre_benigno']),
                  ('Sempre ataque', fixa),
                  ('Cara ou coroa', metricas.esperado_do_chute(parte, .5)),
                  ('Chute na proporção de ataques do dataset',
                   metricas.esperado_do_chute(parte, parte)))
        for nome, medida in chutes:
            linhas_das_referencias.append(
                [d, pct(parte, 1), nome] + [_n(medida[m]) for m in METRICAS_DO_ERRO]
                + [_n(abs(medida['mcc']))])
    blocos.append(_tabela(['Dataset', 'Ataques na validação', 'Referência'] + nomes + ['MCC'],
                          linhas_das_referencias))

    blocos.append('**A mesma medida, juntando as três validações em uma só.** Aqui cada '
                  'registro pesa igual, e o CIC, por ser o maior, domina a conta:')
    total = sum(_linha(linhas, 'A', d)['registros'] for d in datasets)

    def junta(cenario_de):
        soma = {c: sum(_linha(linhas, cenario_de[d], d)[c] for d in datasets)
                for c in ('vp', 'fn', 'vn', 'fp')}
        return metricas.da_matriz(**soma)

    maior = max(datasets, key=lambda d: _linha(linhas, 'A', d)['registros'])
    blocos.append(_tabela(['', 'Registros'] + nomes, [
        ['Dataset conhecido (cenário A)', milhar(total)] + tres(junta({d: 'A' for d in datasets})),
        ['Dataset não conhecido (cenários ' + enumerar(sorted(de_fora.values())) + ')',
         milhar(total)]
        + tres(junta(de_fora))]))
    blocos.append(f"O {maior} tem {pct(_linha(linhas, 'A', maior)['registros'], total)} dos "
                  'registros dessa conta.')

    blocos.append('**Medido nos próprios registros de treino** (para ver o quanto o modelo se '
                  'ajusta ao treino):')
    do_treino = {c['cenario']: [l for l in linhas if l['parte'] == 'treino'
                                and l['cenario'] == c['cenario']] for c in por_cenario}
    blocos.append(_tabela(
        ['Cenário', 'Treina com', 'Registros no treino', 'Erros nos registros de treino',
         'Ataques classificados como benigno', 'Benignos classificados como ataque'],
        [[c['cenario'], c['treina_com'], milhar(c['registros_no_treino']),
          str(sum(l['fn'] + l['fp'] for l in do_treino[c['cenario']])),
          str(sum(l['fn'] for l in do_treino[c['cenario']])),
          str(sum(l['fp'] for l in do_treino[c['cenario']]))] for c in por_cenario]))

    blocos.append('**Custo e tamanho do modelo em cada cenário:**')
    tem_tamanho = all('profundidade' in c for c in por_cenario)
    blocos.append(_tabela(
        ['Cenário', 'Treina com', 'Microssegundo por registro (mediana)', 'Mínimo', 'Máximo']
        + (['Profundidade', 'Folhas'] if tem_tamanho else []),
        [[c['cenario'], c['treina_com'], _n(c['inferencia_mediana_us']),
          _n(c['inferencia_minimo_us']), _n(c['inferencia_maximo_us'])]
         + ([str(c['profundidade']), milhar(c['folhas'])] if tem_tamanho else [])
         for c in por_cenario]))
    return '\n\n'.join(blocos) + '\n'


def gravar_tabelas(pasta, nome_do_modelo, resumo, linhas, linhas_de_referencia, datasets):
    """Grava as tabelas ao lado dos resultados e, se a pasta tiver a NOTA.md, dentro dela."""
    texto = tabelas_da_nota(resumo, linhas, linhas_de_referencia, datasets)
    caminho = pasta / 'resultados' / nome_do_modelo / 'p05_tabelas.md'
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(texto, encoding='utf-8')
    nota = pasta / 'NOTA.md'
    if nota.exists() and f'<!-- tabelas-{nome_do_modelo}:inicio -->' in nota.read_text(
            encoding='utf-8'):
        nota.write_text(conferencia.trocar_bloco(nota.read_text(encoding='utf-8'),
                                                 f'tabelas-{nome_do_modelo}', texto),
                        encoding='utf-8')
    return caminho


# --------------------------------------------------------------------------------------
# 6. Material no padrão acadêmico: figuras, tabela e legendas para a dissertação
# --------------------------------------------------------------------------------------
# O desenho e o estilo ficam em ids/academico.py. Aqui só se escolhe o que entra: as mesmas
# medidas da validação e as médias de resumo['objetivos'], sem nenhum número digitado.
PASTA_ACADEMICA = 'academico'
QUANTOS = {2: 'dois', 3: 'três', 4: 'quatro'}


def situacoes_academicas(resumo, linhas, datasets):
    """As duas situações da linha de base: o cenário e a medida de cada dataset, e a média.

    desempenho: o cenário treinado com todos os datasets, medido na validação de cada um
    (dataset conhecido). generalizacao: para cada dataset, o cenário que não treinou com ele
    (dataset não conhecido). A média vem de resumo['objetivos'], como nos outros gráficos.
    """
    por_cenario = resumo['cenarios']
    do_cenario = {c['cenario']: c for c in por_cenario}
    com_todos = next(c['cenario'] for c in por_cenario if not c['fica_de_fora'])
    de_fora = {c['fica_de_fora']: c['cenario'] for c in por_cenario if c['fica_de_fora']}
    return [{'objetivo': objetivo,
             'cenario_de': cenario_de,
             'cenarios': {d: do_cenario[cenario_de[d]] for d in datasets},
             'medidas': {d: _linha(linhas, cenario_de[d], d) for d in datasets},
             'media': resumo['objetivos'][objetivo]}
            for objetivo, cenario_de in (('desempenho', {d: com_todos for d in datasets}),
                                         ('generalizacao', de_fora))]


def _treina_com(cenario):
    return enumerar(cenario['treina_com'].split(' + '))


def _titulo_da_situacao(situacao):
    cenarios = sorted(set(situacao['cenario_de'].values()))
    if situacao['objetivo'] == 'desempenho':
        unico = next(iter(situacao['cenarios'].values()))
        return f"Dataset conhecido: cenário {cenarios[0]}, treinado com {_treina_com(unico)}"
    return (f"Dataset não conhecido: cenários {enumerar(cenarios)}, cada um medido no dataset "
            'que não entrou no treino')


def blocos_da_tabela_academica(situacoes):
    """As linhas da tabela acadêmica: contagens da validação e métricas de cada dataset."""
    return [{'titulo': _titulo_da_situacao(s),
             'linhas': [{'dataset': d, 'cenario': s['cenario_de'][d],
                         'registros': m['registros'], 'ataques': m['vp'] + m['fn'],
                         'benignos': m['vn'] + m['fp'],
                         **{k: m[k] for k in academico.METRICAS_DA_TABELA}}
                        for d, m in s['medidas'].items()],
             'media': s['media']} for s in situacoes]


def legenda_da_tabela_academica(resumo, datasets):
    return (f"Métricas da linha de base ({resumo['titulo_do_modelo'].lower()} com os "
            f"{resumo['atributos']} atributos) na validação de cada dataset, com o dataset "
            'conhecido e com o dataset não conhecido. Registros, ataques e benignos são as '
            f"contagens da validação. Média: média simples entre os "
            f"{QUANTOS.get(len(datasets), len(datasets))} datasets, com o mesmo peso para cada "
            'um.')


def legendas_academicas(resumo, situacoes, datasets, incluir_acuracia=False):
    """As legendas das figuras e da tabela, prontas para a dissertação.

    A descrição do cenário, os parâmetros do modelo e a definição da média ficam aqui, e não
    dentro das figuras. Todo número vem do resumo.
    """
    quantos = QUANTOS.get(len(datasets), len(datasets))
    modelo = f"{resumo['titulo_do_modelo'].lower()} com os {resumo['atributos']} atributos"
    parametros = (f"Modelo: {resumo['configuracao_do_modelo']} "
                  f"({modelos.descrever_parametros(resumo['parametros_do_modelo'])}).")
    paineis = enumerar(f'({letra}) {d}' for letra, d in zip('abcdefgh', datasets))
    celula = ('Cada célula traz a taxa em relação ao total da classe real e, entre parênteses, '
              'a contagem de registros; a cor segue a taxa.')
    media = (f'Média: média simples dos valores dos {quantos} datasets, com o mesmo peso para '
             'cada dataset; não é a métrica calculada com os registros dos datasets somados.')
    fonte = 'Fonte: autoria própria.'
    # Sem hachura, a ordem das barras é o que distingue as métricas em preto e branco.
    ordem = ('Em cada grupo, da esquerda para a direita: '
             + enumerar(nome if nome.startswith('F1') else nome.lower()
                        for nome in (academico.BARRAS[m]['nome'] for m in
                                     academico.metricas_das_barras(incluir_acuracia))) + '.')
    textos, numero = [], 0
    for s in situacoes:
        if s['objetivo'] == 'desempenho':
            unico = next(iter(s['cenarios'].values()))
            nome = 'com o dataset conhecido (desempenho)'
            treino = (f"Treino: cenário {unico['cenario']}, com {_treina_com(unico)} "
                      f"({milhar(unico['registros_no_treino'])} registros no treino "
                      'balanceado).')
            das_matrizes = f'{modelo}. {treino} Medida: validação de {paineis}.'
            das_barras = (f'{modelo}. {treino} Medida: validação de cada dataset. {ordem} '
                          f'{media}')
        else:
            nome = 'com o dataset não conhecido (generalização)'

            def de_cada(com_letra):
                return '; '.join(
                    (f'({letra}) ' if com_letra else '')
                    + f"{d}, cenário {s['cenarios'][d]['cenario']}, treino com "
                    f"{_treina_com(s['cenarios'][d])}"
                    for letra, d in zip('abcdefgh', datasets))

            tamanhos = sorted({s['cenarios'][d]['registros_no_treino'] for d in datasets})
            treino = (f'{milhar(tamanhos[0])} registros no treino balanceado de cada cenário'
                      if len(tamanhos) == 1 else 'treinos balanceados de tamanhos diferentes')
            cenarios = enumerar(sorted(set(s['cenario_de'].values())))
            medida = ('Medida: validação do dataset não conhecido, isto é, o treino do cenário '
                      'não tem nenhum registro dele.')
            das_matrizes = (f'{modelo}. {medida} Cada painel vem de um modelo diferente: '
                            f'{de_cada(True)} ({treino}).')
            das_barras = (f'{modelo}. {medida} Cada grupo de barras vem de um modelo '
                          f'diferente: {de_cada(False)} ({treino}). {ordem} {media} Aqui '
                          f'cada uma das {quantos} parcelas da média vem de um cenário '
                          f'diferente ({cenarios}): ela não é a medida de um modelo só.')
        numero += 1
        textos.append(f'**Figura {numero} – Matrizes de confusão da linha de base {nome}:** '
                      f'{das_matrizes} {celula} {parametros}\n\n{fonte}\n\n'
                      f"Arquivo: `p05_{s['objetivo']}_matrizes`. As matrizes de um dataset só "
                      f"(`p05_{s['objetivo']}_matriz_` e o nome do dataset) usam esta legenda, "
                      'sem as letras dos painéis.')
        numero += 1
        textos.append(f'**Figura {numero} – Métricas da linha de base {nome}:** {das_barras} '
                      f'{parametros}\n\n{fonte}\n\n'
                      f"Arquivo: `p05_{s['objetivo']}_barras`")
    textos.append(f'**Tabela 1 – {legenda_da_tabela_academica(resumo, datasets)}**\n\n{fonte}'
                  '\n\nArquivos: `p05_tabela_academica.md` e `p05_tabela_academica.tex`')
    return ('# Legendas das figuras e da tabela no padrão acadêmico\n\n'
            'Geradas pelo script do passo, a partir do resumo. A numeração é a desta lista; na '
            'dissertação, vale a do capítulo.\n\n' + '\n\n'.join(textos) + '\n')


def gravar_material_academico(pasta, nome_do_modelo, resumo, linhas, datasets,
                              incluir_acuracia=False, com_hachura=False):
    """Figuras, tabela (Markdown e LaTeX) e legendas no padrão de ids/academico.py.

    Para cada situação saem: o painel das matrizes de confusão, uma matriz por dataset e o
    gráfico de barras. As figuras vão para figuras/<modelo>/academico/; a tabela e as
    legendas, para resultados/<modelo>/.
    """
    figuras = pasta / 'figuras' / nome_do_modelo / PASTA_ACADEMICA
    resultados = pasta / 'resultados' / nome_do_modelo
    situacoes = situacoes_academicas(resumo, linhas, datasets)
    for s in situacoes:
        prefixo = f"p05_{s['objetivo']}"
        academico.figura_matrizes(
            {d: academico.contagens_da_matriz(m) for d, m in s['medidas'].items()}, figuras,
            f'{prefixo}_matrizes', lambda d, prefixo=prefixo: f'{prefixo}_matriz_{d.lower()}')
        academico.figura_barras(s['medidas'], s['media'], figuras, f'{prefixo}_barras',
                                incluir_acuracia=incluir_acuracia, com_hachura=com_hachura)
    blocos = blocos_da_tabela_academica(situacoes)
    resultados.mkdir(parents=True, exist_ok=True)
    (resultados / 'p05_tabela_academica.md').write_text(
        academico.tabela_markdown(blocos), encoding='utf-8')
    (resultados / 'p05_tabela_academica.tex').write_text(
        academico.tabela_latex(blocos, legenda_da_tabela_academica(resumo, datasets),
                               'tab:p05-linha-de-base'), encoding='utf-8')
    (resultados / 'p05_legendas_academicas.md').write_text(
        legendas_academicas(resumo, situacoes, datasets, incluir_acuracia), encoding='utf-8')
    return figuras


def _ler_tabela(resultados, nome):
    # float_precision='round_trip': cada número volta exatamente como foi gravado.
    return pd.read_csv(resultados / nome, keep_default_na=False,
                       float_precision='round_trip').to_dict('records')


def redesenhar_academico(caminho_config=None, pasta=PASTA, nome_do_modelo=None,
                         incluir_acuracia=False, com_hachura=False):
    """Só o material acadêmico, a partir dos resultados gravados.

    Não lê os datasets, não treina e não regrava o resumo, as tabelas da nota nem as outras
    figuras: lê p05_resumo.json e p05_metricas.csv como estão.
    """
    pasta = Path(pasta)
    config = configuracao.carregar(caminho_config)
    nome_do_modelo = nome_do_modelo or config.get('linha_de_base', {}).get('modelo',
                                                                          MODELO_PADRAO)
    datasets = list(config['datasets']['arquivos'])
    resultados = pasta / 'resultados' / nome_do_modelo
    figuras = gravar_material_academico(
        pasta, nome_do_modelo, ler_json(resultados / 'p05_resumo.json'),
        _ler_tabela(resultados, 'p05_metricas.csv'), datasets, incluir_acuracia, com_hachura)
    print(f'Figuras no padrão acadêmico em {figuras}\nTabela e legendas em {resultados}')
    return figuras


# --------------------------------------------------------------------------------------
# 7. Execução
# --------------------------------------------------------------------------------------
def gravar_figuras(pasta, linhas, por_cenario, sem_modelo, tipos, datasets, minimo):
    """Os gráficos b, c, d, e. As figuras da linha de base saem de gravar_material_academico."""
    figura_conhecido_e_nao_conhecido(linhas, por_cenario, sem_modelo, datasets, pasta)
    figura_recalls(linhas, por_cenario, datasets, pasta)
    figura_por_tipo(tipos, datasets, minimo, pasta)
    figura_custo(por_cenario, pasta)


def mostrar(objetivos, sem_modelo, linhas, datasets):
    print('\nA linha de base em três métricas (média dos datasets, na validação):')
    for metrica in METRICAS_DO_ERRO:
        print(f"  {NOMES_DAS_METRICAS[metrica]}: {br(objetivos['desempenho'][metrica])} com o "
              f"dataset conhecido e {br(objetivos['generalizacao'][metrica])} com o dataset "
              f"não conhecido; "
              f"melhor resposta fixa, {br(sem_modelo['media_dos_datasets'][metrica])}")
    print(f"  Custo: {br(objetivos['custo']['inferencia_mediana_us'])} microssegundos por "
          'registro')
    print('\nMedido nos próprios registros de treino e na validação (cenário A), pela '
          'acurácia balanceada:')
    for apelido in datasets:
        print(f"  {apelido}: {br(_linha(linhas, 'A', apelido, 'treino')['acuracia_balanceada'])} "
              f"nos registros de treino e "
              f"{br(_linha(linhas, 'A', apelido)['acuracia_balanceada'])} na validação")


def redesenhar(caminho_config=None, pasta=PASTA, nome_do_modelo=None):
    """Refaz o resumo e as figuras a partir dos resultados já gravados.

    Não lê os datasets e não treina nada. Serve para mudar a apresentação sem mudar os
    números: as medidas vêm de p05_metricas.csv, exatamente como foram gravadas na execução.
    """
    pasta = Path(pasta)
    config = configuracao.carregar(caminho_config)
    da_linha_de_base = config.get('linha_de_base', {})
    nome_do_modelo = nome_do_modelo or da_linha_de_base.get('modelo', MODELO_PADRAO)
    minimo = da_linha_de_base.get('minimo_por_tipo', MINIMO_POR_TIPO)
    datasets = list(config['datasets']['arquivos'])
    resultados = pasta / 'resultados' / nome_do_modelo

    def tabela(nome):
        return _ler_tabela(resultados, nome)

    resumo = ler_json(resultados / 'p05_resumo.json')
    linhas = tabela('p05_metricas.csv')
    linhas_de_referencia = tabela('p05_referencias_sem_modelo.csv')
    tipos = tabela('p05_recall_por_tipo_de_ataque.csv')
    por_cenario = resumo['cenarios']
    objetivos = resumir_objetivos(linhas, por_cenario, datasets)
    sem_modelo = melhor_resposta_fixa(linhas_de_referencia, datasets)
    resumo = {chave: valor for chave, valor in resumo.items() if chave != 'cenarios'}
    # Os parâmetros vêm do modelo que este código cria. A versão do scikit-learn da execução
    # só existe no resumo se a execução a gravou; o redesenho não a inventa.
    resumo.update(parametros_do_modelo=modelos.parametros(nome_do_modelo, resumo['seed']),
                  objetivos=objetivos, sem_modelo=sem_modelo, cenarios=por_cenario)
    salvar_json(resultados / 'p05_resumo.json', resumo)
    gravar_tabelas(pasta, nome_do_modelo, resumo, linhas, linhas_de_referencia, datasets)
    figuras = pasta / 'figuras' / nome_do_modelo
    gravar_figuras(figuras, linhas, por_cenario, sem_modelo, tipos, datasets, minimo)
    gravar_material_academico(pasta, nome_do_modelo, resumo, linhas, datasets)
    mostrar(objetivos, sem_modelo, linhas, datasets)
    print(f'\nResumo em {resultados}\nFiguras em {figuras}')
    return resumo


def executar(caminho_config=None, pasta=PASTA, nome_do_modelo=None, resumo_do_passo3=None,
             resumo_do_passo4=None):
    pasta = Path(pasta)
    config = configuracao.carregar(caminho_config)
    da_linha_de_base = config.get('linha_de_base', {})
    nome_do_modelo = nome_do_modelo or da_linha_de_base.get('modelo', MODELO_PADRAO)
    minimo = da_linha_de_base.get('minimo_por_tipo', MINIMO_POR_TIPO)
    registros_do_custo = {**CUSTO_PADRAO, **config.get('custo', {})}['registros']
    titulo_do_modelo = modelos.MODELOS[nome_do_modelo]['titulo']
    atributos, _ = dados.descrever_colunas(config)
    pasta_dos_dados = Path(config['dados']['pasta'])
    datasets = list(config['datasets']['arquivos'])

    print('Lendo o treino balanceado e as validações...', flush=True)
    X, resto = ler(pasta_dos_dados / TREINO / 'treino.parquet', atributos,
                   extras=('ataque', 'tipo', 'dataset'))
    treino = (X, resto['ataque'].astype(bool), resto['tipo'], resto['dataset'])
    validacoes = {}
    for apelido in datasets:
        X_val, resto = ler(pasta_dos_dados / DIVISAO / apelido / 'validacao.parquet', atributos,
                           extras=('ataque', 'tipo'))
        validacoes[apelido] = (X_val, resto['ataque'].astype(bool), resto['tipo'])
    amostra = amostra_do_custo(validacoes, registros_do_custo, config['seed'])

    print(f'Treinando e medindo ({titulo_do_modelo}, {len(atributos)} atributos)...', flush=True)
    linhas, por_cenario, previsoes = treinar_e_medir(
        nome_do_modelo, config, treino, validacoes, amostra,
        pasta_dos_dados / SAIDA / nome_do_modelo)
    linhas_de_referencia = referencias(validacoes)
    tipos = tabela_por_tipo(validacoes, previsoes, treino, minimo)
    objetivos = resumir_objetivos(linhas, por_cenario, datasets)
    sem_modelo = melhor_resposta_fixa(linhas_de_referencia, datasets)

    def resumo_de(caminho, padrao):
        caminho = Path(caminho or padrao)
        return ler_json(caminho) if caminho.exists() else None

    passo3 = resumo_de(resumo_do_passo3, PASTA.parent / 'p03_divisao_70_15_15' / 'resultados'
                       / 'p03_resumo.json')
    passo4 = resumo_de(resumo_do_passo4, PASTA.parent / 'p04_treino_balanceado' / 'resultados'
                       / 'p04_resumo.json')
    verificacoes = verificar(linhas, por_cenario, linhas_de_referencia, treino, validacoes,
                             passo3['datasets'] if passo3 else None, passo4)

    resumo = {
        'modelo': nome_do_modelo,
        'titulo_do_modelo': titulo_do_modelo,
        'configuracao_do_modelo': modelos.MODELOS[nome_do_modelo]['configuracao'],
        'parametros_do_modelo': modelos.parametros(nome_do_modelo, config['seed']),
        'versao_do_scikit_learn': sklearn.__version__,
        'seed': config['seed'],
        'atributos': len(atributos),
        'partes_lidas': 'treino balanceado (Passo 4) e validação (Passo 3); o teste não foi '
                        'lido',
        'objetivos': objetivos,
        'sem_modelo': sem_modelo,
        'cenarios': por_cenario,
    }
    resultados = pasta / 'resultados' / nome_do_modelo
    salvar_json(resultados / 'p05_resumo.json', resumo)
    salvar_csv(resultados / 'p05_metricas.csv', linhas)
    salvar_csv(resultados / 'p05_cenarios.csv', por_cenario)
    salvar_csv(resultados / 'p05_referencias_sem_modelo.csv', linhas_de_referencia)
    salvar_csv(resultados / 'p05_recall_por_tipo_de_ataque.csv', tipos)
    salvar_json(resultados / 'p05_verificacoes.json', verificacoes)
    gravar_tabelas(pasta, nome_do_modelo, resumo, linhas, linhas_de_referencia, datasets)
    figuras = pasta / 'figuras' / nome_do_modelo
    gravar_figuras(figuras, linhas, por_cenario, sem_modelo, tipos, datasets, minimo)
    gravar_material_academico(pasta, nome_do_modelo, resumo, linhas, datasets)
    mostrar(objetivos, sem_modelo, linhas, datasets)
    print('\nVerificações:')
    for item in verificacoes:
        print(f"  [{item['situacao']}] {item['verificacao']} ({item['detalhe']})")
    falhas = [item for item in verificacoes if item['situacao'] == 'falhou']
    print(f'\nResultados em {resultados}\nFiguras em {figuras}')
    return resumo, linhas, tipos, verificacoes, falhas


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    argumentos.add_argument('--config', default=None, help='caminho de outro config.yaml')
    argumentos.add_argument('--modelo', default=None, choices=sorted(modelos.MODELOS),
                            help='classificador da linha de base (padrão: o do config.yaml)')
    argumentos.add_argument('--redesenhar', action='store_true',
                            help='refaz só o resumo e as figuras, com os resultados gravados')
    argumentos.add_argument('--academico', action='store_true',
                            help='gera só as figuras, a tabela e as legendas no padrão '
                                 'acadêmico, com os resultados gravados')
    argumentos.add_argument('--com-acuracia', action='store_true',
                            help='com --academico: inclui a acurácia no gráfico de barras')
    argumentos.add_argument('--com-hachura', action='store_true',
                            help='com --academico: barras com hachura, para preto e branco')
    opcoes = argumentos.parse_args()
    if opcoes.academico:
        redesenhar_academico(opcoes.config, nome_do_modelo=opcoes.modelo,
                             incluir_acuracia=opcoes.com_acuracia,
                             com_hachura=opcoes.com_hachura)
        return
    if opcoes.redesenhar:
        redesenhar(opcoes.config, nome_do_modelo=opcoes.modelo)
        return
    *_, falhas = executar(opcoes.config, nome_do_modelo=opcoes.modelo)
    if falhas:
        print(f'\n{len(falhas)} verificação(ões) falharam. Confira antes de seguir.')
        sys.exit(1)


if __name__ == '__main__':
    main()
