"""Eu refaço o cross-dataset do E2 em binário, com random undersampling no treino.

Orientação recebida em 01/12/2026: tratar o desbalanceamento com random
undersampling, com uma seed, para ficar reproduzível.

O que eu faço aqui:
  - rótulo binário (benigno contra ataque), o único nível comum às seis direções;
  - as máscaras que o E2 já escolheu (baseline e soluções), sem refazer a busca;
  - a mesma árvore do E2 (profundidade 8), treinada de novo em três condições:
      "pesos balanceados"  sem amostragem, class_weight="balanced";
      "sem pesos"          sem amostragem e sem pesos;
      "undersampling 1:1"  sem pesos, com a classe maior do treino reduzida por
                           sorteio até igualar a menor;
  - teste sempre no dataset de destino inteiro, com a distribuição natural.

O sorteio é feito uma vez por dataset de treino, com a seed do protocolo, e vale
para todas as máscaras. Eu gravo as contagens e o SHA-256 dos índices sorteados.

Eu também separo o recall de ataque em duas partes, por direção e por condição:
ataques de classes que existiam no dataset de treino e ataques de classes que o
modelo nunca viu. A classe conta como conhecida pelo nome exato; como leitura
complementar, também pela categoria-pai (por exemplo, "dos attacks-hulk" e "dos").

Eu não refaço a busca do NSGA-II: as máscaras foram escolhidas com o objetivo antigo.
Por isso não há HV (hipervolume) novo. Eu não escrevo nada nas pastas do E2.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import diagnostico_metricas as dm
from diagnostico_metricas import ABREV, AZUL, CINZA, GRADE, LARANJA, ROSA, TEXTO_2, VERDE, br, salvar, salvar_csv

CONDICOES = {'pesos balanceados': dict(class_weight='balanced', undersampling=False),
             'sem pesos': dict(class_weight=None, undersampling=False),
             'undersampling 1:1': dict(class_weight=None, undersampling=True)}
ORIGINAL = 'E2 original (todas as classes)'
CORES = {ORIGINAL: CINZA, 'pesos balanceados': ROSA, 'sem pesos': AZUL, 'undersampling 1:1': VERDE}
PROFUNDIDADE = 8


# ----------------------------------------------------------------------------- dados

def binarizar(y):
    """0 = benigno, 1 = qualquer ataque."""
    y = np.asarray(y)
    if y.dtype.kind in 'iub':
        return y.astype(np.int8)
    return (np.char.lower(y.astype(str)) != 'benign').astype(np.int8)


def carregar_bases(config, linhas=None):
    """Mesmo pré-processamento do E2, sem gravar nada nas pastas do experimento.

    Eu converto cada dataset para float32 antes de ler o próximo, para não manter as
    tabelas originais na memória.
    """
    import gc
    from Modulos.carregamento import carregar_dataset
    from Modulos.preprocessamento import preprocessar_base
    bases, classes = {}, {}
    for nome in config['datasets']['bases']:
        X, y = preprocessar_base(carregar_dataset(nome, config, nrows=linhas), config['preprocessamento'], nome)
        nomes, cod = np.unique(y.to_numpy().astype(str), return_inverse=True)
        classes[nome] = (cod.astype(np.int16), [str(n) for n in nomes])
        bases[nome] = (X.to_numpy(dtype='float32'), list(X.columns), binarizar(y.to_numpy()))
        print(f'[base] {nome}: {len(y)} registros, {int(bases[nome][2].sum())} de ataque, '
              f'{len(nomes)} classes', flush=True)
        del X, y
        gc.collect()
    # Atributos comuns, na ordem do primeiro dataset: a mesma regra de alinhar_colunas.
    comuns = set.intersection(*(set(c) for _, c, _ in bases.values()))
    ordem = [c for c in next(iter(bases.values()))[1] if c in comuns]
    saida = {}
    for nome, (X, colunas, y) in bases.items():
        saida[nome] = (X if colunas == ordem else X[:, [colunas.index(c) for c in ordem]], y)
    return saida, ordem, classes


def ler_mascaras(pasta, ordem):
    """Baseline e soluções do E2, na ordem dos arquivos de avaliação."""
    pasta = Path(pasta)
    arquivos = [pasta/'avaliacao_baseline.json'] + sorted(pasta.glob('avaliacao_solucao_*.json'))
    mascaras = {}
    for n, arquivo in enumerate(a for a in arquivos if a.exists()):
        dados = dm.ler_json(arquivo)
        if dados['atributos'] != list(ordem):
            raise ValueError(f'Os atributos de {arquivo.name} não coincidem com os datasets carregados.')
        mascaras['Baseline' if n == 0 else f'S{n}'] = [int(b) for b in dados['avaliacoes'][0]['mascara']]
    if not mascaras:
        raise FileNotFoundError(f'Eu não encontrei avaliações em {pasta}.')
    return mascaras


def subamostrar(y, seed, proporcao=1.):
    """Índices do treino depois de reduzir a classe maior por sorteio sem reposição.

    ``proporcao`` é menor/maior depois do sorteio: 1 iguala as duas classes.
    """
    y = np.asarray(y)
    cont = np.bincount(y, minlength=2)
    if cont.min() == 0:
        raise ValueError('O treino precisa ter registros benignos e de ataque.')
    maior, menor = int(cont.argmax()), int(cont.argmin())
    if cont[0] == cont[1]:
        maior, menor = 0, 1
    manter = min(int(cont[maior]), int(round(cont[menor]/proporcao)))
    sorteados = np.random.default_rng(seed).choice(np.flatnonzero(y == maior), size=manter, replace=False)
    indices = np.sort(np.concatenate([np.flatnonzero(y == menor), sorteados]))
    info = dict(benignos_antes=int(cont[0]), ataques_antes=int(cont[1]),
                classe_reduzida='ataque' if maior else 'benigno',
                benignos_depois=int((y[indices] == 0).sum()), ataques_depois=int((y[indices] == 1).sum()),
                registros_antes=int(len(y)), registros_depois=int(len(indices)), seed=int(seed),
                sha256_dos_indices=hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest())
    return indices, info


# ----------------------------------------------------------------------------- medidas

def matriz(y, pred):
    """[[benigno certo, benigno como ataque], [ataque como benigno, ataque certo]]."""
    return np.bincount(np.asarray(y, dtype=np.int64)*2 + np.asarray(pred, dtype=np.int64), minlength=4).reshape(2, 2)


def medidas(cm):
    cm = np.asarray(cm, dtype=float)
    m = dm.binario(cm, 0)
    p = cm[1].sum()/cm.sum()
    m.update(mcc=dm.mcc(cm), acuracia_balanceada=(m['recall_benigno'] + m['recall_ataque'])/2,
             proporcao_ataque=p, trivial_sempre_benigno=(1-p)/(2-p), trivial_sempre_ataque=p/(1+p),
             vn=int(cm[0, 0]), fp=int(cm[0, 1]), fn=int(cm[1, 0]), vp=int(cm[1, 1]))
    return m


def pai(classe):
    return dm.CATEGORIAS_PAI.get(classe.casefold(), classe.casefold())


def resumir_quebra(por_classe):
    """Recall de ataque nas classes conhecidas e nas nunca vistas, pelo nome e pela categoria-pai."""
    saida = {}
    for sufixo, chave in [('', 'conhecida'), ('_pai', 'conhecida_pela_categoria_pai')]:
        for grupo, valor in [('conhecidos', True), ('nunca_vistos', False)]:
            sel = [l for l in por_classe if l[chave] == valor]
            total = sum(l['registros'] for l in sel)
            saida[f'ataques_{grupo}{sufixo}'] = int(total)
            saida[f'classes_{grupo}{sufixo}'] = len(sel)
            saida[f'recall_ataque_{grupo}{sufixo}'] = sum(l['detectados'] for l in sel)/total if total else None
    return saida


def quebra_por_classe(cod, nomes, pred, nomes_treino):
    """Uma linha por classe de ataque do destino: quantos registros e quantos foram sinalizados."""
    total = np.bincount(cod, minlength=len(nomes))
    detectados = np.bincount(cod[np.asarray(pred) == 1], minlength=len(nomes))
    ataques_treino = {n for n in nomes_treino if n.casefold() != 'benign'}
    pais_treino = {pai(n) for n in ataques_treino}
    return [dict(classe=n, registros=int(total[i]), detectados=int(detectados[i]),
                 recall=float(detectados[i]/total[i]), conhecida=n in ataques_treino,
                 conhecida_pela_categoria_pai=pai(n) in pais_treino)
            for i, n in enumerate(nomes) if n.casefold() != 'benign' and total[i]]


def treinar(X, y, indices_atributos, condicao, seed, linhas=None):
    modelo = DecisionTreeClassifier(max_depth=PROFUNDIDADE, class_weight=CONDICOES[condicao]['class_weight'],
                                    random_state=seed)
    X = X[:, indices_atributos] if linhas is None else X[np.ix_(linhas, indices_atributos)]
    return modelo.fit(X, y if linhas is None else y[linhas])


def avaliar_cross(bases, mascaras, condicoes, seed, proporcao, feitas, registrar, classes=None,
                  registrar_classe=None):
    """Uma árvore por condição, dataset de treino e máscara; teste nos outros datasets."""
    amostras = {}
    for origem, (X, y) in bases.items():
        indices, info = subamostrar(y, seed, proporcao)
        amostras[origem] = (indices, info)
        print(f"[undersampling] {origem}: {info['registros_antes']} -> {info['registros_depois']} registros; "
              f"classe reduzida: {info['classe_reduzida']}", flush=True)
    for condicao in condicoes:
        for origem, (X, y) in bases.items():
            linhas = amostras[origem][0] if CONDICOES[condicao]['undersampling'] else None
            for solucao, mascara in mascaras.items():
                destinos = [d for d in bases if d != origem and ('cross', condicao, solucao, origem, d) not in feitas]
                if not destinos:
                    continue
                atributos = np.flatnonzero(mascara)
                inicio = time.perf_counter()
                modelo = treinar(X, y, atributos, condicao, seed, linhas)
                for destino in destinos:
                    Xd, yd = bases[destino]
                    pred = modelo.predict(Xd[:, atributos])
                    quebra = {}
                    if classes:
                        por_classe = quebra_por_classe(*classes[destino], pred, classes[origem][1])
                        quebra = resumir_quebra(por_classe)
                        for l in por_classe:
                            registrar_classe(dict(condicao=condicao, solucao=solucao, origem=origem,
                                                  destino=destino, **l))
                    registrar(dict(tipo='cross', condicao=condicao, solucao=solucao, atributos=int(len(atributos)),
                                   origem=origem, destino=destino, registros_de_treino=int(len(y) if linhas is None else len(linhas)),
                                   **medidas(matriz(yd, pred)), **quebra))
                print(f'[cross] {condicao} | {ABREV.get(origem, origem)} | {solucao}: '
                      f'{time.perf_counter()-inicio:.1f} s', flush=True)
    return {o: info for o, (_, info) in amostras.items()}


def avaliar_intra(bases, mascaras, condicoes, seed, proporcao, feitas, registrar, folds=5):
    """Validação cruzada estratificada; o undersampling atinge só os folds de treino."""
    for condicao in condicoes:
        for nome, (X, y) in bases.items():
            for solucao, mascara in mascaras.items():
                if ('intra', condicao, solucao, nome, nome) in feitas:
                    continue
                atributos = np.flatnonzero(mascara)
                cm = np.zeros((2, 2), dtype=np.int64)
                divisor = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
                for fold, (tr, te) in enumerate(divisor.split(np.zeros(len(y)), y)):
                    if CONDICOES[condicao]['undersampling']:
                        tr = tr[subamostrar(y[tr], seed + fold, proporcao)[0]]
                    modelo = treinar(X, y, atributos, condicao, seed, tr)
                    cm += matriz(y[te], modelo.predict(X[np.ix_(te, atributos)]))
                registrar(dict(tipo='intra', condicao=condicao, solucao=solucao, atributos=int(len(atributos)),
                               origem=nome, destino=nome, registros_de_treino=0, **medidas(cm)))
                print(f'[intra] {condicao} | {ABREV.get(nome, nome)} | {solucao}', flush=True)


def referencia_original(pasta):
    """Leitura binária do E2 já gravado: árvore treinada com todas as classes e pesos balanceados.

    A matriz gravada tem uma linha por classe do destino; o ataque conta como sinalizado
    quando não foi previsto como benigno. Devolvo as linhas por direção e as linhas por classe.
    """
    pasta = Path(pasta)
    cross, _ = dm.ler_cross(pasta)
    arquivos = [pasta/'avaliacao_baseline.json'] + sorted(pasta.glob('avaliacao_solucao_*.json'))
    quebras, por_classe = {}, []
    for n, arquivo in enumerate(a for a in arquivos if a.exists()):
        solucao = 'Baseline' if n == 0 else f'S{n}'
        for direcao, diag in dm.ler_json(arquivo)['avaliacoes'][0]['diagnostico_cross'].items():
            cm = np.asarray(diag['matriz_confusao'], dtype=float)
            teste = diag['classes_teste']
            b = teste.index('benign')
            ataques_treino = {c for c in diag['classes_treino'] if c != 'benign'}
            pais_treino = {pai(c) for c in ataques_treino}
            linhas = [dict(classe=c, registros=int(cm[i].sum()), detectados=int(cm[i].sum() - cm[i, b]),
                           recall=float(1 - cm[i, b]/cm[i].sum()), conhecida=c in ataques_treino,
                           conhecida_pela_categoria_pai=pai(c) in pais_treino)
                      for i, c in enumerate(teste) if c != 'benign' and cm[i].sum()]
            origem, destino = dm.curto(direcao).split('→')
            quebras[(solucao, origem, destino)] = resumir_quebra(linhas)
            por_classe += [dict(condicao=ORIGINAL, solucao=solucao, origem=origem, destino=destino, **l)
                           for l in linhas]
    linhas = []
    for l in cross:
        origem, destino = l['direcao'].split('→')
        p = l['proporcao_ataque']
        linhas.append(dict(tipo='cross', condicao=ORIGINAL, solucao=l['solucao'], atributos=l['atributos'],
                           origem=origem, destino=destino, recall_benigno=l['recall_benigno'],
                           recall_ataque=l['recall_ataque'], precisao_ataque=l['precisao_ataque'],
                           f1_macro_binario=l['f1_macro_binario'], acuracia_binaria=l['acuracia_binaria'],
                           acuracia_balanceada=(l['recall_benigno'] + l['recall_ataque'])/2, proporcao_ataque=p,
                           trivial_sempre_benigno=(1-p)/(2-p), trivial_sempre_ataque=p/(1+p),
                           **quebras[(l['solucao'], origem, destino)]))
    return linhas, por_classe


QUEBRA = ('recall_ataque_conhecidos', 'recall_ataque_nunca_vistos', 'recall_ataque_conhecidos_pai',
          'recall_ataque_nunca_vistos_pai')


def medias(linhas, tipo='cross'):
    chaves = ('recall_ataque', 'recall_benigno', 'precisao_ataque', 'f1_macro_binario', 'acuracia_binaria',
              'acuracia_balanceada', 'trivial_sempre_benigno', 'trivial_sempre_ataque')
    saida = []
    for condicao in dict.fromkeys(l['condicao'] for l in linhas if l['tipo'] == tipo):
        for solucao in dict.fromkeys(l['solucao'] for l in linhas if l['tipo'] == tipo and l['condicao'] == condicao):
            sel = [l for l in linhas if (l['tipo'], l['condicao'], l['solucao']) == (tipo, condicao, solucao)]
            linha = dict(tipo=tipo, condicao=condicao, solucao=solucao, atributos=sel[0]['atributos'],
                         avaliacoes=len(sel), **{k: float(np.mean([l[k] for l in sel])) for k in chaves})
            for k in QUEBRA:
                # A média só considera as direções em que o grupo existe no destino.
                valores = [l[k] for l in sel if l.get(k) is not None]
                linha[k] = float(np.mean(valores)) if valores else None
                linha['direcoes_com_' + k.replace('recall_ataque_', '')] = len(valores)
            saida.append(linha)
    return saida


# ----------------------------------------------------------------------------- figuras

def fig_medias(med, saida):
    condicoes = list(dict.fromkeys(m['condicao'] for m in med))
    solucoes = list(dict.fromkeys(m['solucao'] for m in med))
    valor = {(m['condicao'], m['solucao']): m for m in med}
    grupos = [f"{s}\n({valor[(condicoes[-1], s)]['atributos']})" for s in solucoes]
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (chave, titulo) in zip(eixos, [('recall_ataque', 'Recall de ataque'),
                                           ('recall_benigno', 'Recall do benigno'),
                                           ('f1_macro_binario', 'F1-macro binário')]):
        valores = {g: {c: valor[(c, s)][chave] for c in condicoes if (c, s) in valor}
                   for g, s in zip(grupos, solucoes)}
        dm.barras_agrupadas(ax, grupos, condicoes, valores, [CORES.get(c, LARANJA) for c in condicoes])
        ax.set_title(titulo, loc='left')
        if chave == 'f1_macro_binario':
            trivial = med[0]['trivial_sempre_benigno']
            ax.axhline(trivial, color=TEXTO_2, lw=1, ls='--')
            ax.text(len(grupos)-.5, 1.14, f'tracejado: responder sempre "benigno" ({br(trivial)})', ha='right',
                    va='top', fontsize=7.5, color=TEXTO_2)
    marcas, nomes = eixos[0].get_legend_handles_labels()
    fig.legend(marcas, nomes, ncol=len(condicoes), loc='lower center')
    fig.suptitle('Cross-dataset em binário, média das direções: efeito dos pesos e do undersampling '
                 '(entre parênteses, o número de atributos)', x=.01, ha='left', fontsize=10)
    fig.tight_layout(rect=[0, .07, 1, 1])
    salvar(fig, saida, '01_medias_por_condicao')


def fig_direcoes(linhas, condicao, saida):
    sel = [l for l in linhas if l['tipo'] == 'cross' and l['condicao'] == condicao]
    solucoes = list(dict.fromkeys(l['solucao'] for l in sel))
    direcoes = list(dict.fromkeys(f"{ABREV.get(l['origem'], l['origem'])}→{ABREV.get(l['destino'], l['destino'])}"
                                  for l in sel))
    valor = {(f"{ABREV.get(l['origem'], l['origem'])}→{ABREV.get(l['destino'], l['destino'])}", l['solucao']): l
             for l in sel}
    cores = [CINZA, ROSA, AZUL, LARANJA, VERDE][:len(solucoes)]
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (chave, titulo) in zip(eixos, [('recall_ataque', 'Recall de ataque'),
                                           ('recall_benigno', 'Recall do benigno'),
                                           ('f1_macro_binario', 'F1-macro binário')]):
        valores = {d: {s: valor[(d, s)][chave] for s in solucoes} for d in direcoes}
        dm.barras_agrupadas(ax, direcoes, solucoes, valores, cores, rot=20)
        ax.set_title(titulo, loc='left')
        if chave == 'f1_macro_binario':
            for i, d in enumerate(direcoes):
                l = valor[(d, solucoes[0])]
                t = max(l['trivial_sempre_benigno'], l['trivial_sempre_ataque'])
                ax.plot([i-.42, i+.42], [t, t], color=TEXTO_2, lw=1, ls='--')
            ax.plot([], [], color=TEXTO_2, lw=1, ls='--', label='melhor resposta fixa')
    marcas, nomes = eixos[2].get_legend_handles_labels()
    fig.legend(marcas, nomes, ncol=len(nomes), loc='lower center')
    fig.suptitle(f'Cross-dataset em binário, condição "{condicao}", por direção', x=.01, ha='left', fontsize=10)
    fig.tight_layout(rect=[0, .07, 1, 1])
    salvar(fig, saida, '02_por_direcao_' + condicao.replace(' ', '_').replace(':', 'para'))


def fig_conhecidos(med, saida):
    """Recall de ataque nas classes conhecidas e nas nunca vistas, com o custo no recall do benigno."""
    med = [m for m in med if m.get('recall_ataque_nunca_vistos') is not None]
    if not med:
        return
    condicoes = list(dict.fromkeys(m['condicao'] for m in med))
    solucoes = list(dict.fromkeys(m['solucao'] for m in med))
    valor = {(m['condicao'], m['solucao']): m for m in med}
    paineis = [('recall_ataque_conhecidos', 'Recall de ataque: classes que existiam no treino'),
               ('recall_ataque_nunca_vistos', 'Recall de ataque: classes nunca vistas'),
               ('recall_benigno', 'Recall do benigno (o custo)')]
    for sufixo, nome, criterio in [('', '05_ataques_conhecidos_e_nunca_vistos', 'pelo nome exato da classe'),
                                   ('_pai', '06_ataques_conhecidos_e_nunca_vistos_categoria_pai',
                                    'pela categoria-pai')]:
        fig, eixos = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, (chave, titulo) in zip(eixos, paineis):
            chave = chave + sufixo if chave != 'recall_benigno' else chave
            valores = {s: {c: (valor[(c, s)][chave] or 0.) for c in condicoes if (c, s) in valor}
                       for s in solucoes}
            dm.barras_agrupadas(ax, solucoes, condicoes, valores, [CORES.get(c, LARANJA) for c in condicoes])
            n = valor[(condicoes[-1], solucoes[0])].get('direcoes_com_' + chave.replace('recall_ataque_', ''))
            ax.set_title(titulo + (f' ({n} direções)' if n is not None else ''), loc='left', fontsize=9)
        marcas, nomes = eixos[0].get_legend_handles_labels()
        fig.legend(marcas, nomes, ncol=len(condicoes), loc='lower center')
        fig.suptitle(f'Cross-dataset em binário: ataques conhecidos e nunca vistos, {criterio} '
                     '(média das direções em que o grupo existe)', x=.01, ha='left', fontsize=10)
        fig.tight_layout(rect=[0, .07, 1, 1])
        salvar(fig, saida, nome)


def fig_balanceamento(amostragem, saida, proporcao=1.):
    """Um painel por dataset, cada um com a própria escala.

    Com um eixo comum, o treino do UNSW depois do undersampling (150.158 registros) tinha menos de
    1 % da altura do eixo, que ia até os 18.893.455 registros do CIC, e a barra não aparecia.
    """
    nomes = list(amostragem)
    mil = lambda v: f'{int(v):,}'.replace(',', '.')
    fig, eixos = plt.subplots(1, len(nomes), figsize=(3.5*len(nomes), 4.3), squeeze=False)
    for ax, n in zip(eixos[0], nomes):
        a = amostragem[n]
        topo = a['registros_antes']
        for i, (sufixo, hachura) in enumerate([('antes', None), ('depois', '//')]):
            ben, atq = a[f'benignos_{sufixo}'], a[f'ataques_{sufixo}']
            ax.bar(i, ben, .6, color=AZUL, hatch=hachura, edgecolor='white', label=f'Benigno, {sufixo}')
            ax.bar(i, atq, .6, bottom=ben, color=LARANJA, hatch=hachura, edgecolor='white',
                   label=f'Ataque, {sufixo}')
            ax.text(i, ben + atq + topo*.02, f"{mil(ben + atq)} registros\n{br(100*ben/(ben + atq), 1)} % benigno",
                    ha='center', va='bottom', fontsize=7.5)
            for base, valor in [(0, ben), (ben, atq)]:
                if valor > topo*.07:   # só escrevo dentro da barra quando o número cabe
                    ax.text(i, base + valor/2, mil(valor), ha='center', va='center', fontsize=7,
                            bbox=dict(boxstyle='round,pad=.2', fc='white', ec='none', alpha=.85))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['antes', 'depois'])
        ax.set_xlim(-.6, 1.6)
        ax.set_ylim(0, topo*1.2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: mil(v)))
        ax.tick_params(axis='y', labelsize=7.5)
        ax.grid(axis='y', color=GRADE, lw=.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{ABREV.get(n, n)}: sobra {br(100*a['registros_depois']/a['registros_antes'], 1)} % do treino\n"
                     f"(classe reduzida: {a['classe_reduzida']})", loc='left', fontsize=9)
    eixos[0][0].set_ylabel('Registros no treino (escala própria de cada dataset)')
    fig.legend(*eixos[0][0].get_legend_handles_labels(), ncol=4, loc='lower center', fontsize=8)
    semente = next(iter(amostragem.values()))['seed']
    # proporcao é menor/maior depois do sorteio: 1 dá 1 para 1; 0,5 dá 1 para 2.
    fig.suptitle(f'Treino de cada dataset antes e depois do random undersampling de 1 para {1/proporcao:g} '
                 f'(seed {semente})', x=.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=[0, .07, 1, .95])
    salvar(fig, saida, '03_balanceamento_do_treino')


def fig_intra(linhas, saida):
    sel = [l for l in linhas if l['tipo'] == 'intra' and l['solucao'] == 'Baseline']
    if not sel:
        return
    condicoes = list(dict.fromkeys(l['condicao'] for l in sel))
    bases = list(dict.fromkeys(l['origem'] for l in sel))
    valor = {(l['origem'], l['condicao']): l for l in sel}
    metricas = [('acuracia_binaria', 'Acurácia'), ('acuracia_balanceada', 'Acurácia\nbalanceada'),
                ('f1_macro_binario', 'F1-macro\nbinário'), ('recall_benigno', 'Recall do\nbenigno'),
                ('recall_ataque', 'Recall de\nataque')]
    fig, eixos = plt.subplots(1, len(bases), figsize=(5*len(bases), 3.9), squeeze=False)
    for ax, base in zip(eixos[0], bases):
        valores = {r: {c: valor[(base, c)][ch] for c in condicoes} for ch, r in metricas}
        dm.barras_agrupadas(ax, [r for _, r in metricas], condicoes, valores, [CORES.get(c, LARANJA) for c in condicoes])
        ax.set_title(ABREV.get(base, base), loc='left')
    marcas, nomes = eixos[0][0].get_legend_handles_labels()
    fig.legend(marcas, nomes, ncol=len(condicoes), loc='lower center')
    fig.suptitle('Intra-dataset em binário, baseline, validação cruzada de 5 folds', x=.01, ha='left', fontsize=10)
    fig.tight_layout(rect=[0, .08, 1, 1])
    salvar(fig, saida, '04_intra_dataset')


# ----------------------------------------------------------------------------- principal

def executar(bases, mascaras, saida, seed=42, proporcao=1., condicoes=None, intra=False, original=None,
             descricao=None, classes=None):
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    condicoes = list(condicoes or CONDICOES)
    protocolo = dict(seed=seed, proporcao_menor_sobre_maior=proporcao, profundidade=PROFUNDIDADE,
                     condicoes={c: CONDICOES[c] for c in condicoes}, bases=list(bases),
                     registros={n: int(len(y)) for n, (_, y) in bases.items()}, mascaras=mascaras,
                     descricao=descricao)
    arquivo, registro = saida/'protocolo.json', saida/'resultados.jsonl'
    if arquivo.exists():
        anterior = json.loads(arquivo.read_text())
        mudou = [k for k in protocolo if k != 'condicoes' and anterior.get(k) != protocolo[k]]
        if mudou:
            raise ValueError(f'O protocolo desta pasta é outro (mudou: {mudou}); eu exijo uma pasta nova.')
        protocolo['condicoes'] = {**anterior['condicoes'], **protocolo['condicoes']}
    arquivo.write_text(json.dumps(protocolo, ensure_ascii=False, indent=2))
    linhas = [json.loads(l) for l in registro.read_text().splitlines()] if registro.exists() else []
    feitas = {(l['tipo'], l['condicao'], l['solucao'], l['origem'], l['destino']) for l in linhas}

    registro_classes = saida/'por_classe.jsonl'
    por_classe = [json.loads(l) for l in registro_classes.read_text().splitlines()] if registro_classes.exists() else []

    def registrar(linha):
        linhas.append(linha)
        with registro.open('a') as f:
            f.write(json.dumps(linha, ensure_ascii=False) + '\n')

    def registrar_classe(linha):
        por_classe.append(linha)
        with registro_classes.open('a') as f:
            f.write(json.dumps(linha, ensure_ascii=False) + '\n')

    amostragem = avaliar_cross(bases, mascaras, condicoes, seed, proporcao, feitas, registrar, classes,
                               registrar_classe)
    if intra:
        avaliar_intra(bases, mascaras, condicoes, seed, proporcao, feitas, registrar)
    originais, classes_originais = referencia_original(original) if original else ([], [])
    todas = originais + linhas
    med = medias(todas)
    def curtos(l):
        return {**l, 'origem': ABREV.get(l['origem'], l['origem']), 'destino': ABREV.get(l['destino'], l['destino'])}
    salvar_csv(saida/'resultados.csv', [curtos({k: l.get(k, '') for k in todas[-1]}) for l in todas])
    salvar_csv(saida/'recall_por_classe.csv', [curtos(l) for l in classes_originais + por_classe])
    fig_conhecidos(med, saida)
    salvar_csv(saida/'medias.csv', med + medias(todas, 'intra'))
    fig_medias(med, saida)
    for condicao in dict.fromkeys(l['condicao'] for l in linhas if l['tipo'] == 'cross'):
        fig_direcoes(todas, condicao, saida)
    fig_balanceamento(amostragem, saida, proporcao)
    fig_intra(todas, saida)
    resumo = dict(protocolo=protocolo, amostragem=amostragem, medias_cross=med, medias_intra=medias(todas, 'intra'))
    (saida/'resumo.json').write_text(json.dumps(resumo, ensure_ascii=False, indent=2))
    return resumo


def main():
    from Modulos.experimento import caminho_local, ler_config
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(RAIZ/'src/config_tres_datasets.yaml'))
    parser.add_argument('--metricas', default=None, help='pasta pareto_* com as avaliações do E2')
    parser.add_argument('--saida', default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--proporcao', type=float, default=1., help='menor/maior depois do sorteio; 1 iguala')
    parser.add_argument('--condicoes', nargs='*', default=None, choices=list(CONDICOES))
    parser.add_argument('--intra', action='store_true', help='também a validação cruzada dentro de cada dataset')
    parser.add_argument('--linhas', type=int, default=None, help='só para ensaio: lê as primeiras linhas de cada arquivo')
    args = parser.parse_args()
    config = ler_config(args.config)
    metricas = Path(args.metricas) if args.metricas else \
        sorted(caminho_local(config['resultados']['pasta_metricas']).glob('pareto_*'))[0]
    padrao = 'cross_binario_undersampling' + ('_ensaio' if args.linhas else '')
    saida = args.saida or RAIZ/'Resultados/diagnosticos'/padrao
    bases, ordem, classes = carregar_bases(config, args.linhas)
    resumo = executar(bases, ler_mascaras(metricas, ordem), saida, args.seed, args.proporcao, args.condicoes,
                      args.intra, None if args.linhas else metricas,
                      descricao=f'linhas={args.linhas}; config={Path(args.config).name}; metricas={metricas.name}',
                      classes=classes)
    for m in resumo['medias_cross']:
        vistos, novos = m.get('recall_ataque_conhecidos'), m.get('recall_ataque_nunca_vistos')
        print(f"{m['condicao']:32s} {m['solucao']:9s} recall de ataque {br(m['recall_ataque'])} "
              f"(conhecidos {br(vistos) if vistos is not None else 'não há'}; "
              f"nunca vistos {br(novos) if novos is not None else 'não há'}) | "
              f"recall do benigno {br(m['recall_benigno'])} | F1-macro binário {br(m['f1_macro_binario'])}")
    print(f'Saídas em {saida}')


if __name__ == '__main__':
    main()
