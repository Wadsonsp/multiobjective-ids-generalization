"""Eu recalculo métricas adicionais a partir dos resultados já gravados e gero os gráficos.

Eu não treino, não leio os Parquets e não altero nenhum experimento. Tudo sai das
matrizes de confusão, dos históricos de hipervolume e do resumo da preparação.

Saídas (CSV, JSON e figuras PNG/PDF):
  01 hipervolume por geração no E1, no E2 e no E3;
  02 métricas do E3 no teste (F1-macro, acurácia, leitura binária, MCC);
  03 precisão, recall e F1 por classe do baseline do E3;
  04 para quais classes o tráfego benigno é desviado no E3;
  05 leitura binária do cross-dataset no E1 e no E2 (recall de ataque e de benigno);
  06 acurácia contra F1-macro na validação intra-dataset do E2;
  07 distribuição das classes por partição do E3 e indicadores de balanceamento;
  08 erro por classe (1 - F1, 1 - recall e 1 - precisão) em cada solução do E3;
  09 F1 de cada classe do destino em cada direção do cross-dataset do E2.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TEXTO, TEXTO_2, GRADE = '#0b0b0b', '#52514e', '#e4e3df'
AZUL, VERDE, LARANJA, ROSA, CINZA = '#2a78d6', '#008300', '#eda100', '#e87ba4', '#52514e'
ABREV = {'NF-UNSW-NB15-v2': 'UNSW', 'NF-ToN-IoT-v2': 'ToN', 'NF-CSE-CIC-IDS2018-v2': 'CIC'}
PARTES = ('treino', 'validacao', 'teste')

# Eu sigo o agrupamento de Sarhan, Layeghy e Portmann (NF-UQ-NIDS-v2): os subtipos do
# CIC-IDS2018 são renomeados para a categoria-pai. As demais classes ficam como estão.
CATEGORIAS_PAI = {
    'dos attacks-hulk': 'dos', 'dos attacks-goldeneye': 'dos',
    'dos attacks-slowloris': 'dos', 'dos attacks-slowhttptest': 'dos',
    'ddos attack-hoic': 'ddos', 'ddos attacks-loic-http': 'ddos', 'ddos attack-loic-udp': 'ddos',
    'ftp-bruteforce': 'brute force', 'ssh-bruteforce': 'brute force',
    'brute force -web': 'brute force', 'brute force -xss': 'brute force',
    'sql injection': 'injection',
}

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': TEXTO_2, 'axes.labelcolor': TEXTO,
                     'xtick.color': TEXTO_2, 'ytick.color': TEXTO_2, 'axes.titlesize': 10,
                     'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False})


# ----------------------------------------------------------------------------- contas

def br(x, casas=3):
    """Eu escrevo números com vírgula decimal."""
    return f'{x:.{casas}f}'.replace('.', ',')


def indice_benigno(classes):
    return [c.casefold() for c in classes].index('benign')


def colapsar(cm, classes, mapa):
    """Eu somo linhas e colunas das classes que recebem o mesmo nome novo."""
    cm = np.asarray(cm, dtype=float)
    novas = sorted({mapa(c) for c in classes})
    destino = np.array([novas.index(mapa(c)) for c in classes])
    saida = np.zeros((len(novas), len(novas)))
    np.add.at(saida, (destino[:, None], destino[None, :]), cm)
    return saida, novas


def f1_por_classe(cm):
    cm = np.asarray(cm, dtype=float)
    suporte, previstos, acertos = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    return np.divide(2*acertos, suporte+previstos, out=np.zeros(len(cm)), where=(suporte+previstos) > 0)


def mcc(cm):
    """Coeficiente de Matthews para várias classes, a partir da matriz de confusão."""
    cm = np.asarray(cm, dtype=float)
    t, p, s, c = cm.sum(axis=1), cm.sum(axis=0), cm.sum(), np.trace(cm)
    den = np.sqrt((s*s - (p*p).sum()) * (s*s - (t*t).sum()))
    return float((c*s - (p*t).sum())/den) if den else 0.


def binario(cm, benigno):
    """Benigno contra ataque: um ataque previsto como outro ataque conta como detectado."""
    cm = np.asarray(cm, dtype=float)
    ataques = np.arange(len(cm)) != benigno
    n_ben, n_atq = cm[benigno].sum(), cm[ataques].sum()
    vn = cm[benigno, benigno]
    vp = cm[np.ix_(ataques, ataques)].sum()
    fp, fn = n_ben - vn, n_atq - vp
    f1_atq = 2*vp/(2*vp + fp + fn) if (2*vp + fp + fn) else 0.
    f1_ben = 2*vn/(2*vn + fp + fn) if (2*vn + fp + fn) else 0.
    return dict(recall_benigno=vn/n_ben if n_ben else np.nan,
                recall_ataque=vp/n_atq if n_atq else np.nan,
                precisao_ataque=vp/(vp+fp) if (vp+fp) else 0.,
                precisao_benigno=vn/(vn+fn) if (vn+fn) else 0.,
                f1_macro_binario=(f1_atq+f1_ben)/2,
                acuracia_binaria=(vp+vn)/cm.sum() if cm.sum() else np.nan)


def resumo_matriz(cm, classes):
    """Eu reúno as métricas de uma matriz quadrada com o vocabulário do treino."""
    cm = np.asarray(cm, dtype=float)
    suporte, acertos = cm.sum(axis=1), np.diag(cm)
    presentes = suporte > 0
    recall = np.divide(acertos, suporte, out=np.zeros(len(cm)), where=presentes)
    pais, _ = colapsar(cm, classes, lambda c: CATEGORIAS_PAI.get(c.casefold(), c.casefold()))
    saida = dict(f1_macro=float(f1_por_classe(cm).mean()),
                 acuracia=float(acertos.sum()/cm.sum()),
                 acuracia_balanceada=float(recall[presentes].mean()),
                 mcc=mcc(cm),
                 f1_macro_categorias_pai=float(f1_por_classe(pais).mean()),
                 classes=len(classes), categorias_pai=len(pais))
    saida.update(binario(cm, indice_benigno(classes)))
    return saida


def destinos_do_benigno(cm, classes):
    """Para onde vão os registros benignos classificados como ataque."""
    cm = np.asarray(cm, dtype=float)
    b = indice_benigno(classes)
    linha = cm[b].copy()
    total, erros = linha.sum(), linha.sum() - linha[b]
    linhas = []
    for j in np.argsort(-linha):
        if j == b or linha[j] == 0:
            continue
        previstos = cm[:, j].sum()
        linhas.append(dict(classe_prevista=classes[j], benignos_desviados=int(linha[j]),
                           parte_dos_falsos_alarmes=linha[j]/erros if erros else 0.,
                           parte_do_benigno=linha[j]/total if total else 0.,
                           suporte_da_classe=int(cm[j].sum()),
                           recall_da_classe=cm[j, j]/cm[j].sum() if cm[j].sum() else 0.,
                           precisao_da_classe=cm[j, j]/previstos if previstos else 0.))
    return linhas


def decompor_cross(diag, f1_macro):
    """F1-macro cross = soma dos F1 das classes em comum / número de rótulos que aparecem.

    A matriz gravada tem uma linha por classe do teste e uma coluna a mais, que reúne as
    previsões de classes que não existem no teste.
    """
    treino, teste = diag['classes_treino'], diag['classes_teste']
    cm = np.asarray(diag['matriz_confusao'], dtype=float)
    comuns = [c for c in teste if c in treino]
    soma = 0.
    for c in comuns:
        i = teste.index(c)
        vp = cm[i, i]
        den = cm[i].sum() + cm[:, i].sum()
        soma += 2*vp/den if den else 0.
    rotulos = int(round(soma/f1_macro)) if f1_macro else 0
    b = teste.index('benign')
    n_ben = cm[b].sum()
    n_atq = cm.sum() - n_ben
    vn = cm[b, b]
    prev_ben = cm[:, b].sum()
    vp = n_atq - (prev_ben - vn)
    fp, fn = n_ben - vn, n_atq - vp
    f1_atq = 2*vp/(2*vp+fp+fn) if (2*vp+fp+fn) else 0.
    f1_ben = 2*vn/(2*vn+fp+fn) if (2*vn+fp+fn) else 0.
    return dict(classes_em_comum=len(comuns), soma_f1_comuns=soma, rotulos=rotulos,
                limite=len(comuns)/rotulos if rotulos else np.nan,
                proporcao_ataque=n_atq/cm.sum(), recall_ataque=vp/n_atq if n_atq else np.nan,
                recall_benigno=vn/n_ben if n_ben else np.nan,
                precisao_ataque=vp/(vp+fp) if (vp+fp) else 0.,
                f1_macro_binario=(f1_atq+f1_ben)/2, acuracia_binaria=(vp+vn)/cm.sum())


def indicadores_balanceamento(contagens):
    """Quanto mais perto de 1 a entropia normalizada, mais equilibradas as classes."""
    n = np.array([v for v in contagens if v > 0], dtype=float)
    p = n/n.sum()
    entropia = float(-(p*np.log(p)).sum())
    return dict(classes=len(n), registros=int(n.sum()), maior_classe=float(p.max()),
                razao_maior_menor=float(n.max()/n.min()),
                entropia_normalizada=entropia/np.log(len(n)) if len(n) > 1 else 0.,
                classes_efetivas=float(np.exp(entropia)))


def divergencia_js(a, b):
    """Jensen-Shannon (base 2) entre duas distribuições de classes: 0 = iguais, 1 = disjuntas."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a/a.sum(), b/b.sum()
    m = (a+b)/2

    def kl(x, y):
        ok = x > 0
        return float((x[ok]*np.log2(x[ok]/y[ok])).sum())
    return (kl(a, m) + kl(b, m))/2


# ----------------------------------------------------------------------------- leitura

def ler_json(caminho):
    caminho = Path(caminho)
    texto = caminho.read_text()
    if texto.startswith('version https://git-lfs'):
        raise RuntimeError(f'{caminho} é um ponteiro do Git LFS; execute "git lfs pull".')
    return json.loads(texto)


def curto(direcao):
    a, b = direcao.split('->')
    return f'{ABREV.get(a, a)}→{ABREV.get(b, b)}'


def ler_cross(pasta):
    """Eu leio baseline e soluções de uma pasta de métricas do protocolo de transferência."""
    pasta = Path(pasta)
    arquivos = [pasta/'avaliacao_baseline.json'] + sorted(pasta.glob('avaliacao_solucao_*.json'))
    cross, intra = [], []
    for n, arquivo in enumerate(a for a in arquivos if a.exists()):
        av = ler_json(arquivo)['avaliacoes'][0]
        nome = 'Baseline' if n == 0 else f'S{n}'
        for direcao, diag in av.get('diagnostico_cross', {}).items():
            f1 = av['f1_macro_cross_por_direcao'][direcao]
            linha = dict(solucao=nome, atributos=av['numero_atributos'], direcao=curto(direcao),
                         f1_macro=f1, proporcao_desconhecidas=diag['prop_desconhecidas'])
            linha.update(decompor_cross(diag, f1))
            cross.append(linha)
        for base, det in av.get('detalhes_intra', {}).items():
            cm = np.asarray(det['matriz_confusao'], dtype=float)
            suporte = cm.sum(axis=1)
            recall = np.divide(np.diag(cm), suporte, out=np.zeros(len(cm)), where=suporte > 0)
            b = indice_benigno(det['classes'])
            intra.append(dict(solucao=nome, atributos=av['numero_atributos'], base=ABREV.get(base, base),
                              f1_macro=det['f1_macro'], acuracia=float(np.trace(cm)/cm.sum()),
                              acuracia_balanceada=float(recall[suporte > 0].mean()),
                              maior_classe=float(suporte.max()/suporte.sum()),
                              recall_benigno=float(recall[b]), **{k: v for k, v in binario(cm, b).items()
                                                                  if k in ('recall_ataque', 'f1_macro_binario')}))
    return cross, intra


def ler_hv_csv(caminho):
    with Path(caminho).open(encoding='utf-8-sig') as f:
        return [(int(l['geracao']), float(l['hipervolume'])) for l in csv.DictReader(f)]


def ler_e3(pasta, pareto=None):
    pasta = Path(pasta)
    testes = {}
    for arquivo in sorted((pasta/'teste').glob('*.json')):
        t = ler_json(arquivo)
        testes[t['id']] = t
    ordem = sorted(testes, key=lambda i: (i != 'Baseline', -sum(testes[i]['mascara'])))
    hv = None
    try:
        estado = ler_json(pareto or pasta/'pareto_validacao.json')
        hv = [(h['geracao'], h['hipervolume']) for h in estado['historico']]
    except (RuntimeError, FileNotFoundError) as erro:
        print(f'[aviso] hipervolume do E3 não lido: {erro}', flush=True)
    return [testes[i] for i in ordem], ler_json(pasta/'preparacao_resumo.json'), hv


# ----------------------------------------------------------------------------- figuras

def salvar(fig, saida, nome):
    fig.savefig(saida/f'{nome}.png', dpi=160, bbox_inches='tight')
    fig.savefig(saida/f'{nome}.pdf', bbox_inches='tight')
    plt.close(fig)


def salvar_csv(caminho, linhas):
    if not linhas:
        return
    with Path(caminho).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def fig_hv(series, saida):
    fig, eixos = plt.subplots(1, len(series), figsize=(4.2*len(series), 3.4))
    for ax, (titulo, pontos) in zip(np.atleast_1d(eixos), series.items()):
        g, h = zip(*pontos)
        ax.plot(g, h, color=AZUL, lw=1.6)
        ax.scatter([g[0], g[-1]], [h[0], h[-1]], color=AZUL, s=18, zorder=3)
        ax.annotate(br(h[0]), (g[0], h[0]), textcoords='offset points', xytext=(6, -12), color=TEXTO)
        ax.annotate(br(h[-1]), (g[-1], h[-1]), textcoords='offset points', xytext=(-4, 8), ha='right', color=TEXTO)
        ax.set_title(titulo, loc='left')
        ax.set_xlabel('Geração')
        ax.set_ylabel('HV (hipervolume)')
        ax.grid(color=GRADE, lw=.6)
        ax.set_ylim(min(h) - .12*(max(h)-min(h) or 1), max(h) + .12*(max(h)-min(h) or 1))
    fig.suptitle('HV (hipervolume) por geração. Os valores não são comparáveis entre os experimentos.',
                 x=.01, ha='left', fontsize=10)
    fig.tight_layout()
    salvar(fig, saida, '01_hv_experimentos')


def barras_agrupadas(ax, grupos, series, valores, cores, casas=3, rot=0, topo=1.18):
    largura = .8/len(series)
    x = np.arange(len(grupos))
    for i, (s, cor) in enumerate(zip(series, cores)):
        v = [valores[g][s] for g in grupos]
        pos = x + (i - (len(series)-1)/2)*largura
        ax.bar(pos, v, largura*.92, color=cor, label=s)
        for p, y in zip(pos, v):
            ax.text(p, y + .01*topo, br(y, casas), ha='center', va='bottom', fontsize=6.5, rotation=90, color=TEXTO)
    ax.set_xticks(x)
    ax.set_xticklabels(grupos, rotation=rot)
    ax.set_ylim(0, topo)
    ax.grid(axis='y', color=GRADE, lw=.6)
    ax.set_axisbelow(True)


def fig_metricas_e3(linhas, saida):
    metricas = [('f1_macro', 'F1-macro\n(31 classes)'), ('acuracia', 'Acurácia'),
                ('acuracia_balanceada', 'Acurácia\nbalanceada'), ('recall_benigno', 'Recall do\nbenigno'),
                ('recall_ataque', 'Recall de\nataque'), ('precisao_ataque', 'Precisão de\nataque'),
                ('f1_macro_binario', 'F1-macro\nbinário'), ('mcc', 'MCC')]
    nomes = [f"{l['solucao']} ({l['atributos']})" for l in linhas]
    valores = {rot: {n: l[ch] for n, l in zip(nomes, linhas)} for ch, rot in metricas}
    fig, ax = plt.subplots(figsize=(11, 4.2))
    barras_agrupadas(ax, [r for _, r in metricas], nomes, valores,
                     [CINZA, AZUL, VERDE, LARANJA, ROSA][:len(nomes)])
    ax.set_title('E3, teste reservado: métricas por solução (entre parênteses, o número de atributos)', loc='left')
    ax.legend(ncol=len(nomes), loc='upper center', bbox_to_anchor=(.5, -.2))
    fig.tight_layout()
    salvar(fig, saida, '02_metricas_e3_teste')


def fig_classes_e3(teste, saida):
    por = sorted(teste['medidas']['geral']['por_classe'], key=lambda c: c['suporte'])
    y = np.arange(len(por))
    fig, ax = plt.subplots(figsize=(8.5, 8))
    ax.barh(y, [c['f1'] for c in por], color='#cde2fb', label='F1')
    ax.scatter([c['precisao'] for c in por], y, color=LARANJA, marker='|', s=90, lw=2, label='Precisão', zorder=3)
    ax.scatter([c['recall'] for c in por], y, color=VERDE, marker='o', s=16, label='Recall', zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c['classe']} ({c['suporte']:,})".replace(',', '.') for c in por], fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel('Valor no teste (entre parênteses, o número de registros da classe)')
    ax.set_title(f"E3, {teste['id']}: precisão, recall e F1 por classe", loc='left')
    ax.grid(axis='x', color=GRADE, lw=.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc='lower right')
    fig.tight_layout()
    salvar(fig, saida, '03_f1_por_classe_e3')


def fig_falsos_alarmes(teste, saida, n=6):
    paineis = [('Conjunto', teste['medidas']['geral'])] + \
              [(ABREV.get(b, b), m) for b, m in teste['medidas']['por_base'].items()]
    fig, eixos = plt.subplots(1, len(paineis), figsize=(4*len(paineis), 3.6))
    for ax, (nome, m) in zip(eixos, paineis):
        d = destinos_do_benigno(m['matriz_confusao'], m['classes'])[:n][::-1]
        cm = np.asarray(m['matriz_confusao'], dtype=float)
        b = indice_benigno(m['classes'])
        ax.barh(range(len(d)), [x['parte_do_benigno'] for x in d], color=LARANJA)
        for i, x in enumerate(d):
            ax.text(x['parte_do_benigno'] + .01, i, br(100*x['parte_do_benigno'], 1) + ' %', va='center', fontsize=8)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([x['classe_prevista'] for x in d], fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_title(f"{nome}: recall do benigno {br(cm[b, b]/cm[b].sum())}", loc='left')
        ax.set_xlabel('Parte do tráfego benigno desviada')
        ax.grid(axis='x', color=GRADE, lw=.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"E3, {teste['id']}, teste: para quais classes o tráfego benigno é desviado",
                 x=.01, ha='left', fontsize=10)
    fig.tight_layout()
    salvar(fig, saida, '04_falsos_alarmes_e3')


def fig_cross_binario(cross, saida, nome, titulo):
    solucoes = list(dict.fromkeys(l['solucao'] for l in cross))
    direcoes = list(dict.fromkeys(l['direcao'] for l in cross))
    cores = [CINZA, ROSA, AZUL, LARANJA, VERDE][:len(solucoes)]
    fig, eixos = plt.subplots(1, 3, figsize=(15, 3.9))
    for ax, (chave, rotulo) in zip(eixos, [('recall_ataque', 'Recall de ataque'),
                                           ('recall_benigno', 'Recall do benigno'),
                                           ('f1_macro', 'F1-macro (todas as classes)')]):
        valores = {d: {l['solucao']: l[chave] for l in cross if l['direcao'] == d} for d in direcoes}
        topo = max(l['f1_macro'] for l in cross)*1.35 if chave == 'f1_macro' else 1.18
        barras_agrupadas(ax, direcoes, solucoes, valores, cores, rot=20, topo=topo)
        ax.set_title(rotulo, loc='left')
    eixos[1].legend(ncol=len(solucoes), loc='upper center', bbox_to_anchor=(.5, -.25))
    fig.suptitle(titulo, x=.01, ha='left', fontsize=10)
    fig.tight_layout()
    salvar(fig, saida, nome)


def fig_intra(intra, saida):
    base_sol = [(l['base'], l['solucao']) for l in intra if l['solucao'] in ('Baseline', intra[-1]['solucao'])]
    grupos = [f'{b}\n{s}' for b, s in base_sol]
    series = ['Acurácia', 'Acurácia balanceada', 'F1-macro', 'Recall do benigno']
    chaves = ['acuracia', 'acuracia_balanceada', 'f1_macro', 'recall_benigno']
    linhas = {(l['base'], l['solucao']): l for l in intra}
    valores = {g: {s: linhas[bs][c] for s, c in zip(series, chaves)} for g, bs in zip(grupos, base_sol)}
    fig, ax = plt.subplots(figsize=(9.5, 4))
    barras_agrupadas(ax, grupos, series, valores, [AZUL, VERDE, CINZA, LARANJA])
    ax.set_title('E2, validação intra-dataset (5 folds): acurácia e F1-macro contam histórias diferentes', loc='left')
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(.5, -.2))
    fig.tight_layout()
    salvar(fig, saida, '06_e2_intra_acuracia_f1')


def fig_distribuicao(prep, saida):
    classes = prep['classes']
    tot = {p: np.array([sum(prep['contagens'][p][b].get(c, 0) for b in prep['bases']) for c in classes])
           for p in PARTES}
    ordem = np.argsort(-tot['treino'])
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(9, 8))
    for i, (p, cor, rot) in enumerate(zip(PARTES, [AZUL, LARANJA, VERDE], ['Treino', 'Validação', 'Teste'])):
        ax.barh(y + (i-1)*.27, np.maximum(tot[p][ordem], .8), .25, color=cor, label=rot)
    ax.set_xscale('log')
    ax.set_yticks(y)
    ax.set_yticklabels([classes[i] for i in ordem], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Registros (escala logarítmica)')
    ind = {p: indicadores_balanceamento(tot[p]) for p in PARTES}
    ax.set_title('E3: registros por classe em cada partição\n'
                 + ' | '.join(f"{r}: entropia norm. {br(ind[p]['entropia_normalizada'])}"
                              for p, r in zip(PARTES, ['treino', 'validação', 'teste'])), loc='left')
    ax.grid(axis='x', color=GRADE, lw=.6)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right')
    fig.tight_layout()
    salvar(fig, saida, '07_distribuicao_classes_e3')
    linhas = [dict(classe=classes[i], **{p: int(tot[p][i]) for p in PARTES},
                   peso_balanceado=float(tot['treino'].sum()/(len(classes)*tot['treino'][i])),
                   bases_com_a_classe=sum(prep['contagens']['treino'][b].get(classes[i], 0) > 0
                                          for b in prep['bases'])) for i in ordem]
    for p in PARTES:
        ind[p]['js_contra_treino'] = divergencia_js(tot[p], tot['treino'])
    return linhas, ind


def nome_do_grupo(datasets):
    """'UNSW, ToN e CIC', sempre na mesma ordem."""
    d = [x for x in ABREV.values() if x in datasets] + [x for x in datasets if x not in ABREV.values()]
    return d[0] if len(d) == 1 else ', '.join(d[:-1]) + ' e ' + d[-1]


def ordem_dos_grupos(grupos):
    """Primeiro as classes que estão em mais datasets; depois UNSW, ToN e CIC."""
    posicao = {x: i for i, x in enumerate(ABREV.values())}
    def chave(g):
        d = g.replace(' e ', ', ').split(', ')
        return (-len(d), [posicao.get(x, 99) for x in d])
    return sorted(set(grupos), key=chave)


def datasets_da_classe(prep):
    """Em quais datasets cada classe aparece, olhando as três partições."""
    return {c: [ABREV.get(b, b) for b in prep['bases']
                if any(prep['contagens'][p][b].get(c, 0) for p in PARTES)] for c in prep['classes']}


def erros_por_classe_e3(testes, prep):
    """Uma linha por partição, solução e classe, com F1, recall e precisão já gravados."""
    onde = datasets_da_classe(prep)
    linhas = []
    for t in testes:
        for parte, medidas in [('validacao', t['validacao']['validacao']['geral']), ('teste', t['medidas']['geral'])]:
            for c in medidas['por_classe']:
                linhas.append(dict(particao=parte, solucao=t['id'], atributos=int(sum(t['mascara'])),
                                   classe=c['classe'], datasets=nome_do_grupo(onde[c['classe']]), suporte=c['suporte'],
                                   f1=c['f1'], recall=c['recall'], precisao=c['precisao'],
                                   erro=1-c['f1'], erro_de_recall=1-c['recall'], erro_de_precisao=1-c['precisao']))
    return linhas


def mapa_de_calor(ax, M, colunas, cmap, vazio=None, fonte=6):
    """Eu desenho a matriz com o valor escrito em cada célula; NaN fica em branco."""
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, br(M[i, j]), ha='center', va='center', fontsize=fonte,
                        color='white' if M[i, j] > .6 else TEXTO)
            elif vazio is not None and vazio[i][j]:
                ax.text(j, i, vazio[i][j], ha='center', va='center', fontsize=fonte, color=TEXTO_2)
    ax.set_xticks(range(len(colunas)))
    ax.set_xticklabels(colunas, fontsize=7)
    ax.tick_params(length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)


def fig_erro_por_classe_e3(linhas, parte, saida):
    """Erro por classe (1 - F1) e os dois tipos de erro; a média de cada coluna fecha a conta."""
    sel = [l for l in linhas if l['particao'] == parte]
    solucoes = list(dict.fromkeys(l['solucao'] for l in sel))
    atributos = {l['solucao']: l['atributos'] for l in sel}
    primeira = [l for l in sel if l['solucao'] == solucoes[0]]
    grupos = ordem_dos_grupos(l['datasets'] for l in primeira)
    ordem = [l for g in grupos for l in sorted((x for x in primeira if x['datasets'] == g),
                                               key=lambda l: -l['suporte'])]
    valor = {(l['solucao'], l['classe']): l for l in sel}
    paineis = [('erro', 'Erro da classe (1 − F1)', '= 1 − F1-macro'),
               ('erro_de_recall', 'Registros da classe que passaram (1 − recall)', ''),
               ('erro_de_precisao', 'Alarmes falsos da classe (1 − precisão)', '')]
    fig, eixos = plt.subplots(1, 3, figsize=(13.5, .27*len(ordem) + 2.2), sharey=True)
    for ax, (chave, titulo, nota) in zip(eixos, paineis):
        M = np.array([[valor[(s, l['classe'])][chave] for s in solucoes] for l in ordem])
        M = np.vstack([M, M.mean(axis=0)])
        mapa_de_calor(ax, M, [f'{s}\n({atributos[s]})' for s in solucoes], 'OrRd')
        ax.set_title(titulo, loc='left', fontsize=9)
        ax.axhline(len(ordem)-.5, color=TEXTO, lw=1)
        pos = 0
        for g in grupos[:-1]:
            pos += sum(l['datasets'] == g for l in ordem)
            ax.axhline(pos-.5, color=TEXTO_2, lw=.6)
    eixos[0].set_yticks(range(len(ordem)+1))
    eixos[0].set_yticklabels([f"[{l['datasets']}] {l['classe']} ({l['suporte']:,})".replace(',', '.') for l in ordem]
                             + ['Média das 31 classes'], fontsize=7)
    nome = {'validacao': 'validação', 'teste': 'teste'}[parte]
    fig.suptitle(f'E3, {nome}: erro por classe em cada solução (entre parênteses, atributos da solução e registros '
                 'da classe).\nA média da primeira matriz é o 1 − F1-macro; classe nunca prevista tem precisão 0 '
                 'por convenção.', x=.01, ha='left', fontsize=9.5)
    fig.tight_layout()
    salvar(fig, saida, f'08_e3_erro_por_classe_{parte}')


def classes_cross(pasta):
    """F1 de cada classe do destino em cada direção, e se o modelo de origem conhecia a classe."""
    pasta = Path(pasta)
    arquivos = [pasta/'avaliacao_baseline.json'] + sorted(pasta.glob('avaliacao_solucao_*.json'))
    linhas = []
    for n, arquivo in enumerate(a for a in arquivos if a.exists()):
        av = ler_json(arquivo)['avaliacoes'][0]
        for direcao, diag in av.get('diagnostico_cross', {}).items():
            cm = np.asarray(diag['matriz_confusao'], dtype=float)
            f1_macro = av['f1_macro_cross_por_direcao'][direcao]
            d = decompor_cross(diag, f1_macro)
            nunca_vistas = sum(c not in diag['classes_treino'] for c in diag['classes_teste'])
            for i, c in enumerate(diag['classes_teste']):
                den = cm[i].sum() + cm[:, i].sum()
                linhas.append(dict(solucao='Baseline' if n == 0 else f'S{n}', direcao=curto(direcao), classe=c,
                                   em_comum=c in diag['classes_treino'], suporte=int(cm[i].sum()),
                                   f1=2*cm[i, i]/den if den else 0., f1_macro_da_direcao=f1_macro,
                                   classes_em_comum=d['classes_em_comum'],
                                   rotulo_das_nunca_vistas=int(nunca_vistas > 0),
                                   previstas_ausentes_no_destino=d['rotulos'] - d['classes_em_comum']
                                   - int(nunca_vistas > 0), rotulos=d['rotulos']))
    return linhas


def fig_classes_cross(linhas, saida, nome, titulo, solucoes=None):
    """Classe do destino x direção: valor = classe em comum; x = classe que o modelo nunca viu."""
    solucoes = solucoes or list(dict.fromkeys(l['solucao'] for l in linhas))
    direcoes = list(dict.fromkeys(l['direcao'] for l in linhas))
    destino = {d: d.split('→')[1] for d in direcoes}
    onde = {}
    for l in linhas:
        onde.setdefault(l['classe'], [])
        if destino[l['direcao']] not in onde[l['classe']]:
            onde[l['classe']].append(destino[l['direcao']])
    chave_grupo = {c: nome_do_grupo(v) for c, v in onde.items()}
    grupos = ordem_dos_grupos(chave_grupo.values())
    classes = [c for g in grupos for c in sorted(c for c in onde if chave_grupo[c] == g)]
    fig, eixos = plt.subplots(1, len(solucoes), figsize=(4.6*len(solucoes) + 1.6, .27*len(classes) + 2.8),
                              sharey=True, squeeze=False)
    for ax, sol in zip(eixos[0], solucoes):
        celula = {(l['classe'], l['direcao']): l for l in linhas if l['solucao'] == sol}
        M = np.full((len(classes), len(direcoes)), np.nan)
        vazio = [['']*len(direcoes) for _ in classes]
        for i, c in enumerate(classes):
            for j, d in enumerate(direcoes):
                l = celula.get((c, d))
                if l is None:
                    continue
                if l['em_comum']:
                    M[i, j] = l['f1']
                else:
                    vazio[i][j] = '×'
        rotulos = []
        for d in direcoes:
            l = next(x for x in linhas if x['solucao'] == sol and x['direcao'] == d)
            rotulos.append(f"{d}\n{br(l['f1_macro_da_direcao'])}\n{l['classes_em_comum']}+"
                           f"{l['rotulo_das_nunca_vistas']}+{l['previstas_ausentes_no_destino']}={l['rotulos']}")
        mapa_de_calor(ax, M, rotulos, 'Blues', vazio, fonte=6.5)
        ax.set_title(sol, loc='left', fontsize=9)
        pos = 0
        for g in grupos[:-1]:
            pos += sum(chave_grupo[c] == g for c in classes)
            ax.axhline(pos-.5, color=TEXTO_2, lw=.6)
        ax.set_xticks(np.arange(-.5, len(direcoes)), minor=True)
        ax.set_yticks(np.arange(-.5, len(classes)), minor=True)
        ax.grid(which='minor', color=GRADE, lw=.5)
        ax.tick_params(which='minor', length=0)
    eixos[0][0].set_yticks(range(len(classes)))
    eixos[0][0].set_yticklabels([f'[{chave_grupo[c]}] {c}' for c in classes], fontsize=7)
    fig.suptitle(titulo + '\nNúmero = F1 da classe em comum. × = classe do destino que o modelo nunca viu. '
                 'Em branco = a classe não existe no destino.\nSob cada direção: F1-macro e a conta dos rótulos: '
                 'em comum + rótulo único das nunca vistas + previstas que não existem no destino.',
                 x=.01, ha='left', fontsize=9.5)
    fig.tight_layout()
    salvar(fig, saida, nome)


# ----------------------------------------------------------------------------- principal

def gerar(saida, e1_metricas, e1_hv, e2_metricas, e2_hv, e3, pareto_e3=None):
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    resumo = {}

    testes, prep, hv_e3 = ler_e3(e3, pareto_e3)
    series = {'E1 (árvore, 2 bases, 2 objetivos)': ler_hv_csv(e1_hv),
              'E2 (árvore, 3 bases, 2 objetivos)': ler_hv_csv(e2_hv)}
    if hv_e3:
        series['E3 (MLP, treino conjunto, 3 objetivos)'] = hv_e3
        salvar_csv(saida/'hv_e3_por_geracao.csv', [dict(geracao=g, hipervolume=h) for g, h in hv_e3])
    fig_hv(series, saida)
    resumo['hipervolume'] = {k: dict(primeira=v[0][1], ultima=v[-1][1], maximo=max(h for _, h in v),
                                    geracao_do_maximo=max(v, key=lambda x: x[1])[0],
                                    quedas=sum(b[1] < a[1] for a, b in zip(v, v[1:])), geracoes=len(v))
                             for k, v in series.items()}

    linhas_e3 = []
    for t in testes:
        linha = dict(solucao=t['id'], atributos=int(sum(t['mascara'])), criterios='+'.join(t['criterios']))
        linha.update(resumo_matriz(t['medidas']['geral']['matriz_confusao'], t['medidas']['geral']['classes']))
        linhas_e3.append(linha)
    salvar_csv(saida/'metricas_e3_teste.csv', linhas_e3)
    fig_metricas_e3(linhas_e3, saida)
    fig_classes_e3(testes[0], saida)
    fig_falsos_alarmes(testes[0], saida)
    alarmes = []
    for t in testes:
        for parte, m in [('Conjunto', t['medidas']['geral'])] + \
                        [(ABREV.get(b, b), m) for b, m in t['medidas']['por_base'].items()]:
            alarmes += [dict(solucao=t['id'], base=parte, **d)
                        for d in destinos_do_benigno(m['matriz_confusao'], m['classes'])]
    salvar_csv(saida/'falsos_alarmes_e3.csv', alarmes)

    for nome, pasta, titulo in [('E1', e1_metricas, 'E1, cross-dataset (árvore, 2 direções)'),
                                ('E2', e2_metricas, 'E2, cross-dataset (árvore, 6 direções)')]:
        cross, intra = ler_cross(pasta)
        salvar_csv(saida/f'metricas_{nome.lower()}_cross.csv', cross)
        salvar_csv(saida/f'metricas_{nome.lower()}_intra.csv', intra)
        fig_cross_binario(cross, saida, f'05_{nome.lower()}_cross_binario',
                          titulo + ': leitura binária (benigno contra ataque) e F1-macro original')
        medias = {}
        for sol in dict.fromkeys(l['solucao'] for l in cross):
            sel = [l for l in cross if l['solucao'] == sol]
            medias[sol] = {k: float(np.mean([l[k] for l in sel]))
                           for k in ('f1_macro', 'recall_ataque', 'recall_benigno', 'precisao_ataque',
                                     'f1_macro_binario', 'acuracia_binaria', 'limite')}
        resumo[f'{nome}_cross_medias'] = medias
        por_classe = classes_cross(pasta)
        salvar_csv(saida/f'classes_{nome.lower()}_cross.csv', por_classe)
        if nome == 'E2':
            fig_intra(intra, saida)
            fig_classes_cross(por_classe, saida, '09_e2_cross_classe_por_direcao',
                              'E2, cross-dataset: F1 de cada classe do destino, por direção',
                              ['Baseline', 'S2', 'S4'])

    erros = erros_por_classe_e3(testes, prep)
    salvar_csv(saida/'erros_por_classe_e3.csv', erros)
    for parte in ('validacao', 'teste'):
        fig_erro_por_classe_e3(erros, parte, saida)

    dist, ind = fig_distribuicao(prep, saida)
    salvar_csv(saida/'distribuicao_classes_e3.csv', dist)
    resumo['balanceamento_e3'] = ind
    resumo['e3_teste'] = {l['solucao']: {k: v for k, v in l.items() if isinstance(v, float)} for l in linhas_e3}
    (saida/'resumo.json').write_text(json.dumps(resumo, ensure_ascii=False, indent=2))
    return resumo


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = RAIZ/'Resultados'
    parser.add_argument('--saida', default=str(res/'diagnosticos/metricas'))
    parser.add_argument('--e1-metricas', default=str(res/'metricas/pareto_20260907_000921_decision_tree'))
    parser.add_argument('--e1-hv', default=str(res/'figuras/orientadores_final/convergencia_nsga2.csv'))
    parser.add_argument('--e2-metricas', default=None,
                        help='pasta pareto_* em Resultados/tres_datasets_v1/metricas (padrão: a única existente)')
    parser.add_argument('--e2-hv', default=str(res/'tres_datasets_v1/figuras/convergencia_nsga2.csv'))
    parser.add_argument('--e3', default=str(res/'mlp_conjunto_v1'))
    parser.add_argument('--pareto-e3', default=None,
                        help='pareto_validacao.json do E3, se o arquivo do repositório for ponteiro do Git LFS')
    args = parser.parse_args()
    e2 = args.e2_metricas or str(sorted((res/'tres_datasets_v1/metricas').glob('pareto_*'))[0])
    resumo = gerar(args.saida, args.e1_metricas, args.e1_hv, e2, args.e2_hv, args.e3, args.pareto_e3)
    print(json.dumps({k: v for k, v in resumo.items() if k.endswith('medias') or k == 'hipervolume'},
                     ensure_ascii=False, indent=2))
    print(f'Saídas em {args.saida}')


if __name__ == '__main__':
    main()
