"""Eu testo duas regras de decisão sobre as MLPs já treinadas do E3, sem treinar de novo.

Hoje a MLP entrega a classe de maior probabilidade. Como eu treinei com pesos
balanceados, as classes raras ganham de graça parte do tráfego benigno. Aqui eu mudo só
a regra que transforma probabilidades em classe:

  1. Limiar por classe: uma classe "guardada" só é anunciada se a probabilidade dela
     passar de um limiar; senão eu fico com a melhor das outras classes.
  2. Correção de prior: eu somo ``alfa * log(frequência da classe no treino)`` ao
     logaritmo da probabilidade. Com alfa = 0 nada muda; com alfa = 1 eu desfaço por
     inteiro o efeito dos pesos balanceados.

Protocolo: as classes guardadas, os limiares e o alfa são escolhidos SÓ na validação,
por regra declarada na linha de comando, e gravados em ``limiares_antes_do_teste.json``
antes de qualquer leitura do teste. O teste só é lido com ``--testar`` e só com as
escolhas gravadas. A validação já serviu para a parada antecipada e para a busca, então
os números de validação são otimistas; o que vale é o teste.

Isto não rebalanceia o dataset nem altera o modelo: muda apenas o ponto de operação.
"""
import argparse
import json
from pathlib import Path
import sys

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from Modulos.dados_mlp import DadosMLP
from Modulos.modelo_mlp import metricas_matriz
from diagnostico_metricas import (ABREV, AZUL, CINZA, GRADE, LARANJA, VERDE, barras_agrupadas, br,
                                  destinos_do_benigno, indice_benigno, resumo_matriz, salvar, salvar_csv)

LIMIARES = [.5, .6, .7, .8, .9, .95, .99]
ALFAS = [0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.]
CHAVES = ('f1_macro', 'acuracia', 'acuracia_balanceada', 'mcc', 'recall_benigno', 'recall_ataque',
          'precisao_ataque', 'f1_macro_binario', 'f1_macro_categorias_pai')


def log_frequencia(meta):
    cont = np.array([sum(meta['contagens']['treino'][b].get(c, 0) for b in meta['bases'])
                     for c in meta['classes']], dtype=float)
    return np.log(cont/cont.sum())


def aplicar(P, limiares=None, alfa=0., log_freq=None):
    """Eu transformo probabilidades em classes segundo a regra pedida."""
    # As probabilidades da MLP chegam em float32; em float64 o piso de 1e-300 existe e o log não vira -inf.
    P = np.asarray(P, dtype=np.float64)
    S = np.log(np.clip(P, 1e-300, None))
    if alfa:
        S = S + alfa*log_freq
    for classe, limiar in (limiares or {}).items():
        S[P[:, int(classe)] < limiar, int(classe)] = -np.inf
    return S.argmax(axis=1)


def matrizes(modelo, dados, indices, parte, regras, lote=65536):
    """Uma passada pela partição; uma matriz de confusão por base para cada regra."""
    ar = dados.abrir(parte)
    n_classes, n_bases = len(dados.meta['classes']), len(dados.meta['bases'])
    log_freq = log_frequencia(dados.meta)
    saida = {nome: np.zeros((n_bases, n_classes, n_classes), dtype=np.int64) for nome in regras}
    for inicio in range(0, len(ar['y']), lote):
        sl = slice(inicio, inicio+lote)
        y, origem = np.asarray(ar['y'][sl]), np.asarray(ar['origem'][sl])
        P = modelo.predict_proba(dados.transformar(ar['X'][sl], indices))
        if P.shape[1] != n_classes:
            raise ValueError('O modelo não conhece todas as classes do vocabulário.')
        for nome, regra in regras.items():
            pred = aplicar(P, regra.get('limiares'), regra.get('alfa', 0.), log_freq)
            chave = (origem.astype(np.int64)*n_classes + y)*n_classes + pred
            saida[nome] += np.bincount(chave, minlength=n_bases*n_classes**2).reshape(saida[nome].shape)
    return saida


def medir(cms, classes):
    return {nome: resumo_matriz(cm.sum(axis=0), classes) for nome, cm in cms.items()}


def classes_guardadas(cm, classes, parte_minima):
    """Classes que recebem pelo menos ``parte_minima`` dos falsos alarmes na validação."""
    return [classes.index(d['classe_prevista']) for d in destinos_do_benigno(cm, classes)
            if d['parte_dos_falsos_alarmes'] >= parte_minima]


def escolher(medidas, candidatos, base, criterio, perda_maxima):
    """Maior critério na validação, sem perder mais que ``perda_maxima`` de recall de ataque."""
    piso = medidas[base]['recall_ataque'] - perda_maxima
    validos = [c for c in candidatos if medidas[c]['recall_ataque'] >= piso]
    melhor = max(validos, key=lambda c: medidas[c][criterio], default=base)
    return melhor if medidas[melhor][criterio] > medidas[base][criterio] else base


def calibrar(modelo, dados, indices, criterio, perda_maxima, parte_minima, guardadas=None, lote=65536):
    """Eu escolho classes guardadas, limiares e alfa olhando só para a validação."""
    classes = dados.meta['classes']
    base = matrizes(modelo, dados, indices, 'validacao', {'atual': {}}, lote)['atual'].sum(axis=0)
    if guardadas is None:
        guardadas = classes_guardadas(base, classes, parte_minima)
    regras = {'atual': {}}
    regras.update({f'limiar|{g}|{t}': dict(limiares={g: t}) for g in guardadas for t in LIMIARES})
    regras.update({f'alfa|{a}': dict(alfa=a) for a in ALFAS if a})
    medidas = medir(matrizes(modelo, dados, indices, 'validacao', regras, lote), classes)
    limiares = {}
    for g in guardadas:
        nome = escolher(medidas, [f'limiar|{g}|{t}' for t in LIMIARES], 'atual', criterio, perda_maxima)
        if nome != 'atual':
            limiares[str(g)] = float(nome.split('|')[2])
    nome_alfa = escolher(medidas, [f'alfa|{a}' for a in ALFAS if a], 'atual', criterio, perda_maxima)
    alfa = float(nome_alfa.split('|')[1]) if nome_alfa != 'atual' else 0.
    finais = {'atual': {}, 'limiar por classe': dict(limiares=limiares), 'correção de prior': dict(alfa=alfa)}
    medidas_finais = medir(matrizes(modelo, dados, indices, 'validacao', finais, lote), classes)
    curvas = [dict(regra=n.split('|')[0], classe=classes[int(n.split('|')[1])] if n.startswith('limiar') else '',
                   valor=float(n.split('|')[-1]) if '|' in n else 0., **{k: medidas[n][k] for k in CHAVES})
              for n in regras]
    return dict(classes_guardadas=[classes[g] for g in guardadas], regras=finais,
                validacao={n: {k: medidas_finais[n][k] for k in CHAVES} for n in finais}), curvas


def fig_curvas(curvas, sol, saida):
    grupos = [('correção de prior (alfa)', [c for c in curvas if c['regra'] in ('alfa', 'atual')])]
    for classe in dict.fromkeys(c['classe'] for c in curvas if c['regra'] == 'limiar'):
        grupos.append((f'limiar de "{classe}" (0 = regra atual)',
                       [c for c in curvas if c['classe'] == classe or c['regra'] == 'atual']))
    fig, eixos = plt.subplots(1, len(grupos), figsize=(4.6*len(grupos), 3.5), squeeze=False)
    for ax, (titulo, pontos) in zip(eixos[0], grupos):
        pontos = sorted(pontos, key=lambda c: c['valor'])
        x = [c['valor'] for c in pontos]
        for chave, rotulo, cor in [('f1_macro', 'F1-macro', CINZA), ('recall_benigno', 'Recall do benigno', LARANJA),
                                   ('recall_ataque', 'Recall de ataque', VERDE), ('acuracia', 'Acurácia', AZUL)]:
            ax.plot(x, [c[chave] for c in pontos], marker='o', ms=3, lw=1.4, color=cor, label=rotulo)
        ax.set_title(titulo, loc='left')
        ax.set_ylim(0, 1.02)
        ax.grid(color=GRADE, lw=.6)
    marcas, nomes = eixos[0][0].get_legend_handles_labels()
    fig.legend(marcas, nomes, ncol=4, loc='lower center')
    fig.suptitle(f'E3, {sol}, validação: efeito de cada regra de decisão', x=.01, ha='left', fontsize=10)
    fig.tight_layout(rect=[0, .08, 1, 1])
    salvar(fig, saida, f'limiar_curvas_{sol}')


def fig_antes_depois(medidas, sol, parte, saida):
    rotulos = [('f1_macro', 'F1-macro\n(todas as classes)'), ('acuracia', 'Acurácia'),
               ('acuracia_balanceada', 'Acurácia\nbalanceada'), ('recall_benigno', 'Recall do\nbenigno'),
               ('recall_ataque', 'Recall de\nataque'), ('precisao_ataque', 'Precisão de\nataque'),
               ('f1_macro_binario', 'F1-macro\nbinário'), ('mcc', 'MCC')]
    regras = list(medidas)
    valores = {r: {n: medidas[n][c] for n in regras} for c, r in rotulos}
    fig, ax = plt.subplots(figsize=(10.5, 4))
    barras_agrupadas(ax, [r for _, r in rotulos], regras, valores, [CINZA, AZUL, LARANJA])
    ax.set_title(f'E3, {sol}, {parte}: regra atual contra as duas regras calibradas na validação', loc='left')
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, -.2))
    fig.tight_layout()
    salvar(fig, saida, f'limiar_antes_depois_{sol}_{parte}')


def fig_f1_por_classe(cms, classes, sol, parte, saida):
    por = {n: {c['classe']: c for c in metricas_matriz(cm.sum(axis=0), classes)['por_classe']}
           for n, cm in cms.items()}
    ordem = sorted(classes, key=lambda c: por['atual'][c]['suporte'])
    ordem = [c for c in ordem if por['atual'][c]['suporte'] > 0]
    y = np.arange(len(ordem))
    fig, ax = plt.subplots(figsize=(8.5, .26*len(ordem) + 1.6))
    for i, (nome, cor) in enumerate(zip(cms, [CINZA, AZUL, LARANJA])):
        ax.barh(y + (1-i)*.27, [por[nome][c]['f1'] for c in ordem], .25, color=cor, label=nome)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c} ({por['atual'][c]['suporte']:,})".replace(',', '.') for c in ordem], fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel('F1 da classe (entre parênteses, o número de registros)')
    ax.set_title(f'E3, {sol}, {parte}: F1 por classe em cada regra de decisão', loc='left')
    ax.grid(axis='x', color=GRADE, lw=.6)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc='lower center')
    fig.tight_layout(rect=[0, .25/fig.get_figheight(), 1, 1])
    salvar(fig, saida, f'limiar_f1_por_classe_{sol}_{parte}')


def fig_resumo_teste(resultado, atributos, saida):
    """Todas as soluções lado a lado no teste: regra atual contra as duas regras calibradas."""
    solucoes = sorted(resultado, key=lambda s: -atributos.get(s, 0))
    regras = list(resultado[solucoes[0]]['teste'])
    grupos = [f'{s}\n({atributos[s]})' if s in atributos else s for s in solucoes]
    paineis = [('recall_benigno', 'Recall do benigno'), ('recall_ataque', 'Recall de ataque'),
               ('precisao_ataque', 'Precisão de ataque'), ('f1_macro', 'F1-macro (todas as classes)')]
    fig, eixos = plt.subplots(1, len(paineis), figsize=(4.1*len(paineis), 4))
    for ax, (chave, titulo) in zip(eixos, paineis):
        valores = {g: {r: resultado[s]['teste'][r][chave] for r in regras} for g, s in zip(grupos, solucoes)}
        barras_agrupadas(ax, grupos, regras, valores, [CINZA, AZUL, LARANJA])
        ax.set_title(titulo, loc='left')
    marcas, nomes = eixos[0].get_legend_handles_labels()
    fig.legend(marcas, nomes, ncol=len(regras), loc='lower center')
    fig.suptitle('E3, teste reservado: a mesma MLP com três regras de decisão, sem treinar de novo '
                 '(entre parênteses, o número de atributos)', x=.01, ha='left', fontsize=10)
    fig.tight_layout(rect=[0, .07, 1, 1])
    salvar(fig, saida, 'limiar_resumo_teste')


def executar(experimento, saida, dados=None, modelos=None, solucoes=None, criterio='f1_macro',
             perda_maxima=.01, parte_minima=.05, guardadas=None, testar=False, lote=65536):
    experimento, saida = Path(experimento), Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    dados = DadosMLP(dados or experimento/'dados')
    modelos = Path(modelos or experimento/'modelos')
    classes = dados.meta['classes']
    escolhas = json.loads((experimento/'escolhas_antes_do_teste.json').read_text())
    if solucoes:
        escolhas = [e for e in escolhas if e['id'] in solucoes]
    if guardadas:
        guardadas = [classes.index(g) for g in guardadas]
    protocolo = dict(criterio=criterio, perda_maxima_de_recall_de_ataque=perda_maxima,
                     parte_minima_dos_falsos_alarmes=parte_minima, limiares_testados=LIMIARES,
                     alfas_testados=ALFAS, classes_guardadas_informadas=guardadas)
    arquivo = saida/'limiares_antes_do_teste.json'
    if arquivo.exists():
        gravado = json.loads(arquivo.read_text())
        if gravado['protocolo'] != protocolo:
            raise ValueError('O protocolo mudou depois da calibração; eu não refaço escolhas nesta pasta.')
    else:
        gravado = dict(protocolo=protocolo, solucoes={})
    carregados = {}
    for e in escolhas:
        chave = ''.join(map(str, e['mascara']))
        indices = np.flatnonzero(e['mascara'])
        carregados[e['id']] = (joblib.load(modelos/chave/'modelo.joblib')['melhor_modelo'], indices)
        if e['id'] in gravado['solucoes']:
            continue
        modelo, indices = carregados[e['id']]
        escolha, curvas = calibrar(modelo, dados, indices, criterio, perda_maxima, parte_minima, guardadas, lote)
        gravado['solucoes'][e['id']] = dict(mascara=chave, atributos=int(len(indices)), **escolha)
        salvar_csv(saida/f"limiar_curvas_{e['id']}.csv", curvas)
        fig_curvas(curvas, e['id'], saida)
        fig_antes_depois(escolha['validacao'], e['id'], 'validação', saida)
        arquivo.write_text(json.dumps(gravado, ensure_ascii=False, indent=2))
        print(f"[limiar] {e['id']}: guardadas {escolha['classes_guardadas']}; regras {escolha['regras']}", flush=True)
    if not testar:
        print(f'Escolhas gravadas em {arquivo}. O teste não foi lido.')
        return gravado
    resultado = {}
    for sol, (modelo, indices) in carregados.items():
        cms = matrizes(modelo, dados, indices, 'teste', gravado['solucoes'][sol]['regras'], lote)
        medidas = medir(cms, classes)
        por_base = {n: {ABREV.get(b, b): resumo_matriz(cm[i], classes)['recall_benigno']
                        for i, b in enumerate(dados.meta['bases'])} for n, cm in cms.items()}
        resultado[sol] = dict(regras=gravado['solucoes'][sol]['regras'],
                              teste={n: {k: medidas[n][k] for k in CHAVES} for n in medidas},
                              recall_do_benigno_por_base=por_base,
                              matrizes={n: cm.sum(axis=0).tolist() for n, cm in cms.items()})
        fig_antes_depois(resultado[sol]['teste'], sol, 'teste', saida)
        fig_f1_por_classe(cms, classes, sol, 'teste', saida)
    fig_resumo_teste(resultado, {s: v['atributos'] for s, v in gravado['solucoes'].items()}, saida)
    (saida/'teste_com_limiar.json').write_text(json.dumps(resultado, ensure_ascii=False, indent=2))
    salvar_csv(saida/'teste_com_limiar.csv',
               [dict(solucao=s, regra=n, **m) for s, r in resultado.items() for n, m in r['teste'].items()])
    return resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = RAIZ/'Resultados'
    parser.add_argument('--experimento', default=str(res/'mlp_conjunto_v1'))
    parser.add_argument('--saida', default=str(res/'diagnosticos/limiar_por_classe'))
    parser.add_argument('--dados', default=None)
    parser.add_argument('--modelos', default=None)
    parser.add_argument('--solucoes', nargs='*', default=None, help='ids, por exemplo Baseline S22')
    parser.add_argument('--criterio', default='f1_macro', choices=CHAVES)
    parser.add_argument('--perda-maxima-recall-ataque', type=float, default=.01)
    parser.add_argument('--parte-minima-falsos-alarmes', type=float, default=.05)
    parser.add_argument('--classes-guardadas', nargs='*', default=None,
                        help='se eu não informar, a regra da parte mínima escolhe na validação')
    parser.add_argument('--testar', action='store_true', help='aplica no teste as escolhas já gravadas')
    parser.add_argument('--lote', type=int, default=65536)
    args = parser.parse_args()
    saida = executar(args.experimento, args.saida, args.dados, args.modelos, args.solucoes, args.criterio,
                     args.perda_maxima_recall_ataque, args.parte_minima_falsos_alarmes, args.classes_guardadas,
                     args.testar, args.lote)
    resumo = {s: v.get('teste', v.get('validacao')) for s, v in (saida.get('solucoes', saida)).items()}
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
