"""Eu meço quanto os rótulos se contradizem entre registros idênticos do E3.

Pergunta: quando o modelo chama tráfego benigno de "infilteration" ou de "scanning", ele
erra por causa dos pesos, ou há registros com exatamente os mesmos atributos e rótulos
diferentes, que nenhum classificador consegue separar?

Eu não treino e não uso nenhum modelo. Eu leio os dados já preparados do E3
(``Resultados/mlp_conjunto_v1/dados``) e uso o identificador de grupo gravado na
preparação: registros com os mesmos 37 atributos têm o mesmo grupo e ficam na mesma
partição. Com ``--mascara`` eu refaço os grupos só com os atributos de uma solução.

Para cada partição eu gravo:
  - quantos grupos têm mais de um rótulo e quantos registros estão neles;
  - para cada classe de ataque, quantos registros benignos são idênticos a registros dela;
  - a acurácia máxima que qualquer função desses atributos alcança (regra da maioria);
  - o que a regra da maioria faria com os pesos balanceados do treino, que é a decisão
    que a perda ponderada favorece em registros idênticos;
  - os maiores grupos, com rótulos e bases de origem.

O teste só é lido com ``--incluir-teste``. Aqui eu olho rótulos, não previsões, e não
escolho nada com base nele; mesmo assim eu deixo a leitura do teste explícita.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from Modulos.dados_mlp import DadosMLP
from diagnostico_metricas import (ABREV, AZUL, GRADE, LARANJA, VERDE, binario, br, f1_por_classe,
                                  indice_benigno, salvar, salvar_csv)


NOMES = {'treino': 'Treino', 'validacao': 'Validação', 'teste': 'Teste'}


def pesos_balanceados(meta):
    """Os mesmos pesos do treino da MLP: n / (número de classes x contagem da classe)."""
    classes = meta['classes']
    cont = np.array([sum(meta['contagens']['treino'][b].get(c, 0) for b in meta['bases']) for c in classes],
                    dtype=float)
    return cont.sum()/(len(classes)*cont)


def grupos_por_mascara(X, indices, lote=1_000_000):
    """Eu refaço o identificador de grupo usando só os atributos escolhidos."""
    partes = []
    for inicio in range(0, len(X), lote):
        bloco = np.array(X[inicio:inicio+lote][:, indices], dtype='float32')
        partes.append(pd.util.hash_pandas_object(pd.DataFrame(bloco), index=False).to_numpy())
    return np.concatenate(partes) if partes else np.zeros(0, dtype='uint64')


def tabela_grupo_classe(grupo, y, n_classes):
    """Matriz esparsa grupos x classes com o número de registros, e o grupo de cada registro."""
    _, inv = np.unique(np.asarray(grupo), return_inverse=True)
    inv = inv.astype(np.int64)
    n_grupos = int(inv.max()) + 1 if len(inv) else 0
    chave, cont = np.unique(inv*n_classes + np.asarray(y, dtype=np.int64), return_counts=True)
    tabela = sparse.csr_matrix((cont, (chave // n_classes, chave % n_classes)),
                               shape=(n_grupos, n_classes), dtype=np.int64)
    return tabela, inv


def matriz_da_regra(tabela, escolha):
    """Matriz de confusão quando todo registro do grupo recebe a classe escolhida para o grupo."""
    coo = tabela.tocoo()
    cm = np.zeros((tabela.shape[1],)*2, dtype=np.int64)
    np.add.at(cm, (coo.col, escolha[coo.row]), coo.data)
    return cm


def analisar(grupo, y, origem, classes, bases, pesos, maiores=10):
    """Eu devolvo o resumo, as linhas por classe, as linhas por base e os maiores grupos."""
    n_classes, b = len(classes), indice_benigno(classes)
    y, origem = np.asarray(y), np.asarray(origem)
    tabela, inv = tabela_grupo_classe(grupo, y, n_classes)
    tamanho = np.asarray(tabela.sum(axis=1)).ravel()
    rotulos = tabela.getnnz(axis=1)
    misto = rotulos > 1
    benignos = tabela[:, [b]].toarray().ravel()
    ataques = tamanho - benignos
    disputado = (benignos > 0) & (ataques > 0)
    por_classe_total = np.asarray(tabela.sum(axis=0)).ravel()

    maioria = np.asarray(tabela.argmax(axis=1)).ravel()
    ponderada = np.asarray(tabela.multiply(pesos[None, :]).tocsr().argmax(axis=1)).ravel()
    cm_maioria, cm_pesos = matriz_da_regra(tabela, maioria), matriz_da_regra(tabela, ponderada)

    n = int(tamanho.sum())
    resumo = dict(
        registros=n, grupos=int(len(tamanho)), grupos_com_mais_de_um_registro=int((tamanho > 1).sum()),
        grupos_com_mais_de_um_rotulo=int(misto.sum()), registros_em_grupos_com_mais_de_um_rotulo=int(tamanho[misto].sum()),
        benignos=int(benignos.sum()), benignos_identicos_a_algum_ataque=int(benignos[disputado].sum()),
        ataques=int(ataques.sum()), ataques_identicos_a_benigno=int(ataques[disputado].sum()),
        acuracia_maxima=float(cm_maioria.trace()/n) if n else 0.,
        regra_da_maioria=dict(f1_macro=float(f1_por_classe(cm_maioria).mean()), **binario(cm_maioria, b)),
        regra_da_maioria_com_pesos=dict(f1_macro=float(f1_por_classe(cm_pesos).mean()),
                                        acuracia=float(cm_pesos.trace()/n) if n else 0., **binario(cm_pesos, b)))

    linhas_classe, linhas_base = [], []
    desvio_pesos = cm_pesos[b]
    for c, nome in enumerate(classes):
        coluna = tabela[:, [c]].toarray().ravel()
        com_benigno = (coluna > 0) & (benignos > 0) if c != b else disputado
        em_misto = int(coluna[misto].sum())
        linhas_classe.append(dict(
            classe=nome, registros=int(por_classe_total[c]), registros_em_grupos_com_mais_de_um_rotulo=em_misto,
            parte_em_grupos_mistos=em_misto/por_classe_total[c] if por_classe_total[c] else 0.,
            grupos_em_comum_com_benigno=int(com_benigno.sum()),
            registros_da_classe_identicos_a_benigno=int(coluna[com_benigno].sum()) if c != b else 0,
            benignos_identicos_a_esta_classe=int(benignos[com_benigno].sum()),
            benignos_que_a_regra_com_pesos_entrega_a_esta_classe=int(desvio_pesos[c]) if c != b else 0,
            recall_regra_maioria=cm_maioria[c, c]/por_classe_total[c] if por_classe_total[c] else 0.,
            recall_regra_com_pesos=cm_pesos[c, c]/por_classe_total[c] if por_classe_total[c] else 0.))
        if c != b and com_benigno.any():
            marcado = com_benigno[inv] & (y == b)
            por_base = np.bincount(origem[marcado], minlength=len(bases))
            total_base = np.bincount(origem[y == b], minlength=len(bases))
            for i, base in enumerate(bases):
                if por_base[i]:
                    linhas_base.append(dict(base=ABREV.get(base, base), classe=nome,
                                            benignos_identicos_a_esta_classe=int(por_base[i]),
                                            benignos_da_base=int(total_base[i]),
                                            parte_do_benigno_da_base=por_base[i]/total_base[i]))

    linhas_maiores = []
    for g in np.argsort(-tamanho)[:maiores]:
        linha = tabela.getrow(g).toarray().ravel()
        do_grupo = inv == g
        por_base = np.bincount(origem[do_grupo], minlength=len(bases))
        linhas_maiores.append(dict(
            registros=int(tamanho[g]), parte_da_particao=tamanho[g]/n,
            rotulos='; '.join(f'{classes[c]}={int(linha[c])}' for c in np.argsort(-linha) if linha[c]),
            bases='; '.join(f'{ABREV.get(bases[i], bases[i])}={int(v)}' for i, v in enumerate(por_base) if v),
            classe_pela_maioria=classes[maioria[g]], classe_pela_maioria_com_pesos=classes[ponderada[g]]))
    return resumo, linhas_classe, linhas_base, linhas_maiores


def fig_conflitos(por_parte, saida, n=8):
    fig, eixos = plt.subplots(1, len(por_parte), figsize=(5*len(por_parte), 3.8), squeeze=False)
    for ax, (parte, (resumo, linhas, _, _)) in zip(eixos[0], por_parte.items()):
        total = resumo['benignos'] or 1
        top = sorted((l for l in linhas if l['classe'] != 'benign'),
                     key=lambda l: -l['benignos_identicos_a_esta_classe'])[:n][::-1]
        y = np.arange(len(top))
        ax.barh(y+.2, [l['benignos_identicos_a_esta_classe']/total for l in top], .38, color=AZUL,
                label='Benignos idênticos a registros da classe')
        ax.barh(y-.2, [l['benignos_que_a_regra_com_pesos_entrega_a_esta_classe']/total for l in top], .38,
                color=LARANJA, label='Benignos que a regra com pesos entrega à classe')
        ax.set_yticks(y)
        ax.set_yticklabels([l['classe'] for l in top], fontsize=8)
        ax.set_xlabel('Parte do tráfego benigno da partição')
        ax.set_title(f"{NOMES.get(parte, parte)}: {br(100*resumo['benignos_identicos_a_algum_ataque']/total, 1)} % "
                     'do benigno é idêntico a algum ataque', loc='left', fontsize=9)
        ax.grid(axis='x', color=GRADE, lw=.6)
        ax.set_axisbelow(True)
    marcas, nomes = eixos[0][0].get_legend_handles_labels()
    fig.legend(marcas, nomes, loc='lower center', ncol=2)
    fig.suptitle('E3: registros benignos com os mesmos atributos de registros de ataque',
                 x=.01, ha='left', fontsize=10)
    fig.tight_layout(rect=[0, .08, 1, 1])
    salvar(fig, saida, 'conflitos_benigno_por_classe')


def fig_limites(por_parte, saida):
    chaves = [('recall_benigno', 'Recall do benigno'), ('recall_ataque', 'Recall de ataque'),
              ('f1_macro', 'F1-macro')]
    fig, ax = plt.subplots(figsize=(2.6 + 2.4*len(por_parte), 3.6))
    x = np.arange(len(chaves))
    largura = .8/(2*len(por_parte))
    cores = [AZUL, LARANJA, VERDE]
    for i, (parte, (resumo, _, _, _)) in enumerate(por_parte.items()):
        for j, (regra, hachura) in enumerate([('regra_da_maioria', None), ('regra_da_maioria_com_pesos', '//')]):
            pos = x + (2*i + j - len(por_parte) + .5)*largura
            valores = [resumo[regra][c] for c, _ in chaves]
            ax.bar(pos, valores, largura*.92, color=cores[i % 3], hatch=hachura, edgecolor='white',
                   label=f"{NOMES.get(parte, parte)}, {'com pesos' if hachura else 'sem pesos'}")
            for p, v in zip(pos, valores):
                ax.text(p, v + .012, br(v), ha='center', va='bottom', fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([r for _, r in chaves])
    ax.set_ylim(0, 1.2)
    ax.grid(axis='y', color=GRADE, lw=.6)
    ax.set_axisbelow(True)
    ax.set_title('E3: o que a regra da maioria por grupo de registros idênticos alcança', loc='left')
    ax.legend(ncol=len(por_parte), loc='upper center', bbox_to_anchor=(.5, -.12), fontsize=8)
    fig.tight_layout()
    salvar(fig, saida, 'conflitos_regra_da_maioria')


def gerar(dados, saida, partes, mascara=None, maiores=10):
    dados, saida = DadosMLP(dados), Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    classes, bases = dados.meta['classes'], dados.meta['bases']
    pesos = pesos_balanceados(dados.meta)
    indices = None
    if mascara:
        if len(mascara) != dados.d or set(mascara) - set('01'):
            raise ValueError(f'A máscara precisa ter {dados.d} caracteres 0 ou 1.')
        indices = np.flatnonzero(np.array(list(mascara)) == '1')
    por_parte = {}
    for parte in partes:
        ar = dados.abrir(parte)
        grupo = ar['grupo'] if indices is None else grupos_por_mascara(ar['X'], indices)
        por_parte[parte] = analisar(grupo, ar['y'], ar['origem'], classes, bases, pesos, maiores)
        print(f"[conflitos] {parte}: {por_parte[parte][0]['grupos_com_mais_de_um_rotulo']} grupos com mais de "
              'um rótulo', flush=True)
    for nome, pos in [('conflitos_por_classe', 1), ('conflitos_benigno_por_base', 2), ('maiores_grupos', 3)]:
        salvar_csv(saida/f'{nome}.csv', [dict(particao=p, **l) for p, r in por_parte.items() for l in r[pos]])
    resumo = dict(atributos_usados=dados.d if indices is None else int(len(indices)), mascara=mascara,
                  aviso=('A regra da maioria conhece os rótulos da própria partição. A acurácia dela é o limite '
                         'superior para qualquer função destes atributos; o F1-macro dela é referência, não limite. '
                         'Só registros exatamente idênticos entram; registros quase iguais ficam de fora.'),
                  particoes={p: r[0] for p, r in por_parte.items()})
    (saida/'conflitos_resumo.json').write_text(json.dumps(resumo, ensure_ascii=False, indent=2))
    fig_conflitos(por_parte, saida)
    fig_limites(por_parte, saida)
    return resumo


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = RAIZ/'Resultados'
    parser.add_argument('--dados', default=str(res/'mlp_conjunto_v1/dados'))
    parser.add_argument('--saida', default=str(res/'diagnosticos/conflitos_rotulos'))
    parser.add_argument('--mascara', default=None, help='37 caracteres 0/1; refaz os grupos só com esses atributos')
    parser.add_argument('--incluir-teste', action='store_true', help='lê também os rótulos do teste')
    parser.add_argument('--maiores', type=int, default=10, help='quantos dos maiores grupos eu listo')
    args = parser.parse_args()
    partes = ['treino', 'validacao'] + (['teste'] if args.incluir_teste else [])
    resumo = gerar(args.dados, args.saida, partes, args.mascara, args.maiores)
    print(json.dumps(resumo['particoes'], ensure_ascii=False, indent=2))
    print(f'Saídas em {args.saida}')


if __name__ == '__main__':
    main()
