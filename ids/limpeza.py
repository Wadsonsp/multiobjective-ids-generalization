"""Limpeza de um dataset: retirar cópias repetidas e rótulos em conflito.

As funções trabalham só com três vetores, um valor por registro:
  assinatura   número igual para registros com os mesmos atributos (ids.dados.assinaturas)
  ataque       True quando o registro é de ataque
  tipo         código numérico do tipo de ataque (ou do benigno)
Assim a decisão de quais registros ficam é tomada sem carregar os atributos na memória.
"""
import numpy as np


def planejar(assinatura, ataque, tipo, posto_do_tipo):
    """Decide quais registros ficam depois da limpeza.

    Passo a passo:
      1. cópias: registros com a mesma assinatura e o mesmo rótulo binário viram um só;
      2. conflitos: assinaturas que aparecem como benigno e como ataque saem por inteiro;
      3. de cada grupo que fica, guardo o primeiro registro, o número de cópias que ele
         representa e o tipo de ataque mais frequente do grupo (no empate, o primeiro em
         ordem alfabética, dado por `posto_do_tipo`).

    Devolve um dicionário com:
      manter      posições dos registros que ficam, em ordem crescente
      copias      quantos registros originais cada um representa
      tipo        código do tipo de cada um
      contagens   números para o resumo do passo
    """
    n = len(assinatura)
    distintos, primeiro, quantos = np.unique(assinatura, return_index=True, return_counts=True)
    so_benigno = np.unique(assinatura[~ataque])
    so_ataque = np.unique(assinatura[ataque])
    conflito = np.intersect1d(so_benigno, so_ataque, assume_unique=True)

    # Tipo mais frequente de cada grupo. Ordeno por (assinatura, tipo) e conto cada par.
    ordem = np.lexsort((tipo, assinatura))
    a_ord, t_ord = assinatura[ordem], tipo[ordem]
    novo_par = np.ones(n, dtype=bool)
    novo_par[1:] = (a_ord[1:] != a_ord[:-1]) | (t_ord[1:] != t_ord[:-1])
    inicio = np.flatnonzero(novo_par)
    a_par, t_par = a_ord[inicio], t_ord[inicio]
    n_par = np.diff(np.append(inicio, n))
    # Em cada assinatura, o par com mais registros vem primeiro; no empate, o menor posto.
    melhor = np.lexsort((posto_do_tipo[t_par], -n_par, a_par))
    a_melhor = a_par[melhor]
    primeiro_do_grupo = np.ones(len(melhor), dtype=bool)
    primeiro_do_grupo[1:] = a_melhor[1:] != a_melhor[:-1]
    tipo_do_grupo = t_par[melhor][primeiro_do_grupo]   # alinhado com `distintos`

    fica = ~np.isin(distintos, conflito, assume_unique=True)
    ordem_original = np.argsort(primeiro[fica], kind='stable')
    manter = primeiro[fica][ordem_original]
    em_conflito = np.isin(assinatura, conflito)
    contagens = {
        'registros_antes': int(n),
        'benignos_antes': int((~ataque).sum()),
        'ataques_antes': int(ataque.sum()),
        # Depois de retirar as cópias, cada assinatura conta uma vez por rótulo binário.
        'benignos_sem_copias': int(len(so_benigno)),
        'ataques_sem_copias': int(len(so_ataque)),
        'grupos_em_conflito': int(len(conflito)),
        'registros_originais_em_conflito': int(em_conflito.sum()),
        'maior_grupo_de_copias': int(quantos.max()) if n else 0,
    }
    return {'manter': manter, 'copias': quantos[fica][ordem_original],
            'tipo': tipo_do_grupo[fica][ordem_original], 'contagens': contagens}
