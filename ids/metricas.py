"""Métricas de classificação binária, com o ataque como a classe positiva.

Todas saem da matriz de confusão:

    VP: ataques classificados como ataque        FN: ataques que passaram como benigno
    VN: benignos classificados como benigno      FP: benignos que viraram alarme falso

    recall de ataque     = VP / (VP + FN)   de cada 100 ataques, quantos foram detectados
    recall de benigno    = VN / (VN + FP)   de cada 100 benignos, quantos passaram sem alarme
    precisão             = VP / (VP + FP)   de cada 100 alarmes, quantos eram ataque
    F1 de uma classe     = média harmônica entre a precisão e o recall daquela classe
    F1-macro             = média entre o F1 do ataque e o F1 do benigno
    acurácia balanceada  = média entre o recall de ataque e o recall de benigno
    MCC                  = correlação entre o previsto e o verdadeiro, de -1 a 1
    acurácia             = (VP + VN) / total

A acurácia depende da proporção entre as classes: com 94 % de benigno, responder sempre
"benigno" já dá 0,94. A acurácia balanceada não muda com a proporção; o F1-macro muda.
Qual delas é o erro do projeto ainda não foi decidido com os orientadores.

Quando uma divisão não tem denominador (por exemplo, precisão sem nenhum alarme), a métrica
vale 0.
"""
import numpy as np


def _razao(numerador, denominador):
    return float(numerador) / float(denominador) if denominador else 0.0


def matriz(verdadeiro, previsto):
    """Conta VP, FN, VN e FP. `verdadeiro` e `previsto` valem True (ataque) ou False."""
    verdadeiro = np.asarray(verdadeiro, dtype=bool)
    previsto = np.asarray(previsto, dtype=bool)
    return {'vp': int((verdadeiro & previsto).sum()), 'fn': int((verdadeiro & ~previsto).sum()),
            'vn': int((~verdadeiro & ~previsto).sum()), 'fp': int((~verdadeiro & previsto).sum())}


def da_matriz(vp, fn, vn, fp):
    """Calcula todas as métricas a partir das quatro contagens."""
    recall_ataque = _razao(vp, vp + fn)
    recall_benigno = _razao(vn, vn + fp)
    precisao = _razao(vp, vp + fp)
    precisao_do_benigno = _razao(vn, vn + fn)
    f1_ataque = _razao(2 * precisao * recall_ataque, precisao + recall_ataque)
    f1_benigno = _razao(2 * precisao_do_benigno * recall_benigno,
                        precisao_do_benigno + recall_benigno)
    raiz = np.sqrt(float(vp + fp) * float(vp + fn) * float(vn + fp) * float(vn + fn))
    return {
        'recall_ataque': recall_ataque,
        'recall_benigno': recall_benigno,
        'precisao': precisao,
        'f1_ataque': f1_ataque,
        'f1_benigno': f1_benigno,
        'f1_macro': (f1_ataque + f1_benigno) / 2,
        'acuracia_balanceada': (recall_ataque + recall_benigno) / 2,
        'mcc': _razao(float(vp) * float(vn) - float(fp) * float(fn), raiz),
        'acuracia': _razao(vp + vn, vp + fn + vn + fp),
    }


def calcular(verdadeiro, previsto):
    """Matriz de confusão e métricas, em um dicionário só."""
    contagens = matriz(verdadeiro, previsto)
    return {'registros': sum(contagens.values()), **contagens, **da_matriz(**contagens)}


def sem_modelo(verdadeiro, resposta):
    """Referência sem modelo: responder sempre a mesma coisa.

    `resposta` é 'sempre_benigno' ou 'sempre_ataque'. É uma referência, não um piso para toda
    métrica: no F1-macro, um chute ao acaso pode ficar acima da melhor resposta fixa (veja
    `esperado_do_chute`).
    """
    verdadeiro = np.asarray(verdadeiro, dtype=bool)
    previsto = np.full(len(verdadeiro), resposta == 'sempre_ataque')
    return calcular(verdadeiro, previsto)


def esperado_do_chute(parte_de_ataque, chance_de_dizer_ataque):
    """O que se espera de quem chuta "ataque" ao acaso, com uma chance fixa, sem olhar atributo.

    `parte_de_ataque` é a proporção de ataques do dataset. Com muitos registros, as contagens
    ficam muito perto do valor esperado, e as métricas são calculadas sobre esse valor.
    Dois chutes de interesse: chance de 0,5 (cara ou coroa) e chance igual à proporção de
    ataques (quem conhece a proporção do dataset). Em qualquer chute, a acurácia balanceada
    esperada é 0,500 e o MCC esperado é 0.
    """
    a, q = float(parte_de_ataque), float(chance_de_dizer_ataque)
    return da_matriz(vp=a * q, fn=a * (1 - q), vn=(1 - a) * (1 - q), fp=(1 - a) * q)


def recall_por_tipo(tipo, verdadeiro, previsto):
    """Para cada tipo de ataque: quantos registros há e quantos foram detectados."""
    tipo = np.asarray(tipo, dtype=object)
    verdadeiro = np.asarray(verdadeiro, dtype=bool)
    previsto = np.asarray(previsto, dtype=bool)
    linhas = {}
    for nome in sorted(set(tipo[verdadeiro].tolist())):
        do_tipo = verdadeiro & (tipo == nome)
        registros, detectados = int(do_tipo.sum()), int((do_tipo & previsto).sum())
        linhas[nome] = {'registros': registros, 'detectados': detectados,
                        'recall': _razao(detectados, registros)}
    return linhas
