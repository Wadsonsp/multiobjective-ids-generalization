"""Passo 6, complemento: todas as seleções de 1 e de 2 atributos, medidas como na busca.

O teste de integração roda os Passos 2 a 5 e uma busca pequena em datasets de brinquedo, e
depois o complemento. O que ele confere é refeito por outro caminho: o erro de cada seleção,
com o pandas e o scikit-learn direto dos arquivos; a fronteira e a escolha, com contas daqui.
"""
import importlib.util
import json
import re
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ids import cenarios, selecao
from ids.arquivos import ler_json, salvar_csv, salvar_json
from test_p06_nsga2 import (ATRIBUTOS, _csv, _dados, _erro_por_outro_caminho,  # noqa: F401
                            preparado, rodar)

RAIZ = Path(__file__).resolve().parents[1]
PASSO = RAIZ / 'passos' / 'p06_nsga2_1a_passada'
RESULTADOS = PASSO / 'resultados' / 'arvore'


@pytest.fixture(scope='module')
def pequenas():
    spec = importlib.util.spec_from_file_location('p06_pequenas', PASSO / 'pequenas.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_selecoes_pequenas_sao_todas_e_cada_uma_uma_vez(pequenas):
    mascaras = [''.join('1' if m else '0' for m in mascara)
                for mascara in pequenas.selecoes_pequenas(5, 2)]
    assert len(mascaras) == len(set(mascaras)) == comb(5, 1) + comb(5, 2) == 15
    assert mascaras[:5] == ['10000', '01000', '00100', '00010', '00001']
    assert all(m.count('1') in (1, 2) and len(m) == 5 for m in mascaras)
    assert len(list(pequenas.selecoes_pequenas(37, 2))) == 703


def test_erro_que_muda_a_quantidade(pequenas):
    # Distância 0,5 com 10 atributos: com 3 atributos (0,3), o erro teria de ficar abaixo de 0,4.
    assert pequenas.erro_que_muda_a_quantidade(3, .5, 10) == pytest.approx(.4)
    assert pequenas.erro_que_muda_a_quantidade(5, .5, 10) is None
    assert pequenas.erro_que_muda_a_quantidade(6, .5, 10) is None


def test_no_empate_de_distancia_a_escolhida_fica(pequenas):
    # Com 10 atributos: erro 0,3 com 4 atributos e erro 0,4 com 3 estão à mesma distância (0,5).
    distancia = selecao.distancia_ao_ideal(.3, 4, 10)
    assert selecao.distancia_ao_ideal(.4, 3, 10) == distancia
    # A regra fica com a de menor erro, que é a de 4 atributos: a de 3 não toma o lugar.
    assert not pequenas.mais_perto_do_ideal(.4, 3, distancia, 10)
    assert selecao.escolher([{'erro': .3, 'atributos': 4, 'ordem': 1},
                             {'erro': .4, 'atributos': 3, 'ordem': 2}], 10)['atributos'] == 4
    # Um pouco abaixo, toma; um pouco acima, não.
    assert pequenas.mais_perto_do_ideal(.399, 3, distancia, 10)
    assert not pequenas.mais_perto_do_ideal(.401, 3, distancia, 10)


def test_mesma_medida_ignora_o_tempo_e_a_ordem(pequenas):
    uma = {'erro': .1, 'vp_A': 3, 'folhas': 7, 'segundos_de_treino': 1.0,
           'inferencia_mediana_us': .2, 'ordem': 4}
    assert pequenas.mesma_medida(uma, {**uma, 'segundos_de_treino': 9.0, 'ordem': 1,
                                       'inferencia_mediana_us': .9})
    assert not pequenas.mesma_medida(uma, {**uma, 'vp_A': 4})
    assert not pequenas.mesma_medida(uma, {**uma, 'erro': .1000001})
    assert pequenas.colunas_diferentes(uma, {**uma, 'vp_A': 4, 'folhas': 8}) == ['vp_A', 'folhas']
    # Sem o erro ou sem a matriz de confusão dos dois lados, não há o que comparar: não passa.
    assert not pequenas.mesma_medida({'erro': .1}, {'erro': .1})
    assert not pequenas.mesma_medida({'vp_A': 3}, {'vp_A': 3})


def test_o_complemento_mede_como_a_busca_e_aplica_a_mesma_regra(preparado, pequenas,
                                                               monkeypatch):
    # Uma geração só: a busca avalia poucas seleções pequenas, e o complemento tem novas.
    rodar(preparado, geracoes=1)
    pasta = preparado['pasta']
    resultados = pasta / 'p06' / 'resultados' / 'arvore'
    antes = {arquivo.name: arquivo.read_bytes() for arquivo in resultados.glob('p06_*')}
    lidos = []
    ler_de_verdade = cenarios.pq.read_table
    monkeypatch.setattr(cenarios.pq, 'read_table',
                        lambda caminho, **k: lidos.append(str(caminho)) or ler_de_verdade(
                            caminho, **k))
    resumo, medidas, fronteira, verificacoes, falhas = pequenas.executar(
        preparado['config'], pasta / 'p06')

    # O teste não é lido, as verificações passam e os arquivos da busca não foram tocados.
    assert lidos and not any('teste' in caminho for caminho in lidos)
    assert falhas == [] and all(v['situacao'] == 'ok' for v in verificacoes), verificacoes
    assert all((resultados / nome).read_bytes() == conteudo for nome, conteudo in antes.items())
    assert ler_json(resultados / 'p06_pequenas_resumo.json') == resumo
    assert ler_json(resultados / 'p06_pequenas_verificacoes.json') == verificacoes

    # Todas as seleções de 1 e de 2 atributos, cada uma uma vez.
    n = len(ATRIBUTOS)
    esperadas = {''.join('1' if j in marcados else '0' for j in range(n))
                 for k in (1, 2) for marcados in combinations(range(n), k)}
    tabela = _csv(resultados / 'p06_pequenas.csv')
    assert set(tabela['mascara']) == esperadas and len(tabela) == len(esperadas) == 10
    assert resumo['selecoes_medidas'] == 10

    # O erro de cada uma, refeito com o scikit-learn direto dos arquivos.
    treino, validacoes = _dados(pasta)
    for _, linha in tabela.iterrows():
        colunas = [a for a, marca in zip(ATRIBUTOS, linha['mascara']) if marca == '1']
        assert linha['selecao'] == ' '.join(colunas)
        assert linha['erro'] == pytest.approx(
            _erro_por_outro_caminho(treino, validacoes, colunas), abs=1e-12)

    # O que a busca já tinha avaliado está marcado, e a medida nova é igual à da busca.
    da_busca = _csv(resultados / 'p06_avaliacoes.csv').set_index('mascara')
    for _, linha in tabela.iterrows():
        assert linha['ja_avaliada_na_busca'] == (linha['mascara'] in da_busca.index)
        if linha['ja_avaliada_na_busca']:
            assert linha['erro'] == da_busca.at[linha['mascara'], 'erro']
    assert resumo['ja_avaliadas_na_busca'] == int(tabela['ja_avaliada_na_busca'].sum())
    assert resumo['novas'] == 10 - resumo['ja_avaliadas_na_busca']
    assert 0 < resumo['novas'] < 10      # o teste só vale com seleções novas e repetidas

    # A fronteira e a escolha, refeitas aqui com a busca e o complemento juntos.
    novas = tabela[~tabela['ja_avaliada_na_busca']]
    pontos = ([(e, k, m, o) for e, k, m, o in zip(da_busca['erro'], da_busca['atributos'],
                                                   da_busca.index, da_busca['ordem'])]
              + [(e, k, m, len(da_busca) + i) for i, (e, k, m) in enumerate(
                  zip(novas['erro'], novas['atributos'], novas['mascara']), start=1)])
    nao_dominadas = {m for e, k, m, _ in pontos
                     if not any(e2 <= e and k2 <= k and (e2 < e or k2 < k)
                                for e2, k2, *_ in pontos)}
    gravada = _csv(resultados / 'p06_pequenas_fronteira.csv')
    assert set(gravada['mascara']) == nao_dominadas == {l['mascara'] for l in fronteira}
    # As novas entram depois das da busca, na ordem em que foram enumeradas.
    ordem_esperada = {m: o for *_, m, o in pontos}
    assert gravada['ordem'].tolist() == [ordem_esperada[m] for m in gravada['mascara']]
    novas_na_fronteira = gravada[gravada['origem'] == 'complemento']
    assert len(novas_na_fronteira) > 0 and (novas_na_fronteira['ordem'] > len(da_busca)).all()
    assert not novas_na_fronteira['estava_na_fronteira_da_busca'].any()
    # Um modelo para cada seleção medida, inclusive as repetidas, e três (um por dataset
    # deixado de fora) para cada solução nova da fronteira.
    assert resumo['modelos_treinados_nesta_execucao'] == 10 + 3 * len(novas_na_fronteira)
    melhor = min((p for p in pontos if p[2] in nao_dominadas),
                 key=lambda p: (np.hypot(p[0], p[1] / n), p[0], p[3]))
    escolhida = gravada[gravada['escolhida']]
    assert len(escolhida) == 1 and escolhida['mascara'].iloc[0] == melhor[2]
    assert resumo['escolhida_com_o_complemento']['mascara'] == melhor[2]
    antes_do_complemento = ler_json(resultados / 'p06_resumo.json')['escolhida']
    assert resumo['escolhida_na_busca']['mascara'] == antes_do_complemento['mascara']
    assert resumo['a_quantidade_escolhida_mudou'] == (
        melhor[1] != antes_do_complemento['atributos'])
    assert resumo['a_selecao_escolhida_mudou'] == (melhor[2] != antes_do_complemento['mascara'])

    # Toda solução da fronteira tem o relatório de generalização, e o das novas é refeito aqui.
    for _, linha in gravada.iterrows():
        colunas = [a for a, marca in zip(ATRIBUTOS, linha['mascara']) if marca == '1']
        assert linha['erro_nao_conhecido'] == pytest.approx(
            _erro_por_outro_caminho(treino, validacoes, colunas, nao_conhecido=True), abs=1e-12)
        assert linha['origem'] == ('busca' if linha['mascara'] in da_busca.index
                                   else 'complemento')

    # Os números por quantidade. O limite só existe para quantidades menores que a da
    # escolhida na busca, e a contagem usa a distância, que é a conta da regra.
    distancia = antes_do_complemento['distancia_ao_ideal']
    for k in (1, 2):
        d = resumo['por_quantidade'][str(k)]
        com_k = tabela[tabela['atributos'] == k]
        assert d['selecoes_possiveis'] == d['selecoes_medidas'] == comb(n, k) == len(com_k)
        assert d['menor_erro'] == com_k['erro'].min()
        limite = d['erro_abaixo_do_qual_a_quantidade_mudaria']
        mais_perto = d['selecoes_mais_perto_do_ideal_que_a_escolhida_na_busca']
        if k < antes_do_complemento['atributos']:
            assert limite == pytest.approx((distancia ** 2 - (k / n) ** 2) ** .5)
            assert mais_perto == int((np.hypot(com_k['erro'], k / n) < distancia).sum())
        else:
            assert limite is None and mais_perto is None


def _so_com_tres_ou_mais(preparado):
    """Reescreve a busca gravada como se ela só tivesse avaliado seleções de 3 e 4 atributos."""
    resultados = preparado['pasta'] / 'p06' / 'resultados' / 'arvore'
    treino, validacoes = _dados(preparado['pasta'])
    avaliacoes = _csv(resultados / 'p06_avaliacoes.csv')
    grandes = avaliacoes[avaliacoes['atributos'] >= 3].copy()
    grandes['ordem'] = range(1, len(grandes) + 1)
    linhas = [{c: v.item() if hasattr(v, 'item') else v for c, v in linha.items()}
              for linha in grandes.to_dict('records')]
    n = len(ATRIBUTOS)
    fronteira = [dict(l) for l in linhas   # cópias: as linhas das avaliações não mudam
                 if not any(o['erro'] <= l['erro'] and o['atributos'] <= l['atributos']
                            and (o['erro'] < l['erro'] or o['atributos'] < l['atributos'])
                            for o in linhas)]
    escolhida = min(fronteira, key=lambda l: (np.hypot(l['erro'], l['atributos'] / n),
                                              l['erro'], l['ordem']))
    for l in fronteira:
        colunas = [a for a, marca in zip(ATRIBUTOS, l['mascara']) if marca == '1']
        l['distancia_ao_ideal'] = float(np.hypot(l['erro'], l['atributos'] / n))
        l['escolhida'] = l['mascara'] == escolhida['mascara']
        l['erro_nao_conhecido'] = _erro_por_outro_caminho(treino, validacoes, colunas,
                                                          nao_conhecido=True)
    salvar_csv(resultados / 'p06_avaliacoes.csv', linhas)
    salvar_csv(resultados / 'p06_fronteira.csv', fronteira)
    resumo = ler_json(resultados / 'p06_resumo.json')
    resumo['escolhida'] = {c: escolhida[c] for c in ('atributos', 'erro', 'distancia_ao_ideal',
                                                     'selecao', 'mascara')}
    salvar_json(resultados / 'p06_resumo.json', resumo)
    return escolhida, linhas


def test_quando_uma_selecao_pequena_fica_mais_perto_a_quantidade_muda(preparado, pequenas):
    rodar(preparado)
    antes, da_busca = _so_com_tres_ou_mais(preparado)
    assert antes['atributos'] >= 3 and all(l['atributos'] >= 3 for l in da_busca)
    resumo, medidas, fronteira, verificacoes, falhas = pequenas.executar(
        preparado['config'], preparado['pasta'] / 'p06')
    assert falhas == [] and all(v['situacao'] == 'ok' for v in verificacoes), verificacoes
    assert resumo['ja_avaliadas_na_busca'] == 0 and resumo['novas'] == 10

    # A conta feita aqui: a mais próxima do ponto ideal entre as da busca e as 10 novas.
    n = len(ATRIBUTOS)
    novas = [{**m, 'ordem': len(da_busca) + i} for i, m in enumerate(medidas, start=1)]
    melhor = min(da_busca + novas, key=lambda l: (np.hypot(l['erro'], l['atributos'] / n),
                                                  l['erro'], l['ordem']))
    assert melhor['atributos'] < 3, 'os dados de brinquedo deixaram de servir para este teste'
    depois = resumo['escolhida_com_o_complemento']
    assert depois['mascara'] == melhor['mascara'] and depois['origem'] == 'complemento'
    assert depois['atributos'] == melhor['atributos']
    assert resumo['a_quantidade_escolhida_mudou'] and resumo['a_selecao_escolhida_mudou']
    assert resumo['escolhida_na_busca']['mascara'] == antes['mascara']
    # A contagem por quantidade diz o mesmo: há seleção pequena mais perto do ponto ideal.
    mais_perto = {k: sum(np.hypot(m['erro'], k / n) < antes['distancia_ao_ideal']
                         for m in medidas if m['atributos'] == k) for k in (1, 2)}
    assert sum(mais_perto.values()) > 0
    for k in (1, 2):
        d = resumo['por_quantidade'][str(k)]
        assert d['selecoes_mais_perto_do_ideal_que_a_escolhida_na_busca'] == mais_perto[k]
        assert d['ja_avaliadas_na_busca'] == 0 and d['menor_erro_na_busca'] is None
    assert any('muda se, e só se' in v['verificacao'] and v['situacao'] == 'ok'
               for v in verificacoes)
    # A solução nova escolhida tem o relatório de generalização, medido agora.
    da_escolhida = next(l for l in fronteira if l['escolhida'])
    assert 'erro_nao_conhecido' in da_escolhida and depois['erro_nao_conhecido'] == (
        da_escolhida['erro_nao_conhecido'])


def test_o_complemento_para_se_a_busca_gravada_for_de_outra_configuracao(preparado, pequenas):
    rodar(preparado)
    arquivo = preparado['pasta'] / 'p06' / 'resultados' / 'arvore' / 'p06_resumo.json'
    resumo = ler_json(arquivo)
    resumo['seed'] = resumo['seed'] + 1
    arquivo.write_text(json.dumps(resumo), encoding='utf-8')
    with pytest.raises(SystemExit, match='não são os da busca'):
        pequenas.executar(preparado['config'], preparado['pasta'] / 'p06')


# ---------------------------------------------------------------------------------------
# A nota do complemento: os números do que a busca já tinha visto saem dos arquivos da busca
# ---------------------------------------------------------------------------------------
def test_os_numeros_da_nota_do_complemento_saem_dos_arquivos_da_busca(pequenas):
    texto = re.sub(r'\s+', ' ', (PASSO / 'COMPLEMENTO.md').read_text(encoding='utf-8'))
    resumo = json.loads((RESULTADOS / 'p06_resumo.json').read_text(encoding='utf-8'))
    avaliacoes = pd.read_csv(RESULTADOS / 'p06_avaliacoes.csv', dtype={'mascara': str},
                             float_precision='round_trip')
    n, escolhida = resumo['atributos'], resumo['escolhida']

    def br(valor):
        return f'{valor:.3f}'.replace('.', ',')

    assert f"| 1 | {comb(n, 1)} |" in texto and f"| 2 | {comb(n, 2)} |" in texto
    for k in (1, 2):
        com_k = avaliacoes[avaliacoes['atributos'] == k]
        limite = pequenas.erro_que_muda_a_quantidade(k, escolhida['distancia_ao_ideal'], n)
        assert (f"| {k} | {comb(n, k)} | {len(com_k)} | {br(com_k['erro'].min())} | "
                f"{br(limite)} |") in texto
        assert com_k['erro'].min() > limite
    assert f"{comb(n, 1) + comb(n, 2)} seleções" in texto
    pequenas_na_busca = int((avaliacoes['atributos'] <= 2).sum())
    assert f"inclusive as {pequenas_na_busca} que a busca já tinha avaliado" in texto
    assert f"com as {len(avaliacoes):,} da busca".replace(',', '.') in texto
    assert (f"A busca viu só {int((avaliacoes['atributos'] == 2).sum())} das {comb(n, 2)} "
            'seleções de 2 atributos').lower() in texto.lower().replace('mas a busca', 'a busca')
    assert (f"escolheu {escolhida['atributos']} atributos, com erro de {br(escolhida['erro'])} "
            f"e distância de {br(escolhida['distancia_ao_ideal'])} ao ponto ideal") in texto

    # Os mesmos números, onde a nota os repete em frases.
    menor = {k: avaliacoes.loc[avaliacoes['atributos'] == k, 'erro'].min() for k in (1, 2, 4)}
    limite = {k: pequenas.erro_que_muda_a_quantidade(k, escolhida['distancia_ao_ideal'], n)
              for k in (1, 2, 4)}
    assert (f"Nenhuma seleção de 2 atributos com erro abaixo de {br(limite[2])}, e nenhuma de 1 "
            f"atributo com erro abaixo de {br(limite[1])}:") in texto
    assert (f"com 2 atributos é {br(menor[2])}, e o limite é {br(limite[2])}. Com 1 atributo a "
            f"folga é maior ainda: erro de {br(menor[1])} contra o limite de {br(limite[1])}."
            ) in texto
    assert (f"tenha erro menor que {br(menor[2])} e entre na fronteira, sem chegar a "
            f"{br(limite[2])}") in texto
    # O que o complemento não fecha: 3, 4 e 5 ou mais atributos.
    de_3, de_4 = (int((avaliacoes['atributos'] == k).sum()) for k in (3, 4))

    def milhar(valor):
        return f'{valor:,}'.replace(',', '.')

    assert f"a busca avaliou {de_3} das {milhar(comb(n, 3))}" in texto
    assert (f"só seriam escolhidos com erro abaixo de {br(limite[4])}. O menor que a busca "
            f"encontrou com 4 atributos foi {br(menor[4])}, em {de_4} das "
            f"{milhar(comb(n, 4))} seleções") in texto
    assert pequenas.erro_que_muda_a_quantidade(5, escolhida['distancia_ao_ideal'], n) is None
    assert (f"(5 dividido por {n}, que dá {br(5 / n)}) já passa da distância da escolhida, "
            f"{br(escolhida['distancia_ao_ideal'])}") in texto
    assert f"depois das {milhar(len(avaliacoes))} da busca" in texto
