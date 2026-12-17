"""Passo 6, complemento: todas as seleções de 1 e de 2 atributos, medidas como na busca.

O teste de integração roda os Passos 2 a 5 e uma busca pequena em datasets de brinquedo, e
depois o complemento. O que ele confere é refeito por outro caminho: o erro de cada seleção,
com o pandas e o scikit-learn direto dos arquivos; a fronteira e a escolha, com contas daqui.
"""
import importlib.util
import json
import re
import subprocess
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
    # As tabelas da nota são gravadas na mesma execução e saem iguais quando refeitas.
    gravadas = (resultados / 'p06_pequenas_tabelas.md').read_text(encoding='utf-8')
    assert gravadas.count('\n## ') == 6
    pequenas.gravar_tabelas(resultados)
    assert (resultados / 'p06_pequenas_tabelas.md').read_text(encoding='utf-8') == gravadas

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


# ---------------------------------------------------------------------------------------
# A nota do complemento depois da execução: o "Obtido" sai dos arquivos gravados
# ---------------------------------------------------------------------------------------
def _resultados_do_complemento():
    resumo = json.loads((RESULTADOS / 'p06_pequenas_resumo.json').read_text(encoding='utf-8'))
    medidas = pd.read_csv(RESULTADOS / 'p06_pequenas.csv', dtype={'mascara': str},
                          float_precision='round_trip')
    fronteira = pd.read_csv(RESULTADOS / 'p06_pequenas_fronteira.csv', dtype={'mascara': str},
                            float_precision='round_trip')
    return resumo, medidas, fronteira


def test_as_tabelas_gravadas_do_complemento_saem_iguais_quando_refeitas(pequenas, tmp_path):
    for arquivo in RESULTADOS.glob('p06_*'):
        (tmp_path / arquivo.name).write_bytes(arquivo.read_bytes())
    pequenas.gravar_tabelas(tmp_path)
    assert (tmp_path / 'p06_pequenas_tabelas.md').read_text(encoding='utf-8') == (
        RESULTADOS / 'p06_pequenas_tabelas.md').read_text(encoding='utf-8')


def test_a_nota_do_complemento_copia_as_tabelas_e_nao_muda_o_que_veio_antes():
    nota = (PASSO / 'COMPLEMENTO.md').read_text(encoding='utf-8')
    gerado = (RESULTADOS / 'p06_pequenas_tabelas.md').read_text(encoding='utf-8')
    tabelas = {m.group(1): m.group(2).strip() for m in re.finditer(
        r'^## (.+?)\n\n(.+?)(?=\n\n## |\Z)', gerado, flags=re.S | re.M)}
    assert len(tabelas) == 6
    for titulo, tabela in tabelas.items():
        assert tabela in nota, titulo
    # De "Pergunta" a "Obtido", a nota é a que foi enviada antes da execução (commit 18ce5dd).
    antes = subprocess.run(
        ['git', 'show', '18ce5dd:passos/p06_nsga2_1a_passada/COMPLEMENTO.md'],
        cwd=RAIZ, capture_output=True, text=True)
    if antes.returncode != 0:
        pytest.skip('o commit da nota antes da execução não está neste clone')

    def antes_de_rodar(texto):
        return texto[texto.index('## Pergunta\n'):texto.index('## Obtido\n')]

    assert '## Previsto\n' in antes_de_rodar(antes.stdout)
    assert antes_de_rodar(nota) == antes_de_rodar(antes.stdout)


def test_as_frases_do_obtido_do_complemento_saem_dos_arquivos(pequenas):
    texto = re.sub(r'\s+', ' ', (PASSO / 'COMPLEMENTO.md').read_text(encoding='utf-8'))
    resumo, medidas, fronteira = _resultados_do_complemento()
    da_busca = pd.read_csv(RESULTADOS / 'p06_avaliacoes.csv', dtype={'mascara': str},
                           float_precision='round_trip')
    fronteira_da_busca = pd.read_csv(RESULTADOS / 'p06_fronteira.csv', dtype={'mascara': str},
                                     float_precision='round_trip')
    n = resumo['atributos']

    def br(valor):
        return f'{valor:.3f}'.replace('.', ',')

    # A resposta, refeita aqui: a mais próxima do ponto ideal entre a busca e as novas.
    novas = medidas[~medidas['ja_avaliada_na_busca']]
    assert len(medidas) == 703 and len(novas) == resumo['novas']
    assert set(medidas['mascara'][medidas['ja_avaliada_na_busca']]) == (
        set(medidas['mascara']) & set(da_busca['mascara']))
    todas = pd.concat([da_busca[['erro', 'atributos', 'mascara']],
                       novas[['erro', 'atributos', 'mascara']]], ignore_index=True)
    distancia = np.hypot(todas['erro'], todas['atributos'] / n)
    melhor = todas.iloc[np.lexsort((todas.index, todas['erro'], distancia))[0]]
    antes = resumo['escolhida_na_busca']
    assert melhor['mascara'] == antes['mascara'] == resumo['escolhida_com_o_complemento']['mascara']
    assert melhor['atributos'] == 3 and not resumo['a_quantidade_escolhida_mudou']
    assert '**Resultado: a quantidade escolhida continua 3.**' in texto
    mais_perto = int((np.hypot(medidas['erro'], medidas['atributos'] / n)
                      < antes['distancia_ao_ideal']).sum())
    assert mais_perto == 0
    assert (f"Das {len(medidas)} seleções de 1 e de 2 atributos, nenhuma fica mais perto do "
            'ponto ideal do que a solução escolhida na busca.') in texto

    # A busca já tinha as melhores: as cinco de menor erro de cada quantidade.
    for k in (1, 2):
        cinco = medidas[medidas['atributos'] == k].nsmallest(5, 'erro')
        assert cinco['ja_avaliada_na_busca'].all()
    menor = {k: medidas.loc[medidas['atributos'] == k, 'erro'].min() for k in (1, 2)}
    das_novas = {k: novas.loc[novas['atributos'] == k, 'erro'].min() for k in (1, 2)}
    assert (f"Entre as {len(novas)} novas, o menor erro foi {br(das_novas[1])} com 1 atributo e "
            f"{br(das_novas[2])} com 2 atributos. Os menores da busca eram {br(menor[1])} e "
            f"{br(menor[2])}.") in texto
    # A posição da melhor seleção nova, na ordem do menor erro para o maior.
    posicao = {}
    for k in (1, 2):
        em_ordem = medidas[medidas['atributos'] == k].sort_values(
            ['erro', 'mascara']).reset_index(drop=True)
        posicao[k] = int(em_ordem.index[~em_ordem['ja_avaliada_na_busca']][0]) + 1
        assert em_ordem['ja_avaliada_na_busca'].iloc[:posicao[k] - 1].all()
    assert (f"A melhor seleção nova é a {posicao[1]}ª de menor erro entre as {comb(n, 1)} de 1 "
            f"atributo e a {posicao[2]}ª entre as {comb(n, 2)} de 2 atributos.") in texto
    assert (f"A melhor seleção nova de 2 atributos tem erro de {br(das_novas[2])}, e a "
            'fronteira não ganhou nenhuma solução') in texto

    # A fronteira é a mesma da busca.
    assert set(fronteira['mascara']) == set(fronteira_da_busca['mascara'])
    assert (fronteira['origem'] == 'busca').all()
    assert f"Ela tem as mesmas {len(fronteira)} soluções da busca" in texto

    # A melhor de 2 atributos contra a escolhida.
    limite = pequenas.erro_que_muda_a_quantidade(2, antes['distancia_ao_ideal'], n)
    assert (f"Ela tem erro de {br(menor[2])} e fica a {br(float(np.hypot(menor[2], 2 / n)))} do "
            f"ponto ideal; a escolhida fica a {br(antes['distancia_ao_ideal'])}. Para trocar, o "
            f"erro teria de cair {br(menor[2] - limite)}, para abaixo de {br(limite)}.") in texto

    # A conferência: as repetidas dão a mesma medida da busca, e todas as verificações passaram.
    repetidas = medidas[medidas['ja_avaliada_na_busca']].set_index('mascara')
    gravadas = da_busca.set_index('mascara').loc[repetidas.index]
    comparadas = [c for c in repetidas.columns if c in gravadas.columns and c not in
                  ('segundos_de_treino', 'inferencia_mediana_us', 'inferencia_minimo_us',
                   'inferencia_maximo_us', 'selecao')]
    assert 'erro' in comparadas and 'vp_CIC' in comparadas and 'folhas' in comparadas
    assert (repetidas[comparadas] == gravadas[comparadas]).all().all()
    assert f"As {len(repetidas)} seleções que a busca já tinha avaliado foram medidas de novo" in texto
    verificacoes = json.loads((RESULTADOS / 'p06_pequenas_verificacoes.json').read_text(
        encoding='utf-8'))
    assert len(verificacoes) == 9 and all(v['situacao'] == 'ok' for v in verificacoes)
