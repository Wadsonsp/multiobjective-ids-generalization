"""Passo 6: a nota copia as tabelas geradas, e todo número do texto tem fonte.

As tabelas da nota são escritas pelo script (`p06_tabelas.md`). O texto digitado só pode citar
números que estejam nessas tabelas, na configuração, na linha de base (Passo 5) ou em uma lista
curta de valores derivados, cada um com a sua conta.
"""
import json
import re
from math import comb
from pathlib import Path

import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
PASSO = RAIZ / 'passos' / 'p06_nsga2_1a_passada'
NOTA = PASSO / 'NOTA.md'
RESULTADOS = PASSO / 'resultados' / 'arvore'
PASSO5 = RAIZ / 'passos' / 'p05_linha_de_base' / 'resultados' / 'arvore' / 'p05_resumo.json'
DECIMAL = re.compile(r'(?<![\d,.])\d+,\d{3,4}(?!\d)')
MILHAR = re.compile(r'(?<![\d,.])\d{1,3}(?:\.\d{3})+(?![\d,])')


def _numeros(valor):
    """Todos os números de uma estrutura lida de um JSON ou de um YAML."""
    if isinstance(valor, dict):
        for item in valor.values():
            yield from _numeros(item)
    elif isinstance(valor, (list, tuple)):
        for item in valor:
            yield from _numeros(item)
    elif isinstance(valor, (int, float)) and not isinstance(valor, bool):
        yield valor


def _tabelas_geradas():
    texto = (RESULTADOS / 'p06_tabelas.md').read_text(encoding='utf-8')
    return {m.group(1): m.group(2).strip()
            for m in re.finditer(r'^## (.+?)\n\n(.+?)(?=\n\n## |\Z)', texto, flags=re.S | re.M)}


def _fontes():
    config = yaml.safe_load((RAIZ / 'config.yaml').read_text(encoding='utf-8'))
    passo5 = json.loads(PASSO5.read_text(encoding='utf-8'))
    resumo = json.loads((RESULTADOS / 'p06_resumo.json').read_text(encoding='utf-8'))
    numeros = [n for estrutura in (config, passo5, resumo) for n in _numeros(estrutura)]
    da_passada = config['nsga2_1a_passada']
    # Valores derivados, cada um com a sua conta.
    numeros.append(da_passada['populacao'] * da_passada['geracoes'])   # máximo de seleções
    numeros.append(comb(resumo['atributos'], resumo['escolhida']['atributos']))  # 37, 3 a 3
    decimais = {f'{n:.{casas}f}'.replace('.', ',') for n in numeros for casas in (3, 4)}
    milhares = {f'{int(n):,}'.replace(',', '.') for n in numeros if float(n).is_integer()}
    # As tabelas geradas: as do passo e as do complemento com as seleções pequenas.
    gerado = ((RESULTADOS / 'p06_tabelas.md').read_text(encoding='utf-8')
              + (RESULTADOS / 'p06_pequenas_tabelas.md').read_text(encoding='utf-8'))
    return decimais | set(DECIMAL.findall(gerado)), milhares | set(MILHAR.findall(gerado))


def test_a_nota_copia_as_tabelas_geradas_sem_mudanca():
    texto = NOTA.read_text(encoding='utf-8')
    tabelas = _tabelas_geradas()
    assert len(tabelas) == 13
    for titulo, tabela in tabelas.items():
        assert tabela in texto, titulo


def test_todo_numero_da_nota_tem_fonte():
    texto = NOTA.read_text(encoding='utf-8')
    decimais, milhares = _fontes()
    assert [n for n in DECIMAL.findall(texto) if n not in decimais] == []
    assert [n for n in MILHAR.findall(texto) if n not in milhares] == []


def test_o_previsto_nao_foi_mudado_depois_da_execucao():
    """O trecho escrito antes de rodar é o que foi enviado ao repositório antes dos resultados."""
    import subprocess
    antes = subprocess.run(['git', 'show', '5ea3d67:passos/p06_nsga2_1a_passada/NOTA.md'],
                           cwd=RAIZ, capture_output=True, text=True)
    if antes.returncode != 0:   # histórico do git indisponível (cópia sem histórico)
        return
    def antes_de_rodar(texto):
        return texto[texto.index('## Pergunta\n'):texto.index('## Obtido\n')]
    assert '## Previsto\n' in antes_de_rodar(antes.stdout)
    assert antes_de_rodar(NOTA.read_text(encoding='utf-8')) == antes_de_rodar(antes.stdout)


def test_o_que_a_nota_afirma_sobre_a_fronteira_esta_nos_arquivos():
    texto = NOTA.read_text(encoding='utf-8')
    resumo = json.loads((RESULTADOS / 'p06_resumo.json').read_text(encoding='utf-8'))
    fronteira = pd.read_csv(RESULTADOS / 'p06_fronteira.csv', dtype={'mascara': str},
                            float_precision='round_trip')
    escolhida = fronteira[fronteira['escolhida']].iloc[0]
    assert f"**Resultado: a regra escolheu {escolhida['atributos']} atributos.**" in texto
    assert escolhida['mascara'] == resumo['escolhida']['mascara']
    for atributo in escolhida['selecao'].split(' '):
        assert atributo in texto
    # Os quatro pares: mesma quantidade, mesma matriz de confusão nos três datasets, e a única
    # diferença entre as duas seleções é LONGEST_FLOW_PKT no lugar de MAX_IP_PKT_LEN.
    contagens = [c for c in fronteira.columns if c.startswith(('vp_', 'fn_', 'vn_', 'fp_'))]
    pares = [g for _, g in fronteira.groupby('atributos') if len(g) == 2]
    assert [int(g['atributos'].iloc[0]) for g in pares] == [3, 4, 5, 6]
    for par in pares:
        assert (par[contagens].iloc[0] == par[contagens].iloc[1]).all()
        uma, outra = (set(s.split(' ')) for s in par['selecao'])
        assert uma ^ outra == {'LONGEST_FLOW_PKT', 'MAX_IP_PKT_LEN'}
    assert 'Há quatro pares de soluções com o mesmo erro' in texto
    # Com o dataset não conhecido, a soma dos dois recalls da solução escolhida fica abaixo de 1
    # nos três datasets, e a frase da nota traz os três valores.
    somas = []
    for d in ('UNSW', 'ToN', 'CIC'):
        vp, fn, vn, fp = (escolhida[f'{c}_nao_conhecido_{d}'] for c in ('vp', 'fn', 'vn', 'fp'))
        somas.append(vp / (vp + fn) + vn / (vn + fp))
        assert somas[-1] < 1
    assert (f'A soma dos dois recalls fica em {_br(somas[0])} no UNSW,\n  {_br(somas[1])} no ToN '
            f'e {_br(somas[2])} no CIC.') in texto


def test_a_nota_traz_o_resultado_do_complemento_como_ele_foi_gravado():
    """O que a nota do passo diz do complemento, montado de novo a partir dos arquivos dele."""
    nota = NOTA.read_text(encoding='utf-8')
    texto = _plano(nota)
    complemento = json.loads((RESULTADOS / 'p06_pequenas_resumo.json').read_text(encoding='utf-8'))
    pequenas = pd.read_csv(RESULTADOS / 'p06_pequenas.csv', dtype={'mascara': str},
                           float_precision='round_trip')
    # A tabela copiada do arquivo gerado pelo complemento.
    gerado = (RESULTADOS / 'p06_pequenas_tabelas.md').read_text(encoding='utf-8')
    tabela = gerado.split('## As seleções de 1 e de 2 atributos\n\n')[1].split('\n\n## ')[0]
    assert tabela.strip() in nota
    # A resposta: a quantidade e a seleção não mudaram, e nada novo entrou na fronteira.
    assert not complemento['a_quantidade_escolhida_mudou']
    assert not complemento['a_selecao_escolhida_mudou']
    assert complemento['fronteira']['solucoes_novas'] == []
    assert 'não mudou a quantidade (`COMPLEMENTO.md`)' in texto
    assert 'Nenhuma solução nova entrou na fronteira, e a solução escolhida é a mesma.' in texto
    mais_perto = sum(d['selecoes_mais_perto_do_ideal_que_a_escolhida_na_busca']
                     for d in complemento['por_quantidade'].values())
    assert mais_perto == 0
    novas = pequenas[~pequenas['ja_avaliada_na_busca']]
    menor = {k: pequenas.loc[pequenas['atributos'] == k, 'erro'].min() for k in (1, 2)}
    menor_das_novas = {k: novas.loc[novas['atributos'] == k, 'erro'].min() for k in (1, 2)}
    assert (f"Das {len(pequenas)} seleções de 1 e de 2 atributos, nenhuma fica mais perto do "
            f"ponto ideal do que a escolhida. Os menores erros continuam os que a busca tinha "
            f"encontrado, {_br(menor[2])} e {_br(menor[1])}. Entre as {len(novas)} seleções "
            f"novas, os menores foram {_br(menor_das_novas[2])} e {_br(menor_das_novas[1])}."
            ) in texto
    for k in (1, 2):
        assert menor[k] == complemento['por_quantidade'][str(k)]['menor_erro_na_busca']

    # O indício sobre LONGEST_FLOW_PKT e MAX_IP_PKT_LEN: sozinhos e em par com cada um dos
    # outros atributos, os dois dão a mesma medida.
    resumo = json.loads((RESULTADOS / 'p06_resumo.json').read_text(encoding='utf-8'))
    nomes = resumo['nomes_dos_atributos']
    i, j = nomes.index('LONGEST_FLOW_PKT'), nomes.index('MAX_IP_PKT_LEN')
    comparadas = ['erro', 'folhas'] + [c for c in pequenas.columns
                                       if c.startswith(('vp_', 'fn_', 'vn_', 'fp_'))]
    por_mascara = pequenas.set_index('mascara')

    def mascara(*marcados):
        return ''.join('1' if q in marcados else '0' for q in range(len(nomes)))

    outros = [q for q in range(len(nomes)) if q not in (i, j)]
    assert (por_mascara.loc[mascara(i), comparadas] == por_mascara.loc[mascara(j), comparadas]).all()
    assert all((por_mascara.loc[mascara(i, q), comparadas]
                == por_mascara.loc[mascara(j, q), comparadas]).all() for q in outros)
    assert (f"sozinhos, e em par com cada um dos outros {len(outros)} atributos, os dois dão a "
            'mesma medida') in texto

    # O que continua sem medir por inteiro: 3 e 4 atributos.
    avaliacoes = pd.read_csv(RESULTADOS / 'p06_avaliacoes.csv', dtype={'mascara': str},
                             float_precision='round_trip')
    n, distancia = resumo['atributos'], resumo['escolhida']['distancia_ao_ideal']
    de_3, de_4 = (int((avaliacoes['atributos'] == k).sum()) for k in (3, 4))
    limite_de_4 = (distancia ** 2 - (4 / n) ** 2) ** .5
    assert (f"continuam medidas só em parte: {de_3} das {_milhar(comb(n, 3))} e {de_4} das "
            f"{_milhar(comb(n, 4))}.") in texto
    assert (f"Uma de 4 atributos só mudaria a quantidade com erro abaixo de "
            f"{_br(limite_de_4)}.") in texto
    assert (f"Falta a quantidade 4, que só seria escolhida com erro abaixo de "
            f"{_br(limite_de_4)}; o menor erro que a busca encontrou, em qualquer quantidade, foi "
            f"{_br(avaliacoes['erro'].min())}.") in texto


def _br(valor, casas=3):
    return f'{valor:.{casas}f}'.replace('.', ',')


def _milhar(valor):
    return f'{int(valor):,}'.replace(',', '.')


def _plano(texto):
    """O texto em uma linha só, para procurar frases que a nota quebra em várias linhas."""
    return re.sub(r'\s+', ' ', texto)


def test_as_frases_principais_da_nota_saem_dos_arquivos():
    """As afirmações em que o passo se apoia, montadas de novo a partir dos resultados gravados."""
    texto = _plano(NOTA.read_text(encoding='utf-8'))
    resumo = json.loads((RESULTADOS / 'p06_resumo.json').read_text(encoding='utf-8'))
    passo5 = json.loads(PASSO5.read_text(encoding='utf-8'))
    avaliacoes = pd.read_csv(RESULTADOS / 'p06_avaliacoes.csv', dtype={'mascara': str},
                             float_precision='round_trip')
    fronteira = pd.read_csv(RESULTADOS / 'p06_fronteira.csv', dtype={'mascara': str},
                            float_precision='round_trip')
    geracoes = pd.read_csv(RESULTADOS / 'p06_geracoes.csv', float_precision='round_trip')
    nomes, n = resumo['nomes_dos_atributos'], resumo['atributos']
    base, escolhida = resumo['linha_de_base']['erro'], resumo['escolhida']
    da_escolhida = fronteira[fronteira['escolhida']].iloc[0]
    total = len(avaliacoes)

    # A escolhida, a linha de base e as duas vizinhas.
    assert (f"com erro de {_br(escolhida['erro'])} e distância de "
            f"{_br(escolhida['distancia_ao_ideal'])} ao ponto ideal") in texto
    assert (f"tem erro de {_br(escolhida['erro'])}, contra {_br(base)} da referência com os "
            f"{n} atributos") in texto
    vizinhas = {k: fronteira[fronteira['atributos'] == k].iloc[0] for k in (2, 4)}
    assert {_br(v['distancia_ao_ideal']) for v in vizinhas.values()} == {'0,129'}
    assert (f"a de 4 atributos (erro {_br(vizinhas[4]['erro'])}) e a de 2 atributos (erro "
            f"{_br(vizinhas[2]['erro'])})") in texto

    # Melhores que a linha de base, com e sem o DNS_QUERY_ID.
    melhores = avaliacoes['erro'] < base
    com = avaliacoes['mascara'].str[nomes.index('DNS_QUERY_ID')] == '1'
    def pct(parte, todo):
        return f'{100 * parte / todo:.1f}'.replace('.', ',') + ' %'
    assert (f"Das {_milhar(total)} seleções avaliadas, {_milhar(melhores.sum())} "
            f"({pct(melhores.sum(), total)}) tiveram erro menor") in texto
    assert (f"Entre as {_milhar((~com).sum())} sem o DNS_QUERY_ID, foram "
            f"{_milhar((melhores & ~com).sum())} ({pct((melhores & ~com).sum(), (~com).sum())}). "
            f"Entre as {com.sum()} com ele, foram {(melhores & com).sum()} "
            f"({pct((melhores & com).sum(), com.sum())}).") in texto

    # O tamanho não explica a diferença: as seleções grandes, com e sem o DNS_QUERY_ID.
    grandes = avaliacoes['atributos'] >= 11
    sem_g, com_g = avaliacoes[grandes & ~com], avaliacoes[grandes & com]
    assert (sem_g['erro'] < base).all()
    assert (f"Com 11 atributos ou mais, as {len(sem_g)} seleções sem o DNS_QUERY_ID ficam todas "
            f"abaixo da referência com os {n} atributos, com erro mediano de {_br(sem_g['erro'].median())}. Das "
            f"{len(com_g)} com ele, {(com_g['erro'] < base).sum()} ficam abaixo, e o erro mediano "
            f"é {_br(com_g['erro'].median())}. Nenhuma das {com.sum()} seleções com ele tem erro "
            f"menor que {_br(avaliacoes.loc[com, 'erro'].min())}, e o erro da referência com os {n} atributos é "
            f"{_br(base)}.") in texto
    assert avaliacoes.loc[com, 'erro'].min() >= float(_br(avaliacoes.loc[com, 'erro'].min())
                                                      .replace(',', '.')) - 5e-4
    de_22 = avaliacoes[avaliacoes['atributos'] == 22]
    assert len(de_22) == 3 and com[de_22.index].all()
    assert (f"As 3 de 22 atributos têm o DNS_QUERY_ID, e por isso o menor erro dessa linha é "
            f"{_br(de_22['erro'].min())}.") in texto

    # Os pares que só diferem pelo DNS_QUERY_ID, refeitos aqui sem usar o script.
    j = nomes.index('DNS_QUERY_ID')
    por_mascara = avaliacoes.set_index('mascara')
    pares = [(m, m[:j] + '0' + m[j + 1:]) for m in avaliacoes['mascara']
             if m[j] == '1' and m[:j] + '0' + m[j + 1:] in por_mascara.index]
    diferenca = [por_mascara.at[a, 'erro'] - por_mascara.at[b, 'erro'] for a, b in pares]
    do_f1 = [por_mascara.at[a, 'f1_macro_CIC'] - por_mascara.at[b, 'f1_macro_CIC'] for a, b in pares]
    falsos_com = pd.Series([por_mascara.at[a, 'fp_CIC'] for a, _ in pares]).median()
    falsos_sem = pd.Series([por_mascara.at[b, 'fp_CIC'] for _, b in pares]).median()
    assert all(d > 0 for d in diferenca)
    assert (f"Há {len(pares)} pares de seleções avaliadas que só diferem por esse atributo. Nos "
            f"{len(pares)}, o erro é maior com ele, com diferença mediana de "
            f"{_br(pd.Series(diferenca).median())}. No CIC, o F1-macro cai "
            f"{_br(-pd.Series(do_f1).median())} e os alarmes falsos vão de "
            f"{_milhar(int(falsos_sem + .5))} para {_milhar(int(falsos_com + .5))}, nas medianas.") in texto
    assert not (fronteira['mascara'].str[j] == '1').any()
    assert 'Nenhuma solução da fronteira usa esse atributo.' in texto

    # O F1-macro por dataset, da linha de base para a escolhida.
    do_a = next(c for c in passo5['cenarios'] if not c['fica_de_fora'])['cenario']
    metricas = pd.read_csv(PASSO5.with_name('p05_metricas.csv'), float_precision='round_trip')
    f1_da_base = metricas[(metricas['cenario'] == do_a) & (metricas['parte'] == 'validacao')
                          ].set_index('dataset')['f1_macro']
    assert (f"o F1-macro no CIC vai de {_br(f1_da_base['CIC'])} a "
            f"{_br(da_escolhida['f1_macro_CIC'])}") in texto
    assert (f"No UNSW ele fica em {_br(da_escolhida['f1_macro_UNSW'])} (era "
            f"{_br(f1_da_base['UNSW'])}) e no ToN em {_br(da_escolhida['f1_macro_ToN'])} (era "
            f"{_br(f1_da_base['ToN'])}).") in texto

    # A generalização: o erro e os dois recalls, da linha de base para a escolhida.
    da_base = passo5['objetivos']['generalizacao']
    assert (f"O erro de generalização da solução escolhida é "
            f"{_br(da_escolhida['erro_nao_conhecido'])}, contra "
            f"{_br(da_base['erro_pelo_f1_macro'])} da referência com os {n} atributos.") in texto
    assert (f"caiu de {_br(da_base['recall_ataque'])} para "
            f"{_br(da_escolhida['recall_ataque_nao_conhecido'])}, e o recall de benigno subiu de "
            f"{_br(da_base['recall_benigno'])} para "
            f"{_br(da_escolhida['recall_benigno_nao_conhecido'])}") in texto
    assert da_escolhida['recall_ataque_nao_conhecido'] < da_base['recall_ataque']

    # Quanto das seleções pequenas foi visitado, e o que mudaria a quantidade.
    distancia = escolhida['distancia_ao_ideal']
    visitadas = {k: avaliacoes[avaliacoes['atributos'] == k] for k in (1, 2)}
    limite = {k: (distancia ** 2 - (k / n) ** 2) ** .5 for k in (1, 2)}
    assert (f"Ela avaliou {len(visitadas[1])} das {comb(n, 1)} seleções de 1 atributo e "
            f"{len(visitadas[2])} das {comb(n, 2)} de 2 atributos. Uma seleção de 2 atributos com "
            f"erro abaixo de {_br(limite[2])}, ou de 1 atributo com erro abaixo de "
            f"{_br(limite[1])}, mudaria a quantidade escolhida. Os menores erros encontrados foram "
            f"{_br(visitadas[2]['erro'].min())} e {_br(visitadas[1]['erro'].min())}.") in texto
    assert all(visitadas[k]['erro'].min() > limite[k] for k in (1, 2))
    assert f"São {comb(n, 1) + comb(n, 2)} seleções ao todo." in texto
    assert (f"há {_milhar(comb(n, escolhida['atributos']))} seleções possíveis") in texto

    # A regra em outras escalas, refeita aqui.
    erro, quantos = fronteira['erro'].to_numpy(), fronteira['atributos'].to_numpy()
    def escolha(x, y):
        melhor = min(range(len(fronteira)), key=lambda i: ((x[i] ** 2 + y[i] ** 2) ** .5, erro[i],
                                                           fronteira['ordem'].iloc[i]))
        return int(quantos[melhor])
    maior = int(avaliacoes['atributos'].max())
    assert escolha(erro, quantos / n) == escolhida['atributos']
    assert (f"Com a regra declarada, ela é {escolha(erro, quantos / n)}. Com os atributos "
            f"divididos por {maior}, seria {escolha(erro, quantos / maior)}. Com o erro dividido "
            f"pelo erro da referência com os {n} atributos, seria {escolha(erro / base, quantos / n)}.") in texto

    # O andamento: a geração em que a quantidade parou e a última em que o HV cresceu.
    da_regra = geracoes['atributos_da_mais_proxima_do_ideal']
    parou = int(geracoes['geracao'][da_regra.diff().fillna(0).ne(0)].max())
    hv = geracoes['hipervolume']
    cresceu = int(geracoes['geracao'][hv.diff().fillna(0) > 1e-12].max())
    assert f"não muda desde a geração {parou}" in texto
    assert f"está parada desde a geração {parou}" in texto
    assert f"cresceu até a geração {cresceu}" in texto
    assert (f"de {_br(hv[geracoes['geracao'] == 50].iloc[0], 4)} na geração 50 para "
            f"{_br(hv.iloc[-1], 4)} na geração {len(geracoes)}") in texto

    # As trocas entre os dois atributos das soluções empatadas.
    i, k = nomes.index('LONGEST_FLOW_PKT'), nomes.index('MAX_IP_PKT_LEN')
    trocas = []
    for m in avaliacoes['mascara']:
        if m[i] == '1' and m[k] == '0':
            outra = list(m)
            outra[i], outra[k] = '0', '1'
            outra = ''.join(outra)
            if outra in por_mascara.index:
                trocas.append(abs(por_mascara.at[m, 'erro'] - por_mascara.at[outra, 'erro']))
    tabela = _tabelas_geradas()['Trocas entre atributos das soluções empatadas']
    assert (f"| LONGEST_FLOW_PKT e MAX_IP_PKT_LEN | {len(trocas)} | "
            f"{sum(d == 0 for d in trocas)} | {_br(max(trocas), 6)} |") in tabela


def test_a_nota_diz_a_configuracao_que_o_script_usa():
    texto = NOTA.read_text(encoding='utf-8')
    config = yaml.safe_load((RAIZ / 'config.yaml').read_text(encoding='utf-8'))
    resumo = json.loads((RESULTADOS / 'p06_resumo.json').read_text(encoding='utf-8'))
    da_passada = config['nsga2_1a_passada']
    assert f"| População | {da_passada['populacao']} soluções |" in texto
    assert f"| Gerações | {da_passada['geracoes']} |" in texto
    assert f"| Seed | {config['seed']} |" in texto
    assert (resumo['busca']['populacao'], resumo['busca']['geracoes'], resumo['seed']) == (
        da_passada['populacao'], da_passada['geracoes'], config['seed'])
    assert f"dividido por {resumo['atributos']}" in texto
    # A probabilidade de cruzamento e a de mutação escritas na nota são as que o pymoo usou.
    operadores = resumo['busca']['operadores']
    assert operadores['probabilidade_de_cruzamento'] == .9 and 'probabilidade de 0,9' in texto
    assert operadores['probabilidade_de_inverter_cada_atributo'] == 1 / resumo['atributos']
    assert f"chance de 1 em {resumo['atributos']}" in texto
    # Vocabulário do projeto.
    for proibido in ('não visto', 'fora do treino', ' base ', ' rede', 'balanceada'):
        assert proibido not in texto.lower().replace('linha de base', ''), proibido


def test_o_roteiro_repete_os_numeros_da_nota_do_passo_6():
    linha = next(l for l in (RAIZ / 'ROTEIRO.md').read_text(encoding='utf-8').splitlines()
                 if l.startswith('| 6 |'))
    decimais, milhares = _fontes()
    assert [n for n in DECIMAL.findall(linha) if n not in decimais] == []
    assert [n for n in MILHAR.findall(linha) if n not in milhares] == []
    # Cada afirmação do roteiro, montada de novo a partir dos arquivos.
    resumo = json.loads((RESULTADOS / 'p06_resumo.json').read_text(encoding='utf-8'))
    passo5 = json.loads(PASSO5.read_text(encoding='utf-8'))
    avaliacoes = pd.read_csv(RESULTADOS / 'p06_avaliacoes.csv', dtype={'mascara': str},
                             float_precision='round_trip')
    fronteira = pd.read_csv(RESULTADOS / 'p06_fronteira.csv', dtype={'mascara': str},
                            float_precision='round_trip')
    escolhida = fronteira[fronteira['escolhida']].iloc[0]
    da_base = passo5['objetivos']['generalizacao']
    assert (f"A regra escolheu {escolhida['atributos']} atributos "
            f"({', '.join(escolhida['selecao'].split(' ')[:-1])} e "
            f"{escolhida['selecao'].split(' ')[-1]}), com erro de {_br(escolhida['erro'])}, "
            f"contra {_br(resumo['linha_de_base']['erro'])}") in linha
    assert (f"A busca avaliou {_milhar(len(avaliacoes))} seleções; a fronteira tem "
            f"{len(fronteira)} soluções, de {fronteira['atributos'].min()} a "
            f"{fronteira['atributos'].max()} atributos.") in linha
    j = resumo['nomes_dos_atributos'].index('DNS_QUERY_ID')
    por_mascara = avaliacoes.set_index('mascara')['erro']
    pares = [por_mascara[m] - por_mascara[m[:j] + '0' + m[j + 1:]] for m in avaliacoes['mascara']
             if m[j] == '1' and m[:j] + '0' + m[j + 1:] in por_mascara.index]
    assert all(d > 0 for d in pares)
    assert f"Nos {len(pares)} pares de seleções que só diferem pelo DNS_QUERY_ID" in linha
    complemento = json.loads((RESULTADOS / 'p06_pequenas_resumo.json').read_text(encoding='utf-8'))
    assert not complemento['a_quantidade_escolhida_mudou']
    assert (f"mediu as {complemento['selecoes_medidas']} seleções de 1 e de 2 atributos, e a "
            'quantidade não mudou.') in linha
    assert (f"o erro de generalização da escolhida é {_br(escolhida['erro_nao_conhecido'])} "
            f"({_br(da_base['erro_pelo_f1_macro'])} na referência com os {resumo['atributos']} "
            f"atributos), e o recall de ataque com o "
            f"dataset não conhecido caiu de {_br(da_base['recall_ataque'])} para "
            f"{_br(escolhida['recall_ataque_nao_conhecido'])}") in linha
