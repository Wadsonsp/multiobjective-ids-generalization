"""A nota do Passo 5 só cita números que existem nos arquivos de resultado.

Regra do projeto: número de resultado não é digitado. As tabelas da nota são escritas pelo
script; este teste confere o restante do texto. Um número citado na nota precisa estar em um
arquivo de resultado (deste passo ou de um passo anterior), no config.yaml ou na lista de
valores derivados abaixo, em que cada um traz a sua conta.

Se este teste falhar, há duas saídas honestas: corrigir o número na nota, ou declarar aqui de
onde ele vem.
"""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ids import conferencia
from ids.texto import br

RAIZ = Path(__file__).resolve().parents[1]
PASSO = RAIZ / 'passos' / 'p05_linha_de_base'
RESULTADOS = PASSO / 'resultados' / 'arvore'
FONTES = [RESULTADOS / nome for nome in (
    'p05_resumo.json', 'p05_metricas.csv', 'p05_cenarios.csv', 'p05_referencias_sem_modelo.csv',
    'p05_recall_por_tipo_de_ataque.csv')] + [
    RAIZ / 'passos' / 'p03_divisao_70_15_15' / 'resultados' / 'p03_resumo.json',
    RAIZ / 'passos' / 'p04_treino_balanceado' / 'resultados' / 'p04_resumo.json']

# Limiares escolhidos no texto ("abaixo de 0,100", "abaixo de 0,800"). Não são medidas.
LIMIARES = {'0,100', '0,800'}


@pytest.fixture(scope='module')
def nota():
    return (PASSO / 'NOTA.md').read_text(encoding='utf-8')


@pytest.fixture(scope='module')
def valores():
    config = yaml.safe_load((RAIZ / 'config.yaml').read_text(encoding='utf-8'))
    return conferencia.valores_dos_arquivos(FONTES) + list(conferencia._valores(config))


@pytest.fixture(scope='module')
def medidas():
    return pd.read_csv(RESULTADOS / 'p05_metricas.csv', float_precision='round_trip')


def linha(medidas, cenario, dataset, parte='validacao'):
    return medidas[(medidas['cenario'] == cenario) & (medidas['dataset'] == dataset)
                   & (medidas['parte'] == parte)].iloc[0]


def test_as_tabelas_da_nota_sao_as_que_o_script_escreve(nota):
    tabelas = (RESULTADOS / 'p05_tabelas.md').read_text(encoding='utf-8').strip()
    assert tabelas in nota, 'rode: python passos/p05_linha_de_base/executar.py --redesenhar'


def test_todo_decimal_da_nota_existe_nos_resultados(nota, valores):
    conhecidos = conferencia.formas_decimais(valores) | LIMIARES
    sem_fonte = sorted(conferencia.decimais_do_texto(nota) - conhecidos)
    assert not sem_fonte, f'números da nota sem fonte nos resultados: {sem_fonte}'


def test_todo_inteiro_grande_da_nota_existe_nos_resultados(nota, valores):
    # "1.000" aparece em "de cada 1.000 ataques": é a base da conta, não uma medida.
    conhecidos = conferencia.formas_de_milhar(valores) | {'1.000'}
    sem_fonte = sorted(conferencia.milhares_do_texto(nota) - conhecidos)
    assert not sem_fonte, f'contagens da nota sem fonte nos resultados: {sem_fonte}'


def test_valores_derivados_citados_na_nota(nota, medidas):
    """Cada frase com conta feita a partir das medidas é refeita aqui."""
    cic_a = linha(medidas, 'A', 'CIC')
    falsos_por_mil = round(1000 * cic_a['fp'] / (cic_a['fp'] + cic_a['vp']))
    assert f'de cada 1.000\n  alarmes, {falsos_por_mil} são falsos' in nota or (
        f'de cada 1.000 alarmes, {falsos_por_mil} são falsos' in nota)
    detectados = {d: round(1000 * linha(medidas, c, d)['recall_ataque'])
                  for d, c in (('UNSW', 'B'), ('ToN', 'C'), ('CIC', 'D'))}
    frase = (f"detecta {detectados['UNSW']} no UNSW, {detectados['ToN']} no ToN e "
             f"{detectados['CIC']} no CIC")
    assert frase in ' '.join(nota.split())
    assert f"{round(1000 * cic_a['recall_ataque'])} de cada 1.000 ataques" in ' '.join(
        nota.split())


def test_nao_visto_nunca_supera_a_melhor_resposta_fixa(nota, medidas):
    """A frase "nas 9 comparações" só fica na nota enquanto for verdade."""
    referencias = pd.read_csv(RESULTADOS / 'p05_referencias_sem_modelo.csv',
                              float_precision='round_trip')
    acima = []
    for dataset, cenario in (('UNSW', 'B'), ('ToN', 'C'), ('CIC', 'D')):
        for metrica in ('acuracia', 'acuracia_balanceada', 'f1_macro'):
            piso = referencias[referencias['dataset'] == dataset][metrica].max()
            if linha(medidas, cenario, dataset)[metrica] > piso:
                acima.append((dataset, metrica))
    assert 'nas 9 comparações' in nota and not acima


def test_o_roteiro_cita_os_numeros_da_nota(valores):
    roteiro = (RAIZ / 'ROTEIRO.md').read_text(encoding='utf-8')
    do_passo = next(l for l in roteiro.splitlines() if l.startswith('| 5 |'))
    sem_fonte = conferencia.decimais_do_texto(do_passo) - conferencia.formas_decimais(valores)
    assert not sem_fonte, f'números do roteiro sem fonte: {sorted(sem_fonte)}'


def test_trocar_bloco():
    texto = 'a\n<!-- t:inicio -->\nvelho\n<!-- t:fim -->\nb'
    assert conferencia.trocar_bloco(texto, 't', 'novo') == (
        'a\n<!-- t:inicio -->\nnovo\n<!-- t:fim -->\nb')
    with pytest.raises(ValueError):
        conferencia.trocar_bloco('sem marcador', 't', 'novo')
    assert br(0.4569, 4) in conferencia.formas_decimais([0.4569])
