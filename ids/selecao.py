"""Seleção de atributos com o NSGA-II: como uma seleção é medida, a fronteira e a regra de escolha.

Uma SELEÇÃO é um subconjunto dos atributos. Aqui ela é uma máscara: um vetor de verdadeiro ou
falso, um valor por atributo, na ordem dos atributos do projeto.

O que este módulo tem, e nada além disso:

    Avaliador            treina o classificador com uma seleção e mede na validação
    nsga2                roda o NSGA-II do pymoo sobre máscaras, com pelo menos um atributo
    nsga2_de_quantidade_fixa   o mesmo, com a quantidade de atributos fixa (2ª passada)
    nao_dominadas        quais pontos nenhum outro ponto domina (a fronteira)
    distancia_ao_ideal   distância de um ponto ao ponto ideal, com os dois eixos de 0 a 1
    escolher             a solução da fronteira mais próxima do ponto ideal
    hipervolume          HV (hipervolume) de um conjunto de pontos, em duas dimensões

O classificador continua sendo uma peça trocável (ids/modelos.py), e as métricas são as mesmas
da linha de base (ids/metricas.py). O conjunto de teste não é lido por nada daqui.
"""
import time

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize

from ids import custo, metricas, modelos
from ids.cenarios import montar_cenarios

# As métricas guardadas de cada medida, como média simples entre os datasets.
METRICAS = ('f1_macro', 'recall_ataque', 'recall_benigno', 'precisao', 'acuracia')
CONTAGENS = ('vp', 'fn', 'vn', 'fp')


# --------------------------------------------------------------------------------------
# 1. A máscara
# --------------------------------------------------------------------------------------
def texto_da_mascara(mascara):
    """[True, False, True] -> '101'. É a chave de uma seleção nos arquivos."""
    return ''.join('1' if marcado else '0' for marcado in mascara)


def mascara_do_texto(texto):
    """'101' -> [True, False, True]."""
    return np.array([caractere == '1' for caractere in texto], dtype=bool)


def colunas(X, mascara):
    """Só as colunas marcadas, na ordem original, em uma matriz pronta para o modelo."""
    return np.take(X, np.flatnonzero(mascara), axis=1)


# --------------------------------------------------------------------------------------
# 2. Como uma seleção é medida
# --------------------------------------------------------------------------------------
class Avaliador:
    """Treina o classificador só com os atributos da seleção e mede na validação.

    desempenho(mascara)     cenário A: treino com todos os datasets, medida na validação de
                            cada um (dataset conhecido). É o que a busca da 1ª passada usa.
    generalizacao(mascara)  cenários B, C, D...: cada um treina sem um dataset e é medido na
                            validação desse dataset (dataset não conhecido). Na 1ª passada
                            serve só de relatório.

    Os cenários, a ordem das linhas do treino e a seed são os da linha de base. Por isso, com
    todos os atributos marcados, desempenho() repete o número do Passo 5.

    Toda medida roda com um processador (modelos.um_processador): o tempo de treino e o de
    inferência entram no custo, e o número de processadores não pode mudar de um classificador
    para outro.
    """

    def __init__(self, nome_do_modelo, seed, treino, validacoes, amostra=None,
                 parametros_do_custo=None, casas_do_tempo_de_treino=3):
        X, y, _, origem = treino
        # Na 1ª passada o tempo de treino é só relatório e fica com 3 casas. Na 2ª ele entra
        # no custo: passa-se None, e ele fica como o relógio mediu.
        self.casas_do_tempo_de_treino = casas_do_tempo_de_treino
        self.nome_do_modelo = nome_do_modelo
        self.seed = seed
        self.validacoes = validacoes
        self.datasets = list(validacoes)
        self.amostra = amostra
        self.parametros_do_custo = parametros_do_custo or {}
        self.cenarios = montar_cenarios(self.datasets)
        # As linhas de treino de cada cenário, separadas uma vez só.
        self._treino = {}
        for cenario in self.cenarios:
            linhas = np.isin(origem, cenario['treina_com'])
            self._treino[cenario['id']] = (X[linhas], y[linhas])
        self.treinos = 0  # quantos modelos foram treinados por este avaliador

    def _treinar(self, cenario, mascara):
        X, y = self._treino[cenario['id']]
        modelo = modelos.criar(self.nome_do_modelo, self.seed)
        inicio = time.perf_counter()
        modelo.fit(colunas(X, mascara), y)
        self.treinos += 1
        return modelo, time.perf_counter() - inicio

    def _medir(self, modelo, apelido, mascara):
        X_val, y_val, _ = self.validacoes[apelido]
        previsto = modelo.predict(colunas(X_val, mascara)).astype(bool)
        return metricas.calcular(y_val, previsto)

    def desempenho(self, mascara):
        """Erro e métricas do cenário A, com o tempo de inferência e o tamanho do modelo."""
        with modelos.um_processador():
            return self._desempenho(np.asarray(mascara, dtype=bool))

    def generalizacao(self, mascara):
        """Erro e métricas com o dataset não conhecido: um modelo por dataset deixado de fora."""
        with modelos.um_processador():
            return self._generalizacao(np.asarray(mascara, dtype=bool))

    def _desempenho(self, mascara):
        modelo, segundos = self._treinar(self.cenarios[0], mascara)
        medidas = {d: self._medir(modelo, d, mascara) for d in self.datasets}
        saida = _resumir(medidas, self.datasets, sufixo='')
        saida['segundos_de_treino'] = (segundos if self.casas_do_tempo_de_treino is None
                                       else round(segundos, self.casas_do_tempo_de_treino))
        if self.amostra is not None:
            tempo = custo.tempo_de_inferencia(
                modelo, colunas(self.amostra, mascara), **self.parametros_do_custo)
            saida.update(inferencia_mediana_us=tempo['mediana_us'],
                         inferencia_minimo_us=tempo['minimo_us'],
                         inferencia_maximo_us=tempo['maximo_us'])
        saida.update(modelos.descrever(modelo))
        return saida

    def _generalizacao(self, mascara):
        medidas = {}
        for cenario in self.cenarios[1:]:
            modelo, _ = self._treinar(cenario, mascara)
            medidas[cenario['fica_de_fora']] = self._medir(modelo, cenario['fica_de_fora'],
                                                           mascara)
        return _resumir(medidas, self.datasets, sufixo='_nao_conhecido')


def _resumir(medidas, datasets, sufixo):
    """As médias entre os datasets e, de cada dataset, o F1-macro e a matriz de confusão.

    O erro é 1 menos a média simples do F1-macro dos datasets, como na linha de base.
    """
    saida = {}
    for metrica in METRICAS:
        saida[f'{metrica}{sufixo}'] = float(np.mean([medidas[d][metrica] for d in datasets]))
    saida = {f'erro{sufixo}': 1 - saida[f'f1_macro{sufixo}'], **saida}
    for d in datasets:
        saida[f'f1_macro{sufixo}_{d}'] = medidas[d]['f1_macro']
    for d in datasets:
        for contagem in CONTAGENS:
            saida[f'{contagem}{sufixo}_{d}'] = medidas[d][contagem]
    return saida


# --------------------------------------------------------------------------------------
# 3. O NSGA-II
# --------------------------------------------------------------------------------------
class _Problema(ElementwiseProblem):
    """Dois objetivos a minimizar, e uma restrição: a seleção tem pelo menos um atributo."""

    def __init__(self, atributos, objetivos):
        super().__init__(n_var=atributos, n_obj=2, n_ieq_constr=1, xl=0, xu=1, vtype=bool)
        self.objetivos = objetivos
        self.sem_atributo = 0  # quantas vezes a busca propôs uma seleção vazia

    def _evaluate(self, x, out, *args, **kwargs):
        mascara = np.asarray(x, dtype=bool)
        quantos = int(mascara.sum())
        # Restrição do pymoo: viável quando G <= 0. Com zero atributos, G = 1.
        out['G'] = [1 - quantos]
        if quantos == 0:
            # Não há o que treinar. A solução é inviável e nunca entra na fronteira; o valor
            # abaixo só preenche o lugar dos objetivos.
            self.sem_atributo += 1
            out['F'] = [1.0, 0.0]
            return
        out['F'] = [float(v) for v in self.objetivos(mascara)]


class _FimDaGeracao(Callback):
    def __init__(self, avisar):
        super().__init__()
        self.avisar = avisar
        self.ultima = 0  # a última geração que terminou

    def notify(self, algorithm):
        self.ultima = int(algorithm.n_gen)
        if self.avisar is not None:
            self.avisar(self.ultima)


def nsga2(objetivos, atributos, populacao, geracoes, seed, ao_fim_da_geracao=None):
    """Roda o NSGA-II do pymoo sobre máscaras de `atributos` posições.

    `objetivos(mascara)` devolve os dois valores a minimizar. Ela só é chamada para seleções
    com pelo menos um atributo.

    Os operadores são os que a documentação do pymoo usa para variáveis binárias: sorteio
    binário da população inicial, cruzamento de dois pontos e mutação por inversão de bit, sem
    indivíduos repetidos. (Os operadores que a classe NSGA2 traz por padrão são para números
    reais e não servem para máscaras.) Nenhum parâmetro deles é alterado aqui.

    Devolve as máscaras da população final, as que o pymoo dá como resposta (as não dominadas
    da população final), e a descrição do que foi usado.
    """
    problema = _Problema(atributos, objetivos)
    algoritmo = NSGA2(pop_size=populacao, sampling=BinaryRandomSampling(),
                      crossover=TwoPointCrossover(), mutation=BitflipMutation(),
                      eliminate_duplicates=True)
    aviso = _FimDaGeracao(ao_fim_da_geracao)
    resultado = minimize(problema, algoritmo, ('n_gen', geracoes), seed=seed, verbose=False,
                         callback=aviso)
    final = np.asarray(resultado.pop.get('X'), dtype=bool)
    resposta = (np.empty((0, atributos), dtype=bool) if resultado.X is None
                else np.atleast_2d(np.asarray(resultado.X, dtype=bool)))
    return {'populacao_final': [texto_da_mascara(m) for m in final],
            'resposta_do_nsga2': [texto_da_mascara(m) for m in resposta],
            'selecoes_sem_atributo': problema.sem_atributo,
            'geracoes_rodadas': aviso.ultima,
            'operadores': _descrever_operadores(resultado.algorithm, problema)}


# --------------------------------------------------------------------------------------
# 3b. O NSGA-II com a quantidade de atributos fixa (2ª passada)
# --------------------------------------------------------------------------------------
# Com a quantidade fixa, o sorteio binário, o cruzamento de dois pontos e a inversão de bit
# não servem: quase toda seleção que eles geram tem outra quantidade de atributos. Os três
# operadores abaixo mantêm a quantidade. Eles seguem o desenho usual para seleção de
# subconjunto de tamanho fixo: sortear k posições; no cruzamento, manter o que os dois pais
# têm em comum e completar com o que só um deles tem; na mutação, trocar um atributo marcado
# por um não marcado.
class _SorteioDeQuantidadeFixa(Sampling):
    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        X = np.zeros((n_samples, problem.n_var), dtype=bool)
        for linha in X:
            linha[random_state.permutation(problem.n_var)[:problem.quantos]] = True
        return X


class _CruzamentoDeQuantidadeFixa(Crossover):
    """Dois pais, um filho: o que os dois têm em comum, mais sorteados do que só um tem."""

    def __init__(self):
        super().__init__(2, 1)

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        _, cruzamentos, _ = X.shape
        filhos = np.zeros((1, cruzamentos, problem.n_var), dtype=bool)
        for k in range(cruzamentos):
            pai, mae = X[0, k].astype(bool), X[1, k].astype(bool)
            em_comum = pai & mae
            filhos[0, k, em_comum] = True
            faltam = problem.quantos - int(em_comum.sum())
            so_de_um = np.flatnonzero(pai ^ mae)
            filhos[0, k, random_state.permutation(so_de_um)[:faltam]] = True
        return filhos


class _TrocaDeUmAtributo(Mutation):
    """Troca um atributo marcado por um não marcado. A quantidade não muda."""

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        X = np.array(X, dtype=bool)
        for linha in X:
            marcados, livres = np.flatnonzero(linha), np.flatnonzero(~linha)
            if len(marcados) and len(livres):
                linha[random_state.choice(marcados)] = False
                linha[random_state.choice(livres)] = True
        return X


class _ProblemaDeQuantidadeFixa(ElementwiseProblem):
    """Vários objetivos a minimizar; toda seleção tem exatamente `quantos` atributos."""

    def __init__(self, atributos, quantos, numero_de_objetivos, objetivos):
        super().__init__(n_var=atributos, n_obj=numero_de_objetivos, n_ieq_constr=1, xl=0, xu=1,
                         vtype=bool)
        self.quantos = quantos
        self.objetivos = objetivos
        self.com_outra_quantidade = 0  # quantas vezes apareceu uma seleção de outro tamanho

    def _evaluate(self, x, out, *args, **kwargs):
        mascara = np.asarray(x, dtype=bool)
        fora = abs(int(mascara.sum()) - self.quantos)
        out['G'] = [fora]              # viável quando G <= 0: só com a quantidade certa
        if fora:
            # Os operadores mantêm a quantidade, então isto não deve acontecer. Se acontecer,
            # a seleção é inviável, não é treinada e fica contada.
            self.com_outra_quantidade += 1
            out['F'] = [1e9] * self.n_obj
            return
        out['F'] = [float(v) for v in self.objetivos(mascara)]


def nsga2_de_quantidade_fixa(objetivos, atributos, quantos, numero_de_objetivos, populacao,
                             geracoes, seed, ao_fim_da_geracao=None):
    """Roda o NSGA-II do pymoo sobre máscaras com exatamente `quantos` atributos marcados.

    `objetivos(mascara)` devolve os `numero_de_objetivos` valores a minimizar. A população
    inicial, o cruzamento e a mutação mantêm a quantidade de atributos; indivíduos repetidos
    são eliminados, como na 1ª passada.
    """
    problema = _ProblemaDeQuantidadeFixa(atributos, quantos, numero_de_objetivos, objetivos)
    algoritmo = NSGA2(pop_size=populacao, sampling=_SorteioDeQuantidadeFixa(),
                      crossover=_CruzamentoDeQuantidadeFixa(), mutation=_TrocaDeUmAtributo(),
                      eliminate_duplicates=True)
    aviso = _FimDaGeracao(ao_fim_da_geracao)
    resultado = minimize(problema, algoritmo, ('n_gen', geracoes), seed=seed, verbose=False,
                         callback=aviso)
    final = np.asarray(resultado.pop.get('X'), dtype=bool)
    resposta = (np.empty((0, atributos), dtype=bool) if resultado.X is None
                else np.atleast_2d(np.asarray(resultado.X, dtype=bool)))
    return {'populacao_final': [texto_da_mascara(m) for m in final],
            'resposta_do_nsga2': [texto_da_mascara(m) for m in resposta],
            'selecoes_com_outra_quantidade': problema.com_outra_quantidade,
            'geracoes_rodadas': aviso.ultima,
            'operadores': {
                'populacao_inicial': 'sorteio de seleções com a quantidade fixa de atributos',
                'cruzamento': 'o filho fica com os atributos comuns aos dois pais e completa '
                              'a quantidade com sorteados entre os que só um dos pais tem',
                # Lidas dos objetos do pymoo, e não digitadas: são os valores padrão dele.
                'probabilidade_de_cruzamento': _valor(resultado.algorithm.mating.crossover.prob),
                'mutacao': 'troca de um atributo marcado por um não marcado',
                'probabilidade_de_mutar_o_individuo': _valor(
                    resultado.algorithm.mating.mutation.prob),
                'sem_individuos_repetidos': True}}


def _valor(parametro):
    """O número guardado em um parâmetro do pymoo; None se não der para ler."""
    try:
        parametro = getattr(parametro, 'value', parametro)
        return None if parametro is None else float(np.ravel(parametro)[0])
    except Exception:  # a forma de guardar esses valores muda entre versões do pymoo
        return None


def _descrever_operadores(algoritmo, problema):
    """O que o pymoo de fato usou, lido dos objetos. O que não der para ler fica sem valor."""
    def ler(funcao):
        try:
            valor = funcao()
            valor = getattr(valor, 'value', valor)
            return None if valor is None else float(np.ravel(valor)[0])
        except Exception:  # a forma de guardar esses valores muda entre versões do pymoo
            return None

    cruzamento, mutacao = algoritmo.mating.crossover, algoritmo.mating.mutation
    return {
        'populacao_inicial': type(algoritmo.initialization.sampling).__name__,
        'cruzamento': type(cruzamento).__name__,
        'probabilidade_de_cruzamento': ler(lambda: cruzamento.prob),
        'mutacao': type(mutacao).__name__,
        'probabilidade_de_mutar_o_individuo': ler(lambda: mutacao.prob),
        'probabilidade_de_inverter_cada_atributo': ler(
            lambda: mutacao.get_prob_var(problema, size=1)),
        'sem_individuos_repetidos': True,
    }


# --------------------------------------------------------------------------------------
# 4. A fronteira e a regra de escolha
# --------------------------------------------------------------------------------------
def nao_dominadas(pontos):
    """Os índices dos pontos que nenhum outro domina. Todos os objetivos são minimizados.

    Um ponto domina outro quando não é pior em nenhum objetivo e é melhor em pelo menos um.
    Dois pontos iguais não se dominam: os dois ficam.
    """
    pontos = np.asarray(pontos, dtype=float)
    ficam = []
    for i, ponto in enumerate(pontos):
        nao_pior = (pontos <= ponto).all(axis=1)
        melhor_em_algo = (pontos < ponto).any(axis=1)
        if not (nao_pior & melhor_em_algo).any():
            ficam.append(i)
    return ficam


def distancia_ao_ideal(erro, atributos, total_de_atributos):
    """Distância ao ponto ideal (erro 0 e nenhum atributo), com os dois eixos de 0 a 1.

    O erro já vai de 0 a 1. O número de atributos é dividido pelo total de atributos.
    """
    return float(np.hypot(erro, atributos / total_de_atributos))


def escolher(solucoes, total_de_atributos):
    """A solução mais próxima do ponto ideal.

    `solucoes` é uma lista de dicionários com 'erro', 'atributos' e 'ordem'. No empate de
    distância, fica a de menor erro; se ainda empatar, a que a busca avaliou primeiro.
    """
    return min(solucoes, key=lambda s: (
        distancia_ao_ideal(s['erro'], s['atributos'], total_de_atributos), s['erro'],
        s['ordem']))


def hipervolume(pontos, total_de_atributos):
    """HV (hipervolume) de pontos (erro, atributos), com os eixos de 0 a 1 e referência (1, 1).

    É a área dominada pelos pontos, até o pior canto. Vai de 0 a 1 e só cresce quando a
    fronteira melhora. Serve para ver se a busca ainda estava avançando quando parou.
    """
    pontos = sorted({(float(erro), atributos / total_de_atributos) for erro, atributos in pontos})
    area, altura = 0.0, 1.0
    for erro, parte in pontos:
        if parte < altura and erro < 1:
            area += (1 - erro) * (altura - parte)
            altura = parte
    return area
