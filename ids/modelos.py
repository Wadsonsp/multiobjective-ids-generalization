"""Classificadores do projeto, criados sempre pelo mesmo ponto de entrada.

O classificador é uma peça trocável: os passos pedem o modelo pelo nome e só usam dele
`fit(X, y)` e `predict(X)`. Os dados, os cenários, as métricas e os gráficos não mudam quando
o modelo muda. Assim, a comparação entre classificadores usa exatamente a mesma régua.

Para acrescentar um classificador:
  1. escreva uma função que recebe a seed e devolve o modelo, ainda sem treinar;
  2. registre a função em MODELOS, com um nome curto e a descrição da configuração.

Um modelo que precisa de preparação dos atributos (uma MLP precisa de normalização) deve vir
dentro de um Pipeline do scikit-learn. A preparação é então ajustada só com o treino de cada
cenário, e nunca com a validação ou o teste.

Regras iguais para todos os classificadores (decisão 30 do ORIENTACOES.md):
  - um processador: o custo é tempo medido, e um classificador que usasse vários processadores
    pareceria mais barato do que é. Random Forest, Extra Trees, XGBoost, LightGBM e kNN
    recebem n_jobs=PROCESSADORES (na regressão logística o n_jobs não tem mais efeito desde o
    scikit-learn 1.8). Além disso, a medida roda dentro de um_processador(), que limita as
    bibliotecas de cálculo: é esse limite que segura a MLP, a regressão logística e o LDA;
  - sem peso por classe: o treino já é balanceado (Passo 4), então os pesos seriam 1;
  - todo classificador que aceita uma seed recebe a do projeto. O LDA e o kNN não aceitam,
    porque não fazem sorteio.
"""
import importlib
import warnings

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

PROCESSADORES = 1
PACOTES_COM_BIBLIOTECA_PROPRIA = ('xgboost', 'lightgbm')


def um_processador():
    """Contexto que limita as bibliotecas de cálculo a um processador.

    Uso: `with um_processador(): modelo.fit(X, y)`. O limite vale para as bibliotecas de
    álgebra (BLAS) e de laços paralelos (OpenMP) que já estão carregadas, e é desfeito na
    saída. O XGBoost e o LightGBM trazem a sua própria biblioteca de laços paralelos; por
    isso os dois são carregados aqui, antes de o limite ser criado, quando estão instalados.
    """
    for pacote in PACOTES_COM_BIBLIOTECA_PROPRIA:
        try:
            importlib.import_module(pacote)
        except ImportError:
            pass
    return threadpool_limits(limits=PROCESSADORES)


def _arvore(seed):
    # Configuração padrão do scikit-learn: sem limite de profundidade. A seed fixa o desempate
    # entre divisões de mesma qualidade, para o resultado se repetir.
    return DecisionTreeClassifier(random_state=seed)


class MLPDoExperimento(ClassifierMixin, BaseEstimator):
    """A MLP do experimento preliminar: camadas escondidas de 2k neurônios, com k atributos.

    A arquitetura é k → 2k → 2k → 2k → classes, com ReLU e Adam. O tamanho das camadas depende
    do número de atributos de entrada, que só é conhecido no treino; por isso a rede é montada
    dentro de fit().

    O que entra no tempo: o tempo de treino inclui a padronização e a nota de cada época na
    parte separada para a parada; o tempo de inferência inclui a padronização, que a MLP
    precisa também em operação.

    As principais diferenças em relação ao experimento preliminar, e por quê:
      - a parada antecipada usa uma parte do próprio treino (10 %), separada pelo
        scikit-learn, e não a validação. Aqui a validação é a régua dos objetivos da busca, e
        usá-la também para decidir quando parar o treino a contaminaria;
      - a parada olha a acurácia nessa parte, que é o que o scikit-learn oferece, e não o F1.
        Como o treino é balanceado, as duas medidas ficam próximas;
      - por causa dessa separação, a MLP aprende com 90 % do treino, e a árvore, com 100 %;
      - não há peso por classe: o treino já é balanceado (Passo 4), então os pesos seriam 1;
      - o embaralhamento de cada época é o do scikit-learn, e fica guardada a rede da época de
        melhor nota, qualquer que seja o tamanho da melhora.
    """

    def __init__(self, camadas=3, multiplicador=2, ativacao='relu', taxa_de_aprendizado=0.001,
                 alpha=0.0001, lote=1024, epocas_maximas=30, paciencia=5, min_delta=0.0001,
                 parte_para_a_parada=0.1, seed=42):
        self.camadas = camadas
        self.multiplicador = multiplicador
        self.ativacao = ativacao
        self.taxa_de_aprendizado = taxa_de_aprendizado
        self.alpha = alpha
        self.lote = lote
        self.epocas_maximas = epocas_maximas
        self.paciencia = paciencia
        self.min_delta = min_delta
        self.parte_para_a_parada = parte_para_a_parada
        self.seed = seed

    def fit(self, X, y):
        neuronios = self.multiplicador * X.shape[1]
        self.rede_ = MLPClassifier(
            hidden_layer_sizes=(neuronios,) * self.camadas, activation=self.ativacao,
            solver='adam', learning_rate_init=self.taxa_de_aprendizado, alpha=self.alpha,
            batch_size=self.lote, max_iter=self.epocas_maximas, early_stopping=True,
            # O scikit-learn para quando as épocas sem melhora PASSAM de n_iter_no_change.
            # Com paciencia − 1, o treino para depois de `paciencia` épocas sem melhora.
            validation_fraction=self.parte_para_a_parada,
            n_iter_no_change=self.paciencia - 1,
            tol=self.min_delta, random_state=self.seed)
        with warnings.catch_warnings():
            # Chegar ao máximo de épocas sem a parada antecipada não é erro: é o limite pedido.
            warnings.simplefilter('ignore', ConvergenceWarning)
            self.rede_.fit(X, y)
        self.classes_ = self.rede_.classes_
        return self

    def predict(self, X):
        return self.rede_.predict(X)


def _mlp(seed):
    # A padronização vai dentro do Pipeline: é ajustada só com o treino de cada cenário.
    return Pipeline([('padronizacao', StandardScaler()), ('mlp', MLPDoExperimento(seed=seed))])


# Os sete classificadores abaixo são os do artigo do IWCMC 2026, com as configurações do
# código de junho de 2026 deste repositório (Modulos/classificadores.py, commit dc59860) e os
# quatro ajustes da decisão 30: taxa de aprendizado do XGBoost, um processador, sem peso por
# classe e padronização na regressão logística, no LDA e no kNN.
def _random_forest(seed):
    return RandomForestClassifier(n_estimators=100, criterion='gini', max_depth=None,
                                  max_features='sqrt', n_jobs=PROCESSADORES, random_state=seed)


def _extra_trees(seed):
    return ExtraTreesClassifier(n_estimators=100, criterion='gini', max_depth=None,
                                max_features='sqrt', n_jobs=PROCESSADORES, random_state=seed)


def _xgboost(seed):
    # Importado aqui para o projeto funcionar sem o XGBoost quando ele não é usado.
    from xgboost import XGBClassifier
    # Taxa de aprendizado de 0,1 e 100 estimadores, como no artigo. O código de junho usava
    # 0,3, que é o padrão da biblioteca, e não definia o número de estimadores.
    return XGBClassifier(booster='gbtree', n_estimators=100, learning_rate=0.1, max_depth=6,
                         min_child_weight=1, subsample=1.0, colsample_bytree=1.0,
                         n_jobs=PROCESSADORES, random_state=seed)


def _lightgbm(seed):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(boosting_type='gbdt', n_estimators=100, learning_rate=0.1,
                          num_leaves=31, max_depth=-1, n_jobs=PROCESSADORES, random_state=seed,
                          verbose=-1)


def _regressao_logistica(seed):
    # Regularização L2, que é o padrão do scikit-learn. O parâmetro `penalty` do código de
    # junho não é passado porque o scikit-learn 1.8 o marcou para remoção; o modelo é o mesmo.
    # A padronização vai dentro do Pipeline, como na MLP: sem ela, a penalidade L2 e a
    # convergência dependeriam da unidade de cada atributo.
    return Pipeline([('padronizacao', StandardScaler()),
                     ('regressao_logistica', LogisticRegression(C=1.0, solver='lbfgs',
                                                                max_iter=100,
                                                                random_state=seed))])


def _lda(seed):
    # Sem sorteio: a seed é recebida só para a função ter a mesma forma das outras.
    # Em teoria, mudar a escala dos atributos não muda a classificação do LDA. Na prática, os
    # dados do projeto são de precisão simples e têm atributos com valores enormes: sem a
    # padronização, o quadrado desses valores estoura dentro do LDA, que então ignora o
    # atributo sem avisar, ou dá erro quando a seleção só tem atributos assim. A padronização
    # do scikit-learn faz essa conta em precisão dupla e entrega valores pequenos.
    return Pipeline([('padronizacao', StandardScaler()),
                     ('lda', LinearDiscriminantAnalysis(solver='svd'))])


def _knn(seed):
    # Sem sorteio. A distância euclidiana soma os atributos, então a padronização é
    # necessária: sem ela, o atributo de maior escala pesaria mais na escolha dos vizinhos.
    return Pipeline([('padronizacao', StandardScaler()),
                     ('knn', KNeighborsClassifier(n_neighbors=5, weights='uniform',
                                                  metric='minkowski', p=2,
                                                  n_jobs=PROCESSADORES))])


MODELOS = {
    'mlp': {
        'titulo': 'MLP',
        'configuracao': 'MLPClassifier do scikit-learn com três camadas escondidas de 2k '
                        'neurônios (k é o número de atributos), ReLU, Adam, atributos '
                        'padronizados',
        'criar': _mlp,
        'parametros': ('mlp__camadas', 'mlp__multiplicador', 'mlp__ativacao',
                       'mlp__taxa_de_aprendizado', 'mlp__alpha', 'mlp__lote',
                       'mlp__epocas_maximas', 'mlp__paciencia', 'mlp__min_delta',
                       'mlp__parte_para_a_parada', 'mlp__seed'),
        'frase': 'Na MLP foram usados os parâmetros do experimento preliminar: três camadas '
                 'escondidas de 2k neurônios (k é o número de atributos), ReLU, Adam, taxa de '
                 'aprendizado de 0,001, lotes de 1.024 registros e até 30 épocas, com parada '
                 'antecipada depois de 5 épocas sem melhora. Seed teve o valor fixado ={seed}.',
    },
    'arvore': {
        'titulo': 'Árvore de decisão',
        'configuracao': 'DecisionTreeClassifier do scikit-learn, configuração padrão, sem limite '
                        'de profundidade',
        'criar': _arvore,
        # Os parâmetros que definem a árvore, na ordem em que aparecem nos títulos e na nota.
        'parametros': ('criterion', 'splitter', 'max_depth', 'min_samples_split',
                       'min_samples_leaf', 'max_features', 'class_weight', 'ccp_alpha',
                       'random_state'),
        # Frase que vai no título do gráfico da linha de base. Um teste confere que ela diz o
        # mesmo que os parâmetros lidos do modelo.
        'frase': 'Nas configurações da árvore de decisão foram usados os padrões do '
                 'scikit-learn: divisão pelo índice de Gini, sem limite de profundidade, sem '
                 'poda e sem peso de classe. Seed teve o valor fixado ={seed}.',
    },
    'random_forest': {
        'titulo': 'Random Forest',
        'configuracao': 'RandomForestClassifier do scikit-learn com 100 árvores, índice de '
                        'Gini, sem limite de profundidade, um processador',
        'criar': _random_forest,
        'parametros': ('n_estimators', 'criterion', 'max_depth', 'max_features', 'bootstrap',
                       'class_weight', 'n_jobs', 'random_state'),
        'frase': 'Na Random Forest foram usadas 100 árvores, divisão pelo índice de Gini, sem '
                 'limite de profundidade, raiz quadrada do número de atributos em cada divisão, '
                 'sem peso de classe e um processador. Seed teve o valor fixado ={seed}.',
    },
    'extra_trees': {
        'titulo': 'Extra Trees',
        'configuracao': 'ExtraTreesClassifier do scikit-learn com 100 árvores, índice de Gini, '
                        'sem limite de profundidade, um processador',
        'criar': _extra_trees,
        'parametros': ('n_estimators', 'criterion', 'max_depth', 'max_features', 'bootstrap',
                       'class_weight', 'n_jobs', 'random_state'),
        'frase': 'Nas Extra Trees foram usadas 100 árvores, divisão pelo índice de Gini, sem '
                 'limite de profundidade, raiz quadrada do número de atributos em cada divisão, '
                 'sem peso de classe e um processador. Seed teve o valor fixado ={seed}.',
    },
    'xgboost': {
        'titulo': 'XGBoost',
        'configuracao': 'XGBClassifier do XGBoost com 100 estimadores, taxa de aprendizado de '
                        '0,1, profundidade máxima 6, um processador',
        'criar': _xgboost,
        'parametros': ('booster', 'n_estimators', 'learning_rate', 'max_depth',
                       'min_child_weight', 'subsample', 'colsample_bytree', 'n_jobs',
                       'random_state'),
        'frase': 'No XGBoost foram usados 100 estimadores, taxa de aprendizado de 0,1, '
                 'profundidade máxima 6, sem peso de classe e um processador. Seed teve o valor '
                 'fixado ={seed}.',
    },
    'lightgbm': {
        'titulo': 'LightGBM',
        'configuracao': 'LGBMClassifier do LightGBM com 100 estimadores, taxa de aprendizado de '
                        '0,1, até 31 folhas por árvore, um processador',
        'criar': _lightgbm,
        'parametros': ('boosting_type', 'n_estimators', 'learning_rate', 'num_leaves',
                       'max_depth', 'class_weight', 'n_jobs', 'random_state'),
        'frase': 'No LightGBM foram usados 100 estimadores, taxa de aprendizado de 0,1, até 31 '
                 'folhas por árvore, sem limite de profundidade, sem peso de classe e um '
                 'processador. Seed teve o valor fixado ={seed}.',
    },
    'regressao_logistica': {
        'titulo': 'Regressão logística',
        'configuracao': 'LogisticRegression do scikit-learn com regularização L2, C = 1, LBFGS, '
                        'até 100 iterações, atributos padronizados',
        'criar': _regressao_logistica,
        'parametros': ('regressao_logistica__C', 'regressao_logistica__solver',
                       'regressao_logistica__max_iter', 'regressao_logistica__class_weight',
                       'regressao_logistica__random_state'),
        'frase': 'Na regressão logística foram usados regularização L2 com C = 1, o método '
                 'LBFGS, até 100 iterações, atributos padronizados e nenhum peso de classe. '
                 'Seed teve o valor fixado ={seed}.',
    },
    'lda': {
        'titulo': 'LDA',
        'configuracao': 'LinearDiscriminantAnalysis do scikit-learn com o método SVD, atributos '
                        'padronizados',
        'criar': _lda,
        'parametros': ('lda__solver', 'lda__shrinkage', 'lda__priors'),
        'frase': 'No LDA foram usados o método SVD, sem encolhimento, e atributos padronizados. '
                 'O LDA não faz sorteio, então não usa seed.',
    },
    'knn': {
        'titulo': 'kNN',
        'configuracao': 'KNeighborsClassifier do scikit-learn com 5 vizinhos, distância '
                        'euclidiana, pesos iguais, atributos padronizados, um processador',
        'criar': _knn,
        'parametros': ('knn__n_neighbors', 'knn__weights', 'knn__metric', 'knn__p',
                       'knn__algorithm', 'knn__n_jobs'),
        'frase': 'No kNN foram usados 5 vizinhos, distância euclidiana, pesos iguais, atributos '
                 'padronizados e um processador. O kNN não faz sorteio, então não usa seed.',
    },
}

# Os classificadores que recebem a seed do projeto. O LDA e o kNN não aceitam seed.
COM_SEED = ('mlp', 'arvore', 'random_forest', 'extra_trees', 'xgboost', 'lightgbm',
               'regressao_logistica')


def criar(nome, seed):
    """Devolve o modelo pedido, ainda sem treinar."""
    if nome not in MODELOS:
        raise ValueError(f'modelo desconhecido: {nome}. Disponíveis: {", ".join(MODELOS)}')
    return MODELOS[nome]['criar'](seed)


def parametros(nome, seed):
    """Os parâmetros do modelo, lidos do próprio objeto, e não digitados.

    Os valores vêm de `get_params()` do modelo criado por este módulo. Assim o título de um
    gráfico e a nota mostram o que o código de fato usa, inclusive os padrões do scikit-learn.
    """
    todos = criar(nome, seed).get_params()
    return {chave: todos[chave] for chave in MODELOS[nome].get('parametros', sorted(todos))}


def frase_dos_parametros(nome, seed):
    """A configuração do modelo em uma frase, para o título de um gráfico."""
    return MODELOS[nome]['frase'].format(seed=seed)


def descrever_parametros(valores):
    """{'max_depth': None, 'ccp_alpha': 0.0} -> 'max_depth=None, ccp_alpha=0.0'."""
    return ', '.join(f'{chave}={valor}' for chave, valor in valores.items())


def descrever(modelo):
    """Tamanho do modelo treinado, quando o modelo tem essa informação.

    Para a árvore: profundidade, número de folhas e número de nós. Para a MLP: neurônios por
    camada, número de pesos, épocas de treino e a época de melhor nota. Para Random Forest e
    Extra Trees: número de árvores, soma dos nós e a maior profundidade. Para XGBoost e
    LightGBM: número de árvores e soma das folhas. Para a regressão logística: iterações
    usadas (100 quer dizer que parou no limite). Para o kNN: registros guardados, que são o
    modelo. O LDA não tem tamanho que varie. O tamanho afeta o tempo de inferência e o de
    treino, por isso fica registrado ao lado do custo.
    """
    if hasattr(modelo, 'get_depth') and hasattr(modelo, 'get_n_leaves'):
        return {'profundidade': int(modelo.get_depth()), 'folhas': int(modelo.get_n_leaves()),
                'nos': int(modelo.tree_.node_count)}
    rede = getattr(getattr(modelo, 'named_steps', {}).get('mlp'), 'rede_', None)
    if rede is not None:
        # Para a MLP: o tamanho das camadas, os pesos da rede e as épocas que o treino usou.
        return {'neuronios_por_camada': int(rede.hidden_layer_sizes[0]),
                'pesos_da_mlp': int(sum(c.size for c in rede.coefs_)
                                    + sum(i.size for i in rede.intercepts_)),
                'epocas': int(rede.n_iter_),
                'melhor_epoca': int(np.argmax(rede.validation_scores_)) + 1}
    if isinstance(modelo, (RandomForestClassifier, ExtraTreesClassifier)):
        return {'arvores': len(modelo.estimators_),
                'nos': int(sum(a.tree_.node_count for a in modelo.estimators_)),
                'profundidade': int(max(a.get_depth() for a in modelo.estimators_))}
    if type(modelo).__name__ == 'XGBClassifier':
        # Cada árvore vem descrita em texto, um nó por linha; as folhas têm "leaf=".
        arvores = modelo.get_booster().get_dump()
        return {'arvores': len(arvores),
                'folhas': int(sum(texto.count('leaf=') for texto in arvores))}
    if type(modelo).__name__ == 'LGBMClassifier':
        arvores = modelo.booster_.dump_model()['tree_info']
        return {'arvores': len(arvores),
                'folhas': int(sum(a['num_leaves'] for a in arvores))}
    passos = getattr(modelo, 'named_steps', {})
    if 'regressao_logistica' in passos:
        return {'iteracoes': int(passos['regressao_logistica'].n_iter_[0])}
    if 'knn' in passos:
        return {'registros_guardados': int(passos['knn'].n_samples_fit_)}
    return {}
