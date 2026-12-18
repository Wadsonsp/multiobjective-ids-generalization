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
"""
import warnings

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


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
}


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
    camada, número de pesos, épocas de treino e a época de melhor nota. O tamanho afeta o tempo de inferência e o de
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
    return {}
