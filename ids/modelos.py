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
from sklearn.tree import DecisionTreeClassifier


def _arvore(seed):
    # Configuração padrão do scikit-learn: sem limite de profundidade. A seed fixa o desempate
    # entre divisões de mesma qualidade, para o resultado se repetir.
    return DecisionTreeClassifier(random_state=seed)


MODELOS = {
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

    Para a árvore: profundidade, número de folhas e número de nós. O tamanho afeta o tempo de
    inferência, por isso fica registrado ao lado do custo.
    """
    if hasattr(modelo, 'get_depth') and hasattr(modelo, 'get_n_leaves'):
        return {'profundidade': int(modelo.get_depth()), 'folhas': int(modelo.get_n_leaves()),
                'nos': int(modelo.tree_.node_count)}
    return {}
