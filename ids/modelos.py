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
    },
}


def criar(nome, seed):
    """Devolve o modelo pedido, ainda sem treinar."""
    if nome not in MODELOS:
        raise ValueError(f'modelo desconhecido: {nome}. Disponíveis: {", ".join(MODELOS)}')
    return MODELOS[nome]['criar'](seed)


def descrever(modelo):
    """Tamanho do modelo treinado, quando o modelo tem essa informação.

    Para a árvore: profundidade, número de folhas e número de nós. O tamanho afeta o tempo de
    inferência, por isso fica registrado ao lado do custo.
    """
    if hasattr(modelo, 'get_depth') and hasattr(modelo, 'get_n_leaves'):
        return {'profundidade': int(modelo.get_depth()), 'folhas': int(modelo.get_n_leaves()),
                'nos': int(modelo.tree_.node_count)}
    return {}
