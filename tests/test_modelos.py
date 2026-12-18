"""Os classificadores do registro: a árvore e a MLP do experimento.

Confere o que os passos seguintes supõem: a MLP tem as camadas certas para a quantidade de
atributos, repete o resultado com a mesma seed, padroniza os atributos só com o treino e não
olha a validação para decidir quando parar.
"""
import numpy as np
import pytest

from ids import modelos


@pytest.fixture(scope='module')
def dados():
    sorteio = np.random.default_rng(7)
    # Três atributos com escalas muito diferentes, como nos datasets (bytes, portas, flags).
    X = sorteio.normal(size=(6000, 3)) * [1, 1e3, 1e6]
    y = (X[:, 0] + X[:, 1] / 1e3 - X[:, 2] / 1e6) > 0
    return X, y


def test_o_registro_tem_a_arvore_e_a_mlp():
    assert set(modelos.MODELOS) == {'arvore', 'mlp'}
    for nome in modelos.MODELOS:
        assert modelos.parametros(nome, 42)
        assert '=42' in modelos.frase_dos_parametros(nome, 42)


def test_os_parametros_da_mlp_sao_os_do_experimento():
    assert modelos.parametros('mlp', 42) == {
        'mlp__camadas': 3, 'mlp__multiplicador': 2, 'mlp__ativacao': 'relu',
        'mlp__taxa_de_aprendizado': 0.001, 'mlp__alpha': 0.0001, 'mlp__lote': 1024,
        'mlp__epocas_maximas': 30, 'mlp__paciencia': 5, 'mlp__min_delta': 0.0001,
        'mlp__parte_para_a_parada': 0.1, 'mlp__seed': 42}


@pytest.mark.parametrize('atributos', [1, 3, 5])
def test_a_mlp_tem_tres_camadas_de_2k_neuronios(dados, atributos):
    X, y = dados
    sorteio = np.random.default_rng(1)
    X = np.hstack([X, sorteio.normal(size=(len(X), 2))])[:, :atributos]
    modelo = modelos.criar('mlp', 42).fit(X, y)
    rede = modelo.named_steps['mlp'].rede_
    assert rede.hidden_layer_sizes == (2 * atributos,) * 3
    assert [c.shape for c in rede.coefs_] == [
        (atributos, 2 * atributos), (2 * atributos, 2 * atributos),
        (2 * atributos, 2 * atributos), (2 * atributos, 1)]
    assert rede.activation == 'relu' and rede.solver == 'adam'
    assert rede.batch_size == 1024 and rede.max_iter == 30 and rede.n_iter_ <= 30
    descricao = modelos.descrever(modelo)
    k = atributos
    # pesos e vieses, contados à mão: k→2k, 2k→2k, 2k→2k, 2k→1
    assert descricao == {'neuronios_por_camada': 2 * k,
                         'pesos_da_mlp': (k * 2 * k + 2 * k) + 2 * (2 * k * 2 * k + 2 * k)
                         + (2 * k + 1),
                         'epocas': rede.n_iter_,
                         'melhor_epoca': int(np.argmax(rede.validation_scores_)) + 1}


def test_a_mlp_repete_o_resultado_com_a_mesma_seed_e_muda_com_outra(dados):
    X, y = dados
    uma = modelos.criar('mlp', 42).fit(X, y)
    outra = modelos.criar('mlp', 42).fit(X, y)
    for a, b in zip(uma.named_steps['mlp'].rede_.coefs_, outra.named_steps['mlp'].rede_.coefs_):
        assert np.array_equal(a, b)
    diferente = modelos.criar('mlp', 7).fit(X, y)
    assert not np.array_equal(uma.named_steps['mlp'].rede_.coefs_[0],
                              diferente.named_steps['mlp'].rede_.coefs_[0])


def test_a_padronizacao_usa_so_o_treino(dados):
    X, y = dados
    modelo = modelos.criar('mlp', 42).fit(X[:4000], y[:4000])
    escala = modelo.named_steps['padronizacao']
    assert np.allclose(escala.mean_, X[:4000].mean(axis=0))
    assert np.allclose(escala.scale_, X[:4000].std(axis=0))
    # Prever outros dados não muda a padronização nem a rede.
    antes = (escala.mean_.copy(), modelo.named_steps['mlp'].rede_.coefs_[0].copy())
    modelo.predict(X[4000:] * 50)
    assert np.array_equal(antes[0], escala.mean_)
    assert np.array_equal(antes[1], modelo.named_steps['mlp'].rede_.coefs_[0])


def test_a_parada_antecipada_usa_uma_parte_do_treino_e_nao_a_validacao(dados):
    X, y = dados
    rede = modelos.criar('mlp', 42).fit(X, y).named_steps['mlp'].rede_
    assert rede.early_stopping is True and rede.validation_fraction == 0.1
    assert rede.tol == 0.0001
    # Uma nota de validação interna por época: a rede só viu o que recebeu em fit().
    assert len(rede.validation_scores_) == rede.n_iter_


def test_a_mlp_para_depois_de_5_epocas_sem_melhora_e_guarda_a_melhor():
    # Rótulos ao acaso: não há o que aprender, então a nota da parte interna para de subir.
    sorteio = np.random.default_rng(3)
    X, y = sorteio.normal(size=(20000, 3)), sorteio.random(20000) > .5
    modelo = modelos.criar('mlp', 42).fit(X, y)
    rede = modelo.named_steps['mlp'].rede_
    notas = np.array(rede.validation_scores_)
    assert rede.n_iter_ < 30                      # parou antes do limite de épocas
    # A última melhora de pelo menos 0,0001 ficou exatamente 5 épocas antes do fim.
    melhor_ate_aqui, ultima_melhora = -np.inf, 0
    for epoca, nota in enumerate(notas, start=1):
        if nota > melhor_ate_aqui + 0.0001:
            ultima_melhora = epoca
        melhor_ate_aqui = max(melhor_ate_aqui, nota)
    assert rede.n_iter_ - ultima_melhora == 5
    # Fica a rede da época de melhor nota, e não a da última.
    assert rede.best_validation_score_ == notas.max()
    assert modelos.descrever(modelo)['melhor_epoca'] == int(np.argmax(notas)) + 1


def test_a_mlp_e_um_classificador_para_o_scikit_learn(dados):
    from sklearn.base import clone, is_classifier
    modelo = modelos.criar('mlp', 42)
    assert is_classifier(modelo) and is_classifier(modelo.named_steps['mlp'])
    assert clone(modelo).get_params()['mlp__seed'] == 42


def test_a_mlp_aprende_e_devolve_as_classes_do_treino(dados):
    X, y = dados
    modelo = modelos.criar('mlp', 42).fit(X[:4000], y[:4000])
    previsto = modelo.predict(X[4000:])
    assert previsto.dtype == bool and set(np.unique(previsto)) <= {False, True}
    assert (previsto == y[4000:]).mean() > 0.9


def test_a_arvore_continua_a_mesma():
    assert modelos.parametros('arvore', 42)['random_state'] == 42
    assert modelos.parametros('arvore', 42)['max_depth'] is None
