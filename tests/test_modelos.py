"""Os classificadores do registro: a árvore, a MLP do experimento e os sete do artigo.

Confere o que os passos seguintes supõem: a MLP tem as camadas certas para a quantidade de
atributos, repete o resultado com a mesma seed, padroniza os atributos só com o treino e não
olha a validação para decidir quando parar. Para os nove classificadores: a configuração é a
da decisão 30, todos usam um processador, nenhum tem peso de classe e o resultado se repete.
"""
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_info

from ids import modelos

NOVOS = ('random_forest', 'extra_trees', 'xgboost', 'lightgbm', 'regressao_logistica', 'lda',
         'knn')


@pytest.fixture(scope='module')
def dados():
    sorteio = np.random.default_rng(7)
    # Três atributos com escalas muito diferentes, como nos datasets (bytes, portas, flags).
    X = sorteio.normal(size=(6000, 3)) * [1, 1e3, 1e6]
    y = (X[:, 0] + X[:, 1] / 1e3 - X[:, 2] / 1e6) > 0
    return X, y


def test_o_registro_tem_os_nove_classificadores():
    assert set(modelos.MODELOS) == {'arvore', 'mlp', *NOVOS}
    for nome in modelos.MODELOS:
        valores = modelos.parametros(nome, 42)
        assert valores
        json.dumps(valores)   # os parâmetros vão para o resumo gravado em JSON
        frase = modelos.frase_dos_parametros(nome, 42)
        # A frase só fala no valor da seed nos classificadores que recebem a seed.
        if nome in modelos.COM_SEED:
            assert '=42' in frase
        else:
            assert 'não usa seed' in frase and '42' not in frase
    assert set(modelos.MODELOS) - set(modelos.COM_SEED) == {'lda', 'knn'}
    # Quem recebe a seed guarda o valor em algum parâmetro; quem não recebe não tem onde.
    for nome in modelos.MODELOS:
        guardam = [chave for chave, valor in modelos.criar(nome, 4242).get_params().items()
                   if chave.split('__')[-1] in ('random_state', 'seed') and valor == 4242]
        assert bool(guardam) == (nome in modelos.COM_SEED), (nome, guardam)


def test_as_configuracoes_dos_sete_novos_sao_as_da_decisao_30():
    floresta = {'n_estimators': 100, 'criterion': 'gini', 'max_depth': None,
                'max_features': 'sqrt', 'class_weight': None, 'n_jobs': 1, 'random_state': 42}
    assert modelos.parametros('random_forest', 42) == {**floresta, 'bootstrap': True}
    assert modelos.parametros('extra_trees', 42) == {**floresta, 'bootstrap': False}
    # XGBoost: taxa de aprendizado e número de estimadores do artigo (0,1 e 100).
    assert modelos.parametros('xgboost', 42) == {
        'booster': 'gbtree', 'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 6,
        'min_child_weight': 1, 'subsample': 1.0, 'colsample_bytree': 1.0, 'n_jobs': 1,
        'random_state': 42}
    assert modelos.parametros('lightgbm', 42) == {
        'boosting_type': 'gbdt', 'n_estimators': 100, 'learning_rate': 0.1, 'num_leaves': 31,
        'max_depth': -1, 'class_weight': None, 'n_jobs': 1, 'random_state': 42}
    assert modelos.parametros('regressao_logistica', 42) == {
        'regressao_logistica__C': 1.0, 'regressao_logistica__solver': 'lbfgs',
        'regressao_logistica__max_iter': 100, 'regressao_logistica__class_weight': None,
        'regressao_logistica__random_state': 42}
    assert modelos.parametros('lda', 42) == {'lda__solver': 'svd', 'lda__shrinkage': None,
                                             'lda__priors': None}
    assert modelos.parametros('knn', 42) == {
        'knn__n_neighbors': 5, 'knn__weights': 'uniform', 'knn__metric': 'minkowski',
        'knn__p': 2, 'knn__algorithm': 'auto', 'knn__n_jobs': 1}


def test_a_regressao_logistica_usa_a_regularizacao_l2():
    # O scikit-learn 1.8 trocou o parâmetro `penalty` por `l1_ratio`: 0 quer dizer só L2.
    todos = modelos.criar('regressao_logistica', 42).get_params()
    assert todos.get('regressao_logistica__l1_ratio', 0) in (0, 0.0, None)
    assert todos.get('regressao_logistica__penalty', 'l2') in ('l2', 'deprecated')


def test_todos_usam_um_processador_e_nenhum_tem_peso_de_classe():
    assert modelos.PROCESSADORES == 1
    for nome in modelos.MODELOS:
        todos = modelos.criar(nome, 42).get_params()
        for chave, valor in todos.items():
            if chave == 'n_jobs' or chave.endswith('__n_jobs'):
                # None, no scikit-learn, também quer dizer um processador.
                assert valor in (1, None), (nome, chave, valor)
            if chave.split('__')[-1] in ('class_weight', 'scale_pos_weight', 'is_unbalance'):
                assert valor in (None, False), (nome, chave, valor)
    # Os que aceitam vários processadores recebem 1 de forma explícita.
    for nome in ('random_forest', 'extra_trees', 'xgboost', 'lightgbm'):
        assert modelos.criar(nome, 42).get_params()['n_jobs'] == 1
    assert modelos.criar('knn', 42).get_params()['knn__n_jobs'] == 1


def test_um_processador_limita_as_bibliotecas_de_calculo_e_desfaz_na_saida():
    antes = [b['num_threads'] for b in threadpool_info()]
    with modelos.um_processador():
        assert all(b['num_threads'] == 1 for b in threadpool_info())
    assert [b['num_threads'] for b in threadpool_info()] == antes


@pytest.mark.parametrize('nome', sorted(modelos.MODELOS))
def test_cada_classificador_aprende_devolve_as_duas_classes_e_se_repete(dados, nome):
    X, y = dados
    um = modelos.criar(nome, 42).fit(X[:4000], y[:4000])
    previsto = np.asarray(um.predict(X[4000:]))
    # O avaliador converte a saída para verdadeiro ou falso; o XGBoost devolve 0 e 1.
    assert set(np.unique(previsto)) <= {0, 1}
    assert (previsto.astype(bool) == y[4000:]).mean() > 0.9
    outro = modelos.criar(nome, 42).fit(X[:4000], y[:4000])
    assert np.array_equal(previsto, np.asarray(outro.predict(X[4000:])))


def test_a_padronizacao_entra_em_quem_faz_contas_com_os_valores_dos_atributos(dados):
    X, y = dados
    for nome in ('regressao_logistica', 'lda', 'knn', 'mlp'):
        modelo = modelos.criar(nome, 42).fit(X[:4000], y[:4000])
        escala = modelo.named_steps['padronizacao']
        # Ajustada só com o que foi passado em fit(): o treino do cenário.
        assert np.allclose(escala.mean_, X[:4000].mean(axis=0))
        assert np.allclose(escala.scale_, X[:4000].std(axis=0))
    # Os classificadores de árvores só comparam valores com limiares: não precisam dela.
    for nome in ('arvore', 'random_forest', 'extra_trees', 'xgboost', 'lightgbm'):
        assert not hasattr(modelos.criar(nome, 42), 'named_steps')


def test_o_lda_classifica_igual_quando_a_escala_dos_atributos_muda(dados):
    X, y = dados
    escala = np.array([1e-3, 7.0, 1e4])
    original = modelos.criar('lda', 42).fit(X[:4000], y[:4000]).predict(X[4000:])
    em_outra_escala = modelos.criar('lda', 42).fit(X[:4000] * escala,
                                                  y[:4000]).predict(X[4000:] * escala)
    assert np.array_equal(original, em_outra_escala)


def test_sem_a_padronizacao_o_knn_mudaria_com_a_escala(dados):
    # É o motivo de a padronização estar no kNN: com ela, a escala não muda os vizinhos.
    X, y = dados
    escala = np.array([1e-3, 7.0, 1e4])
    com = modelos.criar('knn', 42)
    original = com.fit(X[:4000], y[:4000]).predict(X[4000:])
    em_outra_escala = modelos.criar('knn', 42).fit(X[:4000] * escala,
                                                  y[:4000]).predict(X[4000:] * escala)
    assert (original == em_outra_escala).mean() > 0.999
    so_o_knn = com.named_steps['knn']
    cru = type(so_o_knn)(**so_o_knn.get_params()).fit(X[:4000], y[:4000]).predict(X[4000:])
    cru_em_outra_escala = type(so_o_knn)(**so_o_knn.get_params()).fit(
        X[:4000] * escala, y[:4000]).predict(X[4000:] * escala)
    assert (cru == cru_em_outra_escala).mean() < 0.999


def test_o_tamanho_informado_por_cada_classificador_novo(dados):
    X, y = dados
    def tamanho(nome):
        return modelos.descrever(modelos.criar(nome, 42).fit(X[:4000], y[:4000]))
    for nome in ('random_forest', 'extra_trees'):
        modelo = modelos.criar(nome, 42).fit(X[:4000], y[:4000])
        assert modelos.descrever(modelo) == {
            'arvores': 100, 'nos': sum(a.tree_.node_count for a in modelo.estimators_),
            'profundidade': max(a.get_depth() for a in modelo.estimators_)}
    xgboost = modelos.criar('xgboost', 42).fit(X[:4000], y[:4000])
    tabela = xgboost.get_booster().trees_to_dataframe()
    assert modelos.descrever(xgboost) == {'arvores': 100,
                                          'folhas': int((tabela['Feature'] == 'Leaf').sum())}
    lightgbm = tamanho('lightgbm')
    assert lightgbm['arvores'] == 100 and 100 <= lightgbm['folhas'] <= 100 * 31
    iteracoes = tamanho('regressao_logistica')['iteracoes']
    assert 1 <= iteracoes <= 100
    assert tamanho('knn') == {'registros_guardados': 4000}
    assert tamanho('lda') == {}


def test_o_limite_alcanca_as_bibliotecas_do_xgboost_e_do_lightgbm_ja_na_primeira_vez():
    """Em um processo novo, o primeiro `with um_processador()` já limita os dois pacotes.

    O limite só alcança bibliotecas já carregadas. O XGBoost e o LightGBM são importados
    dentro das funções que criam os modelos; por isso um_processador() os carrega antes.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path
    if (os.cpu_count() or 1) < 2:
        pytest.skip('com um processador não há o que limitar')
    programa = (
        'import json, sys\n'
        'from threadpoolctl import threadpool_info\n'
        'from ids import modelos\n'
        "assert 'xgboost' not in sys.modules and 'lightgbm' not in sys.modules\n"
        'with modelos.um_processador():\n'
        "    modelos.criar('xgboost', 42); modelos.criar('lightgbm', 42)\n"
        "    print(json.dumps([[b['filepath'], b['num_threads']] for b in threadpool_info()]))\n")
    # Sem as variáveis que já deixariam tudo em um processador antes do limite.
    ambiente = {k: v for k, v in os.environ.items()
                if k not in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    saida = subprocess.run([sys.executable, '-c', programa], capture_output=True, text=True,
                           cwd=Path(modelos.__file__).resolve().parents[1], env=ambiente)
    assert saida.returncode == 0, saida.stderr
    bibliotecas = json.loads(saida.stdout.strip().splitlines()[-1])
    # As do scikit-learn, do XGBoost e do LightGBM estão carregadas, e todas em 1.
    assert len(bibliotecas) >= 3
    assert all(quantas == 1 for _, quantas in bibliotecas), bibliotecas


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


def test_o_avaliador_mede_tudo_com_um_processador(monkeypatch):
    """Treino, classificação da validação e medida da inferência: tudo dentro do limite."""
    from sklearn.tree import DecisionTreeClassifier

    from ids import selecao

    vistos = {'treino': [], 'classificacao': []}

    class Espiao(DecisionTreeClassifier):
        def fit(self, X, y):
            vistos['treino'].append(max(b['num_threads'] for b in threadpool_info()))
            return super().fit(X, y)

        def predict(self, X):
            vistos['classificacao'].append(max(b['num_threads'] for b in threadpool_info()))
            return super().predict(X)

    monkeypatch.setitem(modelos.MODELOS, 'espiao', {'titulo': 'Espião', 'configuracao': '',
                                                   'criar': lambda seed: Espiao(random_state=seed)})
    sorteio = np.random.default_rng(11)
    datasets = ('A', 'B', 'C')

    def parte(n):
        X = sorteio.normal(size=(n, 4)).astype(np.float32)
        return X, X[:, 0] + X[:, 1] > 0

    X, y = parte(900)
    origem = np.repeat(datasets, 300)
    validacoes = {d: (*parte(120), None) for d in datasets}
    amostra = np.concatenate([validacoes[d][0][:40] for d in datasets])
    avaliador = selecao.Avaliador('espiao', 42, (X, y, None, origem), validacoes, amostra,
                                  {'lote': 32, 'aquecimentos': 1, 'repeticoes': 2})
    mascara = np.array([True, True, False, True])
    assert 0 <= avaliador.desempenho(mascara)['erro'] <= 1
    assert 0 <= avaliador.generalizacao(mascara)['erro_nao_conhecido'] <= 1
    # Um treino do cenário A e um de cada cenário que deixa um dataset de fora.
    assert len(vistos['treino']) == 4 and set(vistos['treino']) == {1}
    # A validação dos três datasets, a medida da inferência e a dos cenários B, C e D.
    assert len(vistos['classificacao']) > 6 and set(vistos['classificacao']) == {1}


@pytest.mark.parametrize('nome', sorted(modelos.MODELOS))
def test_nenhum_classificador_estoura_com_valores_enormes_em_precisao_simples(nome):
    """Dados em precisão simples com um atributo de valores na casa de 1e20, como há nos datasets.

    O quadrado desses valores não cabe na precisão simples. Sem a padronização, o LDA do
    scikit-learn avisa do estouro, ignora o atributo e dá erro quando a seleção só tem ele.
    O teste compara cada classificador com ele mesmo treinado nos mesmos dados em escala
    pequena: se o valor enorme não atrapalha, as duas classificações são as mesmas.
    """
    import warnings
    sorteio = np.random.default_rng(0)
    y = sorteio.random(20000) > .5
    pequeno = sorteio.random(20000) * (1 + y)          # o único atributo com informação
    enorme = (pequeno * 1e20).astype(np.float32)
    assert float(enorme.max()) > np.sqrt(float(np.finfo(np.float32).max))
    comum = sorteio.normal(size=20000).astype(np.float32)
    pequeno = pequeno.astype(np.float32)
    for X, X_em_escala_pequena in ((enorme[:, None], pequeno[:, None]),
                                   (np.column_stack([comum, enorme]),
                                    np.column_stack([comum, pequeno]))):
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)   # um estouro vira erro no teste
            previsto = np.asarray(modelos.criar(nome, 42).fit(X, y).predict(X)).astype(bool)
        esperado = np.asarray(modelos.criar(nome, 42).fit(X_em_escala_pequena, y).predict(
            X_em_escala_pequena)).astype(bool)
        assert (previsto == esperado).mean() > 0.99, nome
        if nome != 'mlp':
            # Quem ignora o atributo enorme fica perto de 0,5. A MLP fica de fora desta
            # conferência: com um atributo ela tem 2 neurônios por camada e pode não aprender,
            # em qualquer escala.
            assert (previsto == y).mean() > 0.6, nome
