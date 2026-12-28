"""Passo 7: NSGA-II, 2ª passada. Com 3 atributos, quais seleções são ótimas nos três objetivos?

A quantidade de atributos é fixa: a da linha de base, que é a solução escolhida no Passo 6
(a árvore de decisão com 3 atributos). A busca procura, entre as seleções dessa quantidade, as
que são ótimas em três objetivos, todos a minimizar e todos medidos na validação:

    erro de desempenho      1 − F1-macro com o dataset conhecido (cenário A)
    erro de generalização   1 − F1-macro com o dataset não conhecido (cenários B, C e D)
    custo                   raiz de (tempo de treino ÷ o da linha de base) × (tempo de
                            inferência ÷ o da linha de base); a linha de base tem custo 1

A busca roda uma vez para cada classificador (--modelo arvore, --modelo mlp e os outros de
ids/modelos.py). Todas usam os mesmos dados, a mesma seed, os mesmos operadores e os mesmos
tempos da linha de base, que são medidos uma vez e gravados em
resultados/p07_linha_de_base.json.

Se a medida completa (medida_completa.py) já mediu todas as seleções do classificador, a
busca usa essas medidas e não mede nenhuma seleção de novo: os números da busca são os da
medida completa. (Ela ainda treina para medir de novo os tempos da fronteira e da linha de
base.) Com a medida completa pela metade, a busca não começa.

Regras declaradas antes de rodar:
  - a fronteira é tirada de todas as seleções avaliadas na busca, e não só da população final;
  - o custo que entra na busca vem de uma medida de cada tempo; no fim, os tempos das soluções
    da fronteira são medidos de novo, com repetições, e esses valores ficam ao lado dos da
    busca, sem substituí-los;
  - este script não escolhe uma solução: ele entrega a fronteira de cada classificador.

O conjunto de teste não é lido.

Como rodar, na máquina virtual:
    python passos/p07_nsga2_2a_passada/executar.py --modelo arvore
    python passos/p07_nsga2_2a_passada/executar.py --modelo mlp
    python passos/p07_nsga2_2a_passada/executar.py --modelo arvore --teste-rapido

Se a execução for interrompida, o mesmo comando continua de onde parou: as seleções já
medidas ficam guardadas na pasta de dados.

O custo é tempo medido. Por isso só uma execução do Passo 7 roda de cada vez (busca ou medida
completa), e nada mais pesado pode rodar na máquina enquanto isso. Um arquivo de trava em
resultados/ impede duas execuções ao mesmo tempo. Se uma execução cair e deixar a trava, a
próxima percebe que o processo não existe mais e segue; se não der para saber, o script diz
qual arquivo apagar.

Arquivos gravados em passos/p07_nsga2_2a_passada/resultados/:
    p07_linha_de_base.json          os tempos e os erros da linha de base (um só, para todos)
    <modelo>/p07_avaliacoes.csv     uma linha por seleção avaliada, na ordem da busca
    <modelo>/p07_fronteira.csv      as soluções não dominadas, com os tempos medidos de novo
    <modelo>/p07_geracoes.csv       o andamento da busca, geração por geração
    <modelo>/p07_resumo.json        a configuração e os números principais
    <modelo>/p07_verificacoes.json  as conferências feitas no fim
"""
import argparse
import hashlib
import importlib.util
import os
import platform
import re
import sys
import time
from datetime import datetime
from math import comb
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymoo
import scipy
import sklearn

PASTA = Path(__file__).resolve().parent
RAIZ = PASTA.parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ids import configuracao, custo, dados, modelos, selecao  # noqa: E402
from ids.arquivos import ler_json, salvar_csv, salvar_json  # noqa: E402
from ids.cenarios import amostra_do_custo, ler  # noqa: E402
from ids.texto import br, milhar  # noqa: E402

PASSO6 = PASTA.parent / 'p06_nsga2_1a_passada'
SAIDA = 'p07_nsga2_2a_passada'
# Dentro da pasta de dados do passo: as medidas da medida completa, um classificador por pasta.
PASTA_DA_COMPLETA = 'completa'
RESUMO_DA_BUSCA = 'p07_resumo.json'
RESUMO_DA_COMPLETA = 'p07_completa_resumo.json'
# Uma trava só para o passo inteiro, inclusive para o teste rápido.
TRAVA = 'p07_execucao_em_andamento.trava'
MODELO_DA_LINHA_DE_BASE = 'arvore'
POPULACAO = 24
GERACOES = 100
OBJETIVOS = ('erro', 'erro_nao_conhecido', 'custo')
REPETICOES_DA_LINHA_DE_BASE = 7   # medidas dos tempos da linha de base; fica a mediana
REPETICOES_DA_FRONTEIRA = 5       # medidas novas dos tempos de cada solução da fronteira
TESTE_RAPIDO = {'populacao': 8, 'geracoes': 3, 'rotulo': '_teste_rapido'}
TOLERANCIA = 1e-9
CODIGO_QUE_MEDE = ('ids/modelos.py', 'ids/selecao.py', 'ids/custo.py', 'ids/metricas.py',
                   'ids/cenarios.py')


def carregar_o_passo6():
    """O script da 1ª passada, para usar as mesmas pastas, a assinatura e a retomada."""
    spec = importlib.util.spec_from_file_location('p06_executar', PASSO6 / 'executar.py')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def versoes_dos_outros_pacotes():
    """As versões do XGBoost, do LightGBM e do threadpoolctl; None para o que não está instalado."""
    versoes = {}
    for pacote in ('xgboost', 'lightgbm', 'threadpoolctl'):
        try:
            versoes[pacote] = __import__(pacote).__version__
        except ImportError:
            versoes[pacote] = None
    return versoes


def maquina():
    """A máquina e as versões dos pacotes. Entra na assinatura das medidas guardadas."""
    return {'python': platform.python_version(), 'scikit_learn': sklearn.__version__,
            'numpy': np.__version__, 'scipy': scipy.__version__, 'pymoo': pymoo.__version__,
            **versoes_dos_outros_pacotes(),
            'processadores': os.cpu_count(), 'sistema': platform.platform(),
            'nome': platform.node()}


def resumo_do_codigo():
    """Muda se mudar qualquer arquivo que participa da medida de uma seleção.

    Entra na assinatura das medidas guardadas: uma medida feita com outra versão do código não
    é reaproveitada.
    """
    resumo = hashlib.sha256()
    for nome in CODIGO_QUE_MEDE:
        resumo.update((RAIZ / nome).read_bytes())
    return resumo.hexdigest()[:16]


def o_processo_acabou(conteudo_da_trava):
    """A trava foi deixada por um processo desta máquina que não existe mais?

    Só responde que sim quando dá para ter certeza: a trava traz o número do processo e o nome
    da máquina, a máquina é esta e o sistema diz que não há processo com esse número. Em
    qualquer outro caso responde que não, e a trava continua valendo.
    """
    achado = re.search(r'processo (\d+) em (\S+),', conteudo_da_trava)
    if achado is None or os.name != 'posix' or achado.group(2) != (platform.node() or '?'):
        return False
    try:
        os.kill(int(achado.group(1)), 0)   # sinal 0: só pergunta se o processo existe
    except ProcessLookupError:
        return True
    except OSError:                        # existe, mas é de outro usuário
        return False
    return False


class Trava:
    """Impede duas execuções do Passo 7 ao mesmo tempo: os tempos de uma estragariam os da outra."""

    def __init__(self, caminho, descricao):
        self.caminho, self.descricao = Path(caminho), descricao

    def __enter__(self):
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        for tentativa in (1, 2):
            try:
                with open(self.caminho, 'x', encoding='utf-8') as arquivo:
                    arquivo.write(f'{self.descricao}\nprocesso {os.getpid()} em '
                                  f"{platform.node() or '?'}, iniciado em "
                                  f'{datetime.now().isoformat(timespec="seconds")}\n')
                return self
            except FileExistsError:
                conteudo = self.caminho.read_text(encoding='utf-8').strip()
                if tentativa == 1 and o_processo_acabou(conteudo):
                    print(f'  Havia uma trava de uma execução que não está mais rodando '
                          f"({' '.join(conteudo.split())}). Ela foi retirada.", flush=True)
                    self.caminho.unlink(missing_ok=True)
                    continue
                raise SystemExit(
                    f"Já há uma execução do Passo 7 em andamento ({' '.join(conteudo.split())}). "
                    'Só uma execução roda de cada vez, porque o custo é tempo medido. Se essa '
                    f'execução caiu e não está mais rodando, apague o arquivo {self.caminho} e '
                    'rode de novo.') from None

    def __exit__(self, *erro):
        self.caminho.unlink(missing_ok=True)


# --------------------------------------------------------------------------------------
# 1. A linha de base: os denominadores do custo
# --------------------------------------------------------------------------------------
def medir_a_linha_de_base(avaliador_da_base, mascara, repeticoes):
    """Os erros e os tempos da linha de base: a árvore com os atributos do Passo 6.

    Os erros não mudam de uma repetição para outra. Os tempos mudam: fica a mediana.
    """
    medidas = [avaliador_da_base.desempenho(mascara) for _ in range(repeticoes)]
    generalizacao = avaliador_da_base.generalizacao(mascara)
    treinos = [m['segundos_de_treino'] for m in medidas]
    inferencias = [m['inferencia_mediana_us'] for m in medidas]
    return {'erro': medidas[0]['erro'],
            'erro_nao_conhecido': generalizacao['erro_nao_conhecido'],
            'segundos_de_treino': float(np.median(treinos)),
            'inferencia_mediana_us': float(np.median(inferencias)),
            'custo': 1.0,
            'repeticoes': repeticoes,
            'medida_em': datetime.now().isoformat(timespec='seconds'),
            'segundos_de_treino_medidos': treinos,
            'inferencia_mediana_us_medidas': inferencias,
            'o_erro_se_repete': len({m['erro'] for m in medidas}) == 1}


def linha_de_base(caminho, assinatura_da_base, medir, resumos_ja_gravados=()):
    """Lê a linha de base gravada, se for dos mesmos dados, código e máquina; senão, mede.

    Todas as buscas e as medidas completas dividem os tempos pelos mesmos números. Por isso a
    linha de base é medida uma vez só e reaproveitada. Se ela precisar ser medida de novo e já
    houver resultado gravado, o script para: os custos já gravados usaram outros divisores.
    """
    caminho = Path(caminho)
    if caminho.exists():
        gravada = ler_json(caminho)
        if gravada.get('assinatura') == assinatura_da_base:
            print(f"  Linha de base já medida em {gravada.get('medida_em')}: os mesmos tempos "
                  'serão usados.', flush=True)
            return gravada, False
    ja_gravados = [str(r) for r in resumos_ja_gravados if Path(r).exists()]
    if ja_gravados:
        raise SystemExit(
            'A linha de base precisa ser medida de novo (o arquivo sumiu, ou os dados, o código '
            'ou a máquina mudaram), mas já existe resultado que usou os tempos anteriores: '
            f"{', '.join(ja_gravados)}. Com divisores diferentes, os custos não se comparam. "
            'Nada foi iniciado. Para recomeçar do zero, apague esses resultados.')
    medida = {**medir(), 'assinatura': assinatura_da_base, 'maquina': maquina()}
    salvar_json(caminho, medida)
    return medida, True


# --------------------------------------------------------------------------------------
# 2. A busca
# --------------------------------------------------------------------------------------
def custo_de(medida, base):
    return custo.custo_relativo(medida['segundos_de_treino'], medida['inferencia_mediana_us'],
                                base['segundos_de_treino'], base['inferencia_mediana_us'])


def fronteira_de(linhas):
    """As soluções não dominadas nos três objetivos, em ordem crescente de erro."""
    ficam = selecao.nao_dominadas([[l[o] for o in OBJETIVOS] for l in linhas])
    return sorted((linhas[i] for i in ficam),
                  key=lambda l: (l['erro'], l['erro_nao_conhecido'], l['custo'], l['ordem']))


def domina(a, b):
    """a domina b: não é pior em nenhum objetivo e é melhor em pelo menos um."""
    return (all(a[o] <= b[o] for o in OBJETIVOS) and any(a[o] < b[o] for o in OBJETIVOS))


class Busca:
    """Liga o NSGA-II ao avaliador e guarda cada seleção medida, na ordem em que apareceu."""

    def __init__(self, avaliador, atributos, base, guardadas, ao_gravar, da_completa=None):
        self.avaliador = avaliador
        self.atributos = list(atributos)
        self.base = base
        self.guardadas = dict(guardadas)   # medidas de uma execução anterior, por máscara
        # Medidas da medida completa, por máscara. Valem antes das outras: assim os números
        # da busca são os da medida completa. Só são lidas, nunca gravadas de novo.
        self.da_completa = dict(da_completa or {})
        self.vindas_da_completa = 0        # quantas seleções desta busca vieram de lá
        self.ao_gravar = ao_gravar
        self.avaliadas = {}                # máscara -> linha, na ordem desta busca
        self.geracao = 1
        self.geracoes = []
        self.inicio = time.perf_counter()

    def medir(self, mascara):
        """As medidas de uma seleção: desempenho, generalização e os dois tempos."""
        chave = selecao.texto_da_mascara(mascara)
        if chave in self.da_completa:
            return self.da_completa[chave]
        if chave not in self.guardadas:
            self.guardadas[chave] = {
                'atributos': int(np.sum(mascara)),
                **self.avaliador.desempenho(mascara),
                **self.avaliador.generalizacao(mascara),
                'mascara': chave,
                'selecao': ' '.join(a for a, marcado in zip(self.atributos, mascara) if marcado)}
        return self.guardadas[chave]

    def objetivos(self, mascara):
        """Os três objetivos de uma seleção. É o que o NSGA-II chama."""
        chave = selecao.texto_da_mascara(mascara)
        if chave not in self.avaliadas:
            medida = {k: v for k, v in self.medir(mascara).items()
                      if k not in ('ordem', 'geracao', 'custo')}
            self.vindas_da_completa += chave in self.da_completa
            self.avaliadas[chave] = {'ordem': len(self.avaliadas) + 1, 'geracao': self.geracao,
                                     'custo': custo_de(medida, self.base), **medida}
        linha = self.avaliadas[chave]
        return tuple(linha[o] for o in OBJETIVOS)

    def fim_da_geracao(self, geracao):
        linhas = list(self.avaliadas.values())
        self.geracao = geracao + 1
        if not linhas:
            return
        fronteira = fronteira_de(linhas)
        self.geracoes.append({
            'geracao': geracao,
            'selecoes_novas': sum(1 for l in linhas if l['geracao'] == geracao),
            'selecoes_avaliadas': len(linhas),
            'solucoes_na_fronteira': len(fronteira),
            'entraram_na_fronteira_nesta_geracao': sum(1 for l in fronteira
                                                       if l['geracao'] == geracao),
            'menor_erro': min(l['erro'] for l in fronteira),
            'menor_erro_nao_conhecido': min(l['erro_nao_conhecido'] for l in fronteira),
            'menor_custo': min(l['custo'] for l in fronteira),
        })
        if self.guardadas:   # só o que esta busca mediu; sem nada, não há o que retomar
            self.ao_gravar(list(self.guardadas.values()))
        minutos = (time.perf_counter() - self.inicio) / 60
        ultima = self.geracoes[-1]
        print(f"  geração {geracao}: {len(linhas)} seleções avaliadas, {len(fronteira)} na "
              f"fronteira; menor erro {br(ultima['menor_erro'])}, menor erro com o dataset não "
              f"conhecido {br(ultima['menor_erro_nao_conhecido'])}, menor custo "
              f"{br(ultima['menor_custo'])} ({br(minutos, 1)} min)", flush=True)


def medir_de_novo(avaliador, linha, base, repeticoes):
    """Os tempos de uma solução da fronteira, medidos de novo; fica a mediana."""
    mascara = selecao.mascara_do_texto(linha['mascara'])
    medidas = [avaliador.desempenho(mascara) for _ in range(repeticoes)]
    treino = float(np.median([m['segundos_de_treino'] for m in medidas]))
    inferencia = float(np.median([m['inferencia_mediana_us'] for m in medidas]))
    return {'segundos_de_treino_de_novo': treino, 'inferencia_mediana_us_de_novo': inferencia,
            'custo_de_novo': custo.custo_relativo(treino, inferencia, base['segundos_de_treino'],
                                                  base['inferencia_mediana_us']),
            'o_erro_se_repetiu': all(m['erro'] == linha['erro'] for m in medidas)}


# --------------------------------------------------------------------------------------
# 3. Verificações
# --------------------------------------------------------------------------------------
def verificar(avaliadas, fronteira, base, da_base_no_passo6, resultado_da_busca, datasets,
              quantos, total, populacao, geracoes, nome_do_modelo, erro_refeito,
              outros_resumos=(), base_no_fim=None, vindas_da_completa=None):
    itens = []

    def item(nome, passou, detalhe, se_falhar='falhou'):
        itens.append({'verificacao': nome, 'situacao': 'ok' if passou else se_falhar,
                      'detalhe': detalhe})

    mascaras = [l['mascara'] for l in avaliadas]
    item('Toda seleção avaliada tem a quantidade fixa de atributos',
         all(m.count('1') == quantos and len(m) == total for m in mascaras)
         and resultado_da_busca['selecoes_com_outra_quantidade'] == 0,
         f"{len(mascaras)} seleções, todas com {quantos} atributos; "
         f"{resultado_da_busca['selecoes_com_outra_quantidade']} de outra quantidade")
    item('Nenhuma seleção foi avaliada duas vezes', len(mascaras) == len(set(mascaras)),
         f'{len(mascaras)} linhas, {len(set(mascaras))} seleções diferentes')
    item('A busca não avaliou mais do que a população vezes as gerações',
         len(mascaras) <= populacao * geracoes,
         f'{len(mascaras)} de até {populacao * geracoes}')
    possiveis = comb(total, quantos)
    # A busca só pode parar antes da última geração se já não houver seleção nova a propor.
    item('A busca rodou todas as gerações, ou parou porque avaliou todas as seleções possíveis',
         resultado_da_busca['geracoes_rodadas'] == geracoes or len(mascaras) == possiveis,
         f"{resultado_da_busca['geracoes_rodadas']} de {geracoes} gerações; {len(mascaras)} "
         f'de {possiveis} seleções possíveis')
    if vindas_da_completa is not None:
        item('Toda seleção avaliada veio da medida completa, sem ser medida de novo',
             vindas_da_completa == len(mascaras),
             f'{vindas_da_completa} de {len(mascaras)} seleções')
    refazem = [bool(erro_refeito(l, datasets) and erro_refeito(l, datasets, '_nao_conhecido'))
               for l in avaliadas]
    item('Os dois erros de cada seleção se refazem pelas matrizes de confusão gravadas',
         all(refazem), f'{sum(refazem)} de {len(refazem)} seleções')
    refeitos = [abs(l['custo'] - custo.custo_relativo(
        l['segundos_de_treino'], l['inferencia_mediana_us'], base['segundos_de_treino'],
        base['inferencia_mediana_us'])) for l in avaliadas]
    item('O custo de cada seleção se refaz pelos dois tempos e pelos tempos da linha de base',
         max(refeitos) <= TOLERANCIA and all(l['custo'] > 0 for l in avaliadas),
         f'maior diferença: {max(refeitos):.2e}')
    for caminho in outros_resumos:
        outro = ler_json(caminho)
        iguais = all(outro['linha_de_base'][k] == base[k]
                     for k in ('segundos_de_treino', 'inferencia_mediana_us'))
        de_que = ('da medida completa' if Path(caminho).name == RESUMO_DA_COMPLETA
                  else 'da busca')
        item(f"Os tempos da linha de base são os mesmos {de_que} com "
             f"{outro['titulo_do_modelo']}", iguais, f"treino {base['segundos_de_treino']!r} s aqui e "
                     f"{outro['linha_de_base']['segundos_de_treino']!r} s lá")
    if base_no_fim is not None:
        # Não é erro: mostra quanto os tempos da máquina se deslocaram durante a busca.
        desvio = max(abs(base_no_fim[k] / base[k] - 1)
                     for k in ('segundos_de_treino', 'inferencia_mediana_us'))
        item('Os tempos da linha de base, medidos de novo no fim, ficaram a menos de 10 % dos '
             'do começo', desvio < .10,
             f"treino: {br(base_no_fim['segundos_de_treino'] / base['segundos_de_treino'])} "
             f"do tempo do começo; inferência: "
             f"{br(base_no_fim['inferencia_mediana_us'] / base['inferencia_mediana_us'])}",
             se_falhar='atenção')
    da_fronteira = {l['mascara'] for l in fronteira}
    dominadas = [l['mascara'] for l in fronteira if any(domina(o, l) for o in avaliadas)]
    de_fora = [l['mascara'] for l in avaliadas if l['mascara'] not in da_fronteira
               and not any(domina(o, l) for o in avaliadas)]
    item('A fronteira tem todas as soluções não dominadas, e só elas',
         not dominadas and not de_fora,
         f'{len(fronteira)} na fronteira; {len(dominadas)} dominadas dentro dela; '
         f'{len(de_fora)} não dominadas fora dela')
    # Na árvore o erro tem de se repetir. Na MLP, uma diferença na última casa entre dois
    # treinos pode acontecer em algumas máquinas: fica como atenção, e não como falha.
    item('O erro de cada solução da fronteira se repetiu nas medidas novas dos tempos',
         all(l['o_erro_se_repetiu'] for l in fronteira),
         f"{sum(1 for l in fronteira if l['o_erro_se_repetiu'])} de {len(fronteira)}",
         se_falhar='falhou' if nome_do_modelo == MODELO_DA_LINHA_DE_BASE else 'atenção')
    item('O erro da linha de base é o da solução escolhida no Passo 6',
         abs(base['erro'] - da_base_no_passo6['erro']) <= TOLERANCIA
         and abs(base['erro_nao_conhecido'] - da_base_no_passo6['erro_nao_conhecido'])
         <= TOLERANCIA,
         f"erro {base['erro']!r} aqui e {da_base_no_passo6['erro']!r} no Passo 6; com o "
         f"dataset não conhecido, {base['erro_nao_conhecido']!r} e "
         f"{da_base_no_passo6['erro_nao_conhecido']!r}")
    if nome_do_modelo == MODELO_DA_LINHA_DE_BASE:
        achada = next((l for l in avaliadas if l['mascara'] == da_base_no_passo6['mascara']),
                      None)
        item('Se a busca avaliou a seleção da linha de base, o erro dela é o mesmo',
             achada is None or abs(achada['erro'] - base['erro']) <= TOLERANCIA,
             'a busca não avaliou essa seleção' if achada is None
             else f"erro {achada['erro']!r} na busca; custo {achada['custo']:.3f} em uma medida")
    return itens


# --------------------------------------------------------------------------------------
# 4. A execução
# --------------------------------------------------------------------------------------
def preparar(caminho_config, pasta_do_passo6, passo6):
    """Lê a configuração, a linha de base do Passo 6, o treino balanceado e as validações.

    É a mesma leitura para a busca e para a medida completa. O conjunto de teste não é lido.
    """
    config = configuracao.carregar(caminho_config)
    seed = config['seed']
    parametros_do_custo = {**passo6.CUSTO_PADRAO, **config.get('custo', {})}
    atributos, _ = dados.descrever_colunas(config)
    pasta_dos_dados = Path(config['dados']['pasta'])
    datasets = list(config['datasets']['arquivos'])

    # A linha de base é a solução escolhida na 1ª passada.
    resumo_da_1a = ler_json(Path(pasta_do_passo6) / 'resultados' / MODELO_DA_LINHA_DE_BASE
                            / 'p06_resumo.json')
    if resumo_da_1a['nomes_dos_atributos'] != list(atributos) or resumo_da_1a['seed'] != seed:
        raise SystemExit('Os atributos ou a seed não são os da 1ª passada gravada. Nada foi '
                         'iniciado.')
    da_base_no_passo6 = resumo_da_1a['escolhida']
    mascara_da_base = selecao.mascara_do_texto(da_base_no_passo6['mascara'])

    print('Lendo o treino balanceado e as validações...', flush=True)
    X, resto = ler(pasta_dos_dados / passo6.TREINO / 'treino.parquet', atributos,
                   extras=('ataque', 'tipo', 'dataset'))
    treino = (X, resto['ataque'].astype(bool), resto['tipo'], resto['dataset'])
    validacoes = {}
    for apelido in datasets:
        X_val, resto = ler(pasta_dos_dados / passo6.DIVISAO / apelido / 'validacao.parquet',
                           atributos, extras=('ataque', 'tipo'))
        validacoes[apelido] = (X_val, resto['ataque'].astype(bool), resto['tipo'])
    amostra = amostra_do_custo(validacoes, parametros_do_custo['registros'], seed)
    do_tempo = {k: parametros_do_custo[k] for k in ('lote', 'aquecimentos', 'repeticoes')}

    def avaliador_de(nome):
        return selecao.Avaliador(nome, seed, treino, validacoes, amostra, do_tempo,
                                 casas_do_tempo_de_treino=None)

    return SimpleNamespace(
        config=config, seed=seed, parametros_do_custo=parametros_do_custo,
        atributos=atributos, total=len(atributos), pasta_dos_dados=pasta_dos_dados,
        datasets=datasets, da_base_no_passo6=da_base_no_passo6,
        mascara_da_base=mascara_da_base, quantos=int(mascara_da_base.sum()), treino=treino,
        validacoes=validacoes, avaliador_de=avaliador_de)


def assinatura_das_medidas(passo6, nome_do_modelo, lido):
    """O que precisa ser igual para uma medida da 2ª passada continuar valendo.

    Os dados, o classificador e a seed (a assinatura do Passo 6), o código que mede e a
    máquina, com as versões dos pacotes.
    """
    return {**passo6.assinatura(nome_do_modelo, lido.seed, lido.atributos, lido.treino,
                                lido.validacoes, lido.parametros_do_custo),
            'passada': 2, 'codigo': resumo_do_codigo(), 'maquina': maquina()}


def assinatura_da_completa(passo6, nome_do_modelo, lido):
    return {**assinatura_das_medidas(passo6, nome_do_modelo, lido), 'medida': 'completa'}


def pasta_das_medidas_da_completa(lido, nome_do_modelo, rotulo=''):
    return lido.pasta_dos_dados / SAIDA / PASTA_DA_COMPLETA / f'{nome_do_modelo}{rotulo}'


def resultados_que_usam_a_linha_de_base(resultados_da_passada, rotulo=''):
    """Os resumos das buscas e das medidas completas: todos dividiram pelos mesmos tempos."""
    return {(arquivo, nome): Path(resultados_da_passada) / f'{nome}{rotulo}' / arquivo
            for nome in modelos.MODELOS for arquivo in (RESUMO_DA_BUSCA, RESUMO_DA_COMPLETA)}


def obter_a_linha_de_base(passo6, lido, resultados_da_passada, rotulo, repeticoes):
    """Os tempos da linha de base, os mesmos para todos os classificadores.

    Lê os que já estão gravados ou mede. Para antes de qualquer medida se o erro da linha de
    base aqui não for o do Passo 6.
    """
    da_base_no_passo6 = lido.da_base_no_passo6
    print(f'Linha de base: {modelos.MODELOS[MODELO_DA_LINHA_DE_BASE]["titulo"].lower()} com '
          f"{lido.quantos} atributos ({da_base_no_passo6['selecao']})...", flush=True)
    assinatura_da_base = {
        **passo6.assinatura(MODELO_DA_LINHA_DE_BASE, lido.seed, lido.atributos, lido.treino,
                            lido.validacoes, lido.parametros_do_custo),
        'mascara': da_base_no_passo6['mascara'], 'repeticoes': repeticoes,
        'codigo': resumo_do_codigo(), 'maquina': maquina()}
    base, medida_agora = linha_de_base(
        Path(resultados_da_passada) / f'p07_linha_de_base{rotulo}.json', assinatura_da_base,
        lambda: medir_a_linha_de_base(lido.avaliador_de(MODELO_DA_LINHA_DE_BASE),
                                      lido.mascara_da_base, repeticoes),
        resultados_que_usam_a_linha_de_base(resultados_da_passada, rotulo).values())
    for chave, nome in (('erro', 'erro'),
                        ('erro_nao_conhecido', 'erro com o dataset não conhecido')):
        if abs(base[chave] - da_base_no_passo6[chave]) > TOLERANCIA:
            raise SystemExit(
                f"O {nome} da linha de base aqui ({base[chave]!r}) não é o do Passo 6 "
                f"({da_base_no_passo6[chave]!r}). Nada foi iniciado: é preciso entender a "
                'diferença antes.')
    print(f"  erro {br(base['erro'])}; com o dataset não conhecido, "
          f"{br(base['erro_nao_conhecido'])}; treino {br(base['segundos_de_treino'])} s; "
          f"inferência {br(base['inferencia_mediana_us'])} µs por registro; custo 1", flush=True)
    return base, medida_agora


def executar(caminho_config=None, pasta=PASTA, nome_do_modelo=MODELO_DA_LINHA_DE_BASE,
             populacao=None, geracoes=None, rotulo='', pasta_do_passo6=PASSO6,
             repeticoes_da_base=REPETICOES_DA_LINHA_DE_BASE,
             repeticoes_da_fronteira=REPETICOES_DA_FRONTEIRA):
    pasta = Path(pasta)
    if nome_do_modelo not in modelos.MODELOS:
        raise SystemExit(f'Classificador desconhecido: {nome_do_modelo}.')
    with Trava(pasta / 'resultados' / TRAVA,
               f"busca com {modelos.MODELOS[nome_do_modelo]['titulo']}"):
        return _executar(caminho_config, pasta, nome_do_modelo, populacao, geracoes, rotulo,
                         pasta_do_passo6, repeticoes_da_base, repeticoes_da_fronteira)


def _executar(caminho_config, pasta, nome_do_modelo, populacao, geracoes, rotulo,
              pasta_do_passo6, repeticoes_da_base, repeticoes_da_fronteira):
    inicio = time.perf_counter()
    passo6 = carregar_o_passo6()
    lido = preparar(caminho_config, pasta_do_passo6, passo6)
    config, seed, atributos, total = lido.config, lido.seed, lido.atributos, lido.total
    datasets, quantos = lido.datasets, lido.quantos
    da_base_no_passo6, mascara_da_base = lido.da_base_no_passo6, lido.mascara_da_base
    avaliador_de = lido.avaliador_de
    da_passada = config.get('nsga2_2a_passada', {})
    populacao = populacao or da_passada.get('populacao', POPULACAO)
    geracoes = geracoes or da_passada.get('geracoes', GERACOES)
    titulo_do_modelo = modelos.MODELOS[nome_do_modelo]['titulo']

    # 1. Os tempos da linha de base, os mesmos para todos os classificadores.
    resultados_da_passada = pasta / 'resultados'
    resumos = resultados_que_usam_a_linha_de_base(resultados_da_passada, rotulo)
    base, medida_agora = obter_a_linha_de_base(passo6, lido, resultados_da_passada, rotulo,
                                               repeticoes_da_base)

    # 2. A busca.
    avaliador = avaliador_de(nome_do_modelo)
    pasta_das_parciais = lido.pasta_dos_dados / SAIDA / f'{nome_do_modelo}{rotulo}'
    assinatura_atual = {**assinatura_das_medidas(passo6, nome_do_modelo, lido),
                        'quantidade_de_atributos': quantos}
    guardadas = passo6.ler_parciais(pasta_das_parciais, assinatura_atual)
    if guardadas:
        print(f'  {len(guardadas)} seleções já medidas em uma execução anterior serão '
              'reaproveitadas.', flush=True)
    # As medidas da medida completa, se houver, com os mesmos dados, código e máquina. O teste
    # rápido (com rótulo) não as usa: o teste rápido da medida completa mede só algumas
    # seleções, e a busca rápida mede as dela por conta própria.
    da_completa = {} if rotulo else passo6.ler_parciais(
        pasta_das_medidas_da_completa(lido, nome_do_modelo, rotulo),
        assinatura_da_completa(passo6, nome_do_modelo, lido))
    resumo_da_completa = resumos[(RESUMO_DA_COMPLETA, nome_do_modelo)]
    if da_completa:
        com_a_quantidade = sum(1 for m in da_completa if m.count('1') == quantos)
        if com_a_quantidade < comb(total, quantos):
            raise SystemExit(
                f'A medida completa com {titulo_do_modelo} está pela metade: mediu '
                f'{milhar(com_a_quantidade)} das {milhar(comb(total, quantos))} seleções de '
                f'{quantos} atributos. A busca não foi iniciada: se ela medisse por conta '
                'própria as que faltam, os números dela não seriam os da medida completa. '
                'Termine a medida completa (o mesmo comando continua de onde parou) e rode a '
                'busca de novo. Se a medida completa já terminou e registrou seleções que este '
                'classificador não consegue treinar, a busca com ele não pode rodar assim: é '
                'preciso decidir antes o que fazer com essas seleções.')
        print(f'  A medida completa já mediu as {milhar(com_a_quantidade)} seleções de '
              f'{quantos} atributos: a busca usa essas medidas.', flush=True)
    elif resumo_da_completa.exists() and not rotulo:
        raise SystemExit(
            f'Existe o resumo da medida completa com {titulo_do_modelo} ({resumo_da_completa}), '
            'mas as medidas dela não foram achadas na pasta de dados com os mesmos dados, o '
            'mesmo código e a mesma máquina. A busca não foi iniciada: os números dela não '
            'seriam os da medida completa.')
    busca = Busca(avaliador, atributos, base, guardadas,
                  lambda linhas: passo6.gravar_parciais(pasta_das_parciais, assinatura_atual,
                                                        linhas), da_completa)
    print(f'Buscando ({titulo_do_modelo}; {quantos} atributos; população {populacao}, '
          f'{geracoes} gerações, seed {seed})...', flush=True)
    resultado_da_busca = selecao.nsga2_de_quantidade_fixa(
        busca.objetivos, total, quantos, len(OBJETIVOS), populacao, geracoes, seed,
        busca.fim_da_geracao)
    avaliadas = list(busca.avaliadas.values())
    fronteira = fronteira_de(avaliadas)

    # 3. Os tempos das soluções da fronteira, medidos de novo.
    print(f'Medindo de novo os tempos das {len(fronteira)} soluções da fronteira '
          f'({repeticoes_da_fronteira} repetições cada)...', flush=True)
    na_resposta = set(resultado_da_busca['resposta_do_nsga2'])
    tabela_da_fronteira = []
    for l in fronteira:
        resto_da_linha = {k: v for k, v in l.items() if k not in ('mascara', 'selecao')}
        tabela_da_fronteira.append({
            **resto_da_linha,
            **medir_de_novo(avaliador, l, base, repeticoes_da_fronteira),
            'na_resposta_do_nsga2': l['mascara'] in na_resposta,
            'melhor_que_a_linha_de_base_nos_tres': all(l[o] < base[o] for o in OBJETIVOS),
            'domina_a_linha_de_base': domina(l, base),
            'mascara': l['mascara'], 'selecao': l['selecao']})

    # 4. A linha de base medida de novo, no fim: quanto os tempos da máquina se deslocaram.
    print('Medindo de novo os tempos da linha de base, para ver o deslocamento...', flush=True)
    no_fim = medir_a_linha_de_base(avaliador_de(MODELO_DA_LINHA_DE_BASE), mascara_da_base,
                                   repeticoes_da_base)
    base_no_fim = {k: no_fim[k] for k in ('segundos_de_treino', 'inferencia_mediana_us',
                                          'medida_em')}

    verificacoes = verificar(
        avaliadas, tabela_da_fronteira, base, da_base_no_passo6, resultado_da_busca, datasets,
        quantos, total, populacao, geracoes, nome_do_modelo, passo6._erro_refeito,
        [c for (arquivo, nome), c in resumos.items()
         if (arquivo, nome) != (RESUMO_DA_BUSCA, nome_do_modelo) and c.exists()],
        base_no_fim, busca.vindas_da_completa if da_completa else None)

    resumo = {
        'passo': 'NSGA-II, 2ª passada',
        'modelo': nome_do_modelo,
        'titulo_do_modelo': titulo_do_modelo,
        'configuracao_do_modelo': modelos.MODELOS[nome_do_modelo]['configuracao'],
        'parametros_do_modelo': modelos.parametros(nome_do_modelo, seed),
        'maquina': maquina(),
        'seed': seed,
        'atributos': total,
        'atributos_por_selecao': quantos,
        'selecoes_possiveis': comb(total, quantos),
        'nomes_dos_atributos': list(atributos),
        'partes_lidas': 'treino balanceado (Passo 4) e validação (Passo 3); o teste não foi '
                        'lido',
        'objetivos': {
            'erro': '1 - F1-macro com o dataset conhecido: cenário A, média simples da '
                    'validação dos datasets',
            'erro_nao_conhecido': '1 - F1-macro com o dataset não conhecido: cenários com um '
                                  'dataset deixado de fora, média simples da validação deles',
            'custo': 'raiz de (tempo de treino do cenário A ÷ o da linha de base) × (tempo de '
                     'inferência ÷ o da linha de base); uma medida de cada tempo'},
        'fronteira_o_que_e': 'as soluções não dominadas nos três objetivos entre todas as '
                             'seleções avaliadas na busca',
        'linha_de_base': {
            'modelo': MODELO_DA_LINHA_DE_BASE,
            'selecao': da_base_no_passo6['selecao'], 'mascara': da_base_no_passo6['mascara'],
            **{k: base[k] for k in ('erro', 'erro_nao_conhecido', 'segundos_de_treino',
                                    'inferencia_mediana_us', 'custo', 'repeticoes')},
            'medida_em': base.get('medida_em'),
            'medida_nesta_execucao': medida_agora,
            'medida_de_novo_no_fim': base_no_fim},
        'busca': {
            'populacao': populacao, 'geracoes': geracoes,
            'geracoes_rodadas': resultado_da_busca['geracoes_rodadas'],
            'operadores': resultado_da_busca['operadores'],
            'selecoes_avaliadas': len(avaliadas),
            'selecoes_vindas_da_medida_completa': busca.vindas_da_completa,
            'solucoes_na_fronteira': len(fronteira),
            'solucoes_na_resposta_do_nsga2': len(resultado_da_busca['resposta_do_nsga2']),
            'modelos_treinados_nesta_execucao': avaliador.treinos,
            'segundos': round(time.perf_counter() - inicio, 1)},
        'faixas': {o: {'menor': min(l[o] for l in avaliadas), 'maior': max(l[o] for l in avaliadas)}
                   for o in OBJETIVOS},
        'em_relacao_a_linha_de_base': {
            'avaliadas_melhores_nos_tres_objetivos': sum(
                1 for l in avaliadas if all(l[o] < base[o] for o in OBJETIVOS)),
            'avaliadas_que_dominam': sum(1 for l in avaliadas if domina(l, base)),
            'avaliadas_com_erro_menor': sum(1 for l in avaliadas if l['erro'] < base['erro']),
            'avaliadas_com_erro_nao_conhecido_menor': sum(
                1 for l in avaliadas if l['erro_nao_conhecido'] < base['erro_nao_conhecido']),
            'avaliadas_com_custo_menor': sum(1 for l in avaliadas if l['custo'] < 1)},
        'repeticoes_das_medidas_novas_da_fronteira': repeticoes_da_fronteira,
    }
    resultados = resultados_da_passada / f'{nome_do_modelo}{rotulo}'
    salvar_json(resultados / RESUMO_DA_BUSCA, resumo)
    salvar_csv(resultados / 'p07_avaliacoes.csv', avaliadas)
    salvar_csv(resultados / 'p07_fronteira.csv', tabela_da_fronteira)
    salvar_csv(resultados / 'p07_geracoes.csv', busca.geracoes)
    salvar_json(resultados / 'p07_verificacoes.json', verificacoes)
    mostrar(resumo, tabela_da_fronteira)
    print('\nVerificações:')
    for item in verificacoes:
        print(f"  [{item['situacao']}] {item['verificacao']} ({item['detalhe']})")
    falhas = [item for item in verificacoes if item['situacao'] == 'falhou']
    print(f"\nBusca com {titulo_do_modelo} terminada em "
          f"{datetime.now().isoformat(sep=' ', timespec='seconds')}."
          f"\nResultados em {resultados}\nTempo total: "
          f"{br(resumo['busca']['segundos'] / 60, 1)} min; {milhar(avaliador.treinos)} modelos "
          'treinados nesta execução')
    return resumo, avaliadas, tabela_da_fronteira, verificacoes, falhas


def mostrar(resumo, fronteira):
    busca, base = resumo['busca'], resumo['linha_de_base']
    print(f"\n{resumo['titulo_do_modelo']}: {milhar(busca['selecoes_avaliadas'])} seleções "
          f"avaliadas, de {milhar(resumo['selecoes_possiveis'])} possíveis; "
          f"{busca['solucoes_na_fronteira']} na fronteira.")
    print(f"Linha de base: erro {br(base['erro'])}; com o dataset não conhecido, "
          f"{br(base['erro_nao_conhecido'])}; custo 1.")
    print('Fronteira (erro; erro com o dataset não conhecido; custo na busca; custo medido de '
          'novo):')
    for l in fronteira:
        print(f"  {br(l['erro'])}  {br(l['erro_nao_conhecido'])}  {br(l['custo'])}  "
              f"{br(l['custo_de_novo'])}  {l['selecao']}")
    relacao = resumo['em_relacao_a_linha_de_base']
    print(f"Melhores que a linha de base nos três objetivos: "
          f"{relacao['avaliadas_melhores_nos_tres_objetivos']} das seleções avaliadas.")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument('--config', default=None, help='caminho do config.yaml')
    argumentos.add_argument('--modelo', default=MODELO_DA_LINHA_DE_BASE,
                            choices=sorted(modelos.MODELOS), help='classificador da busca')
    argumentos.add_argument('--teste-rapido', action='store_true',
                            help=f"busca pequena (população {TESTE_RAPIDO['populacao']}, "
                                 f"{TESTE_RAPIDO['geracoes']} gerações), só para ver se tudo "
                                 'roda; grava em uma pasta separada')
    opcoes = argumentos.parse_args()
    rapido = TESTE_RAPIDO if opcoes.teste_rapido else {}
    *_, falhas = executar(opcoes.config, PASTA, opcoes.modelo, rapido.get('populacao'),
                          rapido.get('geracoes'), rapido.get('rotulo', ''))
    if falhas:
        raise SystemExit(f'{len(falhas)} verificação(ões) falharam.')


if __name__ == '__main__':
    main()
