"""Leitura dos três datasets originais, sempre em lotes para caber na memória."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def localizar(config, apelido):
    """Devolve o caminho do arquivo do dataset. Aceita diferença de maiúsculas no nome."""
    pasta = Path(config['datasets']['pasta'])
    nome = config['datasets']['arquivos'][apelido]['arquivo']
    caminho = pasta / nome
    if caminho.exists():
        return caminho
    for candidato in sorted(pasta.glob('*')) if pasta.is_dir() else []:
        if candidato.name.lower() == nome.lower():
            return candidato
    raise FileNotFoundError(f'Não encontrei o arquivo do dataset {apelido}: {caminho}')


def descrever_colunas(config):
    """Lê só o cabeçalho de cada arquivo e classifica as colunas.

    Devolve (atributos, tabela). `atributos` são as colunas numéricas que existem nos três
    datasets e que não estão na lista `fora_dos_atributos` nem são rótulo. `tabela` tem uma
    linha por coluna, com o tipo em cada dataset e o papel dela no projeto.
    """
    colunas = config['colunas']
    rotulos = {colunas['tipo_de_ataque'], colunas['rotulo_binario']}
    fora = set(colunas['fora_dos_atributos'])
    esquemas = {apelido: pq.ParquetFile(localizar(config, apelido)).schema_arrow
                for apelido in config['datasets']['arquivos']}
    tipos = {apelido: {campo.name: campo.type for campo in esquema}
             for apelido, esquema in esquemas.items()}

    def numerica(tipo):
        return pa.types.is_integer(tipo) or pa.types.is_floating(tipo)

    primeiro = next(iter(esquemas))
    ordem = [campo.name for campo in esquemas[primeiro]]
    ordem += sorted({nome for t in tipos.values() for nome in t} - set(ordem))
    atributos, tabela = [], []
    for nome in ordem:
        em_todos = all(nome in t for t in tipos.values())
        if nome in rotulos:
            papel = 'rótulo'
        elif nome in fora:
            papel = 'fora dos atributos (configuração)'
        elif not em_todos:
            papel = 'fora dos atributos (não existe nos três datasets)'
        elif not all(numerica(t[nome]) for t in tipos.values()):
            papel = 'fora dos atributos (não é numérica)'
        else:
            papel = 'atributo'
            atributos.append(nome)
        linha = {'coluna': nome, 'papel': papel}
        linha.update({apelido: str(t.get(nome, 'ausente')) for apelido, t in tipos.items()})
        tabela.append(linha)
    return atributos, tabela


def ler_em_lotes(config, apelido, atributos):
    """Lê um dataset em lotes e devolve só os registros válidos de cada lote.

    Um registro é válido quando todos os atributos são números finitos que cabem em float32 e
    o tipo de ataque não está vazio. Cada lote devolvido é um dicionário com:
      X          matriz float32 (registros x atributos)
      tipo       nome do tipo de ataque, em minúsculas e sem espaços nas pontas
      ataque     True quando o tipo não é o benigno
      rotulo     valor da coluna binária original (para conferir com `ataque`)
      lidos      quantos registros o lote tinha antes da limpeza
    """
    colunas = config['colunas']
    col_tipo, col_binaria = colunas['tipo_de_ataque'], colunas['rotulo_binario']
    benigno = colunas['nome_do_benigno'].casefold()
    arquivo = pq.ParquetFile(localizar(config, apelido))
    limite = np.finfo(np.float32).max
    for lote in arquivo.iter_batches(batch_size=config['leitura']['lote'],
                                     columns=atributos + [col_tipo, col_binaria]):
        tabela = lote.to_pandas()
        numeros = tabela[atributos].to_numpy(dtype=np.float64)
        tipo = tabela[col_tipo].astype('string').str.strip().str.casefold()
        valido = (np.isfinite(numeros).all(axis=1) & (np.abs(numeros) <= limite).all(axis=1)
                  & tipo.notna().to_numpy() & tipo.ne('').fillna(False).to_numpy())
        X = numeros[valido].astype(np.float32)
        X[X == 0] = 0   # +0 e -0 passam a ser o mesmo número
        tipo = tipo[valido].to_numpy(dtype=object)
        yield {
            'X': X,
            'tipo': tipo,
            'ataque': tipo != benigno,
            'rotulo': pd.to_numeric(tabela[col_binaria], errors='coerce').to_numpy()[valido],
            'lidos': len(tabela),
        }


def assinaturas(X):
    """Um número de 64 bits por registro, igual para registros com atributos idênticos.

    Serve para achar registros repetidos sem guardar o dataset inteiro na memória. Dois
    registros diferentes podem, em teoria, receber o mesmo número; com 64 bits e dezenas de
    milhões de registros, a chance é desprezível.
    """
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(dtype=np.uint64)


def ler_assinaturas(config, apelido, atributos):
    """Lê um dataset inteiro e guarda só três valores por registro válido.

    Devolve (assinatura, ataque, tipo, nomes, lidos):
      assinatura   número de 64 bits, igual para registros com os mesmos atributos
      ataque       True quando o registro é de ataque
      tipo         código numérico do tipo; `nomes[codigo]` dá o nome
      lidos        registros no arquivo, contando os inválidos
    """
    codigo_do_tipo, lidos = {}, 0
    partes_assinatura, partes_ataque, partes_tipo = [], [], []
    for lote in ler_em_lotes(config, apelido, atributos):
        lidos += lote['lidos']
        codigos, nomes = pd.factorize(lote['tipo'])
        globais = np.array([codigo_do_tipo.setdefault(nome, len(codigo_do_tipo))
                            for nome in nomes], dtype=np.int16)
        partes_tipo.append(globais[codigos] if len(codigos) else np.array([], np.int16))
        partes_assinatura.append(assinaturas(lote['X']))
        partes_ataque.append(lote['ataque'])

    def juntar(partes, tipo_de_dado):
        return np.concatenate(partes) if partes else np.array([], tipo_de_dado)

    return (juntar(partes_assinatura, np.uint64), juntar(partes_ataque, bool),
            juntar(partes_tipo, np.int16), list(codigo_do_tipo), lidos)
