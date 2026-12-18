"""Gravação de resultados pequenos, sempre em UTF-8."""
import csv
import json
from pathlib import Path


def salvar_json(caminho, valor):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(valor, ensure_ascii=False, indent=2, allow_nan=False)
    # Grava ao lado e troca de uma vez: uma queda no meio não deixa o arquivo pela metade.
    provisorio = caminho.with_name(caminho.name + '.novo')
    provisorio.write_text(texto + '\n', encoding='utf-8')
    provisorio.replace(caminho)


def ler_json(caminho):
    return json.loads(Path(caminho).read_text(encoding='utf-8'))


def salvar_csv(caminho, linhas, colunas=None):
    """Grava uma lista de dicionários como CSV. A ordem das colunas vem da primeira linha."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    colunas = colunas or (list(linhas[0]) if linhas else [])
    with caminho.open('w', encoding='utf-8', newline='') as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(linhas)
