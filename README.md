# Seleção multiobjetivo de atributos para detecção de intrusão

Dissertação de mestrado (PPGIa/PUCPR). Eu seleciono atributos de tráfego de rede com o NSGA-II
para um detector de intrusão que precisa atender a três objetivos:

1. **generalizar** entre domínios diferentes (datasets diferentes);
2. ter bom **desempenho preditivo**;
3. ter baixo **custo computacional**.

Este branch refaz o projeto do zero, a partir das orientações de 04/12/2026.
O que foi pedido e o que foi decidido está em [ORIENTACOES.md](ORIENTACOES.md).

## Por onde começar

Abra o [ROTEIRO.md](ROTEIRO.md). Ele lista os passos na ordem, com a pergunta que cada um
responde, o gráfico principal e o resultado.

## Como o projeto está organizado

Um passo, um número, uma pasta. O número do passo aparece no script, nas figuras, nos
resultados e na nota.

```
README.md        este arquivo
ROTEIRO.md       índice da demonstração
ORIENTACOES.md   o que os orientadores pediram e as decisões tomadas
config.yaml      seed, caminhos e parâmetros, em um lugar só
ids/             funções reutilizáveis (não guarda resultados)
passos/
  p01_retrato_dos_datasets/
      executar.py    o script do passo
      NOTA.md        pergunta, previsto, obtido, leitura e verificações
      figuras/       gráficos do passo
      resultados/    tabelas pequenas (.csv e .json)
tests/           testes automáticos
Datasets/        os três arquivos originais (fora do GitHub)
dados/           arquivos grandes gerados pelo pipeline (fora do GitHub)
```

## Como rodar um passo

Na máquina onde estão os datasets, dentro da pasta do projeto e com o ambiente ativado:

```
python passos/p01_retrato_dos_datasets/executar.py
```

Cada passo lê `config.yaml`, grava as figuras e os resultados na própria pasta e termina com as
verificações do passo. Se uma verificação falha, o script para e diz qual foi.

## Como rodar os testes

```
pytest
```

Os testes usam datasets pequenos, criados na hora, e não precisam dos arquivos originais.

## Estudo preliminar

Os experimentos anteriores (E1, E2 e E3) não são usados aqui. Eles estão guardados na tag
`estudo-preliminar-2026-12-03`.
