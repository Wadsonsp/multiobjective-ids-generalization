# Passo 1 — Retrato dos três datasets

## Pergunta

Como são os três datasets antes de qualquer tratamento?

## O que foi feito

O script lê os três arquivos originais em lotes e mede, em cada um:

- quantos registros existem e quantos são inválidos (valor infinito, vazio ou tipo de ataque em branco);
- quantos são benignos e quantos são ataques;
- quais tipos de ataque existem e em quantos datasets cada nome aparece;
- quantos registros são cópias idênticas de outro, e quantos grupos de cópias têm rótulos em
  conflito (um benigno e um ataque com os mesmos atributos);
- quantos registros idênticos aparecem em dois datasets diferentes.

Como rodar: `python passos/p01_retrato_dos_datasets/executar.py`

## Decisões deste passo

| Decisão | Motivo | Situação |
|---|---|---|
| Ficam fora dos atributos: endereços IP, portas de origem e de destino, `MIN_TTL` e `MAX_TTL` | Identificam máquinas, serviços e a topologia de cada laboratório, e não o comportamento do tráfego. Um modelo que aprende isso não generaliza para outro domínio | A confirmar com os orientadores |
| Atributos = colunas numéricas que existem nos três datasets | O dataset único precisa das mesmas colunas nos três | Decidido |
| O tipo de ataque é comparado em minúsculas e sem espaços nas pontas | `Benign` e `benign` são o mesmo rótulo | Decidido |
| O rótulo binário vem do tipo de ataque (benigno ou não) e é conferido com a coluna `Label` | Duas fontes para o mesmo rótulo; se discordarem, o script avisa | Decidido |

## Previsto

Escrito antes de rodar. Os números vêm das contagens que eu já tinha destes arquivos.

| Dataset | Registros válidos | Inválidos | Benigno | Tipos de ataque |
|---|---|---|---|---|
| UNSW | 1.986.745 | 0 | 96,2 % | 9 |
| ToN | 13.135.750 | 131 | 27,4 % | 9 |
| CIC | 18.893.455 | 253 | 88,0 % | 14 |

- Atributos comuns: 37.
- Cópias repetidas: espero que sejam muitas, mas não tenho número.
- Rótulos em conflito e registros idênticos entre datasets: não sei.

## Obtido

Aguardando a execução na máquina onde estão os datasets.

## Gráficos

| Arquivo | O que mostra |
|---|---|
| `figuras/p01_a_benigno_e_ataque.png` | Benignos e ataques em cada dataset, um painel por dataset |
| `figuras/p01_b_tipos_de_ataque.png` | Tipos de ataque de cada dataset, coloridos pelo número de datasets em que o nome aparece |
| `figuras/p01_c_registros_repetidos.png` | Registros distintos, cópias repetidas e rótulos em conflito |

## Verificações

O script confere, para cada dataset, e grava em `resultados/p01_verificacoes.json`:

- benignos + ataques = registros válidos;
- a soma dos tipos de ataque = ataques;
- registros distintos + cópias repetidas = registros válidos;
- o dataset tem benignos e tem ataques;
- a coluna `Label` concorda com o tipo de ataque (se discordar, é aviso, não erro).

## O que este passo decide para o próximo

- Se houver muitas cópias repetidas, o undersampling (Passo 2) e a divisão (Passo 4) precisam
  de uma regra para elas. Eu decido com o número na mão.
- Se houver rótulos em conflito, preciso decidir o que fazer com esses registros antes do Passo 2.
