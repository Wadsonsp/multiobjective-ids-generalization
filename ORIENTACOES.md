# Orientações de 04/12/2026 e decisões do recomeço

Este documento separa o que os orientadores pediram do que eu decidi para conseguir executar.
As decisões minhas ficam marcadas como "a confirmar".

## O que os orientadores pediram

1. O trabalho estava confuso. Refazer do zero, com organização clara.
2. Os objetivos são três: generalizar bem entre domínios diferentes, desempenho preditivo e
   custo computacional.
3. Preparação dos dados: aplicar random undersampling em cada um dos três datasets e, depois,
   aplicar random undersampling de novo para formar um dataset único a partir dos três.
4. Dividir a base em 70, 15 e 15.
5. O NSGA-II passa duas vezes. A primeira passada encontra a quantidade ótima de atributos.
   A segunda traz as seleções ótimas para os três objetivos.

Da orientação de 01/12/2026 continua valendo: random undersampling com uma seed, para o
resultado ser reproduzível.

## Decisões

| Nº | Assunto | Decisão | Origem |
|---|---|---|---|
| 1 | Rótulo | Binário (benigno e ataque) em todo o projeto. É o único nível de rótulo comum aos três datasets | Minha, a confirmar |
| 2 | Primeiro undersampling | De 1 para 1 entre benigno e ataque, em cada dataset, com seed 42 | Orientadores (01/12 e 04/12) |
| 3 | Segundo undersampling | Igualar os três datasets ao menor, para cada um entrar com um terço do dataset único | Minha leitura, a confirmar |
| 4 | Divisão | 70 % treino, 15 % validação e 15 % teste, feita no dataset único, depois dos dois undersamplings | Orientadores |
| 5 | Estratificação | A divisão mantém, em cada parte, a proporção de dataset de origem, de benigno e ataque e de tipo de ataque | Minha, a confirmar |
| 6 | Generalização | Treinar em dois datasets e testar no terceiro, nas três combinações. O resultado por dataset entra como relatório | Minha, a confirmar |
| 7 | NSGA-II, 1ª passada | Dois objetivos: erro e número de atributos. Quantidade escolhida: a menor cujo erro fique a até 0,010 do melhor. A regra é declarada antes de rodar | Passada: orientadores. Regra: minha, a confirmar |
| 8 | NSGA-II, 2ª passada | Quantidade de atributos fixa. Três objetivos: desempenho, generalização e custo. Custo medido pelo tempo de inferência | Passada: orientadores. Medida do custo: minha, a confirmar |
| 9 | Configuração do NSGA-II | População de 24, 100 gerações, seed 42, operadores padrão do pymoo | Minha, a confirmar |
| 10 | Classificador | Árvore de decisão nesta rodada. A MLP entra depois, no mesmo protocolo, para a comparação | Minha, a confirmar |

## O que fica fora desta rodada

- Os experimentos E1, E2 e E3. Estão guardados na tag `estudo-preliminar-2026-12-03`.
- Teste na proporção natural de cada dataset. O teste desta rodada sai do dataset único e tem
  50 % de ataque. Só acrescento o teste na proporção natural se os orientadores pedirem.
- A comparação entre árvore e MLP.

## Cuidados que entram no desenho

- **Os datasets dão nomes diferentes aos ataques.** Por isso o rótulo é binário.
- **Registros idênticos não podem ficar em partes diferentes** da divisão. O Passo 1 mede
  quantos existem.
- **O teste é lido uma única vez,** no fim. A busca do NSGA-II só usa treino e validação.
- **Toda métrica vem acompanhada** de recall de ataque, recall do benigno e de uma referência
  sem modelo.
- **Um passo por vez.** Eu só começo um passo depois de validar o anterior. Os passos 1 a 4,
  que preparam os dados, são mostrados aos orientadores antes de qualquer NSGA-II.
