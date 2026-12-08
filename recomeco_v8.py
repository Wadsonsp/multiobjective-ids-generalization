# -*- coding: utf-8 -*-
"""Acrescenta ao Estúdio o guia "Recomeço" e os cartões do tema novo."""
import base64, html, io, re, subprocess, textwrap
from PIL import Image

REPO = '/home/claude/multiobjective-ids-generalization'
SHA = '9f7379a75fb534f2f19854b9de1c960e85d640a6'
URL = 'https://github.com/Wadsonsp/multiobjective-ids-generalization/blob/' + SHA + '/'
P1 = 'passos/p01_retrato_dos_datasets/'
P2 = 'passos/p02_limpeza/'
P3 = 'passos/p03_divisao_70_15_15/'
P4 = 'passos/p04_treino_balanceado/'
P5 = 'passos/p05_linha_de_base/'

def git(caminho):
    return subprocess.run(['git', '-C', REPO, 'show', SHA + ':' + caminho], capture_output=True, check=True).stdout

def link(caminho, a=None, b=None, texto=None):
    url, txt = URL + caminho, texto or caminho
    if a:
        url += '#L%d' % a + ('-L%d' % b if b and b != a else '')
        if not texto:
            txt += ', linha %d' % a if not b or b == a else ', linhas %d a %d' % (a, b)
    return '<a href="%s" target="_blank" rel="noopener">%s</a>' % (url, txt)

def cod(caminho, a, b, rotulo='Código no GitHub:'):
    txt = textwrap.dedent('\n'.join(git(caminho).decode('utf-8').split('\n')[a-1:b]))
    assert '`' not in txt and '${' not in txt, (caminho, a, b)
    return '<p class="gh"><b>%s</b> %s</p><pre><code>%s</code></pre>' % (rotulo, link(caminho, a, b), html.escape(txt, quote=False))

def fig(caminho, alt, largura=1300, mostra=1000):
    im = Image.open(io.BytesIO(git(caminho)))
    if im.width > largura:
        im = im.resize((largura, round(im.height*largura/im.width)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, 'PNG', optimize=True)
    return ('<div style="overflow-x:auto;max-width:100%%"><img src="data:image/png;base64,%s" alt="%s" style="width:%dpx;max-width:none;border-radius:8px"></div>'
            '<p class="gh"><b>Gráfico no GitHub:</b> %s</p>' % (base64.b64encode(buf.getvalue()).decode(), alt, mostra, link(caminho)))

def tab(cab, linhas):
    return ('<table><tr>' + ''.join('<th>%s</th>' % c for c in cab) + '</tr>' +
            ''.join('<tr>' + ''.join('<td>%s</td>' % c for c in l) + '</tr>' for l in linhas) + '</table>')

EX = (
'<p><b>Em 04/12/2026 eu recomecei o projeto do zero, a pedido dos orientadores. Este guia documenta o projeto novo, passo a passo.</b> Os outros blocos do Estúdio descrevem o estudo preliminar (E1, E2 e E3), que não é usado aqui e está guardado na tag <code>estudo-preliminar-2026-12-03</code>.</p>'
'<p><b>Como ler.</b> Cada passo traz a pergunta, o código, o gráfico, o previsto, o obtido e a constatação. Os links apontam para o branch <code>recomeco-2026-12</code>, no commit <code>9f7379a</code>. Situação em 07/12/2026: Passos 1, 2, 3 e 4 executados e validados; Passo 5 (linha de base) executado, aguardando a minha validação. O NSGA-II ainda não rodou.</p>'

'<h3>1. O que os orientadores pediram</h3>'
+ tab(['Quando','O que foi dito'], [
 ['04/12, reunião','O trabalho estava confuso. Refazer do zero, com organização clara'],
 ['04/12, reunião','Três objetivos: generalizar bem entre domínios diferentes, desempenho preditivo e custo computacional'],
 ['04/12, reunião','Random undersampling em cada um dos três datasets e, depois, de novo, para formar uma base a partir das três'],
 ['04/12, reunião','Dividir a base em 70, 15 e 15'],
 ['04/12, reunião','O NSGA-II passa duas vezes: a primeira encontra a quantidade ótima de atributos; a segunda traz as seleções ótimas para os três objetivos'],
 ['04/12, noite (orientador 1)','Retirar as cópias antes do random undersampling é comum. Se sobrarem rótulos em conflito, remover. O principal é ter a mesma quantidade de eventos de cada dataset, e balanceado'],
 ['04/12, noite (orientador 2)','A mesma quantidade de eventos é só para o treinamento. Olhar se um tipo de ataque acontece muito mais que os outros. Ele prefere multiclasse; para um primeiro resultado, o binário balanceado serve']])
+ '<p class="gh"><b>Documento no GitHub:</b> ' + link('ORIENTACOES.md') + '</p>'

'<h3>2. O que muda em relação ao estudo preliminar</h3>'
+ tab(['Assunto','Estudo preliminar','Recomeço'], [
 ['Organização','Experimentos E1 a E6, com scripts e resultados em pastas diferentes','Um passo, um número, uma pasta; o <code>ROTEIRO.md</code> é o índice'],
 ['Rótulo','Todas as classes (31 no E3)','Binário, benigno e ataque, para o primeiro resultado'],
 ['Cópias repetidas','Ficavam nos datasets','Retiradas antes de tudo'],
 ['Divisão','No E3, por grupos e sem estratificação','70, 15 e 15, estratificada pelo tipo do registro'],
 ['Desbalanceamento','Pesos de classe','Random undersampling de 1 para 1, só no treino, e a mesma quantidade de registros dos três datasets'],
 ['Generalização','Treinar em um dataset e testar em outro','Treinar em dois datasets e testar no terceiro'],
 ['NSGA-II','Uma passada','Duas passadas: quantidade de atributos, depois as seleções']])

+ '<h3>3. Os três objetivos e como serão medidos</h3>'
+ tab(['Objetivo','Medida','Origem'], [
 ['Generalizar entre domínios','Erro ao treinar em dois datasets e testar no terceiro, nas três combinações','Decisão minha, a confirmar'],
 ['Desempenho preditivo','Erro com os três datasets no treino, calculado por dataset e depois em média','Decisão minha, a confirmar'],
 ['Custo computacional','Tempo de inferência. Na 2ª passada a quantidade de atributos é fixa','Decisão minha, a confirmar']])
+ '<p>Exemplo de por que a média é por dataset: a validação do CIC tem 1.327.236 registros e a do UNSW, 35.537. Somando tudo, o CIC decidiria a nota sozinho.</p>'

'<h3>4. Como o repositório está organizado</h3>'
'<pre><code>README.md        o que é o projeto e como rodar\nROTEIRO.md       índice da demonstração, um passo por linha\nORIENTACOES.md   o que os orientadores pediram e as decisões\nconfig.yaml      seed 42, caminhos e parâmetros\nids/             funções reutilizáveis\npassos/\n  p01_retrato_dos_datasets/\n      executar.py   NOTA.md   figuras/   resultados/\n  p02_limpeza/\n  p03_divisao_70_15_15/\ntests/           testes automáticos\ndados/           arquivos grandes, fora do GitHub</code></pre>'
'<p>Cada <code>NOTA.md</code> tem o mesmo formato: pergunta, o que foi feito, decisões, previsto, obtido, gráficos, verificações e o que o passo decide para o próximo. Exemplo de uso na demonstração: eu abro o ' + link('ROTEIRO.md') + ' e sigo de cima para baixo.</p>'

'<h3>5. Passo 1 — Retrato dos três datasets</h3>'
'<p><b>Pergunta.</b> Como são os três datasets antes de qualquer tratamento?</p>'
'<p><b>Atributos.</b> Ficam de fora endereços IP, portas, <code>MIN_TTL</code> e <code>MAX_TTL</code>, porque identificam máquinas, serviços e a topologia de cada laboratório. Sobram 37 atributos, comuns aos três datasets. Essa decisão está marcada como “a confirmar”.</p>'
+ cod('config.yaml', 24, 30)
+ '<p><b>Como achar cópias sem carregar tudo na memória.</b> Cada registro vira um número de 64 bits, igual para registros com os mesmos 37 atributos.</p>'
+ cod('ids/dados.py', 99, 106)
+ '<p><b>Conflito.</b> É a mesma combinação de atributos aparecendo como benigno e como ataque.</p>'
+ cod(P1 + 'executar.py', 76, 81)
+ fig(P1 + 'figuras/p01_a_benigno_e_ataque.png', 'Benignos e ataques em UNSW, ToN e CIC, um painel por dataset: 96,2 %, 27,4 % e 88,0 % de benigno')
+ tab(['Dataset','Registros válidos','Benigno','Tipos de ataque'], [
 ['UNSW','1.986.745','96,2 %','9'],['ToN','13.135.750','27,4 %','9'],['CIC','18.893.455','88,0 %','14']])
+ fig(P1 + 'figuras/p01_b_tipos_de_ataque.png', 'Tipos de ataque de cada dataset; dos 30 nomes, nenhum aparece nos três datasets e 2 aparecem em dois')
+ fig(P1 + 'figuras/p01_c_registros_repetidos.png', 'Registros distintos e cópias repetidas: 88,1 % de cópias no UNSW, 81,2 % no ToN e 53,2 % no CIC')
+ tab(['Dataset','Registros distintos','Cópias repetidas','Registros com rótulo em conflito'], [
 ['UNSW','236.929','1.749.816 (88,1 %)','1.734 (0,09 %)'],
 ['ToN','2.471.751','10.663.999 (81,2 %)','3.819 (0,03 %)'],
 ['CIC','8.848.890','10.044.565 (53,2 %)','1.515.762 (8,02 %)']])
+ fig(P1 + 'figuras/p01_d_rotulos_em_conflito.png', 'Quem está nos grupos em conflito: no CIC, 1.506.088 benignos e 9.638 registros de infilteration')
+ '<p><b>Constatações.</b></p><ul>'
'<li>Tamanhos, proporções e os 37 atributos saíram iguais ao previsto.</li>'
'<li>A maior parte dos registros é cópia idêntica de outro. Exemplo: o UNSW tem 1.986.745 registros e só 236.929 combinações diferentes de atributos.</li>'
'<li>No CIC, 1.506.088 registros benignos têm exatamente os mesmos atributos de 9.638 registros de <code>infilteration</code>. Com estes atributos, nenhum modelo separa os dois.</li>'
'<li>Os nomes dos ataques quase não coincidem: dos 30 nomes, só <code>dos</code> e <code>backdoor</code> aparecem em dois datasets, e nenhum nos três. Isso sustenta o binário agora e é um obstáculo para o multiclasse.</li>'
'<li>Os datasets quase não têm registros idênticos entre si: 76 combinações entre UNSW e ToN, 1.551 entre UNSW e CIC e 3.777 entre ToN e CIC.</li></ul>'
'<p class="gh"><b>Nota do passo no GitHub:</b> ' + link(P1 + 'NOTA.md') + '</p>'

'<h3>6. Passo 2 — Limpeza: retirar cópias e conflitos</h3>'
'<p><b>Pergunta.</b> Quanto de cada dataset sobra depois de retirar as cópias e os conflitos?</p>'
'<p><b>O que foi feito.</b> Registros com os mesmos 37 atributos e o mesmo rótulo viram um só. Depois, as combinações que aparecem como benigno e como ataque saem por inteiro. O orientador 1 confirmou os dois procedimentos.</p>'
+ cod('ids/limpeza.py', 29, 32, 'Código no GitHub (cópias e conflitos):')
+ cod('ids/limpeza.py', 49, 49, 'Código no GitHub (quem fica):')
+ fig(P2 + 'figuras/p02_a_antes_e_depois.png', 'Antes e depois da limpeza: ficam 11,9 % do UNSW, 18,8 % do ToN e 46,8 % do CIC')
+ tab(['Dataset','Antes','Sem cópias','Conflitos retirados','Depois','Benigno depois'], [
 ['UNSW','1.986.745','236.946','34','236.912 (11,9 %)','84,3 %'],
 ['ToN','13.135.750','2.472.038','574','2.471.464 (18,8 %)','24,6 %'],
 ['CIC','18.893.455','8.849.539','1.298','8.848.241 (46,8 %)','93,9 %']])
+ '<p><b>Previsto contra obtido.</b> Eu calculei estes números antes de rodar, a partir do Passo 1, e eles bateram um por um. As 21 verificações passaram; o script releu os arquivos gravados e não encontrou nenhuma cópia nem conflito.</p>'
+ fig(P2 + 'figuras/p02_b_tipos_de_ataque_antes_e_depois.png', 'Parte de cada tipo de ataque antes e depois da limpeza; depois, exploits, xss e dos attacks-hulk passam de metade dos ataques', 1400, 1100)
+ tab(['Dataset','Tipo mais presente antes','Tipo mais presente depois'], [
 ['UNSW','<code>exploits</code> (39,8 %)','<code>exploits</code> (59,3 %)'],
 ['ToN','<code>scanning</code> (31,5 %)','<code>xss</code> (51,2 %)'],
 ['CIC','<code>ddos attack-hoic</code> (47,9 %)','<code>dos attacks-hulk</code> (57,4 %)']])
+ '<p><b>Constatações.</b></p><ul>'
'<li>Os conflitos que sobram depois das cópias são poucos, como o orientador 1 esperava: 34 registros no UNSW, 574 no ToN e 1.298 no CIC.</li>'
'<li>A limpeza muda a proporção de benigno: de 96,2 % para 84,3 % no UNSW, de 27,4 % para 24,6 % no ToN e de 88,0 % para 93,9 % no CIC.</li>'
'<li>Em cada dataset, um único tipo passa a ser mais da metade dos ataques. É o ponto que o orientador 2 pediu para olhar: no binário, “ataque” vai significar principalmente esses tipos.</li>'
'<li>Alguns tipos quase desaparecem. Exemplo: o <code>ftp-bruteforce</code> do CIC cai de 25.933 registros para 19, e o <code>scanning</code> do ToN, de 3.002.169 para 26.250.</li>'
'<li>No ToN, uma única combinação de atributos aparecia 1.764.020 vezes.</li></ul>'
'<p class="gh"><b>Nota do passo no GitHub:</b> ' + link(P2 + 'NOTA.md') + '</p>'

'<h3>7. Passo 3 — Divisão em 70, 15 e 15</h3>'
'<p><b>Pergunta.</b> A divisão manteve a composição do dataset nas três partes?</p>'
'<p><b>Papel de cada parte.</b> Treino (70 %): o modelo aprende com ele, e é a única parte que será balanceada. Validação (15 %): o NSGA-II usa para dar nota a cada seleção de atributos. Teste (15 %): fica guardado e é lido uma única vez, no fim.</p>'
'<p><b>Por que estratificar.</b> Estratificar é sortear dentro de cada tipo de registro, e não no dataset inteiro.</p><ul>'
'<li>Cada parte precisa ser uma miniatura do dataset. Com proporções diferentes de benigno, a mesma seleção de atributos recebe notas diferentes só por causa da composição.</li>'
'<li>A validação guia a busca e o teste dá o número final. Se as duas não se parecem, o NSGA-II otimiza para uma coisa e o resultado mede outra.</li>'
'<li>Tipos raros somem em um sorteio simples. Exemplo: o <code>dos attacks-slowhttptest</code> ficou com 15 registros e teria 17,0 % de chance de ficar sem nenhum na validação ou no teste. Estratificando, ele fica com 11, 2 e 2.</li></ul>'
+ cod('ids/divisao.py', 44, 55, 'Código no GitHub (repartir cada tipo em 70, 15 e 15):')
+ cod('ids/divisao.py', 69, 76, 'Código no GitHub (sorteio dentro de cada tipo):')
+ '<p><b>Previsto contra obtido.</b> Eu calculei a repartição antes de rodar, a partir das contagens do Passo 2. O script rodou em 04/12/2026 e todos os números bateram exatamente.</p>'
+ fig(P3 + 'figuras/p03_a_partes.png', 'Treino, validação e teste de cada dataset, com a mesma proporção de benigno nas três partes: 84,3 % no UNSW, 24,6 % no ToN e 93,9 % no CIC')
+ tab(['Dataset','Treino','Validação','Teste','Benigno nas três partes'], [
 ['UNSW','165.840','35.537','35.535','84,3 %'],
 ['ToN','1.730.025','370.722','370.717','24,6 %'],
 ['CIC','6.193.772','1.327.236','1.327.233','93,9 %']])
+ tab(['Dataset','Ataques no treino','Ataques na validação','Ataques no teste'], [
 ['UNSW','25.988','5.569','5.567'],
 ['ToN','1.304.621','279.564','279.559'],
 ['CIC','380.144','81.459','81.456']])
+ fig(P3 + 'figuras/p03_b_tipos_por_parte.png', 'Participação de cada tipo de ataque no treino, na validação e no teste; as três barras de cada tipo têm o mesmo comprimento', 1400, 1100)
+ fig(P3 + 'figuras/p03_c_por_que_estratificar.png', 'Tipos mais raros: chance de ficar fora da validação ou do teste em um sorteio simples e o que a divisão estratificada entregou')
+ tab(['Dataset','Tipo','Registros','Treino, validação e teste','Chance de parte vazia no sorteio simples'], [
 ['CIC','<code>dos attacks-slowhttptest</code>','15','11, 2 e 2','17,0 %'],
 ['CIC','<code>ftp-bruteforce</code>','19','13, 3 e 3','9,0 %'],
 ['CIC','<code>sql injection</code>','46','32, 7 e 7','0,1 %'],
 ['UNSW','<code>worms</code>','50','35, 8 e 7','0,1 %'],
 ['ToN','<code>backdoor</code>','137','96, 21 e 20','menos de 0,1 %']])
+ '<p><b>Constatações.</b></p><ul>'
'<li>A resposta à pergunta é sim: cada dataset ficou com 70, 15 e 15 e com a mesma proporção de benigno nas três partes.</li>'
'<li>Nenhum registro aparece em duas partes, nos três datasets.</li>'
'<li>Os 35 tipos (32 de ataque e o benigno de cada dataset) aparecem nas três partes. As 18 verificações passaram.</li>'
'<li>A validação e o teste de alguns tipos são muito pequenos. Exemplo: o <code>dos attacks-slowhttptest</code> tem 2 registros na validação e 2 no teste. Isso não afeta a medida binária, mas uma métrica calculada só sobre esse tipo não teria significado.</li>'
'<li>O menor grupo é o de ataques do treino do UNSW, com 25.988 registros. Ele define o tamanho do treino balanceado do Passo 4.</li></ul>'
'<p><b>Situação.</b> Validado em 04/12/2026.</p>'
+ '<p class="gh"><b>Resultados no GitHub:</b> ' + link(P3 + 'resultados/p03_resumo.json') + ', ' + link(P3 + 'resultados/p03_tipos_por_parte.csv') + ' e ' + link(P3 + 'resultados/p03_verificacoes.json') + '</p>'
+ '<p class="gh"><b>Nota do passo no GitHub:</b> ' + link(P3 + 'NOTA.md') + '</p>'

'<h3>8. Passo 4 — Treino balanceado</h3>'
'<p><b>Pergunta.</b> Como fica o treino balanceado, com a mesma quantidade dos três datasets?</p>'
'<p><b>O que é random undersampling.</b> É diminuir a classe que tem mais registros até o tamanho da menor, escolhendo por sorteio quem fica. “1 para 1” quer dizer um benigno para cada ataque. Exemplo: o treino do CIC tem 93,9 % de benigno; um modelo que responde sempre “benigno” acerta 93,9 % e não detecta nenhum ataque.</p>'
'<p><b>Dois sorteios, só no treino, com a seed 42.</b> O primeiro iguala benigno e ataque dentro de cada dataset. O segundo iguala os três datasets ao tamanho do menor, mantendo o 1 para 1. O resultado é um único arquivo de treino, com uma coluna que diz de qual dataset veio cada registro. A validação e o teste não mudam.</p>'
+ cod('ids/balanceamento.py', 51, 55, 'Código no GitHub (1º sorteio, 1 para 1):')
+ cod('ids/balanceamento.py', 60, 64, 'Código no GitHub (2º sorteio, mesma quantidade):')
+ cod(P4 + 'executar.py', 83, 94, 'Código no GitHub (os dois sorteios, dataset por dataset):')
+ '<p><b>Decisão de 04/12/2026: sorteio ao acaso, sem cota por tipo de ataque.</b> É o que os orientadores pediram, é uma regra só para os três datasets e não acrescenta escolhas minhas. A escolha só existe no ToN e no CIC: o UNSW define o tamanho, e os 25.988 ataques do treino dele entram todos. A cota por tipo fica como variante, com o mesmo tamanho, se os orientadores pedirem.</p>'
+ '<p><b>Previsto contra obtido: tamanhos.</b> O script rodou em 04/12/2026 e os tamanhos bateram exatamente com o previsto.</p>'
+ fig(P4 + 'figuras/p04_a_etapas_do_balanceamento.png', 'Cada dataset no treino do Passo 3, depois do 1 para 1 e depois de igualar: todos terminam com 51.976 registros, metade benigno')
+ tab(['Dataset','Treino do Passo 3','Depois do 1 para 1','Depois de igualar','Fica do treino'], [
 ['UNSW','165.840','51.976','51.976','31,3 %'],
 ['ToN','1.730.025','850.808','51.976','3,0 %'],
 ['CIC','6.193.772','760.288','51.976','0,8 %']])
+ fig(P4 + 'figuras/p04_b_treino_balanceado.png', 'O treino balanceado: 51.976 registros de cada dataset, com 25.988 benignos e 25.988 ataques', 1100, 700)
+ '<p>O treino balanceado tem 155.928 registros, com 77.964 benignos e 77.964 ataques.</p>'
+ '<p><b>Tabela de tipos do treino balanceado.</b> No UNSW todos os ataques entram. No ToN e no CIC, o sorteio manteve a composição do treino:</p>'
+ fig(P4 + 'figuras/p04_c_tipos_de_ataque_no_treino_balanceado.png', 'Parte de cada tipo nos ataques, no treino do Passo 3 e no treino balanceado: exploits 59,3 %, xss 50,4 % e dos attacks-hulk 58,0 %; ftp-bruteforce e dos attacks-slowhttptest com zero registros', 1400, 1100)
+ tab(['Dataset','Tipo','No treino','No treino balanceado','Parte dos ataques','Esperado ao acaso (intervalo de 95 %)'], [
 ['UNSW','<code>exploits</code>','15.406','15.406','59,3 %','15.406 (exato)'],
 ['UNSW','<code>fuzzers</code>','4.720','4.720','18,2 %','4.720 (exato)'],
 ['ToN','<code>xss</code>','667.670','13.105','50,4 %','13.300 (13.144 a 13.456)'],
 ['ToN','<code>dos</code>','194.720','3.991','15,4 %','3.879 (3.768 a 3.991)'],
 ['ToN','<code>backdoor</code>','96','4','menos de 0,1 %','2 (0 a 5)'],
 ['CIC','<code>dos attacks-hulk</code>','218.074','15.062','58,0 %','14.908 (14.757 a 15.059)'],
 ['CIC','<code>ddos attack-hoic</code>','66.922','4.456','17,1 %','4.575 (4.459 a 4.691)'],
 ['CIC','<code>sql injection</code>','32','3','menos de 0,1 %','2 (0 a 5)'],
 ['CIC','<code>ftp-bruteforce</code>','13','0','0','1 (0 a 3)'],
 ['CIC','<code>dos attacks-slowhttptest</code>','11','0','0','1 (0 a 3)']])
+ '<p class="gh"><b>Tabela completa no GitHub:</b> ' + link(P4 + 'resultados/p04_tipos_de_ataque.csv') + '</p>'
+ '<p><b>Constatações.</b></p><ul>'
'<li>A dominância continua: o tipo mais presente tem mais da metade dos ataques de cada dataset. Exemplo: <code>dos attacks-hulk</code> com 58,0 % no CIC.</li>'
'<li>Dois tipos ficaram de fora do treino balanceado: <code>ftp-bruteforce</code> e <code>dos attacks-slowhttptest</code>, os dois do CIC. Estão presentes 30 dos 32 tipos. O risco estava previsto (39,8 % e 45,9 %); a chance de os dois ficarem de fora juntos era de 18,3 %.</li>'
'<li>Esses dois tipos têm 3 e 2 registros na validação. O modelo será medido em tipos que não viu no treino, mas em 5 registros de 81.459 ataques da validação do CIC.</li>'
'<li>Previsto contra obtido nos tipos: dos 23 tipos sorteados, 20 ficaram dentro do intervalo de 95 % que eu previ e 3 ficaram fora: <code>xss</code> (13.105, abaixo de 13.144), <code>dos attacks-hulk</code> (15.062, acima de 15.059) e <code>ddos attack-hoic</code> (4.456, abaixo de 4.459). Todos estão dentro do intervalo de 99,9 %. No conjunto, a composição é compatível com um sorteio ao acaso: qui-quadrado com p = 0,122 no ToN e p = 0,224 no CIC.</li>'
'<li>Um aviso: 4 combinações de atributos aparecem em mais de um dataset dentro do treino, 3 delas com rótulos diferentes. São de 6 a 9 registros em 155.928. Eu não retirei; fica registrado para os orientadores.</li>'
'<li>Das 26 verificações, 25 passaram e 1 ficou como aviso (a do item anterior). Nenhum registro foi sorteado duas vezes e nenhum veio da validação ou do teste.</li></ul>'
+ '<p class="gh"><b>Nota do passo no GitHub:</b> ' + link(P4 + 'NOTA.md') + '</p>'

'<h3>9. Passo 5 — Linha de base</h3>'
'<p><b>Pergunta.</b> Quanto a linha de base, com todos os atributos, atinge nos três objetivos?</p>'
+ '<p><b>Por que quatro cenários.</b> É a mesma árvore, com a mesma configuração, treinada quatro vezes. O desempenho pergunta quão bem o modelo detecta em domínios que conhece; a generalização, em um domínio que nunca viu. Para a generalização, o dataset medido precisa ficar fora do treino.</p>'
+ tab(['Cenário','Treina com','Registros no treino','Serve para'], [
 ['A','UNSW, ToN e CIC','155.928','Desempenho e custo'],
 ['B','ToN e CIC','103.952','Generalização, medida no UNSW'],
 ['C','UNSW e CIC','103.952','Generalização, medida no ToN'],
 ['D','UNSW e ToN','103.952','Generalização, medida no CIC']])
+ '<p>Exemplo: o cenário A tem 3 × 51.976 = 155.928 registros; os outros, 2 × 51.976 = 103.952. Nenhum registro novo é sorteado. O classificador é uma peça trocável: quando a MLP entrar, usa o mesmo script, e as duas linhas de base saem comparáveis. O erro é medido de três formas, 1 − acurácia, 1 − acurácia balanceada e 1 − F1-macro. Nenhuma foi escolhida como o erro do projeto: a acurácia balanceada ainda não foi tratada com os orientadores, e a escolha é deles.</p>'
+ cod('ids/modelos.py', 18, 21, 'Código no GitHub (o classificador, criado em um ponto só):')
+ '<p><b>O piso de cada métrica: a melhor resposta fixa.</b> É a nota de quem não aprendeu nada: responde sempre benigno ou sempre ataque, sem olhar nenhum atributo. O piso é o maior valor entre as duas respostas. Exemplo: na acurácia, é a resposta da classe mais frequente, que é benigno no UNSW (0,843) e no CIC (0,939) e ataque no ToN (0,754). Na acurácia balanceada, o piso é 0,500 em qualquer dataset.</p>'
+ cod('passos/p05_linha_de_base/executar.py', 249, 257, 'Código no GitHub (o piso de cada métrica):')
+ '<p><b>Obtido em 07/12/2026: a linha de base em três métricas</b> (média dos três datasets, na validação). Em 07/12/2026 eu ajustei a apresentação: a acurácia balanceada deixou de ser o número de destaque, porque ainda não foi tratada com os orientadores. Nenhum número medido mudou.</p>'
+ tab(['','Acurácia','Acurácia balanceada','F1-macro'], [
 ['Dataset no treino, com os três datasets (cenário A)','0,927','0,928','0,853'],
 ['Dataset no treino, com dois datasets','0,928','0,929','0,854'],
 ['Dataset fora do treino','0,567','0,406','0,383'],
 ['Melhor resposta fixa, sem modelo','0,845','0,500','0,457'],
 ['Erro de desempenho (1 − a métrica, dataset no treino)','0,073','0,072','0,147'],
 ['Erro de generalização (1 − a métrica, dataset fora do treino)','0,433','0,594','0,617']])
+ '<p>Custo: 0,272 microssegundo por registro (mínimo 0,243 e máximo 0,484, em 7 repetições).</p>'
+ fig(P5 + 'figuras/arvore/p05_b_dentro_e_fora_do_treino.png', 'Cada dataset no treino com três datasets, no treino com dois e fora do treino, em três painéis: acurácia, acurácia balanceada e F1-macro, cada um com a linha pontilhada da melhor resposta fixa', 1500, 1150)
+ tab(['Dataset','Métrica','No treino (cenário A)','Fora do treino','Melhor resposta fixa'], [
 ['UNSW','Acurácia','0,967','0,731','0,843 (sempre benigno)'],
 ['UNSW','Acurácia balanceada','0,963','0,460','0,500'],
 ['UNSW','F1-macro','0,941','0,457','0,457 (sempre benigno)'],
 ['ToN','Acurácia','0,942','0,267','0,754 (sempre ataque)'],
 ['ToN','Acurácia balanceada','0,942','0,352','0,500'],
 ['ToN','F1-macro','0,925','0,267','0,430 (sempre ataque)'],
 ['CIC','Acurácia','0,872','0,704','0,939 (sempre benigno)'],
 ['CIC','Acurácia balanceada','0,879','0,405','0,500'],
 ['CIC','F1-macro','0,694','0,426','0,484 (sempre benigno)']])
+ fig(P5 + 'figuras/arvore/p05_a_desempenho.png', 'Métricas do cenário A na validação de cada dataset; no CIC a precisão é 0,311 e o F1-macro é 0,694')
+ fig(P5 + 'figuras/arvore/p05_c_recall_de_ataque_e_de_benigno.png', 'Recall de ataque e de benigno, com o dataset no treino e fora do treino; fora do treino o recall de ataque é 0,066, 0,184 e 0,065')
+ fig(P5 + 'figuras/arvore/p05_d_recall_por_tipo_de_ataque.png', 'Recall de cada tipo de ataque, com o dataset no treino e fora do treino; fora do treino, 12 dos 25 tipos ficam abaixo de 0,100', 1400, 1100)
+ fig(P5 + 'figuras/arvore/p05_e_custo.png', 'Tempo de inferência e tamanho da árvore em cada cenário: 0,272 microssegundo por registro e 10.471 folhas no cenário A')
+ '<p><b>Constatações.</b></p><ul>'
'<li>Em domínio conhecido, a árvore detecta bem: no UNSW e no ToN, as três métricas ficam entre 0,925 e 0,967. O ponto fraco é o CIC. Exemplo: a precisão é 0,311, ou seja, de cada 1.000 alarmes, 689 são falsos.</li>'
'<li>Em domínio não visto, a árvore não supera a melhor resposta fixa em nenhuma das três métricas, em nenhum dos três datasets. Exemplo: no ToN, a acurácia é 0,267 contra 0,754 de quem responde sempre ataque. No F1-macro do UNSW a diferença é mínima: 0,4569 contra 0,4575. O MCC é negativo nos três. Eu esperava uma queda; não esperava que ficasse abaixo do piso. Eu não sei a causa: o passo mede a queda, não a explica.</li>'
'<li>A queda não vem do treino menor. Com o dataset no treino e só dois datasets, as três métricas ficam praticamente iguais às do cenário A. Exemplo: 0,928, 0,929 e 0,854 contra 0,927, 0,928 e 0,853.</li>'
'<li>A árvore decorou o treino: no próprio treino ela erra 3 dos 155.928 registros. Na validação, a acurácia balanceada é 0,963, 0,942 e 0,879. A árvore do cenário A tem profundidade 55 e 10.471 folhas.</li>'
'<li>Por tipo de ataque, fora do treino quase nada é detectado. Exemplo: <code>exploits</code> cai de 0,973 para 0,022 e <code>dos attacks-hulk</code>, de 1,000 para 0,001. Só dois tipos passam de 0,500.</li>'
'<li>Mesmo no treino, a <code>infilteration</code> tem recall de 0,178. É o tipo que tinha registros idênticos a registros benignos no Passo 1.</li>'
'<li>O custo acompanha o tamanho da árvore: com os mesmos 37 atributos, os cenários vão de 0,186 a 0,272 microssegundo por registro, e de 4.655 a 10.471 folhas.</li>'
'<li>As 13 verificações passaram. O teste não foi lido.</li></ul>'
+ '<p><b>O que cada métrica mostra e o que esconde.</b></p>'
+ tab(['Métrica','Piso sem modelo','O que mostra','O que esconde'], [
 ['Acurácia','Muda com o dataset: 0,843, 0,754 e 0,939','A parte dos registros classificados certo','Deixar passar ataque em um dataset com muito benigno. Exemplo: fora do treino, vale 0,704 no CIC, e a árvore detecta 65 de cada 1.000 ataques'],
 ['Acurácia balanceada','0,500 em qualquer dataset','A média do recall de ataque e do recall de benigno; dá para comparar um dataset com outro','Os alarmes falsos em um dataset com muito benigno. Exemplo: com o CIC no treino, vale 0,879 com precisão de 0,311'],
 ['F1-macro','Muda com o dataset: 0,457, 0,430 e 0,484','Pune os alarmes falsos. Exemplo: no mesmo caso do CIC, vale 0,694','Não tem piso fixo, o que atrapalha a comparação entre datasets']])
+ '<p>Com o dataset no treino, a acurácia e a acurácia balanceada quase coincidem: 0,967 e 0,963 no UNSW, 0,942 e 0,942 no ToN, 0,872 e 0,879 no CIC. A diferença aparece fora do treino. Um caso à parte: com o CIC no treino, a acurácia é 0,872, abaixo do piso de 0,939, embora a árvore detecte 887 de cada 1.000 ataques.</p>'
+ '<p><b>Correção de 07/12/2026.</b> Na primeira versão, eu comparei o F1-macro só com quem responde sempre benigno e escrevi que, no ToN fora do treino, ele ficava acima do piso (0,267 contra 0,197). A comparação justa é com a melhor resposta fixa, que no ToN é responder sempre ataque (0,430). Contra ela, fica abaixo.</p>'
+ '<p class="gh"><b>Resultados no GitHub:</b> ' + link(P5 + 'resultados/arvore/p05_resumo.json') + ', ' + link(P5 + 'resultados/arvore/p05_metricas.csv') + ' e ' + link(P5 + 'resultados/arvore/p05_recall_por_tipo_de_ataque.csv') + '</p>'
+ '<p class="gh"><b>Nota do passo no GitHub:</b> ' + link(P5 + 'NOTA.md') + '</p>'

'<h3>10. Os próximos passos</h3>'
+ tab(['Passo','O que faz','Situação'], [
 ['6. NSGA-II, 1ª passada','Dois objetivos: erro e número de atributos. A quantidade é a da solução da fronteira mais próxima do ponto ideal (erro 0 e nenhum atributo), com os dois eixos de 0 a 1','A fazer'],
 ['7. NSGA-II, 2ª passada','Quantidade de atributos fixa; três objetivos. População de 24, 100 gerações, seed 42','A fazer']])
+ '<p><b>Como a quantidade de atributos sai da 1ª passada (decisão de 07/12/2026).</b> Eu uso o critério que o orientador indicou: o ideal é o que estiver mais próximo de 0. Eu leio 0 como o ponto ideal dos dois objetivos, erro 0 e nenhum atributo, que não é alcançável e serve só de referência para medir a distância. Exemplo: com os dois eixos de 0 a 1, eu fico com a solução da fronteira de menor distância até a origem, e a quantidade de atributos dela é a que vai fixa para a 2ª passada. Eu larguei a regra anterior, de tolerância fixa no erro, porque era decisão minha e tinha um parâmetro arbitrário. Falta confirmar com o orientador a leitura de 0 e como colocar os eixos na mesma escala.</p>'
+ '<p><b>Regras do ritmo.</b> Um passo só começa depois que o anterior foi validado. Os passos 1 a 4, que preparam os dados, são mostrados aos orientadores antes de qualquer NSGA-II.</p>'

'<h3>11. Como rodar cada passo</h3>'
+ tab(['Onde','O que fazer'], [
 ['Máquina virtual Linux, na pasta do projeto','<code>git pull</code>'],
 ['Máquina virtual Linux','<code>python passos/p05_linha_de_base/executar.py</code> (exemplo com o Passo 5)'],
 ['Máquina virtual Linux','<code>git add passos/p05_linha_de_base</code>, depois <code>git commit</code> e <code>git push</code>'],
 ['Qualquer máquina com o repositório','<code>python passos/p05_linha_de_base/executar.py --redesenhar</code> refaz o resumo e as figuras do Passo 5 a partir dos resultados gravados, sem ler os datasets e sem treinar'],
 ['Qualquer máquina','<code>pytest</code> roda os 38 testes, com datasets pequenos criados na hora']])
+ '<p>Os datasets e os arquivos grandes ficam só na máquina Linux. Para o GitHub vão o código, as notas, as tabelas pequenas e os gráficos.</p>'

'<h3>12. O que ainda não sei</h3><ul>'
'<li>Por que a árvore fica abaixo da referência sem modelo em um dataset que não viu. A linha de base mede a queda, não a explica.</li>'
'<li>Quanto os números da linha de base variam por acaso: foi uma seed só.</li>'
'<li>Qual métrica será o erro do NSGA-II: acurácia, acurácia balanceada ou F1-macro. A linha de base mostra as três lado a lado; a escolha é dos orientadores.</li>'
'<li>Quanto pesa, na detecção, o treino não ter nenhum registro de <code>ftp-bruteforce</code> e de <code>dos attacks-slowhttptest</code>, e ter 3 ou 4 registros de outros três tipos.</li>'
'<li>As decisões marcadas como “a confirmar” ainda não passaram pelos orientadores: os 37 atributos, a estratificação pelo tipo, o sorteio ao acaso no balanceamento, a medida de generalização, a leitura do critério do mais próximo de 0 e o tempo de inferência como custo.</li>'
'<li>Se a árvore continua sem limite de profundidade. Na linha de base, o custo acompanhou o tamanho da árvore, e não o número de atributos, que era o mesmo.</li>'
'<li>Como ficará o multiclasse, que o orientador 2 prefere, com nomes de ataque que quase não coincidem entre os datasets.</li></ul>')

LU = (
'<p><b>Em uma frase: eu desmontei a oficina, guardei o que tinha feito em uma caixa etiquetada e comecei de novo, um passo por vez, conferindo cada conta antes de dar o passo seguinte.</b></p>'
+ tab(['Passo','Imagem','Exemplo'], [
 ['1. Retrato','Abrir os três álbuns de fotos e contar o que tem dentro','O álbum do UNSW tem 1.986.745 fotos, mas só 236.929 fotos diferentes'],
 ['2. Limpeza','Tirar as fotos repetidas e as fotos com duas legendas','No CIC, 1.506.088 fotos de morador eram idênticas a 9.638 fotos de um tipo de ladrão'],
 ['3. Divisão','Separar cada álbum em três montes: estudo, simulado e prova','O monte de prova do UNSW ficou com 35.535 fotos'],
 ['4. Treino balanceado','Deixar só o monte de estudo meio a meio, e do mesmo tamanho nos três prédios, tirando as fotos por sorteio','Ficaram 51.976 fotos de cada prédio; dois tipos raros de ladrão do CIC ficaram sem nenhuma foto'],
 ['5. Linha de base','O vigia estuda olhando todos os 37 detalhes de cada foto e faz o primeiro simulado: nos prédios que estudou e em um prédio escondido','De cada 100 ladrões, pegou 93 nos prédios que estudou e cerca de 10 no prédio escondido']])
+ '<p><b>Previsto e obtido.</b> Antes de cada passo eu escrevo quanto espero achar. Depois comparo. Exemplo: no Passo 2 eu previ que sobrariam 236.912 registros no UNSW, e sobraram 236.912. No Passo 3 eu previ 165.840 registros no treino do UNSW, e ficaram 165.840.</p>'
'<div class="voz on" data-v="10"><b>Aos 10 anos — entender.</b><p>Os professores disseram que meu trabalho estava bagunçado, como uma mochila em que não dá para achar o caderno. Então eu esvaziei a mochila e arrumei de novo: cada coisa em uma pasta com número.</p><p>Depois olhei os álbuns de fotos que o vigia usa para estudar. Quase todas as fotos eram repetidas. Exemplo: de cada 100 fotos do UNSW, 88 eram cópia de outra. Eu tirei as cópias.</p><p>Também achei fotos iguais com legendas diferentes: uma dizia “morador” e a outra, “ladrão”. Como ninguém consegue acertar as duas, tirei as duas.</p><p>Depois o vigia fez o primeiro simulado. Nos prédios que ele estudou, foi bem. Exemplo: de cada 100 ladrões, pegou 93. Aí eu escondi as fotos de um prédio, deixei ele estudar só os outros dois e fiz o simulado no prédio escondido. Foi mal: de cada 100 ladrões, pegou cerca de 10. Um vigia preguiçoso, que dá sempre a mesma resposta sem olhar a foto, tiraria nota igual ou maior.</p><p><i>Experimente:</i> se de cada 100 fotos 88 são cópia, quantas são diferentes? (12.)</p></div>\n'
'<div class="voz" data-v="15"><b>Aos 15 anos — dominar.</b><p>O pipeline novo tem uma ordem fixa: limpar, dividir, balancear só o treino e só então treinar e buscar. Cada passo tem um script, uma nota e gráficos, e eu só sigo quando o anterior foi conferido.</p><p>A limpeza muda os datasets mais do que eu esperava. Exemplo: ficam 11,9 % do UNSW, 18,8 % do ToN e 46,8 % do CIC. E o tipo de ataque mais comum passa a ser mais da metade dos ataques: <code>exploits</code> (59,3 %), <code>xss</code> (51,2 %) e <code>dos attacks-hulk</code> (57,4 %).</p><p>A divisão em 70, 15 e 15 é estratificada: o sorteio é feito dentro de cada tipo. Exemplo: um tipo com 15 registros fica com 11, 2 e 2; em um sorteio simples, ele teria 17,0 % de chance de sumir da validação ou do teste.</p><p>O Passo 5 é a linha de base: uma árvore de decisão com os 37 atributos, sem NSGA-II. A mesma árvore é treinada quatro vezes: uma com os três datasets, e três deixando um dataset de fora, que é onde eu meço a generalização. Eu meço com três notas lado a lado, porque os orientadores ainda não escolheram qual vale: a acurácia (a parte das respostas certas), a acurácia balanceada (a média do recall de ataque e do recall de benigno) e o F1-macro (que também desconta os alarmes falsos). Exemplo: com o dataset no treino, elas dão 0,927, 0,928 e 0,853; com ele fora, 0,567, 0,406 e 0,383. Fora do treino, nenhuma supera quem dá sempre a mesma resposta, que tira 0,845, 0,500 e 0,457.</p><p><i>Mini-desafio:</i> por que balancear só o treino? (Porque o modelo aprende no treino; a validação e o teste servem para medir, e devem se parecer com o dataset como ele é.)</p></div>\n'
'<div class="voz" data-v="35"><b>Aos 35 anos — virar expert.</b><ul>'
'<li>O recomeço separa o que os orientadores pediram do que eu decidi. No <code>ORIENTACOES.md</code>, cada decisão tem a origem, e as minhas ficam marcadas como “a confirmar”.</li>'
'<li>Retirar cópias antes do random undersampling é o procedimento que o orientador 1 chamou de comum. Sem cópias, a divisão estratificada simples já impede vazamento entre treino e teste.</li>'
'<li>O conflito do CIC (1.506.088 benignos idênticos a 9.638 registros de <code>infilteration</code>) vira 1.298 registros depois das cópias. Foram retirados.</li>'
'<li>O binário foi aceito para o primeiro resultado. O orientador 2 prefere multiclasse com balanceamento por classe, e a dominância de um tipo por dataset é o argumento dele. O obstáculo é que só 2 dos 30 nomes de ataque aparecem em mais de um dataset.</li>'
'<li>A generalização será medida treinando em dois datasets e testando no terceiro. Treinar com os três e testar nos três mede desempenho em vários domínios, e não generalização.</li>'
'<li>A linha de base (Passo 5, executada em 07/12/2026, aguardando a minha validação) é o primeiro modelo treinado; o NSGA-II ainda não rodou. Ela é medida em três métricas lado a lado, cada uma com o piso da melhor resposta fixa. A acurácia balanceada ainda não foi tratada com os orientadores, e nenhuma métrica é apresentada como o erro.</li>'
'<li>Com o dataset no treino: acurácia de 0,927, acurácia balanceada de 0,928 e F1-macro de 0,853. Fora do treino: 0,567, 0,406 e 0,383. Custo: 0,272 microssegundo por registro.</li>'
'<li>Fora do treino, a árvore não supera a melhor resposta fixa em nenhuma das três métricas, em nenhum dos três datasets, e o MCC é negativo. Exemplo: no CIC, ela detecta 65 de cada 1.000 ataques. Eu não sei a causa: o passo mede a queda, não a explica.</li>'
'<li>A queda não vem do treino menor: com o dataset no treino e só dois datasets, as três métricas ficam em 0,928, 0,929 e 0,854.</li>'
'<li>Cada métrica esconde uma coisa. Exemplo: com o CIC no treino, a precisão é 0,311; a acurácia balanceada vale 0,879 e o F1-macro, 0,694. Já a acurácia fora do treino vale 0,704 no CIC, com 65 de cada 1.000 ataques detectados.</li>'
'<li>A árvore sem limite de profundidade decorou o treino (erra 3 de 155.928 registros), e o custo acompanhou o tamanho dela: de 0,186 a 0,272 microssegundo por registro, com os mesmos 37 atributos.</li>'
'<li>Foi uma seed só. Eu não sei quanto estes números variam por acaso.</li></ul></div>\n'
'<div class="mente"><b>Onde a analogia mente:</b> “fotos repetidas” sugere erro de quem montou o álbum; registros idênticos podem ser tráfego real que se repete, e ao tirá-los eu perco a informação de quais padrões são mais frequentes. “Duas legendas” sugere engano de rotulagem; pode ser que os 37 atributos simplesmente não bastem para separar aquele ataque do tráfego normal. E “monte de prova” sugere que a prova já foi feita: o teste só será lido uma vez, no fim, e ainda não foi. “O vigia foi mal no prédio escondido” sugere que ele estudou pouco; a nota dele nos prédios que estudou é a mesma com dois ou com três prédios no monte de estudo, então o problema é o prédio ser desconhecido. E “o vigia preguiçoso tiraria nota igual ou maior” não quer dizer que o vigia de verdade chuta: ele erra de forma sistemática, e eu não sei por quê.</div>')

assert '`' not in EX + LU and '${' not in EX + LU
bloco = '{id:"rec",t:"Recomeço (04/12/2026)",temas:["Recomeço"],ex:`' + EX + '`,lu:`' + LU + '`},\n'


ALTERA = [('q:"Quais são os três números da linha de base com a árvore?",a:"Desempenho: erro de 0,072. Generalização: erro de 0,594. Os dois pela acurácia balanceada. Custo: 0,272 microssegundo por registro. Ex.: pelo F1-macro os erros são 0,147 e 0,617. São os números contra os quais as seleções do NSGA-II serão comparadas."', 'q:"Quais são os números da linha de base com a árvore?",a:"Com o dataset no treino: acurácia de 0,927, acurácia balanceada de 0,928 e F1-macro de 0,853. Fora do treino: 0,567, 0,406 e 0,383. Custo: 0,272 microssegundo por registro. Ex.: o erro de generalização é 1 − a métrica, ou seja, 0,433, 0,594 ou 0,617, conforme a métrica. Qual delas é o erro do NSGA-II ainda não foi decidido com os orientadores."'), ('q:"O que aconteceu com a árvore em um dataset que ela não viu?",a:"Ficou pior do que não ter modelo. A acurácia balanceada foi 0,460 no UNSW, 0,352 no ToN e 0,405 no CIC, todas abaixo de 0,500, com MCC negativo. Ex.: de cada 1.000 ataques do CIC, a árvore detecta 65. Com o dataset no treino, a média é 0,928. Eu não sei a causa: o passo mede a queda, não a explica."', 'q:"O que aconteceu com a árvore em um dataset que ela não viu?",a:"Ela não superou a melhor resposta fixa em nenhuma das três métricas, em nenhum dos três datasets, e o MCC ficou negativo. Ex.: a acurácia balanceada foi 0,460 no UNSW, 0,352 no ToN e 0,405 no CIC, contra o piso de 0,500; de cada 1.000 ataques do CIC, a árvore detecta 65. Eu não sei a causa: o passo mede a queda, não a explica."'), ('q:"A queda fora do treino vem de treinar com menos registros?",a:"Não. Com o dataset no treino e só dois datasets (103.952 registros), a acurácia balanceada média é 0,929, praticamente igual à do treino com três (0,928). Ex.: o UNSW tem 0,963 com três datasets no treino, 0,966 com dois e 0,460 quando fica de fora. A queda vem de o domínio não ter sido visto."', 'q:"A queda fora do treino vem de treinar com menos registros?",a:"Não. Com o dataset no treino e só dois datasets (103.952 registros), as três métricas ficam praticamente iguais às do treino com três. Ex.: acurácia de 0,928 contra 0,927, acurácia balanceada de 0,929 contra 0,928 e F1-macro de 0,854 contra 0,853. A queda vem de o domínio não ter sido visto."'), ('q:"O que a linha de base mostrou sobre F1-macro e acurácia balanceada?",a:"Que cada uma esconde uma coisa. No CIC com o dataset no treino, o F1-macro é 0,694 e a acurácia balanceada é 0,879, porque a precisão é 0,311 e só o F1-macro pune os alarmes falsos. Ex.: fora do treino, a acurácia balanceada mostra os três datasets abaixo do piso de 0,500; o piso do F1-macro muda com o dataset, 0,457, 0,197 e 0,484."', 'q:"O que cada métrica da linha de base mostra e o que esconde?",a:"A acurácia tem piso que muda com o dataset e esconde ataque que passa onde há muito benigno. A acurácia balanceada tem piso fixo de 0,500 e esconde os alarmes falsos. O F1-macro pune os alarmes falsos, mas o piso dele muda com o dataset. Ex.: com o CIC no treino, a precisão é 0,311; a acurácia balanceada vale 0,879 e o F1-macro, 0,694."'), ('q:"A árvore sem limite de profundidade decorou o treino?",a:"Sim. No próprio treino a acurácia balanceada é 1,000; na validação é 0,963, 0,942 e 0,879. A árvore do cenário A tem profundidade 55 e 10.471 folhas. Ex.: os únicos erros no treino são 3 ataques classificados como benigno, compatíveis com as 3 combinações de atributos com rótulos diferentes entre datasets."', 'q:"A árvore sem limite de profundidade decorou o treino?",a:"Sim. No próprio treino ela erra 3 dos 155.928 registros; na validação, a acurácia balanceada é 0,963, 0,942 e 0,879. A árvore do cenário A tem profundidade 55 e 10.471 folhas. Ex.: os 3 erros no treino são ataques classificados como benigno, compatíveis com as 3 combinações de atributos com rótulos diferentes entre datasets."')]
NOVOS = [
 (2,'O que é a melhor resposta fixa, o piso sem modelo?',
  'É a nota de quem não aprendeu nada: responde sempre benigno ou sempre ataque, sem olhar nenhum atributo. O piso de cada métrica é o maior valor entre as duas respostas. Ex.: na acurácia, o piso é 0,843 no UNSW (sempre benigno), 0,754 no ToN (sempre ataque) e 0,939 no CIC (sempre benigno); na acurácia balanceada, é 0,500 em qualquer dataset.'),
 (3,'Por que a acurácia balanceada não é o número de destaque da linha de base?',
  'Porque ela ainda não foi tratada com os orientadores. A linha de base mostra a acurácia, a acurácia balanceada e o F1-macro lado a lado, cada uma com o seu piso, e nenhuma é apresentada como o erro. Ex.: com o dataset fora do treino, as médias são 0,567, 0,406 e 0,383, contra pisos de 0,845, 0,500 e 0,457. A escolha é dos orientadores.'),
 (3,'Por que a acurácia comum, sozinha, engana na linha de base?',
  'Porque o piso dela depende da proporção de benignos do dataset, e um mesmo valor quer dizer coisas diferentes. Ex.: fora do treino, a acurácia no CIC é 0,704 e parece razoável, mas a árvore detecta 65 de cada 1.000 ataques, e quem responde sempre benigno tira 0,939. Com o dataset no treino, ela quase coincide com a acurácia balanceada: 0,967 e 0,963 no UNSW.'),
]
def cartoes(s):
    for a, b in ALTERA:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    linhas = []
    for n, q, a in NOVOS:
        assert '"' not in q and '"' not in a and s.count(q) == 0, q
        linhas.append('{n:%d,t:"Recomeço",q:"%s",a:"%s"},' % (n, q, a))
    ultimo = list(re.finditer(r'^\{n:.*\},$', s, flags=re.M))[-1]
    assert s[ultimo.end():].lstrip().startswith('];')
    return s[:ultimo.end()] + '\n' + '\n'.join(linhas) + s[ultimo.end():]

e = open('estudo.html', encoding='utf-8').read()
a, b = e.index('{id:"rec"'), e.index('{id:"c1",t:"Camada 1')
assert e.count('{id:"rec"') == 1 and a < b
e = e[:a] + bloco + e[b:]
antes = len(re.findall(r'^\{n:', e, flags=re.M)); e = cartoes(e)
print('estudo: cartões', antes, '->', len(re.findall(r'^\{n:', e, flags=re.M)), '| tamanho', len(e), '| bloco', len(bloco))
open('estudo.html', 'w', encoding='utf-8').write(e)
f = open('flashcards.html', encoding='utf-8').read()
antes = len(re.findall(r'^\{n:', f, flags=re.M)); f = cartoes(f)
print('flashcards: cartões', antes, '->', len(re.findall(r'^\{n:', f, flags=re.M)))
open('flashcards.html', 'w', encoding='utf-8').write(f)
