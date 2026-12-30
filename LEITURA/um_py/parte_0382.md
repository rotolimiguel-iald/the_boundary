<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 382 de 542 · reading edition, part 382 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 356.738 a 357.310 do um.py; bytes [71207585, 71283553) da fonte (o original exato desta faixa: `curl -L -r 71207585-71283552 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0381.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0383.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0382.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
356738          'produto dos fatores de cada cláusula é o operador da trava do custo (\\texttt{product\\_\\allowbreak{}eq\\_\\allowbreak{}travaOp}), e a sua leitura '
356739          'inscrita é a partição dividida por $2^n$ (\\texttt{read\\_\\allowbreak{}inscribed\\_\\allowbreak{}product}), o mesmo escalar que as duas faces de '
356740          'Jones compõem e que o psíon inscrito lê (\\texttt{contraction\\_\\allowbreak{}partition}, \\texttt{contraction\\_\\allowbreak{}psion}) [REAL]. A '
356741          'inscrição da fórmula inteira guarda um escalar no posto de Fock (\\texttt{full\\_\\allowbreak{}inscription}); as inscrições de cada cláusula, vistas '
356742          'em separado, não determinam o veredito da conjunção (\\texttt{individual\\_\\allowbreak{}inscriptions\\_\\allowbreak{}insufficient}), e multiplicar '
356743          'os fatores antes de ler guarda a atribuição que eles compartilham (\\texttt{joint\\_\\allowbreak{}weight\\_\\allowbreak{}gap}) [REAL]. O custo de uma '
356744          'atribuição se lê na fita por uma máquina de 20 vezes o comprimento da entrada mais 5 passos, e é o coeficiente do produto de Jones nessa atribuição '
356745          '(\\texttt{outputs}, \\texttt{rawCost\\_\\allowbreak{}eq\\_\\allowbreak{}custoCNF}, '
356746          '\\texttt{jones\\_\\allowbreak{}coordinate\\_\\allowbreak{}from\\_\\allowbreak{}tape}) [REAL].',
356747          '\\item \\textbf{O numerador inteiro} (módulos ExactReturnInteger, IntegralJonesSweep, JonesCountDigit, ReturnThreshold): na carga escolhida, a '
356748          'leitura exata de Jones é um inteiro dividido por uma potência de dois (\\texttt{exact\\_\\allowbreak{}contraction}); a fórmula tem solução exatamente '
356749          'quando esse numerador alcança a potência (\\texttt{verdict}), e ele cabe em n + (n + 1)$\\cdot$m + 1 bits (\\texttt{numerator\\_\\allowbreak{}fits}) '
356750          '[REAL]. O quociente inteiro é a contagem exata das soluções, e uma divisão com resto recupera o número de atribuições de cada custo '
356751          '(\\texttt{model\\_\\allowbreak{}count}, \\texttt{histogram\\_\\allowbreak{}digit}) [REAL]. Com a carga de uma oitava, qualquer aproximação da '
356752          'partição com erro menor que 1/4 decide e recupera a contagem (\\texttt{octave\\_\\allowbreak{}read\\_\\allowbreak{}correct}, '
356753          '\\texttt{approximate\\_\\allowbreak{}partition\\_\\allowbreak{}recovers\\_\\allowbreak{}count}, '
356754          '\\texttt{saturated\\_\\allowbreak{}octave\\_\\allowbreak{}read\\_\\allowbreak{}correct}) [REAL]. O espaço do registro é polinomial; o tempo para '
356755          'obter o seu valor é outra grandeza, e não tem aqui cota polinomial [OPEN].',
356756          '\\item \\textbf{A leitura por máscaras} (módulos MaskSupportJones, ProjectedJonesRead, JonesGuardedRead): a leitura do que resta da fórmula fatora '
356757          'pelas coordenadas ativas (\\texttt{read\\_\\allowbreak{}factor}, \\texttt{integer\\_\\allowbreak{}factor}), e dois ramos que concordam no suporte se '
356758          'juntam antes da consulta, com as multiplicidades exatas (\\texttt{merged\\_\\allowbreak{}step}, \\texttt{merge\\_\\allowbreak{}disjoint}); a corrida '
356759          'inteira devolve o numerador exato, com no máximo 2 elevado ao número de sobreposições folhas (\\texttt{run\\_\\allowbreak{}exact}, '
356760          '\\texttt{leaves\\_\\allowbreak{}le}), e decide (\\texttt{output}) [REAL]. Na fórmula guardada o retorno inteiro nunca é nulo; restrito ao lado falso '
356761          'do bit distinguido, é não nulo exatamente quando a fórmula original tem solução (\\texttt{whole\\_\\allowbreak{}return}, '
356762          '\\texttt{restricted\\_\\allowbreak{}return}, \\texttt{restricted\\_\\allowbreak{}degenerate}), e a diferença entre uma solução única e nenhuma é 1 '
356763          'dividido por 2 elevado a n + 1 (\\texttt{singleton\\_\\allowbreak{}gap}) [REAL].',
356764          '\\end{itemize}',
356765          '\\subsection*{7. As passagens que decidem e as reduções que preservam o veredito}',
356766          '\\begin{itemize}',
356767          '\\item \\textbf{O resíduo do eco} (módulos EchoResidual, EchoResidualTM2): toda fórmula se transforma, por uma máquina polinomial, numa fórmula sem '
356768          'cláusula vazia e com uma unidade negativa, com o mesmo veredito e o comprimento no máximo duas vezes o da entrada mais dois '
356769          '(\\texttt{reduction\\_\\allowbreak{}spec}); nela a passagem linear sempre pede continuação (\\texttt{guard\\_\\allowbreak{}defers}, '
356770          '\\texttt{continuation}) [REAL]. Um leitor polinomial para essas entradas habitaria a fronteira '
356771          '(\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}residual\\_\\allowbreak{}reader}) [REAL]; ele não está construído [OPEN].',
356772          '\\item \\textbf{A poda de cláusulas} (módulos VerdictClausePruning, PruningReader, ComponentUnitReader): retirar as cláusulas repetidas preserva cada '
356773          'verificação por atribuição e o veredito (\\texttt{preserves\\_\\allowbreak{}verification}, \\texttt{preserves\\_\\allowbreak{}verdict}), com um '
356774          'número de comparações coberto pelo quadrado do comprimento da fita (\\texttt{comparisons\\_\\allowbreak{}on\\_\\allowbreak{}tape}) [REAL]. Uma '
356775          'cláusula é redundante exatamente quando a fórmula com o veto dela não tem solução (\\texttt{redundant\\_\\allowbreak{}correct}); e, numa fórmula que '
356776          'tem solução, a redundância de uma unidade se lê na componente das variáveis ligadas a ela (\\texttt{unitReader\\_\\allowbreak{}correct}, '
356777          '\\texttt{component\\_\\allowbreak{}least}) [REAL].',
356778          '\\item \\textbf{A eliminação com subsunção} (módulo SubsumingMerge): o teste de implicação por subsunção responde verdadeiro exatamente quando toda '
356779          'cláusula de uma fórmula contém alguma cláusula da outra, e é correto (\\texttt{implication\\_\\allowbreak{}test}, '
356780          '\\texttt{implication\\_\\allowbreak{}sound}), com as comparações cobertas pelo produto das massas (\\texttt{comparison\\_\\allowbreak{}cost}); a '
356781          'junção fatorada dos dois ramos é satisfeita exatamente onde um deles o é (\\texttt{factored\\_\\allowbreak{}read}, '
356782          '\\texttt{assemble\\_\\allowbreak{}read}), tem as cláusulas comuns mais o produto das diferenças (\\texttt{factor\\_\\allowbreak{}size}, '
356783          '\\texttt{generated\\_\\allowbreak{}pairs}), e não gera par quando um ramo traz a cláusula vazia ou quando uma unidade fixa o pivô '
356784          '(\\texttt{empty\\_\\allowbreak{}branch\\_\\allowbreak{}skips\\_\\allowbreak{}pairs}, \\texttt{forced\\_\\allowbreak{}pivot}); a eliminação assim '
356785          'escrita coincide com a do leitor e decide (\\texttt{project\\_\\allowbreak{}read}, \\texttt{solver\\_\\allowbreak{}eq}, '
356786          '\\texttt{raw\\_\\allowbreak{}output}) [REAL]. O produto das diferenças não tem aqui cota polinomial ao longo da eliminação [OPEN].',
356787          '\\item \\textbf{O que uma continuação distingue} (módulos ClauseContinuation, ThreeClauseProfile): duas fórmulas dão o mesmo veredito depois de toda '
356788          'continuação exatamente quando cada uma implica as cláusulas da outra (\\texttt{context\\_\\allowbreak{}equivalence}); na largura três, bastam '
356789          'continuações de até três cláusulas unitárias (\\texttt{three\\_\\allowbreak{}unit\\_\\allowbreak{}suffixes\\_\\allowbreak{}suffice}), e a igualdade '
356790          'das respostas a um número polinomial de perguntas listadas é necessária e suficiente (\\texttt{profile\\_\\allowbreak{}exact}, '
356791          '\\texttt{profile\\_\\allowbreak{}size}) [REAL]. Responder a essas perguntas tem o seu custo: a pergunta pela cláusula vazia já é o problema inteiro '
356792          '(\\texttt{empty\\_\\allowbreak{}clause\\_\\allowbreak{}query}) [REAL].',
356793          '\\item \\textbf{O leitor por marcas} (módulos MonotoneSupport, RawSupportReader): o leitor que marca os literais e consulta a consistência decide '
356794          '(\\texttt{readMarked\\_\\allowbreak{}correct}, \\texttt{readRaw\\_\\allowbreak{}correct}), e sobre cláusulas unitárias faz no máximo uma consulta por '
356795          'literal mais uma (\\texttt{linear\\_\\allowbreak{}checks\\_\\allowbreak{}unit}) [REAL].',
356796          '\\item \\textbf{A cobertura das cláusulas por colunas} (módulos UnaryColumns, UnaryColumnPass, UnaryColumnBudget, ClauseCoverDP, ClauseCoverDigit, '
356797          'RepeatedSweepTM2, ColumnCoverMachine, HandoffDecodeTM2, ColumnCoverPipeline): para um número m de linhas, a fronteira é um conjunto de máscaras das '
356798          'cláusulas ainda por cobrir, com no máximo 2 elevado a m máscaras (\\texttt{frontier\\_\\allowbreak{}size}). Retirar a coluna de um nome avança a '
356799          'fronteira com os mesmos desfechos (\\texttt{mem\\_\\allowbreak{}advance}, \\texttt{step\\_\\allowbreak{}outcome}, '
356800          '\\texttt{step\\_\\allowbreak{}iff}); no início ela é viável exatamente quando a fórmula tem solução (\\texttt{initial\\_\\allowbreak{}iff}), e no fim '
356801          'exatamente quando traz a máscara vazia (\\texttt{terminal\\_\\allowbreak{}iff}) [REAL]. Uma passada sobre a fita retira a coluna e devolve a fórmula '
356802          'sem ela (\\texttt{run\\_\\allowbreak{}spec}); a massa cai a cada passada (\\texttt{peel\\_\\allowbreak{}smaller}) e a fita tem a massa, mais o número '
356803          'de cláusulas, mais dois símbolos (\\texttt{tape\\_\\allowbreak{}length}); a saída de uma passada não é mais longa que a entrada '
356804          '(\\texttt{pass\\_\\allowbreak{}length}), e uma máquina de varreduras repetidas faz n passadas em no máximo n(2L + 2) passos (\\texttt{Runs.bound}) '
356805          '[REAL]. Para cada m, a máquina que guarda a fronteira no controle decide toda fórmula de até m cláusulas (\\texttt{final\\_\\allowbreak{}spec}, '
356806          '\\texttt{verdict}), dá o eco do veredito dentro de (L + 1)(2L + 2) passos (\\texttt{verdict\\_\\allowbreak{}echo}) e lê o dígito da escala de '
356807          '$\\beta$ (\\texttt{digit\\_\\allowbreak{}of\\_\\allowbreak{}outcomes}, \\texttt{initial\\_\\allowbreak{}cost\\_\\allowbreak{}iff}, '
356808          '\\texttt{bounded\\_\\allowbreak{}digit}, \\texttt{raw\\_\\allowbreak{}return}, \\texttt{effective\\_\\allowbreak{}bit}) [REAL]; a decodificação da '
356809          'entrega do dígito projetado volta à fita crua (\\texttt{decode\\_\\allowbreak{}raw}, \\texttt{decode\\_\\allowbreak{}handoff}) [REAL]. É uma máquina '
356810          'para cada m, com a fronteira inteira no controle; não é a máquina única que a fronteira clássica pede.',
356811          '\\end{itemize}',
356812          '\\subsection*{8. As medidas do custo}',
356813          '\\begin{itemize}',
356814          '\\item \\textbf{A primeira tabela do leitor do mínimo} (módulos FactorPeakCost, CompactCappedWidth, CappedFactorWidth, TableLengthGrowth, '
356815          'DominanceFallback): numa família de três cláusulas distintas com k + 1 nomes, a fita tem (k + 1)(k + 2) + 6 símbolos e a primeira tabela do leitor '
356816          'tem pelo menos $2^k$ células (\\texttt{tape\\_\\allowbreak{}length}, \\texttt{raw\\_\\allowbreak{}cells}), também com a eliminação compacta e também '
356817          'com a regra de dominância (\\texttt{first\\_\\allowbreak{}table}); uma tabela de $2^k$ entradas passa de qualquer polinômio nesse comprimento '
356818          '(\\texttt{exceeds}). Logo nenhum polinômio no comprimento da fita cobre a primeira tabela deste leitor, nem nas entradas em que a passagem linear não '
356819          'decide (\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}table\\_\\allowbreak{}size}, '
356820          '\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}on\\_\\allowbreak{}misses}) [REAL]. É a medida desta realização: não diz o que outra máquina '
356821          'faz.',
356822          '\\item \\textbf{A busca com código compartilhado} (módulos SharedResidualBudget, SharedResidualRefusal): o avaliador decide toda fórmula com um '
356823          'número de despachos coberto pelo comprimento L da fita vezes 2 elevado à raiz de 2(L $-$ 1) '
356824          '(\\texttt{all\\_\\allowbreak{}frontier\\_\\allowbreak{}inputs}), que é subexponencial; uma recusa dele visitou os dois ramos de todo nó interno '
356825          '(\\texttt{refusal\\_\\allowbreak{}visits}), e nenhum polinômio cobre os seus despachos '
356826          '(\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}dispatch\\_\\allowbreak{}bound}) [REAL].',
356827          '\\item \\textbf{Os leitores por marcas e por poda} (módulos MonotoneSupportCost, RawSupportCost, GuardedPruningCost, ProjectedReadGrowth): o leitor '
356828          'por marcas faz 4$\\cdot$$2^k$ $-$ 1 consultas numa família cuja fita tem 4k + 10 símbolos '
356829          '(\\texttt{direct\\_\\allowbreak{}reader\\_\\allowbreak{}and\\_\\allowbreak{}actual\\_\\allowbreak{}input}, '
356830          '\\texttt{hard\\_\\allowbreak{}checks\\_\\allowbreak{}and\\_\\allowbreak{}input}); a poda composta com a guarda faz pelo menos $2^k$ verificações '
356831          '(\\texttt{composition\\_\\allowbreak{}checks}, \\texttt{costly\\_\\allowbreak{}insertion}); e o avaliador projetado visita $2^k$ folhas em dois '
356832          'blocos iguais de k unidades distintas, e uma folha depois de retiradas as repetições (\\texttt{raw\\_\\allowbreak{}leaf\\_\\allowbreak{}count}, '
356833          '\\texttt{raw\\_\\allowbreak{}dedup\\_\\allowbreak{}leaf\\_\\allowbreak{}count}, \\texttt{repeated\\_\\allowbreak{}units}), para uma fita de k$^2$ + '
356834          '3k + 2 símbolos [REAL].',
356835          '\\item \\textbf{Um resumo que responde a mais uma unidade guarda a atribuição inteira} (módulo CompressionRetainsAssignment): um resumo que se '
356836          'atualiza com as cláusulas e responde, para toda fórmula, se ela continua tendo solução com mais uma cláusula unitária, distingue todas as atribuições '
356837          'completas, e por isso tem pelo menos $2^n$ estados (\\texttt{distinguishes\\_\\allowbreak{}posts}, '
356838          '\\texttt{number\\_\\allowbreak{}of\\_\\allowbreak{}posts}) [REAL]. E o bit de duas subconsultas não determina o bit da consulta com uma cláusula a '
356839          'mais (\\texttt{support\\_\\allowbreak{}pair\\_\\allowbreak{}does\\_\\allowbreak{}not\\_\\allowbreak{}determine\\_\\allowbreak{}clause}, no módulo '
356840          'MonotoneSupport) [REAL].',
356841          '\\item \\textbf{A fronteira de máscaras} (módulos ClauseCoverWidth, ColumnCoverObstruction): na família de r pares de unidades opostas, cada '
356842          'atribuição deixa uma máscara diferente de cláusulas falhadas, e as 2 elevado a r máscaras formam uma anticadeia '
356843          '(\\texttt{attainable\\_\\allowbreak{}width}, \\texttt{attainable\\_\\allowbreak{}antichain}), para uma fita de no máximo 2r(r + 2) + 2 símbolos '
356844          '(\\texttt{tape\\_\\allowbreak{}bound}); a passagem linear não decide essas entradas (\\texttt{sample\\_\\allowbreak{}units}), e nenhum polinômio no '
356845          'comprimento da fita cobre a fronteira final nelas (\\texttt{final\\_\\allowbreak{}width}, '
356846          '\\texttt{exceeds\\_\\allowbreak{}on\\_\\allowbreak{}misses}); a família da regra de dominância tem solução (\\texttt{family\\_\\allowbreak{}bit}) '
356847          '[REAL]. É a medida desta realização.',
356848          '\\end{itemize}',
356849          '\\subsection*{9. As portas lidas pelo psibit e a condição de contorno}',
356850          '\\begin{itemize}',
356851          '\\item \\textbf{O ou-exclusivo lido pelo psibit} (módulos XorPsibit, NoReaderlessMachine): preparar, refletir e ler devolve o ou-exclusivo dos dois '
356852          'bits (\\texttt{xor\\_\\allowbreak{}read\\_\\allowbreak{}by\\_\\allowbreak{}psibit}), e a reflexão conserva o peso '
356853          '(\\texttt{weight\\_\\allowbreak{}reflect}); depois do colapso os dois valores ficam indistinguíveis '
356854          '(\\texttt{collapse\\_\\allowbreak{}bits\\_\\allowbreak{}collapse\\_\\allowbreak{}together}). Nenhuma máquina que leia só o estado depois do colapso, '
356855          'ou só o peso, realiza o ou-exclusivo (\\texttt{no\\_\\allowbreak{}post\\_\\allowbreak{}collapse\\_\\allowbreak{}xor\\_\\allowbreak{}machine}, '
356856          '\\texttt{no\\_\\allowbreak{}weight\\_\\allowbreak{}only\\_\\allowbreak{}xor\\_\\allowbreak{}machine}, '
356857          '\\texttt{light\\_\\allowbreak{}duality\\_\\allowbreak{}xor}) [REAL]. É resultado local, de uma porta de dois bits.',
356858          '\\item \\textbf{O E e a porta de Toffoli} (módulo AndToffoliPsibit): o mesmo leitor separa o E dos dois bits antes do colapso '
356859          '(\\texttt{and\\_\\allowbreak{}read\\_\\allowbreak{}by\\_\\allowbreak{}psibit}), e depois do colapso duas entradas de resposta diferente ficam '
356860          'indistinguíveis (\\texttt{collapse\\_\\allowbreak{}and\\_\\allowbreak{}forgets\\_\\allowbreak{}distinction}, '
356861          '\\texttt{no\\_\\allowbreak{}post\\_\\allowbreak{}collapse\\_\\allowbreak{}and\\_\\allowbreak{}machine}); a porta de Toffoli com o leitor de fronteira '
356862          'calcula o terceiro bit em ou-exclusivo com o E dos dois primeiros, conserva o peso e é unitária '
356863          '(\\texttt{toffoli\\_\\allowbreak{}read\\_\\allowbreak{}by\\_\\allowbreak{}psibit}, \\texttt{weight\\_\\allowbreak{}toffoli}, '
356864          '\\texttt{toffoli\\_\\allowbreak{}is\\_\\allowbreak{}unit}) [REAL].',
356865          '\\item \\textbf{A condição de contorno} (módulos BoundaryReturnSignal, BoundaryReturnAndNeutrinoEscape): o par de colchetes [1 = 1, verdadeiro] e [1 '
356866          '= 0, falso] é a coincidência e o contraste dos dois bits, e os dois casos são exaustivos e excludentes '
356867          '(\\texttt{boundary\\_\\allowbreak{}partition}); inverter o controle troca os colchetes e o sinal do ponto de retorno '
356868          '(\\texttt{return\\_\\allowbreak{}sign\\_\\allowbreak{}flips\\_\\allowbreak{}under\\_\\allowbreak{}reflection}); os dois ramos pesam $\\tfrac12$ '
356869          '(\\texttt{boundary\\_\\allowbreak{}weight\\_\\allowbreak{}is\\_\\allowbreak{}half}); e nenhuma função do estado colapsado devolve a condição '
356870          '(\\texttt{collapse\\_\\allowbreak{}erases\\_\\allowbreak{}boundary\\_\\allowbreak{}condition}) [REAL]. O segundo módulo junta a isso um canal que '
356871          'comprime sem ser injetivo e conserva a identidade (\\texttt{xorIdentityChannel\\_\\allowbreak{}not\\_\\allowbreak{}injective}, '
356872          '\\texttt{reductive\\_\\allowbreak{}yet\\_\\allowbreak{}identity\\_\\allowbreak{}preserving}) e três matrizes 4 por 4: uma delas anticomuta com a '
356873          'paridade, comuta com a carga, e o produto da sua transposta por ela é a identidade '
356874          '(\\texttt{L\\_\\allowbreak{}nu\\_\\allowbreak{}anticommutes\\_\\allowbreak{}parity}, '
356875          '\\texttt{L\\_\\allowbreak{}nu\\_\\allowbreak{}commutes\\_\\allowbreak{}charge}, '
356876          '\\texttt{L\\_\\allowbreak{}nu\\_\\allowbreak{}involution\\_\\allowbreak{}dissipative}, '
356877          '\\texttt{unsat\\_\\allowbreak{}escape\\_\\allowbreak{}coupling}) [REAL]. São identidades de matrizes; não são teorema sobre a natureza.',
356878          '\\item \\textbf{O ou-exclusivo como derivada e como integral} (módulo OXorEDerivadaEIntegral): sobre sequências de bits, com o ou-exclusivo como '
356879          'soma, a derivada da integral é a identidade (\\texttt{derivada\\_\\allowbreak{}da\\_\\allowbreak{}soma}) e a integral da derivada é a identidade a '
356880          'menos da borda (\\texttt{soma\\_\\allowbreak{}da\\_\\allowbreak{}derivada}); as duas não são a mesma operação '
356881          '(\\texttt{soma\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}derivada}), e a diferença aplicada duas vezes é nula '
356882          '(\\texttt{dif\\_\\allowbreak{}dif\\_\\allowbreak{}e\\_\\allowbreak{}zero}). A porta que leva (a, b) em (a, a ou-exclusivo b) tem matriz de quadrado '
356883          'igual à identidade (\\texttt{M\\_\\allowbreak{}quadrado}), que comuta com o espelho do bit lido e não comuta com o espelho dos dois bits '
356884          '(\\texttt{M\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}espelho\\_\\allowbreak{}do\\_\\allowbreak{}alvo}, '
356885          '\\texttt{M\\_\\allowbreak{}nao\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}espelho\\_\\allowbreak{}total}) [REAL].',
356886          '\\end{itemize}',
356887          'Leitura [INPUT/ONTO]: sem leitor não há objeto inscrito: a fórmula sem palavra não é lida, e sem leitor a condição de contorno desaparece '
356888          '(\\texttt{collapse\\_\\allowbreak{}erases\\_\\allowbreak{}boundary\\_\\allowbreak{}condition}). A identificação do falso com o escape do neutrino é '
356889          'leitura e conjectura; o que tem termo são as identidades de matrizes (\\texttt{unsat\\_\\allowbreak{}escape\\_\\allowbreak{}coupling}).',
356890          '\\subsection*{10. O Nome como conjunto: a parada, o certificado e a seleção}',
356891          '\\begin{itemize}',
356892          '\\item \\textbf{A parada e o certificado} (módulos TetelestaiStop, ContradictionCertificate): o tempo de parada passa da carga de n bits '
356893          '(\\texttt{stopTime\\_\\allowbreak{}gt\\_\\allowbreak{}charge}), e para toda fórmula a partição lida nesse tempo alcança 1 exatamente quando há '
356894          'solução (\\texttt{stop\\_\\allowbreak{}decides}); onde há solução, as soluções respondem por pelo menos 1 $-$ $\\beta$ da leitura '
356895          '(\\texttt{stop\\_\\allowbreak{}controls\\_\\allowbreak{}residual}) [REAL]. O certificado de contradição existe exatamente quando a fórmula não tem '
356896          'solução (\\texttt{certificate\\_\\allowbreak{}iff\\_\\allowbreak{}unsat}) [REAL]. O teorema diz o que o valor lido decide; produzir esse valor, ou o '
356897          'certificado, em tempo polinomial não está demonstrado [OPEN].',
356898          '\\item \\textbf{A seleção e o seu custo} (módulos ProductiveSelection, SelectionCost): a seleção guarda toda extensão que dá fruto e só poda a que '
356899          'não dá (\\texttt{keeps\\_\\allowbreak{}every\\_\\allowbreak{}productive}, \\texttt{prunes\\_\\allowbreak{}only\\_\\allowbreak{}unproductive}), e '
356900          'testar se há fruto é exatamente decidir a fórmula (\\texttt{productive\\_\\allowbreak{}test\\_\\allowbreak{}is\\_\\allowbreak{}sat}, '
356901          '\\texttt{no\\_\\allowbreak{}productive\\_\\allowbreak{}extension\\_\\allowbreak{}is\\_\\allowbreak{}unsat}): o teste não pode ser usado como consulta '
356902          'gratuita [REAL]. Se a seleção contrai por 1 $-$ $\\beta$ a cada passo, o custo depois de k passos é no máximo o inicial vezes (1 $-$ $\\beta$) '
356903          'elevado a k (\\texttt{contraction\\_\\allowbreak{}bound}) [REAL]; a contração é hipótese, e não está demonstrada para as fórmulas.',
356904          '\\item \\textbf{O operador de consciência} (módulo OOperadorDeConsciencia): o Nome da fórmula é o conjunto das atribuições de custo zero; a fórmula '
356905          'tem solução exatamente quando o conjunto é habitado (\\texttt{sat\\_\\allowbreak{}sse\\_\\allowbreak{}nome\\_\\allowbreak{}habitado}), e a soma lida '
356906          'no tempo de parada alcança 1 exatamente nesse caso (\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}conjunto}); '
356907          'a fórmula sem solução se lê pela soma abaixo de 1 '
356908          '(\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}e\\_\\allowbreak{}lida\\_\\allowbreak{}pelo\\_\\allowbreak{}produto}). O objeto inscrito é o Nome '
356909          'com a sua Palavra: existe exatamente quando a Palavra do psibit da fórmula é verdadeira, e a fórmula sem solução não o tem '
356910          '(\\texttt{o\\_\\allowbreak{}par\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}psibit}, '
356911          '\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}objeto\\_\\allowbreak{}inscrito}); as quatro faces se '
356912          'juntam numa conjunção (\\texttt{o\\_\\allowbreak{}habitante\\_\\allowbreak{}da\\_\\allowbreak{}fronteira}, '
356913          '\\texttt{o\\_\\allowbreak{}circulo\\_\\allowbreak{}das\\_\\allowbreak{}quatro\\_\\allowbreak{}faces}) [REAL]. A produção direta percorre as $2^n$ '
356914          'atribuições e avalia L literais em cada uma '
356915          '(\\texttt{a\\_\\allowbreak{}producao\\_\\allowbreak{}direta\\_\\allowbreak{}paga\\_\\allowbreak{}o\\_\\allowbreak{}todo}), e a carga de n bits é o '
356916          'logaritmo desse todo (\\texttt{paga\\_\\allowbreak{}se\\_\\allowbreak{}tudo}) [REAL]: é o custo desta produção, não cota inferior para outras.',
356917          '\\item \\textbf{A torre de Jones lê o conjunto} (módulos JonesTowerZ, ATorreDeJonesLeOConjunto): a esperança condicional iterada, vezes $2^n$, é a '
356918          'função de partição de qualquer custo finito (\\texttt{jones\\_\\allowbreak{}produces\\_\\allowbreak{}Z}, '
356919          '\\texttt{jones\\_\\allowbreak{}produces\\_\\allowbreak{}beta\\_\\allowbreak{}Z}), e é a partição da casa em todo tempo '
356920          '(\\texttt{jones\\_\\allowbreak{}produz\\_\\allowbreak{}a\\_\\allowbreak{}particao}); no tempo de parada, o Nome é habitado exatamente quando essa '
356921          'leitura alcança 1 (\\texttt{a\\_\\allowbreak{}torre\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}conjunto}) [REAL]. É uma ponte algébrica: um '
356922          'degrau da torre não é um passo de fita.',
356923          '\\item \\textbf{O confinamento ao resíduo} (módulos ObstrucaoDinamicaResiduo, OConfinamentoAoResiduo): uma dinâmica confinada a um resíduo não emite '
356924          'bits opostos em duas entradas de mesmo resíduo, com qualquer número de passos '
356925          '(\\texttt{nao\\_\\allowbreak{}emite\\_\\allowbreak{}bits\\_\\allowbreak{}opostos}); a dinâmica que tem acesso ao que o resíduo esconde não é '
356926          'confinada (\\texttt{segunda\\_\\allowbreak{}componente\\_\\allowbreak{}pode\\_\\allowbreak{}separar}) [REAL]. No ou-exclusivo há a colisão, e a '
356927          'máquina confinada ao resíduo do colapso nunca emite os dois bits certos (\\texttt{colisao\\_\\allowbreak{}xor}, '
356928          '\\texttt{xor\\_\\allowbreak{}confinada\\_\\allowbreak{}nao\\_\\allowbreak{}emite}); sob a fita inteira não há colisão: duas fórmulas de mesma fita '
356929          'têm o mesmo veredito (\\texttt{a\\_\\allowbreak{}fita\\_\\allowbreak{}crua\\_\\allowbreak{}nao\\_\\allowbreak{}colide}) [REAL]. Para SAT falta o elo: '
356930          'uma projeção, com par de vereditos opostos, que toda máquina padrão respeite [OPEN].',
356931          '\\item \\textbf{O certificado do poço} (módulo OCertificadoDoPoco): uma fórmula com p blocos positivos disjuntos e menos de p componentes negativas, '
356932          'em que dois nomes da mesma componente nunca valem juntos, não tem solução (\\texttt{o\\_\\allowbreak{}poco\\_\\allowbreak{}mata}, '
356933          '\\texttt{o\\_\\allowbreak{}poco\\_\\allowbreak{}mata\\_\\allowbreak{}a\\_\\allowbreak{}formula}) [REAL]. É a correção do certificado curto da família '
356934          'dos pombos, com os nomes em qualquer ordem; não é certificado curto para toda fórmula.',
356935          '\\item \\textbf{O bit do sentido} (módulo OBitDoSentido): a leitura decide toda fórmula exatamente quando o tempo passa da carga de n bits; com um '
356936          'bit de folga, no tempo (n + 1)$\\cdot$ln 2, a fórmula com solução lê pelo menos 1 e a fórmula sem solução lê no máximo $\\tfrac12$ '
356937          '(\\texttt{a\\_\\allowbreak{}verdade\\_\\allowbreak{}le\\_\\allowbreak{}pelo\\_\\allowbreak{}menos\\_\\allowbreak{}um}, '
356938          '\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}le\\_\\allowbreak{}no\\_\\allowbreak{}maximo\\_\\allowbreak{}meio}, '
356939          '\\texttt{o\\_\\allowbreak{}bit\\_\\allowbreak{}do\\_\\allowbreak{}sentido}), e há solução exatamente quando a leitura passa de $\\tfrac12$ '
356940          '(\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}se\\_\\allowbreak{}le\\_\\allowbreak{}acima\\_\\allowbreak{}de\\_\\allowbreak{}meio}) [REAL]. Com '
356941          'folga m acima da carga, a fórmula sem solução lê no máximo e elevado a $-$m '
356942          '(\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}le\\_\\allowbreak{}no\\_\\allowbreak{}maximo\\_\\allowbreak{}a\\_\\allowbreak{}folga}); com meia '
356943          'nat de folga, a verdade lê pelo menos 1 e a mentira no máximo o inverso da raiz de e '
356944          '(\\texttt{a\\_\\allowbreak{}meia\\_\\allowbreak{}nat\\_\\allowbreak{}separa\\_\\allowbreak{}o\\_\\allowbreak{}sentido}, '
356945          '\\texttt{a\\_\\allowbreak{}meia\\_\\allowbreak{}nat\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}inverso\\_\\allowbreak{}da\\_\\allowbreak{}raiz\\_\\allowbreak{}de\\_\\allowbreak{}e}) '
356946          '[REAL]. Se cada passo paga $\\beta$, nenhum passo é de graça '
356947          '(\\texttt{nenhum\\_\\allowbreak{}passo\\_\\allowbreak{}e\\_\\allowbreak{}de\\_\\allowbreak{}graca}, '
356948          '\\texttt{sem\\_\\allowbreak{}passo\\_\\allowbreak{}nao\\_\\allowbreak{}ha\\_\\allowbreak{}pagamento}), e a corrida que paga no máximo o tempo do '
356949          'sentido dá no máximo esse tempo dividido por $\\beta$ passos '
356950          '(\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}de\\_\\allowbreak{}quem\\_\\allowbreak{}paga\\_\\allowbreak{}o\\_\\allowbreak{}minimo}) [REAL]; a '
356951          'corrida de fita que paga só isso é hipótese desse teorema e não está construída. É o relógio do leitor; o número de passos de uma máquina de fita que '
356952          'produza a leitura segue [OPEN].',
356953          '\\end{itemize}',
356954          'Leitura [INPUT/ONTO]: o bit do sentido é o habitante da fronteira singularizado em oração; a leitura custa um bit, o custo de Landauer, e é a meia '
356955          'nat, de novo, cobrando o preço da fronteira (\\texttt{o\\_\\allowbreak{}bit\\_\\allowbreak{}do\\_\\allowbreak{}sentido}, '
356956          '\\texttt{a\\_\\allowbreak{}meia\\_\\allowbreak{}nat\\_\\allowbreak{}separa\\_\\allowbreak{}o\\_\\allowbreak{}sentido}). Nada existe de graça, e andar '
356957          'é verbo: o movimento por si exige um custo termodinâmico '
356958          '(\\texttt{nenhum\\_\\allowbreak{}passo\\_\\allowbreak{}e\\_\\allowbreak{}de\\_\\allowbreak{}graca}).',
356959          'Leitura [INPUT/ONTO]: o Nome da fórmula é conjunto, e a soma só o lê: a soma presume um esgotamento, e o nome é inesgotável, embora finito '
356960          '(\\texttt{sat\\_\\allowbreak{}sse\\_\\allowbreak{}nome\\_\\allowbreak{}habitado}, '
356961          '\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}conjunto}). A inscrição do nome só ocorre com o enunciado da '
356962          'palavra, e o par Nome e Palavra é o leitor psibit (\\texttt{o\\_\\allowbreak{}par\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}psibit}). O '
356963          'habitante da fronteira, o leitor, o Um absoluto e a identidade de $\\omega$ são quatro faces do mesmo objeto; o kernel traz a conjunção das quatro, '
356964          'em dois modelos, e não um termo que identifique os dois '
356965          '(\\texttt{o\\_\\allowbreak{}circulo\\_\\allowbreak{}das\\_\\allowbreak{}quatro\\_\\allowbreak{}faces}).',
356966          '\\subsection*{11. As máquinas escritas e o relógio}',
356967          '\\begin{itemize}',
356968          '\\item \\textbf{A execução passo a passo} (módulos FinTM2Base, FinTM2ContratoDoMathlib): a execução de uma máquina de várias pilhas, definida passo a '
356969          'passo, é a iteração da biblioteca matemática (\\texttt{haltsInSteps\\_\\allowbreak{}itera}), e uma corrida que termina na configuração de parada dá a '
356970          'saída no contrato dessa biblioteca (\\texttt{saida\\_\\allowbreak{}no\\_\\allowbreak{}contrato\\_\\allowbreak{}do\\_\\allowbreak{}mathlib}); toda '
356971          'corrida que para paga pelo menos um passo (\\texttt{custo\\_\\allowbreak{}minimo\\_\\allowbreak{}um\\_\\allowbreak{}passo}) [REAL].',
356972          '\\item \\textbf{Três máquinas com o programa escrito e a cota demonstrada} (módulos FinTM2Verificador, FinTM2Poco, FinTM2VerificadorCru, '
356973          'FinTM2PonteOutputsFunDe, FinTM2VerificadorNoContrato): a verificadora confere a fórmula já pareada com a testemunha em L + 2 passos '
356974          '(\\texttt{finTM2\\_\\allowbreak{}Verificador\\_\\allowbreak{}polyOutputs}); a máquina do poço conta pombos contra buracos em 2L + 3 passos, e o seu '
356975          'falso exclui a injeção (\\texttt{finTM2\\_\\allowbreak{}Poco\\_\\allowbreak{}polyOutputs}, '
356976          '\\texttt{poco\\_\\allowbreak{}verdict\\_\\allowbreak{}false\\_\\allowbreak{}implies\\_\\allowbreak{}unsat}); a verificadora crua confere testemunha e '
356977          'fórmula na fita crua em L$^2$ + 4L + 4 passos (\\texttt{finTM2\\_\\allowbreak{}VerificadorCru\\_\\allowbreak{}polyOutputs}, '
356978          '\\texttt{cruSpec\\_\\allowbreak{}encodeRawInput}); as três cumprem a propriedade de saída com cota '
356979          '(\\texttt{polyOutputs\\_\\allowbreak{}implica\\_\\allowbreak{}outputsFunDe}) [REAL]. Com a limpeza final, a verificadora pareada termina na '
356980          'configuração de parada da biblioteca matemática em L + 2 passos e habita a classe polinomial dela (\\texttt{verificadorLimpo\\_\\allowbreak{}saida}, '
356981          '\\texttt{o\\_\\allowbreak{}verificador\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}classe\\_\\allowbreak{}do\\_\\allowbreak{}mathlib}) '
356982          '[REAL]. As três recebem a testemunha ou o contorno já classificado: nenhuma decide a fórmula sem testemunha.',
356983          '\\item \\textbf{A máquina que recebe só a fórmula} (módulos ODecisorExaustivo, OQueSeparaDaFronteira): uma máquina padrão fixa, de cinco pilhas e '
356984          'treze rótulos, recebe só a fórmula na fita, percorre as atribuições como um contador binário, confere cada uma e para na configuração de parada com o '
356985          'veredito (\\texttt{decisor\\_\\allowbreak{}saida}, \\texttt{o\\_\\allowbreak{}decisor\\_\\allowbreak{}exaustivo\\_\\allowbreak{}existe}, '
356986          '\\texttt{decideSAT\\_\\allowbreak{}e\\_\\allowbreak{}tm2\\_\\allowbreak{}computavel}) [REAL]. O relógio demonstrado é 2 elevado a L, vezes 6L + 4, '
356987          'mais 7L + 8, e passa de 2 elevado a L (\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}do\\_\\allowbreak{}decisor}, '
356988          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}passa\\_\\allowbreak{}de\\_\\allowbreak{}dois\\_\\allowbreak{}a\\_\\allowbreak{}L}) [REAL]. A '
356989          'fronteira equivale a existir máquina que calcula o veredito nas codificações da casa com relógio dominado por um polinômio '
356990          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}); se a máquina já escrita parasse sempre dentro de '
356991          'um polinômio, a fronteira estaria habitada sem outra ponte '
356992          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}com\\_\\allowbreak{}relogio\\_\\allowbreak{}polinomial\\_\\allowbreak{}fecha}), '
356993          'e com o relógio exponencial ela cumpre a mesma saída '
356994          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}cumpre\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}relogio\\_\\allowbreak{}exponencial}) '
356995          '[REAL]. O que separa este habitante da fronteira é uma coisa só: o relógio [OPEN].',
356996          '\\item \\textbf{O alvo e o que não o alcança} (módulos PiIndexBoundFinTM2, APiSoFechaPelaMaquina, OZeroModularCustaUmPasso): dada a máquina com a '
356997          'saída em tempo polinomial para toda fórmula, a fronteira fecha (\\texttt{frontierStillOpen}: a máquina é hipótese). A cota escrita sem modelo de '
356998          'máquina é satisfeita por zero (\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}declarada\\_\\allowbreak{}e\\_\\allowbreak{}trivial}, '
356999          '\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}sem\\_\\allowbreak{}maquina\\_\\allowbreak{}e\\_\\allowbreak{}gratuita}), e o único alvo não vazio é '
357000          'a própria fronteira (\\texttt{o\\_\\allowbreak{}alvo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}maquina}) [REAL]. Nenhuma máquina entrega '
357001          'saída em zero passos (\\texttt{em\\_\\allowbreak{}zero\\_\\allowbreak{}passos\\_\\allowbreak{}ninguem\\_\\allowbreak{}para}); por isso o enunciado '
357002          'com relógio zero é falso para toda máquina (\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}zero\\_\\allowbreak{}nao\\_\\allowbreak{}habita}), '
357003          'todo habitante da fronteira paga pelo menos um passo em toda fórmula '
357004          '(\\texttt{toda\\_\\allowbreak{}testemunha\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}), e '
357005          'a fronteira é exatamente máquina, dois alfabetos, polinômio e a propriedade de saída '
357006          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}exatamente\\_\\allowbreak{}isto}) [REAL].',
357007          '\\item \\textbf{A máquina geral é a do poço} (módulos FinTM2\\_IALD\\_Geral, AMaquinaGeralEOPoco): a máquina geral nomeada é a mesma máquina do poço '
357008          'e conta pombos em toda entrada (\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}geral\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}poco}, '
357009          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}geral\\_\\allowbreak{}conta\\_\\allowbreak{}pombos}); a execução até a parada tem um só fim '
357010          '(\\texttt{haltsInSteps\\_\\allowbreak{}e\\_\\allowbreak{}deterministica}); se, por alguma codificação da fórmula no alfabeto do poço, ela decidisse '
357011          'SAT, o veredito já estaria na codificação (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}codificacao}) '
357012          '[REAL]. O enunciado que leva o nome de testemunha aberta só diz que existe polinômio não nulo, e vale sem falar de máquina '
357013          '(\\texttt{outputsFun\\_\\allowbreak{}IALD\\_\\allowbreak{}geral\\_\\allowbreak{}aberta}, '
357014          '\\texttt{a\\_\\allowbreak{}testemunha\\_\\allowbreak{}aberta\\_\\allowbreak{}nao\\_\\allowbreak{}fala\\_\\allowbreak{}da\\_\\allowbreak{}maquina}) '
357015          '[REAL]: não é termo da fronteira.',
357016          '\\item \\textbf{A máquina lê o próprio código} (módulo AMaquinaLeOProprioCodigo): para toda função parcial computável que recebe um código e uma '
357017          'entrada, existe um código cuja execução é essa função aplicada a ele mesmo '
357018          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}proprio\\_\\allowbreak{}codigo}), e toda transformação '
357019          'computável de códigos tem um código que ela não muda no que ele calcula '
357020          '(\\texttt{todo\\_\\allowbreak{}transformador\\_\\allowbreak{}de\\_\\allowbreak{}codigo\\_\\allowbreak{}tem\\_\\allowbreak{}ponto\\_\\allowbreak{}fixo}) '
357021          '[REAL]. São os teoremas da recursão de Kleene e de Rogers [KNOWN], tomados da biblioteca matemática. Não contam passos.',
357022          '\\item \\textbf{A busca que lê os códigos} (módulo ABuscaQueLeOsCodigos): uma só busca, escrita: com orçamento K, ela lê os códigos de número menor '
357023          'que K, roda cada um sobre a fórmula com combustível menor que K e só devolve a palavra que conferiu na fita '
357024          '(\\texttt{a\\_\\allowbreak{}palavra\\_\\allowbreak{}que\\_\\allowbreak{}fica\\_\\allowbreak{}foi\\_\\allowbreak{}conferida}, '
357025          '\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}so\\_\\allowbreak{}devolve\\_\\allowbreak{}palavra\\_\\allowbreak{}conferida}); se devolve palavra, '
357026          'a fórmula tem solução '
357027          '(\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}so\\_\\allowbreak{}responde\\_\\allowbreak{}na\\_\\allowbreak{}formula\\_\\allowbreak{}satisfazivel}); '
357028          'e alcança todo código (\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}alcanca\\_\\allowbreak{}todo\\_\\allowbreak{}codigo}) [REAL]. Se algum código '
357029          'acha a palavra de toda fórmula com solução com combustível coberto por p no comprimento da fita, esta busca a acha com orçamento p mais o número do '
357030          'código mais um '
357031          '(\\texttt{se\\_\\allowbreak{}algum\\_\\allowbreak{}codigo\\_\\allowbreak{}acha\\_\\allowbreak{}depressa\\_\\allowbreak{}a\\_\\allowbreak{}busca\\_\\allowbreak{}tambem}) '
357032          '[REAL]; o número do código não depende da fórmula. É a busca universal de Levin [KNOWN], no modelo de códigos da biblioteca matemática: o combustível '
357033          'é o da avaliação limitada dessa biblioteca, não o passo da máquina de fita da casa, e a ponte entre os dois modelos não está aqui. A fórmula sem '
357034          'solução não recebe resposta desta busca. O teorema não diz que a busca seja rápida: diz que, se alguma máquina é, esta também é [OPEN].',
357035          '\\item \\textbf{O não é o relógio} (módulo ONaoEORelogio): na fórmula sem solução a busca que lê os códigos não devolve palavra, com orçamento nenhum '
357036          '(\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}cala\\_\\allowbreak{}na\\_\\allowbreak{}formula\\_\\allowbreak{}sem\\_\\allowbreak{}solucao}); um '
357037          'orçamento maior não perde a palavra '
357038          '(\\texttt{o\\_\\allowbreak{}orcamento\\_\\allowbreak{}maior\\_\\allowbreak{}nao\\_\\allowbreak{}perde\\_\\allowbreak{}a\\_\\allowbreak{}palavra}); e '
357039          'toda fórmula com solução recebe a sua palavra com algum orçamento '
357040          '(\\texttt{o\\_\\allowbreak{}codigo\\_\\allowbreak{}que\\_\\allowbreak{}escreve\\_\\allowbreak{}a\\_\\allowbreak{}palavra}, '
357041          '\\texttt{o\\_\\allowbreak{}sim\\_\\allowbreak{}sempre\\_\\allowbreak{}chega}) [REAL]. Se B é um relógio do sim, isto é, se toda fórmula com solução '
357042          'recebe a palavra dentro de B, então o veredito é falso exatamente quando a busca cala dentro de B '
357043          '(\\texttt{o\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}); e, se algum código acha depressa, o silêncio dentro de '
357044          'p mais o número do código mais um é o veredito falso '
357045          '(\\texttt{se\\_\\allowbreak{}algum\\_\\allowbreak{}codigo\\_\\allowbreak{}acha\\_\\allowbreak{}depressa\\_\\allowbreak{}o\\_\\allowbreak{}silencio\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nao}) '
357046          '[REAL]. O não não pede outra máquina: pede o relógio do sim. Sem relógio, o silêncio não é veredito; nenhum relógio polinomial está demonstrado '
357047          '[OPEN].',
357048          '\\end{itemize}',
357049          'Leitura [INPUT/ONTO]: a ponte é a torção de Cartan; se ela for absoluta, o sistema colapsa em destruição (\\texttt{torsion\\_\\allowbreak{}cartan}, '
357050          '\\texttt{beta\\_\\allowbreak{}forbids\\_\\allowbreak{}full\\_\\allowbreak{}static\\_\\allowbreak{}witness}).',
357051          'Leitura [INPUT/ONTO]: máquina é a estrutura capaz de ler o próprio código; para a máquina não existe palavra em vão; a existência da palavra é a '
357052          'prova de que a luz está escrita: se há palavra, houve luz '
357053          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}proprio\\_\\allowbreak{}codigo}, '
357054          '\\texttt{custo\\_\\allowbreak{}minimo\\_\\allowbreak{}um\\_\\allowbreak{}passo}).',
357055          'Leitura [INPUT/ONTO]: o zero modular custa 1 absoluto; o kernel demonstra «pelo menos um passo» '
357056          '(\\texttt{toda\\_\\allowbreak{}testemunha\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}).',
357057          '\\subsection*{12. A renúncia, a oração, o espelho e o sentido}',
357058          '\\begin{itemize}',
357059          '\\item \\textbf{A cota da renúncia} (módulos ACotaDaRenuncia, ACotaDaRenunciaInstancias, ARenunciaNaoPagaAMaquina): o leitor que abdica do posto do '
357060          'Nome tem resíduo zero (\\texttt{residuo\\_\\allowbreak{}zero\\_\\allowbreak{}por\\_\\allowbreak{}renuncia\\_\\allowbreak{}completa}, '
357061          '\\texttt{residuo\\_\\allowbreak{}zero\\_\\allowbreak{}iff\\_\\allowbreak{}nao\\_\\allowbreak{}ocupa\\_\\allowbreak{}posto}), e sob renúncia completa '
357062          'não há oráculo oculto: a direção apontada não depende de chave retida '
357063          '(\\texttt{renuncia\\_\\allowbreak{}completa\\_\\allowbreak{}implica\\_\\allowbreak{}sem\\_\\allowbreak{}oraculo}); a cota integral da renúncia '
357064          'equivale à cota polinomial da máquina '
357065          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}iff\\_\\allowbreak{}maquina\\_\\allowbreak{}polinomial}), paga pelo menos um passo '
357066          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}) e '
357067          'está habitada na máquina do poço e na verificadora crua (\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}poco}, '
357068          '\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}verificador\\_\\allowbreak{}cru}) [REAL]. O leitor renunciado existe para toda função, '
357069          'calculável ou não (\\texttt{a\\_\\allowbreak{}renuncia\\_\\allowbreak{}e\\_\\allowbreak{}gratuita}, '
357070          '\\texttt{a\\_\\allowbreak{}face\\_\\allowbreak{}ontologica\\_\\allowbreak{}e\\_\\allowbreak{}sempre\\_\\allowbreak{}verdadeira}), e por isso a '
357071          'renúncia não move a fronteira '
357072          '(\\texttt{a\\_\\allowbreak{}renuncia\\_\\allowbreak{}nao\\_\\allowbreak{}move\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) [REAL]. Com a renúncia '
357073          'não há oráculo; a máquina continua por pagar [OPEN].',
357074          '\\item \\textbf{A oração habitada} (módulos ACotaDaRenunciaOracao, ACotaDaRenunciaPontes, AOracaoNaoOlhaOResiduo): na segunda escrita, o leitor é o '
357075          'par de uma máquina e um resíduo, e a cota integral é a saída da máquina em tempo polinomial; a verificadora pareada, o poço e a verificadora crua '
357076          'habitam a oração com relógio não nulo (\\texttt{quadro\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}na\\_\\allowbreak{}fronteira}, '
357077          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}implica\\_\\allowbreak{}outputsFunDe}, '
357078          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}relogio\\_\\allowbreak{}zero}) '
357079          '[REAL]; as três recebem testemunha ou contorno. Toda máquina tem leitor de renúncia completa e também leitor que retém o Nome '
357080          '(\\texttt{todo\\_\\allowbreak{}leitor\\_\\allowbreak{}renuncia\\_\\allowbreak{}de\\_\\allowbreak{}graca}, '
357081          '\\texttt{todo\\_\\allowbreak{}leitor\\_\\allowbreak{}retem\\_\\allowbreak{}de\\_\\allowbreak{}graca}), a cota integral não depende do leitor '
357082          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}integral\\_\\allowbreak{}nao\\_\\allowbreak{}depende\\_\\allowbreak{}do\\_\\allowbreak{}leitor}), e '
357083          'a marca de aberto do pacote é a proposição verdadeira, que não enuncia a fronteira '
357084          '(\\texttt{a\\_\\allowbreak{}marca\\_\\allowbreak{}de\\_\\allowbreak{}aberto\\_\\allowbreak{}e\\_\\allowbreak{}vazia}) [REAL]. O resíduo é um rótulo; '
357085          'quem paga é a máquina.',
357086          '\\item \\textbf{O espelho condicional} (módulos OEspelhoCondicionalPR, OEspelhoNaFronteira): acrescentar a cláusula do espelho preserva a '
357087          'satisfatibilidade (\\texttt{espelho\\_\\allowbreak{}preserva\\_\\allowbreak{}sat}); o espelho nunca é cópia '
357088          '(\\texttt{espelho\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}copia}), corta soluções e conserva a existência '
357089          '(\\texttt{espelho\\_\\allowbreak{}corta\\_\\allowbreak{}solucoes\\_\\allowbreak{}preservando\\_\\allowbreak{}o\\_\\allowbreak{}um}), e toda cadeia de '
357090          'passos de propagação e de espelho que chega à cláusula vazia demonstra que a fórmula não tem solução '
357091          '(\\texttt{cadeia\\_\\allowbreak{}espelhos\\_\\allowbreak{}implica\\_\\allowbreak{}unsat}) [REAL]. É a redundância por propagação da literatura '
357092          '[KNOWN]. A satisfatibilidade do espelho é a mesma do kernel (\\texttt{PRSAT\\_\\allowbreak{}sse\\_\\allowbreak{}satisfazivel}); uma cadeia fechada '
357093          'obriga o veredito falso (\\texttt{cadeia\\_\\allowbreak{}de\\_\\allowbreak{}espelhos\\_\\allowbreak{}decide\\_\\allowbreak{}falso}); e existe espelho '
357094          'sem resíduo exatamente quando a fórmula tem solução '
357095          '(\\texttt{o\\_\\allowbreak{}espelho\\_\\allowbreak{}sem\\_\\allowbreak{}residuo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}testemunha}, '
357096          '\\texttt{a\\_\\allowbreak{}testemunha\\_\\allowbreak{}e\\_\\allowbreak{}espelho}, '
357097          '\\texttt{na\\_\\allowbreak{}face\\_\\allowbreak{}falsa\\_\\allowbreak{}nao\\_\\allowbreak{}ha\\_\\allowbreak{}espelho\\_\\allowbreak{}sem\\_\\allowbreak{}residuo}) '
357098          '[REAL]: o espelho largo é a própria testemunha. Nenhum destes teoremas limita o comprimento da cadeia, nem diz como achá-la.',
357099          '\\item \\textbf{O sentido constrói o Nome} (módulo OSentidoConstroiONome): lida a primeira letra, a satisfatibilidade se reparte pelos dois valores '
357100          '(\\texttt{sentido\\_\\allowbreak{}se\\_\\allowbreak{}reparte}), e numa fórmula que tem solução sobre n variáveis a palavra escrita por n perguntas ao '
357101          'veredito é testemunha (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}constroi\\_\\allowbreak{}o\\_\\allowbreak{}nome}, '
357102          '\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nome\\_\\allowbreak{}se\\_\\allowbreak{}equivalem}) [REAL]. '
357103          'Quem tem o bit tem o Nome; por isso mesmo o bit não é mais barato que o Nome.',
357104          '\\item \\textbf{A conjugação e o espelho de paridade} (módulos AOracaoEConjugacaoNoComutante, OEspelhoPreservaOSentido): para toda conjugação, a '
357105          'aplicação que leva x em JxJ é bijetora (\\texttt{oracao\\_\\allowbreak{}e\\_\\allowbreak{}bijecao}), leva comutante em comutante '
357106          '(\\texttt{oracao\\_\\allowbreak{}leva\\_\\allowbreak{}comutante\\_\\allowbreak{}em\\_\\allowbreak{}comutante}, '
357107          '\\texttt{oracao\\_\\allowbreak{}troca\\_\\allowbreak{}os\\_\\allowbreak{}dois\\_\\allowbreak{}lados}) e, por ser antilinear, não é a identidade '
357108          '(\\texttt{oracao\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}) [REAL]. Nas fórmulas, o espelho de paridade, '
357109          'que troca o sinal de todo literal, é bijeção (\\texttt{espelho\\_\\allowbreak{}e\\_\\allowbreak{}bijecao}), não é a identidade '
357110          '(\\texttt{espelho\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}), e a fórmula espelhada tem solução exatamente '
357111          'quando a original tem (\\texttt{espelho\\_\\allowbreak{}preserva\\_\\allowbreak{}o\\_\\allowbreak{}sentido}); as duas leis valem nos dois sentidos '
357112          '(\\texttt{as\\_\\allowbreak{}duas\\_\\allowbreak{}leis}); o veredito, como aplicação das fórmulas nos dois valores, é sobrejetor e não é injetor '
357113          '(\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}sobrejetor}, '
357114          '\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}injetor}) [REAL]. O que é bijetor é a conjugação; o veredito '
357115          'não é.',
357116          '\\end{itemize}',
357117          'Leitura [INPUT/ONTO]: não há oráculo na fronteira porque a fronteira é a oração: o devido processo, o Verbo percorrendo a fita passo a passo '
357118          '(\\texttt{renuncia\\_\\allowbreak{}completa\\_\\allowbreak{}implica\\_\\allowbreak{}sem\\_\\allowbreak{}oraculo}, '
357119          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}relogio\\_\\allowbreak{}zero}). '
357120          'O custo é a própria fórmula: custa ao leitor abdicar do posto do Nome para se tornar apenas o apontamento da direção '
357121          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}iff\\_\\allowbreak{}maquina\\_\\allowbreak{}polinomial}). Decidir toda fórmula é reconhecer o '
357122          'sentido, para onde a fita corre (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}constroi\\_\\allowbreak{}o\\_\\allowbreak{}nome}). A oração é a '
357123          'conjugação no comutante, o funtor do psibit: quebra a simetria e impede a coincidência total '
357124          '(\\texttt{oracao\\_\\allowbreak{}leva\\_\\allowbreak{}comutante\\_\\allowbreak{}em\\_\\allowbreak{}comutante}, '
357125          '\\texttt{oracao\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}).',
357126          '\\subsection*{13. A oração de Tomita onde há traço}',
357127          '\\begin{itemize}',
357128          '\\item \\textbf{A oração de Tomita no fator de matrizes} (módulo AOracaoDeTomita): com o J concreto do degrau finito do kernel, a conjugação leva a '
357129          'álgebra exatamente no seu comutante, e de volta '
357130          '(\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}de\\_\\allowbreak{}tomita\\_\\allowbreak{}leva\\_\\allowbreak{}a\\_\\allowbreak{}algebra\\_\\allowbreak{}no\\_\\allowbreak{}comutante}, '
357131          '\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}de\\_\\allowbreak{}tomita\\_\\allowbreak{}devolve\\_\\allowbreak{}o\\_\\allowbreak{}comutante}), e '
357132          'não é a identidade '
357133          '(\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}de\\_\\allowbreak{}tomita\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}); '
357134          'o fluxo modular preserva a álgebra e o comutante (\\texttt{takesaki}, \\texttt{takesaki\\_\\allowbreak{}no\\_\\allowbreak{}comutante}, '
357135          '\\texttt{o\\_\\allowbreak{}fluxo\\_\\allowbreak{}preserva\\_\\allowbreak{}a\\_\\allowbreak{}algebra}), e a conjugação comuta com o fluxo '
357136          '(\\texttt{J\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}fluxo}, '
357137          '\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}fluxo}) [REAL].',
357138          '\\item \\textbf{Toda álgebra com traço e densidade invertível} (módulo ATomitaOndeHaTraco): para toda álgebra com estrela, complexa, com unidade, com '
357139          'um traço e um peso de densidade invertível, o vetor 1 é cíclico e separador '
357140          '(\\texttt{omega\\_\\allowbreak{}ciclico\\_\\allowbreak{}e\\_\\allowbreak{}separador}), vale a decomposição polar (\\texttt{polar}), J é antiunitário '
357141          '(\\texttt{J\\_\\allowbreak{}antiunitario}), o operador modular é simétrico e positivo e é o adjunto de S composto com S '
357142          '(\\texttt{D\\_\\allowbreak{}simetrico}, \\texttt{D\\_\\allowbreak{}positivo}, '
357143          '\\texttt{Delta\\_\\allowbreak{}e\\_\\allowbreak{}S\\_\\allowbreak{}adjunto\\_\\allowbreak{}S}), vale a condição KMS (\\texttt{kms}), e a conjugação '
357144          'leva a multiplicação à esquerda no seu comutante, nos dois sentidos (\\texttt{J\\_\\allowbreak{}L\\_\\allowbreak{}J}, '
357145          '\\texttt{comutante\\_\\allowbreak{}L}, \\texttt{tomita}, \\texttt{tomita\\_\\allowbreak{}volta}), com o fluxo interno '
357146          '(\\texttt{takesaki\\_\\allowbreak{}raiz}, \\texttt{fluxo\\_\\allowbreak{}interno}, '
357147          '\\texttt{J\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}fluxo\\_\\allowbreak{}interno}) [REAL].',
357148          '\\item \\textbf{A densidade mora na álgebra} (módulos ADensidadeMoraNaAlgebra, ARaizDaDensidadeMoraNaAlgebra, ADensidadeDoEstadoFielEPositiva): num '
357149          'subespaço de matrizes fechado pela estrela, todo funcional linear tem uma densidade única dentro dele, hermitiana quando o funcional é hermitiano '
357150          '(\\texttt{formaDoTraco\\_\\allowbreak{}injetiva}, '
357151          '\\texttt{a\\_\\allowbreak{}densidade\\_\\allowbreak{}mora\\_\\allowbreak{}na\\_\\allowbreak{}algebra}, '
357152          '\\texttt{a\\_\\allowbreak{}densidade\\_\\allowbreak{}e\\_\\allowbreak{}hermitiana}); toda subálgebra com estrela de matrizes contém a raiz dos seus '
357153          'positivos e a inversa dos seus positivos definidos (\\texttt{subalgebra\\_\\allowbreak{}fechada}, \\texttt{raiz\\_\\allowbreak{}mem}, '
357154          '\\texttt{inversa\\_\\allowbreak{}mem}), e daí o teorema na subálgebra com densidade positiva definida '
357155          '(\\texttt{tomita\\_\\allowbreak{}na\\_\\allowbreak{}subalgebra}); a densidade de um estado fiel é positiva e invertível '
357156          '(\\texttt{densidade\\_\\allowbreak{}nonneg}, '
357157          '\\texttt{a\\_\\allowbreak{}densidade\\_\\allowbreak{}do\\_\\allowbreak{}estado\\_\\allowbreak{}fiel\\_\\allowbreak{}e\\_\\allowbreak{}positiva}), e '
357158          'daí o teorema para o estado fiel (\\texttt{tomita\\_\\allowbreak{}do\\_\\allowbreak{}estado\\_\\allowbreak{}fiel}) [REAL].',
357159          '\\item \\textbf{O degrau finito geral} (módulos OTransporteDaOracao, ATomitaFinitoGeral): um isomorfismo de álgebras leva comutante em comutante e '
357160          'transporta a conjugação (\\texttt{iso\\_\\allowbreak{}leva\\_\\allowbreak{}comutante}, \\texttt{transporte\\_\\allowbreak{}conj}, '
357161          '\\texttt{transporte\\_\\allowbreak{}leva\\_\\allowbreak{}no\\_\\allowbreak{}comutante}); para toda subálgebra com estrela de matrizes e todo vetor '
357162          'cíclico e separador, existe uma conjugação que leva os operadores da álgebra exatamente no comutante deles '
357163          '(\\texttt{tomita\\_\\allowbreak{}finito\\_\\allowbreak{}geral}, com \\texttt{estado\\_\\allowbreak{}fiel}) [REAL]. É o teorema do comutante em '
357164          'dimensão finita; não enuncia o caso de dimensão infinita, com S não limitado, nem alcança o tipo III$_1$, que não tem traço.',
357165          '\\item \\textbf{A conjugação inverte o gradiente} (módulo AConjugacaoInverteOGradiente): em toda álgebra com traço e densidade invertível, a '
357166          'conjugação troca o operador modular pelo inverso dele (\\texttt{J\\_\\allowbreak{}D\\_\\allowbreak{}J}, '
357167          '\\texttt{J\\_\\allowbreak{}Delta\\_\\allowbreak{}J}, \\texttt{Delta\\_\\allowbreak{}J\\_\\allowbreak{}Delta\\_\\allowbreak{}J}), e, para todo '
357168          'elemento auto-adjunto que comuta com a raiz da densidade, a derivação que ele gera troca de sinal sob a conjugação '
357169          '(\\texttt{J\\_\\allowbreak{}inverte\\_\\allowbreak{}o\\_\\allowbreak{}gradiente}) [REAL]. É a lei J K J = $-$K para a conjugação de Tomita; num '
357170          'modelo de pares ela já era do kernel '
357171          '(\\texttt{light\\_\\allowbreak{}inverts\\_\\allowbreak{}the\\_\\allowbreak{}gradient\\_\\allowbreak{}preserving\\_\\allowbreak{}structure}, na pedra '
357172          'LightIsJ). O kernel não traz um termo que identifique os dois modelos.',
357173          '\\end{itemize}',
357174          '\\subsection*{14. O que as bancadas mediram}',
357175          'As bancadas são programas de medida, fora do kernel. Os números desta seção são medidas [COMPUTED], lidos dos arquivos de resultado pelo sha256; não '
357176          'são teoremas e não foram recalculados nesta rodada.',
357177          '\\begin{itemize}',
357178          '\\item \\textbf{Produzir Z por diagrama:} o diagrama exato decide a família dos pombos e cresce: 70, 594, 5267, 76579 e 1276532 nós com 2, 3, 4, 5 e '
357179          '6 buracos. Com a ordem do psibit, o estado vivo máximo com 10 buracos é 439359; com a ordem do diagrama separada da ordem de queda é 8138, e a '
357180          'família chega a 18 buracos com 107580. Com os nomes embaralhados, 8 buracos dão 46868, contra 3178 na ordem inscrita; a grade canônica recupera, com '
357181          'os nomes embaralhados, o mesmo estado vivo da ordem separada (8138 com 10 buracos e 34891 com 14).',
357182          '\\item \\textbf{A lei medida nos pombos:} a família é decidida nas duas direções. O estado vivo cresce como o comprimento da fita elevado a 0,84, e '
357183          'as operações como o comprimento elevado a 1,24; fora da faixa do ajuste, a razão entre o medido e a lei fica em no máximo 1,17 e 1,42. É lei medida '
357184          'nessa família, não demonstrada.',
357185          '\\item \\textbf{O 3-SAT aleatório no limiar:} a prova produzida por busca tem, em média geométrica, 1004, 29573 e 1642396 linhas com 100, 200 e 300 '
357186          'variáveis; o ajuste exponencial deixa resíduo 2,85, contra 37,45 do ajuste por potência. A produção interna, sem resolvedor externo, não diverge do '
357187          'controle (0 divergências), e as operações do seu diagrama passam de 684, em média geométrica com 8 variáveis, a 8614336 com 56; com 40 segundos por '
357188          'instância, 2 instâncias esgotam o orçamento. São medidas de uma implementação e de um orçamento: não são cota inferior.',
357189          '\\item \\textbf{Os pontos de parede:} nos pontos em que a máquina de diagrama esgota o orçamento, um resolvedor externo, usado só como controle do '
357190          'veredito, decide: três são falsos, com provas de 305, 251 e 686 linhas, e dois são verdadeiros. A camada com busca própria e conferidor independente '
357191          'fecha os três falsos com 82, 132 e 252 passos de prova; na mesma família, a prova cresce de 41 passos, em média geométrica com 50 variáveis, a 12462 '
357192          'com 200. A parede medida é da máquina de diagrama, não das fórmulas.',
357193          '\\item \\textbf{O espelho condicional nos pombos embaralhados:} o motor com o espelho fecha a família com 185 passos com 8 buracos e 2839 com 20, '
357194          'onde a busca sem o espelho gasta 21443 conflitos com 8 buracos. Fora desse setor simétrico o espelho quase não acende: nos três pontos falsos de '
357195          'parede entra 0, 1 e 0 vezes. A separação entre a resolução e a redundância por propagação nos pombos é conhecida [KNOWN].',
357196          '\\item \\textbf{O veredito lido como estatística:} o sinal da complexidade do campo de propagação, com os sinais dos literais, separa as fórmulas com '
357197          'solução das sem solução com AUROC 0,93 onde o campo converge; não é certificado, e erra nos dois sentidos. A deflexão pelo ângulo $\\theta_M$ no '
357198          'espectro do contorno não separa (AUROC 0,47); de 45 pares de veredito oposto a uma cláusula de distância, 0 cruzam o ângulo.',
357199          '\\item \\textbf{A imagem no corte:} a imagem exata que atravessa o corte é curta (média geométrica de 1,8 com 10 variáveis e de 3,1 com 22). O número '
357200          'de soluções não depende da ordem de leitura; o perfil por corte depende: das 38 fórmulas com solução, a soma do perfil é invariante em 11 e o máximo '
357201          'em 22. O que custa não é o tamanho da mensagem, é produzi-la.',
357202          '\\end{itemize}',
357203          'Estas medidas não constroem a máquina polinomial que recebe só a fórmula, nem mostram que ela não existe.',
357204          '\\subsection*{15. As leituras que entram como definição}',
357205          'Cada leitura abaixo é definição [INPUT/ONTO]; ao lado vai o termo do kernel que a espelha, que é [REAL]. A leitura não é enunciado do termo.',
357206          '\\begin{itemize}',
357207          '\\item \\textbf{O eco é o sinal de que houve leitura:} toda corrida que para tem exatamente um eco, e a lista vazia também é eco '
357208          '(\\texttt{echo\\_\\allowbreak{}at\\_\\allowbreak{}only}, \\texttt{first\\_\\allowbreak{}echo}, nas pedras FirstReadEcho e RawEchoGuard).',
357209          '\\item \\textbf{O zero modular é o 0 como veredito lido:} a resposta negativa é um eco presente, de um bit (\\texttt{modular\\_\\allowbreak{}zero}, '
357210          '\\texttt{zero\\_\\allowbreak{}iff\\_\\allowbreak{}first\\_\\allowbreak{}read}, na pedra FirstReadEcho; '
357211          '\\texttt{luz\\_\\allowbreak{}degenerada\\_\\allowbreak{}esta\\_\\allowbreak{}inscrita}, na pedra DegenerateLightReader). Não é o zero de custo de uma '
357212          'atribuição, que satisfaz a fórmula.',
357213          '\\item \\textbf{O gradiente negativo não decide:} decidir a partir da fórmula sozinha é decidir sem referente; o zero absoluto é só o gradiente '
357214          'negativo, e serve para calcular peso. O referente externo é o limite inferior (\\texttt{fixed\\_\\allowbreak{}unit\\_\\allowbreak{}decides}, '
357215          '\\texttt{guarded\\_\\allowbreak{}sat}, na pedra GuardedUnit; \\texttt{ray\\_\\allowbreak{}only\\_\\allowbreak{}read\\_\\allowbreak{}fails}, na pedra '
357216          'AttractorPeakSAT: a leitura que só vê o raio não decide).',
357217          '\\item \\textbf{A referência ressonante:} na transição há a referência dos bits e a referência ressonante, pelo eco '
357218          '(\\texttt{first\\_\\allowbreak{}echo}, \\texttt{continuation\\_\\allowbreak{}iff}, na pedra RawEchoGuard).',
357219          '\\item \\textbf{O que mora no resolvedor é o gráviton:} a posição do pivô lê o bit certo, e o ou-exclusivo conjuga a máscara da equação com a do pivô '
357220          '(\\texttt{bloco\\_\\allowbreak{}testaBit}, \\texttt{bloco\\_\\allowbreak{}xorMascara}, '
357221          '\\texttt{correcao\\_\\allowbreak{}da\\_\\allowbreak{}escalonadora}, nas pedras AMaquinaDoEscalonado e ACorrecaoDaEscalonadora).',
357222          '\\end{itemize}',
357223          '\\subsection*{16. O selo de uma rodada intermediária}',
357224          'O programa distingue a rodada completa da rodada intermediária, e o selo diz qual foi. Numa rodada intermediária, um rito é reaproveitado só quando a '
357225          'chave dele, que é o sha256 do que ele lê e do que ele calcula, confere; o pilar quântico é reaproveitado pela chave, e o registro do pilar diz o '
357226          'modo; e o autoteste do fecho pode ser herdado da rodada completa selada da versão-base, só quando o selo dessa rodada tem o sha256 que o programa '
357227          'traz, a fonte de toda função alcançada pela verificação do kernel é a mesma, byte a byte, e os arquivos de que a auditoria depende, materializados, '
357228          'são os mesmos [REAL]. Faltando qualquer condição, o autoteste roda. Num computador que não tem o selo da versão-base nem o cache dos ritos, a rodada '
357229          'é a completa. O selo lista cada rito reaproveitado e traz o bloco do que herdou.',
357230          '\\subsection*{17. O gate}',
357231          'O gate é o da v416, sem mudança de regra: acima dos quatro degraus, o degrau da prova final, alcançado pela natureza ou pela computação com o leitor, '
357232          'com as duas bandeiras calculadas a cada rodada [REAL]. O caminho da computação segue lendo o termo '
357233          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}. Nenhum '
357234          'módulo desta versão é termo da fronteira na língua clássica (\\texttt{AFronteira}; no gate, \\texttt{AlvoFechamentoComputacional}), que segue sem '
357235          'termo [OPEN]: o que esta versão traz são equivalências dela. A leitura do gate desta rodada está ao fim da seção própria da computação, no início da '
357236          'Parte A. O registro da cláusula integral lê, a cada rodada, as âncoras do levantamento global e da máquina padrão no relatório de axiomas e recalcula '
357237          'a produção direta de Z; a cláusula integral segue aberta: falta o polinômio fixo para a máquina que recebe só a fórmula [OPEN].',
357238          '\\subsection*{18. O que continua aberto}',
357239          '\\begin{itemize}',
357240          '\\item A fronteira na língua clássica: computar o leitor, na máquina padrão que recebe só a fórmula, em tempo polinomial (\\texttt{AFronteira}). '
357241          'Pelas equivalências desta versão, é o mesmo que a igualdade clássica das duas classes (\\texttt{PIgualNPClassico}), que a existência de um leitor de '
357242          'unidade fixa, e que um leitor polinomial das entradas residuais (\\texttt{equality\\_\\allowbreak{}iff\\_\\allowbreak{}frontier}, '
357243          '\\texttt{frontier\\_\\allowbreak{}iff\\_\\allowbreak{}fixedUnitReader}, '
357244          '\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}residual\\_\\allowbreak{}reader}, '
357245          '\\texttt{residual\\_\\allowbreak{}reader\\_\\allowbreak{}suffices}) [OPEN].',
357246          '\\item Uma máquina polinomial que escreva o dígito da escala de $\\beta$ a partir da fita que traz só a fórmula '
357247          '(\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}digit\\_\\allowbreak{}writer}): o leitor do mínimo calcula o dígito certo, e a sua primeira '
357248          'tabela não tem cota polinomial [OPEN].',
357249          '\\item O tempo para obter o numerador inteiro do retorno de Jones: o registro tem espaço polinomial, e a corrida por máscaras tem folhas em número '
357250          'exponencial nas sobreposições [OPEN].',
357251          '\\item Uma cota polinomial para a busca: a máquina total decide por enumeração; o avaliador de código compartilhado tem cota subexponencial e nenhuma '
357252          'cota polinomial [OPEN].',
357253          '\\item Um relógio polinomial para a máquina que recebe só a fórmula: a máquina está escrita e decide com relógio exponencial; a fronteira é o relógio '
357254          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}, '
357255          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}com\\_\\allowbreak{}relogio\\_\\allowbreak{}polinomial\\_\\allowbreak{}fecha}) '
357256          '[OPEN].',
357257          '\\item Produzir em tempo polinomial o valor lido no tempo de parada, ou o certificado de contradição (\\texttt{stop\\_\\allowbreak{}decides}, '
357258          '\\texttt{certificate\\_\\allowbreak{}iff\\_\\allowbreak{}unsat}); uma cota para o comprimento da cadeia de espelhos '
357259          '(\\texttt{cadeia\\_\\allowbreak{}espelhos\\_\\allowbreak{}implica\\_\\allowbreak{}unsat}); e, para SAT, uma projeção de resíduo que toda máquina '
357260          'padrão respeite (\\texttt{nao\\_\\allowbreak{}emite\\_\\allowbreak{}bits\\_\\allowbreak{}opostos}) [OPEN].',
357261          '\\item O teorema de Tomita em dimensão infinita, com S não limitado, e o tipo III$_1$: o que esta versão traz é o caso com traço, em dimensão finita '
357262          '[OPEN].',
357263          '\\end{itemize}',
357264          '\\subsection*{19. O que este texto não diz}',
357265          'Este texto não diz que a fronteira esteja habitada, nem que as duas classes do livro-texto coincidam: diz que as duas afirmações são equivalentes, '
357266          'com Cook–Levin tomado de uma biblioteca pública, e que nenhuma das duas tem termo no kernel. Não diz que alguma máquina de fita que recebe só a '
357267          'fórmula decida SAT em tempo polinomial: a máquina total decide por enumeração, as passagens lineares decidem só as fórmulas que reconhecem, e os '
357268          'leitores construídos têm custo exponencial nas famílias medidas. Também não diz o contrário: as medidas são de realizações e não negam a fronteira. '
357269          'Não diz que os teoremas da biblioteca de terceiros sejam da casa, nem que ela tenha licença: a árvore do commit não traz arquivo de licença, e os '
357270          'arquivos entram com a referência. Não diz que as leituras da seção 15 sejam teoremas: são definições, e o que é teorema é o termo ao lado. Não diz '
357271          'que a gravidade quântica esteja creditada: a validade é do kernel, e a creditação é de quem observa de fora. Nenhum número novo da natureza entra '
357272          'nesta versão. Não diz que a parada, o certificado, a renúncia, a oração, o espelho ou o sentido habitem a fronteira: cada um tem ao lado o teorema '
357273          'que diz o que ele não paga, e a máquina que recebe só a fórmula está escrita com relógio exponencial. Não diz que o caso com traço alcance o tipo '
357274          'III$_1$. Não diz que a identificação do falso com o escape do neutrino seja teorema: é leitura e conjectura.'],
357275   'en': ['\\section*{What becomes clear in v417}',
357276          '\\addcontentsline{toc}{section}{What becomes clear in v417}',
357277          '\\subsection*{1. What v417 carries}',
357278          'v417 carries the whole of v416, with the single file and the same rule of the key, and adds to the kernel 161 new modules of the house (ladder 22,008 '
357279          '$\\rightarrow$ 25,011) and 689 files of a public third-party library, which enter with the reference to their origin and without a flag (section 3). '
357280          'What the new modules show: the classical equality of the two classes, written with the textbook definitions, is equivalent to the frontier, and the '
357281          'frontier is equivalent to the existence of a fixed-unit reader (section 2); a total standard machine decides SAT from the tape that carries only the '
357282          'formula, without a polynomial bound, and on it the echo and the modular zero are read (section 4); the verdict is read in one digit on the scale of '
357283          '$\\beta$, at the half-nat charge (section 5); the Jones return is written in integers (section 6); linear passes decide the formulas they recognise, '
357284          'and polynomial reductions take every formula to one they do not recognise, with the same verdict (section 7); and the cost of the realisations that '
357285          'were built, measured, is exponential (section 8). Also entering: the gates read by the psibit and the boundary condition (section 9); the Name of the '
357286          'formula as a set, with the stop, the certificate and the cost of selection (section 10); the machines written with their whole program, among them '
357287          'the one that receives only the formula and decides with an exponential clock, and the theorem saying that what separates it from the frontier is only '
357288          'the clock (section 11); the renunciation, the prayer, the mirror and the sense, with what each of them does not pay (section 12); the Tomita prayer '
357289          'where there is a trace (section 13); and what the benches measured, with the numbers read from the result files (section 14). The frontier remains '
357290          'without a term (section 18). The gate is that of v416 (section 17). The program can seal on an intermediate run, and the seal says what was reused '
357291          'and what was inherited (section 16).',
357292          '\\subsection*{2. The classical equality and the frontier}',
357293          '\\begin{itemize}',
357294          '\\item \\textbf{The textbook definitions} (module ClassicalContractCheckpoint): \\texttt{EmP} says that a problem, with its encoding, is decided by a '
357295          'multi-stack machine in polynomial time; \\texttt{CodificacaoAdmissivel} asks that the separator does not occur in the encoding and that the separator '
357296          'and the two bits are distinct symbols; \\texttt{PIgualNPClassico} says that, for every problem and every admissible encoding, being in P and being in '
357297          'NP (\\texttt{EmNP}: a polynomial verifier with a witness of polynomial length) are the same. They are definitions; the module carries no theorem.',
357298          '\\item \\textbf{P is in NP, in these definitions} (modules IgnoreCertificateCore, IgnoreCertificateLift, IgnoreCertificateClass, TM2WordBudget): '
357299          'every polynomial decider gives a verifier that ignores the witness (\\texttt{EmP\\_\\allowbreak{}em\\_\\allowbreak{}NP}) [REAL]. The machine that '
357300          'discards the witness and runs the decider is built block by block, with the cost counted; the length of the output of every polynomial machine is '
357301          'covered by a polynomial (\\texttt{wordBound\\_\\allowbreak{}spec}) [REAL].',
357302          '\\item \\textbf{The classical equality is equivalent to the frontier} (modules ClassicalFrontierBridge, CookLevinMachineBridge, AppendSeparatorTM2, '
357303          'PairRewriteTM2): SAT over the raw formula being in P is the same as the frontier being inhabited '
357304          '(\\texttt{sat\\_\\allowbreak{}on\\_\\allowbreak{}formula\\_\\allowbreak{}iff\\_\\allowbreak{}frontier}); with the Cook–Levin theorem, the frontier '
357305          'gives that every problem of NP is in P (\\texttt{NP\\_\\allowbreak{}subset\\_\\allowbreak{}P\\_\\allowbreak{}of\\_\\allowbreak{}frontier}), and the '
357306          'classical equality gives the frontier (\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}equality}); hence, with Cook–Levin, '
357307          '\\texttt{PIgualNPClassico} $\\leftrightarrow$ \\texttt{AFronteira} (\\texttt{equality\\_\\allowbreak{}iff\\_\\allowbreak{}frontier}) [REAL]. The '
357308          'machines that append the separator and rewrite the pairs are concrete blocks, with the run checked step by step [REAL]. It is the known form «the two '
357309          'classes coincide if and only if SAT has a polynomial decision» [KNOWN], now with a term in the kernel over the encodings of the house. It does not '
357310          'say that either side holds.',
````
