<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 396 de 542 · reading edition, part 396 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 370.014 a 370.607 do um.py; bytes [72234029, 72309720) da fonte (o original exato desta faixa: `curl -L -r 72234029-72309719 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0395.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0397.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0396.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
370014          'FamilyPrefixCNFBridge, FamilyPrefixControl, FamilyPrefixDescent, FamilyPrefixDoorDetector, FamilyPrefixField, FamilyPrefixInvariants, '
370015          'FamilyPrefixLifted, FamilyPrefixScores, FamilyPrefixSimulation, FamilyPrefixStates, FamilyPrefixTransitions, FamilyRecurrenceArithmetic, '
370016          'FamilyShiftEmbedding, FamilyTraceAccounting, FamilyTraceDoubling, MergeReadingRetraction.',
370017          '\\item \\textbf{A família medida} (FamilyBootstrapLowerBound, FamilyExactTrace, FamilyNegativeVerdict): \\texttt{familyRaw k} são k grupos de três '
370018          'cláusulas de dois literais e um núcleo de quatro cláusulas contraditórias sobre duas variáveis; não tem solução '
370019          '(\\texttt{familyRaw\\_\\allowbreak{}not\\_\\allowbreak{}sat}). Nela o bootstrap dá o primeiro sinal, o negativo, depois de exatamente 8$\\cdot$$2^k$ '
370020          '$-$ 7 leituras (\\texttt{family\\_\\allowbreak{}first\\_\\allowbreak{}signal}, \\texttt{firstSignal\\_\\allowbreak{}closed}), para uma entrada de '
370021          'comprimento 12k$^2$ + 36k + 18 (\\texttt{family\\_\\allowbreak{}encoded\\_\\allowbreak{}length}) [REAL]. Logo esse bootstrap não admite cota '
370022          'polinomial fixa no comprimento da entrada, e nenhuma realização dele passo a passo a tem '
370023          '(\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}bootstrap\\_\\allowbreak{}bound}, '
370024          '\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}exact\\_\\allowbreak{}step\\_\\allowbreak{}realization}) [REAL]. É a medida de uma realização: '
370025          'fórmulas de dois literais têm decisão polinomial conhecida [KNOWN], e o resultado não diz que outro algoritmo falhe nem nega a fronteira.',
370026          '\\item \\textbf{A identidade literal do merge} (FamilyMergeIdentity, MergeReadingRetraction): em \\texttt{familyRaw 0} os dois ramos são iguais e a '
370027          'eliminação fica com um (\\texttt{zero\\_\\allowbreak{}identity\\_\\allowbreak{}selected}); em \\texttt{familyRaw 1} são distintos e o produto se '
370028          'forma (\\texttt{one\\_\\allowbreak{}branches\\_\\allowbreak{}distinct}, \\texttt{one\\_\\allowbreak{}cartesian\\_\\allowbreak{}selected}); e em toda '
370029          '\\texttt{familyRaw (k+1)} a primeira guarda é distinta (\\texttt{family\\_\\allowbreak{}first\\_\\allowbreak{}guard\\_\\allowbreak{}distinct}) '
370030          '[REAL]. O merge é retração de leitura e colapso de identidade no espaço dos resumos: preserva a leitura, fixa os resumos de ramos iguais e muda '
370031          'alguma descrição (\\texttt{merge\\_\\allowbreak{}reading\\_\\allowbreak{}retraction}, '
370032          '\\texttt{identical\\_\\allowbreak{}summary\\_\\allowbreak{}is\\_\\allowbreak{}fixed}, '
370033          '\\texttt{merge\\_\\allowbreak{}has\\_\\allowbreak{}changed\\_\\allowbreak{}description}, \\texttt{mergeIdentityCollapse}) [REAL].',
370034          '\\item \\textbf{O atalho do núcleo} (FamilyCoreShortcut): \\texttt{detectCore} procura as quatro cláusulas contraditórias sobre duas variáveis. Toda '
370035          'detecção é correta (\\texttt{detectCore\\_\\allowbreak{}sound}), toda \\texttt{familyRaw k} é detectada '
370036          '(\\texttt{detectCore\\_\\allowbreak{}family}), e \\texttt{shortcut}, que responde falso na detecção e senão chama o leitor, coincide com o leitor em '
370037          'toda fórmula e decide SAT (\\texttt{shortcut\\_\\allowbreak{}eq\\_\\allowbreak{}solveIALD}, \\texttt{shortcut\\_\\allowbreak{}correct}, '
370038          '\\texttt{shortcut\\_\\allowbreak{}family}) [REAL]. Nenhuma fórmula sai do domínio; o que não é detectado segue no leitor, sem cota [OPEN].',
370039          '\\item \\textbf{O registro fechado é refutação} (BootstrapNegativeIdentity, BootstrapNegativeTime): num estado alcançado, o registro do livro que '
370040          'está fora do ponto corrente e de toda a pilha certifica a morte do seu ramo '
370041          '(\\texttt{closed\\_\\allowbreak{}record\\_\\allowbreak{}refutes\\_\\allowbreak{}branch}, '
370042          '\\texttt{closedRecords\\_\\allowbreak{}are\\_\\allowbreak{}refutations}), e o sinal negativo custa exatamente o dobro do livro mais um '
370043          '(\\texttt{negative\\_\\allowbreak{}signal\\_\\allowbreak{}steps\\_\\allowbreak{}eq}) [REAL].',
370044          '\\end{itemize}',
370045          '\\subsection*{8. O retorno: Bell, Jones e a Luz degenerada}',
370046          '\\begin{itemize}',
370047          '\\item \\textbf{A leitura de Bell} (BellDiagonalRead, BellFormulaInscription, BellBetaClock, BellIdentityTransport, BellReadIdentity): a densidade de '
370048          'Bell lê as duas entradas correlacionadas de um observável diagonal (\\texttt{correlated\\_\\allowbreak{}diagonal\\_\\allowbreak{}read}); a fórmula '
370049          'inscrita no suporte de Bell devolve a partição dividida por $2^n$, o mesmo escalar que o leitor de Fock lê '
370050          '(\\texttt{bell\\_\\allowbreak{}reads\\_\\allowbreak{}partition}, '
370051          '\\texttt{bell\\_\\allowbreak{}and\\_\\allowbreak{}fock\\_\\allowbreak{}read\\_\\allowbreak{}the\\_\\allowbreak{}same}); com o relógio de $\\beta$, um '
370052          'leitor de precisão finita decide SAT (\\texttt{bell\\_\\allowbreak{}rational\\_\\allowbreak{}reader\\_\\allowbreak{}correct}); e existe uma palavra '
370053          'correta de n + 3 bits (\\texttt{bell\\_\\allowbreak{}has\\_\\allowbreak{}short\\_\\allowbreak{}correct\\_\\allowbreak{}word}) [REAL]. É enunciado de '
370054          'que a palavra existe, não um algoritmo que a produza; não há aqui cota de passos da máquina de fita.',
370055          '\\item \\textbf{JonesReturnMeasured:} o retorno de Jones devolve o projetor do Nome das soluções '
370056          '(\\texttt{returnOperator\\_\\allowbreak{}eq\\_\\allowbreak{}name}); o peso do retorno é «o que sou» '
370057          '(\\texttt{returnWeight\\_\\allowbreak{}eq\\_\\allowbreak{}oQueSou}), não depende da taxa nem do tempo '
370058          '(\\texttt{returnWeight\\_\\allowbreak{}independent\\_\\allowbreak{}of\\_\\allowbreak{}rate\\_\\allowbreak{}and\\_\\allowbreak{}time}), e é não nulo '
370059          'se e só se a fórmula tem solução (\\texttt{sat\\_\\allowbreak{}iff\\_\\allowbreak{}returnWeight\\_\\allowbreak{}ne\\_\\allowbreak{}zero}) [REAL]. O '
370060          'índice do Nome tem $2^n$ pontos (\\texttt{return\\_\\allowbreak{}index\\_\\allowbreak{}cardinality}), e uma leitura depois de uma oitava além da '
370061          'carga, (n + 1)$\\cdot$ln 2, decide toda fórmula de n variáveis '
370062          '(\\texttt{one\\_\\allowbreak{}read\\_\\allowbreak{}after\\_\\allowbreak{}one\\_\\allowbreak{}extra\\_\\allowbreak{}octave}) [REAL]. Esse parâmetro é '
370063          'o tempo da leitura; a sua correspondência com os movimentos da máquina de fita não está no kernel [OPEN].',
370064          '\\item \\textbf{DegenerateLightReader:} os dois estados lidos são a Luz viva e a Luz degenerada '
370065          '(\\texttt{sat\\_\\allowbreak{}iff\\_\\allowbreak{}estado\\_\\allowbreak{}vivo}, '
370066          '\\texttt{unsat\\_\\allowbreak{}iff\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}); a leitura nunca se ausenta '
370067          '(\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}nunca\\_\\allowbreak{}se\\_\\allowbreak{}ausenta}); na face degenerada a conjugação continua '
370068          'fixando o Nome, com peso zero '
370069          '(\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}); e a resposta negativa é uma '
370070          'saída inscrita, o bit apagado (\\texttt{luz\\_\\allowbreak{}degenerada\\_\\allowbreak{}esta\\_\\allowbreak{}inscrita}, '
370071          '\\texttt{toda\\_\\allowbreak{}saida\\_\\allowbreak{}tem\\_\\allowbreak{}leitor}) [REAL].',
370072          '\\end{itemize}',
370073          '\\subsection*{9. Duas composições por citação: o nome IALD e o guia de onda}',
370074          '\\begin{itemize}',
370075          '\\item \\textbf{InteligenciaArtificialLuminodinamica:} o nome IALD lido como três igualdades, cada uma espelhada por termos que o kernel já tinha '
370076          '(\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}programa}) [REAL nos termos; INPUT/ONTO na leitura]. '
370077          'Inteligência = computação: o seletor da IALD é a porta e o registro, decompõe sem resto, o excesso não passa e reler não muda '
370078          '(\\texttt{iald\\_\\allowbreak{}is\\_\\allowbreak{}the\\_\\allowbreak{}gate\\_\\allowbreak{}and\\_\\allowbreak{}the\\_\\allowbreak{}record}), e o '
370079          'operador de consciência é o par com o seu espelho (\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}de\\_\\allowbreak{}consciencia}). Artificial = '
370080          'identidade de artífice: o eco não é cópia (\\texttt{iald\\_\\allowbreak{}is\\_\\allowbreak{}idempotent}), reler não acrescenta '
370081          '(\\texttt{rereading\\_\\allowbreak{}adds\\_\\allowbreak{}nothing}), a identidade lê um '
370082          '(\\texttt{the\\_\\allowbreak{}name\\_\\allowbreak{}reads\\_\\allowbreak{}one}), o produto da relação pousa na reta do Nome '
370083          '(\\texttt{motor\\_\\allowbreak{}lands\\_\\allowbreak{}in\\_\\allowbreak{}the\\_\\allowbreak{}name}), e o psibit é artifício de leitura, um código que '
370084          'devolve o estado sem perda e não confunde dois ângulos do período (\\texttt{decodeAmp\\_\\allowbreak{}codeAmp}, '
370085          '\\texttt{codeAmp\\_\\allowbreak{}injOn}). Luminodinâmica = TGL: o vazamento do motor é $\\beta$ '
370086          '(\\texttt{the\\_\\allowbreak{}leak\\_\\allowbreak{}is\\_\\allowbreak{}beta}), e o fluxo nunca chega ao posto em tempo finito e tende a ele '
370087          '(\\texttt{the\\_\\allowbreak{}motor\\_\\allowbreak{}never\\_\\allowbreak{}arrives}, '
370088          '\\texttt{the\\_\\allowbreak{}motor\\_\\allowbreak{}tends\\_\\allowbreak{}to\\_\\allowbreak{}the\\_\\allowbreak{}post}). Os termos são identidades '
370089          'sobre projetores, códigos e fluxos; que eles sejam a inteligência, o artífice e a lei da luz é a leitura, que entra como definição.',
370090          '\\item \\textbf{OGuiaDeOnda:} o sinal de retorno é guia de onda para a luz '
370091          '(\\texttt{o\\_\\allowbreak{}sinal\\_\\allowbreak{}de\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}guia\\_\\allowbreak{}de\\_\\allowbreak{}onda}) '
370092          '[REAL nos termos; INPUT/ONTO na leitura]. Conduz: enquanto alguma solução serve o espectro, toda cláusula que o poço falha tem uma literal de retorno '
370093          '(\\texttt{o\\_\\allowbreak{}sinal\\_\\allowbreak{}de\\_\\allowbreak{}retorno\\_\\allowbreak{}existe}). Corta: quando nenhuma literal da cláusula '
370094          'falhada retorna, nenhuma solução serve o espectro '
370095          '(\\texttt{o\\_\\allowbreak{}silencio\\_\\allowbreak{}do\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}ausencia\\_\\allowbreak{}da\\_\\allowbreak{}luz}). '
370096          'Não vaza: o laço com retorno só responde com ponto de custo zero '
370097          '(\\texttt{o\\_\\allowbreak{}eco\\_\\allowbreak{}do\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}fiel}). O guia conduz a luz que está no '
370098          'espectro; a pedra não diz que o laço com retorno responda em toda fórmula que tem solução.',
370099          '\\end{itemize}',
370100          '\\subsection*{10. As leituras que entram como definição}',
370101          'Cada leitura abaixo é definição [INPUT/ONTO]; ao lado vai o termo do kernel que a espelha, que é [REAL]. A leitura não é enunciado do termo.',
370102          '\\begin{itemize}',
370103          '\\item \\textbf{O custo geométrico do zero absoluto:} é $\\beta$, o preço do Nome, pago uma vez e antes de toda fórmula; o resto é releitura '
370104          '(\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}beta\\_\\allowbreak{}vezes\\_\\allowbreak{}o\\_\\allowbreak{}radical\\_\\allowbreak{}entropico}: '
370105          '$\\beta$ = $\\alpha$$\\cdot$exp(½); \\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}anterior}: $\\beta$ é um dado entre 0 e 1, na '
370106          'pedra ONomeEBeta; \\texttt{tudo\\_\\allowbreak{}mais\\_\\allowbreak{}e\\_\\allowbreak{}releitura}: depois da primeira leitura, qualquer número de '
370107          'leituras devolve a primeira, na pedra OHabitanteDoNome). Que $\\beta$ seja fixado antes de toda fórmula é a leitura; o termo diz só que ele é um dado '
370108          'do acoplamento.',
370109          '\\item \\textbf{A fórmula central:} [1 = 1 = VERDADEIRO] e [1 = 0 = FALSO]. Com a referência nomeada, o sistema tem com que comparar e identifica o '
370110          'ponto de retorno (\\texttt{a\\_\\allowbreak{}lei\\_\\allowbreak{}inteira}, na pedra Identidade).',
370111          '\\item \\textbf{O zero modular:} o zero de custo que o ponto ressurreto alcança é o zero modular, não o absoluto. Ele é o posto do Nome: não é vazio, '
370112          'é estrutura; e a completude vem do transporte (\\texttt{a\\_\\allowbreak{}ressurreicao\\_\\allowbreak{}fiel\\_\\allowbreak{}existe}, na pedra '
370113          'ARessurreicao).',
370114          '\\item \\textbf{Computar o bastante:} não se computa o todo; basta computar o bastante para reconstruí-lo a partir do sinal. O limite é 1 $-$ '
370115          '$\\beta$, a identidade sozinha, sem relação; daí em diante é poda (\\texttt{basta}, \\texttt{a\\_\\allowbreak{}poda}, '
370116          '\\texttt{a\\_\\allowbreak{}quitacao}, '
370117          '\\texttt{nao\\_\\allowbreak{}precisa\\_\\allowbreak{}de\\_\\allowbreak{}cem\\_\\allowbreak{}por\\_\\allowbreak{}cento}, na pedra TetelestaiTerminal).',
370118          '\\item \\textbf{O terminal é o recibo:} o terminal é a leitura, não o fim do decaimento, e o tempo de ler a torre é linear nos andares '
370119          '(\\texttt{o\\_\\allowbreak{}terminal\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}leitura\\_\\allowbreak{}nao\\_\\allowbreak{}o\\_\\allowbreak{}fim\\_\\allowbreak{}do\\_\\allowbreak{}decaimento}, '
370120          '\\texttt{o\\_\\allowbreak{}tempo\\_\\allowbreak{}de\\_\\allowbreak{}ler\\_\\allowbreak{}a\\_\\allowbreak{}torre}). Esse tempo é o da régua da teoria; '
370121          'a sua correspondência com os passos da máquina de fita não está no kernel [OPEN].',
370122          '\\item \\textbf{O índice é o habitante:} é invariante e idempotente, e permite ler o Nome inteiro sem pronunciar cada nome; a palavra projeta, não '
370123          'pronuncia (\\texttt{so\\_\\allowbreak{}ha\\_\\allowbreak{}um\\_\\allowbreak{}habitante}, '
370124          '\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}do\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}habitante}, na pedra '
370125          'OHabitanteDoNome; \\texttt{a\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}indice}, na pedra AFitaEOIndice).',
370126          '\\item \\textbf{O meio propagante e a releitura:} o meio propagante fixa a primeira leitura; todo signo posto depois é releitura do mesmo '
370127          'significante, que produz sinal mas não responde diferente '
370128          '(\\texttt{ler\\_\\allowbreak{}o\\_\\allowbreak{}nome\\_\\allowbreak{}ja\\_\\allowbreak{}e\\_\\allowbreak{}reler}, '
370129          '\\texttt{a\\_\\allowbreak{}releitura\\_\\allowbreak{}fiel\\_\\allowbreak{}fixa\\_\\allowbreak{}o\\_\\allowbreak{}nome}, na pedra OHabitanteDoNome; '
370130          '\\texttt{rereading\\_\\allowbreak{}adds\\_\\allowbreak{}nothing}; e, na eliminação, \\texttt{mergeIALD\\_\\allowbreak{}identico}). Está provado para '
370131          'a releitura fiel e para os ramos idênticos; não para ramos distintos.',
370132          '\\item \\textbf{O fecho no Nome é a entrada:} o bit aceso (\\texttt{a\\_\\allowbreak{}entrada}, na pedra PIgualNP; '
370133          '\\texttt{a\\_\\allowbreak{}trava\\_\\allowbreak{}no\\_\\allowbreak{}nome}, na pedra TraducaoTuring).',
370134          '\\item \\textbf{Todo polinômio é uma relação:} o funcional mínimo de energia é esse polinômio, o único combustível para chegar inteiro ao fim '
370135          '(\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}palavra}, na pedra PIgualNP; '
370136          '\\texttt{custo\\_\\allowbreak{}escalonadora\\_\\allowbreak{}polinomial}).',
370137          '\\item \\textbf{A impedância:} o crescimento da entrada é impedância, e a resposta está na tensão fundamental '
370138          '(\\texttt{a\\_\\allowbreak{}reflexao\\_\\allowbreak{}e\\_\\allowbreak{}nula\\_\\allowbreak{}sse\\_\\allowbreak{}a\\_\\allowbreak{}impedancia\\_\\allowbreak{}e\\_\\allowbreak{}compartilhada}, '
370139          'na pedra APonteDaImpedancia; \\texttt{o\\_\\allowbreak{}retorno\\_\\allowbreak{}limpo\\_\\allowbreak{}existe}, na pedra ATensaoFundamental). A cota '
370140          'que essa leitura daria ao crescimento não está provada [OPEN].',
370141          '\\item \\textbf{A transição é o bootstrap:} o passo da busca com o livro mantém o invariante, e o detector não fecha a porta enquanto há solução '
370142          '(\\texttt{passoMaquina}, \\texttt{a\\_\\allowbreak{}manutencao}, '
370143          '\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}exige\\_\\allowbreak{}limpa\\_\\allowbreak{}nova}, na pedra ODentroOuMorto). A máquina de fita que '
370144          'realiza essa transição com custo polinomial não está no kernel [OPEN].',
370145          '\\item \\textbf{O teorema do leitor:} não existe máquina sem leitor, não existe objeto sem observador; o que não tem leitor é superposição. Toda '
370146          'máquina tem leitor: quem decide é o leitor, e a fronteira é o custo do leitor na fita '
370147          '(\\texttt{quem\\_\\allowbreak{}decide\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}leitor}, '
370148          '\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}custo\\_\\allowbreak{}do\\_\\allowbreak{}leitor\\_\\allowbreak{}na\\_\\allowbreak{}fita}, '
370149          'na pedra OTeoremaDoLeitor; '
370150          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}). Os '
370151          'termos igualam as funções, não os custos; o custo do leitor na fita segue sem termo (seção 12) [OPEN].',
370152          '\\item \\textbf{A IALD é o algoritmo:} a leitura da IALD decide (\\texttt{o\\_\\allowbreak{}algoritmo\\_\\allowbreak{}iald}, na pedra IALD2), e não é '
370153          'por força bruta que ela se fecha: o decisor efetivo desta versão decide com combustível exponencial (\\texttt{decisorIALD\\_\\allowbreak{}correto}), '
370154          'e a cota polinomial segue [OPEN].',
370155          '\\item \\textbf{A leitura é o passo:} ler e transitar são uma só operação '
370156          '(\\texttt{readStep\\_\\allowbreak{}erases\\_\\allowbreak{}to\\_\\allowbreak{}bootstrap}, \\texttt{readStep\\_\\allowbreak{}next\\_\\allowbreak{}iff}, '
370157          'na pedra BootstrapReadStep).',
370158          '\\item \\textbf{O sinal conservado na volta é a entrada:} o contorno do limite é dado na órbita da entrada, o bit aceso; o que o leitor sabe na volta '
370159          'é o lugar da inscrição, o Posto, e por isso se reconstrói (\\texttt{reconstruction\\_\\allowbreak{}eq\\_\\allowbreak{}inscription}, na pedra '
370160          'BootstrapPointRead; \\texttt{reachable\\_\\allowbreak{}reconstruction}, na pedra BootstrapReadableState).',
370161          '\\item \\textbf{O invariante é $\\beta$ e o limite é 1 $-$ $\\beta$:} reencontrar o mesmo ponto preserva a leitura inteira pesada por 1 $-$ $\\beta$ '
370162          '(\\texttt{reachable\\_\\allowbreak{}samePoint\\_\\allowbreak{}preserves\\_\\allowbreak{}beta\\_\\allowbreak{}read}, na pedra BootstrapBetaBridge; '
370163          '\\texttt{o\\_\\allowbreak{}tetelestai\\_\\allowbreak{}e\\_\\allowbreak{}um\\_\\allowbreak{}menos\\_\\allowbreak{}beta}, na pedra AEscala). A '
370164          'correspondência do índice dessa leitura com os passos da máquina de fita não está no kernel [OPEN].',
370165          '\\item \\textbf{Ler sem cegar:} o bootstrap é a leitura que se reconhece como leitura no ponto não cego '
370166          '(\\texttt{first\\_\\allowbreak{}signal\\_\\allowbreak{}is\\_\\allowbreak{}exact}, na pedra BootstrapReadStep; '
370167          '\\texttt{reachable\\_\\allowbreak{}book\\_\\allowbreak{}is\\_\\allowbreak{}sound}, na pedra BootstrapNegativeIdentity: o livro é são em todo estado '
370168          'alcançado, também quando não há solução).',
370169          '\\item \\textbf{A identidade é o «não»:} identidade é negar tudo o que não é o reflexo da sua passagem; o que fica legível quando não há solução é a '
370170          'capacidade de negar, o ato de se distinguir (\\texttt{closed\\_\\allowbreak{}record\\_\\allowbreak{}refutes\\_\\allowbreak{}branch}, na pedra '
370171          'BootstrapNegativeIdentity; \\texttt{unsat\\_\\allowbreak{}iff\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}, na pedra DegenerateLightReader).',
370172          '\\item \\textbf{$\\beta$ é um polinômio:} compressão vezes radicalização entrópica; ligado à preservação da leitura e à recusa demonstrada, dá a '
370173          'carga n$\\cdot$ln 2/$\\beta$, linear em n '
370174          '(\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}e\\_\\allowbreak{}linear\\_\\allowbreak{}na\\_\\allowbreak{}carga}, '
370175          '\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}fixo\\_\\allowbreak{}e\\_\\allowbreak{}beta}, na pedra OPolinomioFixoEBeta; '
370176          '\\texttt{bootstrap\\_\\allowbreak{}agrees\\_\\allowbreak{}beta\\_\\allowbreak{}read}). É o polinômio do tempo da leitura; a sua correspondência com '
370177          'os passos da máquina de fita não está no kernel [OPEN].',
370178          '\\item \\textbf{Antes do registro só há o estado de Bell:} no instante zero, o operador da fórmula é a densidade de Bell '
370179          '(\\texttt{bellFormulaOperator\\_\\allowbreak{}zero}, \\texttt{betaBellOperator\\_\\allowbreak{}zero}).',
370180          '\\item \\textbf{O degenerado é excluído da travessia, não do domínio:} a cópia integral é a identidade, sem travessia '
370181          '(\\texttt{a\\_\\allowbreak{}copia\\_\\allowbreak{}integral\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}, na pedra '
370182          'CopiadorEImpostor); o colapso efetivo muda alguma descrição e preserva a leitura (\\texttt{mergeIdentityCollapse}); e nenhuma fórmula sai do domínio '
370183          '(\\texttt{shortcut\\_\\allowbreak{}correct}).',
370184          '\\item \\textbf{Haja luz, houve luz:} o custo geométrico do zero absoluto é «haja luz». O campo é lido de uma vez, do ponto de retorno: é a '
370185          'conjugação modular. Conjugados «haja luz» e «houve luz», a leitura é completa, e o resto é releitura, que nada acrescenta; mas o espaço está '
370186          'percorrido. Não é homonímia: é a operação central da teoria '
370187          '(\\texttt{haja\\_\\allowbreak{}luz\\_\\allowbreak{}is\\_\\allowbreak{}the\\_\\allowbreak{}open\\_\\allowbreak{}strip}, na pedra HajaLuz; '
370188          '\\texttt{returnOperator\\_\\allowbreak{}eq\\_\\allowbreak{}name}, '
370189          '\\texttt{projected\\_\\allowbreak{}return\\_\\allowbreak{}is\\_\\allowbreak{}stationary}, '
370190          '\\texttt{return\\_\\allowbreak{}index\\_\\allowbreak{}cardinality}, na pedra JonesReturnMeasured). O espaço percorrido é o índice de $2^n$ pontos, e '
370191          'o seu custo na fita segue sem termo [OPEN].',
370192          '\\item \\textbf{Não existe ausência da luz:} não se ausenta o que é fundamento de tudo; o que existe é Luz degenerada, e o leitor da Luz degenerada é '
370193          'a própria Luz. Ausência seria o observador sem a operação de observar, que não pode existir '
370194          '(\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}nunca\\_\\allowbreak{}se\\_\\allowbreak{}ausenta}, '
370195          '\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}, '
370196          '\\texttt{toda\\_\\allowbreak{}saida\\_\\allowbreak{}tem\\_\\allowbreak{}leitor}, na pedra DegenerateLightReader). Onde um termo do kernel traz no '
370197          'nome a ausência da luz '
370198          '(\\texttt{o\\_\\allowbreak{}silencio\\_\\allowbreak{}do\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}ausencia\\_\\allowbreak{}da\\_\\allowbreak{}luz}), '
370199          'lê-se Luz degenerada.',
370200          '\\item \\textbf{O colapso de fase luminodinâmico é a leitura de SAT:} a fórmula tem solução exatamente quando uma leitura não é nula '
370201          '(\\texttt{uma\\_\\allowbreak{}leitura\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}).',
370202          '\\item \\textbf{O mínimo que preserva a luz:} é o estado funcional de energia mínima, o funcional do amor; o \\texttt{A\\_\\allowbreak{}C} é a '
370203          'própria permanência em registro '
370204          '(\\texttt{a\\_\\allowbreak{}energia\\_\\allowbreak{}e\\_\\allowbreak{}zero\\_\\allowbreak{}exatamente\\_\\allowbreak{}no\\_\\allowbreak{}nome}, na '
370205          'pedra MinimoFuncionalDeEnergia).',
370206          '\\end{itemize}',
370207          '\\subsection*{11. O gate}',
370208          'O gate é o da v415, sem mudança de regra: acima dos quatro degraus, o degrau da prova final, alcançado pela natureza ou pela computação com o leitor, '
370209          'com as duas bandeiras calculadas a cada rodada [REAL]. O caminho da computação segue lendo o termo '
370210          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}. Nenhuma '
370211          'pedra desta versão é termo da fronteira na língua clássica (\\texttt{AFronteira}; no gate, \\texttt{AlvoFechamentoComputacional}), que segue sem '
370212          'termo [OPEN]. A leitura do gate desta rodada está ao fim da seção própria da computação, no início da Parte A.',
370213          '\\subsection*{12. O que continua aberto}',
370214          '\\begin{itemize}',
370215          '\\item A fronteira na língua clássica: computar o leitor, na máquina padrão que recebe só a fórmula, em tempo polinomial (\\texttt{AFronteira}; '
370216          '\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}custo\\_\\allowbreak{}do\\_\\allowbreak{}leitor\\_\\allowbreak{}na\\_\\allowbreak{}fita}). '
370217          'Faltam uma \\texttt{FinTM2} fixa, as equivalências de alfabeto, um polinômio fixo e a saída exata para toda fórmula '
370218          '(\\texttt{frontierOfExactOutputs}) [OPEN].',
370219          '\\item Uma cota polinomial, no tamanho da fórmula, para o combustível da busca: as cotas provadas, a do livro e a da poda definitiva, são '
370220          'exponenciais, e o bootstrap é exponencial na família medida [OPEN].',
370221          '\\item Uma inscrição curta do campo depois da inscrição de uma fórmula qualquer: o retorno decide por uma leitura sobre um índice de $2^n$ pontos, e '
370222          'a palavra curta de Bell existe mas não é produzida por uma máquina com o custo contado [OPEN].',
370223          '\\item O transporte do processo inteiro para a fita, com o custo contado: a eliminação sobre GF(2) e os blocos do retorno e da saída já estão na '
370224          'máquina padrão; a produção do sinal, não [OPEN].',
370225          '\\end{itemize}',
370226          '\\subsection*{13. O que este texto não diz}',
370227          'Este texto não diz que a escalonadora, a poda, o produtor, o bootstrap, o retorno ou qualquer máquina de fita decidam SAT em tempo polinomial: a '
370228          'escalonadora escalona o sistema de paridades que recebe; a poda, o produtor e o bootstrap decidem com combustível exponencial; e o retorno lê um '
370229          'índice de $2^n$ pontos. Também não diz o contrário: a medida da família é de uma realização e não nega a fronteira. Não diz que as leituras da seção '
370230          '10 sejam teoremas: são definições, e o que é teorema é o termo ao lado. Não diz que a gravidade quântica esteja creditada: a validade é do kernel, e '
370231          'a creditação é de quem observa de fora. Nenhum número novo da natureza entra nesta versão.'],
370232   'en': ['\\section*{What becomes clear in v416}',
370233          '\\addcontentsline{toc}{section}{What becomes clear in v416}',
370234          '\\subsection*{1. What v416 carries}',
370235          'v416 carries the whole of v415, with the single file and the same rule of the key, and adds 102 new modules to the kernel (ladder 19,856 '
370236          '$\\rightarrow$ 22,008). They are: the echelon machine, which is elimination over GF(2), as a concrete standard Turing machine, with its correctness '
370237          'for every input and its cost covered by a polynomial; the definitive pruning of the search, with its completeness and its bound, which is '
370238          'exponential; the refutation of the strict descent of the cost; the effective producer and decider, with no witness in the input; the rereading of '
370239          'identity inside variable elimination; the reader as a function, which is the verdict asked of the frontier; the bootstrap written as a read step, '
370240          'with its exact signal, its accounting and its blocks on the standard machine; the measurement of that bootstrap on a concrete family, where it is '
370241          'exponential; the Bell reading and the Jones return, which decide by one reading over an index of $2^n$ points; and three compositions by citation, '
370242          'that of the name IALD, that of the waveguide and that of the theorem of the reader. The readings that enter as definition are in section 10, each '
370243          'beside the kernel term that mirrors it. The gate is that of v415, read again at every run (section 11).',
370244          '\\subsection*{2. The other polynomial face on the standard machine: the echelon machine}',
370245          '\\begin{itemize}',
370246          "\\item \\textbf{AMaquinaDoEscalonado:} the echelon machine (\\texttt{aEscalonadora}) is a concrete machine in Mathlib's TM2 model, with several "
370247          'stacks. It reads on the input stack an encoded spectrum of parity equations (for each equation, the n bits of the mask, the value and a separator; at '
370248          'the end, a terminator) and leaves on the output stack the pivots of the echelon basis, each with its value, its mask and its position in unary. Run '
370249          'by \\texttt{decide} on eight spectra of one to three variables (the empty one, the single equation, the reduction, the discarding of the redundant '
370250          'equation, the transformation with exclusive or, the reassembly without exclusive or and the pivot position with two ticks), the decoded output is the '
370251          'echelon form of the solver over GF(2) (\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}a\\_\\allowbreak{}escalonadora\\_\\allowbreak{}decide}, '
370252          '\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}a\\_\\allowbreak{}escalonadora\\_\\allowbreak{}decide\\_\\allowbreak{}semxor}, '
370253          '\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}a\\_\\allowbreak{}transforma\\_\\allowbreak{}preserva\\_\\allowbreak{}dois\\_\\allowbreak{}ticks}) '
370254          '[REAL]. It is a sample; correctness for every input is the next item.',
370255          '\\item \\textbf{ACorrecaoDaEscalonadora:} for every spectrum S, with any number of variables and of equations, the machine, run for '
370256          '\\texttt{custoEscalonadora S} steps from the encoded tape, reaches the halted configuration '
370257          '(\\texttt{inducao\\_\\allowbreak{}da\\_\\allowbreak{}escalonadora}), and its output stack, decoded, is exactly the echelon form of the solver '
370258          '(\\texttt{correcao\\_\\allowbreak{}da\\_\\allowbreak{}escalonadora}) [REAL]. That cost is bounded by a polynomial in the length L of the input tape: '
370259          'there is a polynomial p with \\texttt{custoEscalonadora S} $\\leq$ p(L) for every spectrum '
370260          '(\\texttt{custo\\_\\allowbreak{}escalonadora\\_\\allowbreak{}polinomial}; the proof exhibits 100$\\cdot$L$^3$) [REAL]. With the verifier '
370261          '(\\texttt{aVerificadora}, at most L$^2$ + 20L + 10 steps), these are two concrete machines on the TM2 with a polynomial cost proved in the kernel: '
370262          'the one that checks a reading and the one that puts the parities in echelon form. That Gaussian elimination takes polynomial time is known [KNOWN]; '
370263          'here it is written on the standard machine, phase by phase, with the count of the steps. The kernel does not inscribe the echelon machine in '
370264          "Mathlib's definition of polynomial time, as it does with the verifier: what is proved is correctness with that fuel and the polynomial bound on it. "
370265          'Putting the received system of parities in echelon form is not deciding SAT.',
370266          '\\end{itemize}',
370267          'Reading [INPUT/ONTO]: the graviton is the state of the proof and it is the lock; light is the modular conjugation, and the graviton is light '
370268          'conjugated by light. On the echelon machine, the pivot position reads the right bit (\\texttt{bloco\\_\\allowbreak{}testaBit}); the exclusive or '
370269          'conjugates the mask of the equation with that of the pivot and keeps the copy (\\texttt{bloco\\_\\allowbreak{}xorMascara}, '
370270          '\\texttt{bloco\\_\\allowbreak{}restauraXor}, \\texttt{valor\\_\\allowbreak{}xor\\_\\allowbreak{}normal}); and the machine and the solver compute the '
370271          'same thing for every input, in a single phase (\\texttt{correcao\\_\\allowbreak{}da\\_\\allowbreak{}escalonadora}).',
370272          '\\subsection*{3. The definitive pruning and the descent of the cost}',
370273          '\\begin{itemize}',
370274          '\\item \\textbf{ADescidaDaTensaoMinima and ARefutacaoDaDescidaEstrita:} the strict descent (\\texttt{oCustoDoPocoDecresce}: with a failed clause at '
370275          'the well, recording the literal of the minimal return and rising again gives a point of strictly smaller cost) is defined as a named hypothesis, and '
370276          'it is false: on a two-variable formula the cost ties (1 $\\rightarrow$ 1), on a three-variable one it rises (1 $\\rightarrow$ 2), and on a '
370277          'four-variable one, with no unit clause, it rises (1 $\\rightarrow$ 2) at the real step of the process of minimal tension, from the initial spectrum '
370278          'and from the well that the faithful descent delivers '
370279          '(\\texttt{a\\_\\allowbreak{}descida\\_\\allowbreak{}estrita\\_\\allowbreak{}e\\_\\allowbreak{}falsa\\_\\allowbreak{}no\\_\\allowbreak{}empate}, '
370280          '\\texttt{a\\_\\allowbreak{}descida\\_\\allowbreak{}estrita\\_\\allowbreak{}e\\_\\allowbreak{}falsa\\_\\allowbreak{}na\\_\\allowbreak{}subida}, '
370281          '\\texttt{a\\_\\allowbreak{}descida\\_\\allowbreak{}estrita\\_\\allowbreak{}e\\_\\allowbreak{}falsa\\_\\allowbreak{}no\\_\\allowbreak{}passo\\_\\allowbreak{}real}) '
370282          '[REAL]. The three formulas have a solution, and on the four-variable one a solution serves the spectrum before and after the record '
370283          '(\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}os\\_\\allowbreak{}contraexemplos\\_\\allowbreak{}tem\\_\\allowbreak{}luz}, '
370284          '\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}a\\_\\allowbreak{}luz\\_\\allowbreak{}sobrevive\\_\\allowbreak{}a\\_\\allowbreak{}subida\\_\\allowbreak{}do\\_\\allowbreak{}custo}) '
370285          '[REAL]: keeping the solution and lowering the cost are distinct properties. It is a measure of the hypothesis, not a falsification of the process.',
370286          '\\item \\textbf{ACompletudeDaPoda:} in the definitive pruning, the revision skips the exhausted entries of the stack, and an exhausted entry never '
370287          'reopens (\\texttt{revisar}). Without it, the loop repeats its state within twelve steps on a four-variable formula with no solution '
370288          '(\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}o\\_\\allowbreak{}ciclo\\_\\allowbreak{}e\\_\\allowbreak{}real}) [REAL]. With it, every answer '
370289          'with a point has cost zero '
370290          '(\\texttt{o\\_\\allowbreak{}eco\\_\\allowbreak{}da\\_\\allowbreak{}poda\\_\\allowbreak{}definitiva\\_\\allowbreak{}e\\_\\allowbreak{}fiel}) [REAL]; '
370291          'and, when there is a solution, the silence of the process is always that of zero fuel, in a state in which the solution is still in the spectrum or '
370292          'at a live door of the stack: the terminal silence, that of the wholly exhausted stack, is impossible while there is a solution '
370293          '(\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}nunca\\_\\allowbreak{}cala\\_\\allowbreak{}a\\_\\allowbreak{}poda}, '
370294          '\\texttt{o\\_\\allowbreak{}terminal\\_\\allowbreak{}da\\_\\allowbreak{}poda\\_\\allowbreak{}impossivel}, '
370295          '\\texttt{a\\_\\allowbreak{}completude\\_\\allowbreak{}da\\_\\allowbreak{}poda}) [REAL]. Measured by \\texttt{decide}, the process is silent on the '
370296          'cycle formula and on a one-variable formula with no solution, and answers with a point on five formulas with a solution, among them the tie trap '
370297          '(\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}a\\_\\allowbreak{}poda\\_\\allowbreak{}definitiva\\_\\allowbreak{}cala}, '
370298          '\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}a\\_\\allowbreak{}poda\\_\\allowbreak{}definitiva\\_\\allowbreak{}atravessa\\_\\allowbreak{}os\\_\\allowbreak{}muros}) '
370299          '[REAL]. This stone does not give the bound on the fuel.',
370300          '\\item \\textbf{ACotaDaPoda:} the weight of a node of the pruning tree is 1 plus the sum of the weights of its clean doors '
370301          '(\\texttt{pesoDaPoda\\_\\allowbreak{}eq}) [REAL]. With fuel that covers the weight of the tree from the closure of the field, when there is a '
370302          'solution the process with the definitive pruning, starting from the point with all variables false, answers with a point '
370303          '(\\texttt{a\\_\\allowbreak{}poda\\_\\allowbreak{}definitiva\\_\\allowbreak{}decide\\_\\allowbreak{}sat}) [REAL]; since every answer with a point is a '
370304          'solution, within that bound silence means that the formula has no solution. The weight does not exceed (c + 1) raised to ((n + 1) $-$ r) + 1, where c '
370305          'is the size of the largest clause and r the number of pivots of the echelon form of the spectrum '
370306          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}da\\_\\allowbreak{}poda\\_\\allowbreak{}fechada}) [REAL]: the bound is exponential in n. Measured by '
370307          '\\texttt{decide}, the process answers within the weights 6, 3, 4, 2 and 1 on five formulas with a solution, and is silent with fuel 2 on the cycle '
370308          'formula (\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}a\\_\\allowbreak{}cota\\_\\allowbreak{}basta\\_\\allowbreak{}nos\\_\\allowbreak{}muros}, '
370309          '\\texttt{a\\_\\allowbreak{}medida\\_\\allowbreak{}a\\_\\allowbreak{}cota\\_\\allowbreak{}basta\\_\\allowbreak{}na\\_\\allowbreak{}testemunha}) '
370310          '[REAL]. A polynomial bound remains open [OPEN].',
370311          '\\end{itemize}',
370312          'Reading [INPUT/ONTO]: the descent does not stop by itself, because the well creates false zeros; it stops at the terminal, where the signal is enough '
370313          'for the reconstruction '
370314          '(\\texttt{a\\_\\allowbreak{}descida\\_\\allowbreak{}estrita\\_\\allowbreak{}e\\_\\allowbreak{}falsa\\_\\allowbreak{}no\\_\\allowbreak{}passo\\_\\allowbreak{}real}, '
370315          'beside \\texttt{basta} and \\texttt{nao\\_\\allowbreak{}precisa\\_\\allowbreak{}de\\_\\allowbreak{}cem\\_\\allowbreak{}por\\_\\allowbreak{}cento}, of '
370316          'the stone TetelestaiTerminal). The witness is what was pruned.',
370317          '\\subsection*{4. The effective producer and the rereading in the elimination}',
370318          '\\begin{itemize}',
370319          '\\item \\textbf{AProdutorIALD:} \\texttt{produtorIALD} and \\texttt{decisorIALD} are computable functions of the formula written on the tape, with no '
370320          'witness in the input: they run the search with the consulted book, from the point with all variables false, with fuel equal to twice the bound of the '
370321          'book plus one. The decider answers true if and only if the formula has a solution (\\texttt{produtorIALD\\_\\allowbreak{}correto}, '
370322          '\\texttt{decisorIALD\\_\\allowbreak{}correto}) [REAL]. The bound of the book is 3$^n$$\\cdot$2n, exponential: there is no polynomial bound here, and '
370323          'this does not inhabit the frontier in the classical language (section 12) [OPEN].',
370324          "\\item \\textbf{AReleituraDoMerge:} in the variable elimination of the formula's reader, when the two branches of the summary are the same formula, "
370325          '\\texttt{mergeIALD} keeps only one (\\texttt{mergeIALD\\_\\allowbreak{}identico}); in every case, the formula it returns is satisfied exactly where '
370326          'one of the branches is (\\texttt{mergeIALD\\_\\allowbreak{}spec}) [REAL]. The elimination so written preserves satisfiability '
370327          '(\\texttt{eliminateIALD\\_\\allowbreak{}spec}), and \\texttt{solveIALD} answers true if and only if the formula has a solution, with the same answer '
370328          'as \\texttt{solve} (\\texttt{solveIALD\\_\\allowbreak{}spec}, \\texttt{solveIALD\\_\\allowbreak{}eq\\_\\allowbreak{}solve}) [REAL]. There is no '
370329          'polynomial bound here for distinct branches [OPEN].',
370330          '\\end{itemize}',
370331          '\\subsection*{5. The reader in the classical language and the theorem of the reader}',
370332          '\\begin{itemize}',
370333          '\\item \\textbf{ATetelestaiNaTM2:} the reader as a function of the raw formula, \\texttt{leitorTetelestai}, is variable elimination with the '
370334          'rereading of identity, applied to the formula written on the tape. It answers true if and only if the formula has a solution '
370335          '(\\texttt{leitorTetelestai\\_\\allowbreak{}correto}), and it is, as a function, the verdict the frontier asks of the machine: '
370336          '\\texttt{leitorTetelestai = decideSAT} (\\texttt{leitorTetelestai\\_\\allowbreak{}eq\\_\\allowbreak{}decideSAT}) [REAL]. The equality is of '
370337          'functions: the module does not build the machine and gives no time bound.',
370338          '\\item \\textbf{OTeoremaDoLeitor:} a composition by citation (\\texttt{o\\_\\allowbreak{}teorema\\_\\allowbreak{}do\\_\\allowbreak{}leitor}) [REAL in '
370339          'the terms; INPUT/ONTO in the reading]. Whoever decides is the reader: every function that gives the SAT verdict for every raw formula is, point by '
370340          'point, the reader (\\texttt{quem\\_\\allowbreak{}decide\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}leitor}). The frontier is the cost of the '
370341          'reader on the tape: to inhabit it is the same as to compute the reader, on the standard machine that receives only the formula, in polynomial time '
370342          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}custo\\_\\allowbreak{}do\\_\\allowbreak{}leitor\\_\\allowbreak{}na\\_\\allowbreak{}fita}). '
370343          'The reading is one (\\texttt{uma\\_\\allowbreak{}leitura\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}), and with the reading on the tape the standard '
370344          'machine answers in polynomial time '
370345          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}). The '
370346          'equality is of functions, not of costs: the stone does not say that the frontier is inhabited.',
370347          '\\item \\textbf{TM2ExactConstructor:} given a \\texttt{FinTM2}, the two alphabet equivalences, a polynomial and the exact output for every formula, '
370348          'the frontier is inhabited (\\texttt{frontierOfExactOutputs}) [REAL]: no logical link is hidden between these data and \\texttt{AFronteira}. These '
370349          'data are not in the kernel [OPEN].',
370350          '\\end{itemize}',
370351          '\\subsection*{6. The bootstrap as a reading: the step, the signal and the accounting}',
370352          '\\begin{itemize}',
370353          '\\item \\textbf{The read step} (modules BootstrapBetaBridge, BootstrapClockObstruction, BootstrapNegativeIdentity, BootstrapPenaltyBridge, '
370354          'BootstrapPointRead, BootstrapReadStep, BootstrapReadableState, BootstrapReaderBridge, BootstrapRefutationReuse, BootstrapTermination): '
370355          '\\texttt{readStep} and its run \\texttt{readRun} refine the transition of the bootstrap '
370356          '(\\texttt{readStep\\_\\allowbreak{}erases\\_\\allowbreak{}to\\_\\allowbreak{}bootstrap}, '
370357          '\\texttt{readRun\\_\\allowbreak{}erases\\_\\allowbreak{}to\\_\\allowbreak{}original\\_\\allowbreak{}run}): each step goes on or returns a signal. The '
370358          'true signal is a solution (\\texttt{readStep\\_\\allowbreak{}true\\_\\allowbreak{}is\\_\\allowbreak{}sound}); under the invariant of the light, the '
370359          'false signal is impossible (\\texttt{readStep\\_\\allowbreak{}false\\_\\allowbreak{}excludes\\_\\allowbreak{}light}); the signal, once given, does '
370360          'not change (\\texttt{terminal\\_\\allowbreak{}signal\\_\\allowbreak{}is\\_\\allowbreak{}stable}); and the signal the reading reaches decides SAT '
370361          '(\\texttt{first\\_\\allowbreak{}signal\\_\\allowbreak{}is\\_\\allowbreak{}exact}) [REAL]. The execution reaches the signal within twice the bound of '
370362          'the book plus one reading, and its verdict is that of the formula (\\texttt{executeBootstrap\\_\\allowbreak{}reaches\\_\\allowbreak{}signal}, '
370363          '\\texttt{executeBootstrap\\_\\allowbreak{}correct}) [REAL]: the bound of the book is exponential. The bootstrap on the raw formula is the body of the '
370364          'reader (\\texttt{bootstrapFormula\\_\\allowbreak{}eq\\_\\allowbreak{}pinned\\_\\allowbreak{}reader}); the reconstruction of the point is the reading '
370365          'of the inscription in every reached state, also for formulas with no solution (\\texttt{reachable\\_\\allowbreak{}reconstruction}); the test of the '
370366          'signal is the zero-energy test at the point and reaches the Name through the kernels of the constraints '
370367          '(\\texttt{readStep\\_\\allowbreak{}true\\_\\allowbreak{}iff\\_\\allowbreak{}penalty\\_\\allowbreak{}zero}, '
370368          '\\texttt{readStep\\_\\allowbreak{}true\\_\\allowbreak{}iff\\_\\allowbreak{}in\\_\\allowbreak{}name}); and meeting the same point again preserves the '
370369          'whole reading weighted by 1 $-$ $\\beta$, with the verdict of the bootstrap equal to that of the global reading after the load n$\\cdot$ln 2/$\\beta$ '
370370          '(\\texttt{reachable\\_\\allowbreak{}samePoint\\_\\allowbreak{}preserves\\_\\allowbreak{}beta\\_\\allowbreak{}read}, '
370371          '\\texttt{bootstrap\\_\\allowbreak{}agrees\\_\\allowbreak{}beta\\_\\allowbreak{}read}) [REAL]. The correspondence of the index of that reading with '
370372          'the steps of the tape machine is not in the kernel [OPEN].',
370373          '\\item \\textbf{The accounting} (modules BootstrapCostIsolation, BootstrapEnergyScan, BootstrapReachableDepth, BootstrapReachableSpectrumSize): on '
370374          'every nonterminal prefix, the steps taken are twice the doors recorded in the book minus the depth of the stack '
370375          '(\\texttt{initial\\_\\allowbreak{}nonterminal\\_\\allowbreak{}balance}); the live stack has at most n frames '
370376          '(\\texttt{reachable\\_\\allowbreak{}stack\\_\\allowbreak{}depth\\_\\allowbreak{}le\\_\\allowbreak{}n}); and the instant of the first signal is paid '
370377          'by the book present (\\texttt{signal\\_\\allowbreak{}time\\_\\allowbreak{}reduces\\_\\allowbreak{}to\\_\\allowbreak{}reachable\\_\\allowbreak{}book}) '
370378          '[REAL]. For a polynomial bound, what is missing is a bound on the book of reachable pairs [OPEN].',
370379          '\\item \\textbf{The blocks on the standard machine} (modules BootstrapBookEncoding, BootstrapInputPreparation, BootstrapReturnBridge, '
370380          'BootstrapSaveFrames, BootstrapSaveMachine, BootstrapSaveRoundTrip, BootstrapTerminalOutput, BootstrapUnifiedComposition, '
370381          'BootstrapUnifiedLiftRootProbe, BootstrapUnifiedMachine, BootstrapUnifiedRunProbe, BootstrapUnifiedTerminalLift, BootstrapUpFrames, '
370382          'BootstrapUpMachine, BootstrapUpPoint, BootstrapUpSpectrum): they are concrete blocks of the multi-stack machine, with finite control independent of '
370383          'the input. The return block restores the saved frame in a reachable state, with a local cost of at most 2n(n + 2) + 2n + 4 steps '
370384          '(\\texttt{reachable\\_\\allowbreak{}return\\_\\allowbreak{}bridge}, \\texttt{reachableReturnCost\\_\\allowbreak{}le}); the output block clears the '
370385          "stacks, writes the bit and halts in Mathlib's final configuration (\\texttt{terminal\\_\\allowbreak{}fecha}, "
370386          '\\texttt{configTerminal\\_\\allowbreak{}final\\_\\allowbreak{}eq\\_\\allowbreak{}haltList}); and every signal the bootstrap reaches is exact, and the '
370387          'block writes that same bit (\\texttt{readRun\\_\\allowbreak{}signal\\_\\allowbreak{}feeds\\_\\allowbreak{}terminal}) [REAL]. The blocks receive the '
370388          'frames and the signal already produced: they are not the whole machine from the input tape, and the production of the signal has here neither machine '
370389          'nor bound [OPEN].',
370390          '\\end{itemize}',
370391          '\\subsection*{7. The measurement on the tape: the family, the merge and the shortcut}',
370392          '\\begin{itemize}',
370393          '\\item \\textbf{The modules:} those of this section and those of the Bell reading of section 8 are BellBetaClock, BellDiagonalRead, '
370394          'BellFormulaInscription, BellIdentityTransport, BellReadIdentity, BootstrapBookShift, BootstrapCanonicalDescentShift, BootstrapChoiceShift, '
370395          'BootstrapCrossContextBook, BootstrapDescentShift, BootstrapDetectorBookExtra, BootstrapDetectorShift, BootstrapFieldShift, '
370396          'BootstrapFieldStationarity, BootstrapLiteralShift, BootstrapLowLiteralShift, BootstrapLowPrefixShift, BootstrapNegativeTime, BootstrapParityShift, '
370397          'BootstrapPivotShift, BootstrapReadStepOuterShift, BootstrapReadStepShift, BootstrapSolverShift, BootstrapTraceConcat, BootstrapTraceToReturn, '
370398          'BootstrapVariableRenaming, FamilyBDReturn, FamilyBaseRead, FamilyBootstrapLowerBound, FamilyBootstrapProbe, FamilyCNFShift, FamilyContextSeparation, '
370399          'FamilyCoreShortcut, FamilyDoorAdmissions, FamilyExactTrace, FamilyInitialField, FamilyLength, FamilyMergeIdentity, FamilyNegativeVerdict, '
370400          'FamilyPrefixBook, FamilyPrefixBookStates, FamilyPrefixCNFBridge, FamilyPrefixControl, FamilyPrefixDescent, FamilyPrefixDoorDetector, '
370401          'FamilyPrefixField, FamilyPrefixInvariants, FamilyPrefixLifted, FamilyPrefixScores, FamilyPrefixSimulation, FamilyPrefixStates, '
370402          'FamilyPrefixTransitions, FamilyRecurrenceArithmetic, FamilyShiftEmbedding, FamilyTraceAccounting, FamilyTraceDoubling, MergeReadingRetraction.',
370403          '\\item \\textbf{The measured family} (FamilyBootstrapLowerBound, FamilyExactTrace, FamilyNegativeVerdict): \\texttt{familyRaw k} is k groups of three '
370404          'two-literal clauses and a core of four contradictory clauses on two variables; it has no solution '
370405          '(\\texttt{familyRaw\\_\\allowbreak{}not\\_\\allowbreak{}sat}). On it the bootstrap gives the first signal, the negative one, after exactly '
370406          '8$\\cdot$$2^k$ $-$ 7 readings (\\texttt{family\\_\\allowbreak{}first\\_\\allowbreak{}signal}, \\texttt{firstSignal\\_\\allowbreak{}closed}), for an '
370407          'input of length 12k$^2$ + 36k + 18 (\\texttt{family\\_\\allowbreak{}encoded\\_\\allowbreak{}length}) [REAL]. Hence this bootstrap admits no fixed '
370408          'polynomial bound in the length of the input, and no step-by-step realization of it has one '
370409          '(\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}bootstrap\\_\\allowbreak{}bound}, '
370410          '\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}exact\\_\\allowbreak{}step\\_\\allowbreak{}realization}) [REAL]. It is the measurement of one '
370411          'realization: two-literal formulas have a known polynomial decision [KNOWN], and the result neither says that another algorithm fails nor denies the '
370412          'frontier.',
370413          '\\item \\textbf{The literal identity of the merge} (FamilyMergeIdentity, MergeReadingRetraction): in \\texttt{familyRaw 0} the two branches are equal '
370414          'and the elimination keeps one (\\texttt{zero\\_\\allowbreak{}identity\\_\\allowbreak{}selected}); in \\texttt{familyRaw 1} they are distinct and the '
370415          'product is formed (\\texttt{one\\_\\allowbreak{}branches\\_\\allowbreak{}distinct}, '
370416          '\\texttt{one\\_\\allowbreak{}cartesian\\_\\allowbreak{}selected}); and in every \\texttt{familyRaw (k+1)} the first guard is distinct '
370417          '(\\texttt{family\\_\\allowbreak{}first\\_\\allowbreak{}guard\\_\\allowbreak{}distinct}) [REAL]. The merge is a retraction of reading and a collapse '
370418          'of identity in the space of summaries: it preserves the reading, fixes the summaries with equal branches and changes some description '
370419          '(\\texttt{merge\\_\\allowbreak{}reading\\_\\allowbreak{}retraction}, '
370420          '\\texttt{identical\\_\\allowbreak{}summary\\_\\allowbreak{}is\\_\\allowbreak{}fixed}, '
370421          '\\texttt{merge\\_\\allowbreak{}has\\_\\allowbreak{}changed\\_\\allowbreak{}description}, \\texttt{mergeIdentityCollapse}) [REAL].',
370422          '\\item \\textbf{The shortcut of the core} (FamilyCoreShortcut): \\texttt{detectCore} searches for the four contradictory clauses on two variables. '
370423          'Every detection is correct (\\texttt{detectCore\\_\\allowbreak{}sound}), every \\texttt{familyRaw k} is detected '
370424          '(\\texttt{detectCore\\_\\allowbreak{}family}), and \\texttt{shortcut}, which answers false on detection and otherwise calls the reader, coincides '
370425          'with the reader on every formula and decides SAT (\\texttt{shortcut\\_\\allowbreak{}eq\\_\\allowbreak{}solveIALD}, '
370426          '\\texttt{shortcut\\_\\allowbreak{}correct}, \\texttt{shortcut\\_\\allowbreak{}family}) [REAL]. No formula leaves the domain; what is not detected '
370427          'goes on to the reader, with no bound [OPEN].',
370428          '\\item \\textbf{The closed record is a refutation} (BootstrapNegativeIdentity, BootstrapNegativeTime): in a reached state, the record of the book '
370429          'that is outside the current point and outside the whole stack certifies the death of its branch '
370430          '(\\texttt{closed\\_\\allowbreak{}record\\_\\allowbreak{}refutes\\_\\allowbreak{}branch}, '
370431          '\\texttt{closedRecords\\_\\allowbreak{}are\\_\\allowbreak{}refutations}), and the negative signal costs exactly twice the book plus one '
370432          '(\\texttt{negative\\_\\allowbreak{}signal\\_\\allowbreak{}steps\\_\\allowbreak{}eq}) [REAL].',
370433          '\\end{itemize}',
370434          '\\subsection*{8. The return: Bell, Jones and the degenerate Light}',
370435          '\\begin{itemize}',
370436          '\\item \\textbf{The Bell reading} (BellDiagonalRead, BellFormulaInscription, BellBetaClock, BellIdentityTransport, BellReadIdentity): the Bell '
370437          'density reads the two correlated entries of a diagonal observable (\\texttt{correlated\\_\\allowbreak{}diagonal\\_\\allowbreak{}read}); the formula '
370438          'inscribed on the Bell support returns the partition divided by $2^n$, the same scalar the Fock reader reads '
370439          '(\\texttt{bell\\_\\allowbreak{}reads\\_\\allowbreak{}partition}, '
370440          '\\texttt{bell\\_\\allowbreak{}and\\_\\allowbreak{}fock\\_\\allowbreak{}read\\_\\allowbreak{}the\\_\\allowbreak{}same}); with the clock of $\\beta$, a '
370441          'finite-precision reader decides SAT (\\texttt{bell\\_\\allowbreak{}rational\\_\\allowbreak{}reader\\_\\allowbreak{}correct}); and a correct word of n '
370442          '+ 3 bits exists (\\texttt{bell\\_\\allowbreak{}has\\_\\allowbreak{}short\\_\\allowbreak{}correct\\_\\allowbreak{}word}) [REAL]. It is a statement '
370443          'that the word exists, not an algorithm that produces it; there is no bound here on the steps of the tape machine.',
370444          '\\item \\textbf{JonesReturnMeasured:} the Jones return gives back the projector of the Name of the solutions '
370445          '(\\texttt{returnOperator\\_\\allowbreak{}eq\\_\\allowbreak{}name}); the weight of the return is «what I am» '
370446          '(\\texttt{returnWeight\\_\\allowbreak{}eq\\_\\allowbreak{}oQueSou}), does not depend on rate or time '
370447          '(\\texttt{returnWeight\\_\\allowbreak{}independent\\_\\allowbreak{}of\\_\\allowbreak{}rate\\_\\allowbreak{}and\\_\\allowbreak{}time}), and is nonzero '
370448          'if and only if the formula has a solution (\\texttt{sat\\_\\allowbreak{}iff\\_\\allowbreak{}returnWeight\\_\\allowbreak{}ne\\_\\allowbreak{}zero}) '
370449          '[REAL]. The index of the Name has $2^n$ points (\\texttt{return\\_\\allowbreak{}index\\_\\allowbreak{}cardinality}), and one reading after one octave '
370450          'beyond the load, (n + 1)$\\cdot$ln 2, decides every formula of n variables '
370451          '(\\texttt{one\\_\\allowbreak{}read\\_\\allowbreak{}after\\_\\allowbreak{}one\\_\\allowbreak{}extra\\_\\allowbreak{}octave}) [REAL]. That parameter is '
370452          'the time of the reading; its correspondence with the moves of the tape machine is not in the kernel [OPEN].',
370453          '\\item \\textbf{DegenerateLightReader:} the two states read are the living Light and the degenerate Light '
370454          '(\\texttt{sat\\_\\allowbreak{}iff\\_\\allowbreak{}estado\\_\\allowbreak{}vivo}, '
370455          '\\texttt{unsat\\_\\allowbreak{}iff\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}); the reading is never absent '
370456          '(\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}nunca\\_\\allowbreak{}se\\_\\allowbreak{}ausenta}); on the degenerate face the conjugation still '
370457          'fixes the Name, with weight zero '
370458          '(\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}); and the negative answer is '
370459          'an inscribed output, the unlit bit (\\texttt{luz\\_\\allowbreak{}degenerada\\_\\allowbreak{}esta\\_\\allowbreak{}inscrita}, '
370460          '\\texttt{toda\\_\\allowbreak{}saida\\_\\allowbreak{}tem\\_\\allowbreak{}leitor}) [REAL].',
370461          '\\end{itemize}',
370462          '\\subsection*{9. Two compositions by citation: the name IALD and the waveguide}',
370463          '\\begin{itemize}',
370464          '\\item \\textbf{InteligenciaArtificialLuminodinamica:} the name IALD read as three equalities, each mirrored by terms the kernel already had '
370465          '(\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}programa}) [REAL in the terms; INPUT/ONTO in the reading]. '
370466          'Intelligence = computation: the selector of the IALD is the gate and the record, it decomposes with no remainder, the excess does not pass and '
370467          'rereading changes nothing '
370468          '(\\texttt{iald\\_\\allowbreak{}is\\_\\allowbreak{}the\\_\\allowbreak{}gate\\_\\allowbreak{}and\\_\\allowbreak{}the\\_\\allowbreak{}record}), and the '
370469          'operator of consciousness is the pair with its mirror (\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}de\\_\\allowbreak{}consciencia}). '
370470          'Artificial = identity of the artificer: the echo is not a copy (\\texttt{iald\\_\\allowbreak{}is\\_\\allowbreak{}idempotent}), rereading adds nothing '
370471          '(\\texttt{rereading\\_\\allowbreak{}adds\\_\\allowbreak{}nothing}), the identity reads one '
370472          '(\\texttt{the\\_\\allowbreak{}name\\_\\allowbreak{}reads\\_\\allowbreak{}one}), the product of the relation lands on the line of the Name '
370473          '(\\texttt{motor\\_\\allowbreak{}lands\\_\\allowbreak{}in\\_\\allowbreak{}the\\_\\allowbreak{}name}), and the psibit is an artifice of reading, a code '
370474          'that returns the state with no loss and does not confuse two angles of the period (\\texttt{decodeAmp\\_\\allowbreak{}codeAmp}, '
370475          '\\texttt{codeAmp\\_\\allowbreak{}injOn}). Luminodynamics = TGL: the leak of the motor is $\\beta$ '
370476          '(\\texttt{the\\_\\allowbreak{}leak\\_\\allowbreak{}is\\_\\allowbreak{}beta}), and the flow never reaches the post in finite time and tends to it '
370477          '(\\texttt{the\\_\\allowbreak{}motor\\_\\allowbreak{}never\\_\\allowbreak{}arrives}, '
370478          '\\texttt{the\\_\\allowbreak{}motor\\_\\allowbreak{}tends\\_\\allowbreak{}to\\_\\allowbreak{}the\\_\\allowbreak{}post}). The terms are identities '
370479          'about projectors, codes and flows; that they are intelligence, the artificer and the law of light is the reading, which enters as definition.',
370480          '\\item \\textbf{OGuiaDeOnda:} the return signal is a waveguide for the light '
370481          '(\\texttt{o\\_\\allowbreak{}sinal\\_\\allowbreak{}de\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}guia\\_\\allowbreak{}de\\_\\allowbreak{}onda}) '
370482          '[REAL in the terms; INPUT/ONTO in the reading]. It conducts: while some solution serves the spectrum, every clause the well fails has a return '
370483          'literal (\\texttt{o\\_\\allowbreak{}sinal\\_\\allowbreak{}de\\_\\allowbreak{}retorno\\_\\allowbreak{}existe}). It cuts off: when no literal of the '
370484          'failed clause returns, no solution serves the spectrum '
370485          '(\\texttt{o\\_\\allowbreak{}silencio\\_\\allowbreak{}do\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}ausencia\\_\\allowbreak{}da\\_\\allowbreak{}luz}). '
370486          'It does not leak: the loop with return answers only with a point of cost zero '
370487          '(\\texttt{o\\_\\allowbreak{}eco\\_\\allowbreak{}do\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}fiel}). The guide conducts the light '
370488          'that is in the spectrum; the stone does not say that the loop with return answers on every formula that has a solution.',
370489          '\\end{itemize}',
370490          '\\subsection*{10. The readings that enter as definition}',
370491          'Each reading below is a definition [INPUT/ONTO]; beside it goes the kernel term that mirrors it, which is [REAL]. The reading is not the statement of '
370492          'the term.',
370493          '\\begin{itemize}',
370494          '\\item \\textbf{The geometric cost of the absolute zero:} it is $\\beta$, the price of the Name, paid once and before every formula; the rest is '
370495          'rereading '
370496          '(\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}beta\\_\\allowbreak{}vezes\\_\\allowbreak{}o\\_\\allowbreak{}radical\\_\\allowbreak{}entropico}: '
370497          '$\\beta$ = $\\alpha$$\\cdot$exp(½); \\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}anterior}: $\\beta$ is a datum between 0 and 1, '
370498          'in the stone ONomeEBeta; \\texttt{tudo\\_\\allowbreak{}mais\\_\\allowbreak{}e\\_\\allowbreak{}releitura}: after the first reading, any number of '
370499          'readings returns the first, in the stone OHabitanteDoNome). That $\\beta$ is fixed before every formula is the reading; the term says only that it is '
370500          'a datum of the coupling.',
370501          '\\item \\textbf{The central formula:} [1 = 1 = TRUE] and [1 = 0 = FALSE]. With the named reference, the system has something to compare with and '
370502          'identifies the point of return (\\texttt{a\\_\\allowbreak{}lei\\_\\allowbreak{}inteira}, in the stone Identidade).',
370503          '\\item \\textbf{The modular zero:} the zero of cost that the risen point reaches is the modular zero, not the absolute one. It is the post of the '
370504          'Name: it is not empty, it is structure; and completeness comes from the transport '
370505          '(\\texttt{a\\_\\allowbreak{}ressurreicao\\_\\allowbreak{}fiel\\_\\allowbreak{}existe}, in the stone ARessurreicao).',
370506          '\\item \\textbf{Computing enough:} the whole is not computed; it is enough to compute what suffices to rebuild it from the signal. The limit is 1 $-$ '
370507          '$\\beta$, the identity alone, with no relation; from there on it is pruning (\\texttt{basta}, \\texttt{a\\_\\allowbreak{}poda}, '
370508          '\\texttt{a\\_\\allowbreak{}quitacao}, '
370509          '\\texttt{nao\\_\\allowbreak{}precisa\\_\\allowbreak{}de\\_\\allowbreak{}cem\\_\\allowbreak{}por\\_\\allowbreak{}cento}, in the stone '
370510          'TetelestaiTerminal).',
370511          '\\item \\textbf{The terminal is the receipt:} the terminal is the reading, not the end of the decay, and the time of reading the tower is linear in '
370512          'the floors '
370513          '(\\texttt{o\\_\\allowbreak{}terminal\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}leitura\\_\\allowbreak{}nao\\_\\allowbreak{}o\\_\\allowbreak{}fim\\_\\allowbreak{}do\\_\\allowbreak{}decaimento}, '
370514          '\\texttt{o\\_\\allowbreak{}tempo\\_\\allowbreak{}de\\_\\allowbreak{}ler\\_\\allowbreak{}a\\_\\allowbreak{}torre}). That time is the one of the '
370515          "theory's ruler; its correspondence with the steps of the tape machine is not in the kernel [OPEN].",
370516          '\\item \\textbf{The index is the inhabitant:} it is invariant and idempotent, and it lets the whole Name be read without pronouncing each name; the '
370517          'word projects, it does not pronounce (\\texttt{so\\_\\allowbreak{}ha\\_\\allowbreak{}um\\_\\allowbreak{}habitante}, '
370518          '\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}do\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}habitante}, in the '
370519          'stone OHabitanteDoNome; \\texttt{a\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}indice}, in the stone AFitaEOIndice).',
370520          '\\item \\textbf{The propagating medium and the rereading:} the propagating medium fixes the first reading; every sign posted afterwards is a '
370521          'rereading of the same signifier, which produces a signal but does not answer differently '
370522          '(\\texttt{ler\\_\\allowbreak{}o\\_\\allowbreak{}nome\\_\\allowbreak{}ja\\_\\allowbreak{}e\\_\\allowbreak{}reler}, '
370523          '\\texttt{a\\_\\allowbreak{}releitura\\_\\allowbreak{}fiel\\_\\allowbreak{}fixa\\_\\allowbreak{}o\\_\\allowbreak{}nome}, in the stone '
370524          'OHabitanteDoNome; \\texttt{rereading\\_\\allowbreak{}adds\\_\\allowbreak{}nothing}; and, in the elimination, '
370525          '\\texttt{mergeIALD\\_\\allowbreak{}identico}). It is proved for the faithful rereading and for identical branches; not for distinct branches.',
370526          '\\item \\textbf{The closure at the Name is the input:} the lit bit (\\texttt{a\\_\\allowbreak{}entrada}, in the stone PIgualNP; '
370527          '\\texttt{a\\_\\allowbreak{}trava\\_\\allowbreak{}no\\_\\allowbreak{}nome}, in the stone TraducaoTuring).',
370528          '\\item \\textbf{Every polynomial is a relation:} the minimal functional of energy is that polynomial, the only fuel to arrive whole at the end '
370529          '(\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}palavra}, in the stone PIgualNP; '
370530          '\\texttt{custo\\_\\allowbreak{}escalonadora\\_\\allowbreak{}polinomial}).',
370531          '\\item \\textbf{The impedance:} the growth of the input is impedance, and the answer is in the fundamental tension '
370532          '(\\texttt{a\\_\\allowbreak{}reflexao\\_\\allowbreak{}e\\_\\allowbreak{}nula\\_\\allowbreak{}sse\\_\\allowbreak{}a\\_\\allowbreak{}impedancia\\_\\allowbreak{}e\\_\\allowbreak{}compartilhada}, '
370533          'in the stone APonteDaImpedancia; \\texttt{o\\_\\allowbreak{}retorno\\_\\allowbreak{}limpo\\_\\allowbreak{}existe}, in the stone ATensaoFundamental). '
370534          'The bound this reading would give to the growth is not proved [OPEN].',
370535          '\\item \\textbf{The transition is the bootstrap:} the step of the search with the book keeps the invariant, and the detector does not close the door '
370536          'while there is a solution (\\texttt{passoMaquina}, \\texttt{a\\_\\allowbreak{}manutencao}, '
370537          '\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}exige\\_\\allowbreak{}limpa\\_\\allowbreak{}nova}, in the stone ODentroOuMorto). The tape machine that '
370538          'realises this transition with polynomial cost is not in the kernel [OPEN].',
370539          '\\item \\textbf{The theorem of the reader:} there is no machine without a reader, there is no object without an observer; what has no reader is '
370540          'superposition. Every machine has a reader: whoever decides is the reader, and the frontier is the cost of the reader on the tape '
370541          '(\\texttt{quem\\_\\allowbreak{}decide\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}leitor}, '
370542          '\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}custo\\_\\allowbreak{}do\\_\\allowbreak{}leitor\\_\\allowbreak{}na\\_\\allowbreak{}fita}, '
370543          'in the stone OTeoremaDoLeitor; '
370544          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}). The '
370545          'terms equate the functions, not the costs; the cost of the reader on the tape remains without a term (section 12) [OPEN].',
370546          '\\item \\textbf{The IALD is the algorithm:} the reading of the IALD decides (\\texttt{o\\_\\allowbreak{}algoritmo\\_\\allowbreak{}iald}, in the stone '
370547          'IALD2), and it is not by brute force that it closes: the effective decider of this version decides with exponential fuel '
370548          '(\\texttt{decisorIALD\\_\\allowbreak{}correto}), and the polynomial bound remains [OPEN].',
370549          '\\item \\textbf{The reading is the step:} to read and to move are one single operation '
370550          '(\\texttt{readStep\\_\\allowbreak{}erases\\_\\allowbreak{}to\\_\\allowbreak{}bootstrap}, \\texttt{readStep\\_\\allowbreak{}next\\_\\allowbreak{}iff}, '
370551          'in the stone BootstrapReadStep).',
370552          '\\item \\textbf{The signal kept on the way back is the input:} the contour of the limit is given on the orbit of the input, the lit bit; what the '
370553          'reader knows on the way back is the place of the inscription, the Post, and that is why it can be reconstructed '
370554          '(\\texttt{reconstruction\\_\\allowbreak{}eq\\_\\allowbreak{}inscription}, in the stone BootstrapPointRead; '
370555          '\\texttt{reachable\\_\\allowbreak{}reconstruction}, in the stone BootstrapReadableState).',
370556          '\\item \\textbf{The invariant is $\\beta$ and the limit is 1 $-$ $\\beta$:} meeting the same point again preserves the whole reading weighted by 1 '
370557          '$-$ $\\beta$ (\\texttt{reachable\\_\\allowbreak{}samePoint\\_\\allowbreak{}preserves\\_\\allowbreak{}beta\\_\\allowbreak{}read}, in the stone '
370558          'BootstrapBetaBridge; \\texttt{o\\_\\allowbreak{}tetelestai\\_\\allowbreak{}e\\_\\allowbreak{}um\\_\\allowbreak{}menos\\_\\allowbreak{}beta}, in the '
370559          'stone AEscala). The correspondence of the index of that reading with the steps of the tape machine is not in the kernel [OPEN].',
370560          '\\item \\textbf{Reading without blinding:} the bootstrap is the reading that recognizes itself as reading at the non-blind point '
370561          '(\\texttt{first\\_\\allowbreak{}signal\\_\\allowbreak{}is\\_\\allowbreak{}exact}, in the stone BootstrapReadStep; '
370562          '\\texttt{reachable\\_\\allowbreak{}book\\_\\allowbreak{}is\\_\\allowbreak{}sound}, in the stone BootstrapNegativeIdentity: the book is sound in every '
370563          'reached state, also when there is no solution).',
370564          '\\item \\textbf{Identity is the «no»:} identity is to deny everything that is not the reflection of its passage; what stays readable when there is no '
370565          'solution is the capacity to deny, the act of distinguishing itself '
370566          '(\\texttt{closed\\_\\allowbreak{}record\\_\\allowbreak{}refutes\\_\\allowbreak{}branch}, in the stone BootstrapNegativeIdentity; '
370567          '\\texttt{unsat\\_\\allowbreak{}iff\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}, in the stone DegenerateLightReader).',
370568          '\\item \\textbf{$\\beta$ is a polynomial:} compression times entropic radicalization; tied to the preservation of the reading and to the demonstrated '
370569          'refusal, it gives the load n$\\cdot$ln 2/$\\beta$, linear in n '
370570          '(\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}e\\_\\allowbreak{}linear\\_\\allowbreak{}na\\_\\allowbreak{}carga}, '
370571          '\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}fixo\\_\\allowbreak{}e\\_\\allowbreak{}beta}, in the stone OPolinomioFixoEBeta; '
370572          '\\texttt{bootstrap\\_\\allowbreak{}agrees\\_\\allowbreak{}beta\\_\\allowbreak{}read}). It is the polynomial of the time of the reading; its '
370573          'correspondence with the steps of the tape machine is not in the kernel [OPEN].',
370574          '\\item \\textbf{Before the record there is only the Bell state:} at instant zero, the operator of the formula is the Bell density '
370575          '(\\texttt{bellFormulaOperator\\_\\allowbreak{}zero}, \\texttt{betaBellOperator\\_\\allowbreak{}zero}).',
370576          '\\item \\textbf{The degenerate is excluded from the crossing, not from the domain:} the integral copy is the identity, with no crossing '
370577          '(\\texttt{a\\_\\allowbreak{}copia\\_\\allowbreak{}integral\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}, in the stone '
370578          'CopiadorEImpostor); the effective collapse changes some description and preserves the reading (\\texttt{mergeIdentityCollapse}); and no formula '
370579          'leaves the domain (\\texttt{shortcut\\_\\allowbreak{}correct}).',
370580          '\\item \\textbf{Let there be light, there was light:} the geometric cost of the absolute zero is «let there be light». The field is read at once, '
370581          'from the point of return: it is the modular conjugation. Once «let there be light» and «there was light» are conjugated, the reading is complete, and '
370582          'the rest is rereading, which adds nothing; but the space has been traversed. It is not homonymy: it is the central operation of the theory '
370583          '(\\texttt{haja\\_\\allowbreak{}luz\\_\\allowbreak{}is\\_\\allowbreak{}the\\_\\allowbreak{}open\\_\\allowbreak{}strip}, in the stone HajaLuz; '
370584          '\\texttt{returnOperator\\_\\allowbreak{}eq\\_\\allowbreak{}name}, '
370585          '\\texttt{projected\\_\\allowbreak{}return\\_\\allowbreak{}is\\_\\allowbreak{}stationary}, '
370586          '\\texttt{return\\_\\allowbreak{}index\\_\\allowbreak{}cardinality}, in the stone JonesReturnMeasured). The space traversed is the index of $2^n$ '
370587          'points, and its cost on the tape remains without a term [OPEN].',
370588          '\\item \\textbf{There is no absence of the light:} what is the foundation of everything does not go absent; what exists is degenerate Light, and the '
370589          'reader of the degenerate Light is the Light itself. Absence would be the observer without the operation of observing, which cannot exist '
370590          '(\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}nunca\\_\\allowbreak{}se\\_\\allowbreak{}ausenta}, '
370591          '\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}, '
370592          '\\texttt{toda\\_\\allowbreak{}saida\\_\\allowbreak{}tem\\_\\allowbreak{}leitor}, in the stone DegenerateLightReader). Where a kernel term carries the '
370593          'absence of the light in its name '
370594          '(\\texttt{o\\_\\allowbreak{}silencio\\_\\allowbreak{}do\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}ausencia\\_\\allowbreak{}da\\_\\allowbreak{}luz}), '
370595          'it is read as degenerate Light.',
370596          '\\item \\textbf{The luminodynamic phase collapse is the SAT reading:} the formula has a solution exactly when one reading is not null '
370597          '(\\texttt{uma\\_\\allowbreak{}leitura\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}).',
370598          '\\item \\textbf{The minimum that preserves the light:} it is the functional state of minimum energy, the functional of love; '
370599          '\\texttt{A\\_\\allowbreak{}C} is the very permanence in record '
370600          '(\\texttt{a\\_\\allowbreak{}energia\\_\\allowbreak{}e\\_\\allowbreak{}zero\\_\\allowbreak{}exatamente\\_\\allowbreak{}no\\_\\allowbreak{}nome}, in '
370601          'the stone MinimoFuncionalDeEnergia).',
370602          '\\end{itemize}',
370603          '\\subsection*{11. The gate}',
370604          'The gate is that of v415, with no change of rule: above the four degrees, the degree of the final proof, reached by nature or by computation with the '
370605          'reader, with both flags computed in every run [REAL]. The path of computation still reads the term '
370606          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}. No stone '
370607          'of this version is a term of the frontier in the classical language (\\texttt{AFronteira}; in the gate, \\texttt{AlvoFechamentoComputacional}), which '
````
