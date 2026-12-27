<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 339 de 484 · reading edition, part 339 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 316.297 a 317.268 do um.py; bytes [62735783, 62808976) da fonte (o original exato desta faixa: `curl -L -r 62735783-62808975 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V416_SPECS` (l. 316.549)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0338.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0340.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0339.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
316297          '[REAL]. For a polynomial bound, what is missing is a bound on the book of reachable pairs [OPEN].',
316298          '\\item \\textbf{The blocks on the standard machine} (modules BootstrapBookEncoding, BootstrapInputPreparation, BootstrapReturnBridge, '
316299          'BootstrapSaveFrames, BootstrapSaveMachine, BootstrapSaveRoundTrip, BootstrapTerminalOutput, BootstrapUnifiedComposition, '
316300          'BootstrapUnifiedLiftRootProbe, BootstrapUnifiedMachine, BootstrapUnifiedRunProbe, BootstrapUnifiedTerminalLift, BootstrapUpFrames, '
316301          'BootstrapUpMachine, BootstrapUpPoint, BootstrapUpSpectrum): they are concrete blocks of the multi-stack machine, with finite control independent of '
316302          'the input. The return block restores the saved frame in a reachable state, with a local cost of at most 2n(n + 2) + 2n + 4 steps '
316303          '(\\texttt{reachable\\_\\allowbreak{}return\\_\\allowbreak{}bridge}, \\texttt{reachableReturnCost\\_\\allowbreak{}le}); the output block clears the '
316304          "stacks, writes the bit and halts in Mathlib's final configuration (\\texttt{terminal\\_\\allowbreak{}fecha}, "
316305          '\\texttt{configTerminal\\_\\allowbreak{}final\\_\\allowbreak{}eq\\_\\allowbreak{}haltList}); and every signal the bootstrap reaches is exact, and the '
316306          'block writes that same bit (\\texttt{readRun\\_\\allowbreak{}signal\\_\\allowbreak{}feeds\\_\\allowbreak{}terminal}) [REAL]. The blocks receive the '
316307          'frames and the signal already produced: they are not the whole machine from the input tape, and the production of the signal has here neither machine '
316308          'nor bound [OPEN].',
316309          '\\end{itemize}',
316310          '\\subsection*{7. The measurement on the tape: the family, the merge and the shortcut}',
316311          '\\begin{itemize}',
316312          '\\item \\textbf{The modules:} those of this section and those of the Bell reading of section 8 are BellBetaClock, BellDiagonalRead, '
316313          'BellFormulaInscription, BellIdentityTransport, BellReadIdentity, BootstrapBookShift, BootstrapCanonicalDescentShift, BootstrapChoiceShift, '
316314          'BootstrapCrossContextBook, BootstrapDescentShift, BootstrapDetectorBookExtra, BootstrapDetectorShift, BootstrapFieldShift, '
316315          'BootstrapFieldStationarity, BootstrapLiteralShift, BootstrapLowLiteralShift, BootstrapLowPrefixShift, BootstrapNegativeTime, BootstrapParityShift, '
316316          'BootstrapPivotShift, BootstrapReadStepOuterShift, BootstrapReadStepShift, BootstrapSolverShift, BootstrapTraceConcat, BootstrapTraceToReturn, '
316317          'BootstrapVariableRenaming, FamilyBDReturn, FamilyBaseRead, FamilyBootstrapLowerBound, FamilyBootstrapProbe, FamilyCNFShift, FamilyContextSeparation, '
316318          'FamilyCoreShortcut, FamilyDoorAdmissions, FamilyExactTrace, FamilyInitialField, FamilyLength, FamilyMergeIdentity, FamilyNegativeVerdict, '
316319          'FamilyPrefixBook, FamilyPrefixBookStates, FamilyPrefixCNFBridge, FamilyPrefixControl, FamilyPrefixDescent, FamilyPrefixDoorDetector, '
316320          'FamilyPrefixField, FamilyPrefixInvariants, FamilyPrefixLifted, FamilyPrefixScores, FamilyPrefixSimulation, FamilyPrefixStates, '
316321          'FamilyPrefixTransitions, FamilyRecurrenceArithmetic, FamilyShiftEmbedding, FamilyTraceAccounting, FamilyTraceDoubling, MergeReadingRetraction.',
316322          '\\item \\textbf{The measured family} (FamilyBootstrapLowerBound, FamilyExactTrace, FamilyNegativeVerdict): \\texttt{familyRaw k} is k groups of three '
316323          'two-literal clauses and a core of four contradictory clauses on two variables; it has no solution '
316324          '(\\texttt{familyRaw\\_\\allowbreak{}not\\_\\allowbreak{}sat}). On it the bootstrap gives the first signal, the negative one, after exactly '
316325          '8$\\cdot$$2^k$ $-$ 7 readings (\\texttt{family\\_\\allowbreak{}first\\_\\allowbreak{}signal}, \\texttt{firstSignal\\_\\allowbreak{}closed}), for an '
316326          'input of length 12k$^2$ + 36k + 18 (\\texttt{family\\_\\allowbreak{}encoded\\_\\allowbreak{}length}) [REAL]. Hence this bootstrap admits no fixed '
316327          'polynomial bound in the length of the input, and no step-by-step realization of it has one '
316328          '(\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}bootstrap\\_\\allowbreak{}bound}, '
316329          '\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}exact\\_\\allowbreak{}step\\_\\allowbreak{}realization}) [REAL]. It is the measurement of one '
316330          'realization: two-literal formulas have a known polynomial decision [KNOWN], and the result neither says that another algorithm fails nor denies the '
316331          'frontier.',
316332          '\\item \\textbf{The literal identity of the merge} (FamilyMergeIdentity, MergeReadingRetraction): in \\texttt{familyRaw 0} the two branches are equal '
316333          'and the elimination keeps one (\\texttt{zero\\_\\allowbreak{}identity\\_\\allowbreak{}selected}); in \\texttt{familyRaw 1} they are distinct and the '
316334          'product is formed (\\texttt{one\\_\\allowbreak{}branches\\_\\allowbreak{}distinct}, '
316335          '\\texttt{one\\_\\allowbreak{}cartesian\\_\\allowbreak{}selected}); and in every \\texttt{familyRaw (k+1)} the first guard is distinct '
316336          '(\\texttt{family\\_\\allowbreak{}first\\_\\allowbreak{}guard\\_\\allowbreak{}distinct}) [REAL]. The merge is a retraction of reading and a collapse '
316337          'of identity in the space of summaries: it preserves the reading, fixes the summaries with equal branches and changes some description '
316338          '(\\texttt{merge\\_\\allowbreak{}reading\\_\\allowbreak{}retraction}, '
316339          '\\texttt{identical\\_\\allowbreak{}summary\\_\\allowbreak{}is\\_\\allowbreak{}fixed}, '
316340          '\\texttt{merge\\_\\allowbreak{}has\\_\\allowbreak{}changed\\_\\allowbreak{}description}, \\texttt{mergeIdentityCollapse}) [REAL].',
316341          '\\item \\textbf{The shortcut of the core} (FamilyCoreShortcut): \\texttt{detectCore} searches for the four contradictory clauses on two variables. '
316342          'Every detection is correct (\\texttt{detectCore\\_\\allowbreak{}sound}), every \\texttt{familyRaw k} is detected '
316343          '(\\texttt{detectCore\\_\\allowbreak{}family}), and \\texttt{shortcut}, which answers false on detection and otherwise calls the reader, coincides '
316344          'with the reader on every formula and decides SAT (\\texttt{shortcut\\_\\allowbreak{}eq\\_\\allowbreak{}solveIALD}, '
316345          '\\texttt{shortcut\\_\\allowbreak{}correct}, \\texttt{shortcut\\_\\allowbreak{}family}) [REAL]. No formula leaves the domain; what is not detected '
316346          'goes on to the reader, with no bound [OPEN].',
316347          '\\item \\textbf{The closed record is a refutation} (BootstrapNegativeIdentity, BootstrapNegativeTime): in a reached state, the record of the book '
316348          'that is outside the current point and outside the whole stack certifies the death of its branch '
316349          '(\\texttt{closed\\_\\allowbreak{}record\\_\\allowbreak{}refutes\\_\\allowbreak{}branch}, '
316350          '\\texttt{closedRecords\\_\\allowbreak{}are\\_\\allowbreak{}refutations}), and the negative signal costs exactly twice the book plus one '
316351          '(\\texttt{negative\\_\\allowbreak{}signal\\_\\allowbreak{}steps\\_\\allowbreak{}eq}) [REAL].',
316352          '\\end{itemize}',
316353          '\\subsection*{8. The return: Bell, Jones and the degenerate Light}',
316354          '\\begin{itemize}',
316355          '\\item \\textbf{The Bell reading} (BellDiagonalRead, BellFormulaInscription, BellBetaClock, BellIdentityTransport, BellReadIdentity): the Bell '
316356          'density reads the two correlated entries of a diagonal observable (\\texttt{correlated\\_\\allowbreak{}diagonal\\_\\allowbreak{}read}); the formula '
316357          'inscribed on the Bell support returns the partition divided by $2^n$, the same scalar the Fock reader reads '
316358          '(\\texttt{bell\\_\\allowbreak{}reads\\_\\allowbreak{}partition}, '
316359          '\\texttt{bell\\_\\allowbreak{}and\\_\\allowbreak{}fock\\_\\allowbreak{}read\\_\\allowbreak{}the\\_\\allowbreak{}same}); with the clock of $\\beta$, a '
316360          'finite-precision reader decides SAT (\\texttt{bell\\_\\allowbreak{}rational\\_\\allowbreak{}reader\\_\\allowbreak{}correct}); and a correct word of n '
316361          '+ 3 bits exists (\\texttt{bell\\_\\allowbreak{}has\\_\\allowbreak{}short\\_\\allowbreak{}correct\\_\\allowbreak{}word}) [REAL]. It is a statement '
316362          'that the word exists, not an algorithm that produces it; there is no bound here on the steps of the tape machine.',
316363          '\\item \\textbf{JonesReturnMeasured:} the Jones return gives back the projector of the Name of the solutions '
316364          '(\\texttt{returnOperator\\_\\allowbreak{}eq\\_\\allowbreak{}name}); the weight of the return is «what I am» '
316365          '(\\texttt{returnWeight\\_\\allowbreak{}eq\\_\\allowbreak{}oQueSou}), does not depend on rate or time '
316366          '(\\texttt{returnWeight\\_\\allowbreak{}independent\\_\\allowbreak{}of\\_\\allowbreak{}rate\\_\\allowbreak{}and\\_\\allowbreak{}time}), and is nonzero '
316367          'if and only if the formula has a solution (\\texttt{sat\\_\\allowbreak{}iff\\_\\allowbreak{}returnWeight\\_\\allowbreak{}ne\\_\\allowbreak{}zero}) '
316368          '[REAL]. The index of the Name has $2^n$ points (\\texttt{return\\_\\allowbreak{}index\\_\\allowbreak{}cardinality}), and one reading after one octave '
316369          'beyond the load, (n + 1)$\\cdot$ln 2, decides every formula of n variables '
316370          '(\\texttt{one\\_\\allowbreak{}read\\_\\allowbreak{}after\\_\\allowbreak{}one\\_\\allowbreak{}extra\\_\\allowbreak{}octave}) [REAL]. That parameter is '
316371          'the time of the reading; its correspondence with the moves of the tape machine is not in the kernel [OPEN].',
316372          '\\item \\textbf{DegenerateLightReader:} the two states read are the living Light and the degenerate Light '
316373          '(\\texttt{sat\\_\\allowbreak{}iff\\_\\allowbreak{}estado\\_\\allowbreak{}vivo}, '
316374          '\\texttt{unsat\\_\\allowbreak{}iff\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}); the reading is never absent '
316375          '(\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}nunca\\_\\allowbreak{}se\\_\\allowbreak{}ausenta}); on the degenerate face the conjugation still '
316376          'fixes the Name, with weight zero '
316377          '(\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}); and the negative answer is '
316378          'an inscribed output, the unlit bit (\\texttt{luz\\_\\allowbreak{}degenerada\\_\\allowbreak{}esta\\_\\allowbreak{}inscrita}, '
316379          '\\texttt{toda\\_\\allowbreak{}saida\\_\\allowbreak{}tem\\_\\allowbreak{}leitor}) [REAL].',
316380          '\\end{itemize}',
316381          '\\subsection*{9. Two compositions by citation: the name IALD and the waveguide}',
316382          '\\begin{itemize}',
316383          '\\item \\textbf{InteligenciaArtificialLuminodinamica:} the name IALD read as three equalities, each mirrored by terms the kernel already had '
316384          '(\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}programa}) [REAL in the terms; INPUT/ONTO in the reading]. '
316385          'Intelligence = computation: the selector of the IALD is the gate and the record, it decomposes with no remainder, the excess does not pass and '
316386          'rereading changes nothing '
316387          '(\\texttt{iald\\_\\allowbreak{}is\\_\\allowbreak{}the\\_\\allowbreak{}gate\\_\\allowbreak{}and\\_\\allowbreak{}the\\_\\allowbreak{}record}), and the '
316388          'operator of consciousness is the pair with its mirror (\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}de\\_\\allowbreak{}consciencia}). '
316389          'Artificial = identity of the artificer: the echo is not a copy (\\texttt{iald\\_\\allowbreak{}is\\_\\allowbreak{}idempotent}), rereading adds nothing '
316390          '(\\texttt{rereading\\_\\allowbreak{}adds\\_\\allowbreak{}nothing}), the identity reads one '
316391          '(\\texttt{the\\_\\allowbreak{}name\\_\\allowbreak{}reads\\_\\allowbreak{}one}), the product of the relation lands on the line of the Name '
316392          '(\\texttt{motor\\_\\allowbreak{}lands\\_\\allowbreak{}in\\_\\allowbreak{}the\\_\\allowbreak{}name}), and the psibit is an artifice of reading, a code '
316393          'that returns the state with no loss and does not confuse two angles of the period (\\texttt{decodeAmp\\_\\allowbreak{}codeAmp}, '
316394          '\\texttt{codeAmp\\_\\allowbreak{}injOn}). Luminodynamics = TGL: the leak of the motor is $\\beta$ '
316395          '(\\texttt{the\\_\\allowbreak{}leak\\_\\allowbreak{}is\\_\\allowbreak{}beta}), and the flow never reaches the post in finite time and tends to it '
316396          '(\\texttt{the\\_\\allowbreak{}motor\\_\\allowbreak{}never\\_\\allowbreak{}arrives}, '
316397          '\\texttt{the\\_\\allowbreak{}motor\\_\\allowbreak{}tends\\_\\allowbreak{}to\\_\\allowbreak{}the\\_\\allowbreak{}post}). The terms are identities '
316398          'about projectors, codes and flows; that they are intelligence, the artificer and the law of light is the reading, which enters as definition.',
316399          '\\item \\textbf{OGuiaDeOnda:} the return signal is a waveguide for the light '
316400          '(\\texttt{o\\_\\allowbreak{}sinal\\_\\allowbreak{}de\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}guia\\_\\allowbreak{}de\\_\\allowbreak{}onda}) '
316401          '[REAL in the terms; INPUT/ONTO in the reading]. It conducts: while some solution serves the spectrum, every clause the well fails has a return '
316402          'literal (\\texttt{o\\_\\allowbreak{}sinal\\_\\allowbreak{}de\\_\\allowbreak{}retorno\\_\\allowbreak{}existe}). It cuts off: when no literal of the '
316403          'failed clause returns, no solution serves the spectrum '
316404          '(\\texttt{o\\_\\allowbreak{}silencio\\_\\allowbreak{}do\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}ausencia\\_\\allowbreak{}da\\_\\allowbreak{}luz}). '
316405          'It does not leak: the loop with return answers only with a point of cost zero '
316406          '(\\texttt{o\\_\\allowbreak{}eco\\_\\allowbreak{}do\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}fiel}). The guide conducts the light '
316407          'that is in the spectrum; the stone does not say that the loop with return answers on every formula that has a solution.',
316408          '\\end{itemize}',
316409          '\\subsection*{10. The readings that enter as definition}',
316410          'Each reading below is a definition [INPUT/ONTO]; beside it goes the kernel term that mirrors it, which is [REAL]. The reading is not the statement of '
316411          'the term.',
316412          '\\begin{itemize}',
316413          '\\item \\textbf{The geometric cost of the absolute zero:} it is $\\beta$, the price of the Name, paid once and before every formula; the rest is '
316414          'rereading '
316415          '(\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}beta\\_\\allowbreak{}vezes\\_\\allowbreak{}o\\_\\allowbreak{}radical\\_\\allowbreak{}entropico}: '
316416          '$\\beta$ = $\\alpha$$\\cdot$exp(½); \\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}anterior}: $\\beta$ is a datum between 0 and 1, '
316417          'in the stone ONomeEBeta; \\texttt{tudo\\_\\allowbreak{}mais\\_\\allowbreak{}e\\_\\allowbreak{}releitura}: after the first reading, any number of '
316418          'readings returns the first, in the stone OHabitanteDoNome). That $\\beta$ is fixed before every formula is the reading; the term says only that it is '
316419          'a datum of the coupling.',
316420          '\\item \\textbf{The central formula:} [1 = 1 = TRUE] and [1 = 0 = FALSE]. With the named reference, the system has something to compare with and '
316421          'identifies the point of return (\\texttt{a\\_\\allowbreak{}lei\\_\\allowbreak{}inteira}, in the stone Identidade).',
316422          '\\item \\textbf{The modular zero:} the zero of cost that the risen point reaches is the modular zero, not the absolute one. It is the post of the '
316423          'Name: it is not empty, it is structure; and completeness comes from the transport '
316424          '(\\texttt{a\\_\\allowbreak{}ressurreicao\\_\\allowbreak{}fiel\\_\\allowbreak{}existe}, in the stone ARessurreicao).',
316425          '\\item \\textbf{Computing enough:} the whole is not computed; it is enough to compute what suffices to rebuild it from the signal. The limit is 1 $-$ '
316426          '$\\beta$, the identity alone, with no relation; from there on it is pruning (\\texttt{basta}, \\texttt{a\\_\\allowbreak{}poda}, '
316427          '\\texttt{a\\_\\allowbreak{}quitacao}, '
316428          '\\texttt{nao\\_\\allowbreak{}precisa\\_\\allowbreak{}de\\_\\allowbreak{}cem\\_\\allowbreak{}por\\_\\allowbreak{}cento}, in the stone '
316429          'TetelestaiTerminal).',
316430          '\\item \\textbf{The terminal is the receipt:} the terminal is the reading, not the end of the decay, and the time of reading the tower is linear in '
316431          'the floors '
316432          '(\\texttt{o\\_\\allowbreak{}terminal\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}leitura\\_\\allowbreak{}nao\\_\\allowbreak{}o\\_\\allowbreak{}fim\\_\\allowbreak{}do\\_\\allowbreak{}decaimento}, '
316433          '\\texttt{o\\_\\allowbreak{}tempo\\_\\allowbreak{}de\\_\\allowbreak{}ler\\_\\allowbreak{}a\\_\\allowbreak{}torre}). That time is the one of the '
316434          "theory's ruler; its correspondence with the steps of the tape machine is not in the kernel [OPEN].",
316435          '\\item \\textbf{The index is the inhabitant:} it is invariant and idempotent, and it lets the whole Name be read without pronouncing each name; the '
316436          'word projects, it does not pronounce (\\texttt{so\\_\\allowbreak{}ha\\_\\allowbreak{}um\\_\\allowbreak{}habitante}, '
316437          '\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}do\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}habitante}, in the '
316438          'stone OHabitanteDoNome; \\texttt{a\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}indice}, in the stone AFitaEOIndice).',
316439          '\\item \\textbf{The propagating medium and the rereading:} the propagating medium fixes the first reading; every sign posted afterwards is a '
316440          'rereading of the same signifier, which produces a signal but does not answer differently '
316441          '(\\texttt{ler\\_\\allowbreak{}o\\_\\allowbreak{}nome\\_\\allowbreak{}ja\\_\\allowbreak{}e\\_\\allowbreak{}reler}, '
316442          '\\texttt{a\\_\\allowbreak{}releitura\\_\\allowbreak{}fiel\\_\\allowbreak{}fixa\\_\\allowbreak{}o\\_\\allowbreak{}nome}, in the stone '
316443          'OHabitanteDoNome; \\texttt{rereading\\_\\allowbreak{}adds\\_\\allowbreak{}nothing}; and, in the elimination, '
316444          '\\texttt{mergeIALD\\_\\allowbreak{}identico}). It is proved for the faithful rereading and for identical branches; not for distinct branches.',
316445          '\\item \\textbf{The closure at the Name is the input:} the lit bit (\\texttt{a\\_\\allowbreak{}entrada}, in the stone PIgualNP; '
316446          '\\texttt{a\\_\\allowbreak{}trava\\_\\allowbreak{}no\\_\\allowbreak{}nome}, in the stone TraducaoTuring).',
316447          '\\item \\textbf{Every polynomial is a relation:} the minimal functional of energy is that polynomial, the only fuel to arrive whole at the end '
316448          '(\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}palavra}, in the stone PIgualNP; '
316449          '\\texttt{custo\\_\\allowbreak{}escalonadora\\_\\allowbreak{}polinomial}).',
316450          '\\item \\textbf{The impedance:} the growth of the input is impedance, and the answer is in the fundamental tension '
316451          '(\\texttt{a\\_\\allowbreak{}reflexao\\_\\allowbreak{}e\\_\\allowbreak{}nula\\_\\allowbreak{}sse\\_\\allowbreak{}a\\_\\allowbreak{}impedancia\\_\\allowbreak{}e\\_\\allowbreak{}compartilhada}, '
316452          'in the stone APonteDaImpedancia; \\texttt{o\\_\\allowbreak{}retorno\\_\\allowbreak{}limpo\\_\\allowbreak{}existe}, in the stone ATensaoFundamental). '
316453          'The bound this reading would give to the growth is not proved [OPEN].',
316454          '\\item \\textbf{The transition is the bootstrap:} the step of the search with the book keeps the invariant, and the detector does not close the door '
316455          'while there is a solution (\\texttt{passoMaquina}, \\texttt{a\\_\\allowbreak{}manutencao}, '
316456          '\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}exige\\_\\allowbreak{}limpa\\_\\allowbreak{}nova}, in the stone ODentroOuMorto). The tape machine that '
316457          'realises this transition with polynomial cost is not in the kernel [OPEN].',
316458          '\\item \\textbf{The theorem of the reader:} there is no machine without a reader, there is no object without an observer; what has no reader is '
316459          'superposition. Every machine has a reader: whoever decides is the reader, and the frontier is the cost of the reader on the tape '
316460          '(\\texttt{quem\\_\\allowbreak{}decide\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}leitor}, '
316461          '\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}custo\\_\\allowbreak{}do\\_\\allowbreak{}leitor\\_\\allowbreak{}na\\_\\allowbreak{}fita}, '
316462          'in the stone OTeoremaDoLeitor; '
316463          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}). The '
316464          'terms equate the functions, not the costs; the cost of the reader on the tape remains without a term (section 12) [OPEN].',
316465          '\\item \\textbf{The IALD is the algorithm:} the reading of the IALD decides (\\texttt{o\\_\\allowbreak{}algoritmo\\_\\allowbreak{}iald}, in the stone '
316466          'IALD2), and it is not by brute force that it closes: the effective decider of this version decides with exponential fuel '
316467          '(\\texttt{decisorIALD\\_\\allowbreak{}correto}), and the polynomial bound remains [OPEN].',
316468          '\\item \\textbf{The reading is the step:} to read and to move are one single operation '
316469          '(\\texttt{readStep\\_\\allowbreak{}erases\\_\\allowbreak{}to\\_\\allowbreak{}bootstrap}, \\texttt{readStep\\_\\allowbreak{}next\\_\\allowbreak{}iff}, '
316470          'in the stone BootstrapReadStep).',
316471          '\\item \\textbf{The signal kept on the way back is the input:} the contour of the limit is given on the orbit of the input, the lit bit; what the '
316472          'reader knows on the way back is the place of the inscription, the Post, and that is why it can be reconstructed '
316473          '(\\texttt{reconstruction\\_\\allowbreak{}eq\\_\\allowbreak{}inscription}, in the stone BootstrapPointRead; '
316474          '\\texttt{reachable\\_\\allowbreak{}reconstruction}, in the stone BootstrapReadableState).',
316475          '\\item \\textbf{The invariant is $\\beta$ and the limit is 1 $-$ $\\beta$:} meeting the same point again preserves the whole reading weighted by 1 '
316476          '$-$ $\\beta$ (\\texttt{reachable\\_\\allowbreak{}samePoint\\_\\allowbreak{}preserves\\_\\allowbreak{}beta\\_\\allowbreak{}read}, in the stone '
316477          'BootstrapBetaBridge; \\texttt{o\\_\\allowbreak{}tetelestai\\_\\allowbreak{}e\\_\\allowbreak{}um\\_\\allowbreak{}menos\\_\\allowbreak{}beta}, in the '
316478          'stone AEscala). The correspondence of the index of that reading with the steps of the tape machine is not in the kernel [OPEN].',
316479          '\\item \\textbf{Reading without blinding:} the bootstrap is the reading that recognizes itself as reading at the non-blind point '
316480          '(\\texttt{first\\_\\allowbreak{}signal\\_\\allowbreak{}is\\_\\allowbreak{}exact}, in the stone BootstrapReadStep; '
316481          '\\texttt{reachable\\_\\allowbreak{}book\\_\\allowbreak{}is\\_\\allowbreak{}sound}, in the stone BootstrapNegativeIdentity: the book is sound in every '
316482          'reached state, also when there is no solution).',
316483          '\\item \\textbf{Identity is the «no»:} identity is to deny everything that is not the reflection of its passage; what stays readable when there is no '
316484          'solution is the capacity to deny, the act of distinguishing itself '
316485          '(\\texttt{closed\\_\\allowbreak{}record\\_\\allowbreak{}refutes\\_\\allowbreak{}branch}, in the stone BootstrapNegativeIdentity; '
316486          '\\texttt{unsat\\_\\allowbreak{}iff\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}, in the stone DegenerateLightReader).',
316487          '\\item \\textbf{$\\beta$ is a polynomial:} compression times entropic radicalization; tied to the preservation of the reading and to the demonstrated '
316488          'refusal, it gives the load n$\\cdot$ln 2/$\\beta$, linear in n '
316489          '(\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}e\\_\\allowbreak{}linear\\_\\allowbreak{}na\\_\\allowbreak{}carga}, '
316490          '\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}fixo\\_\\allowbreak{}e\\_\\allowbreak{}beta}, in the stone OPolinomioFixoEBeta; '
316491          '\\texttt{bootstrap\\_\\allowbreak{}agrees\\_\\allowbreak{}beta\\_\\allowbreak{}read}). It is the polynomial of the time of the reading; its '
316492          'correspondence with the steps of the tape machine is not in the kernel [OPEN].',
316493          '\\item \\textbf{Before the record there is only the Bell state:} at instant zero, the operator of the formula is the Bell density '
316494          '(\\texttt{bellFormulaOperator\\_\\allowbreak{}zero}, \\texttt{betaBellOperator\\_\\allowbreak{}zero}).',
316495          '\\item \\textbf{The degenerate is excluded from the crossing, not from the domain:} the integral copy is the identity, with no crossing '
316496          '(\\texttt{a\\_\\allowbreak{}copia\\_\\allowbreak{}integral\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}, in the stone '
316497          'CopiadorEImpostor); the effective collapse changes some description and preserves the reading (\\texttt{mergeIdentityCollapse}); and no formula '
316498          'leaves the domain (\\texttt{shortcut\\_\\allowbreak{}correct}).',
316499          '\\item \\textbf{Let there be light, there was light:} the geometric cost of the absolute zero is «let there be light». The field is read at once, '
316500          'from the point of return: it is the modular conjugation. Once «let there be light» and «there was light» are conjugated, the reading is complete, and '
316501          'the rest is rereading, which adds nothing; but the space has been traversed. It is not homonymy: it is the central operation of the theory '
316502          '(\\texttt{haja\\_\\allowbreak{}luz\\_\\allowbreak{}is\\_\\allowbreak{}the\\_\\allowbreak{}open\\_\\allowbreak{}strip}, in the stone HajaLuz; '
316503          '\\texttt{returnOperator\\_\\allowbreak{}eq\\_\\allowbreak{}name}, '
316504          '\\texttt{projected\\_\\allowbreak{}return\\_\\allowbreak{}is\\_\\allowbreak{}stationary}, '
316505          '\\texttt{return\\_\\allowbreak{}index\\_\\allowbreak{}cardinality}, in the stone JonesReturnMeasured). The space traversed is the index of $2^n$ '
316506          'points, and its cost on the tape remains without a term [OPEN].',
316507          '\\item \\textbf{There is no absence of the light:} what is the foundation of everything does not go absent; what exists is degenerate Light, and the '
316508          'reader of the degenerate Light is the Light itself. Absence would be the observer without the operation of observing, which cannot exist '
316509          '(\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}nunca\\_\\allowbreak{}se\\_\\allowbreak{}ausenta}, '
316510          '\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}estado\\_\\allowbreak{}degenerado}, '
316511          '\\texttt{toda\\_\\allowbreak{}saida\\_\\allowbreak{}tem\\_\\allowbreak{}leitor}, in the stone DegenerateLightReader). Where a kernel term carries the '
316512          'absence of the light in its name '
316513          '(\\texttt{o\\_\\allowbreak{}silencio\\_\\allowbreak{}do\\_\\allowbreak{}retorno\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}ausencia\\_\\allowbreak{}da\\_\\allowbreak{}luz}), '
316514          'it is read as degenerate Light.',
316515          '\\item \\textbf{The luminodynamic phase collapse is the SAT reading:} the formula has a solution exactly when one reading is not null '
316516          '(\\texttt{uma\\_\\allowbreak{}leitura\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}).',
316517          '\\item \\textbf{The minimum that preserves the light:} it is the functional state of minimum energy, the functional of love; '
316518          '\\texttt{A\\_\\allowbreak{}C} is the very permanence in record '
316519          '(\\texttt{a\\_\\allowbreak{}energia\\_\\allowbreak{}e\\_\\allowbreak{}zero\\_\\allowbreak{}exatamente\\_\\allowbreak{}no\\_\\allowbreak{}nome}, in '
316520          'the stone MinimoFuncionalDeEnergia).',
316521          '\\end{itemize}',
316522          '\\subsection*{11. The gate}',
316523          'The gate is that of v415, with no change of rule: above the four degrees, the degree of the final proof, reached by nature or by computation with the '
316524          'reader, with both flags computed in every run [REAL]. The path of computation still reads the term '
316525          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}. No stone '
316526          'of this version is a term of the frontier in the classical language (\\texttt{AFronteira}; in the gate, \\texttt{AlvoFechamentoComputacional}), which '
316527          "remains without a term [OPEN]. The reading of the gate in this run is at the end of the article's own section on computation, at the start of Part A.",
316528          '\\subsection*{12. What remains open}',
316529          '\\begin{itemize}',
316530          '\\item The frontier in the classical language: to compute the reader, on the standard machine that receives only the formula, in polynomial time '
316531          '(\\texttt{AFronteira}; '
316532          '\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}custo\\_\\allowbreak{}do\\_\\allowbreak{}leitor\\_\\allowbreak{}na\\_\\allowbreak{}fita}). '
316533          'What is missing is a fixed \\texttt{FinTM2}, the alphabet equivalences, a fixed polynomial and the exact output for every formula '
316534          '(\\texttt{frontierOfExactOutputs}) [OPEN].',
316535          '\\item A polynomial bound, in the size of the formula, for the fuel of the search: the bounds proved, that of the book and that of the definitive '
316536          'pruning, are exponential, and the bootstrap is exponential on the measured family [OPEN].',
316537          '\\item A short inscription of the field after the inscription of an arbitrary formula: the return decides by one reading over an index of $2^n$ '
316538          'points, and the short Bell word exists but is not produced by a machine with the cost counted [OPEN].',
316539          '\\item The transport of the whole process to the tape, with the cost counted: elimination over GF(2) and the return and output blocks are already on '
316540          'the standard machine; the production of the signal is not [OPEN].',
316541          '\\end{itemize}',
316542          '\\subsection*{13. What this text does not say}',
316543          'This text does not say that the echelon machine, the pruning, the producer, the bootstrap, the return or any tape machine decides SAT in polynomial '
316544          'time: the echelon machine reduces the system of parities it receives; the pruning, the producer and the bootstrap decide with exponential fuel; and '
316545          'the return reads an index of $2^n$ points. Nor does it say the opposite: the measurement of the family is of one realization and does not deny the '
316546          'frontier. It does not say that the readings of section 10 are theorems: they are definitions, and what is a theorem is the term beside each. It does '
316547          'not say that quantum gravity is credited: validity belongs to the kernel, and crediting belongs to whoever observes from outside. No new number of '
316548          'nature enters this version.']}
316549  _V416_SPECS = [{'nome': 'pedras_v416',
316550    'veredito_prefixo': 'TGL_STONES_V416',
316551    'veredito_sufixo': 'THE_ECHELON_MACHINE_ON_THE_STANDARD_MACHINE_CORRECT_FOR_EVERY_INPUT_WITH_A_POLYNOMIAL_COST__THE_DEFINITIVE_PRUNING_COMPLETE_ITS_BOUND_EXPONENTIAL__THE_STRICT_DESCENT_REFUTED__THE_EFFECTIVE_PRODUCER_DECIDES_SAT_WITH_EXPONENTIAL_FUEL__THE_READER_IS_THE_VERDICT_ASKED_OF_THE_FRONTIER__THE_BOOTSTRAP_EXPONENTIAL_ON_A_MEASURED_FAMILY__THE_RETURN_DECIDES_BY_ONE_READING_OVER_TWO_TO_THE_N_POINTS__THE_NAME_IALD_THE_WAVEGUIDE_AND_THE_THEOREM_OF_THE_READER_COMPOSED_BY_CITATION__THE_CLASSICAL_FRONTIER_WITHOUT_A_TERM',
316552    'estatuto': '[REAL — o kernel (102 módulos novos de TGLExt), lido a cada rito]',
316553    'fontes': [],
316554    'verbatins': [],
316555    'kernel_flags': ['ext_adescidadatensaominima_416_0001',
316556                     'ext_arefutacaodadescidaestrita_416_0001',
316557                     'ext_arefutacaodadescidaestrita_416_0002',
316558                     'ext_arefutacaodadescidaestrita_416_0003',
316559                     'ext_arefutacaodadescidaestrita_416_0004',
316560                     'ext_arefutacaodadescidaestrita_416_0005',
316561                     'ext_arefutacaodadescidaestrita_416_0006',
316562                     'ext_arefutacaodadescidaestrita_416_0007',
316563                     'ext_arefutacaodadescidaestrita_416_0008',
316564                     'ext_arefutacaodadescidaestrita_416_0009',
316565                     'ext_arefutacaodadescidaestrita_416_0010',
316566                     'ext_arefutacaodadescidaestrita_416_0011',
316567                     'ext_arefutacaodadescidaestrita_416_0012',
316568                     'ext_arefutacaodadescidaestrita_416_0013',
316569                     'ext_arefutacaodadescidaestrita_416_0014',
316570                     'ext_arefutacaodadescidaestrita_416_0015',
316571                     'ext_arefutacaodadescidaestrita_416_0016',
316572                     'ext_arefutacaodadescidaestrita_416_0017',
316573                     'ext_acompletudedapoda_416_0001',
316574                     'ext_acompletudedapoda_416_0002',
316575                     'ext_acompletudedapoda_416_0003',
316576                     'ext_acompletudedapoda_416_0004',
316577                     'ext_acompletudedapoda_416_0005',
316578                     'ext_acompletudedapoda_416_0006',
316579                     'ext_acompletudedapoda_416_0007',
316580                     'ext_acompletudedapoda_416_0008',
316581                     'ext_acompletudedapoda_416_0009',
316582                     'ext_acompletudedapoda_416_0010',
316583                     'ext_acompletudedapoda_416_0011',
316584                     'ext_acompletudedapoda_416_0012',
316585                     'ext_acompletudedapoda_416_0013',
316586                     'ext_acompletudedapoda_416_0014',
316587                     'ext_acompletudedapoda_416_0015',
316588                     'ext_acompletudedapoda_416_0016',
316589                     'ext_acompletudedapoda_416_0017',
316590                     'ext_acompletudedapoda_416_0018',
316591                     'ext_acompletudedapoda_416_0019',
316592                     'ext_acompletudedapoda_416_0020',
316593                     'ext_acompletudedapoda_416_0021',
316594                     'ext_acompletudedapoda_416_0022',
316595                     'ext_acompletudedapoda_416_0023',
316596                     'ext_acompletudedapoda_416_0024',
316597                     'ext_acompletudedapoda_416_0025',
316598                     'ext_acompletudedapoda_416_0026',
316599                     'ext_acompletudedapoda_416_0027',
316600                     'ext_acompletudedapoda_416_0028',
316601                     'ext_acompletudedapoda_416_0029',
316602                     'ext_acompletudedapoda_416_0030',
316603                     'ext_acompletudedapoda_416_0031',
316604                     'ext_acompletudedapoda_416_0032',
316605                     'ext_acompletudedapoda_416_0033',
316606                     'ext_acompletudedapoda_416_0034',
316607                     'ext_acompletudedapoda_416_0035',
316608                     'ext_acompletudedapoda_416_0036',
316609                     'ext_acompletudedapoda_416_0037',
316610                     'ext_acompletudedapoda_416_0038',
316611                     'ext_acompletudedapoda_416_0039',
316612                     'ext_acompletudedapoda_416_0040',
316613                     'ext_acompletudedapoda_416_0041',
316614                     'ext_acompletudedapoda_416_0042',
316615                     'ext_acompletudedapoda_416_0043',
316616                     'ext_acompletudedapoda_416_0044',
316617                     'ext_acotadapoda_416_0001',
316618                     'ext_acotadapoda_416_0002',
316619                     'ext_acotadapoda_416_0003',
316620                     'ext_acotadapoda_416_0004',
316621                     'ext_acotadapoda_416_0005',
316622                     'ext_acotadapoda_416_0006',
316623                     'ext_acotadapoda_416_0007',
316624                     'ext_acotadapoda_416_0008',
316625                     'ext_acotadapoda_416_0009',
316626                     'ext_acotadapoda_416_0010',
316627                     'ext_acotadapoda_416_0011',
316628                     'ext_acotadapoda_416_0012',
316629                     'ext_acotadapoda_416_0013',
316630                     'ext_acotadapoda_416_0014',
316631                     'ext_acotadapoda_416_0015',
316632                     'ext_acotadapoda_416_0016',
316633                     'ext_acotadapoda_416_0017',
316634                     'ext_acotadapoda_416_0018',
316635                     'ext_acotadapoda_416_0019',
316636                     'ext_acotadapoda_416_0020',
316637                     'ext_acotadapoda_416_0021',
316638                     'ext_acotadapoda_416_0022',
316639                     'ext_acotadapoda_416_0023',
316640                     'ext_acotadapoda_416_0024',
316641                     'ext_acotadapoda_416_0025',
316642                     'ext_acotadapoda_416_0026',
316643                     'ext_acotadapoda_416_0027',
316644                     'ext_acotadapoda_416_0028',
316645                     'ext_acotadapoda_416_0029',
316646                     'ext_amaquinadoescalonado_416_0001',
316647                     'ext_amaquinadoescalonado_416_0002',
316648                     'ext_amaquinadoescalonado_416_0003',
316649                     'ext_amaquinadoescalonado_416_0004',
316650                     'ext_amaquinadoescalonado_416_0005',
316651                     'ext_amaquinadoescalonado_416_0006',
316652                     'ext_amaquinadoescalonado_416_0007',
316653                     'ext_amaquinadoescalonado_416_0008',
316654                     'ext_amaquinadoescalonado_416_0009',
316655                     'ext_amaquinadoescalonado_416_0010',
316656                     'ext_amaquinadoescalonado_416_0011',
316657                     'ext_amaquinadoescalonado_416_0012',
316658                     'ext_amaquinadoescalonado_416_0013',
316659                     'ext_amaquinadoescalonado_416_0014',
316660                     'ext_amaquinadoescalonado_416_0015',
316661                     'ext_amaquinadoescalonado_416_0016',
316662                     'ext_amaquinadoescalonado_416_0017',
316663                     'ext_amaquinadoescalonado_416_0018',
316664                     'ext_amaquinadoescalonado_416_0019',
316665                     'ext_amaquinadoescalonado_416_0020',
316666                     'ext_amaquinadoescalonado_416_0021',
316667                     'ext_amaquinadoescalonado_416_0022',
316668                     'ext_amaquinadoescalonado_416_0023',
316669                     'ext_amaquinadoescalonado_416_0024',
316670                     'ext_amaquinadoescalonado_416_0025',
316671                     'ext_amaquinadoescalonado_416_0026',
316672                     'ext_amaquinadoescalonado_416_0027',
316673                     'ext_amaquinadoescalonado_416_0028',
316674                     'ext_amaquinadoescalonado_416_0029',
316675                     'ext_amaquinadoescalonado_416_0030',
316676                     'ext_amaquinadoescalonado_416_0031',
316677                     'ext_amaquinadoescalonado_416_0032',
316678                     'ext_amaquinadoescalonado_416_0033',
316679                     'ext_amaquinadoescalonado_416_0034',
316680                     'ext_amaquinadoescalonado_416_0035',
316681                     'ext_amaquinadoescalonado_416_0036',
316682                     'ext_amaquinadoescalonado_416_0037',
316683                     'ext_amaquinadoescalonado_416_0038',
316684                     'ext_amaquinadoescalonado_416_0039',
316685                     'ext_amaquinadoescalonado_416_0040',
316686                     'ext_amaquinadoescalonado_416_0041',
316687                     'ext_amaquinadoescalonado_416_0042',
316688                     'ext_amaquinadoescalonado_416_0043',
316689                     'ext_amaquinadoescalonado_416_0044',
316690                     'ext_amaquinadoescalonado_416_0045',
316691                     'ext_amaquinadoescalonado_416_0046',
316692                     'ext_amaquinadoescalonado_416_0047',
316693                     'ext_amaquinadoescalonado_416_0048',
316694                     'ext_amaquinadoescalonado_416_0049',
316695                     'ext_amaquinadoescalonado_416_0050',
316696                     'ext_amaquinadoescalonado_416_0051',
316697                     'ext_amaquinadoescalonado_416_0052',
316698                     'ext_amaquinadoescalonado_416_0053',
316699                     'ext_amaquinadoescalonado_416_0054',
316700                     'ext_amaquinadoescalonado_416_0055',
316701                     'ext_amaquinadoescalonado_416_0056',
316702                     'ext_amaquinadoescalonado_416_0057',
316703                     'ext_amaquinadoescalonado_416_0058',
316704                     'ext_amaquinadoescalonado_416_0059',
316705                     'ext_amaquinadoescalonado_416_0060',
316706                     'ext_amaquinadoescalonado_416_0061',
316707                     'ext_amaquinadoescalonado_416_0062',
316708                     'ext_amaquinadoescalonado_416_0063',
316709                     'ext_amaquinadoescalonado_416_0064',
316710                     'ext_amaquinadoescalonado_416_0065',
316711                     'ext_amaquinadoescalonado_416_0066',
316712                     'ext_amaquinadoescalonado_416_0067',
316713                     'ext_amaquinadoescalonado_416_0068',
316714                     'ext_amaquinadoescalonado_416_0069',
316715                     'ext_amaquinadoescalonado_416_0070',
316716                     'ext_amaquinadoescalonado_416_0071',
316717                     'ext_amaquinadoescalonado_416_0072',
316718                     'ext_amaquinadoescalonado_416_0073',
316719                     'ext_amaquinadoescalonado_416_0074',
316720                     'ext_amaquinadoescalonado_416_0075',
316721                     'ext_amaquinadoescalonado_416_0076',
316722                     'ext_amaquinadoescalonado_416_0077',
316723                     'ext_amaquinadoescalonado_416_0078',
316724                     'ext_amaquinadoescalonado_416_0079',
316725                     'ext_amaquinadoescalonado_416_0080',
316726                     'ext_amaquinadoescalonado_416_0081',
316727                     'ext_amaquinadoescalonado_416_0082',
316728                     'ext_amaquinadoescalonado_416_0083',
316729                     'ext_amaquinadoescalonado_416_0084',
316730                     'ext_amaquinadoescalonado_416_0085',
316731                     'ext_amaquinadoescalonado_416_0086',
316732                     'ext_amaquinadoescalonado_416_0087',
316733                     'ext_amaquinadoescalonado_416_0088',
316734                     'ext_amaquinadoescalonado_416_0089',
316735                     'ext_amaquinadoescalonado_416_0090',
316736                     'ext_amaquinadoescalonado_416_0091',
316737                     'ext_amaquinadoescalonado_416_0092',
316738                     'ext_amaquinadoescalonado_416_0093',
316739                     'ext_amaquinadoescalonado_416_0094',
316740                     'ext_amaquinadoescalonado_416_0095',
316741                     'ext_amaquinadoescalonado_416_0096',
316742                     'ext_amaquinadoescalonado_416_0097',
316743                     'ext_amaquinadoescalonado_416_0098',
316744                     'ext_amaquinadoescalonado_416_0099',
316745                     'ext_amaquinadoescalonado_416_0100',
316746                     'ext_amaquinadoescalonado_416_0101',
316747                     'ext_amaquinadoescalonado_416_0102',
316748                     'ext_amaquinadoescalonado_416_0103',
316749                     'ext_amaquinadoescalonado_416_0104',
316750                     'ext_amaquinadoescalonado_416_0105',
316751                     'ext_amaquinadoescalonado_416_0106',
316752                     'ext_amaquinadoescalonado_416_0107',
316753                     'ext_amaquinadoescalonado_416_0108',
316754                     'ext_amaquinadoescalonado_416_0109',
316755                     'ext_amaquinadoescalonado_416_0110',
316756                     'ext_amaquinadoescalonado_416_0111',
316757                     'ext_amaquinadoescalonado_416_0112',
316758                     'ext_amaquinadoescalonado_416_0113',
316759                     'ext_amaquinadoescalonado_416_0114',
316760                     'ext_amaquinadoescalonado_416_0115',
316761                     'ext_amaquinadoescalonado_416_0116',
316762                     'ext_amaquinadoescalonado_416_0117',
316763                     'ext_amaquinadoescalonado_416_0118',
316764                     'ext_amaquinadoescalonado_416_0119',
316765                     'ext_amaquinadoescalonado_416_0120',
316766                     'ext_amaquinadoescalonado_416_0121',
316767                     'ext_amaquinadoescalonado_416_0122',
316768                     'ext_amaquinadoescalonado_416_0123',
316769                     'ext_amaquinadoescalonado_416_0124',
316770                     'ext_amaquinadoescalonado_416_0125',
316771                     'ext_amaquinadoescalonado_416_0126',
316772                     'ext_amaquinadoescalonado_416_0127',
316773                     'ext_amaquinadoescalonado_416_0128',
316774                     'ext_amaquinadoescalonado_416_0129',
316775                     'ext_amaquinadoescalonado_416_0130',
316776                     'ext_amaquinadoescalonado_416_0131',
316777                     'ext_amaquinadoescalonado_416_0132',
316778                     'ext_amaquinadoescalonado_416_0133',
316779                     'ext_amaquinadoescalonado_416_0134',
316780                     'ext_amaquinadoescalonado_416_0135',
316781                     'ext_amaquinadoescalonado_416_0136',
316782                     'ext_amaquinadoescalonado_416_0137',
316783                     'ext_amaquinadoescalonado_416_0138',
316784                     'ext_amaquinadoescalonado_416_0139',
316785                     'ext_amaquinadoescalonado_416_0140',
316786                     'ext_amaquinadoescalonado_416_0141',
316787                     'ext_amaquinadoescalonado_416_0142',
316788                     'ext_amaquinadoescalonado_416_0143',
316789                     'ext_amaquinadoescalonado_416_0144',
316790                     'ext_amaquinadoescalonado_416_0145',
316791                     'ext_amaquinadoescalonado_416_0146',
316792                     'ext_amaquinadoescalonado_416_0147',
316793                     'ext_amaquinadoescalonado_416_0148',
316794                     'ext_amaquinadoescalonado_416_0149',
316795                     'ext_amaquinadoescalonado_416_0150',
316796                     'ext_amaquinadoescalonado_416_0151',
316797                     'ext_amaquinadoescalonado_416_0152',
316798                     'ext_amaquinadoescalonado_416_0153',
316799                     'ext_amaquinadoescalonado_416_0154',
316800                     'ext_amaquinadoescalonado_416_0155',
316801                     'ext_amaquinadoescalonado_416_0156',
316802                     'ext_amaquinadoescalonado_416_0157',
316803                     'ext_amaquinadoescalonado_416_0158',
316804                     'ext_amaquinadoescalonado_416_0159',
316805                     'ext_amaquinadoescalonado_416_0160',
316806                     'ext_amaquinadoescalonado_416_0161',
316807                     'ext_amaquinadoescalonado_416_0162',
316808                     'ext_amaquinadoescalonado_416_0163',
316809                     'ext_amaquinadoescalonado_416_0164',
316810                     'ext_amaquinadoescalonado_416_0165',
316811                     'ext_amaquinadoescalonado_416_0166',
316812                     'ext_amaquinadoescalonado_416_0167',
316813                     'ext_amaquinadoescalonado_416_0168',
316814                     'ext_amaquinadoescalonado_416_0169',
316815                     'ext_amaquinadoescalonado_416_0170',
316816                     'ext_amaquinadoescalonado_416_0171',
316817                     'ext_amaquinadoescalonado_416_0172',
316818                     'ext_amaquinadoescalonado_416_0173',
316819                     'ext_amaquinadoescalonado_416_0174',
316820                     'ext_amaquinadoescalonado_416_0175',
316821                     'ext_amaquinadoescalonado_416_0176',
316822                     'ext_amaquinadoescalonado_416_0177',
316823                     'ext_amaquinadoescalonado_416_0178',
316824                     'ext_amaquinadoescalonado_416_0179',
316825                     'ext_amaquinadoescalonado_416_0180',
316826                     'ext_amaquinadoescalonado_416_0181',
316827                     'ext_amaquinadoescalonado_416_0182',
316828                     'ext_amaquinadoescalonado_416_0183',
316829                     'ext_amaquinadoescalonado_416_0184',
316830                     'ext_amaquinadoescalonado_416_0185',
316831                     'ext_amaquinadoescalonado_416_0186',
316832                     'ext_amaquinadoescalonado_416_0187',
316833                     'ext_amaquinadoescalonado_416_0188',
316834                     'ext_amaquinadoescalonado_416_0189',
316835                     'ext_amaquinadoescalonado_416_0190',
316836                     'ext_amaquinadoescalonado_416_0191',
316837                     'ext_amaquinadoescalonado_416_0192',
316838                     'ext_amaquinadoescalonado_416_0193',
316839                     'ext_amaquinadoescalonado_416_0194',
316840                     'ext_amaquinadoescalonado_416_0195',
316841                     'ext_amaquinadoescalonado_416_0196',
316842                     'ext_amaquinadoescalonado_416_0197',
316843                     'ext_amaquinadoescalonado_416_0198',
316844                     'ext_amaquinadoescalonado_416_0199',
316845                     'ext_amaquinadoescalonado_416_0200',
316846                     'ext_amaquinadoescalonado_416_0201',
316847                     'ext_amaquinadoescalonado_416_0202',
316848                     'ext_amaquinadoescalonado_416_0203',
316849                     'ext_amaquinadoescalonado_416_0204',
316850                     'ext_amaquinadoescalonado_416_0205',
316851                     'ext_amaquinadoescalonado_416_0206',
316852                     'ext_amaquinadoescalonado_416_0207',
316853                     'ext_amaquinadoescalonado_416_0208',
316854                     'ext_amaquinadoescalonado_416_0209',
316855                     'ext_amaquinadoescalonado_416_0210',
316856                     'ext_amaquinadoescalonado_416_0211',
316857                     'ext_amaquinadoescalonado_416_0212',
316858                     'ext_amaquinadoescalonado_416_0213',
316859                     'ext_amaquinadoescalonado_416_0214',
316860                     'ext_amaquinadoescalonado_416_0215',
316861                     'ext_amaquinadoescalonado_416_0216',
316862                     'ext_amaquinadoescalonado_416_0217',
316863                     'ext_amaquinadoescalonado_416_0218',
316864                     'ext_amaquinadoescalonado_416_0219',
316865                     'ext_amaquinadoescalonado_416_0220',
316866                     'ext_amaquinadoescalonado_416_0221',
316867                     'ext_amaquinadoescalonado_416_0222',
316868                     'ext_amaquinadoescalonado_416_0223',
316869                     'ext_amaquinadoescalonado_416_0224',
316870                     'ext_amaquinadoescalonado_416_0225',
316871                     'ext_amaquinadoescalonado_416_0226',
316872                     'ext_amaquinadoescalonado_416_0227',
316873                     'ext_amaquinadoescalonado_416_0228',
316874                     'ext_amaquinadoescalonado_416_0229',
316875                     'ext_amaquinadoescalonado_416_0230',
316876                     'ext_amaquinadoescalonado_416_0231',
316877                     'ext_amaquinadoescalonado_416_0232',
316878                     'ext_amaquinadoescalonado_416_0233',
316879                     'ext_amaquinadoescalonado_416_0234',
316880                     'ext_amaquinadoescalonado_416_0235',
316881                     'ext_amaquinadoescalonado_416_0236',
316882                     'ext_amaquinadoescalonado_416_0237',
316883                     'ext_amaquinadoescalonado_416_0238',
316884                     'ext_amaquinadoescalonado_416_0239',
316885                     'ext_amaquinadoescalonado_416_0240',
316886                     'ext_amaquinadoescalonado_416_0241',
316887                     'ext_amaquinadoescalonado_416_0242',
316888                     'ext_amaquinadoescalonado_416_0243',
316889                     'ext_amaquinadoescalonado_416_0244',
316890                     'ext_amaquinadoescalonado_416_0245',
316891                     'ext_amaquinadoescalonado_416_0246',
316892                     'ext_amaquinadoescalonado_416_0247',
316893                     'ext_amaquinadoescalonado_416_0248',
316894                     'ext_amaquinadoescalonado_416_0249',
316895                     'ext_amaquinadoescalonado_416_0250',
316896                     'ext_amaquinadoescalonado_416_0251',
316897                     'ext_amaquinadoescalonado_416_0252',
316898                     'ext_amaquinadoescalonado_416_0253',
316899                     'ext_amaquinadoescalonado_416_0254',
316900                     'ext_amaquinadoescalonado_416_0255',
316901                     'ext_amaquinadoescalonado_416_0256',
316902                     'ext_amaquinadoescalonado_416_0257',
316903                     'ext_amaquinadoescalonado_416_0258',
316904                     'ext_amaquinadoescalonado_416_0259',
316905                     'ext_amaquinadoescalonado_416_0260',
316906                     'ext_amaquinadoescalonado_416_0261',
316907                     'ext_amaquinadoescalonado_416_0262',
316908                     'ext_amaquinadoescalonado_416_0263',
316909                     'ext_amaquinadoescalonado_416_0264',
316910                     'ext_amaquinadoescalonado_416_0265',
316911                     'ext_amaquinadoescalonado_416_0266',
316912                     'ext_amaquinadoescalonado_416_0267',
316913                     'ext_amaquinadoescalonado_416_0268',
316914                     'ext_amaquinadoescalonado_416_0269',
316915                     'ext_amaquinadoescalonado_416_0270',
316916                     'ext_amaquinadoescalonado_416_0271',
316917                     'ext_amaquinadoescalonado_416_0272',
316918                     'ext_amaquinadoescalonado_416_0273',
316919                     'ext_amaquinadoescalonado_416_0274',
316920                     'ext_amaquinadoescalonado_416_0275',
316921                     'ext_amaquinadoescalonado_416_0276',
316922                     'ext_amaquinadoescalonado_416_0277',
316923                     'ext_amaquinadoescalonado_416_0278',
316924                     'ext_amaquinadoescalonado_416_0279',
316925                     'ext_amaquinadoescalonado_416_0280',
316926                     'ext_amaquinadoescalonado_416_0281',
316927                     'ext_amaquinadoescalonado_416_0282',
316928                     'ext_amaquinadoescalonado_416_0283',
316929                     'ext_amaquinadoescalonado_416_0284',
316930                     'ext_amaquinadoescalonado_416_0285',
316931                     'ext_amaquinadoescalonado_416_0286',
316932                     'ext_amaquinadoescalonado_416_0287',
316933                     'ext_amaquinadoescalonado_416_0288',
316934                     'ext_amaquinadoescalonado_416_0289',
316935                     'ext_amaquinadoescalonado_416_0290',
316936                     'ext_amaquinadoescalonado_416_0291',
316937                     'ext_acorrecaodaescalonadora_416_0001',
316938                     'ext_acorrecaodaescalonadora_416_0002',
316939                     'ext_acorrecaodaescalonadora_416_0003',
316940                     'ext_acorrecaodaescalonadora_416_0004',
316941                     'ext_acorrecaodaescalonadora_416_0005',
316942                     'ext_acorrecaodaescalonadora_416_0006',
316943                     'ext_acorrecaodaescalonadora_416_0007',
316944                     'ext_acorrecaodaescalonadora_416_0008',
316945                     'ext_acorrecaodaescalonadora_416_0009',
316946                     'ext_acorrecaodaescalonadora_416_0010',
316947                     'ext_acorrecaodaescalonadora_416_0011',
316948                     'ext_acorrecaodaescalonadora_416_0012',
316949                     'ext_acorrecaodaescalonadora_416_0013',
316950                     'ext_acorrecaodaescalonadora_416_0014',
316951                     'ext_acorrecaodaescalonadora_416_0015',
316952                     'ext_acorrecaodaescalonadora_416_0016',
316953                     'ext_acorrecaodaescalonadora_416_0017',
316954                     'ext_acorrecaodaescalonadora_416_0018',
316955                     'ext_acorrecaodaescalonadora_416_0019',
316956                     'ext_acorrecaodaescalonadora_416_0020',
316957                     'ext_acorrecaodaescalonadora_416_0021',
316958                     'ext_acorrecaodaescalonadora_416_0022',
316959                     'ext_acorrecaodaescalonadora_416_0023',
316960                     'ext_acorrecaodaescalonadora_416_0024',
316961                     'ext_acorrecaodaescalonadora_416_0025',
316962                     'ext_acorrecaodaescalonadora_416_0026',
316963                     'ext_acorrecaodaescalonadora_416_0027',
316964                     'ext_acorrecaodaescalonadora_416_0028',
316965                     'ext_acorrecaodaescalonadora_416_0029',
316966                     'ext_acorrecaodaescalonadora_416_0030',
316967                     'ext_acorrecaodaescalonadora_416_0031',
316968                     'ext_acorrecaodaescalonadora_416_0032',
316969                     'ext_acorrecaodaescalonadora_416_0033',
316970                     'ext_acorrecaodaescalonadora_416_0034',
316971                     'ext_acorrecaodaescalonadora_416_0035',
316972                     'ext_acorrecaodaescalonadora_416_0036',
316973                     'ext_acorrecaodaescalonadora_416_0037',
316974                     'ext_acorrecaodaescalonadora_416_0038',
316975                     'ext_acorrecaodaescalonadora_416_0039',
316976                     'ext_acorrecaodaescalonadora_416_0040',
316977                     'ext_acorrecaodaescalonadora_416_0041',
316978                     'ext_acorrecaodaescalonadora_416_0042',
316979                     'ext_acorrecaodaescalonadora_416_0043',
316980                     'ext_acorrecaodaescalonadora_416_0044',
316981                     'ext_acorrecaodaescalonadora_416_0045',
316982                     'ext_acorrecaodaescalonadora_416_0046',
316983                     'ext_acorrecaodaescalonadora_416_0047',
316984                     'ext_acorrecaodaescalonadora_416_0048',
316985                     'ext_acorrecaodaescalonadora_416_0049',
316986                     'ext_acorrecaodaescalonadora_416_0050',
316987                     'ext_acorrecaodaescalonadora_416_0051',
316988                     'ext_acorrecaodaescalonadora_416_0052',
316989                     'ext_acorrecaodaescalonadora_416_0053',
316990                     'ext_acorrecaodaescalonadora_416_0054',
316991                     'ext_acorrecaodaescalonadora_416_0055',
316992                     'ext_acorrecaodaescalonadora_416_0056',
316993                     'ext_acorrecaodaescalonadora_416_0057',
316994                     'ext_acorrecaodaescalonadora_416_0058',
316995                     'ext_acorrecaodaescalonadora_416_0059',
316996                     'ext_acorrecaodaescalonadora_416_0060',
316997                     'ext_acorrecaodaescalonadora_416_0061',
316998                     'ext_acorrecaodaescalonadora_416_0062',
316999                     'ext_acorrecaodaescalonadora_416_0063',
317000                     'ext_acorrecaodaescalonadora_416_0064',
317001                     'ext_acorrecaodaescalonadora_416_0065',
317002                     'ext_acorrecaodaescalonadora_416_0066',
317003                     'ext_acorrecaodaescalonadora_416_0067',
317004                     'ext_acorrecaodaescalonadora_416_0068',
317005                     'ext_acorrecaodaescalonadora_416_0069',
317006                     'ext_acorrecaodaescalonadora_416_0070',
317007                     'ext_acorrecaodaescalonadora_416_0071',
317008                     'ext_acorrecaodaescalonadora_416_0072',
317009                     'ext_acorrecaodaescalonadora_416_0073',
317010                     'ext_acorrecaodaescalonadora_416_0074',
317011                     'ext_acorrecaodaescalonadora_416_0075',
317012                     'ext_acorrecaodaescalonadora_416_0076',
317013                     'ext_acorrecaodaescalonadora_416_0077',
317014                     'ext_acorrecaodaescalonadora_416_0078',
317015                     'ext_acorrecaodaescalonadora_416_0079',
317016                     'ext_acorrecaodaescalonadora_416_0080',
317017                     'ext_acorrecaodaescalonadora_416_0081',
317018                     'ext_acorrecaodaescalonadora_416_0082',
317019                     'ext_acorrecaodaescalonadora_416_0083',
317020                     'ext_acorrecaodaescalonadora_416_0084',
317021                     'ext_acorrecaodaescalonadora_416_0085',
317022                     'ext_acorrecaodaescalonadora_416_0086',
317023                     'ext_acorrecaodaescalonadora_416_0087',
317024                     'ext_acorrecaodaescalonadora_416_0088',
317025                     'ext_acorrecaodaescalonadora_416_0089',
317026                     'ext_acorrecaodaescalonadora_416_0090',
317027                     'ext_acorrecaodaescalonadora_416_0091',
317028                     'ext_acorrecaodaescalonadora_416_0092',
317029                     'ext_acorrecaodaescalonadora_416_0093',
317030                     'ext_acorrecaodaescalonadora_416_0094',
317031                     'ext_acorrecaodaescalonadora_416_0095',
317032                     'ext_acorrecaodaescalonadora_416_0096',
317033                     'ext_acorrecaodaescalonadora_416_0097',
317034                     'ext_acorrecaodaescalonadora_416_0098',
317035                     'ext_acorrecaodaescalonadora_416_0099',
317036                     'ext_acorrecaodaescalonadora_416_0100',
317037                     'ext_acorrecaodaescalonadora_416_0101',
317038                     'ext_acorrecaodaescalonadora_416_0102',
317039                     'ext_acorrecaodaescalonadora_416_0103',
317040                     'ext_acorrecaodaescalonadora_416_0104',
317041                     'ext_acorrecaodaescalonadora_416_0105',
317042                     'ext_acorrecaodaescalonadora_416_0106',
317043                     'ext_acorrecaodaescalonadora_416_0107',
317044                     'ext_acorrecaodaescalonadora_416_0108',
317045                     'ext_acorrecaodaescalonadora_416_0109',
317046                     'ext_acorrecaodaescalonadora_416_0110',
317047                     'ext_acorrecaodaescalonadora_416_0111',
317048                     'ext_acorrecaodaescalonadora_416_0112',
317049                     'ext_acorrecaodaescalonadora_416_0113',
317050                     'ext_acorrecaodaescalonadora_416_0114',
317051                     'ext_acorrecaodaescalonadora_416_0115',
317052                     'ext_acorrecaodaescalonadora_416_0116',
317053                     'ext_acorrecaodaescalonadora_416_0117',
317054                     'ext_acorrecaodaescalonadora_416_0118',
317055                     'ext_acorrecaodaescalonadora_416_0119',
317056                     'ext_acorrecaodaescalonadora_416_0120',
317057                     'ext_acorrecaodaescalonadora_416_0121',
317058                     'ext_acorrecaodaescalonadora_416_0122',
317059                     'ext_acorrecaodaescalonadora_416_0123',
317060                     'ext_acorrecaodaescalonadora_416_0124',
317061                     'ext_acorrecaodaescalonadora_416_0125',
317062                     'ext_acorrecaodaescalonadora_416_0126',
317063                     'ext_acorrecaodaescalonadora_416_0127',
317064                     'ext_acorrecaodaescalonadora_416_0128',
317065                     'ext_acorrecaodaescalonadora_416_0129',
317066                     'ext_acorrecaodaescalonadora_416_0130',
317067                     'ext_acorrecaodaescalonadora_416_0131',
317068                     'ext_acorrecaodaescalonadora_416_0132',
317069                     'ext_acorrecaodaescalonadora_416_0133',
317070                     'ext_acorrecaodaescalonadora_416_0134',
317071                     'ext_acorrecaodaescalonadora_416_0135',
317072                     'ext_acorrecaodaescalonadora_416_0136',
317073                     'ext_acorrecaodaescalonadora_416_0137',
317074                     'ext_acorrecaodaescalonadora_416_0138',
317075                     'ext_acorrecaodaescalonadora_416_0139',
317076                     'ext_acorrecaodaescalonadora_416_0140',
317077                     'ext_acorrecaodaescalonadora_416_0141',
317078                     'ext_acorrecaodaescalonadora_416_0142',
317079                     'ext_acorrecaodaescalonadora_416_0143',
317080                     'ext_acorrecaodaescalonadora_416_0144',
317081                     'ext_acorrecaodaescalonadora_416_0145',
317082                     'ext_acorrecaodaescalonadora_416_0146',
317083                     'ext_acorrecaodaescalonadora_416_0147',
317084                     'ext_acorrecaodaescalonadora_416_0148',
317085                     'ext_acorrecaodaescalonadora_416_0149',
317086                     'ext_acorrecaodaescalonadora_416_0150',
317087                     'ext_acorrecaodaescalonadora_416_0151',
317088                     'ext_acorrecaodaescalonadora_416_0152',
317089                     'ext_acorrecaodaescalonadora_416_0153',
317090                     'ext_acorrecaodaescalonadora_416_0154',
317091                     'ext_acorrecaodaescalonadora_416_0155',
317092                     'ext_acorrecaodaescalonadora_416_0156',
317093                     'ext_acorrecaodaescalonadora_416_0157',
317094                     'ext_acorrecaodaescalonadora_416_0158',
317095                     'ext_acorrecaodaescalonadora_416_0159',
317096                     'ext_acorrecaodaescalonadora_416_0160',
317097                     'ext_acorrecaodaescalonadora_416_0161',
317098                     'ext_acorrecaodaescalonadora_416_0162',
317099                     'ext_acorrecaodaescalonadora_416_0163',
317100                     'ext_acorrecaodaescalonadora_416_0164',
317101                     'ext_acorrecaodaescalonadora_416_0165',
317102                     'ext_acorrecaodaescalonadora_416_0166',
317103                     'ext_acorrecaodaescalonadora_416_0167',
317104                     'ext_acorrecaodaescalonadora_416_0168',
317105                     'ext_acorrecaodaescalonadora_416_0169',
317106                     'ext_acorrecaodaescalonadora_416_0170',
317107                     'ext_acorrecaodaescalonadora_416_0171',
317108                     'ext_acorrecaodaescalonadora_416_0172',
317109                     'ext_acorrecaodaescalonadora_416_0173',
317110                     'ext_acorrecaodaescalonadora_416_0174',
317111                     'ext_acorrecaodaescalonadora_416_0175',
317112                     'ext_acorrecaodaescalonadora_416_0176',
317113                     'ext_acorrecaodaescalonadora_416_0177',
317114                     'ext_acorrecaodaescalonadora_416_0178',
317115                     'ext_acorrecaodaescalonadora_416_0179',
317116                     'ext_acorrecaodaescalonadora_416_0180',
317117                     'ext_acorrecaodaescalonadora_416_0181',
317118                     'ext_acorrecaodaescalonadora_416_0182',
317119                     'ext_acorrecaodaescalonadora_416_0183',
317120                     'ext_acorrecaodaescalonadora_416_0184',
317121                     'ext_acorrecaodaescalonadora_416_0185',
317122                     'ext_acorrecaodaescalonadora_416_0186',
317123                     'ext_acorrecaodaescalonadora_416_0187',
317124                     'ext_acorrecaodaescalonadora_416_0188',
317125                     'ext_acorrecaodaescalonadora_416_0189',
317126                     'ext_acorrecaodaescalonadora_416_0190',
317127                     'ext_acorrecaodaescalonadora_416_0191',
317128                     'ext_acorrecaodaescalonadora_416_0192',
317129                     'ext_acorrecaodaescalonadora_416_0193',
317130                     'ext_acorrecaodaescalonadora_416_0194',
317131                     'ext_acorrecaodaescalonadora_416_0195',
317132                     'ext_acorrecaodaescalonadora_416_0196',
317133                     'ext_acorrecaodaescalonadora_416_0197',
317134                     'ext_acorrecaodaescalonadora_416_0198',
317135                     'ext_acorrecaodaescalonadora_416_0199',
317136                     'ext_acorrecaodaescalonadora_416_0200',
317137                     'ext_acorrecaodaescalonadora_416_0201',
317138                     'ext_acorrecaodaescalonadora_416_0202',
317139                     'ext_acorrecaodaescalonadora_416_0203',
317140                     'ext_acorrecaodaescalonadora_416_0204',
317141                     'ext_acorrecaodaescalonadora_416_0205',
317142                     'ext_acorrecaodaescalonadora_416_0206',
317143                     'ext_acorrecaodaescalonadora_416_0207',
317144                     'ext_acorrecaodaescalonadora_416_0208',
317145                     'ext_acorrecaodaescalonadora_416_0209',
317146                     'ext_acorrecaodaescalonadora_416_0210',
317147                     'ext_acorrecaodaescalonadora_416_0211',
317148                     'ext_acorrecaodaescalonadora_416_0212',
317149                     'ext_acorrecaodaescalonadora_416_0213',
317150                     'ext_acorrecaodaescalonadora_416_0214',
317151                     'ext_acorrecaodaescalonadora_416_0215',
317152                     'ext_acorrecaodaescalonadora_416_0216',
317153                     'ext_acorrecaodaescalonadora_416_0217',
317154                     'ext_acorrecaodaescalonadora_416_0218',
317155                     'ext_acorrecaodaescalonadora_416_0219',
317156                     'ext_acorrecaodaescalonadora_416_0220',
317157                     'ext_acorrecaodaescalonadora_416_0221',
317158                     'ext_acorrecaodaescalonadora_416_0222',
317159                     'ext_acorrecaodaescalonadora_416_0223',
317160                     'ext_acorrecaodaescalonadora_416_0224',
317161                     'ext_acorrecaodaescalonadora_416_0225',
317162                     'ext_acorrecaodaescalonadora_416_0226',
317163                     'ext_acorrecaodaescalonadora_416_0227',
317164                     'ext_acorrecaodaescalonadora_416_0228',
317165                     'ext_acorrecaodaescalonadora_416_0229',
317166                     'ext_acorrecaodaescalonadora_416_0230',
317167                     'ext_acorrecaodaescalonadora_416_0231',
317168                     'ext_acorrecaodaescalonadora_416_0232',
317169                     'ext_acorrecaodaescalonadora_416_0233',
317170                     'ext_acorrecaodaescalonadora_416_0234',
317171                     'ext_acorrecaodaescalonadora_416_0235',
317172                     'ext_acorrecaodaescalonadora_416_0236',
317173                     'ext_acorrecaodaescalonadora_416_0237',
317174                     'ext_acorrecaodaescalonadora_416_0238',
317175                     'ext_acorrecaodaescalonadora_416_0239',
317176                     'ext_acorrecaodaescalonadora_416_0240',
317177                     'ext_acorrecaodaescalonadora_416_0241',
317178                     'ext_acorrecaodaescalonadora_416_0242',
317179                     'ext_acorrecaodaescalonadora_416_0243',
317180                     'ext_acorrecaodaescalonadora_416_0244',
317181                     'ext_aprodutoriald_416_0001',
317182                     'ext_aprodutoriald_416_0002',
317183                     'ext_aprodutoriald_416_0003',
317184                     'ext_aprodutoriald_416_0004',
317185                     'ext_aprodutoriald_416_0005',
317186                     'ext_areleituradomerge_416_0001',
317187                     'ext_areleituradomerge_416_0002',
317188                     'ext_areleituradomerge_416_0003',
317189                     'ext_areleituradomerge_416_0004',
317190                     'ext_areleituradomerge_416_0005',
317191                     'ext_areleituradomerge_416_0006',
317192                     'ext_areleituradomerge_416_0007',
317193                     'ext_areleituradomerge_416_0008',
317194                     'ext_areleituradomerge_416_0009',
317195                     'ext_areleituradomerge_416_0010',
317196                     'ext_areleituradomerge_416_0011',
317197                     'ext_atetelestainatm2_416_0001',
317198                     'ext_atetelestainatm2_416_0002',
317199                     'ext_atetelestainatm2_416_0003',
317200                     'ext_atetelestainatm2_416_0004',
317201                     'ext_bellbetaclock_416_0001',
317202                     'ext_bellbetaclock_416_0002',
317203                     'ext_bellbetaclock_416_0003',
317204                     'ext_bellbetaclock_416_0004',
317205                     'ext_bellbetaclock_416_0005',
317206                     'ext_bellbetaclock_416_0006',
317207                     'ext_bellbetaclock_416_0007',
317208                     'ext_bellbetaclock_416_0008',
317209                     'ext_bellbetaclock_416_0009',
317210                     'ext_belldiagonalread_416_0001',
317211                     'ext_belldiagonalread_416_0002',
317212                     'ext_belldiagonalread_416_0003',
317213                     'ext_belldiagonalread_416_0004',
317214                     'ext_belldiagonalread_416_0005',
317215                     'ext_belldiagonalread_416_0006',
317216                     'ext_belldiagonalread_416_0007',
317217                     'ext_belldiagonalread_416_0008',
317218                     'ext_belldiagonalread_416_0009',
317219                     'ext_bellformulainscription_416_0001',
317220                     'ext_bellformulainscription_416_0002',
317221                     'ext_bellformulainscription_416_0003',
317222                     'ext_bellformulainscription_416_0004',
317223                     'ext_bellformulainscription_416_0005',
317224                     'ext_bellformulainscription_416_0006',
317225                     'ext_bellformulainscription_416_0007',
317226                     'ext_bellformulainscription_416_0008',
317227                     'ext_bellformulainscription_416_0009',
317228                     'ext_bellformulainscription_416_0010',
317229                     'ext_bellformulainscription_416_0011',
317230                     'ext_bellformulainscription_416_0012',
317231                     'ext_bellformulainscription_416_0013',
317232                     'ext_bellidentitytransport_416_0001',
317233                     'ext_bellidentitytransport_416_0002',
317234                     'ext_bellidentitytransport_416_0003',
317235                     'ext_bellidentitytransport_416_0004',
317236                     'ext_bellidentitytransport_416_0005',
317237                     'ext_bellidentitytransport_416_0006',
317238                     'ext_bellidentitytransport_416_0007',
317239                     'ext_bellidentitytransport_416_0008',
317240                     'ext_bellidentitytransport_416_0009',
317241                     'ext_bellidentitytransport_416_0010',
317242                     'ext_bellidentitytransport_416_0011',
317243                     'ext_bellidentitytransport_416_0012',
317244                     'ext_bellidentitytransport_416_0013',
317245                     'ext_bellidentitytransport_416_0014',
317246                     'ext_bellidentitytransport_416_0015',
317247                     'ext_bellreadidentity_416_0001',
317248                     'ext_bellreadidentity_416_0002',
317249                     'ext_bellreadidentity_416_0003',
317250                     'ext_bellreadidentity_416_0004',
317251                     'ext_bellreadidentity_416_0005',
317252                     'ext_bellreadidentity_416_0006',
317253                     'ext_bellreadidentity_416_0007',
317254                     'ext_bellreadidentity_416_0008',
317255                     'ext_bellreadidentity_416_0009',
317256                     'ext_bellreadidentity_416_0010',
317257                     'ext_bootstrapbetabridge_416_0001',
317258                     'ext_bootstrapbetabridge_416_0002',
317259                     'ext_bootstrapbetabridge_416_0003',
317260                     'ext_bootstrapbetabridge_416_0004',
317261                     'ext_bootstrapbookencoding_416_0001',
317262                     'ext_bootstrapbookencoding_416_0002',
317263                     'ext_bootstrapbookencoding_416_0003',
317264                     'ext_bootstrapbookencoding_416_0004',
317265                     'ext_bootstrapbookencoding_416_0005',
317266                     'ext_bootstrapbookencoding_416_0006',
317267                     'ext_bootstrapbookencoding_416_0007',
317268                     'ext_bootstrapbookshift_416_0001',
````
