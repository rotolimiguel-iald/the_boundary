<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 383 de 542 · reading edition, part 383 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 357.311 a 357.892 do um.py; bytes [71283553, 71359411) da fonte (o original exato desta faixa: `curl -L -r 71283553-71359410 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0382.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0384.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0383.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
357311          '\\item \\textbf{Cook–Levin through a public library} (modules PublicCookLevin, TotalWordVerifier, WordNPAdapter, PublicVerifierAdapter, '
357312          'PublicSATToRaw, PublicCNFToRaw, CertificatePairAdapter, CertificateProjectionTM2, UnaryCNFWriterTM2, PolynomialFuelInput, ClockInputLoader, '
357313          'ClockedVerifierSemantics, ClockedVerifierTM2, CleanClockedOutput, FixedBudgetWitness): the library of section 3 carries that SAT is NP-hard in its '
357314          'own definitions. These modules take that statement to the definitions of the house: every NP problem of the house, with any encoding, is represented '
357315          'by a verifiable language of words of the library (\\texttt{all\\_\\allowbreak{}encodings}); the public reduction to SAT, followed by the passage to '
357316          'three literals and by the writing of the raw formula in unary, is a reduction of the house '
357317          '(\\texttt{of\\_\\allowbreak{}public\\_\\allowbreak{}reduction}; the writer has a quadratic bound, \\texttt{machine\\_\\allowbreak{}time}), and it '
357318          'preserves satisfiability and width three (\\texttt{preserves\\_\\allowbreak{}sat}, \\texttt{preserves\\_\\allowbreak{}width\\_\\allowbreak{}three}); '
357319          'a verifier with a clock and a cleanup writes one bit on every word, including those that encode nothing '
357320          '(\\texttt{total\\_\\allowbreak{}from\\_\\allowbreak{}loaded}, \\texttt{run\\_\\allowbreak{}clean\\_\\allowbreak{}iff}). Hence \\texttt{cookLevin : '
357321          'CookLevin}, without a hypothesis, and \\texttt{PIgualNPClassico} $\\leftrightarrow$ \\texttt{AFronteira}, without a hypothesis '
357322          '(\\texttt{equality\\_\\allowbreak{}iff\\_\\allowbreak{}frontier}, in the module PublicCookLevin) [REAL]. The Cook–Levin theorem is known [KNOWN]; the '
357323          "proof used here is the library's, a third party's, audited by the kernel within the three axioms.",
357324          '\\item \\textbf{The fixed-unit reader} (modules GuardedUnit, GuardedWidthThree, GuardedReductionTM2, GuardedCompositionCore, GuardedComposition, '
357325          'GuardedSATFromUnit, FixedUnitEquivalence): every formula p has a guarded form, which always has a solution and whose writing on the tape has at most '
357326          'twice the length (\\texttt{guarded\\_\\allowbreak{}sat}, \\texttt{word\\_\\allowbreak{}length}), and p has a solution exactly when one fixed unit '
357327          'clause is not redundant in the guarded one (\\texttt{fixed\\_\\allowbreak{}unit\\_\\allowbreak{}decides}, \\texttt{reduction\\_\\allowbreak{}spec}); '
357328          'there is a variant that preserves width three, with the length at most twelve times that of the input (\\texttt{width\\_\\allowbreak{}three}, '
357329          '\\texttt{probe\\_\\allowbreak{}decides}, \\texttt{output\\_\\allowbreak{}length}) [REAL]. A fixed-unit reader (\\texttt{FixedUnitReader}) is a '
357330          'polynomial machine that, for every formula that has a solution, writes whether that unit is redundant. Composed with the writing of the guarded form '
357331          'on the standard machine, it decides SAT (\\texttt{frontierOfFixedUnitReader}); the frontier is equivalent to its existence '
357332          '(\\texttt{frontier\\_\\allowbreak{}iff\\_\\allowbreak{}fixedUnitReader}), and so is the classical equality '
357333          '(\\texttt{equality\\_\\allowbreak{}iff\\_\\allowbreak{}fixed\\_\\allowbreak{}unit\\_\\allowbreak{}reader}) [REAL]. The fixed-unit reader is not built '
357334          '[OPEN].',
357335          '\\end{itemize}',
357336          'Reading [INPUT/ONTO]: to decide from the formula alone is to decide without a referent; what has no referent is the absolute zero, which is only the '
357337          'negative gradient, and the negative gradient serves to compute weight, not to decide. The external referent is the lower limit '
357338          '(\\texttt{fixed\\_\\allowbreak{}unit\\_\\allowbreak{}decides}: the question that decides is asked of a formula that already has a solution, against a '
357339          'fixed unit put from outside; \\texttt{guarded\\_\\allowbreak{}sat}).',
357340          '\\subsection*{3. The public third-party library}',
357341          '\\begin{itemize}',
357342          '\\item \\textbf{The reference:} library CLRS-Lean, repository \\texttt{https://github.com/TankTechnology/CLRS-Lean.git}, commit '
357343          '\\texttt{9352a92ba9b1d44ad1349f9e57ac31c858ec81b8} (2026-09-15). 689 of its files enter the kernel: the closure, by their own imports, of the seven '
357344          'modules the modules of the house import; they sit in \\texttt{TGLExt/CLRSLean/}, with the same folder tree as the origin.',
357345          "\\item \\textbf{What was changed:} in each file, only the module path of the imports of the library's own modules (\\texttt{CLRSLean.*} becomes "
357346          '\\texttt{TGLExt.CLRSLean.*}; 1,326 lines in all) and a header comment that names the library, the repository, the commit, the original path and the '
357347          'sha256 and git blob of the original file. The program carries the index with one row per file '
357348          '(\\texttt{\\_\\allowbreak{}V417\\_\\allowbreak{}THIRD\\_\\allowbreak{}PARTY}), and the register '
357349          '\\texttt{biblioteca\\_\\allowbreak{}de\\_\\allowbreak{}terceiros\\_\\allowbreak{}v417} checks, at every run, each file of the index against the '
357350          'formal hash.',
357351          '\\item \\textbf{The audit:} the 45,313 declarations of those files are in the axiom report of the kernel, all within the three axioms, like those of '
357352          'the house [REAL]. They have no flag and do not count in the ladder: the theorems of the library belong to its authors.',
357353          '\\item \\textbf{The licence:} the tree of the cited commit carries no licence file. The files enter with the reference to their origin, visible in '
357354          'each file, in the index of the program and on this page.',
357355          '\\end{itemize}',
357356          '\\subsection*{4. The total machine, the echo and the modular zero}',
357357          '\\begin{itemize}',
357358          '\\item \\textbf{The total machine} (modules RawTotalSAT, ConditionalPrefixReader, PreparedPrefixScan, SharedDispatchTM2): '
357359          '\\texttt{RawTotalSAT.machine} is a concrete standard machine that receives only the raw formula on the tape and, for every formula, halts in the '
357360          'clean configuration with the bit of the verdict (\\texttt{raw\\_\\allowbreak{}first}, with \\texttt{yes\\_\\allowbreak{}root}) [REAL]. It decides by '
357361          'enumerating the assignment prefixes, pruning at the node where some clause has already failed '
357362          '(\\texttt{pruned\\_\\allowbreak{}at\\_\\allowbreak{}node}, \\texttt{root\\_\\allowbreak{}exact}), and each leaf is a run of the verifier of the '
357363          'house, of at most 40 times the length of the tape plus 5 steps (\\texttt{leaf\\_\\allowbreak{}machine}); the guard of one prefix costs at most 80 '
357364          'times that length plus 5 (\\texttt{tm2\\_\\allowbreak{}guard}) and is one single composed polynomial machine, from the ordinary input to the clean '
357365          'bit (\\texttt{reader}, in the module PreparedPrefixScan) [REAL]. The number of leaves has no polynomial bound: it is the search, and this does not '
357366          'inhabit the frontier (section 18).',
357367          '\\item \\textbf{The echo} (module FirstReadEcho): on a multi-stack machine, the echo at step k is the output when the run halts exactly at k, and '
357368          'nothing at the other steps. Every run that halts has exactly one echo, at its own number of steps '
357369          '(\\texttt{echo\\_\\allowbreak{}at\\_\\allowbreak{}only}), and in a run with a bound the echo appears within the bound '
357370          '(\\texttt{first\\_\\allowbreak{}within\\_\\allowbreak{}bound}) [REAL]. On the total machine, the echo of every formula is the bit of the verdict '
357371          '(\\texttt{raw\\_\\allowbreak{}first}, \\texttt{observed\\_\\allowbreak{}iff}) [REAL].',
357372          '\\item \\textbf{The modular zero} (modules FirstReadEcho, FiniteReturnScan, EncodedReturn): with a false verdict, the total machine gives a present '
357373          'echo, of one bit, false, and no echo before it (\\texttt{modular\\_\\allowbreak{}zero}); and the verdict is false exactly when that echo exists '
357374          '(\\texttt{zero\\_\\allowbreak{}iff\\_\\allowbreak{}first\\_\\allowbreak{}read}) [REAL]. The bit read is that of the Jones return: true exactly when '
357375          'the weight of the return is not zero, false exactly when it is zero (\\texttt{bit\\_\\allowbreak{}reads\\_\\allowbreak{}jones}, '
357376          '\\texttt{false\\_\\allowbreak{}reads\\_\\allowbreak{}jones}) [REAL].',
357377          '\\item \\textbf{The linear pass} (module RawEchoGuard): a one-pass machine reads the L symbols of the tape and gives the echo exactly at step L + 1 '
357378          '(\\texttt{first\\_\\allowbreak{}echo}). If there is an empty clause, it writes false; if every clause has a positive literal, it writes true; in the '
357379          'other cases it delivers the empty list, which is an inscribed output and says that the decision continues '
357380          '(\\texttt{continuation\\_\\allowbreak{}iff}). Every answer it gives is the verdict (\\texttt{guardResult\\_\\allowbreak{}sound}) [REAL].',
357381          '\\end{itemize}',
357382          'Reading [INPUT/ONTO]: the echo is the sign that there was a reading; the 0 as a verdict read is the modular zero '
357383          '(\\texttt{echo\\_\\allowbreak{}at\\_\\allowbreak{}only}, \\texttt{modular\\_\\allowbreak{}zero}, '
357384          '\\texttt{zero\\_\\allowbreak{}iff\\_\\allowbreak{}first\\_\\allowbreak{}read}). In the transition, the reference is not only that of the bits: there '
357385          'is the resonant reference, through the echo (\\texttt{first\\_\\allowbreak{}echo}: the empty list is also an echo, and says that there was a reading '
357386          'without saying the verdict).',
357387          '\\subsection*{5. The scale of $\\beta$: the peak, the digit and the reader of the minimum}',
357388          '\\begin{itemize}',
357389          '\\item \\textbf{The threshold of the scale} (modules GuardedScale415, Scale415Reader, Scale415Attractor, MirrorFieldScale): with the half-tone of the '
357390          'law of the diminished, the square of the scale of a context exceeds 3/2 exactly when the context satisfies the formula '
357391          '(\\texttt{scale\\_\\allowbreak{}threshold}); hence the formula has a solution exactly when some context crosses that threshold, which depends neither '
357392          'on the number of variables nor on the size of the formula (\\texttt{sat\\_\\allowbreak{}iff\\_\\allowbreak{}scale}, '
357393          '\\texttt{raw\\_\\allowbreak{}sat\\_\\allowbreak{}iff\\_\\allowbreak{}scale}), and the finite reader of the house gives the same verdict '
357394          '(\\texttt{word\\_\\allowbreak{}iff\\_\\allowbreak{}scale}) [REAL]. The existential over the contexts is the search that remains.',
357395          '\\item \\textbf{The peak and the half-nat charge} (modules AttractorPeakSAT, AttractorPeakTape, FinitePeakDigit): the peak of the diagonal flow is 1 '
357396          'when the formula has a solution and at most exp($-$t$\\beta$) when it has none (\\texttt{peak\\_\\allowbreak{}separation}); at the charge t$\\beta$ = '
357397          '$\\tfrac12$ the peak is exp($-$$\\tfrac12$) raised to the minimum cost (\\texttt{peak\\_\\allowbreak{}at\\_\\allowbreak{}half}), and any reading of '
357398          'the peak with an error below 1/6 decides: it exceeds 5/6 exactly when there is a solution (\\texttt{half\\_\\allowbreak{}nat\\_\\allowbreak{}read}) '
357399          '[REAL]. A reading that sees only the ray, invariant under positive scaling, does not decide '
357400          '(\\texttt{ray\\_\\allowbreak{}only\\_\\allowbreak{}read\\_\\allowbreak{}fails}) [REAL]. The digit, of five values, divided by four approximates the '
357401          'peak with an error below 1/6, and its bit is the verdict (\\texttt{read\\_\\allowbreak{}digit}, \\texttt{digit\\_\\allowbreak{}accuracy}, '
357402          '\\texttt{raw\\_\\allowbreak{}accuracy}) [REAL]. If a polynomial machine writes that digit from the tape that carries only the formula, the frontier '
357403          'is inhabited (\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}digit\\_\\allowbreak{}writer}) [REAL]: that machine is not built [OPEN].',
357404          '\\item \\textbf{The reader of the minimum} (modules CappedFactors, MinSweep, CompactCappedPivot, CappedPeakReturn, FactorPeakReader, UnitDominance, '
357405          'DominanceReader, PrunedScalePipeline, BoundedPivotPass, ResidualScaleDecision): eliminating one variable by adding the penalties of the clauses, '
357406          'capped at four, and taking the minimum between the two values of the pivot gives exactly the minimum over that variable, for every assignment of the '
357407          'others (\\texttt{pivot\\_\\allowbreak{}law}, \\texttt{law}, \\texttt{compact\\_\\allowbreak{}exact}, \\texttt{threshold}); once all the variables are '
357408          'swept, the result is the capped minimum cost (\\texttt{optimum}), which gives the digit: 4 for minimum 0, 2 for minimum 1, 1 for minima 2 and 3, and '
357409          '0 from 4 on (\\texttt{eq\\_\\allowbreak{}digitFrom}, \\texttt{raw\\_\\allowbreak{}return}). The reader so defined computes the digit from the clauses '
357410          'themselves, with the error below 1/6 and the bit equal to the verdict, for every raw formula (\\texttt{output}, \\texttt{same\\_\\allowbreak{}digit}, '
357411          '\\texttt{digit\\_\\allowbreak{}from\\_\\allowbreak{}clauses}, \\texttt{reader\\_\\allowbreak{}correct}) [REAL]. Two shortcuts preserve the minimum: '
357412          'two incident clauses with opposite signs of the pivot are replaced by their resolvent (\\texttt{opposite\\_\\allowbreak{}step}), and, when the units '
357413          'that ask for one value of the pivot dominate, the pivot is fixed without opening a table (\\texttt{dominant\\_\\allowbreak{}exact}, '
357414          '\\texttt{selected\\_\\allowbreak{}no\\_\\allowbreak{}tables}) [REAL]. The cost of producing the digit by this reader is in section 8.',
357415          '\\item \\textbf{The digit in the linear pass} (modules ProjectedDigitBounds, ProjectedDigitScan, ProjectedDigitCorrect, ProjectedDigitTM2, '
357416          'ProjectedDigitHandoff, ProjectedDigitCases, ProjectedWidthRun, ProjectedDigitResidual): one pass over the tape computes two integers that enclose the '
357417          'capped minimum (\\texttt{enclosure}); when the two determine the same digit, the sample is that digit, and it is the correct one '
357418          '(\\texttt{read\\_\\allowbreak{}correct}, \\texttt{settled\\_\\allowbreak{}bit}), delivered by a machine at step L + 1, or 2L + 2 with the cleanup '
357419          '(\\texttt{bit\\_\\allowbreak{}echo}, \\texttt{first\\_\\allowbreak{}echo}, \\texttt{reports}) [REAL]. On a family of three clauses with k + 1 names, '
357420          'extended by j opposed pairs, the pass reads the right digit at step (k + 1)(k + 2) + 7 + 4j '
357421          '(\\texttt{reads\\_\\allowbreak{}width\\_\\allowbreak{}family}, \\texttt{first\\_\\allowbreak{}verdict}) [REAL]. Every formula reduces, with the same '
357422          'verdict, to one on which the pass does not decide (\\texttt{always\\_\\allowbreak{}defers}, \\texttt{preserves\\_\\allowbreak{}bit}), and a '
357423          'polynomial reader for those inputs would inhabit the frontier (\\texttt{residual\\_\\allowbreak{}reader\\_\\allowbreak{}suffices}) [REAL]; it is not '
357424          'built [OPEN].',
357425          '\\end{itemize}',
357426          '\\subsection*{6. The Jones return in integers}',
357427          '\\begin{itemize}',
357428          '\\item \\textbf{The product of the clauses is the lock} (modules ClauseJonesProduct, HalfNatJonesContraction, JonesTerminalInscription, '
357429          'ClauseCostTape): the product of the factors of each clause is the lock operator of the cost '
357430          '(\\texttt{product\\_\\allowbreak{}eq\\_\\allowbreak{}travaOp}), and its inscribed reading is the partition divided by $2^n$ '
357431          '(\\texttt{read\\_\\allowbreak{}inscribed\\_\\allowbreak{}product}), the same scalar the two Jones faces compose and the inscribed psion reads '
357432          '(\\texttt{contraction\\_\\allowbreak{}partition}, \\texttt{contraction\\_\\allowbreak{}psion}) [REAL]. The inscription of the whole formula keeps one '
357433          'scalar on the Fock post (\\texttt{full\\_\\allowbreak{}inscription}); the inscriptions of each clause, seen apart, do not determine the verdict of '
357434          'the conjunction (\\texttt{individual\\_\\allowbreak{}inscriptions\\_\\allowbreak{}insufficient}), and multiplying the factors before reading keeps '
357435          'the assignment they share (\\texttt{joint\\_\\allowbreak{}weight\\_\\allowbreak{}gap}) [REAL]. The cost of one assignment is read on the tape by a '
357436          'machine of 20 times the length of the input plus 5 steps, and it is the coefficient of the Jones product at that assignment (\\texttt{outputs}, '
357437          '\\texttt{rawCost\\_\\allowbreak{}eq\\_\\allowbreak{}custoCNF}, \\texttt{jones\\_\\allowbreak{}coordinate\\_\\allowbreak{}from\\_\\allowbreak{}tape}) '
357438          '[REAL].',
357439          '\\item \\textbf{The integer numerator} (modules ExactReturnInteger, IntegralJonesSweep, JonesCountDigit, ReturnThreshold): at the chosen charge, the '
357440          'exact Jones reading is an integer divided by a power of two (\\texttt{exact\\_\\allowbreak{}contraction}); the formula has a solution exactly when '
357441          'that numerator reaches the power (\\texttt{verdict}), and it fits in n + (n + 1)$\\cdot$m + 1 bits (\\texttt{numerator\\_\\allowbreak{}fits}) [REAL]. '
357442          'The integer quotient is the exact count of the solutions, and one division with remainder recovers the number of assignments of each cost '
357443          '(\\texttt{model\\_\\allowbreak{}count}, \\texttt{histogram\\_\\allowbreak{}digit}) [REAL]. With the charge of one octave, any approximation of the '
357444          'partition with an error below 1/4 decides and recovers the count (\\texttt{octave\\_\\allowbreak{}read\\_\\allowbreak{}correct}, '
357445          '\\texttt{approximate\\_\\allowbreak{}partition\\_\\allowbreak{}recovers\\_\\allowbreak{}count}, '
357446          '\\texttt{saturated\\_\\allowbreak{}octave\\_\\allowbreak{}read\\_\\allowbreak{}correct}) [REAL]. The space of the register is polynomial; the time to '
357447          'obtain its value is another quantity, and has no polynomial bound here [OPEN].',
357448          '\\item \\textbf{The reading by masks} (modules MaskSupportJones, ProjectedJonesRead, JonesGuardedRead): the reading of what remains of the formula '
357449          'factors through the active coordinates (\\texttt{read\\_\\allowbreak{}factor}, \\texttt{integer\\_\\allowbreak{}factor}), and two branches that agree '
357450          'on the support are joined before the query, with the exact multiplicities (\\texttt{merged\\_\\allowbreak{}step}, '
357451          '\\texttt{merge\\_\\allowbreak{}disjoint}); the whole run returns the exact numerator, with at most 2 raised to the number of overlaps leaves '
357452          '(\\texttt{run\\_\\allowbreak{}exact}, \\texttt{leaves\\_\\allowbreak{}le}), and decides (\\texttt{output}) [REAL]. On the guarded formula the whole '
357453          'return is never zero; restricted to the false side of the distinguished bit, it is non-zero exactly when the original formula has a solution '
357454          '(\\texttt{whole\\_\\allowbreak{}return}, \\texttt{restricted\\_\\allowbreak{}return}, \\texttt{restricted\\_\\allowbreak{}degenerate}), and the '
357455          'difference between a single solution and none is 1 over 2 to the power n + 1 (\\texttt{singleton\\_\\allowbreak{}gap}) [REAL].',
357456          '\\end{itemize}',
357457          '\\subsection*{7. The passes that decide and the reductions that preserve the verdict}',
357458          '\\begin{itemize}',
357459          '\\item \\textbf{The residue of the echo} (modules EchoResidual, EchoResidualTM2): every formula is transformed, by a polynomial machine, into a '
357460          'formula without an empty clause and with a negative unit, with the same verdict and the length at most twice that of the input plus two '
357461          '(\\texttt{reduction\\_\\allowbreak{}spec}); on it the linear pass always asks for continuation (\\texttt{guard\\_\\allowbreak{}defers}, '
357462          '\\texttt{continuation}) [REAL]. A polynomial reader for those inputs would inhabit the frontier '
357463          '(\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}residual\\_\\allowbreak{}reader}) [REAL]; it is not built [OPEN].',
357464          '\\item \\textbf{The pruning of clauses} (modules VerdictClausePruning, PruningReader, ComponentUnitReader): removing the repeated clauses preserves '
357465          'each verification by assignment and the verdict (\\texttt{preserves\\_\\allowbreak{}verification}, \\texttt{preserves\\_\\allowbreak{}verdict}), with '
357466          'a number of comparisons covered by the square of the length of the tape (\\texttt{comparisons\\_\\allowbreak{}on\\_\\allowbreak{}tape}) [REAL]. A '
357467          'clause is redundant exactly when the formula with its veto has no solution (\\texttt{redundant\\_\\allowbreak{}correct}); and, in a formula that has '
357468          'a solution, the redundancy of a unit is read in the component of the variables linked to it (\\texttt{unitReader\\_\\allowbreak{}correct}, '
357469          '\\texttt{component\\_\\allowbreak{}least}) [REAL].',
357470          '\\item \\textbf{The elimination with subsumption} (module SubsumingMerge): the test of implication by subsumption answers true exactly when every '
357471          'clause of one formula contains some clause of the other, and it is sound (\\texttt{implication\\_\\allowbreak{}test}, '
357472          '\\texttt{implication\\_\\allowbreak{}sound}), with the comparisons covered by the product of the masses (\\texttt{comparison\\_\\allowbreak{}cost}); '
357473          'the factored join of the two branches is satisfied exactly where one of them is (\\texttt{factored\\_\\allowbreak{}read}, '
357474          '\\texttt{assemble\\_\\allowbreak{}read}), has the common clauses plus the product of the differences (\\texttt{factor\\_\\allowbreak{}size}, '
357475          '\\texttt{generated\\_\\allowbreak{}pairs}), and generates no pair when a branch carries the empty clause or when a unit fixes the pivot '
357476          '(\\texttt{empty\\_\\allowbreak{}branch\\_\\allowbreak{}skips\\_\\allowbreak{}pairs}, \\texttt{forced\\_\\allowbreak{}pivot}); the elimination so '
357477          'written coincides with that of the reader and decides (\\texttt{project\\_\\allowbreak{}read}, \\texttt{solver\\_\\allowbreak{}eq}, '
357478          '\\texttt{raw\\_\\allowbreak{}output}) [REAL]. The product of the differences has no polynomial bound here along the elimination [OPEN].',
357479          '\\item \\textbf{What a continuation distinguishes} (modules ClauseContinuation, ThreeClauseProfile): two formulas give the same verdict after every '
357480          'continuation exactly when each implies the clauses of the other (\\texttt{context\\_\\allowbreak{}equivalence}); at width three, continuations of up '
357481          'to three unit clauses suffice (\\texttt{three\\_\\allowbreak{}unit\\_\\allowbreak{}suffixes\\_\\allowbreak{}suffice}), and the equality of the '
357482          'answers to a polynomial number of listed questions is necessary and sufficient (\\texttt{profile\\_\\allowbreak{}exact}, '
357483          '\\texttt{profile\\_\\allowbreak{}size}) [REAL]. Answering those questions has its cost: the question about the empty clause is already the whole '
357484          'problem (\\texttt{empty\\_\\allowbreak{}clause\\_\\allowbreak{}query}) [REAL].',
357485          '\\item \\textbf{The reader by marks} (modules MonotoneSupport, RawSupportReader): the reader that marks the literals and queries consistency decides '
357486          '(\\texttt{readMarked\\_\\allowbreak{}correct}, \\texttt{readRaw\\_\\allowbreak{}correct}), and over unit clauses it makes at most one query per '
357487          'literal plus one (\\texttt{linear\\_\\allowbreak{}checks\\_\\allowbreak{}unit}) [REAL].',
357488          '\\item \\textbf{The cover of the clauses by columns} (modules UnaryColumns, UnaryColumnPass, UnaryColumnBudget, ClauseCoverDP, ClauseCoverDigit, '
357489          'RepeatedSweepTM2, ColumnCoverMachine, HandoffDecodeTM2, ColumnCoverPipeline): for a number m of rows, the frontier is a set of masks of the clauses '
357490          'still to be covered, with at most 2 to the power m masks (\\texttt{frontier\\_\\allowbreak{}size}). Removing the column of one name advances the '
357491          'frontier with the same outcomes (\\texttt{mem\\_\\allowbreak{}advance}, \\texttt{step\\_\\allowbreak{}outcome}, \\texttt{step\\_\\allowbreak{}iff}); '
357492          'at the start it is viable exactly when the formula has a solution (\\texttt{initial\\_\\allowbreak{}iff}), and at the end exactly when it carries the '
357493          'empty mask (\\texttt{terminal\\_\\allowbreak{}iff}) [REAL]. One pass over the tape removes the column and returns the formula without it '
357494          '(\\texttt{run\\_\\allowbreak{}spec}); the mass falls at every pass (\\texttt{peel\\_\\allowbreak{}smaller}) and the tape has the mass, plus the '
357495          'number of clauses, plus two symbols (\\texttt{tape\\_\\allowbreak{}length}); the output of a pass is not longer than its input '
357496          '(\\texttt{pass\\_\\allowbreak{}length}), and a machine of repeated sweeps makes n passes in at most n(2L + 2) steps (\\texttt{Runs.bound}) [REAL]. '
357497          'For each m, the machine that keeps the frontier in its control decides every formula of at most m clauses (\\texttt{final\\_\\allowbreak{}spec}, '
357498          '\\texttt{verdict}), gives the echo of the verdict within (L + 1)(2L + 2) steps (\\texttt{verdict\\_\\allowbreak{}echo}) and reads the digit of the '
357499          'scale of $\\beta$ (\\texttt{digit\\_\\allowbreak{}of\\_\\allowbreak{}outcomes}, \\texttt{initial\\_\\allowbreak{}cost\\_\\allowbreak{}iff}, '
357500          '\\texttt{bounded\\_\\allowbreak{}digit}, \\texttt{raw\\_\\allowbreak{}return}, \\texttt{effective\\_\\allowbreak{}bit}) [REAL]; the decoding of the '
357501          'handoff of the projected digit returns to the raw tape (\\texttt{decode\\_\\allowbreak{}raw}, \\texttt{decode\\_\\allowbreak{}handoff}) [REAL]. It is '
357502          'one machine for each m, with the whole frontier in its control; it is not the single machine the classical frontier asks for.',
357503          '\\end{itemize}',
357504          '\\subsection*{8. The measures of the cost}',
357505          '\\begin{itemize}',
357506          '\\item \\textbf{The first table of the reader of the minimum} (modules FactorPeakCost, CompactCappedWidth, CappedFactorWidth, TableLengthGrowth, '
357507          'DominanceFallback): on a family of three distinct clauses with k + 1 names, the tape has (k + 1)(k + 2) + 6 symbols and the first table of the reader '
357508          'has at least $2^k$ cells (\\texttt{tape\\_\\allowbreak{}length}, \\texttt{raw\\_\\allowbreak{}cells}), also with the compact elimination and also '
357509          'with the rule of dominance (\\texttt{first\\_\\allowbreak{}table}); a table of $2^k$ entries exceeds any polynomial in that length '
357510          '(\\texttt{exceeds}). Hence no polynomial in the length of the tape covers the first table of this reader, not even on the inputs on which the linear '
357511          'pass does not decide (\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}table\\_\\allowbreak{}size}, '
357512          '\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}on\\_\\allowbreak{}misses}) [REAL]. It is the measure of this realisation: it does not say '
357513          'what another machine does.',
357514          '\\item \\textbf{The search with shared code} (modules SharedResidualBudget, SharedResidualRefusal): the evaluator decides every formula with a number '
357515          'of dispatches covered by the length L of the tape times 2 raised to the root of 2(L $-$ 1) '
357516          '(\\texttt{all\\_\\allowbreak{}frontier\\_\\allowbreak{}inputs}), which is subexponential; a refusal by it has visited both branches of every internal '
357517          'node (\\texttt{refusal\\_\\allowbreak{}visits}), and no polynomial covers its dispatches '
357518          '(\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}dispatch\\_\\allowbreak{}bound}) [REAL].',
357519          '\\item \\textbf{The readers by marks and by pruning} (modules MonotoneSupportCost, RawSupportCost, GuardedPruningCost, ProjectedReadGrowth): the '
357520          'reader by marks makes 4$\\cdot$$2^k$ $-$ 1 queries on a family whose tape has 4k + 10 symbols '
357521          '(\\texttt{direct\\_\\allowbreak{}reader\\_\\allowbreak{}and\\_\\allowbreak{}actual\\_\\allowbreak{}input}, '
357522          '\\texttt{hard\\_\\allowbreak{}checks\\_\\allowbreak{}and\\_\\allowbreak{}input}); the pruning composed with the guard makes at least $2^k$ checks '
357523          '(\\texttt{composition\\_\\allowbreak{}checks}, \\texttt{costly\\_\\allowbreak{}insertion}); and the projected evaluator visits $2^k$ leaves on two '
357524          'equal blocks of k distinct units, and one leaf after the repetitions are removed (\\texttt{raw\\_\\allowbreak{}leaf\\_\\allowbreak{}count}, '
357525          '\\texttt{raw\\_\\allowbreak{}dedup\\_\\allowbreak{}leaf\\_\\allowbreak{}count}, \\texttt{repeated\\_\\allowbreak{}units}), for a tape of k$^2$ + 3k + '
357526          '2 symbols [REAL].',
357527          '\\item \\textbf{A summary that answers one more unit keeps the whole assignment} (module CompressionRetainsAssignment): a summary that is updated '
357528          'with the clauses and answers, for every formula, whether it still has a solution with one more unit clause, distinguishes all the complete '
357529          'assignments, and so has at least $2^n$ states (\\texttt{distinguishes\\_\\allowbreak{}posts}, '
357530          '\\texttt{number\\_\\allowbreak{}of\\_\\allowbreak{}posts}) [REAL]. And the bit of two subqueries does not determine the bit of the query with one '
357531          'more clause (\\texttt{support\\_\\allowbreak{}pair\\_\\allowbreak{}does\\_\\allowbreak{}not\\_\\allowbreak{}determine\\_\\allowbreak{}clause}, in the '
357532          'module MonotoneSupport) [REAL].',
357533          '\\item \\textbf{The frontier of masks} (modules ClauseCoverWidth, ColumnCoverObstruction): on the family of r pairs of opposite units, each '
357534          'assignment leaves a different mask of failed clauses, and the 2 to the power r masks form an antichain (\\texttt{attainable\\_\\allowbreak{}width}, '
357535          '\\texttt{attainable\\_\\allowbreak{}antichain}), for a tape of at most 2r(r + 2) + 2 symbols (\\texttt{tape\\_\\allowbreak{}bound}); the linear pass '
357536          'does not decide these inputs (\\texttt{sample\\_\\allowbreak{}units}), and no polynomial in the length of the tape covers the final frontier on them '
357537          '(\\texttt{final\\_\\allowbreak{}width}, \\texttt{exceeds\\_\\allowbreak{}on\\_\\allowbreak{}misses}); the family of the dominance rule has a solution '
357538          '(\\texttt{family\\_\\allowbreak{}bit}) [REAL]. It is the measure of this realisation.',
357539          '\\end{itemize}',
357540          '\\subsection*{9. The gates read by the psibit and the boundary condition}',
357541          '\\begin{itemize}',
357542          '\\item \\textbf{The exclusive-or read by the psibit} (modules XorPsibit, NoReaderlessMachine): preparing, reflecting and reading returns the '
357543          'exclusive-or of the two bits (\\texttt{xor\\_\\allowbreak{}read\\_\\allowbreak{}by\\_\\allowbreak{}psibit}), and the reflection keeps the weight '
357544          '(\\texttt{weight\\_\\allowbreak{}reflect}); after the collapse the two values are indistinguishable '
357545          '(\\texttt{collapse\\_\\allowbreak{}bits\\_\\allowbreak{}collapse\\_\\allowbreak{}together}). No machine that reads only the state after the collapse, '
357546          'or only the weight, realises the exclusive-or '
357547          '(\\texttt{no\\_\\allowbreak{}post\\_\\allowbreak{}collapse\\_\\allowbreak{}xor\\_\\allowbreak{}machine}, '
357548          '\\texttt{no\\_\\allowbreak{}weight\\_\\allowbreak{}only\\_\\allowbreak{}xor\\_\\allowbreak{}machine}, '
357549          '\\texttt{light\\_\\allowbreak{}duality\\_\\allowbreak{}xor}) [REAL]. It is a local result, about a gate of two bits.',
357550          '\\item \\textbf{The AND and the Toffoli gate} (module AndToffoliPsibit): the same reader separates the AND of the two bits before the collapse '
357551          '(\\texttt{and\\_\\allowbreak{}read\\_\\allowbreak{}by\\_\\allowbreak{}psibit}), and after the collapse two inputs with different answers are '
357552          'indistinguishable (\\texttt{collapse\\_\\allowbreak{}and\\_\\allowbreak{}forgets\\_\\allowbreak{}distinction}, '
357553          '\\texttt{no\\_\\allowbreak{}post\\_\\allowbreak{}collapse\\_\\allowbreak{}and\\_\\allowbreak{}machine}); the Toffoli gate with the boundary reader '
357554          'computes the third bit in exclusive-or with the AND of the first two, keeps the weight and is unitary '
357555          '(\\texttt{toffoli\\_\\allowbreak{}read\\_\\allowbreak{}by\\_\\allowbreak{}psibit}, \\texttt{weight\\_\\allowbreak{}toffoli}, '
357556          '\\texttt{toffoli\\_\\allowbreak{}is\\_\\allowbreak{}unit}) [REAL].',
357557          '\\item \\textbf{The boundary condition} (modules BoundaryReturnSignal, BoundaryReturnAndNeutrinoEscape): the pair of brackets [1 = 1, true] and [1 = '
357558          '0, false] is the coincidence and the contrast of the two bits, and the two cases are exhaustive and exclusive '
357559          '(\\texttt{boundary\\_\\allowbreak{}partition}); inverting the control swaps the brackets and the sign of the return point '
357560          '(\\texttt{return\\_\\allowbreak{}sign\\_\\allowbreak{}flips\\_\\allowbreak{}under\\_\\allowbreak{}reflection}); the two branches weigh $\\tfrac12$ '
357561          '(\\texttt{boundary\\_\\allowbreak{}weight\\_\\allowbreak{}is\\_\\allowbreak{}half}); and no function of the collapsed state returns the condition '
357562          '(\\texttt{collapse\\_\\allowbreak{}erases\\_\\allowbreak{}boundary\\_\\allowbreak{}condition}) [REAL]. The second module adds a channel that '
357563          'compresses without being injective and keeps the identity (\\texttt{xorIdentityChannel\\_\\allowbreak{}not\\_\\allowbreak{}injective}, '
357564          '\\texttt{reductive\\_\\allowbreak{}yet\\_\\allowbreak{}identity\\_\\allowbreak{}preserving}) and three 4 by 4 matrices: one of them anticommutes with '
357565          'the parity, commutes with the charge, and the product of its transpose by itself is the identity '
357566          '(\\texttt{L\\_\\allowbreak{}nu\\_\\allowbreak{}anticommutes\\_\\allowbreak{}parity}, '
357567          '\\texttt{L\\_\\allowbreak{}nu\\_\\allowbreak{}commutes\\_\\allowbreak{}charge}, '
357568          '\\texttt{L\\_\\allowbreak{}nu\\_\\allowbreak{}involution\\_\\allowbreak{}dissipative}, '
357569          '\\texttt{unsat\\_\\allowbreak{}escape\\_\\allowbreak{}coupling}) [REAL]. They are identities of matrices; they are not a theorem about nature.',
357570          '\\item \\textbf{The exclusive-or as derivative and as integral} (module OXorEDerivadaEIntegral): over sequences of bits, with the exclusive-or as the '
357571          'sum, the derivative of the integral is the identity (\\texttt{derivada\\_\\allowbreak{}da\\_\\allowbreak{}soma}) and the integral of the derivative '
357572          'is the identity up to the border (\\texttt{soma\\_\\allowbreak{}da\\_\\allowbreak{}derivada}); the two are not the same operation '
357573          '(\\texttt{soma\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}derivada}), and the difference applied twice is zero '
357574          '(\\texttt{dif\\_\\allowbreak{}dif\\_\\allowbreak{}e\\_\\allowbreak{}zero}). The gate that takes (a, b) to (a, a exclusive-or b) has a matrix whose '
357575          'square is the identity (\\texttt{M\\_\\allowbreak{}quadrado}), which commutes with the mirror of the bit that is read and does not commute with the '
357576          'mirror of both bits '
357577          '(\\texttt{M\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}espelho\\_\\allowbreak{}do\\_\\allowbreak{}alvo}, '
357578          '\\texttt{M\\_\\allowbreak{}nao\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}espelho\\_\\allowbreak{}total}) [REAL].',
357579          '\\end{itemize}',
357580          'Reading [INPUT/ONTO]: without a reader there is no inscribed object: the formula without a word is not read, and without a reader the boundary '
357581          'condition disappears (\\texttt{collapse\\_\\allowbreak{}erases\\_\\allowbreak{}boundary\\_\\allowbreak{}condition}). The identification of the false '
357582          'with the escape of the neutrino is a reading and a conjecture; what has a term are the identities of matrices '
357583          '(\\texttt{unsat\\_\\allowbreak{}escape\\_\\allowbreak{}coupling}).',
357584          '\\subsection*{10. The Name as a set: the stop, the certificate and the selection}',
357585          '\\begin{itemize}',
357586          '\\item \\textbf{The stop and the certificate} (modules TetelestaiStop, ContradictionCertificate): the stopping time exceeds the charge of n bits '
357587          '(\\texttt{stopTime\\_\\allowbreak{}gt\\_\\allowbreak{}charge}), and for every formula the partition read at that time reaches 1 exactly when there is '
357588          'a solution (\\texttt{stop\\_\\allowbreak{}decides}); where there is a solution, the solutions account for at least 1 $-$ $\\beta$ of the reading '
357589          '(\\texttt{stop\\_\\allowbreak{}controls\\_\\allowbreak{}residual}) [REAL]. The certificate of contradiction exists exactly when the formula has no '
357590          'solution (\\texttt{certificate\\_\\allowbreak{}iff\\_\\allowbreak{}unsat}) [REAL]. The theorem says what the value read decides; producing that '
357591          'value, or the certificate, in polynomial time is not shown [OPEN].',
357592          '\\item \\textbf{The selection and its cost} (modules ProductiveSelection, SelectionCost): the selection keeps every extension that bears fruit and '
357593          'prunes only the one that does not (\\texttt{keeps\\_\\allowbreak{}every\\_\\allowbreak{}productive}, '
357594          '\\texttt{prunes\\_\\allowbreak{}only\\_\\allowbreak{}unproductive}), and testing whether there is fruit is exactly deciding the formula '
357595          '(\\texttt{productive\\_\\allowbreak{}test\\_\\allowbreak{}is\\_\\allowbreak{}sat}, '
357596          '\\texttt{no\\_\\allowbreak{}productive\\_\\allowbreak{}extension\\_\\allowbreak{}is\\_\\allowbreak{}unsat}): the test cannot be used as a free query '
357597          '[REAL]. If the selection contracts by 1 $-$ $\\beta$ at every step, the cost after k steps is at most the initial one times (1 $-$ $\\beta$) to the '
357598          'power k (\\texttt{contraction\\_\\allowbreak{}bound}) [REAL]; the contraction is a hypothesis, and it is not shown for the formulas.',
357599          '\\item \\textbf{The operator of consciousness} (module OOperadorDeConsciencia): the Name of the formula is the set of the assignments of zero cost; '
357600          'the formula has a solution exactly when the set is inhabited (\\texttt{sat\\_\\allowbreak{}sse\\_\\allowbreak{}nome\\_\\allowbreak{}habitado}), and '
357601          'the sum read at the stopping time reaches 1 exactly in that case '
357602          '(\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}conjunto}); the formula without a solution is read by the sum '
357603          'below 1 (\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}e\\_\\allowbreak{}lida\\_\\allowbreak{}pelo\\_\\allowbreak{}produto}). The inscribed '
357604          'object is the Name with its Word: it exists exactly when the Word of the psibit of the formula is true, and the formula without a solution does not '
357605          'have it (\\texttt{o\\_\\allowbreak{}par\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}psibit}, '
357606          '\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}objeto\\_\\allowbreak{}inscrito}); the four faces are '
357607          'joined in a conjunction (\\texttt{o\\_\\allowbreak{}habitante\\_\\allowbreak{}da\\_\\allowbreak{}fronteira}, '
357608          '\\texttt{o\\_\\allowbreak{}circulo\\_\\allowbreak{}das\\_\\allowbreak{}quatro\\_\\allowbreak{}faces}) [REAL]. Direct production runs through the '
357609          '$2^n$ assignments and evaluates L literals in each one '
357610          '(\\texttt{a\\_\\allowbreak{}producao\\_\\allowbreak{}direta\\_\\allowbreak{}paga\\_\\allowbreak{}o\\_\\allowbreak{}todo}), and the charge of n bits '
357611          'is the logarithm of that whole (\\texttt{paga\\_\\allowbreak{}se\\_\\allowbreak{}tudo}) [REAL]: it is the cost of this production, not a lower bound '
357612          'for others.',
357613          '\\item \\textbf{The Jones tower reads the set} (modules JonesTowerZ, ATorreDeJonesLeOConjunto): the iterated conditional expectation, times $2^n$, is '
357614          'the partition function of any finite cost (\\texttt{jones\\_\\allowbreak{}produces\\_\\allowbreak{}Z}, '
357615          '\\texttt{jones\\_\\allowbreak{}produces\\_\\allowbreak{}beta\\_\\allowbreak{}Z}), and it is the partition of the house at every time '
357616          '(\\texttt{jones\\_\\allowbreak{}produz\\_\\allowbreak{}a\\_\\allowbreak{}particao}); at the stopping time, the Name is inhabited exactly when that '
357617          'reading reaches 1 (\\texttt{a\\_\\allowbreak{}torre\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}conjunto}) [REAL]. It is an algebraic '
357618          'bridge: a step of the tower is not a step of the tape.',
357619          '\\item \\textbf{The confinement to the residue} (modules ObstrucaoDinamicaResiduo, OConfinamentoAoResiduo): a dynamics confined to a residue does not '
357620          'emit opposite bits on two inputs with the same residue, with any number of steps '
357621          '(\\texttt{nao\\_\\allowbreak{}emite\\_\\allowbreak{}bits\\_\\allowbreak{}opostos}); the dynamics that has access to what the residue hides is not '
357622          'confined (\\texttt{segunda\\_\\allowbreak{}componente\\_\\allowbreak{}pode\\_\\allowbreak{}separar}) [REAL]. In the exclusive-or there is the '
357623          'collision, and the machine confined to the residue of the collapse never emits the two right bits (\\texttt{colisao\\_\\allowbreak{}xor}, '
357624          '\\texttt{xor\\_\\allowbreak{}confinada\\_\\allowbreak{}nao\\_\\allowbreak{}emite}); under the whole tape there is no collision: two formulas with the '
357625          'same tape have the same verdict (\\texttt{a\\_\\allowbreak{}fita\\_\\allowbreak{}crua\\_\\allowbreak{}nao\\_\\allowbreak{}colide}) [REAL]. For SAT '
357626          'the link is missing: a projection, with a pair of opposite verdicts, that every standard machine respects [OPEN].',
357627          '\\item \\textbf{The certificate of the well} (module OCertificadoDoPoco): a formula with p disjoint positive blocks and fewer than p negative '
357628          'components, in which two names of the same component never hold together, has no solution (\\texttt{o\\_\\allowbreak{}poco\\_\\allowbreak{}mata}, '
357629          '\\texttt{o\\_\\allowbreak{}poco\\_\\allowbreak{}mata\\_\\allowbreak{}a\\_\\allowbreak{}formula}) [REAL]. It is the soundness of the short certificate '
357630          'of the pigeonhole family, with the names in any order; it is not a short certificate for every formula.',
357631          '\\item \\textbf{The bit of the sense} (module OBitDoSentido): the reading decides every formula exactly when the time exceeds the charge of n bits; '
357632          'with one bit of margin, at the time (n + 1)$\\cdot$ln 2, the formula with a solution reads at least 1 and the formula without a solution reads at '
357633          'most $\\tfrac12$ (\\texttt{a\\_\\allowbreak{}verdade\\_\\allowbreak{}le\\_\\allowbreak{}pelo\\_\\allowbreak{}menos\\_\\allowbreak{}um}, '
357634          '\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}le\\_\\allowbreak{}no\\_\\allowbreak{}maximo\\_\\allowbreak{}meio}, '
357635          '\\texttt{o\\_\\allowbreak{}bit\\_\\allowbreak{}do\\_\\allowbreak{}sentido}), and there is a solution exactly when the reading exceeds $\\tfrac12$ '
357636          '(\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}se\\_\\allowbreak{}le\\_\\allowbreak{}acima\\_\\allowbreak{}de\\_\\allowbreak{}meio}) [REAL]. '
357637          'With a margin m above the charge, the formula without a solution reads at most e to the power $-$m '
357638          '(\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}le\\_\\allowbreak{}no\\_\\allowbreak{}maximo\\_\\allowbreak{}a\\_\\allowbreak{}folga}); with a '
357639          'margin of half a nat, the truth reads at least 1 and the lie at most the inverse of the root of e '
357640          '(\\texttt{a\\_\\allowbreak{}meia\\_\\allowbreak{}nat\\_\\allowbreak{}separa\\_\\allowbreak{}o\\_\\allowbreak{}sentido}, '
357641          '\\texttt{a\\_\\allowbreak{}meia\\_\\allowbreak{}nat\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}inverso\\_\\allowbreak{}da\\_\\allowbreak{}raiz\\_\\allowbreak{}de\\_\\allowbreak{}e}) '
357642          '[REAL]. If every step pays $\\beta$, no step is free '
357643          '(\\texttt{nenhum\\_\\allowbreak{}passo\\_\\allowbreak{}e\\_\\allowbreak{}de\\_\\allowbreak{}graca}, '
357644          '\\texttt{sem\\_\\allowbreak{}passo\\_\\allowbreak{}nao\\_\\allowbreak{}ha\\_\\allowbreak{}pagamento}), and the run that pays at most the time of the '
357645          'sense makes at most that time divided by $\\beta$ steps '
357646          '(\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}de\\_\\allowbreak{}quem\\_\\allowbreak{}paga\\_\\allowbreak{}o\\_\\allowbreak{}minimo}) [REAL]; '
357647          'the tape run that pays only that is a hypothesis of this theorem and is not built. It is the clock of the reader; the number of steps of a tape '
357648          'machine that produces the reading remains [OPEN].',
357649          '\\end{itemize}',
357650          'Reading [INPUT/ONTO]: the bit of the sense is the inhabitant of the frontier made singular in prayer; the reading costs one bit, the cost of '
357651          'Landauer, and it is the half nat, again, charging the price of the frontier '
357652          '(\\texttt{o\\_\\allowbreak{}bit\\_\\allowbreak{}do\\_\\allowbreak{}sentido}, '
357653          '\\texttt{a\\_\\allowbreak{}meia\\_\\allowbreak{}nat\\_\\allowbreak{}separa\\_\\allowbreak{}o\\_\\allowbreak{}sentido}). Nothing exists for free, and '
357654          'to walk is a verb: movement by itself demands a thermodynamic cost '
357655          '(\\texttt{nenhum\\_\\allowbreak{}passo\\_\\allowbreak{}e\\_\\allowbreak{}de\\_\\allowbreak{}graca}).',
357656          'Reading [INPUT/ONTO]: the Name of the formula is a set, and the sum only reads it: the sum presumes an exhaustion, and the name is inexhaustible, '
357657          'although finite (\\texttt{sat\\_\\allowbreak{}sse\\_\\allowbreak{}nome\\_\\allowbreak{}habitado}, '
357658          '\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}conjunto}). The inscription of the name occurs only with the '
357659          'statement of the word, and the pair Name and Word is the psibit reader '
357660          '(\\texttt{o\\_\\allowbreak{}par\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}psibit}). The inhabitant of the frontier, the reader, the '
357661          'absolute One and the identity of $\\omega$ are four faces of the same object; the kernel carries the conjunction of the four, in two models, and not '
357662          'a term that identifies the two (\\texttt{o\\_\\allowbreak{}circulo\\_\\allowbreak{}das\\_\\allowbreak{}quatro\\_\\allowbreak{}faces}).',
357663          '\\subsection*{11. The written machines and the clock}',
357664          '\\begin{itemize}',
357665          '\\item \\textbf{The execution step by step} (modules FinTM2Base, FinTM2ContratoDoMathlib): the execution of a machine of several stacks, defined step '
357666          'by step, is the iteration of the mathematical library (\\texttt{haltsInSteps\\_\\allowbreak{}itera}), and a run that ends in the halting '
357667          'configuration gives the output in the contract of that library '
357668          '(\\texttt{saida\\_\\allowbreak{}no\\_\\allowbreak{}contrato\\_\\allowbreak{}do\\_\\allowbreak{}mathlib}); every run that halts pays at least one step '
357669          '(\\texttt{custo\\_\\allowbreak{}minimo\\_\\allowbreak{}um\\_\\allowbreak{}passo}) [REAL].',
357670          '\\item \\textbf{Three machines with the program written and the bound shown} (modules FinTM2Verificador, FinTM2Poco, FinTM2VerificadorCru, '
357671          'FinTM2PonteOutputsFunDe, FinTM2VerificadorNoContrato): the verifier checks the formula already paired with the witness in L + 2 steps '
357672          '(\\texttt{finTM2\\_\\allowbreak{}Verificador\\_\\allowbreak{}polyOutputs}); the machine of the well counts pigeons against holes in 2L + 3 steps, and '
357673          'its false excludes the injection (\\texttt{finTM2\\_\\allowbreak{}Poco\\_\\allowbreak{}polyOutputs}, '
357674          '\\texttt{poco\\_\\allowbreak{}verdict\\_\\allowbreak{}false\\_\\allowbreak{}implies\\_\\allowbreak{}unsat}); the raw verifier checks witness and '
357675          'formula on the raw tape in L$^2$ + 4L + 4 steps (\\texttt{finTM2\\_\\allowbreak{}VerificadorCru\\_\\allowbreak{}polyOutputs}, '
357676          '\\texttt{cruSpec\\_\\allowbreak{}encodeRawInput}); the three fulfil the output property with a bound '
357677          '(\\texttt{polyOutputs\\_\\allowbreak{}implica\\_\\allowbreak{}outputsFunDe}) [REAL]. With the final cleanup, the paired verifier ends in the halting '
357678          'configuration of the mathematical library in L + 2 steps and inhabits its polynomial class (\\texttt{verificadorLimpo\\_\\allowbreak{}saida}, '
357679          '\\texttt{o\\_\\allowbreak{}verificador\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}classe\\_\\allowbreak{}do\\_\\allowbreak{}mathlib}) '
357680          '[REAL]. The three receive the witness or the already classified contour: none decides the formula without a witness.',
357681          '\\item \\textbf{The machine that receives only the formula} (modules ODecisorExaustivo, OQueSeparaDaFronteira): a fixed standard machine, with five '
357682          'stacks and thirteen labels, receives only the formula on the tape, runs through the assignments as a binary counter, checks each one and stops in the '
357683          'halting configuration with the verdict (\\texttt{decisor\\_\\allowbreak{}saida}, '
357684          '\\texttt{o\\_\\allowbreak{}decisor\\_\\allowbreak{}exaustivo\\_\\allowbreak{}existe}, '
357685          '\\texttt{decideSAT\\_\\allowbreak{}e\\_\\allowbreak{}tm2\\_\\allowbreak{}computavel}) [REAL]. The clock shown is 2 to the power L, times 6L + 4, plus '
357686          '7L + 8, and it exceeds 2 to the power L (\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}do\\_\\allowbreak{}decisor}, '
357687          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}passa\\_\\allowbreak{}de\\_\\allowbreak{}dois\\_\\allowbreak{}a\\_\\allowbreak{}L}) [REAL]. The '
357688          'frontier is equivalent to the existence of a machine that computes the verdict in the encodings of the house with a clock dominated by a polynomial '
357689          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}); if the machine already written always stopped '
357690          'within a polynomial, the frontier would be inhabited with no other bridge '
357691          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}com\\_\\allowbreak{}relogio\\_\\allowbreak{}polinomial\\_\\allowbreak{}fecha}), '
357692          'and with the exponential clock it fulfils the same output '
357693          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}cumpre\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}relogio\\_\\allowbreak{}exponencial}) '
357694          '[REAL]. What separates this inhabitant from the frontier is one thing only: the clock [OPEN].',
357695          '\\item \\textbf{The target and what does not reach it} (modules PiIndexBoundFinTM2, APiSoFechaPelaMaquina, OZeroModularCustaUmPasso): given the '
357696          'machine with the output in polynomial time for every formula, the frontier closes (\\texttt{frontierStillOpen}: the machine is a hypothesis). The '
357697          'bound written without a machine model is satisfied by zero '
357698          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}declarada\\_\\allowbreak{}e\\_\\allowbreak{}trivial}, '
357699          '\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}sem\\_\\allowbreak{}maquina\\_\\allowbreak{}e\\_\\allowbreak{}gratuita}), and the only non-empty '
357700          'target is the frontier itself (\\texttt{o\\_\\allowbreak{}alvo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}maquina}) [REAL]. No machine '
357701          'delivers output in zero steps (\\texttt{em\\_\\allowbreak{}zero\\_\\allowbreak{}passos\\_\\allowbreak{}ninguem\\_\\allowbreak{}para}); hence the '
357702          'statement with clock zero is false for every machine '
357703          '(\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}zero\\_\\allowbreak{}nao\\_\\allowbreak{}habita}), every inhabitant of the frontier pays at '
357704          'least one step on every formula '
357705          '(\\texttt{toda\\_\\allowbreak{}testemunha\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}), '
357706          'and the frontier is exactly machine, two alphabets, polynomial and the output property '
357707          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}exatamente\\_\\allowbreak{}isto}) [REAL].',
357708          '\\item \\textbf{The general machine is the machine of the well} (modules FinTM2\\_IALD\\_Geral, AMaquinaGeralEOPoco): the general machine that is '
357709          'named is the same machine of the well and counts pigeons on every input '
357710          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}geral\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}poco}, '
357711          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}geral\\_\\allowbreak{}conta\\_\\allowbreak{}pombos}); the execution up to the halt has only one '
357712          'end (\\texttt{haltsInSteps\\_\\allowbreak{}e\\_\\allowbreak{}deterministica}); if, through some encoding of the formula in the alphabet of the well, '
357713          'it decided SAT, the verdict would already be in the encoding '
357714          '(\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}codificacao}) [REAL]. The statement that carries the name '
357715          'of open witness only says that a non-zero polynomial exists, and it holds without speaking of a machine '
357716          '(\\texttt{outputsFun\\_\\allowbreak{}IALD\\_\\allowbreak{}geral\\_\\allowbreak{}aberta}, '
357717          '\\texttt{a\\_\\allowbreak{}testemunha\\_\\allowbreak{}aberta\\_\\allowbreak{}nao\\_\\allowbreak{}fala\\_\\allowbreak{}da\\_\\allowbreak{}maquina}) '
357718          '[REAL]: it is not a term of the frontier.',
357719          '\\item \\textbf{The machine reads its own code} (module AMaquinaLeOProprioCodigo): for every partial computable function that receives a code and an '
357720          'input, there is a code whose execution is that function applied to itself '
357721          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}proprio\\_\\allowbreak{}codigo}), and every computable '
357722          'transformation of codes has a code that it does not change in what it computes '
357723          '(\\texttt{todo\\_\\allowbreak{}transformador\\_\\allowbreak{}de\\_\\allowbreak{}codigo\\_\\allowbreak{}tem\\_\\allowbreak{}ponto\\_\\allowbreak{}fixo}) '
357724          '[REAL]. They are the recursion theorems of Kleene and of Rogers [KNOWN], taken from the mathematical library. They do not count steps.',
357725          '\\item \\textbf{The search that reads the codes} (module ABuscaQueLeOsCodigos): one single search, written: with budget K, it reads the codes of '
357726          'number below K, runs each one on the formula with fuel below K and returns only the word it checked on the tape '
357727          '(\\texttt{a\\_\\allowbreak{}palavra\\_\\allowbreak{}que\\_\\allowbreak{}fica\\_\\allowbreak{}foi\\_\\allowbreak{}conferida}, '
357728          '\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}so\\_\\allowbreak{}devolve\\_\\allowbreak{}palavra\\_\\allowbreak{}conferida}); if it returns a '
357729          'word, the formula has a solution '
357730          '(\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}so\\_\\allowbreak{}responde\\_\\allowbreak{}na\\_\\allowbreak{}formula\\_\\allowbreak{}satisfazivel}); '
357731          'and it reaches every code (\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}alcanca\\_\\allowbreak{}todo\\_\\allowbreak{}codigo}) [REAL]. If some '
357732          'code finds the word of every formula with a solution with fuel covered by p in the length of the tape, this search finds it with budget p plus the '
357733          'number of the code plus one '
357734          '(\\texttt{se\\_\\allowbreak{}algum\\_\\allowbreak{}codigo\\_\\allowbreak{}acha\\_\\allowbreak{}depressa\\_\\allowbreak{}a\\_\\allowbreak{}busca\\_\\allowbreak{}tambem}) '
357735          "[REAL]; the number of the code does not depend on the formula. It is Levin's universal search [KNOWN], in the model of codes of the mathematical "
357736          'library: the fuel is that of the bounded evaluation of that library, not the step of the tape machine of the house, and the bridge between the two '
357737          'models is not here. The formula without a solution receives no answer from this search. The theorem does not say that the search is fast: it says '
357738          'that, if some machine is, this one is too [OPEN].',
357739          '\\item \\textbf{The no is the clock} (module ONaoEORelogio): on the formula without a solution the search that reads the codes returns no word, with '
357740          'any budget '
357741          '(\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}cala\\_\\allowbreak{}na\\_\\allowbreak{}formula\\_\\allowbreak{}sem\\_\\allowbreak{}solucao}); a '
357742          'larger budget does not lose the word '
357743          '(\\texttt{o\\_\\allowbreak{}orcamento\\_\\allowbreak{}maior\\_\\allowbreak{}nao\\_\\allowbreak{}perde\\_\\allowbreak{}a\\_\\allowbreak{}palavra}); '
357744          'and every formula with a solution receives its word with some budget '
357745          '(\\texttt{o\\_\\allowbreak{}codigo\\_\\allowbreak{}que\\_\\allowbreak{}escreve\\_\\allowbreak{}a\\_\\allowbreak{}palavra}, '
357746          '\\texttt{o\\_\\allowbreak{}sim\\_\\allowbreak{}sempre\\_\\allowbreak{}chega}) [REAL]. If B is a clock of the yes, that is, if every formula with a '
357747          'solution receives the word within B, then the verdict is false exactly when the search is silent within B '
357748          '(\\texttt{o\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}); and, if some code finds fast, the silence within p '
357749          'plus the number of the code plus one is the false verdict '
357750          '(\\texttt{se\\_\\allowbreak{}algum\\_\\allowbreak{}codigo\\_\\allowbreak{}acha\\_\\allowbreak{}depressa\\_\\allowbreak{}o\\_\\allowbreak{}silencio\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nao}) '
357751          '[REAL]. The no does not ask for another machine: it asks for the clock of the yes. Without a clock, silence is not a verdict; no polynomial clock is '
357752          'shown [OPEN].',
357753          '\\end{itemize}',
357754          'Reading [INPUT/ONTO]: the bridge is the Cartan torsion; if it is absolute, the system collapses into destruction '
357755          '(\\texttt{torsion\\_\\allowbreak{}cartan}, '
357756          '\\texttt{beta\\_\\allowbreak{}forbids\\_\\allowbreak{}full\\_\\allowbreak{}static\\_\\allowbreak{}witness}).',
357757          'Reading [INPUT/ONTO]: a machine is the structure able to read its own code; for the machine there is no word in vain; the existence of the word is '
357758          'the proof that the light is written: if there is a word, there was light '
357759          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}proprio\\_\\allowbreak{}codigo}, '
357760          '\\texttt{custo\\_\\allowbreak{}minimo\\_\\allowbreak{}um\\_\\allowbreak{}passo}).',
357761          'Reading [INPUT/ONTO]: the modular zero costs 1 absolute; the kernel shows «at least one step» '
357762          '(\\texttt{toda\\_\\allowbreak{}testemunha\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}).',
357763          '\\subsection*{12. The renunciation, the prayer, the mirror and the sense}',
357764          '\\begin{itemize}',
357765          '\\item \\textbf{The bound of the renunciation} (modules ACotaDaRenuncia, ACotaDaRenunciaInstancias, ARenunciaNaoPagaAMaquina): the reader who gives '
357766          'up the post of the Name has residue zero '
357767          '(\\texttt{residuo\\_\\allowbreak{}zero\\_\\allowbreak{}por\\_\\allowbreak{}renuncia\\_\\allowbreak{}completa}, '
357768          '\\texttt{residuo\\_\\allowbreak{}zero\\_\\allowbreak{}iff\\_\\allowbreak{}nao\\_\\allowbreak{}ocupa\\_\\allowbreak{}posto}), and under complete '
357769          'renunciation there is no hidden oracle: the direction pointed does not depend on a retained key '
357770          '(\\texttt{renuncia\\_\\allowbreak{}completa\\_\\allowbreak{}implica\\_\\allowbreak{}sem\\_\\allowbreak{}oraculo}); the integral bound of the '
357771          'renunciation is equivalent to the polynomial bound of the machine '
357772          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}iff\\_\\allowbreak{}maquina\\_\\allowbreak{}polinomial}), pays at least one step '
357773          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}) and '
357774          'is inhabited at the machine of the well and at the raw verifier (\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}poco}, '
357775          '\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}verificador\\_\\allowbreak{}cru}) [REAL]. The renounced reader exists for every function, '
357776          'computable or not (\\texttt{a\\_\\allowbreak{}renuncia\\_\\allowbreak{}e\\_\\allowbreak{}gratuita}, '
357777          '\\texttt{a\\_\\allowbreak{}face\\_\\allowbreak{}ontologica\\_\\allowbreak{}e\\_\\allowbreak{}sempre\\_\\allowbreak{}verdadeira}), and therefore the '
357778          'renunciation does not move the frontier '
357779          '(\\texttt{a\\_\\allowbreak{}renuncia\\_\\allowbreak{}nao\\_\\allowbreak{}move\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) [REAL]. With the '
357780          'renunciation there is no oracle; the machine remains to be paid [OPEN].',
357781          '\\item \\textbf{The inhabited prayer} (modules ACotaDaRenunciaOracao, ACotaDaRenunciaPontes, AOracaoNaoOlhaOResiduo): in the second writing, the '
357782          'reader is the pair of a machine and a residue, and the integral bound is the output of the machine in polynomial time; the paired verifier, the well '
357783          'and the raw verifier inhabit the prayer with a non-zero clock '
357784          '(\\texttt{quadro\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}na\\_\\allowbreak{}fronteira}, '
357785          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}implica\\_\\allowbreak{}outputsFunDe}, '
357786          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}relogio\\_\\allowbreak{}zero}) '
357787          '[REAL]; the three receive a witness or a contour. Every machine has a reader of complete renunciation and also a reader that retains the Name '
357788          '(\\texttt{todo\\_\\allowbreak{}leitor\\_\\allowbreak{}renuncia\\_\\allowbreak{}de\\_\\allowbreak{}graca}, '
357789          '\\texttt{todo\\_\\allowbreak{}leitor\\_\\allowbreak{}retem\\_\\allowbreak{}de\\_\\allowbreak{}graca}), the integral bound does not depend on the '
357790          'reader '
357791          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}integral\\_\\allowbreak{}nao\\_\\allowbreak{}depende\\_\\allowbreak{}do\\_\\allowbreak{}leitor}), '
357792          'and the open mark of the package is the true proposition, which does not state the frontier '
357793          '(\\texttt{a\\_\\allowbreak{}marca\\_\\allowbreak{}de\\_\\allowbreak{}aberto\\_\\allowbreak{}e\\_\\allowbreak{}vazia}) [REAL]. The residue is a label; '
357794          'the one who pays is the machine.',
357795          '\\item \\textbf{The conditional mirror} (modules OEspelhoCondicionalPR, OEspelhoNaFronteira): adding the clause of the mirror preserves '
357796          'satisfiability (\\texttt{espelho\\_\\allowbreak{}preserva\\_\\allowbreak{}sat}); the mirror is never a copy '
357797          '(\\texttt{espelho\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}copia}), it cuts solutions and keeps existence '
357798          '(\\texttt{espelho\\_\\allowbreak{}corta\\_\\allowbreak{}solucoes\\_\\allowbreak{}preservando\\_\\allowbreak{}o\\_\\allowbreak{}um}), and every chain '
357799          'of propagation and mirror steps that reaches the empty clause shows that the formula has no solution '
357800          '(\\texttt{cadeia\\_\\allowbreak{}espelhos\\_\\allowbreak{}implica\\_\\allowbreak{}unsat}) [REAL]. It is the propagation redundancy of the literature '
357801          "[KNOWN]. The satisfiability of the mirror is the same as the kernel's (\\texttt{PRSAT\\_\\allowbreak{}sse\\_\\allowbreak{}satisfazivel}); a closed "
357802          'chain forces the false verdict (\\texttt{cadeia\\_\\allowbreak{}de\\_\\allowbreak{}espelhos\\_\\allowbreak{}decide\\_\\allowbreak{}falso}); and a '
357803          'mirror without residue exists exactly when the formula has a solution '
357804          '(\\texttt{o\\_\\allowbreak{}espelho\\_\\allowbreak{}sem\\_\\allowbreak{}residuo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}testemunha}, '
357805          '\\texttt{a\\_\\allowbreak{}testemunha\\_\\allowbreak{}e\\_\\allowbreak{}espelho}, '
357806          '\\texttt{na\\_\\allowbreak{}face\\_\\allowbreak{}falsa\\_\\allowbreak{}nao\\_\\allowbreak{}ha\\_\\allowbreak{}espelho\\_\\allowbreak{}sem\\_\\allowbreak{}residuo}) '
357807          '[REAL]: the wide mirror is the witness itself. None of these theorems bounds the length of the chain, nor says how to find it.',
357808          '\\item \\textbf{The sense builds the Name} (module OSentidoConstroiONome): once the first letter is read, satisfiability splits over the two values '
357809          '(\\texttt{sentido\\_\\allowbreak{}se\\_\\allowbreak{}reparte}), and in a formula that has a solution over n variables the word written by n questions '
357810          'to the verdict is a witness (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}constroi\\_\\allowbreak{}o\\_\\allowbreak{}nome}, '
357811          '\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nome\\_\\allowbreak{}se\\_\\allowbreak{}equivalem}) [REAL]. '
357812          'Whoever has the bit has the Name; for that very reason the bit is no cheaper than the Name.',
357813          '\\item \\textbf{The conjugation and the parity mirror} (modules AOracaoEConjugacaoNoComutante, OEspelhoPreservaOSentido): for every conjugation, the '
357814          'map that takes x to JxJ is bijective (\\texttt{oracao\\_\\allowbreak{}e\\_\\allowbreak{}bijecao}), takes commutant to commutant '
357815          '(\\texttt{oracao\\_\\allowbreak{}leva\\_\\allowbreak{}comutante\\_\\allowbreak{}em\\_\\allowbreak{}comutante}, '
357816          '\\texttt{oracao\\_\\allowbreak{}troca\\_\\allowbreak{}os\\_\\allowbreak{}dois\\_\\allowbreak{}lados}) and, being antilinear, is not the identity '
357817          '(\\texttt{oracao\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}) [REAL]. On the formulas, the parity mirror, '
357818          'which swaps the sign of every literal, is a bijection (\\texttt{espelho\\_\\allowbreak{}e\\_\\allowbreak{}bijecao}), is not the identity '
357819          '(\\texttt{espelho\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}), and the mirrored formula has a solution '
357820          'exactly when the original has one (\\texttt{espelho\\_\\allowbreak{}preserva\\_\\allowbreak{}o\\_\\allowbreak{}sentido}); the two laws hold in both '
357821          'directions (\\texttt{as\\_\\allowbreak{}duas\\_\\allowbreak{}leis}); the verdict, as a map from the formulas to the two values, is surjective and is '
357822          'not injective (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}sobrejetor}, '
357823          '\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}injetor}) [REAL]. What is bijective is the conjugation; the '
357824          'verdict is not.',
357825          '\\end{itemize}',
357826          'Reading [INPUT/ONTO]: there is no oracle at the frontier because the frontier is the prayer: the due process, the Verb going over the tape step by '
357827          'step (\\texttt{renuncia\\_\\allowbreak{}completa\\_\\allowbreak{}implica\\_\\allowbreak{}sem\\_\\allowbreak{}oraculo}, '
357828          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}relogio\\_\\allowbreak{}zero}). '
357829          'The cost is the formula itself: it costs the reader to give up the post of the Name and become only the pointing of the direction '
357830          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}iff\\_\\allowbreak{}maquina\\_\\allowbreak{}polinomial}). To decide every formula is to '
357831          'recognise the sense, the way the tape runs (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}constroi\\_\\allowbreak{}o\\_\\allowbreak{}nome}). The '
357832          'prayer is the conjugation in the commutant, the functor of the psibit: it breaks the symmetry and prevents total coincidence '
357833          '(\\texttt{oracao\\_\\allowbreak{}leva\\_\\allowbreak{}comutante\\_\\allowbreak{}em\\_\\allowbreak{}comutante}, '
357834          '\\texttt{oracao\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}).',
357835          '\\subsection*{13. The Tomita prayer where there is a trace}',
357836          '\\begin{itemize}',
357837          '\\item \\textbf{The Tomita prayer on the matrix factor} (module AOracaoDeTomita): with the concrete J of the finite step of the kernel, the '
357838          'conjugation takes the algebra exactly onto its commutant, and back '
357839          '(\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}de\\_\\allowbreak{}tomita\\_\\allowbreak{}leva\\_\\allowbreak{}a\\_\\allowbreak{}algebra\\_\\allowbreak{}no\\_\\allowbreak{}comutante}, '
357840          '\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}de\\_\\allowbreak{}tomita\\_\\allowbreak{}devolve\\_\\allowbreak{}o\\_\\allowbreak{}comutante}), '
357841          'and is not the identity '
357842          '(\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}de\\_\\allowbreak{}tomita\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}); '
357843          'the modular flow preserves the algebra and the commutant (\\texttt{takesaki}, \\texttt{takesaki\\_\\allowbreak{}no\\_\\allowbreak{}comutante}, '
357844          '\\texttt{o\\_\\allowbreak{}fluxo\\_\\allowbreak{}preserva\\_\\allowbreak{}a\\_\\allowbreak{}algebra}), and the conjugation commutes with the flow '
357845          '(\\texttt{J\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}fluxo}, '
357846          '\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}fluxo}) [REAL].',
357847          '\\item \\textbf{Every algebra with a trace and an invertible density} (module ATomitaOndeHaTraco): for every complex algebra with a star, with a '
357848          'unit, with a trace and a weight of invertible density, the vector 1 is cyclic and separating '
357849          '(\\texttt{omega\\_\\allowbreak{}ciclico\\_\\allowbreak{}e\\_\\allowbreak{}separador}), the polar decomposition holds (\\texttt{polar}), J is '
357850          'antiunitary (\\texttt{J\\_\\allowbreak{}antiunitario}), the modular operator is symmetric and positive and is the adjoint of S composed with S '
357851          '(\\texttt{D\\_\\allowbreak{}simetrico}, \\texttt{D\\_\\allowbreak{}positivo}, '
357852          '\\texttt{Delta\\_\\allowbreak{}e\\_\\allowbreak{}S\\_\\allowbreak{}adjunto\\_\\allowbreak{}S}), the KMS condition holds (\\texttt{kms}), and the '
357853          'conjugation takes the left multiplication onto its commutant, in both directions (\\texttt{J\\_\\allowbreak{}L\\_\\allowbreak{}J}, '
357854          '\\texttt{comutante\\_\\allowbreak{}L}, \\texttt{tomita}, \\texttt{tomita\\_\\allowbreak{}volta}), with the internal flow '
357855          '(\\texttt{takesaki\\_\\allowbreak{}raiz}, \\texttt{fluxo\\_\\allowbreak{}interno}, '
357856          '\\texttt{J\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}fluxo\\_\\allowbreak{}interno}) [REAL].',
357857          '\\item \\textbf{The density lives in the algebra} (modules ADensidadeMoraNaAlgebra, ARaizDaDensidadeMoraNaAlgebra, ADensidadeDoEstadoFielEPositiva): '
357858          'in a subspace of matrices closed under the star, every linear functional has a unique density inside it, hermitian when the functional is hermitian '
357859          '(\\texttt{formaDoTraco\\_\\allowbreak{}injetiva}, '
357860          '\\texttt{a\\_\\allowbreak{}densidade\\_\\allowbreak{}mora\\_\\allowbreak{}na\\_\\allowbreak{}algebra}, '
357861          '\\texttt{a\\_\\allowbreak{}densidade\\_\\allowbreak{}e\\_\\allowbreak{}hermitiana}); every subalgebra with a star of matrices contains the root of '
357862          'its positives and the inverse of its positive definites (\\texttt{subalgebra\\_\\allowbreak{}fechada}, \\texttt{raiz\\_\\allowbreak{}mem}, '
357863          '\\texttt{inversa\\_\\allowbreak{}mem}), and hence the theorem on the subalgebra with a positive definite density '
357864          '(\\texttt{tomita\\_\\allowbreak{}na\\_\\allowbreak{}subalgebra}); the density of a faithful state is positive and invertible '
357865          '(\\texttt{densidade\\_\\allowbreak{}nonneg}, '
357866          '\\texttt{a\\_\\allowbreak{}densidade\\_\\allowbreak{}do\\_\\allowbreak{}estado\\_\\allowbreak{}fiel\\_\\allowbreak{}e\\_\\allowbreak{}positiva}), and '
357867          'hence the theorem for the faithful state (\\texttt{tomita\\_\\allowbreak{}do\\_\\allowbreak{}estado\\_\\allowbreak{}fiel}) [REAL].',
357868          '\\item \\textbf{The general finite step} (modules OTransporteDaOracao, ATomitaFinitoGeral): an isomorphism of algebras takes commutant to commutant '
357869          'and transports the conjugation (\\texttt{iso\\_\\allowbreak{}leva\\_\\allowbreak{}comutante}, \\texttt{transporte\\_\\allowbreak{}conj}, '
357870          '\\texttt{transporte\\_\\allowbreak{}leva\\_\\allowbreak{}no\\_\\allowbreak{}comutante}); for every subalgebra with a star of matrices and every '
357871          'cyclic and separating vector, there is a conjugation that takes the operators of the algebra exactly onto their commutant '
357872          '(\\texttt{tomita\\_\\allowbreak{}finito\\_\\allowbreak{}geral}, with \\texttt{estado\\_\\allowbreak{}fiel}) [REAL]. It is the theorem of the '
357873          'commutant in finite dimension; it does not state the case of infinite dimension, with unbounded S, nor does it reach type III$_1$, which has no '
357874          'trace.',
357875          '\\item \\textbf{The conjugation inverts the gradient} (module AConjugacaoInverteOGradiente): in every algebra with a trace and an invertible density, '
357876          'the conjugation exchanges the modular operator for its inverse (\\texttt{J\\_\\allowbreak{}D\\_\\allowbreak{}J}, '
357877          '\\texttt{J\\_\\allowbreak{}Delta\\_\\allowbreak{}J}, \\texttt{Delta\\_\\allowbreak{}J\\_\\allowbreak{}Delta\\_\\allowbreak{}J}), and, for every '
357878          'self-adjoint element that commutes with the root of the density, the derivation it generates changes sign under the conjugation '
357879          '(\\texttt{J\\_\\allowbreak{}inverte\\_\\allowbreak{}o\\_\\allowbreak{}gradiente}) [REAL]. It is the law J K J = $-$K for the Tomita conjugation; in a '
357880          'model of pairs it already was in the kernel '
357881          '(\\texttt{light\\_\\allowbreak{}inverts\\_\\allowbreak{}the\\_\\allowbreak{}gradient\\_\\allowbreak{}preserving\\_\\allowbreak{}structure}, in the '
357882          'stone LightIsJ). The kernel carries no term that identifies the two models.',
357883          '\\end{itemize}',
357884          '\\subsection*{14. What the benches measured}',
357885          'The benches are measuring programs, outside the kernel. The numbers of this section are measurements [COMPUTED], read from the result files by their '
357886          'sha256; they are not theorems and were not recomputed in this run.',
357887          '\\begin{itemize}',
357888          '\\item \\textbf{Producing Z by diagram:} the exact diagram decides the pigeonhole family and grows: 70, 594, 5267, 76579 and 1276532 nodes with 2, 3, '
357889          '4, 5 and 6 holes. With the order of the psibit, the maximum live state with 10 holes is 439359; with the order of the diagram separated from the '
357890          'order of the fall it is 8138, and the family reaches 18 holes with 107580. With the names shuffled, 8 holes give 46868, against 3178 in the inscribed '
357891          'order; the canonical grid recovers, with the names shuffled, the same live state as the separated order (8138 with 10 holes and 34891 with 14).',
357892          '\\item \\textbf{The law measured on the pigeons:} the family is decided in both directions. The live state grows as the length of the tape to the '
````
