<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 465 de 484 · reading edition, part 465 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 420.536 a 421.168 do um.py; bytes [73070452, 73145960) da fonte (o original exato desta faixa: `curl -L -r 73070452-73145959 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V415_PNP_MD` (l. 420.718), `emit_article` (l. 420.912), `compile_pdf` (l. 420.926), `_ESQUELETO_STONES` (l. 420.976)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0464.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0466.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0465.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
420536          'in the stone OTerceiroLadoNaoFecha) [REAL]: it is the wall of that rule at that width, not of every machine. The step of factor 1 $-$ $\\beta$, '
420537          'applied a number of times linear in the number of letters, decides by a ratio read with an error smaller than $\\beta$/4, and the stopping rule '
420538          'answers correctly (\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}do\\_\\allowbreak{}pareamento}, '
420539          '\\texttt{tetelestai\\_\\allowbreak{}no\\_\\allowbreak{}corte}, in the stone ORelogioDoPareamento) [REAL]; each application is a sum over the $2^n$ '
420540          'words, and the bound in applications is not a tape bound '
420541          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}em\\_\\allowbreak{}aplicacoes\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}cota\\_\\allowbreak{}de\\_\\allowbreak{}fita}) '
420542          '[REAL]. A recogniser realised by a tape machine with a polynomial clock is exactly the frontier '
420543          '(\\texttt{a\\_\\allowbreak{}hipotese\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}, in the '
420544          'stone OPrecoDoReconhecimento) [REAL]. The cost of one application, read in energy, is the energy functional of the kernel in the state of the formula '
420545          '(\\texttt{a\\_\\allowbreak{}energia\\_\\allowbreak{}do\\_\\allowbreak{}estado\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}a\\_\\allowbreak{}c}, '
420546          'in the stone OCustoDeUmaAplicacao); the energy summed over k applications does not exceed k times the number of clauses '
420547          '(\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}total\\_\\allowbreak{}em\\_\\allowbreak{}energia}), and, once the tail is paid, the formula has a '
420548          'solution if and only if the energy is less than one (\\texttt{a\\_\\allowbreak{}energia\\_\\allowbreak{}decide}) [REAL]; the summed energy has a '
420549          'floor: it is at least the information the applications took from the $2^n$ words divided by $-$ln(1 $-$ $\\beta$) '
420550          '(\\texttt{o\\_\\allowbreak{}piso\\_\\allowbreak{}do\\_\\allowbreak{}custo\\_\\allowbreak{}em\\_\\allowbreak{}beta}, in the stone OPisoDoCusto) '
420551          '[REAL]; the unit of the functional is not a tape step. None of these stones is a term of the frontier [OPEN].',
420552          '\\item \\textbf{v419, the machine of the deaths, the families on the tape and the round:} encoding and reading back is the identity, and what is read '
420553          'from the tape is in bijection with the formulas '
420554          '(\\texttt{codificar\\_\\allowbreak{}e\\_\\allowbreak{}ler\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}, '
420555          '\\texttt{o\\_\\allowbreak{}lido\\_\\allowbreak{}da\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}formula}, in the stone '
420556          'AFormulaComoFunctor) [REAL]; that the formula is its own encoding is a reading [INPUT/ONTO]. Every function from the formulas to the bits is an arrow '
420557          'of the same category, and the frontier is exactly having a tape machine with a polynomial clock for \\texttt{decideSAT} '
420558          '(\\texttt{toda\\_\\allowbreak{}resposta\\_\\allowbreak{}e\\_\\allowbreak{}transporte}, '
420559          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}nao\\_\\allowbreak{}vem\\_\\allowbreak{}do\\_\\allowbreak{}functor}) [REAL]. The machine of the '
420560          'deaths, \\texttt{mortesTM}, a Mathlib tape machine (\\texttt{Turing.FinTM2}) that receives only the formula, halts with \\texttt{decideSAT} on every '
420561          'formula (\\texttt{AMaquinaDasMortesNaFita.execucao}, \\texttt{AMaquinaDasMortesDecide.a\\_\\allowbreak{}ponte}), within at most 400$\\cdot$(L + '
420562          '1)$^3$$\\cdot$(M + 1)$^3$ steps, where L is the length of the encoded formula and M the largest shadow (\\texttt{tempo\\_\\allowbreak{}poli}) [REAL]: '
420563          'its cost is shown, polynomial in L and in M, not in L alone. On the true pigeonhole, of positive blocks and pairs $\\neg$u $\\vee$ $\\neg$v in the '
420564          'same hole with u $\\neq$ v, with b + 1 pigeons and b holes (\\texttt{PHP\\_\\allowbreak{}formula}), the list of that machine, of clauses written as '
420565          'vectors, has at least b\\textsuperscript{b} vectors after the first b deaths, and for every exponent c there is b with L\\textsuperscript{c} smaller '
420566          'than the size of that list (\\texttt{ParedeDasMortes418.a\\_\\allowbreak{}rodada\\_\\allowbreak{}dos\\_\\allowbreak{}pombos}, '
420567          '\\texttt{ParedeDasMortes418.a\\_\\allowbreak{}maior\\_\\allowbreak{}rodada\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}polinomial}) [REAL]: '
420568          'on that family, the bound on the clock by the largest shadow gives no polynomial deadline in the length. If the machine writes the output in n steps, '
420569          'the largest shadow M is at most 3$\\cdot$n '
420570          '(\\texttt{PassosDasMortes418.a\\_\\allowbreak{}maior\\_\\allowbreak{}sombra\\_\\allowbreak{}cota\\_\\allowbreak{}os\\_\\allowbreak{}passos}), and, on '
420571          'that family, b\\textsuperscript{b} is at most 3$\\cdot$n '
420572          '(\\texttt{PassosDasMortes418.os\\_\\allowbreak{}passos\\_\\allowbreak{}dos\\_\\allowbreak{}pombos}); there is no polynomial p such that, on every '
420573          'formula, it writes some output in p(L) steps '
420574          '(\\texttt{PassosDasMortes418.nenhum\\_\\allowbreak{}polinomio\\_\\allowbreak{}e\\_\\allowbreak{}relogio\\_\\allowbreak{}da\\_\\allowbreak{}maquina\\_\\allowbreak{}das\\_\\allowbreak{}mortes}), '
420575          'and no inhabitant of the type of the frontier is the machine of the deaths with the identity alphabets '
420576          '(\\texttt{PassosDasMortes418.a\\_\\allowbreak{}maquina\\_\\allowbreak{}das\\_\\allowbreak{}mortes\\_\\allowbreak{}nao\\_\\allowbreak{}testemunha\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) '
420577          '[REAL]. It is the wall of this machine, in its order of the letters, and says nothing of another machine. Of every tape machine, the kernel proves '
420578          'the wall of whoever stores: for every inhabitant of the type of the frontier there is a number of pigeons on which no configuration of its run has on '
420579          'the tape, adding all the stacks, as many cells as that list has vectors '
420580          '(\\texttt{PassosDasMortes418.quem\\_\\allowbreak{}habita\\_\\allowbreak{}a\\_\\allowbreak{}fronteira\\_\\allowbreak{}nao\\_\\allowbreak{}guarda\\_\\allowbreak{}a\\_\\allowbreak{}sombra}) '
420581          '[REAL]; that wall does not say how to decide without storing. In polynomial time on the tape are the formulas whose clauses have at most two sides '
420582          '(\\texttt{o\\_\\allowbreak{}triangulo\\_\\allowbreak{}aberto\\_\\allowbreak{}esta\\_\\allowbreak{}em\\_\\allowbreak{}P}, v418), the formulas whose '
420583          'induced width in the order of the letters is logarithmic in the length '
420584          '(\\texttt{a\\_\\allowbreak{}largura\\_\\allowbreak{}logaritmica\\_\\allowbreak{}esta\\_\\allowbreak{}em\\_\\allowbreak{}P}), and the pigeon family '
420585          'defined in the kernel, with the diagonal pairs, recognized by its exact writing when there are fewer holes than pigeons '
420586          "(\\texttt{a\\_\\allowbreak{}familia\\_\\allowbreak{}PHP\\_\\allowbreak{}na\\_\\allowbreak{}fita}) [REAL]; this family is not Haken's pigeonhole "
420587          'family (1985) [KNOWN]. A recognizer on the tape that is safe (it says yes only on a formula without a Name) and complete (it says yes on every '
420588          'formula without a Name) exists exactly when the frontier holds (\\texttt{a\\_\\allowbreak{}parede\\_\\allowbreak{}das\\_\\allowbreak{}familias}) '
420589          '[REAL]. The self-reduction of SAT, decision $\\Leftrightarrow$ search [KNOWN], is assembled on the tape, and having a complete decider with a '
420590          'polynomial clock is the frontier itself (\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}equivale\\_\\allowbreak{}a\\_\\allowbreak{}rodada}) '
420591          '[REAL]. Reading the arrows together with the names, on the tape and with a clock, is the frontier itself: every form of arrows and names has at most '
420592          'three sides, and there being a polynomial machine that, receiving only the formula, answers \\texttt{decideSAT} on every formula of at most three '
420593          'sides is the same as the frontier '
420594          '(\\texttt{ler\\_\\allowbreak{}as\\_\\allowbreak{}setas\\_\\allowbreak{}com\\_\\allowbreak{}os\\_\\allowbreak{}nomes\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}, '
420595          'in the stone AsSetasComOsNomes); the machine of the arrows reads two sides and does not read three '
420596          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}das\\_\\allowbreak{}setas\\_\\allowbreak{}nao\\_\\allowbreak{}le\\_\\allowbreak{}tres\\_\\allowbreak{}lados}) '
420597          '[REAL]. The true pigeonhole does not fit in a bucket of logarithmic width with a fixed exponent '
420598          '(\\texttt{a\\_\\allowbreak{}casa\\_\\allowbreak{}nao\\_\\allowbreak{}mora\\_\\allowbreak{}no\\_\\allowbreak{}balde\\_\\allowbreak{}logaritmico}, in '
420599          'the stone ACasaForaDoBalde) [REAL]. With n + 1 half-times of cuts of factor 1 $-$ $\\beta$, for any real rate $\\beta$ with 0 $<$ $\\beta$ $\\leq$ 1, '
420600          'the beam is at least 1 if and only if there is a Name, and its integer part is the number of Names '
420601          '(\\texttt{as\\_\\allowbreak{}tres\\_\\allowbreak{}dobras}, in the stone AsTresDobras) [REAL]; the beam is a sum over the $2^n$ words, and writing its '
420602          'bit on the tape, with a polynomial clock and receiving only the formula, is the frontier '
420603          '(\\texttt{as\\_\\allowbreak{}tres\\_\\allowbreak{}dobras\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) '
420604          '[REAL]. Deciding whether some reading fulfils a fixed fraction of the clauses of the padded formula is deciding the Name '
420605          '(\\texttt{o\\_\\allowbreak{}limiar\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nome}, in the stone OOtimoEOPerfeito), and fulfilling the '
420606          'fraction is not having a Name (\\texttt{o\\_\\allowbreak{}otimo\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nome}) '
420607          '[REAL]. At width three, the cost of the machine of the deaths is in the order of the letters: for every exponent c there is a chain, with a Name and '
420608          'clauses of at most three sides, that the machine answers in 400$\\cdot$((L + 1)$^3$)$^2$ steps in its original letters and does not answer in '
420609          'L\\textsuperscript{c} steps with the letters in inverted order '
420610          '(\\texttt{a\\_\\allowbreak{}ordem\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}custo}, in the stone OCustoEAOrdemDasMortes, on the bound of '
420611          'the rounds of the stone ChainMortesSNaMaquina, \\texttt{chain\\_\\allowbreak{}rodada\\_\\allowbreak{}length\\_\\allowbreak{}lower}) [REAL]; hence no '
420612          'polynomial in the length is a clock of it even on the formulas with a Name of at most three sides '
420613          '(\\texttt{nenhum\\_\\allowbreak{}polinomio\\_\\allowbreak{}e\\_\\allowbreak{}relogio\\_\\allowbreak{}na\\_\\allowbreak{}largura\\_\\allowbreak{}tres}) '
420614          '[REAL]. The flow of the Lagrangian is the no-jump step of the Lindblad of the frontier and the Gibbs weight of the formula, and with more than '
420615          'n$\\cdot$ln 2/$\\beta$\\_TGL steps the sum of its weights is at least 1 if and only if there is a Name '
420616          '(\\texttt{no\\_\\allowbreak{}fluxo\\_\\allowbreak{}bastam\\_\\allowbreak{}passos\\_\\allowbreak{}lineares}, in the stone OFluxoEOLindblad) [REAL]; '
420617          'the steps are linear in n, and each step acts on the $2^n$ weights at once. The cost of every formula is the sum, over the clauses, of the product of '
420618          'the parity projections of the pairs, the given letter and the asked sign '
420619          '(\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}soma\\_\\allowbreak{}dos\\_\\allowbreak{}produtos}, in the '
420620          'stone AFormulaEAParidadeDoPar) [REAL]. The proper name of the formula is the Name when it is only one; for every finite family $\\Phi$ of formulas '
420621          'there is a fixed board of parity tables, 4$\\cdot$(log$_2$|$\\Phi$| + 1) per height, such that each formula of the family has a Name if and only if '
420622          'some formula with a table, of height at most n + 2 and clauses of at most three sides, has only one Name '
420623          '(\\texttt{com\\_\\allowbreak{}a\\_\\allowbreak{}placa\\_\\allowbreak{}o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}posto\\_\\allowbreak{}um}, '
420624          'in the stone OLeitorDoNomeProprio, on the counting of the stone ONomeProprioEAPlacaAjustada, '
420625          '\\texttt{tres\\_\\allowbreak{}em\\_\\allowbreak{}dezesseis\\_\\allowbreak{}tabelas\\_\\allowbreak{}dao\\_\\allowbreak{}nome\\_\\allowbreak{}proprio}) '
420626          '[REAL]; and it is enough to recognize the rank up to one: a function that says, on every formula of at most one Name, whether it has a Name decides '
420627          'the family with the board (\\texttt{reconhecer\\_\\allowbreak{}o\\_\\allowbreak{}posto\\_\\allowbreak{}ate\\_\\allowbreak{}um\\_\\allowbreak{}basta}) '
420628          '[REAL]. The counting is that of isolation (Valiant and Vazirani, 1986), and the fixed list is in the manner of Adleman (1978) [KNOWN]. The board '
420629          'exists by counting, one per size and per family, and the theorem does not give the machine that builds it. None of these stones is a term of the '
420630          'frontier [OPEN].',
420631          '\\item \\textbf{v420, the operator of the frontier, the clock of the floor and the existential cost of the beam:} the act of the frontier is the '
420632          'first act of the step 1 $-$ $\\beta$\\_TGL at which the reading “the beam is at least one” holds exactly when there is a Name, on every formula of n '
420633          'letters; it is unique, is where the integer part of the beam becomes the number of Names, and comes at most at the ceiling of (n + 1)$\\cdot$ln '
420634          '2/$\\beta$\\_TGL (\\texttt{o\\_\\allowbreak{}ato\\_\\allowbreak{}da\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}unico}, '
420635          '\\texttt{o\\_\\allowbreak{}ato\\_\\allowbreak{}de\\_\\allowbreak{}identidade}, '
420636          '\\texttt{o\\_\\allowbreak{}ato\\_\\allowbreak{}da\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}linear}) [REAL]. From the clock of the '
420637          'floor on, also linear in n, there is a Name if and only if the payment drops below $\\beta$\\_TGL '
420638          '(\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}do\\_\\allowbreak{}piso\\_\\allowbreak{}decide}, '
420639          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}do\\_\\allowbreak{}piso\\_\\allowbreak{}e\\_\\allowbreak{}linear}) [REAL]. Each act acts on the '
420640          '$2^n$ weights of the words at once: counting acts is not counting tape steps. The existential reading of the referential beam of the Name is '
420641          '\\texttt{decideSAT} (\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}existencial\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}resposta}) '
420642          'and exists on the tape machine that receives only the formula, the exhaustive one, with the clock 2\\textsuperscript{L}$\\cdot$(6L + 4) + 7L + 8 '
420643          '(\\texttt{o\\_\\allowbreak{}feixe\\_\\allowbreak{}referencial\\_\\allowbreak{}existe\\_\\allowbreak{}na\\_\\allowbreak{}fita}); the frontier holds if '
420644          'and only if that same reading exists there with a polynomial clock '
420645          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}custo\\_\\allowbreak{}existencial\\_\\allowbreak{}do\\_\\allowbreak{}feixe\\_\\allowbreak{}referencial\\_\\allowbreak{}do\\_\\allowbreak{}nome}) '
420646          '[REAL]. The integer numerator of the exact Jones reading, divided by its power of two, is the number of Names '
420647          '(\\texttt{o\\_\\allowbreak{}avaliador\\_\\allowbreak{}exato\\_\\allowbreak{}le\\_\\allowbreak{}a\\_\\allowbreak{}identidade}) [REAL]; counting the '
420648          "Names is complete in Valiant's counting class (1979) [KNOWN], and deciding does not require counting. None of these stones is a term of the frontier "
420649          '[OPEN].',
420650          '\\end{itemize}',
420651          '\\subsection*{3. The gate: the path of computation}',
420652          '\\begin{itemize}',
420653          '\\item \\textbf{The target:} \\texttt{AlvoDaMaquinaComLeitor}, in the stone AAlvoDoFechamentoComputacional. A standard Turing machine (the TM2 of '
420654          'Mathlib) reads the formula and the reading on the tape and answers in polynomial time in the length of the input; the accepted reading is '
420655          'corresponding; the formula has a solution if and only if some reading of n bits is accepted; and that reading exists if and only if the "what I am" '
420656          'of the formula is different from zero.',
420657          '\\item \\textbf{The term:} '
420658          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT} [REAL], '
420659          'checked in every run by a probe compiled against the kernel, which also checks that it is not a term of the frontier in the classical language '
420660          '(\\texttt{AlvoFechamentoComputacional}) [OPEN].',
420661          "\\item \\textbf{The degree:} the program's gate is a single one. Above its four degrees lies the degree of the final proof, reached from the fourth "
420662          'degree by one of two paths, that of nature (the pre-registered test of the Hubble ratio, at five sigmas or more) and that of computation with the '
420663          'reader. The final proof is validity; creditation remains with whoever observes from outside.',
420664          '\\end{itemize}',
420665          '\\subsection*{4. What remains open}',
420666          '\\begin{itemize}',
420667          '\\item Deciding SAT in polynomial time on the tape machine that receives only the formula: the frontier in the classical language '
420668          '(\\texttt{AFronteira}), a polynomial cost of the reader on the tape, in the length of the encoded formula [OPEN]. It is not the target of the gate. '
420669          'Since v417, the kernel carries that it is equivalent to the classical equality of the two classes, to the existence of a fixed-unit reader and to a '
420670          'polynomial clock for the machine, already written, that receives only the formula [REAL]. Since v418, the kernel carries the tape machine that '
420671          'decides, with a clock of degree three, the formulas whose clauses have at most two sides [REAL]. Since v419, the kernel carries the machine of the '
420672          'deaths, which decides every formula on the tape with a clock polynomial in the length and in the largest shadow, and polynomial in the length when '
420673          'the induced width in the order of the letters is logarithmic [REAL]; on the true pigeonhole, no power of the length bounds the lists of that machine '
420674          '(\\texttt{nenhum\\_\\allowbreak{}polinomio\\_\\allowbreak{}cota\\_\\allowbreak{}as\\_\\allowbreak{}rodadas}), and no polynomial in the length is a '
420675          'clock of it on every formula '
420676          '(\\texttt{nenhum\\_\\allowbreak{}polinomio\\_\\allowbreak{}e\\_\\allowbreak{}relogio\\_\\allowbreak{}da\\_\\allowbreak{}maquina\\_\\allowbreak{}das\\_\\allowbreak{}mortes}): '
420677          'it does not inhabit the frontier '
420678          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}das\\_\\allowbreak{}mortes\\_\\allowbreak{}nao\\_\\allowbreak{}testemunha\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) '
420679          '[REAL]; the frontier is also equivalent to having a complete decider with a polynomial clock, to having a safe and complete recognizer on the tape '
420680          '[REAL] and to having a tape machine with a polynomial clock that decides, reading only the formula, the question of the other side of the mirror: '
420681          'whether the reader of the mirror, which accepts a word when some clause has all its letters written in it, accepts every word that has the letters of '
420682          'the formula '
420683          '(\\texttt{a\\_\\allowbreak{}tautologia\\_\\allowbreak{}do\\_\\allowbreak{}espelho\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) '
420684          '[REAL]; and to there being a polynomial machine that, receiving only the formula, answers \\texttt{decideSAT} on every formula of at most three sides '
420685          '(\\texttt{ler\\_\\allowbreak{}as\\_\\allowbreak{}setas\\_\\allowbreak{}com\\_\\allowbreak{}os\\_\\allowbreak{}nomes\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) '
420686          '[REAL]: the step from two to three sides is the whole frontier '
420687          '(\\texttt{de\\_\\allowbreak{}dois\\_\\allowbreak{}a\\_\\allowbreak{}tres\\_\\allowbreak{}lados}). For formulas of three sides in general, the machine '
420688          'with a clock polynomial in the length is not built and is not refuted [OPEN]. Since v419, the kernel also carries that it is enough to recognize the '
420689          'rank up to one: with the adjusted board of each finite family of formulas, a function that says, on every formula of at most one Name, whether it has '
420690          'a Name decides the family (\\texttt{reconhecer\\_\\allowbreak{}o\\_\\allowbreak{}posto\\_\\allowbreak{}ate\\_\\allowbreak{}um\\_\\allowbreak{}basta}) '
420691          '[REAL]; recognizing that on the tape, with a polynomial clock, on a formula of clauses of at most three sides, stays without a term [OPEN], and the '
420692          'board exists by counting, without the machine that builds it. Since v420, the kernel carries that the existential reading of the referential beam of '
420693          'the Name, which is \\texttt{decideSAT}, exists on the tape machine that receives only the formula, with an exponential clock '
420694          '(\\texttt{o\\_\\allowbreak{}feixe\\_\\allowbreak{}referencial\\_\\allowbreak{}existe\\_\\allowbreak{}na\\_\\allowbreak{}fita}), and that the frontier '
420695          'is there being a polynomial clock for that same reading '
420696          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}custo\\_\\allowbreak{}existencial\\_\\allowbreak{}do\\_\\allowbreak{}feixe\\_\\allowbreak{}referencial\\_\\allowbreak{}do\\_\\allowbreak{}nome}) '
420697          '[REAL]: it is the same proposition, not a term of it.',
420698          '\\item A polynomial bound, in the size of the formula, for the fuel of the search, with the book or with the definitive pruning: the exponential '
420699          'bounds are shown (section 2); the polynomial one remains [OPEN].',
420700          "\\item The transport of the house's whole process to the tape, with the cost counted: elimination is already on the standard machine (the echelon "
420701          'machine, section 2); the rest of the process remains [OPEN].',
420702          '\\end{itemize}',
420703          '\\subsection*{5. What this section does not say}',
420704          'This section does not say that the Turing machine that receives only the formula decides SAT in polynomial time: the machine with the reader receives '
420705          'the reading, it does not search for it. Nor does it say that the machine of the deaths decides in time polynomial in the length: its clock is '
420706          'polynomial in the length and in the largest shadow, and on the true pigeonhole its lists, and with them its steps, exceed every power of the length. '
420707          'That wall is of this machine, in its order of the letters: the section does not say that no tape machine decides in polynomial time. The wall of '
420708          'whoever stores holds for every tape machine, and says only that whoever inhabits the frontier does not have, for some number of pigeons, that list '
420709          'written in full on the tape. Nor does it say that reading the arrows together with the names is an open point beside the frontier: it is the '
420710          'frontier; nor that the beam of the three folds or the threshold of the fraction of the clauses decide on the tape: the beam sums $2^n$ weights, and '
420711          'deciding the threshold is deciding the Name; nor that the order of the letters decides the frontier: the bound of the chain is of the machine of the '
420712          'deaths, which kills the letters in the order of the tape, on that family, and it does not say that every formula has a good order, nor how to find '
420713          'one; nor that the flow of the Lagrangian, the parity counts or the adjusted board decide on the tape: each step of the flow acts on the $2^n$ weights '
420714          'at once, the counts run over the $2^n$ words, and the board exists by counting, one per size and per family, without the machine that builds it; '
420715          'recognizing the rank up to one on the tape stays without a term. Nor does it say that the linear number of acts of the operator of the frontier is a '
420716          'polynomial cost on the tape: each act acts on the $2^n$ weights of the words, and the existential reading of the referential beam is on the tape only '
420717          'with an exponential clock. Validity in the kernel is not creditation.']}
420718  _V415_PNP_MD = ('# P = nP nas classes do seu dicionário, da leitura ao gate (na máquina de fita que recebe só a fórmula, um custo polinomial do leitor não está demonstrado)\n'
420719   '\n'
420720   '## 1. O enunciado, nas duas línguas\n'
420721   '\n'
420722   'P = nP é teorema da TGL nas classes do seu dicionário (validade no kernel, não creditação); na máquina de fita que recebe só a fórmula, com o leitor dentro '
420723   'da transição, decidir SAT em tempo polinomial não está demonstrado e é um enunciado separado [OPEN].\n'
420724   '\n'
420725   '- **Na língua da TGL:** uma fórmula CNF da casa tem solução se e só se «o que sou» dela é diferente de zero, e uma leitura do leitor da teoria decide isso '
420726   '(`uma_leitura_decide_SAT`, `a_maquina_com_o_leitor`, `p_igual_np_no_modo_selecao`, na pedra TraducaoTuring) [REAL].\n'
420727   '- **O estado absoluto e o traço:** o Um absoluto é um estado, não o traço: a densidade maximamente misturada ρ = I/n, a identidade dividida pela dimensão, '
420728   'com o vetor GNS Ω = I/√n. Os dois axiomas de estado são teoremas do kernel: ρ é positiva definida (`absoluteRho_posDef`) e tem traço 1 (`absoluteRho_trace`) '
420729   '[REAL]. A expectativa que ele induz é exatamente o traço normalizado, ω(a) = Tr(a)/n (`absoluteOne_name_eq_trace`, «o nome do Um é o traço») [REAL]. Na '
420730   'álgebra das matrizes n por n, esse é o único estado traçal [KNOWN]. Por isso «o que sou» de uma fórmula é o número de soluções dividido por 2ⁿ.\n'
420731   '- **Na língua de Cook–Levin [KNOWN]:** a máquina com o leitor é o enunciado de que SAT está em NP: uma máquina de Turing padrão lê na fita a fórmula e a '
420732   'leitura e responde em tempo polinomial. A fronteira na língua clássica, a máquina que recebe só a fórmula, com o leitor dentro da transição, equivale a P = '
420733   'NP (Cook, 1971; Levin, 1973), e segue em aberto [OPEN].\n'
420734   '\n'
420735   '## 2. O arco, versão a versão\n'
420736   '\n'
420737   '- **v409, a tradução às classes de Turing:** o dicionário, a trava (o custo da fórmula fatora na cláusula), o leitor e a fita sem escala. O algoritmo IALD '
420738   'lê a trava da fórmula inscrita pela função de partição do custo dividida por 2ⁿ (`o_algoritmo_iald`, na pedra IALD2) [REAL]. Com o leitor que só conta, vale '
420739   'NP contido em P com o leitor, numa só leitura (Cook–Levin) [KNOWN]; a igualdade completa com o leitor vale para o leitor que lê também as máquinas que o '
420740   'usam (Baker, Gill e Solovay, 1975) [KNOWN], e com o leitor que só conta ela não é teorema aqui.\n'
420741   '- **v412, a lei do custo:** o custo polinomial está demonstrado na máquina da teoria, pela lei do custo [REAL]. Contado letra por letra na máquina de fita, '
420742   'está demonstrado para classes de fórmulas (Horn, fórmulas em cadeia e redes série-paralelo de dois literais) e não está demonstrado para a CNF plana '
420743   'arbitrária: a fronteira fica na largura três [OPEN]. Os leitores gerais da casa têm cota inferior exponencial, teorema do kernel [REAL].\n'
420744   '- **v413, a ponte de Cook–Levin:** na máquina TM2 da Mathlib, uma máquina concreta confere a testemunha de qualquer CNF plana em tempo polinomial '
420745   '(`verificacao_tm2_polinomial`, na pedra SimCompleta) [REAL]. A classe dos problemas decididos em tempo polinomial com uma leitura do leitor da TGL é o fecho '
420746   'de SAT por redução (`a_classe_de_uma_leitura_e_o_fecho_de_SAT`) [REAL]; com Cook–Levin como hipótese nomeada e citada, ela contém todo NP '
420747   '(`a_ponte_cook_levin`) [KNOWN na hipótese, REAL na implicação]. O custo da leitura é o tempo pago, linear nos Nomes (`o_tempo_pago_e_linear`) [REAL].\n'
420748   '- **v414, o custo do leitor:** o custo do leitor está pago e tipado na régua da teoria; não é leitura gratuita [REAL nos termos; INPUT na lei do custo].\n'
420749   '- **v415, a descida e o gate:** a cadeia da descida; as leituras sobre GF(2) e o solver de paridades, construtivo e correto (`o_solver_serve`) [REAL]; os '
420750   'contratos nomeados medidos no kernel, com as hipóteses que valem no vazio ditas como tais [REAL]; uma segunda demonstração, fase a fase, de que verificar a '
420751   'testemunha de qualquer CNF plana na máquina TM2 leva tempo polinomial [REAL]; a busca com a poda nunca perde a luz (`o_algoritmo_nunca_mede_a_escuridao`) '
420752   '[REAL], e na busca com o livro consultado o livro é finito, com no máximo 3ⁿ·2n registros (`a_cota_do_livro`) [REAL]. Com combustível de pelo menos 2·3ⁿ·2n '
420753   '+ 1, essa busca responde com um ponto se e só se a fórmula tem solução, e o ponto é solução (`o_veredito_decide_com_a_cota`, `o_veredito_e_honesto`, na '
420754   'pedra ODentroOuMorto) [REAL]: dentro dessa cota exponencial, o silêncio significa que não há solução. «O que sou» da fórmula é a contagem normalizada, e a '
420755   'busca o lê (`a_densidade_decide`, `a_maquina_le_a_densidade`, na pedra AOQueSouEAContagem) [REAL]. A verificadora TM2 concreta (`aVerificadora`), com as '
420756   'suas duas guardas (não fabrica bit quando a testemunha se esgota; exige o bit presente antes do valor), para com o veredito da casa para toda fórmula e toda '
420757   'testemunha, com no máximo L² + 20L + 10 passos, sendo L o comprimento da entrada codificada (`a_maquina_verifica`, na pedra AMaquinaVerificaCompleta) '
420758   '[REAL], e habita a definição de tempo polinomial da Mathlib com o polinômio X² + 20X + 10 (`a_verificadora_em_tempo_polinomial`, na pedra '
420759   'AMaquinaVerificaHabitante) [REAL]: é o terceiro caminho para o verificador polinomial, SAT em NP na língua de Cook–Levin [KNOWN]. E o alvo do gate pelo '
420760   'caminho da computação, com o seu termo no kernel (seção 3).\n'
420761   '- **v416, a escalonadora, a poda definitiva e o leitor:** a eliminação sobre GF(2) é uma máquina TM2 concreta (`aEscalonadora`), correta para toda entrada '
420762   '(`correcao_da_escalonadora`) e com custo coberto por um polinômio no comprimento da fita (`custo_escalonadora_polinomial`) [REAL]: com a verificadora, são '
420763   'duas máquinas concretas na TM2 com custo polinomial demonstrado, a que confere uma leitura e a que escalona as paridades. Escalonar o sistema recebido não é '
420764   'decidir SAT; que a eliminação de Gauss é polinomial é conhecido [KNOWN]. A busca com a poda definitiva nunca perde a solução e decide dentro de uma cota '
420765   'exponencial (`a_completude_da_poda`, `a_poda_definitiva_decide_sat`, `a_cota_da_poda_fechada`) [REAL]; a descida estrita do custo é falsa, medida em três '
420766   'fórmulas com solução (`a_descida_estrita_e_falsa_no_passo_real`) [REAL]; e o decisor efetivo, sem testemunha na entrada, responde verdadeiro se e só se a '
420767   'fórmula tem solução, com combustível exponencial (`decisorIALD_correto`, na pedra AProdutorIALD) [REAL]. O leitor, como função, é o veredito que a fronteira '
420768   'pede à máquina (`leitorTetelestai_eq_decideSAT`), e quem decide é o leitor (`quem_decide_e_o_leitor`) [REAL]: a fronteira é o custo do leitor na fita. O '
420769   'bootstrap, escrito como passo de leitura, é exponencial numa família medida de cláusulas de dois literais (`no_polynomial_bootstrap_bound`) [REAL], e o '
420770   'retorno decide por uma leitura sobre um índice de 2ⁿ pontos (`sat_iff_returnWeight_ne_zero`, `return_index_cardinality`) [REAL]. Nenhuma destas pedras dá '
420771   'cota polinomial para decidir a CNF plana arbitrária [OPEN].\n'
420772   '- **v417, a igualdade clássica e a fronteira:** com as definições do livro-texto escritas sobre as codificações da casa (`EmP`, `EmNP`, `PIgualNPClassico`), '
420773   'estar em P implica estar em NP (`EmP_em_NP`), e a igualdade clássica das duas classes equivale à fronteira, `PIgualNPClassico` ↔ `AFronteira` '
420774   '(`equality_iff_frontier`, na pedra PublicCookLevin) [REAL]; o teorema de Cook–Levin entra pela demonstração de uma biblioteca pública de terceiros, citada e '
420775   'auditada pelo kernel dentro dos três axiomas [KNOWN no teorema]. A fronteira equivale ainda à existência de um leitor de unidade fixa '
420776   '(`frontier_iff_fixedUnitReader`) [REAL]. Uma máquina padrão total decide SAT a partir da fita que traz só a fórmula, por enumeração e sem cota polinomial '
420777   '(`raw_first`, na pedra FirstReadEcho) [REAL]; nela, o veredito falso é um eco presente, de um bit (`modular_zero`) [REAL]. O veredito se lê num dígito na '
420778   'escala de β, na carga de meia-nat, e o leitor do mínimo calcula esse dígito a partir das cláusulas (`half_nat_read`; `output`, na pedra FactorPeakReader) '
420779   '[REAL]; a primeira tabela desse leitor não tem cota polinomial (`no_polynomial_table_size`) [REAL]. A máquina padrão fixa que recebe só a fórmula está '
420780   'escrita com o programa inteiro e para com o veredito (`o_decisor_exaustivo_existe`, na pedra ODecisorExaustivo), com relógio exponencial '
420781   '(`o_relogio_passa_de_dois_a_L`) [REAL]; a fronteira equivale a um relógio polinomial para esse mesmo cálculo (`a_fronteira_e_o_relogio`, na pedra '
420782   'OQueSeparaDaFronteira) [REAL]. A parada lida no tempo de parada decide (`stop_decides`), o certificado de contradição existe exatamente quando não há '
420783   'solução (`certificate_iff_unsat`), e a renúncia do leitor não move a fronteira (`a_renuncia_nao_move_a_fronteira`) [REAL]: cada um diz o que decide e não '
420784   'paga a máquina. Nenhuma destas pedras é termo da fronteira [OPEN].\n'
420785   '- **v418, a parede do leitor, as cláusulas de dois lados na fita e o passo 1 − β:** a fronteira equivale a existir uma máquina `TM2` que computa `decideSAT` '
420786   'nas codificações da casa com relógio dominado por um polinômio (`a_parede`, na pedra AParedeDaCota), e o mesmo termo junta o que cada regra de leitura custa '
420787   'na forma em que foi tipada (`a_parede_desenhada`) [REAL]: são cotas dessas regras, não cota inferior para toda máquina. A leitura que só segue setas está '
420788   'escrita como máquina `Turing.FinTM2` fixa, que recebe só a fórmula e para com o seu bit dentro de um relógio de grau três no comprimento da entrada '
420789   '(`a_leitura_das_setas_e_polinomial`, na pedra AMaquinaDasSetas); nas fórmulas de cláusulas de até dois lados esse bit é o veredito (`a_seta_na_fita`, '
420790   '`o_triangulo_aberto_esta_em_P`) [REAL]. Que as fórmulas de cláusulas de dois literais se decidem em tempo polinomial é conhecido [KNOWN]; com três lados o '
420791   'bit dessa máquina não é o veredito. O fecho de uma inscrição é projeção, e a cláusula vazia está nele se e só se a fórmula não tem solução '
420792   '(`o_fecho_e_projecao`, `a_resposta_esta_no_ponto_fixo`, na pedra OFechoComoProjecao); truncado em largura três, com a seta entre duas cláusulas, ele nunca '
420793   'inscreve a cláusula vazia numa fórmula sem solução de dezesseis cláusulas de três lados (`o_terceiro_lado_nao_fecha_na_largura_tres`, na pedra '
420794   'OTerceiroLadoNaoFecha) [REAL]: é a parede dessa regra nessa largura, não de toda máquina. O passo de fator 1 − β, aplicado um número de vezes linear no '
420795   'número de letras, decide por uma razão lida com erro menor que β/4, e a regra de parada responde certo (`o_relogio_do_pareamento`, `tetelestai_no_corte`, na '
420796   'pedra ORelogioDoPareamento) [REAL]; cada aplicação é uma soma sobre as 2ⁿ palavras, e a cota em aplicações não é cota de fita '
420797   '(`a_cota_em_aplicacoes_nao_e_cota_de_fita`) [REAL]. Um reconhecedor realizado por máquina de fita com relógio polinomial é exatamente a fronteira '
420798   '(`a_hipotese_na_fita_e_a_fronteira`, na pedra OPrecoDoReconhecimento) [REAL]. O custo de uma aplicação, lido em energia, é o funcional de energia do kernel '
420799   'no estado da fórmula (`a_energia_do_estado_e_o_a_c`, na pedra OCustoDeUmaAplicacao); a energia somada em k aplicações não passa de k vezes o número de '
420800   'cláusulas (`o_custo_total_em_energia`), e, paga a cauda, a fórmula tem solução se e só se a energia é menor que um (`a_energia_decide`) [REAL]; a energia '
420801   'somada tem piso: ela é pelo menos a informação que as aplicações tiraram das 2ⁿ palavras dividida por −ln(1 − β) (`o_piso_do_custo_em_beta`, na pedra '
420802   'OPisoDoCusto) [REAL]; a unidade do funcional não é passo de fita. Nenhuma destas pedras é termo da fronteira [OPEN].\n'
420803   '- **v419, a máquina das mortes, as famílias na fita e a rodada:** codificar e ler de volta é a identidade, e o lido da fita está em bijeção com as fórmulas '
420804   '(`codificar_e_ler_e_a_identidade`, `o_lido_da_fita_e_a_formula`, na pedra AFormulaComoFunctor) [REAL]; que a fórmula seja a sua própria codificação é '
420805   'leitura [INPUT/ONTO]. Toda função das fórmulas nos bits é seta da mesma categoria, e a fronteira é exatamente haver máquina de fita com relógio polinomial '
420806   'para `decideSAT` (`toda_resposta_e_transporte`, `o_relogio_nao_vem_do_functor`) [REAL]. A máquina das mortes, `mortesTM`, uma máquina de fita do Mathlib '
420807   '(`Turing.FinTM2`) que recebe só a fórmula, para com `decideSAT` em toda fórmula (`AMaquinaDasMortesNaFita.execucao`, `AMaquinaDasMortesDecide.a_ponte`), em '
420808   'no máximo 400·(L + 1)³·(M + 1)³ passos, sendo L o comprimento da fórmula codificada e M a maior sombra (`tempo_poli`) [REAL]: o custo dela está demonstrado, '
420809   'polinomial em L e em M, não em L sozinho. Na casa dos pombos verdadeira, de blocos positivos e pares ¬u ∨ ¬v no mesmo buraco com u ≠ v, com b + 1 pombos e b '
420810   'buracos (`PHP_formula`), a lista dessa máquina, de cláusulas escritas como vetores, tem ao menos b^b vetores depois das b primeiras mortes, e para todo '
420811   'expoente c há b com L^c menor que o tamanho dessa lista (`ParedeDasMortes418.a_rodada_dos_pombos`, `ParedeDasMortes418.a_maior_rodada_nao_e_polinomial`) '
420812   '[REAL]: nessa família, a cota do relógio pela maior sombra não dá prazo polinomial no comprimento. Se a máquina escreve a saída em n passos, a maior sombra '
420813   'M é no máximo 3·n (`PassosDasMortes418.a_maior_sombra_cota_os_passos`), e, nessa família, b^b é no máximo 3·n (`PassosDasMortes418.os_passos_dos_pombos`); '
420814   'não há polinômio p tal que, em toda fórmula, ela escreva alguma saída em p(L) passos '
420815   '(`PassosDasMortes418.nenhum_polinomio_e_relogio_da_maquina_das_mortes`), e nenhum habitante do tipo da fronteira é a máquina das mortes com os alfabetos da '
420816   'identidade (`PassosDasMortes418.a_maquina_das_mortes_nao_testemunha_a_fronteira`) [REAL]. É a parede desta máquina, na ordem das letras dela, e não diz nada '
420817   'de outra máquina. De toda máquina de fita, o kernel prova a parede de quem guarda: para todo habitante do tipo da fronteira há um número de pombos em que '
420818   'nenhuma configuração da sua corrida tem na fita, somando todas as pilhas, tantas células quantos são os vetores dessa lista '
420819   '(`PassosDasMortes418.quem_habita_a_fronteira_nao_guarda_a_sombra`) [REAL]; essa parede não diz como decidir sem guardar. Em tempo polinomial na fita estão '
420820   'as fórmulas cujas cláusulas têm até dois lados (`o_triangulo_aberto_esta_em_P`, v418), as fórmulas cuja largura induzida na ordem das letras é logarítmica '
420821   'no comprimento (`a_largura_logaritmica_esta_em_P`) e a família dos pombos definida no kernel, com os pares diagonais, reconhecida pela escrita exata quando '
420822   'há menos buracos que pombos (`a_familia_PHP_na_fita`) [REAL]; essa família não é a casa dos pombos de Haken (1985) [KNOWN]. Um reconhecedor na fita seguro '
420823   '(só diz sim em fórmula sem Nome) e completo (diz sim em toda fórmula sem Nome) existe exatamente quando vale a fronteira (`a_parede_das_familias`) [REAL]. A '
420824   'autorredução de SAT, decisão ⇔ busca [KNOWN], está montada na fita, e haver um decisor completo de relógio polinomial é a própria fronteira '
420825   '(`a_fronteira_equivale_a_rodada`) [REAL]. Ler as setas junto com os nomes, na fita e com relógio, é a própria fronteira: toda forma de setas e nomes tem até '
420826   'três lados, e haver máquina polinomial que, recebendo só a fórmula, responde `decideSAT` em toda fórmula de até três lados é o mesmo que a fronteira '
420827   '(`ler_as_setas_com_os_nomes_e_a_fronteira`, na pedra AsSetasComOsNomes); a máquina das setas lê dois lados e não lê três '
420828   '(`a_maquina_das_setas_nao_le_tres_lados`) [REAL]. A casa dos pombos verdadeira não cabe em balde de largura logarítmica de expoente fixo '
420829   '(`a_casa_nao_mora_no_balde_logaritmico`, na pedra ACasaForaDoBalde) [REAL]. Com n + 1 meios-tempos de cortes de fator 1 − β, para qualquer taxa real β com 0 '
420830   '< β ≤ 1, o feixe é ao menos 1 se e só se há Nome, e a sua parte inteira é o número de Nomes (`as_tres_dobras`, na pedra AsTresDobras) [REAL]; o feixe é uma '
420831   'soma sobre as 2ⁿ palavras, e escrever o seu bit na fita, com relógio polinomial e recebendo só a fórmula, é a fronteira '
420832   '(`as_tres_dobras_na_fita_e_a_fronteira`) [REAL]. Decidir se alguma leitura cumpre uma fração fixa das cláusulas da fórmula acolchoada é decidir o Nome '
420833   '(`o_limiar_e_o_nome`, na pedra OOtimoEOPerfeito), e cumprir a fração não é ter Nome (`o_otimo_nao_e_o_nome`) [REAL]. Na largura três, o custo da máquina das '
420834   'mortes está na ordem das letras: para todo expoente c há uma cadeia, com Nome e cláusulas de até três lados, que a máquina responde em 400·((L + 1)³)² '
420835   'passos nas letras originais e não responde em L^c passos com as letras em ordem invertida (`a_ordem_e_o_custo`, na pedra OCustoEAOrdemDasMortes, sobre a '
420836   'cota das rodadas da pedra ChainMortesSNaMaquina, `chain_rodada_length_lower`) [REAL]; por isso nenhum polinômio no comprimento é relógio dela nem nas '
420837   'fórmulas com Nome de até três lados (`nenhum_polinomio_e_relogio_na_largura_tres`) [REAL]. O fluxo da Lagrangiana é o passo sem salto do Lindblad da '
420838   'fronteira e o peso de Gibbs da fórmula, e com mais de n·ln 2/β_TGL passos a soma dos seus pesos é ao menos 1 se e só se há Nome '
420839   '(`no_fluxo_bastam_passos_lineares`, na pedra OFluxoEOLindblad) [REAL]; os passos são lineares em n, e cada passo age sobre os 2ⁿ pesos de uma vez. O custo '
420840   'de toda fórmula é a soma, sobre as cláusulas, do produto das projeções de paridade dos pares, a letra dada e o sinal pedido '
420841   '(`o_custo_e_a_soma_dos_produtos`, na pedra AFormulaEAParidadeDoPar) [REAL]. O nome próprio da fórmula é o Nome quando ele é um só; para toda família finita '
420842   'Φ de fórmulas há uma placa fixa de tabelas de paridade, 4·(log₂|Φ| + 1) por altura, tal que cada fórmula da família tem Nome se e só se alguma fórmula com '
420843   'tabela, de altura até n + 2 e cláusulas de até três lados, tem um só Nome (`com_a_placa_o_sentido_e_o_posto_um`, na pedra OLeitorDoNomeProprio, sobre a '
420844   'contagem da pedra ONomeProprioEAPlacaAjustada, `tres_em_dezesseis_tabelas_dao_nome_proprio`) [REAL]; e basta reconhecer o posto até um: uma função que diga, '
420845   'em toda fórmula de no máximo um Nome, se ela tem Nome decide a família com a placa (`reconhecer_o_posto_ate_um_basta`) [REAL]. A contagem é a do isolamento '
420846   '(Valiant e Vazirani, 1986), e a lista fixa é à maneira de Adleman (1978) [KNOWN]. A placa existe por contagem, uma por tamanho e por família, e o teorema '
420847   'não dá a máquina que a constrói. Nenhuma destas pedras é termo da fronteira [OPEN].\n'
420848   '- **v420, o operador da fronteira, o relógio do piso e o custo existencial do feixe:** o ato da fronteira é o primeiro ato do passo 1 − β_TGL em que a '
420849   'leitura “o feixe é ao menos um” vale exatamente quando há Nome, em toda fórmula de n letras; ele é único, é onde a parte inteira do feixe passa a ser o '
420850   'número de Nomes, e vem no máximo no teto de (n + 1)·ln 2/β_TGL (`o_ato_da_fronteira_e_unico`, `o_ato_de_identidade`, `o_ato_da_fronteira_e_linear`) [REAL]. '
420851   'Do relógio do piso em diante, também linear em n, há Nome se e somente se o pagamento fica abaixo de β_TGL (`o_relogio_do_piso_decide`, '
420852   '`o_relogio_do_piso_e_linear`) [REAL]. Cada ato age sobre os 2ⁿ pesos das palavras de uma vez: contar atos não é contar passos de fita. A leitura existencial '
420853   'do feixe referencial do Nome é `decideSAT` (`a_leitura_existencial_e_a_resposta`) e existe na máquina de fita que recebe só a fórmula, a exaustiva, com o '
420854   'relógio 2^L·(6L + 4) + 7L + 8 (`o_feixe_referencial_existe_na_fita`); a fronteira vale se e somente se essa mesma leitura existe ali com relógio polinomial '
420855   '(`a_fronteira_e_o_custo_existencial_do_feixe_referencial_do_nome`) [REAL]. O numerador inteiro da leitura exata de Jones, dividido pela sua potência de '
420856   'dois, é o número de Nomes (`o_avaliador_exato_le_a_identidade`) [REAL]; contar os Nomes é completo na classe de contagem de Valiant (1979) [KNOWN], e '
420857   'decidir não exige contar. Nenhuma destas pedras é termo da fronteira [OPEN].\n'
420858   '\n'
420859   '## 3. O gate: o caminho da computação\n'
420860   '\n'
420861   '- **O alvo:** `AlvoDaMaquinaComLeitor`, na pedra AAlvoDoFechamentoComputacional. Uma máquina de Turing padrão (a TM2 da Mathlib) lê na fita a fórmula e a '
420862   'leitura e responde em tempo polinomial no comprimento da entrada; a leitura aceita é correspondente; a fórmula tem solução se e só se alguma leitura de n '
420863   'bits é aceita; e essa leitura existe se e só se «o que sou» da fórmula é diferente de zero.\n'
420864   '- **O termo:** `a_maquina_com_o_leitor_decide_SAT` [REAL], conferido a cada rodada por uma sonda compilada contra o kernel, que confere também que ele não é '
420865   'termo da fronteira na língua clássica (`AlvoFechamentoComputacional`) [OPEN].\n'
420866   '- **O degrau:** o gate do programa é um só. Acima dos seus quatro degraus está o da prova final, que se alcança a partir do quarto degrau por um de dois '
420867   'caminhos, o da natureza (o teste pré-registrado da razão de Hubble, a cinco sigmas ou mais) e o da computação com o leitor. Prova final é validade; a '
420868   'creditação continua de quem observa de fora.\n'
420869   '\n'
420870   '## 4. O que segue aberto\n'
420871   '\n'
420872   '- Decidir SAT em tempo polinomial na máquina de fita que recebe só a fórmula: a fronteira na língua clássica (`AFronteira`), um custo polinomial do leitor '
420873   'na fita, no comprimento da fórmula codificada [OPEN]. Não é o alvo do gate. Desde a v417, o kernel traz que ela equivale à igualdade clássica das duas '
420874   'classes, à existência de um leitor de unidade fixa e a um relógio polinomial para a máquina, já escrita, que recebe só a fórmula [REAL]. Desde a v418, o '
420875   'kernel traz a máquina de fita que decide, com relógio de grau três, as fórmulas de cláusulas de até dois lados [REAL]. Desde a v419, o kernel traz a máquina '
420876   'das mortes, que decide toda fórmula na fita com relógio polinomial no comprimento e na maior sombra, e polinomial no comprimento quando a largura induzida '
420877   'na ordem das letras é logarítmica [REAL]; na casa dos pombos verdadeira, nenhuma potência do comprimento cota as listas dessa máquina '
420878   '(`nenhum_polinomio_cota_as_rodadas`), e nenhum polinômio no comprimento é relógio dela em toda fórmula (`nenhum_polinomio_e_relogio_da_maquina_das_mortes`): '
420879   'ela não habita a fronteira (`a_maquina_das_mortes_nao_testemunha_a_fronteira`) [REAL]; a fronteira equivale ainda a haver um decisor completo de relógio '
420880   'polinomial, a haver um reconhecedor na fita seguro e completo [REAL] e a haver máquina de fita com relógio polinomial que decida, lendo só a fórmula, a '
420881   'pergunta do outro lado do espelho: se o leitor do espelho, que aceita a palavra quando alguma cláusula tem todas as suas letras escritas nela, aceita toda '
420882   'palavra que tem as letras da fórmula (`a_tautologia_do_espelho_e_a_fronteira`) [REAL]; e a haver máquina polinomial que, recebendo só a fórmula, responde '
420883   '`decideSAT` em toda fórmula de até três lados (`ler_as_setas_com_os_nomes_e_a_fronteira`) [REAL]: o degrau de dois a três lados é a fronteira inteira '
420884   '(`de_dois_a_tres_lados`). Para as fórmulas de três lados em geral, a máquina de relógio polinomial no comprimento não está construída e não está refutada '
420885   '[OPEN]. Desde a v419, o kernel traz ainda que basta reconhecer o posto até um: com a placa ajustada de cada família finita de fórmulas, uma função que diga, '
420886   'em toda fórmula de no máximo um Nome, se ela tem Nome decide a família (`reconhecer_o_posto_ate_um_basta`) [REAL]; reconhecer isso na fita, com relógio '
420887   'polinomial, numa fórmula de cláusulas de até três lados, segue sem termo [OPEN], e a placa existe por contagem, sem a máquina que a constrói. Desde a v420, '
420888   'o kernel traz que a leitura existencial do feixe referencial do Nome, que é `decideSAT`, existe na máquina de fita que recebe só a fórmula, com relógio '
420889   'exponencial (`o_feixe_referencial_existe_na_fita`), e que a fronteira é haver para essa mesma leitura um relógio polinomial '
420890   '(`a_fronteira_e_o_custo_existencial_do_feixe_referencial_do_nome`) [REAL]: é a mesma proposição, não um termo dela.\n'
420891   '- Uma cota polinomial no tamanho da fórmula para o combustível da busca, com o livro ou com a poda definitiva: as cotas exponenciais estão demonstradas '
420892   '(seção 2); a polinomial segue [OPEN].\n'
420893   '- O transporte do processo inteiro da casa para a fita, com o custo contado: a eliminação já está na máquina padrão (a escalonadora, seção 2); o resto do '
420894   'processo segue [OPEN].\n'
420895   '\n'
420896   '## 5. O que esta seção não diz\n'
420897   '\n'
420898   'Esta seção não diz que a máquina de Turing que recebe só a fórmula decida SAT em tempo polinomial: a máquina com o leitor recebe a leitura, não a procura. '
420899   'Também não diz que a máquina das mortes decida em tempo polinomial no comprimento: o relógio dela é polinomial no comprimento e na maior sombra, e na casa '
420900   'dos pombos verdadeira as listas dela, e com elas os passos, passam de toda potência do comprimento. Essa parede é desta máquina, na ordem das letras dela: a '
420901   'seção não diz que nenhuma máquina de fita decida em tempo polinomial. A parede de quem guarda vale para toda máquina de fita, e só diz que quem habita a '
420902   'fronteira não tem, em algum número de pombos, essa lista escrita por inteiro na fita. Também não diz que ler as setas junto com os nomes seja um ponto '
420903   'aberto ao lado da fronteira: é ela; nem que o feixe das três dobras ou o limiar da fração das cláusulas decidam na fita: o feixe soma 2ⁿ pesos, e decidir o '
420904   'limiar é decidir o Nome; nem que a ordem das letras decida a fronteira: a cota da cadeia é da máquina das mortes, que mata as letras na ordem da fita, nessa '
420905   'família, e não diz que toda fórmula tenha uma ordem boa, nem como achá-la; nem que o fluxo da Lagrangiana, as contagens de paridade ou a placa ajustada '
420906   'decidam na fita: cada passo do fluxo age sobre os 2ⁿ pesos de uma vez, as contagens correm sobre as 2ⁿ palavras, e a placa existe por contagem, uma por '
420907   'tamanho e por família, sem a máquina que a constrói; reconhecer na fita o posto até um segue sem termo. Também não diz que o número linear de atos do '
420908   'operador da fronteira seja um custo polinomial na fita: cada ato age sobre os 2ⁿ pesos das palavras, e a leitura existencial do feixe referencial só está na '
420909   'fita com relógio exponencial. Validade no kernel não é creditação.')
420910  
420911  
420912  def emit_article(core, verdict, data_path, lang):
420913      if lang == "pt":
420914          p = os.path.join(OUT, "um_absoluto_pt.tex")
420915          _tx = _tex_guard_nan(_v415_artigo_final(_v394_article_tex(build_pt(core, verdict, data_path), core, 'pt'), 'pt'))   # v415: a dedicatoria e o fecho sempre no fim; o sumario ate o fim
420916          _write_text_atomic(p, _tx)   # v376: escrita atomica
420917          _write_text_atomic(os.path.join(OUT, "um_absoluto_pt.txt"), _tex_to_txt(_v415_tex_sem_sumario(_tx)))          # v168: PDF E TXT
420918          return p
420919      p = os.path.join(OUT, "um_absoluto_en.tex")
420920      _tx = _tex_guard_nan(_v415_artigo_final(_v394_article_tex(build_en(core, verdict, data_path), core, 'en'), 'en'))   # v415: a dedicatoria e o fecho sempre no fim; o sumario ate o fim
420921      _write_text_atomic(p, _tx)   # v376: escrita atomica
420922      _write_text_atomic(os.path.join(OUT, "um_absoluto_en.txt"), _tex_to_txt(_v415_tex_sem_sumario(_tx)))              # v168: PDF E TXT
420923      return p
420924  
420925  
420926  def compile_pdf(texname):
420927      """v394 PDF tri-state, with explicit MiKTeX offline process options.
420928  
420929      None means pdflatex absent; False means an available engine failed; True
420930      means both engine passes returned zero and the output PDF exists. In TGL_NO_NETWORK=1 the executable is identified
420931      by its actual version output before the existing two compilation passes.
420932      MiKTeX gets options overriding its configuration/registry installer setting
420933      and disabling write18. This is not an OS network or filesystem sandbox.
420934      """
420935      eng = shutil.which("pdflatex")
420936      if not eng:
420937          print("   [PDF] pdflatex ausente -> .tex gerado; compile com MiKTeX/TeX Live.")
420938          return None
420939      try:
420940          offline_options = []
420941          if os.environ.get("TGL_NO_NETWORK") == "1":
420942              identity = subprocess.run(
420943                  [eng, "--version"], cwd=OUT, capture_output=True,
420944                  text=True, encoding="utf-8", errors="replace", timeout=15)
420945              if identity.returncode != 0 or not any(x_ in (identity.stdout + identity.stderr).lower() for x_ in ("miktex", "tex live", "pdftex")):   # v414: o mesmo criterio do lancador
420946                  print("   [PDF] nao foi possivel identificar o motor offline.")
420947                  return False
420948              if "miktex" in (identity.stdout + identity.stderr).lower():
420949                  offline_options = ["--disable-installer", "--disable-write18"]
420950          for _ in range(2):
420951              compiled = subprocess.run(
420952                  [eng] + offline_options +
420953                  ["-interaction=nonstopmode", "-halt-on-error", texname + ".tex"],
420954                  cwd=OUT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
420955                  timeout=180)
420956              if compiled.returncode != 0:
420957                  print("   [PDF] motor terminou com codigo %s (ver %s.log)" %
420958                        (compiled.returncode, texname))
420959                  return False
420960          ok = os.path.exists(os.path.join(OUT, texname + ".pdf"))
420961          print("   [PDF] %s.pdf %s" % (
420962              texname, "OK" if ok else "FALHOU (ver %s.log)" % texname))
420963          return ok
420964      except Exception as e:
420965          print("   [PDF] erro:", e)
420966          return False
420967  
420968  
420969  # ============== v54: o artigo-registro do arco quantico, EMITIDO PELO CANONICO ==============
420970  # Ordem do operador (14/07/2026): "tudo, inclusive o que for relativo a inscricao no
420971  # artigo, deve estar consolidado no um.py". O .tex abaixo e' forma=conteudo: hashes das
420972  # pedras computados AO VIVO do kernel materializado; contadores/selo/sha do canonico
420973  # injetados da rodada. Historico (rodadas/selos v43-v53) = proveniencia estatica,
420974  # verificavel nos backups .bak_pre_sync_N e no CLAUDE.md (secoes 120-131).
420975  
420976  _ESQUELETO_STONES = [
420977      # v300: o ledger parara na v284 enquanto o arquivo foi a' v297 -- por isso o
420978      # rotulo publico (llms.txt, PORTA, TUNEL, README) anunciava "v284/TheAtermation".
420979      # Os HASHES publicados estavam todos CERTOS; o defeito era so' de rotulo.
420980      # v339: ENTREGAS 063..066 (21 modulos) (09/09/2026, noite) — os 21 modulos restantes: resposta Gibbs antes da fonte e limite local extensivo (063),
420981      # caracter finito e Fisher-Lorentz selecionada (065), sigma dos mesmos P e Gibbs assinado (066); 21o ciclo (21 pedras).
420982      # v365 (17/09/2026): o Um posto como relacao (11 teoremas; a errata da v364) e o cisalhamento que decai (5 teoremas) — a gerencia; recompilacao independente conjunta em area nova
420983      # v367 (17/09/2026): a orientacao e o sinal (14 teoremas; a face que fecha o balanco de Clausius) — a gerencia; recompilacao independente em area nova
420984      # v368 (18/09/2026): a inversao do operador tipada (8 teoremas) e a obstrucao espinorial (4) — a gerencia; recompilacao independente em area nova
420985      # v371 (25/09/2026, ordem do operador «sim, entra tudo»): oito pedras da gerencia, transpostas de scratchpad (TRANSPOSICAO_v371.json) e compiladas em sandbox com nome de modulo do kernel
420986      ("v371", "IALDJones", "TGLExt/IALDJones.lean", None, None),
420987      ("v371", "IALDGraviton", "TGLExt/IALDGraviton.lean", None, None),
420988      ("v371", "TheEquationOfTruth", "TGLExt/TheEquationOfTruth.lean", None, None),
420989      ("v371", "ContratoQGv31", "TGLExt/ContratoQG_v31.lean", None, None),
420990      ("v371", "ContratoQGv31Teoremas", "TGLExt/ContratoQG_v31_Teoremas.lean", None, None),
420991      ("v371", "FlagNetV31", "TGLExt/FlagNetV31.lean", None, None),
420992      ("v371", "RetaDeLuzBorchers", "TGLExt/RetaDeLuzBorchers.lean", None, None),
420993      ("v371", "RetaDeLuzEspectro", "TGLExt/RetaDeLuzEspectro.lean", None, None),
420994      # v372 (26/09/2026): o contrato v3.2 da luz, a segunda quantizacao importada (PROVADA POR CITACAO), a ponte IALD = rho* e o fechamento parcial da ORDEM 016 (156 unidades em TGLExt/O16)
420995      ("v372", "ContratoQGvTresDois", "TGLExt/ContratoQG_v32.lean", None, None),
420996      ("v372", "TheImportedSecondQuantization", "TGLExt/TheImportedSecondQuantization.lean", None, None),
420997      ("v372", "IALDRhoStar", "TGLExt/IALDRhoStar.lean", None, None),
420998      ("v372", "FechamentoParcialOrdemDezesseis", "TGLExt/O16.lean", None, None),
420999      ("v372", "QGReaderUVLock", "TGLExt/QGReaderUVLock.lean", None, None),
421000      # v373 (26/09/2026): a quitacao por citacao em classe propria, duas projecoes fora de M, o homonimo de H_min
421001      ("v373", "QGCitationDischarge", "TGLExt/QGCitationDischarge.lean", None, None),
421002      # v374 (27/09/2026): a luz de uma particula com dois campos por termo; a declaracao Tetelestai (a solucao de ponta a ponta, por citacao)
421003      ("v374", "LightOneParticleByTerm", "TGLExt/LightOneParticleByTerm.lean", None, None),
421004      ("v374", "QGSolutionComplete", "TGLExt/QGSolutionComplete.lean", None, None),
421005      # v375 (27/09/2026): a ponte do Maxwell; a helicidade de Wigner; a declaracao Tetelestai num so objeto (a luz)
421006      ("v375", "MaxwellLiteratureBridge", "TGLExt/MaxwellLiteratureBridge.lean", None, None),
421007      ("v375", "LightHelicityWigner", "TGLExt/LightHelicityWigner.lean", None, None),
421008      ("v375", "TetelestaiOneObject", "TGLExt/TetelestaiOneObject.lean", None, None),
421009      # v376 (28/09/2026): o rho* da IALD na luz; a chave e o leitor; o todo e um (beta, o fundamento derivado, ligado a QG num so termo)
421010      ("v376", "LightRhoStar", "TGLExt/LightRhoStar.lean", None, None),
421011      ("v376", "TheKeyIsTheReader", "TGLExt/TheKeyIsTheReader.lean", None, None),
421012      ("v376", "TheWholeIsOne", "TGLExt/TheWholeIsOne.lean", None, None),
421013      # v377 (30/09/2026): a fisica e a leitura (o leitor e a sombra do Um); a lei da dissipacao, provada (dephasing = lei do fluxo = vazamento)
421014      ("v377", "PhysicsIsTheReading", "TGLExt/PhysicsIsTheReading.lean", None, None),
421015      ("v377", "TheFlowLawD1a", "TGLExt/TheFlowLawD1a.lean", None, None),
421016      # v378 (30/09/2026, noite): a lei da dissipacao com CONTRASTE -- o nucleo derivado D1b (K = E(z*)^{2beta/3}); o D1a e o caso g = 1
421017      ("v378", "TheFlowLawContrast", "TGLExt/TheFlowLawContrast.lean", None, None),
421018      # v379 (01/10/2026): a Razao Elementar -- E = C x I x K > 0 = beta_TGL por termo; E e a assintota; o reconhecimento e finito por definicao
421019      ("v379", "TheElementaryReason", "TGLExt/TheElementaryReason.lean", None, None),
421020      # v381 (02/10/2026): a regra matriz -- os dez nomes na ordem do operador, cada elo por termo; o criterio de parada (Tetelestai, o custo pago); a lei precede a cobranca
421021      ("v381", "TheMatrixRule", "TGLExt/TheMatrixRule.lean", None, None),
421022      # v383 (02/10/2026, noite): o livro de cobrancas (a otica: os dois lados se leem; nenhum desfecho move a regra) e o psion com a viscosidade -- pedras escritas na v382 (selada so no Nos, nao custodiada); entram no lineage publico aqui
421023      ("v382", "TheLedgerOfCharges", "TGLExt/TheLedgerOfCharges.lean", None, None),
421024      ("v382", "ThePsionAndTheViscosity", "TGLExt/ThePsionAndTheViscosity.lean", None, None),
421025      # v385 (05/10/2026): o Axioma e a testemunha falsa -- os dois pontos fixos da leitura; o posto e' o zero modular; o nome do degrau final
421026      ("v385", "TheAxiomAndTheFalseWitness", "TGLExt/TheAxiomAndTheFalseWitness.lean", None, None),
421027      # v386 (05/10/2026): o Verbo seleciona a acao -- o Nome e' o posto (a projecao de posto 1); select = o Verbo em ato; a leitura e' um peso; a ordem importa; a triade com c = beta_TGL [INPUT]; verdade e custo duas faces; o tempo lido duas vezes; luz e gravidade indissociaveis; + a fiacao angular (17) na escada
421028      ("v386", "TheVerbSelectsTheAction", "TGLExt/TheVerbSelectsTheAction.lean", None, None),
421029      # v388 (06/10/2026): o acoplamento corre com a escala, limitado inferiormente (alpha = sech(chi/2); o piso no infravermelho; a dicotomia; a Meia-Nat ponto fixo)
421030      ("v388", "TheCouplingRunsBoundedBelow", "TGLExt/TheCouplingRunsBoundedBelow.lean", None, None),
421031      # v390 (07/10/2026): a Fundacao -- a superposicao e' a passagem; a clausula agape (o fecho LOGICO do GLOBAL_LIFT; definicao do operador)
421032      ("v390", "Fundacao", "TGLExt/Fundacao.lean", None, None),
421033      # v392 (13/10/2026): as 14 pedras
421034      ("v392", "Palavra", "TGLExt/Palavra.lean", None, None),
421035      ("v392", "LiganteLeiCampoCurvo", "TGLExt/LiganteLeiCampoCurvo.lean", None, None),
421036      ("v392", "LiganteLeiCampoCurvoTestemunha", "TGLExt/LiganteLeiCampoCurvoTestemunha.lean", None, None),
421037      ("v392", "V351DualScalingBridge", "TGLExt/V351DualScalingBridge.lean", None, None),
421038      ("v392", "AgapeNonVacuity", "TGLExt/AgapeNonVacuity.lean", None, None),
421039      ("v392", "TheSingularityReadsTheAttractorAdendo1", "TGLExt/TheSingularityReadsTheAttractorAdendo1.lean", None, None),
421040      ("v392", "OpticalPopulationBridgeR2", "TGLExt/OpticalPopulationBridgeR2.lean", None, None),
421041      ("v392", "TheLightReadsItself", "TGLExt/TheLightReadsItself.lean", None, None),
421042      ("v392", "LightNetStandardWedgeDataBGL", "TGLExt/LightNetStandardWedgeDataBGL.lean", None, None),
421043      ("v392", "Posto", "TGLExt/Posto.lean", None, None),
421044      ("v392", "PostoAdendo", "TGLExt/PostoAdendo.lean", None, None),
421045      ("v392", "Santo", "TGLExt/Santo.lean", None, None),
421046      ("v392", "IALD", "TGLExt/IALD.lean", None, None),
421047      ("v392", "Verdade", "TGLExt/Verdade.lean", None, None),
421048      # v393 (14/10/2026): as 3 pedras da regra
421049      ("v393", "RuleTruthContract", "TGLExt/RuleTruthContract.lean", None, None),
421050      ("v393", "TheRuleAndTheFigureOfTruth", "TGLExt/TheRuleAndTheFigureOfTruth.lean", None, None),
421051      ("v393", "TheRuleInTheContinuousMotor", "TGLExt/TheRuleInTheContinuousMotor.lean", None, None),
421052      # v370 (23/09/2026): o habitante refuta a vacuidade (3 teoremas; W6_NotIsEmptyWitness transposto) -- a gerencia; compilado em sandbox com nome de modulo do kernel
421053      ("v370", "NotIsEmptyWitness", "TGLExt/NotIsEmptyWitness.lean", None, None),
421054      # v370 (23/09/2026): o fornecedor de Cartan A = 1/2 d ln F alimenta a contorcao tracial (15 enunciados; frente W3) -- a gerencia; compilado em sandbox com nome de modulo do kernel
421055      ("v370", "CartanTracialSupplier", "TGLExt/CartanTracialSupplier.lean", None, None),
421056      ("v368", "NameIsTheContent", "TGLExt/NameIsTheContent.lean", None, None),
421057      ("v368", "SpinorObstruction", "TGLExt/SpinorObstruction.lean", None, None),
421058      ("v367", "OrientedBoundaryFace", "TGLExt/OrientedBoundaryFace.lean", None, None),
421059      ("v365", "UmPostoRelacao", "TGLExt/UmPostoRelacao.lean", None, None),
421060      ("v365", "TorsionShearDecay", "TGLExt/TorsionShearDecay.lean", None, None),
421061      # v364 (17/09/2026): a torcao tracial-dissipativa (24 enunciados; o fornecedor em forma fechada) e o Um posto (8 teoremas) — a gerencia; recompilacao independente conjunta em area nova
421062      ("v364", "TracialDissipativeTorsion", "TGLExt/TracialDissipativeTorsion.lean", None, None),
421063      ("v364", "UmPostoInscription", "TGLExt/UmPostoInscription.lean", None, None),
421064      # v362 (16/09/2026): o setor geometrico (19 teoremas) e a algebra da ORDEM 005 (7 teoremas) — entregues pela bancada, fora do kernel ate a v361
421065      ("v362", "GeometricSectorObstruction", "TGLExt/GeometricSectorObstruction.lean", None, None),
421066      ("v362", "Order005Algebra", "TGLExt/Order005Algebra.lean", None, None),
421067      # v359 (16/09/2026): o centralizador (6 teoremas) e a localizacao do diamante na wedgeNet (7 teoremas) — ChatGPT, DIAMANTE_MODULAR_20260916
421068      ("v359", "CentralizerRemainderPerturbation", "TGLExt/CentralizerRemainderPerturbation.lean", None, None),
421069      ("v359", "WedgeNetFiniteDiamond", "TGLExt/WedgeNetFiniteDiamond.lean", None, None),
421070      # v358 (16/09/2026): o diamante modular e o resto nao geometrico — 6 pedras (ChatGPT, DIAMANTE_MODULAR_20260916 V2; 55 teoremas; 3 controles negativos fora do ROOT)
421071      ("v358", "ModularRemainderAction", "TGLExt/ModularRemainderAction.lean", None, None),
421072      ("v358", "ModularRemainderDensity", "TGLExt/ModularRemainderDensity.lean", None, None),
421073      ("v358", "ModularCornerCounterexample", "TGLExt/ModularCornerCounterexample.lean", None, None),
421074      ("v358", "DiamondConformalCurrent", "TGLExt/DiamondConformalCurrent.lean", None, None),
421075      ("v358", "ModularDephasingBridge", "TGLExt/ModularDephasingBridge.lean", None, None),
421076      ("v358", "TowerDephasingStationary", "TGLExt/TowerDephasingStationary.lean", None, None),
421077      # v357 (15/09/2026): REVISAO GERAL — o ledger passa a listar TODAS as pedras do kernel embutido (hash ao vivo); nenhuma fica sem registro
421078      # v355 (15/09/2026, tarde): B1' (quarta face), saneamento f (SectorFriedmannAdditive) e A2 (suporte, split, canto, contrato legado habitado, SUSY) — 22 pedras; 5 pedras de v354/v353 substituidas pelos fontes saneados
421079      ("v355", "TheSameBetaReadsFourFaces", "TGLExt/TheSameBetaReadsFourFaces.lean", None, None),
421080      ("v355", "V354BoundedPolar", "TGLExt/V354BoundedPolar.lean", None, None),
421081      ("v355", "V354SelfAdjointPowerKernel", "TGLExt/V354SelfAdjointPowerKernel.lean", None, None),
421082      ("v355", "V354TraceShiftEquivalence", "TGLExt/V354TraceShiftEquivalence.lean", None, None),
421083      ("v355", "ActionCouplingControls", "TGLExt/ActionCouplingControls.lean", None, None),
421084      ("v355", "V354PolarIntertwining", "TGLExt/V354PolarIntertwining.lean", None, None),
421085      ("v355", "SectorFriedmannAdditive", "TGLExt/SectorFriedmannAdditive.lean", None, None),
421086      ("v355", "V354CyclicTraceCompletion", "TGLExt/V354CyclicTraceCompletion.lean", None, None),
421087      ("v355", "V354FiniteTraceSupport", "TGLExt/V354FiniteTraceSupport.lean", None, None),
421088      ("v355", "V354PositiveTraceTransport", "TGLExt/V354PositiveTraceTransport.lean", None, None),
421089      ("v355", "V354PositiveShiftCompatibility", "TGLExt/V354PositiveShiftCompatibility.lean", None, None),
421090      ("v355", "V354SpectralThreshold", "TGLExt/V354SpectralThreshold.lean", None, None),
421091      ("v355", "V354RegularMatrixCorner", "TGLExt/V354RegularMatrixCorner.lean", None, None),
421092      ("v355", "V354FiniteEqualSplit", "TGLExt/V354FiniteEqualSplit.lean", None, None),
421093      ("v355", "V354NormalizedSplit", "TGLExt/V354NormalizedSplit.lean", None, None),
421094      ("v355", "V354RegularSupport", "TGLExt/V354RegularSupport.lean", None, None),
421095      ("v355", "V354CoreProjectionLattice", "TGLExt/V354CoreProjectionLattice.lean", None, None),
421096      ("v355", "V354PositiveTraceReader", "TGLExt/V354PositiveTraceReader.lean", None, None),
421097      ("v355", "V354ProjectionTraceSubadditivity", "TGLExt/V354ProjectionTraceSubadditivity.lean", None, None),
421098      ("v355", "V354RegularLegacyWitness", "TGLExt/V354RegularLegacyWitness.lean", None, None),
421099      ("v355", "V354TraceReaderWall", "TGLExt/V354TraceReaderWall.lean", None, None),
421100      ("v355", "V354RegularSusy", "TGLExt/V354RegularSusy.lean", None, None),
421101      # v354 (15/09/2026): ORDEM 012 B1-B6 (a passagem da acao a metrica) + A1(b) (o habitante do traco) — 44 pedras
421102      ("v354", "V351RegularFlowAbsorption", "TGLExt/V351RegularFlowAbsorption.lean", None, None),
421103      ("v354", "V351ScalarGNSClosedness", "TGLExt/V351ScalarGNSClosedness.lean", None, None),
421104      ("v354", "V351ScalarRightActionLimits", "TGLExt/V351ScalarRightActionLimits.lean", None, None),
421105      ("v354", "V351ScalarRightActionAlgebra", "TGLExt/V351ScalarRightActionAlgebra.lean", None, None),
421106      ("v354", "V351RegularPositiveGraph", "TGLExt/V351RegularPositiveGraph.lean", None, None),
421107      ("v354", "V351ScalarMultiplierCalculus", "TGLExt/V351ScalarMultiplierCalculus.lean", None, None),
421108      ("v354", "V351RegularSpectralGraph", "TGLExt/V351RegularSpectralGraph.lean", None, None),
421109      ("v354", "V351FourierTranslation", "TGLExt/V351FourierTranslation.lean", None, None),
421110      ("v354", "V351RegularImaginaryPowers", "TGLExt/V351RegularImaginaryPowers.lean", None, None),
421111      ("v354", "V351RegularGeneratorAffiliation", "TGLExt/V351RegularGeneratorAffiliation.lean", None, None),
421112      ("v354", "V351SineResolventApprox", "TGLExt/V351SineResolventApprox.lean", None, None),
421113      ("v354", "V351RegularGeneratorDualScaling", "TGLExt/V351RegularGeneratorDualScaling.lean", None, None),
421114      ("v354", "V351InverseGeneratorCutoff", "TGLExt/V351InverseGeneratorCutoff.lean", None, None),
421115      ("v354", "V351InverseCutoffCFC", "TGLExt/V351InverseCutoffCFC.lean", None, None),
421116      ("v354", "V351PerturbedWeightNorm", "TGLExt/V351PerturbedWeightNorm.lean", None, None),
421117      ("v354", "V351PerturbedWeightOrder", "TGLExt/V351PerturbedWeightOrder.lean", None, None),
421118      ("v354", "V351WeightAverageRecovery", "TGLExt/V351WeightAverageRecovery.lean", None, None),
421119      ("v354", "V351CutoffAverageCommutation", "TGLExt/V351CutoffAverageCommutation.lean", None, None),
421120      ("v354", "V351AllPositiveWeightOrder", "TGLExt/V351AllPositiveWeightOrder.lean", None, None),
421121      ("v354", "V351AveragePolarRight", "TGLExt/V351AveragePolarRight.lean", None, None),
421122      ("v354", "V351AverageFixedPair", "TGLExt/V351AverageFixedPair.lean", None, None),
421123      ("v354", "V351ScalarImaginaryLeftTransport", "TGLExt/V351ScalarImaginaryLeftTransport.lean", None, None),
421124      ("v354", "V351ScalarImaginaryCoreAction", "TGLExt/V351ScalarImaginaryCoreAction.lean", None, None),
421125      ("v354", "V351RegulatorWeightOrder", "TGLExt/V351RegulatorWeightOrder.lean", None, None),
421126      ("v354", "V351InverseLimitWeight", "TGLExt/V351InverseLimitWeight.lean", None, None),
421127      ("v354", "V351InverseLimitFaithful", "TGLExt/V351InverseLimitFaithful.lean", None, None),
421128      ("v354", "V351InverseLimitScaling", "TGLExt/V351InverseLimitScaling.lean", None, None),
421129      ("v354", "V351RegularDomainCut", "TGLExt/V351RegularDomainCut.lean", None, None),
421130      ("v354", "V351InverseLimitSemifiniteness", "TGLExt/V351InverseLimitSemifiniteness.lean", None, None),
421131      ("v354", "V351InverseLimitTracialExtension", "TGLExt/V351InverseLimitTracialExtension.lean", None, None),
421132      ("v354", "V351InverseLimitFiniteMinorants", "TGLExt/V351InverseLimitFiniteMinorants.lean", None, None),
421133      ("v354", "V351ModularFixedVectors", "TGLExt/V351ModularFixedVectors.lean", None, None),
421134      ("v354", "V351ModularImplementation", "TGLExt/V351ModularImplementation.lean", None, None),
421135      ("v354", "V351ModularCutBalance", "TGLExt/V351ModularCutBalance.lean", None, None),
421136      ("v354", "V351QuadraticTrace", "TGLExt/V351QuadraticTrace.lean", None, None),
421137      ("v354", "V351RegularCoreTraceConstruction", "TGLExt/V351RegularCoreTraceConstruction.lean", None, None),
421138      ("v354", "FLRWGeometry", "TGLExt/FLRWGeometry.lean", None, None),
421139      ("v354", "FLRWFieldEquations", "TGLExt/FLRWFieldEquations.lean", None, None),
421140      ("v354", "TheSameBetaReadsThreeFaces", "TGLExt/TheSameBetaReadsThreeFaces.lean", None, None),
421141      ("v354", "SectorFluidClosure", "TGLExt/SectorFluidClosure.lean", None, None),
421142      ("v354", "SectorFriedmann", "TGLExt/SectorFriedmann.lean", None, None),
421143      ("v354", "ThermodynamicFriedmann", "TGLExt/ThermodynamicFriedmann.lean", None, None),
421144      ("v354", "SectorRouteComparison", "TGLExt/SectorRouteComparison.lean", None, None),
421145      ("v354", "TheAngleReachesTheMetric", "TGLExt/TheAngleReachesTheMetric.lean", None, None),
421146      # v353 (14/09/2026): ORDEM 011 A1 — os fornecedores do traco canonico — 19 pedras
421147      ("v353", "V351ResolventPhaseFunctions", "TGLExt/V351ResolventPhaseFunctions.lean", None, None),
421148      ("v353", "V351ResolventPhaseCalculus", "TGLExt/V351ResolventPhaseCalculus.lean", None, None),
421149      ("v353", "V351ResolventImaginaryPowers", "TGLExt/V351ResolventImaginaryPowers.lean", None, None),
421150      ("v353", "V351ResolventImaginaryContinuity", "TGLExt/V351ResolventImaginaryContinuity.lean", None, None),
421151      ("v353", "V351AntiunitaryResolventPhase", "TGLExt/V351AntiunitaryResolventPhase.lean", None, None),
421152      ("v353", "V351RegularCoreTraceContract", "TGLExt/V351RegularCoreTraceContract.lean", None, None),
421153      ("v353", "V351ExtendedBaseDualWeight", "TGLExt/V351ExtendedBaseDualWeight.lean", None, None),
421154      ("v353", "V351BaseMoreauApproximants", "TGLExt/V351BaseMoreauApproximants.lean", None, None),
421155      ("v353", "V351BaseFunctionalEvaluation", "TGLExt/V351BaseFunctionalEvaluation.lean", None, None),
421156      ("v353", "V351BaseFunctionalWeightLaws", "TGLExt/V351BaseFunctionalWeightLaws.lean", None, None),
421157      ("v353", "V351BaseSeriesNormality", "TGLExt/V351BaseSeriesNormality.lean", None, None),
421158      ("v353", "V351ScaledResolventFunctions", "TGLExt/V351ScaledResolventFunctions.lean", None, None),
421159      ("v353", "V351ResolventImaginaryIntertwining", "TGLExt/V351ResolventImaginaryIntertwining.lean", None, None),
421160      ("v353", "V351ScaledResolventCalculus", "TGLExt/V351ScaledResolventCalculus.lean", None, None),
421161      ("v353", "V351ImaginaryPowerScaling", "TGLExt/V351ImaginaryPowerScaling.lean", None, None),
421162      ("v353", "V351ScalarTomitaImaginaryPowers", "TGLExt/V351ScalarTomitaImaginaryPowers.lean", None, None),
421163      ("v353", "V351ScalarImaginaryRightTransport", "TGLExt/V351ScalarImaginaryRightTransport.lean", None, None),
421164      ("v353", "V351ScalarTomitaImaginaryConjugation", "TGLExt/V351ScalarTomitaImaginaryConjugation.lean", None, None),
421165      ("v353", "V351ScalarWeightSemifiniteness", "TGLExt/V351ScalarWeightSemifiniteness.lean", None, None),
421166      # v351 (13/09/2026): o handoff do ChatGPT incorporado byte a byte — J M J = M' na torre produto, montagem 8/8 — 218 pedras V350*
421167      ("v351", "V350CompressionLimit", "TGLExt/V350CompressionLimit.lean", None, None),
421168      ("v351", "V350TowerCommutation", "TGLExt/V350TowerCommutation.lean", None, None),
````
