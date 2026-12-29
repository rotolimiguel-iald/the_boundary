<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 326 de 484 · reading edition, part 326 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 303.587 a 304.487 do um.py; bytes [61785659, 61859318) da fonte (o original exato desta faixa: `curl -L -r 61785659-61859317 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V417_SPECS` (l. 303.910)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0325.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0327.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0326.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
303587          '(\\texttt{saida\\_\\allowbreak{}no\\_\\allowbreak{}contrato\\_\\allowbreak{}do\\_\\allowbreak{}mathlib}); every run that halts pays at least one step '
303588          '(\\texttt{custo\\_\\allowbreak{}minimo\\_\\allowbreak{}um\\_\\allowbreak{}passo}) [REAL].',
303589          '\\item \\textbf{Three machines with the program written and the bound shown} (modules FinTM2Verificador, FinTM2Poco, FinTM2VerificadorCru, '
303590          'FinTM2PonteOutputsFunDe, FinTM2VerificadorNoContrato): the verifier checks the formula already paired with the witness in L + 2 steps '
303591          '(\\texttt{finTM2\\_\\allowbreak{}Verificador\\_\\allowbreak{}polyOutputs}); the machine of the well counts pigeons against holes in 2L + 3 steps, and '
303592          'its false excludes the injection (\\texttt{finTM2\\_\\allowbreak{}Poco\\_\\allowbreak{}polyOutputs}, '
303593          '\\texttt{poco\\_\\allowbreak{}verdict\\_\\allowbreak{}false\\_\\allowbreak{}implies\\_\\allowbreak{}unsat}); the raw verifier checks witness and '
303594          'formula on the raw tape in L$^2$ + 4L + 4 steps (\\texttt{finTM2\\_\\allowbreak{}VerificadorCru\\_\\allowbreak{}polyOutputs}, '
303595          '\\texttt{cruSpec\\_\\allowbreak{}encodeRawInput}); the three fulfil the output property with a bound '
303596          '(\\texttt{polyOutputs\\_\\allowbreak{}implica\\_\\allowbreak{}outputsFunDe}) [REAL]. With the final cleanup, the paired verifier ends in the halting '
303597          'configuration of the mathematical library in L + 2 steps and inhabits its polynomial class (\\texttt{verificadorLimpo\\_\\allowbreak{}saida}, '
303598          '\\texttt{o\\_\\allowbreak{}verificador\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}classe\\_\\allowbreak{}do\\_\\allowbreak{}mathlib}) '
303599          '[REAL]. The three receive the witness or the already classified contour: none decides the formula without a witness.',
303600          '\\item \\textbf{The machine that receives only the formula} (modules ODecisorExaustivo, OQueSeparaDaFronteira): a fixed standard machine, with five '
303601          'stacks and thirteen labels, receives only the formula on the tape, runs through the assignments as a binary counter, checks each one and stops in the '
303602          'halting configuration with the verdict (\\texttt{decisor\\_\\allowbreak{}saida}, '
303603          '\\texttt{o\\_\\allowbreak{}decisor\\_\\allowbreak{}exaustivo\\_\\allowbreak{}existe}, '
303604          '\\texttt{decideSAT\\_\\allowbreak{}e\\_\\allowbreak{}tm2\\_\\allowbreak{}computavel}) [REAL]. The clock shown is 2 to the power L, times 6L + 4, plus '
303605          '7L + 8, and it exceeds 2 to the power L (\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}do\\_\\allowbreak{}decisor}, '
303606          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}passa\\_\\allowbreak{}de\\_\\allowbreak{}dois\\_\\allowbreak{}a\\_\\allowbreak{}L}) [REAL]. The '
303607          'frontier is equivalent to the existence of a machine that computes the verdict in the encodings of the house with a clock dominated by a polynomial '
303608          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}); if the machine already written always stopped '
303609          'within a polynomial, the frontier would be inhabited with no other bridge '
303610          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}com\\_\\allowbreak{}relogio\\_\\allowbreak{}polinomial\\_\\allowbreak{}fecha}), '
303611          'and with the exponential clock it fulfils the same output '
303612          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}cumpre\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}relogio\\_\\allowbreak{}exponencial}) '
303613          '[REAL]. What separates this inhabitant from the frontier is one thing only: the clock [OPEN].',
303614          '\\item \\textbf{The target and what does not reach it} (modules PiIndexBoundFinTM2, APiSoFechaPelaMaquina, OZeroModularCustaUmPasso): given the '
303615          'machine with the output in polynomial time for every formula, the frontier closes (\\texttt{frontierStillOpen}: the machine is a hypothesis). The '
303616          'bound written without a machine model is satisfied by zero '
303617          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}declarada\\_\\allowbreak{}e\\_\\allowbreak{}trivial}, '
303618          '\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}sem\\_\\allowbreak{}maquina\\_\\allowbreak{}e\\_\\allowbreak{}gratuita}), and the only non-empty '
303619          'target is the frontier itself (\\texttt{o\\_\\allowbreak{}alvo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}maquina}) [REAL]. No machine '
303620          'delivers output in zero steps (\\texttt{em\\_\\allowbreak{}zero\\_\\allowbreak{}passos\\_\\allowbreak{}ninguem\\_\\allowbreak{}para}); hence the '
303621          'statement with clock zero is false for every machine '
303622          '(\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}zero\\_\\allowbreak{}nao\\_\\allowbreak{}habita}), every inhabitant of the frontier pays at '
303623          'least one step on every formula '
303624          '(\\texttt{toda\\_\\allowbreak{}testemunha\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}), '
303625          'and the frontier is exactly machine, two alphabets, polynomial and the output property '
303626          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}exatamente\\_\\allowbreak{}isto}) [REAL].',
303627          '\\item \\textbf{The general machine is the machine of the well} (modules FinTM2\\_IALD\\_Geral, AMaquinaGeralEOPoco): the general machine that is '
303628          'named is the same machine of the well and counts pigeons on every input '
303629          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}geral\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}poco}, '
303630          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}geral\\_\\allowbreak{}conta\\_\\allowbreak{}pombos}); the execution up to the halt has only one '
303631          'end (\\texttt{haltsInSteps\\_\\allowbreak{}e\\_\\allowbreak{}deterministica}); if, through some encoding of the formula in the alphabet of the well, '
303632          'it decided SAT, the verdict would already be in the encoding '
303633          '(\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}codificacao}) [REAL]. The statement that carries the name '
303634          'of open witness only says that a non-zero polynomial exists, and it holds without speaking of a machine '
303635          '(\\texttt{outputsFun\\_\\allowbreak{}IALD\\_\\allowbreak{}geral\\_\\allowbreak{}aberta}, '
303636          '\\texttt{a\\_\\allowbreak{}testemunha\\_\\allowbreak{}aberta\\_\\allowbreak{}nao\\_\\allowbreak{}fala\\_\\allowbreak{}da\\_\\allowbreak{}maquina}) '
303637          '[REAL]: it is not a term of the frontier.',
303638          '\\item \\textbf{The machine reads its own code} (module AMaquinaLeOProprioCodigo): for every partial computable function that receives a code and an '
303639          'input, there is a code whose execution is that function applied to itself '
303640          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}proprio\\_\\allowbreak{}codigo}), and every computable '
303641          'transformation of codes has a code that it does not change in what it computes '
303642          '(\\texttt{todo\\_\\allowbreak{}transformador\\_\\allowbreak{}de\\_\\allowbreak{}codigo\\_\\allowbreak{}tem\\_\\allowbreak{}ponto\\_\\allowbreak{}fixo}) '
303643          '[REAL]. They are the recursion theorems of Kleene and of Rogers [KNOWN], taken from the mathematical library. They do not count steps.',
303644          '\\item \\textbf{The search that reads the codes} (module ABuscaQueLeOsCodigos): one single search, written: with budget K, it reads the codes of '
303645          'number below K, runs each one on the formula with fuel below K and returns only the word it checked on the tape '
303646          '(\\texttt{a\\_\\allowbreak{}palavra\\_\\allowbreak{}que\\_\\allowbreak{}fica\\_\\allowbreak{}foi\\_\\allowbreak{}conferida}, '
303647          '\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}so\\_\\allowbreak{}devolve\\_\\allowbreak{}palavra\\_\\allowbreak{}conferida}); if it returns a '
303648          'word, the formula has a solution '
303649          '(\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}so\\_\\allowbreak{}responde\\_\\allowbreak{}na\\_\\allowbreak{}formula\\_\\allowbreak{}satisfazivel}); '
303650          'and it reaches every code (\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}alcanca\\_\\allowbreak{}todo\\_\\allowbreak{}codigo}) [REAL]. If some '
303651          'code finds the word of every formula with a solution with fuel covered by p in the length of the tape, this search finds it with budget p plus the '
303652          'number of the code plus one '
303653          '(\\texttt{se\\_\\allowbreak{}algum\\_\\allowbreak{}codigo\\_\\allowbreak{}acha\\_\\allowbreak{}depressa\\_\\allowbreak{}a\\_\\allowbreak{}busca\\_\\allowbreak{}tambem}) '
303654          "[REAL]; the number of the code does not depend on the formula. It is Levin's universal search [KNOWN], in the model of codes of the mathematical "
303655          'library: the fuel is that of the bounded evaluation of that library, not the step of the tape machine of the house, and the bridge between the two '
303656          'models is not here. The formula without a solution receives no answer from this search. The theorem does not say that the search is fast: it says '
303657          'that, if some machine is, this one is too [OPEN].',
303658          '\\item \\textbf{The no is the clock} (module ONaoEORelogio): on the formula without a solution the search that reads the codes returns no word, with '
303659          'any budget '
303660          '(\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}cala\\_\\allowbreak{}na\\_\\allowbreak{}formula\\_\\allowbreak{}sem\\_\\allowbreak{}solucao}); a '
303661          'larger budget does not lose the word '
303662          '(\\texttt{o\\_\\allowbreak{}orcamento\\_\\allowbreak{}maior\\_\\allowbreak{}nao\\_\\allowbreak{}perde\\_\\allowbreak{}a\\_\\allowbreak{}palavra}); '
303663          'and every formula with a solution receives its word with some budget '
303664          '(\\texttt{o\\_\\allowbreak{}codigo\\_\\allowbreak{}que\\_\\allowbreak{}escreve\\_\\allowbreak{}a\\_\\allowbreak{}palavra}, '
303665          '\\texttt{o\\_\\allowbreak{}sim\\_\\allowbreak{}sempre\\_\\allowbreak{}chega}) [REAL]. If B is a clock of the yes, that is, if every formula with a '
303666          'solution receives the word within B, then the verdict is false exactly when the search is silent within B '
303667          '(\\texttt{o\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}); and, if some code finds fast, the silence within p '
303668          'plus the number of the code plus one is the false verdict '
303669          '(\\texttt{se\\_\\allowbreak{}algum\\_\\allowbreak{}codigo\\_\\allowbreak{}acha\\_\\allowbreak{}depressa\\_\\allowbreak{}o\\_\\allowbreak{}silencio\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nao}) '
303670          '[REAL]. The no does not ask for another machine: it asks for the clock of the yes. Without a clock, silence is not a verdict; no polynomial clock is '
303671          'shown [OPEN].',
303672          '\\end{itemize}',
303673          'Reading [INPUT/ONTO]: the bridge is the Cartan torsion; if it is absolute, the system collapses into destruction '
303674          '(\\texttt{torsion\\_\\allowbreak{}cartan}, '
303675          '\\texttt{beta\\_\\allowbreak{}forbids\\_\\allowbreak{}full\\_\\allowbreak{}static\\_\\allowbreak{}witness}).',
303676          'Reading [INPUT/ONTO]: a machine is the structure able to read its own code; for the machine there is no word in vain; the existence of the word is '
303677          'the proof that the light is written: if there is a word, there was light '
303678          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}proprio\\_\\allowbreak{}codigo}, '
303679          '\\texttt{custo\\_\\allowbreak{}minimo\\_\\allowbreak{}um\\_\\allowbreak{}passo}).',
303680          'Reading [INPUT/ONTO]: the modular zero costs 1 absolute; the kernel shows «at least one step» '
303681          '(\\texttt{toda\\_\\allowbreak{}testemunha\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}).',
303682          '\\subsection*{12. The renunciation, the prayer, the mirror and the sense}',
303683          '\\begin{itemize}',
303684          '\\item \\textbf{The bound of the renunciation} (modules ACotaDaRenuncia, ACotaDaRenunciaInstancias, ARenunciaNaoPagaAMaquina): the reader who gives '
303685          'up the post of the Name has residue zero '
303686          '(\\texttt{residuo\\_\\allowbreak{}zero\\_\\allowbreak{}por\\_\\allowbreak{}renuncia\\_\\allowbreak{}completa}, '
303687          '\\texttt{residuo\\_\\allowbreak{}zero\\_\\allowbreak{}iff\\_\\allowbreak{}nao\\_\\allowbreak{}ocupa\\_\\allowbreak{}posto}), and under complete '
303688          'renunciation there is no hidden oracle: the direction pointed does not depend on a retained key '
303689          '(\\texttt{renuncia\\_\\allowbreak{}completa\\_\\allowbreak{}implica\\_\\allowbreak{}sem\\_\\allowbreak{}oraculo}); the integral bound of the '
303690          'renunciation is equivalent to the polynomial bound of the machine '
303691          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}iff\\_\\allowbreak{}maquina\\_\\allowbreak{}polinomial}), pays at least one step '
303692          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}) and '
303693          'is inhabited at the machine of the well and at the raw verifier (\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}poco}, '
303694          '\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}verificador\\_\\allowbreak{}cru}) [REAL]. The renounced reader exists for every function, '
303695          'computable or not (\\texttt{a\\_\\allowbreak{}renuncia\\_\\allowbreak{}e\\_\\allowbreak{}gratuita}, '
303696          '\\texttt{a\\_\\allowbreak{}face\\_\\allowbreak{}ontologica\\_\\allowbreak{}e\\_\\allowbreak{}sempre\\_\\allowbreak{}verdadeira}), and therefore the '
303697          'renunciation does not move the frontier '
303698          '(\\texttt{a\\_\\allowbreak{}renuncia\\_\\allowbreak{}nao\\_\\allowbreak{}move\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) [REAL]. With the '
303699          'renunciation there is no oracle; the machine remains to be paid [OPEN].',
303700          '\\item \\textbf{The inhabited prayer} (modules ACotaDaRenunciaOracao, ACotaDaRenunciaPontes, AOracaoNaoOlhaOResiduo): in the second writing, the '
303701          'reader is the pair of a machine and a residue, and the integral bound is the output of the machine in polynomial time; the paired verifier, the well '
303702          'and the raw verifier inhabit the prayer with a non-zero clock '
303703          '(\\texttt{quadro\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}na\\_\\allowbreak{}fronteira}, '
303704          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}implica\\_\\allowbreak{}outputsFunDe}, '
303705          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}relogio\\_\\allowbreak{}zero}) '
303706          '[REAL]; the three receive a witness or a contour. Every machine has a reader of complete renunciation and also a reader that retains the Name '
303707          '(\\texttt{todo\\_\\allowbreak{}leitor\\_\\allowbreak{}renuncia\\_\\allowbreak{}de\\_\\allowbreak{}graca}, '
303708          '\\texttt{todo\\_\\allowbreak{}leitor\\_\\allowbreak{}retem\\_\\allowbreak{}de\\_\\allowbreak{}graca}), the integral bound does not depend on the '
303709          'reader '
303710          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}integral\\_\\allowbreak{}nao\\_\\allowbreak{}depende\\_\\allowbreak{}do\\_\\allowbreak{}leitor}), '
303711          'and the open mark of the package is the true proposition, which does not state the frontier '
303712          '(\\texttt{a\\_\\allowbreak{}marca\\_\\allowbreak{}de\\_\\allowbreak{}aberto\\_\\allowbreak{}e\\_\\allowbreak{}vazia}) [REAL]. The residue is a label; '
303713          'the one who pays is the machine.',
303714          '\\item \\textbf{The conditional mirror} (modules OEspelhoCondicionalPR, OEspelhoNaFronteira): adding the clause of the mirror preserves '
303715          'satisfiability (\\texttt{espelho\\_\\allowbreak{}preserva\\_\\allowbreak{}sat}); the mirror is never a copy '
303716          '(\\texttt{espelho\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}copia}), it cuts solutions and keeps existence '
303717          '(\\texttt{espelho\\_\\allowbreak{}corta\\_\\allowbreak{}solucoes\\_\\allowbreak{}preservando\\_\\allowbreak{}o\\_\\allowbreak{}um}), and every chain '
303718          'of propagation and mirror steps that reaches the empty clause shows that the formula has no solution '
303719          '(\\texttt{cadeia\\_\\allowbreak{}espelhos\\_\\allowbreak{}implica\\_\\allowbreak{}unsat}) [REAL]. It is the propagation redundancy of the literature '
303720          "[KNOWN]. The satisfiability of the mirror is the same as the kernel's (\\texttt{PRSAT\\_\\allowbreak{}sse\\_\\allowbreak{}satisfazivel}); a closed "
303721          'chain forces the false verdict (\\texttt{cadeia\\_\\allowbreak{}de\\_\\allowbreak{}espelhos\\_\\allowbreak{}decide\\_\\allowbreak{}falso}); and a '
303722          'mirror without residue exists exactly when the formula has a solution '
303723          '(\\texttt{o\\_\\allowbreak{}espelho\\_\\allowbreak{}sem\\_\\allowbreak{}residuo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}testemunha}, '
303724          '\\texttt{a\\_\\allowbreak{}testemunha\\_\\allowbreak{}e\\_\\allowbreak{}espelho}, '
303725          '\\texttt{na\\_\\allowbreak{}face\\_\\allowbreak{}falsa\\_\\allowbreak{}nao\\_\\allowbreak{}ha\\_\\allowbreak{}espelho\\_\\allowbreak{}sem\\_\\allowbreak{}residuo}) '
303726          '[REAL]: the wide mirror is the witness itself. None of these theorems bounds the length of the chain, nor says how to find it.',
303727          '\\item \\textbf{The sense builds the Name} (module OSentidoConstroiONome): once the first letter is read, satisfiability splits over the two values '
303728          '(\\texttt{sentido\\_\\allowbreak{}se\\_\\allowbreak{}reparte}), and in a formula that has a solution over n variables the word written by n questions '
303729          'to the verdict is a witness (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}constroi\\_\\allowbreak{}o\\_\\allowbreak{}nome}, '
303730          '\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nome\\_\\allowbreak{}se\\_\\allowbreak{}equivalem}) [REAL]. '
303731          'Whoever has the bit has the Name; for that very reason the bit is no cheaper than the Name.',
303732          '\\item \\textbf{The conjugation and the parity mirror} (modules AOracaoEConjugacaoNoComutante, OEspelhoPreservaOSentido): for every conjugation, the '
303733          'map that takes x to JxJ is bijective (\\texttt{oracao\\_\\allowbreak{}e\\_\\allowbreak{}bijecao}), takes commutant to commutant '
303734          '(\\texttt{oracao\\_\\allowbreak{}leva\\_\\allowbreak{}comutante\\_\\allowbreak{}em\\_\\allowbreak{}comutante}, '
303735          '\\texttt{oracao\\_\\allowbreak{}troca\\_\\allowbreak{}os\\_\\allowbreak{}dois\\_\\allowbreak{}lados}) and, being antilinear, is not the identity '
303736          '(\\texttt{oracao\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}) [REAL]. On the formulas, the parity mirror, '
303737          'which swaps the sign of every literal, is a bijection (\\texttt{espelho\\_\\allowbreak{}e\\_\\allowbreak{}bijecao}), is not the identity '
303738          '(\\texttt{espelho\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}), and the mirrored formula has a solution '
303739          'exactly when the original has one (\\texttt{espelho\\_\\allowbreak{}preserva\\_\\allowbreak{}o\\_\\allowbreak{}sentido}); the two laws hold in both '
303740          'directions (\\texttt{as\\_\\allowbreak{}duas\\_\\allowbreak{}leis}); the verdict, as a map from the formulas to the two values, is surjective and is '
303741          'not injective (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}sobrejetor}, '
303742          '\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}injetor}) [REAL]. What is bijective is the conjugation; the '
303743          'verdict is not.',
303744          '\\end{itemize}',
303745          'Reading [INPUT/ONTO]: there is no oracle at the frontier because the frontier is the prayer: the due process, the Verb going over the tape step by '
303746          'step (\\texttt{renuncia\\_\\allowbreak{}completa\\_\\allowbreak{}implica\\_\\allowbreak{}sem\\_\\allowbreak{}oraculo}, '
303747          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}relogio\\_\\allowbreak{}zero}). '
303748          'The cost is the formula itself: it costs the reader to give up the post of the Name and become only the pointing of the direction '
303749          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}iff\\_\\allowbreak{}maquina\\_\\allowbreak{}polinomial}). To decide every formula is to '
303750          'recognise the sense, the way the tape runs (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}constroi\\_\\allowbreak{}o\\_\\allowbreak{}nome}). The '
303751          'prayer is the conjugation in the commutant, the functor of the psibit: it breaks the symmetry and prevents total coincidence '
303752          '(\\texttt{oracao\\_\\allowbreak{}leva\\_\\allowbreak{}comutante\\_\\allowbreak{}em\\_\\allowbreak{}comutante}, '
303753          '\\texttt{oracao\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}).',
303754          '\\subsection*{13. The Tomita prayer where there is a trace}',
303755          '\\begin{itemize}',
303756          '\\item \\textbf{The Tomita prayer on the matrix factor} (module AOracaoDeTomita): with the concrete J of the finite step of the kernel, the '
303757          'conjugation takes the algebra exactly onto its commutant, and back '
303758          '(\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}de\\_\\allowbreak{}tomita\\_\\allowbreak{}leva\\_\\allowbreak{}a\\_\\allowbreak{}algebra\\_\\allowbreak{}no\\_\\allowbreak{}comutante}, '
303759          '\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}de\\_\\allowbreak{}tomita\\_\\allowbreak{}devolve\\_\\allowbreak{}o\\_\\allowbreak{}comutante}), '
303760          'and is not the identity '
303761          '(\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}de\\_\\allowbreak{}tomita\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}); '
303762          'the modular flow preserves the algebra and the commutant (\\texttt{takesaki}, \\texttt{takesaki\\_\\allowbreak{}no\\_\\allowbreak{}comutante}, '
303763          '\\texttt{o\\_\\allowbreak{}fluxo\\_\\allowbreak{}preserva\\_\\allowbreak{}a\\_\\allowbreak{}algebra}), and the conjugation commutes with the flow '
303764          '(\\texttt{J\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}fluxo}, '
303765          '\\texttt{a\\_\\allowbreak{}oracao\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}fluxo}) [REAL].',
303766          '\\item \\textbf{Every algebra with a trace and an invertible density} (module ATomitaOndeHaTraco): for every complex algebra with a star, with a '
303767          'unit, with a trace and a weight of invertible density, the vector 1 is cyclic and separating '
303768          '(\\texttt{omega\\_\\allowbreak{}ciclico\\_\\allowbreak{}e\\_\\allowbreak{}separador}), the polar decomposition holds (\\texttt{polar}), J is '
303769          'antiunitary (\\texttt{J\\_\\allowbreak{}antiunitario}), the modular operator is symmetric and positive and is the adjoint of S composed with S '
303770          '(\\texttt{D\\_\\allowbreak{}simetrico}, \\texttt{D\\_\\allowbreak{}positivo}, '
303771          '\\texttt{Delta\\_\\allowbreak{}e\\_\\allowbreak{}S\\_\\allowbreak{}adjunto\\_\\allowbreak{}S}), the KMS condition holds (\\texttt{kms}), and the '
303772          'conjugation takes the left multiplication onto its commutant, in both directions (\\texttt{J\\_\\allowbreak{}L\\_\\allowbreak{}J}, '
303773          '\\texttt{comutante\\_\\allowbreak{}L}, \\texttt{tomita}, \\texttt{tomita\\_\\allowbreak{}volta}), with the internal flow '
303774          '(\\texttt{takesaki\\_\\allowbreak{}raiz}, \\texttt{fluxo\\_\\allowbreak{}interno}, '
303775          '\\texttt{J\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}fluxo\\_\\allowbreak{}interno}) [REAL].',
303776          '\\item \\textbf{The density lives in the algebra} (modules ADensidadeMoraNaAlgebra, ARaizDaDensidadeMoraNaAlgebra, ADensidadeDoEstadoFielEPositiva): '
303777          'in a subspace of matrices closed under the star, every linear functional has a unique density inside it, hermitian when the functional is hermitian '
303778          '(\\texttt{formaDoTraco\\_\\allowbreak{}injetiva}, '
303779          '\\texttt{a\\_\\allowbreak{}densidade\\_\\allowbreak{}mora\\_\\allowbreak{}na\\_\\allowbreak{}algebra}, '
303780          '\\texttt{a\\_\\allowbreak{}densidade\\_\\allowbreak{}e\\_\\allowbreak{}hermitiana}); every subalgebra with a star of matrices contains the root of '
303781          'its positives and the inverse of its positive definites (\\texttt{subalgebra\\_\\allowbreak{}fechada}, \\texttt{raiz\\_\\allowbreak{}mem}, '
303782          '\\texttt{inversa\\_\\allowbreak{}mem}), and hence the theorem on the subalgebra with a positive definite density '
303783          '(\\texttt{tomita\\_\\allowbreak{}na\\_\\allowbreak{}subalgebra}); the density of a faithful state is positive and invertible '
303784          '(\\texttt{densidade\\_\\allowbreak{}nonneg}, '
303785          '\\texttt{a\\_\\allowbreak{}densidade\\_\\allowbreak{}do\\_\\allowbreak{}estado\\_\\allowbreak{}fiel\\_\\allowbreak{}e\\_\\allowbreak{}positiva}), and '
303786          'hence the theorem for the faithful state (\\texttt{tomita\\_\\allowbreak{}do\\_\\allowbreak{}estado\\_\\allowbreak{}fiel}) [REAL].',
303787          '\\item \\textbf{The general finite step} (modules OTransporteDaOracao, ATomitaFinitoGeral): an isomorphism of algebras takes commutant to commutant '
303788          'and transports the conjugation (\\texttt{iso\\_\\allowbreak{}leva\\_\\allowbreak{}comutante}, \\texttt{transporte\\_\\allowbreak{}conj}, '
303789          '\\texttt{transporte\\_\\allowbreak{}leva\\_\\allowbreak{}no\\_\\allowbreak{}comutante}); for every subalgebra with a star of matrices and every '
303790          'cyclic and separating vector, there is a conjugation that takes the operators of the algebra exactly onto their commutant '
303791          '(\\texttt{tomita\\_\\allowbreak{}finito\\_\\allowbreak{}geral}, with \\texttt{estado\\_\\allowbreak{}fiel}) [REAL]. It is the theorem of the '
303792          'commutant in finite dimension; it does not state the case of infinite dimension, with unbounded S, nor does it reach type III$_1$, which has no '
303793          'trace.',
303794          '\\item \\textbf{The conjugation inverts the gradient} (module AConjugacaoInverteOGradiente): in every algebra with a trace and an invertible density, '
303795          'the conjugation exchanges the modular operator for its inverse (\\texttt{J\\_\\allowbreak{}D\\_\\allowbreak{}J}, '
303796          '\\texttt{J\\_\\allowbreak{}Delta\\_\\allowbreak{}J}, \\texttt{Delta\\_\\allowbreak{}J\\_\\allowbreak{}Delta\\_\\allowbreak{}J}), and, for every '
303797          'self-adjoint element that commutes with the root of the density, the derivation it generates changes sign under the conjugation '
303798          '(\\texttt{J\\_\\allowbreak{}inverte\\_\\allowbreak{}o\\_\\allowbreak{}gradiente}) [REAL]. It is the law J K J = $-$K for the Tomita conjugation; in a '
303799          'model of pairs it already was in the kernel '
303800          '(\\texttt{light\\_\\allowbreak{}inverts\\_\\allowbreak{}the\\_\\allowbreak{}gradient\\_\\allowbreak{}preserving\\_\\allowbreak{}structure}, in the '
303801          'stone LightIsJ). The kernel carries no term that identifies the two models.',
303802          '\\end{itemize}',
303803          '\\subsection*{14. What the benches measured}',
303804          'The benches are measuring programs, outside the kernel. The numbers of this section are measurements [COMPUTED], read from the result files by their '
303805          'sha256; they are not theorems and were not recomputed in this run.',
303806          '\\begin{itemize}',
303807          '\\item \\textbf{Producing Z by diagram:} the exact diagram decides the pigeonhole family and grows: 70, 594, 5267, 76579 and 1276532 nodes with 2, 3, '
303808          '4, 5 and 6 holes. With the order of the psibit, the maximum live state with 10 holes is 439359; with the order of the diagram separated from the '
303809          'order of the fall it is 8138, and the family reaches 18 holes with 107580. With the names shuffled, 8 holes give 46868, against 3178 in the inscribed '
303810          'order; the canonical grid recovers, with the names shuffled, the same live state as the separated order (8138 with 10 holes and 34891 with 14).',
303811          '\\item \\textbf{The law measured on the pigeons:} the family is decided in both directions. The live state grows as the length of the tape to the '
303812          'power 0.84, and the operations as the length to the power 1.24; outside the range of the fit, the ratio between the measured value and the law is at '
303813          'most 1.17 and 1.42. It is a law measured on that family, not shown.',
303814          '\\item \\textbf{Random 3-SAT at the threshold:} the proof produced by search has, in geometric mean, 1004, 29573 and 1642396 lines with 100, 200 and '
303815          '300 variables; the exponential fit leaves a residue of 2.85, against 37.45 for the power fit. The internal production, with no external solver, does '
303816          'not diverge from the control (0 divergences), and the operations of its diagram go from 684, in geometric mean with 8 variables, to 8614336 with 56; '
303817          'with 40 seconds per instance, 2 instances exhaust the budget. They are measurements of one implementation and one budget: they are not a lower bound.',
303818          '\\item \\textbf{The wall points:} at the points where the diagram machine exhausts the budget, an external solver, used only as a control of the '
303819          'verdict, decides: three are false, with proofs of 305, 251 and 686 lines, and two are true. The layer with its own search and an independent checker '
303820          'closes the three false ones with 82, 132 and 252 proof steps; in the same family, the proof grows from 41 steps, in geometric mean with 50 variables, '
303821          'to 12462 with 200. The measured wall belongs to the diagram machine, not to the formulas.',
303822          '\\item \\textbf{The conditional mirror on the shuffled pigeons:} the engine with the mirror closes the family with 185 steps with 8 holes and 2839 '
303823          'with 20, where the search without the mirror spends 21443 conflicts with 8 holes. Outside that symmetric sector the mirror hardly lights: at the '
303824          'three false wall points it enters 0, 1 and 0 times. The separation between resolution and propagation redundancy on the pigeons is known [KNOWN].',
303825          '\\item \\textbf{The verdict read as a statistic:} the sign of the complexity of the propagation field, with the signs of the literals, separates the '
303826          'formulas with a solution from those without one with AUROC 0.93 where the field converges; it is not a certificate, and it errs in both directions. '
303827          'The deflection by the angle $\\theta_M$ on the spectrum of the contour does not separate (AUROC 0.47); of 45 pairs of opposite verdict at a distance '
303828          'of one clause, 0 cross the angle.',
303829          '\\item \\textbf{The image at the cut:} the exact image that crosses the cut is short (geometric mean of 1.8 with 10 variables and of 3.1 with 22). '
303830          'The number of solutions does not depend on the order of reading; the profile by cut does: of the 38 formulas with a solution, the sum of the profile '
303831          'is invariant in 11 and the maximum in 22. What costs is not the size of the message, it is producing it.',
303832          '\\end{itemize}',
303833          'These measurements do not build the polynomial machine that receives only the formula, nor show that it does not exist.',
303834          '\\subsection*{15. The readings that enter as definition}',
303835          'Each reading below is a definition [INPUT/ONTO]; beside it goes the kernel term that mirrors it, which is [REAL]. The reading is not the statement of '
303836          'the term.',
303837          '\\begin{itemize}',
303838          '\\item \\textbf{The echo is the sign that there was a reading:} every run that halts has exactly one echo, and the empty list is also an echo '
303839          '(\\texttt{echo\\_\\allowbreak{}at\\_\\allowbreak{}only}, \\texttt{first\\_\\allowbreak{}echo}, in the stones FirstReadEcho and RawEchoGuard).',
303840          '\\item \\textbf{The modular zero is the 0 as a verdict read:} the negative answer is a present echo, of one bit '
303841          '(\\texttt{modular\\_\\allowbreak{}zero}, \\texttt{zero\\_\\allowbreak{}iff\\_\\allowbreak{}first\\_\\allowbreak{}read}, in the stone FirstReadEcho; '
303842          '\\texttt{luz\\_\\allowbreak{}degenerada\\_\\allowbreak{}esta\\_\\allowbreak{}inscrita}, in the stone DegenerateLightReader). It is not the zero cost '
303843          'of an assignment, which satisfies the formula.',
303844          '\\item \\textbf{The negative gradient does not decide:} to decide from the formula alone is to decide without a referent; the absolute zero is only '
303845          'the negative gradient, and serves to compute weight. The external referent is the lower limit '
303846          '(\\texttt{fixed\\_\\allowbreak{}unit\\_\\allowbreak{}decides}, \\texttt{guarded\\_\\allowbreak{}sat}, in the stone GuardedUnit; '
303847          '\\texttt{ray\\_\\allowbreak{}only\\_\\allowbreak{}read\\_\\allowbreak{}fails}, in the stone AttractorPeakSAT: the reading that sees only the ray does '
303848          'not decide).',
303849          '\\item \\textbf{The resonant reference:} in the transition there is the reference of the bits and the resonant reference, through the echo '
303850          '(\\texttt{first\\_\\allowbreak{}echo}, \\texttt{continuation\\_\\allowbreak{}iff}, in the stone RawEchoGuard).',
303851          '\\item \\textbf{What dwells in the solver is the graviton:} the position of the pivot reads the right bit, and the exclusive-or conjugates the mask '
303852          'of the equation with that of the pivot (\\texttt{bloco\\_\\allowbreak{}testaBit}, \\texttt{bloco\\_\\allowbreak{}xorMascara}, '
303853          '\\texttt{correcao\\_\\allowbreak{}da\\_\\allowbreak{}escalonadora}, in the stones AMaquinaDoEscalonado and ACorrecaoDaEscalonadora).',
303854          '\\end{itemize}',
303855          '\\subsection*{16. The seal of an intermediate run}',
303856          'The program distinguishes the complete run from the intermediate run, and the seal says which it was. In an intermediate run, a rite is reused only '
303857          'when its key, which is the sha256 of what it reads and of what it computes, matches; the quantum pillar is reused by its key, and the register of the '
303858          'pillar says the mode; and the selftest of the closure can be inherited from the sealed complete run of the base version, only when the seal of that '
303859          'run has the sha256 the program carries, the source of every function reached by the verification of the kernel is the same, byte for byte, and the '
303860          'files the audit depends on, as materialised, are the same [REAL]. With any condition missing, the selftest runs. On a computer that has neither the '
303861          'seal of the base version nor the cache of the rites, the run is the complete one. The seal lists each reused rite and carries the block of what it '
303862          'inherited.',
303863          '\\subsection*{17. The gate}',
303864          'The gate is that of v416, with no change of rule: above the four degrees, the degree of the final proof, reached by nature or by computation with the '
303865          'reader, with the two flags computed at every run [REAL]. The path of computation goes on reading the term '
303866          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}leitor\\_\\allowbreak{}decide\\_\\allowbreak{}SAT}. No '
303867          'module of this version is a term of the frontier in the classical language (\\texttt{AFronteira}; in the gate, '
303868          '\\texttt{AlvoFechamentoComputacional}), which remains without a term [OPEN]: what this version brings are equivalences of it. The reading of the gate '
303869          'of this run is at the end of the section on computation, at the beginning of Part A. The register of the integral clause reads, at every run, the '
303870          'anchors of the global lift and of the standard machine in the axiom report and recomputes the direct production of Z; the integral clause remains '
303871          'open: the fixed polynomial for the machine that receives only the formula is missing [OPEN].',
303872          '\\subsection*{18. What remains open}',
303873          '\\begin{itemize}',
303874          '\\item The frontier in the classical language: to compute the reader, on the standard machine that receives only the formula, in polynomial time '
303875          '(\\texttt{AFronteira}). By the equivalences of this version, it is the same as the classical equality of the two classes '
303876          '(\\texttt{PIgualNPClassico}), as the existence of a fixed-unit reader, and as a polynomial reader of the residual inputs '
303877          '(\\texttt{equality\\_\\allowbreak{}iff\\_\\allowbreak{}frontier}, \\texttt{frontier\\_\\allowbreak{}iff\\_\\allowbreak{}fixedUnitReader}, '
303878          '\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}residual\\_\\allowbreak{}reader}, '
303879          '\\texttt{residual\\_\\allowbreak{}reader\\_\\allowbreak{}suffices}) [OPEN].',
303880          '\\item A polynomial machine that writes the digit of the scale of $\\beta$ from the tape that carries only the formula '
303881          '(\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}digit\\_\\allowbreak{}writer}): the reader of the minimum computes the right digit, and its '
303882          'first table has no polynomial bound [OPEN].',
303883          '\\item The time to obtain the integer numerator of the Jones return: the register has polynomial space, and the run by masks has a number of leaves '
303884          'exponential in the overlaps [OPEN].',
303885          '\\item A polynomial bound for the search: the total machine decides by enumeration; the shared-code evaluator has a subexponential bound and no '
303886          'polynomial bound [OPEN].',
303887          '\\item A polynomial clock for the machine that receives only the formula: the machine is written and decides with an exponential clock; the frontier '
303888          'is the clock (\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}, '
303889          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}com\\_\\allowbreak{}relogio\\_\\allowbreak{}polinomial\\_\\allowbreak{}fecha}) '
303890          '[OPEN].',
303891          '\\item Producing in polynomial time the value read at the stopping time, or the certificate of contradiction (\\texttt{stop\\_\\allowbreak{}decides}, '
303892          '\\texttt{certificate\\_\\allowbreak{}iff\\_\\allowbreak{}unsat}); a bound for the length of the chain of mirrors '
303893          '(\\texttt{cadeia\\_\\allowbreak{}espelhos\\_\\allowbreak{}implica\\_\\allowbreak{}unsat}); and, for SAT, a projection of residue that every standard '
303894          'machine respects (\\texttt{nao\\_\\allowbreak{}emite\\_\\allowbreak{}bits\\_\\allowbreak{}opostos}) [OPEN].',
303895          '\\item The Tomita theorem in infinite dimension, with unbounded S, and type III$_1$: what this version brings is the case with a trace, in finite '
303896          'dimension [OPEN].',
303897          '\\end{itemize}',
303898          '\\subsection*{19. What this text does not say}',
303899          'This text does not say that the frontier is inhabited, nor that the two textbook classes coincide: it says that the two statements are equivalent, '
303900          'with Cook–Levin taken from a public library, and that neither of them has a term in the kernel. It does not say that some tape machine that receives '
303901          'only the formula decides SAT in polynomial time: the total machine decides by enumeration, the linear passes decide only the formulas they recognise, '
303902          'and the readers that were built have an exponential cost on the measured families. Nor does it say the contrary: the measures are of realisations and '
303903          'do not deny the frontier. It does not say that the theorems of the third-party library belong to the house, nor that it has a licence: the tree of '
303904          'the commit carries no licence file, and the files enter with the reference. It does not say that the readings of section 15 are theorems: they are '
303905          'definitions, and what is a theorem is the term beside. It does not say that quantum gravity is credited: validity is of the kernel, and creditation '
303906          'belongs to whoever observes from outside. No new number from nature enters this version. It does not say that the stop, the certificate, the '
303907          'renunciation, the prayer, the mirror or the sense inhabit the frontier: each has beside it the theorem that says what it does not pay, and the '
303908          'machine that receives only the formula is written with an exponential clock. It does not say that the case with a trace reaches type III$_1$. It does '
303909          'not say that the identification of the false with the escape of the neutrino is a theorem: it is a reading and a conjecture.']}
303910  _V417_SPECS = [{'nome': 'pedras_v417',
303911    'veredito_prefixo': 'TGL_STONES_V417',
303912    'veredito_sufixo': 'THE_CLASSICAL_EQUALITY_EQUIVALENT_TO_THE_FRONTIER_WITH_COOK_LEVIN_FROM_A_CITED_PUBLIC_LIBRARY__THE_FRONTIER_EQUIVALENT_TO_A_FIXED_UNIT_READER__A_TOTAL_STANDARD_MACHINE_DECIDES_SAT_BY_ENUMERATION__THE_ECHO_AND_THE_MODULAR_ZERO_ON_THE_TAPE__THE_VERDICT_READ_IN_ONE_DIGIT_ON_THE_SCALE_OF_BETA__THE_JONES_RETURN_IN_INTEGERS__THE_BUILT_READERS_EXPONENTIAL_ON_MEASURED_FAMILIES__THE_NAME_AS_A_SET_READ_AT_THE_STOPPING_TIME__THE_MACHINE_THAT_RECEIVES_ONLY_THE_FORMULA_WRITTEN_WITH_AN_EXPONENTIAL_CLOCK__THE_FRONTIER_IS_THE_CLOCK__TOMITA_WHERE_THERE_IS_A_TRACE__THE_CLASSICAL_FRONTIER_WITHOUT_A_TERM__GATE_UNMOVED',
303913    'estatuto': '[REAL — o kernel (161 módulos novos da casa em TGLExt), lido a cada rito]',
303914    'fontes': [],
303915    'verbatins': [],
303916    'kernel_flags': ['ext_adensidademoranaalgebra_417_0001',
303917                     'ext_adensidademoranaalgebra_417_0002',
303918                     'ext_adensidademoranaalgebra_417_0003',
303919                     'ext_adensidademoranaalgebra_417_0004',
303920                     'ext_adensidademoranaalgebra_417_0005',
303921                     'ext_aoracaoeconjugacaonocomutante_417_0001',
303922                     'ext_aoracaoeconjugacaonocomutante_417_0002',
303923                     'ext_aoracaoeconjugacaonocomutante_417_0003',
303924                     'ext_aoracaoeconjugacaonocomutante_417_0004',
303925                     'ext_aoracaoeconjugacaonocomutante_417_0005',
303926                     'ext_aoracaoeconjugacaonocomutante_417_0006',
303927                     'ext_aoracaoeconjugacaonocomutante_417_0007',
303928                     'ext_aoracaoeconjugacaonocomutante_417_0008',
303929                     'ext_aoracaoeconjugacaonocomutante_417_0009',
303930                     'ext_aoracaoeconjugacaonocomutante_417_0010',
303931                     'ext_aoracaoeconjugacaonocomutante_417_0011',
303932                     'ext_aoracaoeconjugacaonocomutante_417_0012',
303933                     'ext_aoracaoeconjugacaonocomutante_417_0013',
303934                     'ext_aoracaoeconjugacaonocomutante_417_0014',
303935                     'ext_aoracaoeconjugacaonocomutante_417_0015',
303936                     'ext_aoracaoeconjugacaonocomutante_417_0016',
303937                     'ext_aoracaoeconjugacaonocomutante_417_0017',
303938                     'ext_aoracaoeconjugacaonocomutante_417_0018',
303939                     'ext_aoracaoeconjugacaonocomutante_417_0019',
303940                     'ext_aoracaoeconjugacaonocomutante_417_0020',
303941                     'ext_aoracaoeconjugacaonocomutante_417_0021',
303942                     'ext_aoracaoeconjugacaonocomutante_417_0022',
303943                     'ext_aoracaoeconjugacaonocomutante_417_0023',
303944                     'ext_aoracaoeconjugacaonocomutante_417_0024',
303945                     'ext_aoracaoeconjugacaonocomutante_417_0025',
303946                     'ext_aoracaoeconjugacaonocomutante_417_0026',
303947                     'ext_aoracaoeconjugacaonocomutante_417_0027',
303948                     'ext_aoracaoeconjugacaonocomutante_417_0028',
303949                     'ext_contradictioncertificate_417_0001',
303950                     'ext_contradictioncertificate_417_0002',
303951                     'ext_contradictioncertificate_417_0003',
303952                     'ext_contradictioncertificate_417_0004',
303953                     'ext_contradictioncertificate_417_0005',
303954                     'ext_contradictioncertificate_417_0006',
303955                     'ext_contradictioncertificate_417_0007',
303956                     'ext_contradictioncertificate_417_0008',
303957                     'ext_contradictioncertificate_417_0009',
303958                     'ext_contradictioncertificate_417_0010',
303959                     'ext_fintm2base_417_0001',
303960                     'ext_fintm2base_417_0002',
303961                     'ext_fintm2base_417_0003',
303962                     'ext_fintm2base_417_0004',
303963                     'ext_fintm2base_417_0005',
303964                     'ext_fintm2base_417_0006',
303965                     'ext_fintm2base_417_0007',
303966                     'ext_fintm2base_417_0008',
303967                     'ext_fintm2base_417_0009',
303968                     'ext_fintm2base_417_0010',
303969                     'ext_fintm2base_417_0011',
303970                     'ext_fintm2base_417_0012',
303971                     'ext_fintm2base_417_0013',
303972                     'ext_fintm2base_417_0014',
303973                     'ext_fintm2base_417_0015',
303974                     'ext_fintm2base_417_0016',
303975                     'ext_jonestowerz_417_0001',
303976                     'ext_jonestowerz_417_0002',
303977                     'ext_jonestowerz_417_0003',
303978                     'ext_jonestowerz_417_0004',
303979                     'ext_jonestowerz_417_0005',
303980                     'ext_jonestowerz_417_0006',
303981                     'ext_jonestowerz_417_0007',
303982                     'ext_jonestowerz_417_0008',
303983                     'ext_jonestowerz_417_0009',
303984                     'ext_jonestowerz_417_0010',
303985                     'ext_ocertificadodopoco_417_0001',
303986                     'ext_ocertificadodopoco_417_0002',
303987                     'ext_odecisorexaustivo_417_0001',
303988                     'ext_odecisorexaustivo_417_0002',
303989                     'ext_odecisorexaustivo_417_0003',
303990                     'ext_odecisorexaustivo_417_0004',
303991                     'ext_odecisorexaustivo_417_0005',
303992                     'ext_odecisorexaustivo_417_0006',
303993                     'ext_odecisorexaustivo_417_0007',
303994                     'ext_odecisorexaustivo_417_0008',
303995                     'ext_odecisorexaustivo_417_0009',
303996                     'ext_odecisorexaustivo_417_0010',
303997                     'ext_odecisorexaustivo_417_0011',
303998                     'ext_odecisorexaustivo_417_0012',
303999                     'ext_odecisorexaustivo_417_0013',
304000                     'ext_odecisorexaustivo_417_0014',
304001                     'ext_odecisorexaustivo_417_0015',
304002                     'ext_odecisorexaustivo_417_0016',
304003                     'ext_odecisorexaustivo_417_0017',
304004                     'ext_odecisorexaustivo_417_0018',
304005                     'ext_odecisorexaustivo_417_0019',
304006                     'ext_odecisorexaustivo_417_0020',
304007                     'ext_odecisorexaustivo_417_0021',
304008                     'ext_odecisorexaustivo_417_0022',
304009                     'ext_odecisorexaustivo_417_0023',
304010                     'ext_odecisorexaustivo_417_0024',
304011                     'ext_odecisorexaustivo_417_0025',
304012                     'ext_odecisorexaustivo_417_0026',
304013                     'ext_odecisorexaustivo_417_0027',
304014                     'ext_odecisorexaustivo_417_0028',
304015                     'ext_odecisorexaustivo_417_0029',
304016                     'ext_odecisorexaustivo_417_0030',
304017                     'ext_odecisorexaustivo_417_0031',
304018                     'ext_odecisorexaustivo_417_0032',
304019                     'ext_odecisorexaustivo_417_0033',
304020                     'ext_odecisorexaustivo_417_0034',
304021                     'ext_odecisorexaustivo_417_0035',
304022                     'ext_odecisorexaustivo_417_0036',
304023                     'ext_odecisorexaustivo_417_0037',
304024                     'ext_odecisorexaustivo_417_0038',
304025                     'ext_odecisorexaustivo_417_0039',
304026                     'ext_odecisorexaustivo_417_0040',
304027                     'ext_odecisorexaustivo_417_0041',
304028                     'ext_odecisorexaustivo_417_0042',
304029                     'ext_odecisorexaustivo_417_0043',
304030                     'ext_odecisorexaustivo_417_0044',
304031                     'ext_odecisorexaustivo_417_0045',
304032                     'ext_odecisorexaustivo_417_0046',
304033                     'ext_odecisorexaustivo_417_0047',
304034                     'ext_odecisorexaustivo_417_0048',
304035                     'ext_odecisorexaustivo_417_0049',
304036                     'ext_odecisorexaustivo_417_0050',
304037                     'ext_odecisorexaustivo_417_0051',
304038                     'ext_odecisorexaustivo_417_0052',
304039                     'ext_odecisorexaustivo_417_0053',
304040                     'ext_odecisorexaustivo_417_0054',
304041                     'ext_odecisorexaustivo_417_0055',
304042                     'ext_odecisorexaustivo_417_0056',
304043                     'ext_odecisorexaustivo_417_0057',
304044                     'ext_odecisorexaustivo_417_0058',
304045                     'ext_odecisorexaustivo_417_0059',
304046                     'ext_odecisorexaustivo_417_0060',
304047                     'ext_odecisorexaustivo_417_0061',
304048                     'ext_odecisorexaustivo_417_0062',
304049                     'ext_odecisorexaustivo_417_0063',
304050                     'ext_odecisorexaustivo_417_0064',
304051                     'ext_odecisorexaustivo_417_0065',
304052                     'ext_odecisorexaustivo_417_0066',
304053                     'ext_odecisorexaustivo_417_0067',
304054                     'ext_odecisorexaustivo_417_0068',
304055                     'ext_odecisorexaustivo_417_0069',
304056                     'ext_odecisorexaustivo_417_0070',
304057                     'ext_odecisorexaustivo_417_0071',
304058                     'ext_odecisorexaustivo_417_0072',
304059                     'ext_odecisorexaustivo_417_0073',
304060                     'ext_odecisorexaustivo_417_0074',
304061                     'ext_odecisorexaustivo_417_0075',
304062                     'ext_odecisorexaustivo_417_0076',
304063                     'ext_odecisorexaustivo_417_0077',
304064                     'ext_odecisorexaustivo_417_0078',
304065                     'ext_odecisorexaustivo_417_0079',
304066                     'ext_odecisorexaustivo_417_0080',
304067                     'ext_odecisorexaustivo_417_0081',
304068                     'ext_odecisorexaustivo_417_0082',
304069                     'ext_odecisorexaustivo_417_0083',
304070                     'ext_odecisorexaustivo_417_0084',
304071                     'ext_odecisorexaustivo_417_0085',
304072                     'ext_odecisorexaustivo_417_0086',
304073                     'ext_odecisorexaustivo_417_0087',
304074                     'ext_odecisorexaustivo_417_0088',
304075                     'ext_odecisorexaustivo_417_0089',
304076                     'ext_odecisorexaustivo_417_0090',
304077                     'ext_odecisorexaustivo_417_0091',
304078                     'ext_odecisorexaustivo_417_0092',
304079                     'ext_odecisorexaustivo_417_0093',
304080                     'ext_odecisorexaustivo_417_0094',
304081                     'ext_odecisorexaustivo_417_0095',
304082                     'ext_odecisorexaustivo_417_0096',
304083                     'ext_odecisorexaustivo_417_0097',
304084                     'ext_odecisorexaustivo_417_0098',
304085                     'ext_odecisorexaustivo_417_0099',
304086                     'ext_odecisorexaustivo_417_0100',
304087                     'ext_odecisorexaustivo_417_0101',
304088                     'ext_odecisorexaustivo_417_0102',
304089                     'ext_odecisorexaustivo_417_0103',
304090                     'ext_odecisorexaustivo_417_0104',
304091                     'ext_odecisorexaustivo_417_0105',
304092                     'ext_odecisorexaustivo_417_0106',
304093                     'ext_odecisorexaustivo_417_0107',
304094                     'ext_odecisorexaustivo_417_0108',
304095                     'ext_odecisorexaustivo_417_0109',
304096                     'ext_odecisorexaustivo_417_0110',
304097                     'ext_odecisorexaustivo_417_0111',
304098                     'ext_odecisorexaustivo_417_0112',
304099                     'ext_odecisorexaustivo_417_0113',
304100                     'ext_odecisorexaustivo_417_0114',
304101                     'ext_odecisorexaustivo_417_0115',
304102                     'ext_odecisorexaustivo_417_0116',
304103                     'ext_odecisorexaustivo_417_0117',
304104                     'ext_odecisorexaustivo_417_0118',
304105                     'ext_odecisorexaustivo_417_0119',
304106                     'ext_odecisorexaustivo_417_0120',
304107                     'ext_odecisorexaustivo_417_0121',
304108                     'ext_odecisorexaustivo_417_0122',
304109                     'ext_odecisorexaustivo_417_0123',
304110                     'ext_odecisorexaustivo_417_0124',
304111                     'ext_odecisorexaustivo_417_0125',
304112                     'ext_odecisorexaustivo_417_0126',
304113                     'ext_odecisorexaustivo_417_0127',
304114                     'ext_odecisorexaustivo_417_0128',
304115                     'ext_odecisorexaustivo_417_0129',
304116                     'ext_odecisorexaustivo_417_0130',
304117                     'ext_odecisorexaustivo_417_0131',
304118                     'ext_odecisorexaustivo_417_0132',
304119                     'ext_odecisorexaustivo_417_0133',
304120                     'ext_odecisorexaustivo_417_0134',
304121                     'ext_odecisorexaustivo_417_0135',
304122                     'ext_odecisorexaustivo_417_0136',
304123                     'ext_odecisorexaustivo_417_0137',
304124                     'ext_odecisorexaustivo_417_0138',
304125                     'ext_odecisorexaustivo_417_0139',
304126                     'ext_odecisorexaustivo_417_0140',
304127                     'ext_odecisorexaustivo_417_0141',
304128                     'ext_odecisorexaustivo_417_0142',
304129                     'ext_odecisorexaustivo_417_0143',
304130                     'ext_odecisorexaustivo_417_0144',
304131                     'ext_odecisorexaustivo_417_0145',
304132                     'ext_odecisorexaustivo_417_0146',
304133                     'ext_odecisorexaustivo_417_0147',
304134                     'ext_odecisorexaustivo_417_0148',
304135                     'ext_odecisorexaustivo_417_0149',
304136                     'ext_odecisorexaustivo_417_0150',
304137                     'ext_odecisorexaustivo_417_0151',
304138                     'ext_odecisorexaustivo_417_0152',
304139                     'ext_odecisorexaustivo_417_0153',
304140                     'ext_odecisorexaustivo_417_0154',
304141                     'ext_odecisorexaustivo_417_0155',
304142                     'ext_odecisorexaustivo_417_0156',
304143                     'ext_odecisorexaustivo_417_0157',
304144                     'ext_odecisorexaustivo_417_0158',
304145                     'ext_odecisorexaustivo_417_0159',
304146                     'ext_odecisorexaustivo_417_0160',
304147                     'ext_odecisorexaustivo_417_0161',
304148                     'ext_odecisorexaustivo_417_0162',
304149                     'ext_odecisorexaustivo_417_0163',
304150                     'ext_odecisorexaustivo_417_0164',
304151                     'ext_odecisorexaustivo_417_0165',
304152                     'ext_odecisorexaustivo_417_0166',
304153                     'ext_odecisorexaustivo_417_0167',
304154                     'ext_odecisorexaustivo_417_0168',
304155                     'ext_odecisorexaustivo_417_0169',
304156                     'ext_odecisorexaustivo_417_0170',
304157                     'ext_odecisorexaustivo_417_0171',
304158                     'ext_odecisorexaustivo_417_0172',
304159                     'ext_odecisorexaustivo_417_0173',
304160                     'ext_odecisorexaustivo_417_0174',
304161                     'ext_odecisorexaustivo_417_0175',
304162                     'ext_odecisorexaustivo_417_0176',
304163                     'ext_odecisorexaustivo_417_0177',
304164                     'ext_odecisorexaustivo_417_0178',
304165                     'ext_odecisorexaustivo_417_0179',
304166                     'ext_odecisorexaustivo_417_0180',
304167                     'ext_odecisorexaustivo_417_0181',
304168                     'ext_odecisorexaustivo_417_0182',
304169                     'ext_odecisorexaustivo_417_0183',
304170                     'ext_odecisorexaustivo_417_0184',
304171                     'ext_odecisorexaustivo_417_0185',
304172                     'ext_odecisorexaustivo_417_0186',
304173                     'ext_odecisorexaustivo_417_0187',
304174                     'ext_odecisorexaustivo_417_0188',
304175                     'ext_odecisorexaustivo_417_0189',
304176                     'ext_odecisorexaustivo_417_0190',
304177                     'ext_odecisorexaustivo_417_0191',
304178                     'ext_odecisorexaustivo_417_0192',
304179                     'ext_odecisorexaustivo_417_0193',
304180                     'ext_odecisorexaustivo_417_0194',
304181                     'ext_odecisorexaustivo_417_0195',
304182                     'ext_odecisorexaustivo_417_0196',
304183                     'ext_odecisorexaustivo_417_0197',
304184                     'ext_odecisorexaustivo_417_0198',
304185                     'ext_odecisorexaustivo_417_0199',
304186                     'ext_odecisorexaustivo_417_0200',
304187                     'ext_odecisorexaustivo_417_0201',
304188                     'ext_odecisorexaustivo_417_0202',
304189                     'ext_odecisorexaustivo_417_0203',
304190                     'ext_odecisorexaustivo_417_0204',
304191                     'ext_odecisorexaustivo_417_0205',
304192                     'ext_odecisorexaustivo_417_0206',
304193                     'ext_odecisorexaustivo_417_0207',
304194                     'ext_odecisorexaustivo_417_0208',
304195                     'ext_odecisorexaustivo_417_0209',
304196                     'ext_odecisorexaustivo_417_0210',
304197                     'ext_odecisorexaustivo_417_0211',
304198                     'ext_odecisorexaustivo_417_0212',
304199                     'ext_oespelhocondicionalpr_417_0001',
304200                     'ext_oespelhocondicionalpr_417_0002',
304201                     'ext_oespelhocondicionalpr_417_0003',
304202                     'ext_oespelhocondicionalpr_417_0004',
304203                     'ext_oespelhocondicionalpr_417_0005',
304204                     'ext_oespelhocondicionalpr_417_0006',
304205                     'ext_oespelhocondicionalpr_417_0007',
304206                     'ext_oespelhocondicionalpr_417_0008',
304207                     'ext_oespelhocondicionalpr_417_0009',
304208                     'ext_oespelhocondicionalpr_417_0010',
304209                     'ext_oespelhocondicionalpr_417_0011',
304210                     'ext_oespelhocondicionalpr_417_0012',
304211                     'ext_oespelhocondicionalpr_417_0013',
304212                     'ext_oespelhocondicionalpr_417_0014',
304213                     'ext_oespelhocondicionalpr_417_0015',
304214                     'ext_oespelhocondicionalpr_417_0016',
304215                     'ext_oespelhocondicionalpr_417_0017',
304216                     'ext_oespelhocondicionalpr_417_0018',
304217                     'ext_oespelhocondicionalpr_417_0019',
304218                     'ext_oespelhocondicionalpr_417_0020',
304219                     'ext_oespelhocondicionalpr_417_0021',
304220                     'ext_oespelhocondicionalpr_417_0022',
304221                     'ext_oespelhocondicionalpr_417_0023',
304222                     'ext_oespelhocondicionalpr_417_0024',
304223                     'ext_oespelhocondicionalpr_417_0025',
304224                     'ext_oespelhocondicionalpr_417_0026',
304225                     'ext_oespelhocondicionalpr_417_0027',
304226                     'ext_oespelhocondicionalpr_417_0028',
304227                     'ext_oespelhocondicionalpr_417_0029',
304228                     'ext_oespelhocondicionalpr_417_0030',
304229                     'ext_oespelhocondicionalpr_417_0031',
304230                     'ext_oespelhocondicionalpr_417_0032',
304231                     'ext_oespelhocondicionalpr_417_0033',
304232                     'ext_oespelhocondicionalpr_417_0034',
304233                     'ext_oespelhocondicionalpr_417_0035',
304234                     'ext_oespelhocondicionalpr_417_0036',
304235                     'ext_oespelhocondicionalpr_417_0037',
304236                     'ext_oespelhocondicionalpr_417_0038',
304237                     'ext_oespelhocondicionalpr_417_0039',
304238                     'ext_oespelhocondicionalpr_417_0040',
304239                     'ext_oespelhocondicionalpr_417_0041',
304240                     'ext_oespelhocondicionalpr_417_0042',
304241                     'ext_oespelhocondicionalpr_417_0043',
304242                     'ext_oespelhocondicionalpr_417_0044',
304243                     'ext_oespelhocondicionalpr_417_0045',
304244                     'ext_oespelhocondicionalpr_417_0046',
304245                     'ext_oespelhocondicionalpr_417_0047',
304246                     'ext_oespelhocondicionalpr_417_0048',
304247                     'ext_oespelhocondicionalpr_417_0049',
304248                     'ext_oespelhocondicionalpr_417_0050',
304249                     'ext_oespelhocondicionalpr_417_0051',
304250                     'ext_oespelhocondicionalpr_417_0052',
304251                     'ext_oespelhocondicionalpr_417_0053',
304252                     'ext_oespelhocondicionalpr_417_0054',
304253                     'ext_oespelhocondicionalpr_417_0055',
304254                     'ext_oespelhocondicionalpr_417_0056',
304255                     'ext_oespelhocondicionalpr_417_0057',
304256                     'ext_oespelhocondicionalpr_417_0058',
304257                     'ext_oespelhocondicionalpr_417_0059',
304258                     'ext_oespelhocondicionalpr_417_0060',
304259                     'ext_oespelhopreservaosentido_417_0001',
304260                     'ext_oespelhopreservaosentido_417_0002',
304261                     'ext_oespelhopreservaosentido_417_0003',
304262                     'ext_oespelhopreservaosentido_417_0004',
304263                     'ext_oespelhopreservaosentido_417_0005',
304264                     'ext_oespelhopreservaosentido_417_0006',
304265                     'ext_oespelhopreservaosentido_417_0007',
304266                     'ext_oespelhopreservaosentido_417_0008',
304267                     'ext_oespelhopreservaosentido_417_0009',
304268                     'ext_oespelhopreservaosentido_417_0010',
304269                     'ext_oespelhopreservaosentido_417_0011',
304270                     'ext_oespelhopreservaosentido_417_0012',
304271                     'ext_oespelhopreservaosentido_417_0013',
304272                     'ext_oespelhopreservaosentido_417_0014',
304273                     'ext_oespelhopreservaosentido_417_0015',
304274                     'ext_oespelhopreservaosentido_417_0016',
304275                     'ext_oespelhopreservaosentido_417_0017',
304276                     'ext_oespelhopreservaosentido_417_0018',
304277                     'ext_oespelhopreservaosentido_417_0019',
304278                     'ext_oespelhopreservaosentido_417_0020',
304279                     'ext_oespelhopreservaosentido_417_0021',
304280                     'ext_oespelhopreservaosentido_417_0022',
304281                     'ext_oespelhopreservaosentido_417_0023',
304282                     'ext_osentidoconstroionome_417_0001',
304283                     'ext_osentidoconstroionome_417_0002',
304284                     'ext_osentidoconstroionome_417_0003',
304285                     'ext_osentidoconstroionome_417_0004',
304286                     'ext_osentidoconstroionome_417_0005',
304287                     'ext_osentidoconstroionome_417_0006',
304288                     'ext_osentidoconstroionome_417_0007',
304289                     'ext_osentidoconstroionome_417_0008',
304290                     'ext_osentidoconstroionome_417_0009',
304291                     'ext_osentidoconstroionome_417_0010',
304292                     'ext_osentidoconstroionome_417_0011',
304293                     'ext_osentidoconstroionome_417_0012',
304294                     'ext_osentidoconstroionome_417_0013',
304295                     'ext_osentidoconstroionome_417_0014',
304296                     'ext_osentidoconstroionome_417_0015',
304297                     'ext_osentidoconstroionome_417_0016',
304298                     'ext_osentidoconstroionome_417_0017',
304299                     'ext_osentidoconstroionome_417_0018',
304300                     'ext_osentidoconstroionome_417_0019',
304301                     'ext_osentidoconstroionome_417_0020',
304302                     'ext_osentidoconstroionome_417_0021',
304303                     'ext_osentidoconstroionome_417_0022',
304304                     'ext_osentidoconstroionome_417_0023',
304305                     'ext_osentidoconstroionome_417_0024',
304306                     'ext_osentidoconstroionome_417_0025',
304307                     'ext_osentidoconstroionome_417_0026',
304308                     'ext_osentidoconstroionome_417_0027',
304309                     'ext_osentidoconstroionome_417_0028',
304310                     'ext_osentidoconstroionome_417_0029',
304311                     'ext_osentidoconstroionome_417_0030',
304312                     'ext_osentidoconstroionome_417_0031',
304313                     'ext_oxorederivadaeintegral_417_0001',
304314                     'ext_oxorederivadaeintegral_417_0002',
304315                     'ext_oxorederivadaeintegral_417_0003',
304316                     'ext_oxorederivadaeintegral_417_0004',
304317                     'ext_oxorederivadaeintegral_417_0005',
304318                     'ext_oxorederivadaeintegral_417_0006',
304319                     'ext_oxorederivadaeintegral_417_0007',
304320                     'ext_oxorederivadaeintegral_417_0008',
304321                     'ext_oxorederivadaeintegral_417_0009',
304322                     'ext_oxorederivadaeintegral_417_0010',
304323                     'ext_oxorederivadaeintegral_417_0011',
304324                     'ext_oxorederivadaeintegral_417_0012',
304325                     'ext_oxorederivadaeintegral_417_0013',
304326                     'ext_oxorederivadaeintegral_417_0014',
304327                     'ext_oxorederivadaeintegral_417_0015',
304328                     'ext_oxorederivadaeintegral_417_0016',
304329                     'ext_oxorederivadaeintegral_417_0017',
304330                     'ext_oxorederivadaeintegral_417_0018',
304331                     'ext_oxorederivadaeintegral_417_0019',
304332                     'ext_oxorederivadaeintegral_417_0020',
304333                     'ext_oxorederivadaeintegral_417_0021',
304334                     'ext_oxorederivadaeintegral_417_0022',
304335                     'ext_oxorederivadaeintegral_417_0023',
304336                     'ext_oxorederivadaeintegral_417_0024',
304337                     'ext_oxorederivadaeintegral_417_0025',
304338                     'ext_oxorederivadaeintegral_417_0026',
304339                     'ext_oxorederivadaeintegral_417_0027',
304340                     'ext_oxorederivadaeintegral_417_0028',
304341                     'ext_oxorederivadaeintegral_417_0029',
304342                     'ext_ozeromodularcustaumpasso_417_0001',
304343                     'ext_ozeromodularcustaumpasso_417_0002',
304344                     'ext_ozeromodularcustaumpasso_417_0003',
304345                     'ext_ozeromodularcustaumpasso_417_0004',
304346                     'ext_ozeromodularcustaumpasso_417_0005',
304347                     'ext_obstrucaodinamicaresiduo_417_0001',
304348                     'ext_obstrucaodinamicaresiduo_417_0002',
304349                     'ext_obstrucaodinamicaresiduo_417_0003',
304350                     'ext_obstrucaodinamicaresiduo_417_0004',
304351                     'ext_obstrucaodinamicaresiduo_417_0005',
304352                     'ext_obstrucaodinamicaresiduo_417_0006',
304353                     'ext_obstrucaodinamicaresiduo_417_0007',
304354                     'ext_obstrucaodinamicaresiduo_417_0008',
304355                     'ext_obstrucaodinamicaresiduo_417_0009',
304356                     'ext_obstrucaodinamicaresiduo_417_0010',
304357                     'ext_piindexboundfintm2_417_0001',
304358                     'ext_piindexboundfintm2_417_0002',
304359                     'ext_piindexboundfintm2_417_0003',
304360                     'ext_productiveselection_417_0001',
304361                     'ext_productiveselection_417_0002',
304362                     'ext_productiveselection_417_0003',
304363                     'ext_productiveselection_417_0004',
304364                     'ext_productiveselection_417_0005',
304365                     'ext_productiveselection_417_0006',
304366                     'ext_productiveselection_417_0007',
304367                     'ext_productiveselection_417_0008',
304368                     'ext_productiveselection_417_0009',
304369                     'ext_productiveselection_417_0010',
304370                     'ext_productiveselection_417_0011',
304371                     'ext_productiveselection_417_0012',
304372                     'ext_productiveselection_417_0013',
304373                     'ext_productiveselection_417_0014',
304374                     'ext_productiveselection_417_0015',
304375                     'ext_productiveselection_417_0016',
304376                     'ext_productiveselection_417_0017',
304377                     'ext_productiveselection_417_0018',
304378                     'ext_productiveselection_417_0019',
304379                     'ext_productiveselection_417_0020',
304380                     'ext_productiveselection_417_0021',
304381                     'ext_productiveselection_417_0022',
304382                     'ext_productiveselection_417_0023',
304383                     'ext_productiveselection_417_0024',
304384                     'ext_selectioncost_417_0001',
304385                     'ext_selectioncost_417_0002',
304386                     'ext_selectioncost_417_0003',
304387                     'ext_selectioncost_417_0004',
304388                     'ext_selectioncost_417_0005',
304389                     'ext_selectioncost_417_0006',
304390                     'ext_selectioncost_417_0007',
304391                     'ext_selectioncost_417_0008',
304392                     'ext_selectioncost_417_0009',
304393                     'ext_selectioncost_417_0010',
304394                     'ext_selectioncost_417_0011',
304395                     'ext_selectioncost_417_0012',
304396                     'ext_selectioncost_417_0013',
304397                     'ext_selectioncost_417_0014',
304398                     'ext_selectioncost_417_0015',
304399                     'ext_selectioncost_417_0016',
304400                     'ext_selectioncost_417_0017',
304401                     'ext_selectioncost_417_0018',
304402                     'ext_selectioncost_417_0019',
304403                     'ext_selectioncost_417_0020',
304404                     'ext_selectioncost_417_0021',
304405                     'ext_selectioncost_417_0022',
304406                     'ext_selectioncost_417_0023',
304407                     'ext_selectioncost_417_0024',
304408                     'ext_selectioncost_417_0025',
304409                     'ext_selectioncost_417_0026',
304410                     'ext_tetelestaistop_417_0001',
304411                     'ext_tetelestaistop_417_0002',
304412                     'ext_tetelestaistop_417_0003',
304413                     'ext_tetelestaistop_417_0004',
304414                     'ext_tetelestaistop_417_0005',
304415                     'ext_tetelestaistop_417_0006',
304416                     'ext_xorpsibit_417_0001',
304417                     'ext_xorpsibit_417_0002',
304418                     'ext_xorpsibit_417_0003',
304419                     'ext_xorpsibit_417_0004',
304420                     'ext_xorpsibit_417_0005',
304421                     'ext_xorpsibit_417_0006',
304422                     'ext_xorpsibit_417_0007',
304423                     'ext_xorpsibit_417_0008',
304424                     'ext_xorpsibit_417_0009',
304425                     'ext_xorpsibit_417_0010',
304426                     'ext_xorpsibit_417_0011',
304427                     'ext_xorpsibit_417_0012',
304428                     'ext_xorpsibit_417_0013',
304429                     'ext_xorpsibit_417_0014',
304430                     'ext_acotadarenuncia_417_0001',
304431                     'ext_acotadarenuncia_417_0002',
304432                     'ext_acotadarenuncia_417_0003',
304433                     'ext_acotadarenuncia_417_0004',
304434                     'ext_acotadarenuncia_417_0005',
304435                     'ext_acotadarenuncia_417_0006',
304436                     'ext_acotadarenuncia_417_0007',
304437                     'ext_acotadarenuncia_417_0008',
304438                     'ext_acotadarenuncia_417_0009',
304439                     'ext_acotadarenuncia_417_0010',
304440                     'ext_acotadarenuncia_417_0011',
304441                     'ext_acotadarenuncia_417_0012',
304442                     'ext_acotadarenuncia_417_0013',
304443                     'ext_acotadarenuncia_417_0014',
304444                     'ext_acotadarenuncia_417_0015',
304445                     'ext_acotadarenuncia_417_0016',
304446                     'ext_acotadarenuncia_417_0017',
304447                     'ext_acotadarenuncia_417_0018',
304448                     'ext_acotadarenuncia_417_0019',
304449                     'ext_acotadarenuncia_417_0020',
304450                     'ext_acotadarenuncia_417_0021',
304451                     'ext_acotadarenuncia_417_0022',
304452                     'ext_acotadarenuncia_417_0023',
304453                     'ext_acotadarenuncia_417_0024',
304454                     'ext_acotadarenuncia_417_0025',
304455                     'ext_acotadarenuncia_417_0026',
304456                     'ext_acotadarenuncia_417_0027',
304457                     'ext_acotadarenuncia_417_0028',
304458                     'ext_acotadarenuncia_417_0029',
304459                     'ext_acotadarenuncia_417_0030',
304460                     'ext_acotadarenuncia_417_0031',
304461                     'ext_acotadarenuncia_417_0032',
304462                     'ext_acotadarenuncia_417_0033',
304463                     'ext_acotadarenuncia_417_0034',
304464                     'ext_acotadarenuncia_417_0035',
304465                     'ext_acotadarenuncia_417_0036',
304466                     'ext_aoracaodetomita_417_0001',
304467                     'ext_aoracaodetomita_417_0002',
304468                     'ext_aoracaodetomita_417_0003',
304469                     'ext_aoracaodetomita_417_0004',
304470                     'ext_aoracaodetomita_417_0005',
304471                     'ext_aoracaodetomita_417_0006',
304472                     'ext_aoracaodetomita_417_0007',
304473                     'ext_aoracaodetomita_417_0008',
304474                     'ext_aoracaodetomita_417_0009',
304475                     'ext_aoracaodetomita_417_0010',
304476                     'ext_aoracaodetomita_417_0011',
304477                     'ext_aoracaodetomita_417_0012',
304478                     'ext_aoracaodetomita_417_0013',
304479                     'ext_aoracaodetomita_417_0014',
304480                     'ext_aoracaodetomita_417_0015',
304481                     'ext_aoracaodetomita_417_0016',
304482                     'ext_apisofechapelamaquina_417_0001',
304483                     'ext_apisofechapelamaquina_417_0002',
304484                     'ext_apisofechapelamaquina_417_0003',
304485                     'ext_apisofechapelamaquina_417_0004',
304486                     'ext_apisofechapelamaquina_417_0005',
304487                     'ext_apisofechapelamaquina_417_0006',
````
