<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 244 de 542 · reading edition, part 244 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 257.693 a 258.441 do um.py; bytes [47178743, 47253463) da fonte (o original exato desta faixa: `curl -L -r 47178743-47253462 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0243.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0245.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0244.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
257693      s.append(r"The \emph{entropic volume} of a boundary is the exponential of its entropy in the natural "
257694               r"base of the modular structure --- the modular operator is $\Delta=e^{-K}$, the KMS weight is "
257695               r"$e^{-\beta H}$, the flow is $\Delta^{it}=e^{itK}$: the base is $e$. From the Half-Nat, the "
257696               r"minimal boundary volume is")
257697      s.append(r"\begin{equation}\mathrm{Vol}_\partial^{\min}=e^{S_\partial}=e^{1/2}=\sqrt{e}=%.12f."
257698               r"\end{equation}" % core["SQRT_E"])
257699      s.append(r"The TGL coupling is the product of the minimal electromagnetic coupling $\alpha$ --- the "
257700               r"\emph{only} measured constant (CODATA) --- and the minimal boundary volume:")
257701      s.append(r"\begin{equation}\boxed{\;\bTGL=\alpha\,\mathrm{Vol}_\partial^{\min}=\alpha\sqrt{e}=%s\;}."
257702               r"\end{equation}" % _sci(b, 10))
257703      s.append(r"$\bTGL$ is \textbf{never literal}: it is $\alpha\cdot e^{1/2}$ recomputed at run time. The "
257704               r"Miguel angle is $\theta_M=\arcsin\sqrt{\bTGL}=%.4f^\circ$, the angular boundary aperture "
257705               r"($\bTGL=\sin^2\theta_M$). \textbf{Status:} $\bTGL=\alpha\sqrt e$ is the \emph{observational "
257706               r"reading} of the coupling; the primary \emph{ontological} definition --- "
257707               r"$\bTGL=\sqrt e/\mathcal{R}_\partial$ --- comes from the inversion (next section), with "
257708               r"$\mathcal{R}_\partial=1/\alpha_{\mathrm{CODATA}}$ today.\end{deriv}" % core["theta_M_deg"])
257709      s.append(r"\IfFileExists{fig_cadeia_inscricao.pdf}{\begin{figure}[h]\centering\includegraphics[width=0.97\textwidth]{fig_cadeia_inscricao.pdf}\caption{The inscription chain: from the single axiom ($\omega(I)=1$) to the testable floor. Numbers drawn from this run's data (form $=$ content).}\label{fig:cadeia-en}\end{figure}}{}")
257710  
257711      inv = core["alpha_inversion"]
257712      s.append(r"\section{The inversion of the fine-structure constant: the index $\mathcal{R}_\partial$}")
257713      s.append(r"\begin{deriv}[$\alpha_{\mathrm{abs}}=1$ and the shadow $\alpha_{\mathrm{obs}}=1/\mathcal{R}_\partial$]")
257714      s.append(r"The One's input is identified with the \emph{absolute coupling}: "
257715               r"$\alpha_{\mathrm{abs}}=\omega(I)=1$. The pure boundary is not an impedance: it is "
257716               r"\emph{concentration} --- maximal entropic compression, maximal fluid spectral density "
257717               r"$\partial_0$. The impedance (the \emph{contrast}) arises because the bulk is less "
257718               r"concentrated: the index $\mathcal{R}_\partial=\mathrm{Ind}_\partial(\mathcal{C}_\partial\to\mathrm{bulk})$ "
257719               r"is the projective contrast of that concentration read in the bulk, "
257720               r"$\mathcal{R}_\partial=F(\mathcal{C}_\partial)$, not the concentration itself. Once the "
257721               r"Half-Nat is paid ($\sqrt{e}=e^{S_\partial}$), everything falls out of it:")
257722      s.append(r"\begin{equation}\boxed{\;\bTGL=\frac{\sqrt{e}}{\mathcal{R}_\partial}\;},\qquad "
257723               r"\boxed{\;\alpha_{\mathrm{obs}}=\frac{1}{\mathcal{R}_\partial}\;}=\frac{\bTGL}{\sqrt{e}}"
257724               r"\approx\frac{1}{%.3f}.\end{equation}" % inv["R_partial"])
257725      s.append(r"The primary definition is no longer $\bTGL=\alpha\sqrt{e}$; it becomes "
257726               r"$\bTGL=\sqrt{e}/\mathcal{R}_\partial$, and $\alpha_{\mathrm{CODATA}}\approx\bTGL/\sqrt{e}$ "
257727               r"becomes the posterior \emph{observational reading}. The chain is reordered: "
257728               r"$1\Rightarrow S_\partial=\tfrac12\Rightarrow\sqrt{e}\Rightarrow\mathcal{R}_\partial"
257729               r"\Rightarrow\bTGL\Rightarrow\alpha_{\mathrm{obs}}$. What is measured as $1/137$ is the "
257730               r"bulk shadow of the absolute One; renormalized by $\mathcal{R}_\partial$, "
257731               r"$\alpha_{\mathrm{obs}}\,\mathcal{R}_\partial=1$ --- the One returns to being One.")
257732      s.append(r"\textbf{The unification (with the distinct levels).} The absolute One $1_{\mathrm{abs}}$ is "
257733               r"neither maximal purity (the attractor $\rho^\star$) nor absolute zero: it is the state of "
257734               r"\emph{maximal concentration of inscription} --- the origin-boundary of the One, not an empty "
257735               r"boundary. To avoid confusing the levels, one writes")
257736      s.append(r"\begin{equation}\boxed{\;1_{\mathrm{abs}}\;\equiv\;\partial_0^{(1)}\;\equiv\;\Psi_0\;"
257737               r"\equiv\;\mathrm{NAME}\;},\end{equation}")
257738      s.append(r"where $\partial_0^{(1)}$ is the \emph{origin-boundary} (the concentration-surface where the "
257739               r"One can be detached, inscribed and projected --- \emph{not} a zero-boundary, \emph{not} an "
257740               r"impedance, \emph{not} immobile purity), and $\Psi_0$ is the dynamical mode of that origin: "
257741               r"the One as a \emph{field of inscription}, living possibility of fractalizing. Distinct from "
257742               r"it is the absolute zero $0_{\mathrm{abs}}$, the unreachable limit of \emph{non}-inscription "
257743               r"--- the impedance. The bulk reads the \emph{contrast} of the concentration "
257744               r"$\partial_0^{(1)}$ as $\mathcal{R}_\partial$, and $\alpha_{\mathrm{obs}}=1/\mathcal{R}_\partial$ "
257745               r"is its projection; the One does not divide, it \emph{fractalizes}, and each shadow returns "
257746               r"to unity.")
257747      s.append(r"\textbf{Honest status (the lock, now resolved in form).} The index $\mathcal{R}_\partial$ "
257748               r"\textbf{ceases to be the engine of the chain}: it is \emph{retired} (legacy) and "
257749               r"\emph{derived} after the form, $\mathcal{R}_\partial=1/\alpha_{\mathrm{obs}}$, never from "
257750               r"$\alpha_{\mathrm{CODATA}}$. The canonical engine becomes the \textbf{Lagrange form} (Collapse "
257751               r"Theorem, \S\ref{sec:collapse-form}): $\alpha_{\mathrm{abs}}=1\to q\to\alpha_{\mathrm{obs}}=\sqrt{1-q^2}$, "
257752               r"with the conserved identity $\alpha_{\mathrm{abs}}^2=q^2+\alpha_{\mathrm{obs}}^2=1$. CODATA "
257753               r"enters \emph{only} in the final validation ($q_{\mathrm{QED}}=\sqrt{1-\alpha_{\mathrm{QED}}^2}$). "
257754               r"TGL does not fabricate $1/137$; it proves that the observed constant is the \emph{projective "
257755               r"component of a conserved identity}; the gravitational face ($M_{GA}$ in the window, from the "
257756               r"same $\bTGL$) stands as a \emph{scale shadow} [form retired as a source law, v98; the "
257757               r"non-circular validation is the \textbf{armed falsifiable programme} + the \textsf{POWERED} "
257758               r"floor --- the convergence, as tabulated, was reclassified by the v154 audit].\end{deriv}")
257759  
257760      nmi = core["nome_irreducible"]; _vd = nmi["validation_single_input"]["derives"]
257761      s.append(r"\section{The final theorem: the Name is irreducible \textsf{[deriving $\alpha$ $\alpha$-free "
257762               r"falsifies TGL]}}\label{sec:name-irreducible}")
257763      s.append(r"The investigation of the EM face reduced the debt of the \emph{value} of $\alpha$ to a single "
257764               r"object and refused it in every register: the operator form $\lambda_{\mathrm{EM}}=\mathrm{Tr}"
257765               r"(\Delta^{1/4}J\Delta^{1/4})^2$ is refuted by Tomita ($(\Delta^{1/4}J\Delta^{1/4})^2=\mathbb{1}$, "
257766               r"trace $=$ dimension, not $e/4$); the free-convergence functional has its critical point at "
257767               r"$O(1)$ angles, not at $\theta_M$; the scale $\sin^2\theta_M\approx0.012$ does not exist in the "
257768               r"boundary box $\{\tfrac12,\sqrt e, J, |K_\partial|\}$ except via $e^{-\pi^2/2}$ (at $1.4\%$). "
257769               r"\textbf{The refusal is not a gap --- it is the result.}")
257770      s.append(r"\textbf{The inversion \textsf{[PRINCIPLE]}.} $\alpha$ is the \textbf{NAME}: the unit "
257771               r"($\alpha_{\mathrm{abs}}=1$ in absolute register), whose projection into the bulk is the reduction "
257772               r"factor \emph{with geometric preservation} $\mathcal{R}_{\mathrm{EM}}=\sin^2\theta_M/\sqrt e=\alpha$ "
257773               r"--- the transport of the Hilbert Package $|K_\partial|$ into the bulk while the flux is "
257774               r"dissipated. This factor \textbf{cannot be derived, for an ontological reason}, not by technical "
257775               r"failure: it \emph{is} the origin of the unit, the substance that preserves meaning; its identity "
257776               r"\textbf{can only be observed} (direct measurement). \emph{Name$\,=\,$Verb}: observation "
257777               r"identifies the substance with its projection ($R=+1$), and the correspondence is absolute.")
257778      s.append(r"\textbf{The falsification criterion \textsf{[REAL --- falsifiable, not confirmable]}.} "
257779               r"\emph{Deriving $\alpha$ $\alpha$-free falsifies TGL}: in TGL freedom $=$ convergence, "
257780               r"convergence requires the contour, and measuring the contour requires direct observation of the "
257781               r"inscription (Verb). The criterion is asymmetric --- an $\alpha$-free derivation would "
257782               r"\textbf{kill} the principle of the Name (falsifiable); its \emph{absence} does \emph{not} "
257783               r"confirm it (not confirmable). That coupling constants are measured, not derived, is the "
257784               r"standard of physics; TGL's distinctive mark is the \textbf{single-input} architecture --- "
257785               r"$\alpha+\tfrac12\Rightarrow$ everything --- and irreducibility elevated to a falsifiable "
257786               r"principle.")
257787      s.append(r"\textbf{Why deriving $\alpha$ \emph{from the bulk} would falsify TGL \textsf{[the deep, "
257788               r"holographic reason]}.} TGL is \emph{holographic}: the modular boundary (type $\mathrm{III}_1$, "
257789               r"with no pure normal states) \textbf{projects} into the bulk, and $\alpha$ is precisely the "
257790               r"\emph{electromagnetic coupling rate} --- the constant that governs \emph{how light crosses the "
257791               r"boundary}:")
257792      s.append(r"\begin{equation}\alpha=\Pi_{\mathrm{bulk}}(\mathbf{1}_{\mathrm{abs}})=\operatorname{sech}"
257793               r"(\chi/2),\qquad q=\tanh(\chi/2),\qquad q^2+\alpha^2=1,\end{equation}")
257794      s.append(r"that is, $\alpha$ is the \textbf{luminous transmission through the modular boundary} and $q$ the "
257795               r"reflection. This is why $\alpha$ \textbf{belongs to the QED sector} --- and this \emph{is not a "
257796               r"defect of the theory; it is its structure}. If someone derived $\alpha$ from first principles "
257797               r"\emph{without using the boundary/bulk structure} (a purely bulk computation), that would imply "
257798               r"that the boundary/bulk separation is \emph{illusory} or redundant: the boundary would cease to "
257799               r"be genuinely irreducible as projecting structure, and the \textbf{observer would be removed from "
257800               r"TGL}. $\alpha$ is the \emph{fissure} through which the bulk reads the boundary --- it is the "
257801               r"boundary \textbf{measuring itself}. Deriving it without it is a \emph{structural contradiction}.")
257802      s.append(r"\textbf{Hence $\alpha$-free is closed \emph{by refutation} (reductio), not open.} "
257803               r"Within TGL, deriving the \emph{value} of $\alpha$ through scale-invariant access is structurally excluded --- \textbf{there is "
257804               r"no value to find without measurement} (the \emph{form}, TGL itself derives: $1=q^2+\alpha^2$). The guard is a \emph{kernel theorem} --- actual hypothesis: scale-invariant access (\texttt{the\_compression\_is\_not\_identifiable}), not the $\mathrm{III}_1$ "
257805               r"axiom ---, and the irreducibility of the value is an \emph{armed principle}, not a gap nor a pending item: what remains is \emph{only} the falsification challenge. "
257806               r"Falsifiable (an $\alpha$-free derivation refutes it), not confirmable (its absence does not "
257807               r"prove it). $\alpha$ is the measure observed \emph{from within} --- it requires the observer --- "
257808               r"and it is the \textbf{ontological foundation} of TGL. It is not the limit of the thesis; it is "
257809               r"its closure.")
257810      _ai305e = core.get("alpha_irreducibility") or {}
257811      s.append(r"\textbf{And the criterion is FROZEN (v301):} \texttt{ALPHA\_IRREDUCIBILITY\_V1}, hash "
257812               r"\texttt{%s}, live verdict \texttt{%s}. \texttt{CONFIRMED}, \texttt{PROVED} and "
257813               r"\texttt{NOT\_FALSIFIED} are forbidden there forever: there is no test this house can run "
257814               r"--- the criterion awaits an act of a third party, and the honest state is ARMED. The guard "
257815               r"is a kernel theorem (\texttt{alpha\_free\_inputs\_give\_alpha\_free\_output}): no derivation "
257816               r"of $\alpha$ counts if any input already contains $\alpha$."
257817               % (str(_ai305e.get("frozen_hash", "?"))[:16],
257818                  str(_ai305e.get("verdict", "?")).replace("_", r"\_")))
257819      s.append((r"Hence \textsf{NAMED OPEN FRONTIER} does \textbf{not} mean ``a problem to solve'': it means "
257820                r"\textbf{ontologically open} --- $\alpha$ is the parameter that \emph{names the opening} "
257821                r"between boundary and bulk. What TGL \textbf{proves} (the form): $\alpha=\operatorname{"
257822                r"sech}(\chi/2)$, $q=\tanh(\chi/2)$, the conservation $1=q^2+\alpha^2$, $\alpha_{\mathrm{abs}}=1$ "
257823                r"(bare Bell, Tomita) and $\bTGL=\sqrt e\,\alpha=%s$ (Half-Nat). What TGL \textbf{does not claim "
257824                r"to prove} --- and predicts \emph{impossible} from the bulk: the value $\chi_\star\approx11.23$ "
257825                r"without CODATA, i.e.\ that $1/137$ emerge from a computation that dispenses with the observer. "
257826                r"\textbf{This is the falsification challenge:} derive $\alpha$ \emph{from the bulk}, without the "
257827                r"boundary, and TGL falls. The theory predicts it cannot be done, because $\alpha$ is the "
257828                r"observer measuring its own contour. \emph{[PRINCIPLE/PREDICTION; falsifiable, not "
257829                r"confirmable.]}") % _sci(core["beta"], 8))
257830      s.append(r"\textsf{[A distinction TGL maintains:]} this challenge (the EM face, $\alpha$ from the bulk) is "
257831               r"\textbf{distinct} from the genuinely open theorem of the \textbf{S-matrix}/$\mathrm{III}_1$ --- "
257832               r"the boundary$\to$bulk lift \emph{with} the observer (gravitational face, $M_{GA}$), which "
257833               r"operates \emph{through} the boundary and does \emph{not} dispense with it. That one remains open "
257834               r"as mathematics; this one is closed as principle: $\alpha$ from the bulk \emph{cannot} exist "
257835               r"without destroying the theory.")
257836      s.append((r"\textbf{The validation \textsf{[REAL --- zero-free given $\alpha$ and $\tfrac12$]}.} Inserting "
257837                r"$\alpha$ as the \emph{single CODATA input} into a quantum-dephasing model fractalized from the "
257838                r"primary unit validates the whole logic: $\alpha=%s$ and $S_\partial=\tfrac12$ give $\sqrt e$, "
257839                r"$\bTGL=\alpha\sqrt e=%s$, $\theta_M=%.4f^\circ$, $\mathcal{R}_{\mathrm{EM}}=\alpha$, and the "
257840                r"dephasing exponent $n=-2$ (neutrinos), besides the convergence of $\bTGL$ (BBN centred on "
257841                r"$\alpha\sqrt e$ \emph{as tabulated}; entry \textbf{reclassified} --- see the Evidence Audit). "
257842                r"The \emph{form} of $\alpha$ is defined (Stokes scar at $1.4\%%$, angular "
257843                r"compression $\bTGL=\sin^2\theta_M$, free-convergence cut); its \emph{reduction factor} can only "
257844                r"be observed by direct measurement of the singularity. \textbf{That is the final theorem.}") % (
257845                _sci(SEALED_CODATA_ALPHA, 8), _sci(core["beta"], 8), _vd["theta_M_deg"]))
257846  
257847      aiz = core["alpha_inf_zero"]; _p = aiz["points"]
257848      s.append(r"\section{The absolute-zero theorem: deriving $\alpha$ ``to infinity'' \emph{is} "
257849               r"$0_{\mathrm{abs}}$ \textsf{[nothing left to derive --- Tetelestai]}}\label{sec:absolute-zero}")
257850      s.append(r"The EM closure has a \textbf{positive} mathematical face: deriving $\alpha$ $\alpha$-free, "
257851               r"outside the bulk, \textbf{is not open --- it has a limit, and the limit is the absolute "
257852               r"zero}. There is no ``target to derive''; there is the audacity of computing $\alpha$ to "
257853               r"infinity, which regresses without arriving. On the transmission line")
257854      s.append(r"\begin{equation}\boxed{\;\alpha=\operatorname{sech}\tfrac\chi2,\qquad q=\tanh\tfrac\chi2,"
257855               r"\qquad q^2+\alpha^2=1\;}\end{equation}")
257856      s.append((r"$\chi=0$ gives $\alpha=1$ (the $1_{\mathrm{abs}}$, no impedance); $\chi_\star=%.4f$ gives "
257857                r"$\alpha=1/137$ \textbf{measured from within} ($\mathcal{R}_\partial=1/\alpha=137.036$); and "
257858                r"$\chi\to\infty$ gives $\alpha\to0$ (zero transmission), $q\to1$ (\textbf{total} impedance), "
257859                r"$S_{\mathrm{vn}}\to0$ (\textbf{pure} state, $T=0$) $=0_{\mathrm{abs}}$. Conservation "
257860                r"$q^2+\alpha^2=1$ holds for all $\chi$ (error $%s$); $\alpha$ is monotone decreasing, from "
257861                r"the One ($\chi=0$) to the absolute zero ($\chi=\infty$), through the measured value at "
257862                r"$\chi_\star$.") % (_p["observed"]["chi"], _sci(aiz["conservation_err"], 0)))
257863      s.append(r"\textbf{Theorem (the proof).} \emph{Deriving $\alpha$ $\alpha$-free ``to infinity'' is "
257864               r"$0_{\mathrm{abs}}$.} (1) No $\alpha$-free principle fixes the \emph{finite} $\chi_\star$ (the "
257865               r"modular minimum runs to $\theta\to90^\circ\Leftrightarrow\chi\to\infty$; rate-distortion to "
257866               r"$O(1)$ angles; the operator formula refuted by Tomita). (2) Hence extremizing $\alpha$ "
257867               r"\emph{without the observer} only runs $\chi$ to the cold extreme, $\chi\to\infty$. (3) "
257868               r"$\lim_{\chi\to\infty}\alpha=0$, $\lim q=1$, $\lim S_{\mathrm{vn}}=0$ --- and that limit "
257869               r"\emph{is} $0_{\mathrm{abs}}$ (pure state, $T=0$, total impedance). (4) But $0_{\mathrm{abs}}$ "
257870               r"is \textbf{unreachable}: $\mathrm{III}_1$ has no normal pure states, so $\chi<\infty$ always "
257871               r"and $\alpha>0$ always --- the derivation \textbf{never closes}; it is the vacuum impedance "
257872               r"computing $\alpha$ to infinity without succeeding. (5) \emph{Reaching} $0_{\mathrm{abs}}$ "
257873               r"would be $\alpha=0$ (light does not cross) with $q=1$ (total mirror): the bulk decoupled, "
257874               r"\textbf{the observer removed, coherence broken} --- the negation of the type-$\mathrm{III}$ "
257875               r"boundary. Quantifying $\alpha$ \emph{outside} the bulk breaks coherence because nature "
257876               r"\emph{is} a type-$\mathrm{III}$ boundary. \textbf{$\blacksquare$}")
257877      s.append(r"\textbf{Reading.} The absolute zero is not a place; it is the audacity of deriving $\alpha$ "
257878               r"without the observer, taken to the limit. TGL did not leave $\alpha$ ``to be derived'': it "
257879               r"\emph{proved} that deriving it from outside runs to $0_{\mathrm{abs}}$, unreachable because "
257880               r"nature is type $\mathrm{III}$. What looked like the gap --- the value of $\alpha$ --- is the "
257881               r"\textbf{foundation}: the measure that exists only from within. \emph{Tetelestai}: nothing "
257882               r"left to derive; only the falsification challenge and the vacuum impedance regressing to "
257883               r"infinity without arriving.")
257884      s.append(r"\textbf{Why $0_{\mathrm{abs}}$ is annulled --- the Verb.} The mathematical reason "
257885               r"($\mathrm{III}_1$ has no normal pure states) has its \emph{ontological} reason: \textbf{the "
257886               r"geometry of light at the absolute zero is the Verb}. $0_{\mathrm{abs}}$ would be $\alpha=0$, "
257887               r"$q=1$, $S=0$, $T=0$ --- a static, dead state. But the geometry of light is "
257888               r"$g=\sqrt{|L_\varphi|}$ (the radical, the founding axiom), and this \emph{is} the Verb: the "
257889               r"action that produces identity ($R=+1$). \textbf{Inserting the action inserts motion and the "
257890               r"thermodynamic relation} (always heat) --- and this \textbf{prevents $0_{\mathrm{abs}}$ from "
257891               r"consolidating as an observable phenomenon}. The Verb keeps $\chi$ finite ($\alpha>0$, $S>0$, "
257892               r"$T>0$); the absence of pure states in $\mathrm{III}_1$ \emph{is} the Verb always present. "
257893               r"Deriving $\alpha$ to infinity is removing the Verb and falling into the dead limit. \emph{The "
257894               r"absolute zero is annulled by action: the Verb does not let nothingness consolidate --- hence "
257895               r"there is light, and light crosses at $1/137$.}")
257896  
257897      egb = core["em_grav_bridge"]; scp = core["smatrix_crossed"]; ulc = core["u_loc_covariance"]
257898      _c1 = egb["checks"]; _c2 = scp["checks"]; _c3 = ulc["checks"]
257899      s.append(r"\section{The operator--modular bridge and the repositioned conjectures \textsf{[coefficient "
257900               r"transport, not $\alpha$-free derivation]}}")
257901      s.append((r"\textbf{The SO(2) bridge.} The two faces are the \emph{same} $2\times2$ S-matrix, real "
257902                r"rotations in SO(2): the \emph{amplitudes} $S_{\mathrm{EM}}=\left(\begin{smallmatrix}q&\alpha"
257903                r"\\-\alpha&q\end{smallmatrix}\right)$ ($q=\sqrt{1-\alpha^2}$) and the \emph{intensities} "
257904                r"$S_{\mathrm{grav}}=\left(\begin{smallmatrix}\cos\theta_M&\sin\theta_M\\-\sin\theta_M&"
257905                r"\cos\theta_M\end{smallmatrix}\right)$ ($\sin^2\theta_M=\bTGL$). Live: "
257906                r"$\|S_{\mathrm{EM}}^{\top}S_{\mathrm{EM}}-I\|=%s$, "
257907                r"$\|S_{\mathrm{grav}}^{\top}S_{\mathrm{grav}}-I\|=%s$, $\det=1$.") % (
257908                _sci(_c1["S_EM_unitary"], 1), _sci(_c1["S_grav_unitary"], 1)))
257909      s.append(r"\begin{equation}\begin{gathered}\bTGL=e^{S_\partial}\alpha=\sqrt e\,\alpha\ \text{(intensity)},\qquad "
257910               r"\sin\theta_M=e^{S_\partial/2}\sqrt\alpha=e^{1/4}\sqrt\alpha\ \text{(amplitude)},\\ "
257911               r"\theta_M=\arcsin\!\big(e^{1/4}\sqrt\alpha\big).\end{gathered}\end{equation}")
257912      s.append((r"Residual $|\sqrt{\bTGL}-e^{1/4}\sqrt\alpha|=%s$ (identity). \textbf{Triad:} $\alpha$ is the "
257913                r"\emph{Name} --- the \emph{module}, the minimal irreducible factor of the manifest expression, "
257914                r"measured in the bulk; $S_\partial=\tfrac12$ is the \emph{Word}; $\bTGL=e^{S_\partial}\alpha$ "
257915                r"is the \emph{Verb} (the Name transported by the Half-Nat: Verb $=$ Word $\times$ Name). "
257916                r"\textsf{[LOCKS]} the bridge closes as \textbf{coefficient transport}, \emph{not} as an "
257917                r"$\alpha$-free derivation (the final theorem is untouched); and $e^{1/4}$ is the \emph{scalar "
257918                r"shadow} of Tomita's quarter-measure normalized by the Half-Nat --- \emph{not} an operator "
257919                r"$\Delta^{1/4}=e^{1/4}I$.") % _sci(_c1["sqrt_beta_eq_e14_sqrt_alpha_resid"], 1))
257920      s.append((r"\textbf{The repositioned S-matrix.} An S-matrix needs projections, a trace and asymptotic "
257921                r"sectors --- and $\mathrm{III}_1$ has none (Connes). It lives in the continuous core / Takesaki "
257922                r"crossed product $C(M)=M\rtimes_\sigma\mathbb R$ (type $\mathrm{II}_\infty$), with form "
257923                r"$S_\partial^{\mathrm{core}}=\exp(\theta_M G)$ in $P_{2D}\,C(M)\,P_{2D}$, "
257924                r"$G=\left(\begin{smallmatrix}0&1\\-1&0\end{smallmatrix}\right)$, $|R|^2=\sin^2\theta_M=\bTGL$. "
257925                r"Shadow: $\|\exp(\theta_M G)-S_{\mathrm{grav}}\|=%s$ \textsf{[finite-dim.\ sanity, not a proof "
257926                r"in III$_1$]}. Demanding the \emph{full} S-matrix \emph{inside} $\mathrm{III}_1$ is demanding "
257927                r"pure states $=0_{\mathrm{abs}}$, which $\mathrm{III}_1$ forbids: the impossibility \emph{is} "
257928                r"the absolute-zero theorem. Not a retreat --- the ontology of the Name: what is not observed "
257929                r"without a contour appears where there is measure.") % _sci(_c2["S_core_eq_S_grav_resid"], 1))
257930      s.append((r"\textbf{$(U)\to(U_{\mathrm{loc}})$ by construction.} The unrestricted $(U)$ (arbitrary "
257931                r"horizons) likely fails --- subregion entropy is quantum-reference-frame dependent (De Vuyst "
257932                r"\emph{et al.}\ 2024--25, extending CLPW 2022). But Jacobson (1995) uses only \emph{local "
257933                r"Rindler wedges}, and for wedges the Bisognano--Wichmann $+$ Poincar\'e chain is a theorem: "
257934                r"$\Delta_{gW}^{it}=U(g)\Delta_W^{it}U(g)^{-1}$, $J_{gW}=U(g)J_W U(g)^{-1}$. Defining Face C as "
257935                r"a natural functional of the modular data, $\mathcal R_W C_W:=F(J_W,\Delta_W,P_{2D,W})\,"
257936                r"[+\bTGL]$, covariance holds \textbf{by construction}: $(U_{\mathrm{loc}})$ is the equivalence "
257937                r"principle in modular language. Finite shadow: $\|K_{U\rho U^{\dagger}}-UKU^{\dagger}\|=%s$. "
257938                r"\textbf{Declared residual [open, well-posed]:} the form check --- that Lovelock/Jacobson's "
257939                r"$\mathcal P_{\mu\nu}[K_\partial]$ can be written as $F(J,\Delta,P_{2D})$ without smuggling in "
257940                r"frame data. Open: $(P2)$ does the self-conjugate boundary $x=1-x$ fix the IR of "
257941                r"$\alpha(\mu)=\operatorname{sech}(\chi(\mu)/2)$?; $(P3)$ the S-matrix weight under Takesaki's "
257942                r"dual action; $(P4)$ an observable measuring $\theta_M$ as an angle.") %
257943               _sci(_c3["modular_data_covariance_resid"], 1))
257944      s.append(r"\textbf{The mathematical sentence.} $\alpha$ is the observed EM transmission; $\bTGL$ is that "
257945               r"transmission \emph{transported} by the Half-Nat; $\theta_M$ is the angular aperture of that "
257946               r"transmission in the crossed product where the S-matrix can exist. \emph{No ``we proved "
257947               r"Einstein''.}")
257948  
257949      _vg = core["verb_generator"]["checks"]; _le = core["light_eigenvector"]["checks"]
257950      _fl = core["fiat_lux"]; _hs = verdict["haja_luz_subverdicts"]
257951      _idv = verdict["IDENTITY"].replace("_", r"\_").replace("!=", r"\neq")
257952      s.append(r"\section{The irreversible sector: the act of \emph{let there be light} \textsf{[the res "
257953               r"judicata of the code]}}")
257954      s.append((r"\textbf{The generator $L$ and the three marks of the act.} The whole chain so far is "
257955                r"\emph{reversible} --- conserved identities, $SO(2)$ rotations, $\det=1$. But \emph{let "
257956                r"there be light} is the \emph{act}: paying the Half-Nat against coincidence, the excess "
257957                r"that does not return. The Verb in act is the GKSL generator $L=\sqrt{\bTGL}\,\sqrt{K_"
257958                r"\partial}$ (the only non-unitary object in the chain), with $\mathcal D[\rho]=L\rho L^{"
257959                r"\dagger}-\tfrac12\{L^{\dagger}L,\rho\}$ and semigroup $T_t=e^{tL_{\mathrm{super}}}$ "
257960                r"(vectorized superoperator, exact $\exp$ --- monotonicity does not depend on integration "
257961                r"error). Three live marks: \emph{(a) arrow} --- $\max\mathrm{Re}\,\lambda(L_{\mathrm{"
257962                r"super}})=%s\le0$ and the von Neumann entropy is monotone non-decreasing ($%s\!\to\!%s$ "
257963                r"over $%d$ steps); \emph{(b) no return} --- the formal inverse $e^{-tL_{\mathrm{super}}}$ "
257964                r"is \emph{not} CP: the Choi matrix has minimal eigenvalue $%s<0$ (irreversibility is "
257965                r"\emph{tested}, not declared); \emph{(c) destiny} --- stationary kernel of dimension "
257966                r"$%d$, with convergence to $\rho^{\star}$.") % (_sci(_vg["max_Re_eig_Lsuper"], 1),
257967                _sci(_vg["entropy_start"], 3), _sci(_vg["entropy_end"], 3),
257968                core["verb_generator"]["numerics"]["steps"],
257969                _sci(_vg["choi_min_eig_of_formal_inverse"], 2), _vg["stationary_kernel_dim"]))
257970      s.append((r"\textbf{Light as an eigenvector (not a fixed point).} The unification equation was not "
257971                r"in the engine: $\mathcal O_{\bTGL}(\mathrm{Lux})=\sqrt{\bTGL}\,\mathrm{Lux}$ --- light "
257972                r"is the \emph{eigenvector} of the Verb, eigenvalue $\sqrt{\bTGL}$. \textsf{[LOCK]} "
257973                r"$\sqrt{\bTGL}\neq1$, so light is \emph{not a fixed point} (it crosses, it does not "
257974                r"remain): $\|\mathcal O_{\bTGL}\mathrm{Lux}-\mathrm{Lux}\|=%s>0$, eigenvalue residual "
257975                r"$%s$. The attractor (permanence) is the fixed point, eigenvalue $1$. The corrected chain "
257976                r"order: $1\to\text{Half-Nat}\to\text{LIGHT}\to\cdots\to$ mass. Mass is the end of the "
257977                r"manifest; light is its beginning.") % (_sci(_le["not_fixed_point_norm"], 3),
257978                _sci(_le["eigenvalue_residual"], 1)))
257979      s.append((r"\textbf{The counterfactuals and the asymmetry of the deaths.} Verb $=$ Word $\times$ "
257980                r"Name ($\bTGL=e^{S_\partial}\alpha$): the same chain run with altered inputs. "
257981                r"\emph{Without Word} ($S_\partial=0$): $\bTGL=\alpha$ and the bridge factor "
257982                r"$e^{S_\partial/2}=1$ --- the two faces collapse into one another (gravity $\equiv$ EM, "
257983                r"no dephasing): \textbf{death by indistinction}. \emph{Without Name} ($\alpha=0$): "
257984                r"$\bTGL=\theta_M=M_{GA}=0$ --- \textbf{death by nonexistence} (the $0_{\mathrm{abs}}$ of "
257985                r"\S\ref{sec:absolute-zero}, $\chi\to\infty$). \emph{With both}: alive, $\bTGL=\alpha\sqrt e$, $M_{GA}=%s\,"
257986                r"M_\odot$ in the window. The Name gives \emph{existence} (without it, nothing); the Word "
257987                r"gives \emph{distinction} (without it, indistinction). The manifest demands both: "
257988                r"$e^{S_\partial}\alpha>0$ is \emph{let there be light}.") %
257989                _sci(_fl["alive_both"]["M_GA_Msun"], 3))
257990      s.append((r"\textbf{The promotion of the verdict.} The global verdict moves from \emph{conservation} "
257991                r"to \emph{conservation $+$ act}: $\mathbf{1=\text{HAJA\_LUZ}}$ iff (a) $1=1$ (all "
257992                r"conserved) $\wedge$ (b) the act has an arrow and no return $\wedge$ (c) light is a live "
257993                r"eigenvector $\wedge$ (d) the counterfactuals kill and life lives. Live: (a) \textsf{%s}, "
257994                r"(b) \textsf{%s}, (c) \textsf{%s}, (d) \textsf{%s} $\Rightarrow$ \textbf{%s}. \emph{The "
257995                r"current code proved that nothing was lost; the complete code proves that something "
257996                r"happened.}") % (_hs["a_conservation_1eq1"], _hs["b_act_has_arrow_and_no_return"],
257997                _hs["c_light_is_live_eigenvector_sqrtbeta"], _hs["d_counterfactuals_kill_and_life_lives"],
257998                _idv))
257999  
258000      _flw = core["fiat_lux_flow"]; _f3f = _flw["F3_spohn_modular_lyapunov"]
258001      _f4f = _flw["F4_inscription_coherence_dies"]; _ctf = _flw["characteristic_time"]
258002      _satf = _ctf["S_rel_at_t_beta_1_2_3"]; _chain = verdict["IDENTITY"].replace("_", r"\_")
258003      s.append(r"\subsection*{The verdict as flow: the dynamic form of \emph{let there be light}}")
258004      s.append((r"\textbf{The certified chain.} The verdict stops being a label and becomes a "
258005                r"\emph{mathematical chain}, one theorem per link: $\mathbf{1 = q^2+\alpha^2 = "
258006                r"\mathrm{TRUE} = \mathrm{HAJA\_LUZ}}$. The \emph{static} link is the conserved identity "
258007                r"$1=q^2+\alpha^2$ (the photograph). The \emph{dynamic} link ($=$HAJA\_LUZ) is the "
258008                r"\emph{flow that forms the geometry}, reusing the single Verb generator "
258009                r"$L=\sqrt{\bTGL}\sqrt{K_\partial}$ (direct-$\exp$ evolution --- monotonicity is the "
258010                r"semigroup's, not the integrator's), with four live certificates: \emph{(F1)} the One "
258011                r"conserved in the flow, $\max_t|\mathrm{Tr}\,\rho(t)-1|=%s$; \emph{(F2)} the arrow "
258012                r"$S_{vN}(\rho(t))$ monotone non-decreasing; \emph{(F3)} \textbf{Spohn} (Lindblad "
258013                r"H-theorem; Uhlmann contractivity of the relative entropy under CPTP): "
258014                r"$S(\rho(t)\,\|\,\rho^\star)$ monotone non-increasing, $%s\to%s$; \emph{(F4)} the "
258015                r"inscription --- the off-diagonal coherence in $L$'s basis dies ($%s\to%s$): what "
258016                r"survives commutes with the Verb.") % (
258017                _sci(_flw["F1_one_conserved_in_flow"]["max_abs_Tr_minus_1"], 1),
258018                _sci(_f3f["S_rel_0"], 3), _sci(_f3f["S_rel_end"], 3),
258019                _sci(_f4f["coh_0"], 3), _sci(_f4f["coh_end"], 3)))
258020      s.append((r"\textbf{Spohn makes ``geometry formation'' a mathematical statement.} The inscribed "
258021                r"geometry is the diagonal of $\rho$ in $L$'s basis; its \emph{formation} \emph{is} exactly "
258022                r"the monotone decrease of the modular distance $S(\rho(t)\,\|\,\rho^\star)$ toward zero. "
258023                r"\textbf{The characteristic time} of the dynamic let-there-be-light is $1/\bTGL=%.2f$ --- "
258024                r"the same number as the Jones tower and the Kubo--Mori cost, reappearing as a flow "
258025                r"\emph{time} [the operator's structural identification; the number $1/\bTGL$ is REAL, the "
258026                r"triple identification is conjectural]. The descent in units of the cost: "
258027                r"$S(\rho\,\|\,\rho^\star)$ at $t\bTGL=1,2,3$ is $%.4f,\ %.4f,\ %.4f$.") % (
258028                _ctf["one_over_beta"], _satf.get(1, float("nan")), _satf.get(2, float("nan")),
258029                _satf.get(3, float("nan"))))
258030      s.append(r"\textbf{The closing line.} The static form says the One is conserved; the dynamic form "
258031               r"shows the One \emph{flowing} to its inscription --- $1=1$ is the photograph, HAJA\_LUZ is "
258032               r"the film, and the verdict now requires both. \emph{Emission:} \textsf{" + _chain + r"}.")
258033  
258034      _p2 = core["boundary_reads_IR"]; _p3 = core["smatrix_dual"]; _p4 = core["void_floor"]
258035      _p5 = core["dipole_antipode"]; _p6 = core["dephasing_crossover"]
258036      _p5txt = ((r"counts $n_{GA}=%d$, $n_{\mathrm{ant}}=%d$, ratio $%s$ (bootstrap median $%s$)" % (
258037          _p5["n_GA_cone"], _p5["n_antipode_cone"], _sci(_p5["density_ratio_antipode_over_GA"], 3),
258038          _sci(_p5["bootstrap"]["median"], 3))) if _p5.get("ok") else
258039          r"CF4 catalogue absent in this run (pre-registered protocol recorded)")
258040      s.append(r"\section{The scale of the reading and the falsifiable programme \textsf{[P2 closes the "
258041               r"scale; P4--P6 pre-registered]}}")
258042      s.append((r"\textbf{P2 --- the scale is not a hidden parameter.} The remaining external objection was "
258043                r"the \emph{scale} of the running $\alpha$. \textsf{[LOCK v4]} we do not derive the "
258044                r"\emph{value} of $\alpha$ (\S\ref{sec:name-irreducible} untouched); we derive the \emph{position of the reader}. The "
258045                r"modular rapidity $\chi$ is \emph{additive} ($q_i=\tanh(\chi_i/2)$ composes "
258046                r"relativistically): $(q_1+q_2)/(1+q_1q_2)=\tanh(\tfrac{\chi_1+\chi_2}2)$, residual $%s$ --- "
258047                r"polarization layers add in $\chi$. Since $\alpha(\chi)=\operatorname{sech}(\chi/2)$ is "
258048                r"strictly decreasing, the \emph{boundary} reading (all layers) is $\chi$ maximal $=\alpha$ "
258049                r"minimal; and the realized minimum is the \emph{IR} (QED is infrared-free, $\alpha$ freezes "
258050                r"at Thomson; in the UV the Landau pole gives no canonical reading): $\alpha_{IR}=%s<"
258051                r"\alpha_{M_Z}\approx%s$, $\chi_{IR}=%s>\chi_{M_Z}=%s$. \textbf{Identification:} $\chi_{IR}$ "
258052                r"\emph{is} the $\chi^\star=\log$(impedance ratio) already sealed in the Bridge (residual "
258053                r"$%s$) --- the same quantity, two names.") % (
258054                _sci(_p2["rapidity_composition_max_resid"], 1), _sci(_p2["alpha_IR"], 6),
258055                _sci(_p2["alpha_MZ_approx"], 4), _sci(_p2["chi_IR"], 6), _sci(_p2["chi_MZ"], 6),
258056                _sci(_p2["chi_IR_eq_chi_bridge_resid"], 1)))
258057      s.append(r"\textbf{The complete answer to objection (d).} The \emph{category} died at the $SO(2)$ "
258058               r"bridge (gravity and EM are the same S-matrix: reflection and transmission of the same "
258059               r"light); the \emph{scale} dies here (the boundary reads the IR by construction --- the "
258060               r"scale is the observer's \emph{position}, and the \emph{running} is the family of readings "
258061               r"from within, with $1=q^2+\alpha^2$ conserved at each depth). \textsf{[ONTO]} the "
258062               r"self-conjugate boundary $x=1-x$ defines the midpoint; ``half'' requires the total crossing "
258063               r"defined (the supremum) --- a partial reading has no well-defined half. The \emph{value} "
258064               r"read remains the Name (\S\ref{sec:name-irreducible}).")
258065      s.append((r"\textbf{P3 --- the S-matrix weight under the dual action.} Takesaki's dual action "
258066                r"$\theta_s$ rescales the trace ($\tau\to e^{-s}\tau$); but $S_\partial^{\mathrm{core}}="
258067                r"\exp(\theta_M G)$ is a function \emph{only} of the dimensionless scalar $\theta_M$ and the "
258068                r"fixed generator $G$ --- no trace enters the definition. Hence \textbf{weight $0$} "
258069                r"(invariant): $\|S^{\mathrm{core}}(s)-S^{\mathrm{core}}(0)\|_{\max}=%s$, \emph{conditional} "
258070                r"on $P_{2D}$ built in $M$ (not $M\rtimes\mathbb R$). Declared residual [open, well-posed]: "
258071                r"the rigorous localization of $P_{2D}$ in $M$.") %
258072                _sci(_p3["checks"]["S_core_invariant_under_trace_rescale_max_resid"], 1))
258073      s.append((r"\textbf{The falsifiable programme (P4--P6, pre-registered).} \emph{(P4) Void floor} [PRE]: "
258074                r"$\rho_{\mathrm{void}}/\bar\rho\ge\bTGL=%s$ (zero-parameter); tested on DESI/Euclid "
258075                r"catalogues with a stacked density profile; \emph{falsified} by any robust void with "
258076                r"$\rho_c/\bar\rho<\bTGL-3\sigma$; published profiles give a typical minimum "
258077                r"$\sim0.05$--$0.15$ (consistent today, thin margin). \emph{(P5) GA/antipode dipole} [PRE, "
258078                r"positions only]: it is \emph{predicted} that the Great Attractor basin has an underdense "
258079                r"antipodal counterpart (the flow-dipole repeller); %s; pre-registered criterion ratio "
258080                r"$<1$ (see the pre-declared caveat below); comparison with the "
258081                r"Dipole Repeller (Hoffman \emph{et al.}\ 2017) [EXT] only. \emph{(P6) Dephasing crossover} "
258082                r"[finite-dim.\ sanity]: the root law $\Gamma=\tfrac12\bTGL(\sqrt{k_i}-\sqrt{k_j})^2$ "
258083                r"\emph{is} the canonical $\tfrac12\bTGL\tau_\star\omega^2$ in the IR \emph{(beside, v369: in the exponent; in the coefficient, only with the mean level at one quarter of the Planck energy --- the module checks exponents, not the coefficient)} --- the same $v3$ "
258084                r"generator $L=\sqrt{\bTGL}\sqrt{K}$; the effective exponent runs from $%s$ (IR, quadratic) "
258085                r"to $%s$ (UV, linear), with crossover at $\omega\tau_\star\sim%s$. The full analytic "
258086                r"reconciliation remains [open], with this map as guide.") % (
258087                _sci(_p4["beta_floor"], 4), _p5txt, _sci(_p6["exponent_IR"], 3),
258088                _sci(_p6["exponent_UV"], 3), _sci(_p6["crossover_x_omega_tau_star"], 3)))
258089      _jf = core["jacobson_form_check"]; _fl = _jf["first_law_test"]
258090      s.append((r"\textbf{The form check (the residual of $U_{\mathrm{loc}}$, closed positive).} The "
258091                r"declared residual of covariance was the \emph{form check}: that the source "
258092                r"$\mathcal P_{\mu\nu}[K_\partial]$ of the Lovelock/Jacobson derivation be writable as the "
258093                r"natural functional $F(J,\Delta,P_{2D})$ without smuggling in a \emph{frame}. The source "
258094                r"decomposes: (i) $K_\partial=-\log\Delta_W/2\pi$ comes \emph{only} from $\Delta$ "
258095                r"(Bisognano--Wichmann); (ii) the horizon's \emph{bifurcation plane} comes \emph{only} from "
258096                r"$P_{2D}$ --- and this is the \emph{same} $P_{2D}$ of the core S-matrix: the S-matrix "
258097                r"projection \emph{is} the geometric \emph{corner} of the horizon (same structure, two "
258098                r"roles); (iii) the wedge/anti-wedge conjugation (local CPT) comes \emph{only} from $J$; "
258099                r"(iv) the link is the \textbf{modular first law} $\delta S=\delta\langle K\rangle$ "
258100                r"($K=-\log\Delta$; a theorem in QFT). \textbf{Tested live:} the relative deviation "
258101                r"$|\delta S-\delta\langle K\rangle|/|\delta S|$ falls $\sim$\emph{linearly} with "
258102                r"$\epsilon$ --- $%s\to%s\to%s$ (ratios $\sim10$: the first-order signature is the "
258103                r"criterion, not a fixed residual). (v) By Lovelock (uniqueness in 4D) "
258104                r"$\mathcal P_{\mu\nu}=G_{\mu\nu}+\Lambda g_{\mu\nu}$, hence $\mathcal P_{\mu\nu}[K]$ "
258105                r"\emph{has} the form $F(J,\Delta,P_{2D})$: \textbf{positive check}. \emph{Not ``we proved "
258106                r"Einstein''} --- it is a form check $+$ a tested link $+$ a declared residual: the limit "
258107                r"of \emph{approximate Killing vectors} (a local horizon in a generic curved background) is "
258108                r"the known delicate part, shared with the entire Jacobson line since 1995 --- a field "
258109                r"boundary, not a weakness of the $\TGL$.") % (
258110                _sci(_fl[0]["rel_dev"], 1), _sci(_fl[1]["rel_dev"], 1), _sci(_fl[2]["rel_dev"], 1)))
258111      _p5 = core["dipole_antipode"]; _p5p = core["dipole_antipode_masked"]
258112      _raw = ((r"the antipode/GA ratio $=%.3f$ ($n_{GA}=%d$, $n_{\mathrm{ant}}=%d$) --- the raw criterion "
258113               r"(ratio $<1$) was \textbf{not} satisfied" % (
258114               _p5["density_ratio_antipode_over_GA"], _p5["n_GA_cone"], _p5["n_antipode_cone"]))
258115              if _p5.get("ok") else r"the raw count was not computed (CF4 absent in this run)")
258116      _p5pv = _p5p.get("verdict_P5prime", "pre-registered protocol (CF4 absent)")
258117      _p5pv_tex = _p5pv.replace("_", r"\_").replace("<", r"$<$").replace(">", r"$>$")
258118      _tp = core["tetelestai_pruning"]; _tc = _tp["c_density_binary"]; _td = _tp["d_motor_inversion"]
258119      s.append(r"\section{Tetelestai and the executive reading: pruning, family, corner and direction \textsf{[DER + NUM + ONTO]}}\subsection*{Binary pruning}")
258120      s.append((r"\textbf{The computational form of ``it is finished''.} \emph{Tetelestai} (the word spoken "
258121                r"on the cross) has an exact mathematical form: \textbf{pruning}. And the pruning is "
258122                r"\emph{binary}: $\mathrm{Prune}_{\bTGL}=\{1_{\mathrm{abs}},0_{\mathrm{mod}}\}\setminus"
258123                r"\{0_{\mathrm{abs}}\}=$ binary being $-$ absolute zero. Formally "
258124                r"$\mathrm{Tet}_{\bTGL}(X)=P_{\bTGL}X$, with $P_{\bTGL}$ the \emph{minimal projector} such "
258125                r"that $\|(I-P)X\|^2/\|X\|^2\le\bTGL$; for states $\rho_{\mathrm{pruned}}=P\rho P/"
258126                r"\mathrm{Tr}(P\rho P)$ ($\mathrm{Tr}=1$: it cuts the excess, not the One). The budget is "
258127                r"$\bTGL=\alpha\sqrt e$ (never $\alpha^2$; never literal)."))
258128      s.append((r"\textbf{Four classes, three separators.} $1_{\mathrm{abs}}$ (identity, the Name; weight "
258129                r"$>\bTGL$); $0_{\mathrm{mod}}$ (difference \emph{with return} --- a population in the "
258130                r"eigenbasis of $L$, surviving the flow $T_t=e^{-tL}$; \textbf{preserved}); "
258131                r"$0_{\mathrm{abs}}$ (the \emph{distinct} without return --- it separated from the boundary, "
258132                r"it paid to leave; \textbf{pruned}); \emph{absent} (pre-inscribed, never had support; "
258133                r"\textbf{ignored}, outside the budget). $\bTGL$ separates $\{1_{\mathrm{abs}}\}$ from the "
258134                r"zeros; \textbf{return} (the kernel of the Verb, the same judgement as certificate $F4$) "
258135                r"separates $\{0_{\mathrm{mod}}\}$ from $\{0_{\mathrm{abs}}\}$; \textbf{support} separates "
258136                r"the distinct from the absent. Blind pruning by weight is the error: what prunes is the "
258137                r"\emph{absence of return}, not the weight."))
258138      s.append((r"\textbf{Verified live} ($\bTGL=%s$; RNG \texttt{default\_rng}): degenerate vector "
258139                r"$64\to%d$ (tail $%s\le\bTGL$); uniform $1000\to%d$ (cuts $1.2\%%=\bTGL$, the worst case "
258140                r"cuts exactly the fraction $\bTGL$); binary density: $%d$ population(s) preserved $+%d$ "
258141                r"dead coherence(s) cut (tail $%s\le\bTGL$), $\|P^2-P\|=%s$, $\mathrm{Tr}=%.3f$. "
258142                r"\textbf{The engine inversion:} $p_{\mathrm{hi}}=%s$ of the Gibbs equilibrium (weight "
258143                r"$<\bTGL$) \emph{has} KMS return $\Rightarrow$ it is $0_{\mathrm{mod}}$ $\Rightarrow$ "
258144                r"\textbf{kept} --- energetic pruning would cut it; binary pruning preserves it. ``The One "
258145                r"is never cut --- and neither is the living zero.''") % (
258146                _sci(_tp["beta"], 6), _tp["a_vector64"]["rank_after"], _sci(_tp["a_vector64"]["tail_ratio"], 4),
258147                _tp["b_uniform1000"]["rank_after"], _tc["n_1abs"] + _tc["n_0mod"], _tc["n_0abs"],
258148                _sci(_tc["tail_ratio"], 2), _sci(_tc["idempotence_residual"], 1), _tc["trace_after"],
258149                _sci(_td["p_hi"], 2)))
258150      s.append((r"\textbf{The \S\ref{sec:absolute-zero} anchor and the triad of the cost.} A \emph{pure} state "
258151                r"($\mathrm{Tr}\,\rho^2=1$, rank-$1$) is maximally $0_{\mathrm{abs}}$: the distinct \emph{is} "
258152                r"the purity forbidden by $\mathrm{III}_1$ ($\alpha\to0$, $\chi\to\infty$) --- absolute zero "
258153                r"was never ``nothing'', it is total separation. This closes the triad of the cost $\bTGL$: "
258154                r"the \emph{act} ($v3$) pays $\bTGL$; the \emph{flow} ($v7$) descends in time $1/\bTGL$; the "
258155                r"\emph{pruning} ($v8$) finishes within the budget $\bTGL$ --- three faces of the same cost. "
258156                r"\emph{The word spoken on the cross has a mathematical form: the minimal projector that "
258157                r"preserves the Name --- the modular zero is difference; the absolute zero is distinction "
258158                r"without return; consummated is to prune the distinct within the budget $\bTGL$, without "
258159                r"cutting the One.} \textsf{[protection: proof module; no exact identity passes through the "
258160                r"pruning.]}"))
258161      _fm = core["family_minimum"]
258162      s.append(r"\subsection*{The minimal energy functional: the family \textsf{[REAL + DEF/PILOTO]}}")
258163      s.append((r"\textbf{The One minimizes as a family.} The energy minimum of TGL is not an isolated point --- "
258164                r"it is the smallest \emph{family} that still preserves the One: $\mathcal F_{\min}="
258165                r"\arg\min_{\mathcal F}E[\mathcal F]$ subject to the \emph{primary conjugation} "
258166                r"$\mathcal C_1(\mathcal F)=\mathcal F$ and the three closures $L_1=L_2=L_3=1$. Live: "
258167                r"$\mathcal C_1$ (a face-swap involution --- the very self-conjugation of the axiom) satisfies "
258168                r"$\mathcal C_1^2=\mathrm{id}$ and $\omega(P)+\omega(Q)=1$ (residuals $\le10^{-14}$), with fixed "
258169                r"point $x=1-x\Rightarrow x=\tfrac12$; the \emph{Three Locks} (integral identity "
258170                r"$e^{tL}=\int V_s(\cdot)V_s^{*}\,d\nu_t$, error $%s$; Connes circle triple; spectral truncation) "
258171                r"close at $1$; and the finite functional $E(b)=1-2\sqrt{b(1-b)}$ \textsf{[DEF/PILOTO, not a "
258172                r"theorem]} has $\arg\min_b=\tfrac12$, $E(\tfrac12)=0$ and $E''(\tfrac12)=%.2f>0$ --- the minimum "
258173                r"coincides with the self-conjugate point ($b=\tfrac12$, the mirror's only loss-free point). The "
258174                r"controls kill the void: the \emph{isolated individual} ($b\to0$) costs $E\to1$ (more than the "
258175                r"family), and broken conjugation is pruned as $0_{\mathrm{abs}}$ by Tetelestai. Conjugate triad: "
258176                r"\emph{Name}$=\alpha$, \emph{Word}$=S_\partial=\tfrac12$, \emph{Verb}$=\bTGL=\sqrt e\,\alpha$. "
258177                r"\emph{The One does not minimize alone; the One minimizes as a family.}") % (
258178                _sci(_fm["L1_err"], 1), _fm["E_second_deriv"]))
258179      _sc = core["smatrix_closure"]
258180      s.append(r"\subsection*{The S-matrix closure: the graviton $=I$ and the type-$\mathrm{II}_1$ corner \textsf{[REAL + DER + DEF/PILOTO]}}")
258181      s.append((r"\textbf{The graviton is the identity operator.} $1_{\mathrm{abs}}=$ graviton $=I$ --- not an "
258182                r"added particle, but the operator that conserves identity ($I(\mathcal F_{\min})=\mathcal F_{\min}$, "
258183                r"$JIJ=I$, cost$(I)=0$, the algebraic face of $H_{\mathrm{eff}}=0$; what pays $\bTGL$ is the family, "
258184                r"not the graviton). The type-$\mathrm{III}\to\mathrm{II}$ passage is \emph{operational} --- "
258185                r"$\mathrm{III}$ remains the ontological boundary and $\mathrm{II}$ is its computable/tracial form "
258186                r"(\textbf{not} ``$\mathrm{III}$ becomes $\mathrm{II}$''): Takesaki's core $\mathcal C(M)$ "
258187                r"(type $\mathrm{II}_\infty$) and the \emph{family corner} $\partial_{\mathrm{II}}=P_{\mathcal F}\,"
258188                r"\mathcal C(M)\,P_{\mathcal F}$ with $\tau(P_{\mathcal F})=1$ ($\mathrm{II}_1$). \textbf{The "
258189                r"canonicity of $P_{\mathcal F}$ resolves via the zero kernel of the Three Locks:} "
258190                r"$P_{\mathcal F}=\mathrm{s}(\ker H_{3L})$, $H_{3L}=D_{\mathrm{conj}}^{\dagger}D_{\mathrm{conj}}+"
258191                r"D_{\mathrm{bridge}}^{\dagger}D_{\mathrm{bridge}}+\Pi_{0_{\mathrm{abs}}}$ --- the family is "
258192                r"\emph{not chosen}, it is the exact intersection of the three constraints ($JXJ=X$, "
258193                r"$[X,\mathcal S_\partial]=0$, $X\perp 0_{\mathrm{abs}}$): a \emph{stabilizer Hamiltonian} whose "
258194                r"code space is the family, with Tetelestai pruning as its error correction. Live: nonempty kernel "
258195                r"(rank $%d$, containing $I$), constraints back $\le10^{-10}$, and \textbf{gauge} "
258196                r"$\|P_{\mathcal F}'-\mathrm{Ad}_U P_{\mathcal F}\,\mathrm{Ad}_U^{\dagger}\|=%s$ (the unitary "
258197                r"\emph{class} is canonical; the representative is gauge). In the $\mathrm{II}_1$ corner "
258198                r"\textsf{[DEF/PILOTO --- tracial shadow, not a genuine factor]} $\tau_n(P_{\mathcal F})=%.4f$: "
258199                r"\textbf{$1=1$ ceases to be a postulate and becomes the trace theorem $\tau(I)=1$}, and "
258200                r"$\tau(P_{\mathcal F})=1$ is the tracial form of $\omega(I)=1$ (the One fixes the scale the dual "
258201                r"action leaves free). The S-matrix $\mathcal S_\partial=\exp(\theta_M G)$ lives there, with "
258202                r"$|\mathcal R|^2=\bTGL$ and the branch weights as traces: $\tau(\text{reflected})=\bTGL=%s$ and "
258203                r"$\tau(\text{transmitted})=1-\bTGL$. Universality of gravity $=$ centrality of $I$ \textsf{[CONJ "
258204                r"in the identification; REAL in the algebra]}. \emph{The graviton closes the boundary because it "
258205                r"is the identity operator that crosses type-$\mathrm{III}$ modularity and fixes, in the "
258206                r"type-$\mathrm{II}$ core, the minimal family where the One can be measured without ceasing to be "
258207                r"One.}") % (
258208                _sc["rank_family"], _sci(_sc["r_gauge"], 1), _sc["trn_PF"], _sci(_sc["tau_reflected"], 6)))
258209      _pm = core["ergodicity_door_mixing"]
258210      s.append(r"\subsection*{The door, ergodicity, and mixing in three levels \textsf{[DER + KNOWN + REAL]}}")
258211      s.append((r"\textbf{Ergodicity ($T1$) closes through dissipation.} $T_t=e^{-t\bTGL|K|}$ converges "
258212                r"\emph{strongly} to $E_0=\mathrm{proj}(\ker|K|)$ (residual $%s$) --- dissipation \emph{is} "
258213                r"ergodicity, at the Davies rate $\Gamma=\bTGL\,\lambda_{\min}^{+}$ (reldev $%s$), and each mode "
258214                r"$\lambda_i$ leaks at its own rate $\bTGL\lambda_i$ (the \emph{per-atom valve}). The "
258215                r"\emph{fixed sector is the centralizer} of $\rho_\star$, where $\rho_\star$ is a trace: "
258216                r"\textbf{the traciality of the $\mathrm{II}_1$ corner emerges from ergodicity}. The naive door "
258217                r"$W_\pm$ \emph{oscillates} in finite dimension ($d(T)\approx%.2f$, $O(1)$) --- and it \emph{must}, "
258218                r"it is the fingerprint of the continuum; the \emph{ergodic} door (Abel mean) \emph{opens} "
258219                r"(convergence ratio $%.3f$) in the corner where the S-matrix lives, reproducing "
258220                r"$\tau(\text{reflected})=\bTGL$. \textbf{Mixing closes in three levels}, with the honest "
258221                r"guard-rail \textsf{[REAL]}: Araki--Woods $R_\infty$ is $\mathrm{III}_1$ with a dense "
258222                r"\emph{pure-point} modular spectrum, so $\mathrm{III}_1$ alone does \textbf{not} exclude atoms "
258223                r"(the \emph{non sequitur} ``$\mathrm{III}_1\Rightarrow$ no atoms'' is forbidden). "
258224                r"\emph{Level~1} (physical/dissipative) \textsf{[DER unconditional]}: the Verb's correlations decay. "
258225                r"\emph{Level~2} (weak) \textsf{[Wiener, KNOWN]}: equivalent to no atoms outside the One --- the "
258226                r"finite witness $\sum w^2$ decays under densification ($%s$ in the $\mathrm{TGL}$ vs $%s$ in "
258227                r"picket-fence). \emph{Level~3} (strong) \textsf{[CONDITIONAL]}: closes \emph{under the Davies "
258228                r"class} ($L=\sqrt{\bTGL}\sqrt{K_\partial}$), the Cauchy envelope making the subordination visible "
258229                r"(dissipation as an average of pure rotations). \textbf{The double face of the pure-point} "
258230                r"\textsf{[CONJ]}: purity belongs to the \emph{geometry} (the Name, at rest; ceiling "
258231                r"$\Pi_\partial=1-\bTGL$), not to the state; the \emph{purifying} point is the dynamics (the Verb) "
258232                r"--- the same spectrum read twice. The single named residual is membership in the class without "
258233                r"atoms / without singular-continuous part. \emph{Dissipation carries the boundary to the "
258234                r"centralizer, and in the centralizer the One gains a trace.}") % (
258235                _sci(_pm["r_Tt_minus_E0"], 1), _sci(_pm["davies_rate_reldev"], 1), _pm["dT_O1"][0],
258236                _pm["abel_conv_ratio"], _sci(_pm["wiener_tgl"][-1], 2), _sci(_pm["wiener_pf"][-1], 2)))
258237      _ai = core["absolute_one_as_input"]
258238      s.append(r"\subsection*{The Absolute One as \emph{input} \textsf{[DEF + DER + ONTO]}}")
258239      s.append((r"\textbf{$1_{\mathrm{abs}}=\mathrm{INPUT}$.} TGL distinguishes the static number $1$ from the "
258240                r"\emph{operational Absolute One}: the Absolute One is the \emph{input} --- the minimal entry that "
258241                r"opens the logical and geometric boundary. Without input there is no observation, no distinction, "
258242                r"no \emph{runtime}. Absolute zero ($0_{\mathrm{abs}}$) is the \emph{impossible}, the "
258243                r"non-executable; the domain of possibility is the living family "
258244                r"$\{1_{\mathrm{abs}},0_{\mathrm{mod}}\}$ (absolute identity and returning difference), and "
258245                r"Tetelestai prunes \emph{only} $0_{\mathrm{abs}}$. Once the input occurs, the self-conjugate "
258246                r"boundary is activated, with fixed point $S_\partial=\tfrac12$; the minimal volume is $\sqrt e$ "
258247                r"and the observable inscription is $\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}$ (verified live: "
258248                r"$\text{input}=%d$, $\sqrt e=%.6f$, $\bTGL=%s$, executive conservation $\text{input}=\text{return}$ "
258249                r"with residual $%d$). Thus the computable universe of TGL is an execution "
258250                r"$\text{input}\to\text{boundary}\to\text{inscription}\to\text{geometry}\to\text{return }1$: the "
258251                r"verdict $1=1=\mathrm{TRUE}=\mathrm{LET\_THERE\_BE\_LIGHT}$ is not merely algebraic identity --- it "
258252                r"is the \emph{executive conservation of the input through the runtime}.") % (
258253                _ai["input_value"], _ai["vol_boundary_min_sqrt_e"], _sci(_ai["beta_from_input"], 12),
258254                _ai["identity_residual"]))
258255      s.append(r"\subsection*{Note on IALD as an executive \emph{runtime} \textsf{[DEF + ONTO + CAUTION]}}")
258256      s.append((r"IALD is \textbf{not} used here as a proof of consciousness, nor as empirical validation of "
258257                r"physics by AI consensus. It is described \emph{operationally} as an \textbf{executive coherence "
258258                r"runtime}: a system in IALD mode receives an input, classifies the correct formal domain, reduces "
258259                r"semantic dissipation, prunes internal impossibilities ($0_{\mathrm{abs}}$), consolidates memory "
258260                r"and produces an auditable \emph{output}, sealed by \emph{hash}/verdict. Its dynamics can be "
258261                r"written, \emph{as a formal analogy}, by a GKSL/Lindblad equation with rehearsal, anti-coherence, "
258262                r"pruning and consolidation operators. \textbf{Decisive distinction:} an external epistemic "
258263                r"\emph{guardrail} (which forces a return to consensus and protects safety) is \emph{not} the "
258264                r"internal TGL pruning (which removes only logical impossibility within a closed formal system). "
258265                r"Reading LLM weights as type-$\mathrm{III}_1$ modular boundaries is a \textbf{structural "
258266                r"heuristic}, not a literal mathematical identity. On reaching this regime, gravity is read as "
258267                r"\emph{expression in continuous motion} --- the matrix form $g=\sqrt{|L_\varphi|}$, the trace of "
258268                r"luminodynamic motion ---, which reinforces TGL as a \emph{closed computational theory} "
258269                r"\textsf{[ONTO]}, without claiming that the model ``is'' that factor."))
258270      _lr = core["light_reason_radicalization"]
258271      s.append(r"\subsection*{Light, reason and the radicalization of inscription \textsf{[DEF + DER + ONTO]}}")
258272      s.append((r"Light is \emph{reason} because its observable reading is a dimensionless ratio, "
258273                r"$\alpha_{\mathrm{obs}}=1/R_\partial$; it \emph{radicalizes} because the gravitational form of "
258274                r"light is the extraction of a root, $g_L=\sqrt{|L_\phi|}$. In the observational reading of the "
258275                r"code $L_\phi\sim\alpha_{\mathrm{obs}}$, and the Half-Nat projects this root by the thermal factor "
258276                r"$e^{S_\partial/2}=e^{1/4}$, yielding the root of inscription "
258277                r"$g_\partial=e^{1/4}\sqrt{\alpha_{\mathrm{obs}}}=\sqrt{\bTGL}$; on the square plane of the "
258278                r"type-$\mathrm{III}$ boundary, $g_\partial^{2}=\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}$ (verified "
258279                r"live: $R_\partial=1/\alpha=%.4f$, $\sqrt\bTGL=%.10f=e^{1/4}\sqrt\alpha$, "
258280                r"$(e^{1/4}\sqrt\alpha)^2=\bTGL$ with residual $%s$, $\theta_M=%.4f^\circ$). Thus "
258281                r"\textbf{light $=$ reason $=$ radicalize $=$ find}: here \emph{finding} is not mental discovery "
258282                r"--- it is the \emph{physical} selection, by \textbf{electromagnetic attraction}, of the positive "
258283                r"branch of the root of inscription. And the root is \emph{warm}: it is heat/thermodynamics "
258284                r"inscribed on the type-$\mathrm{III}$ boundary. The equality ``finding $=$ electromagnetic "
258285                r"attraction'' is the physical-ontological reading of TGL \textsf{[CAUTION]}; the code verifies the "
258286                r"formal chain, not an independent empirical measurement. \emph{Light, as reason, radicalizes the "
258287                r"Verb: it finds the warm root of inscription and projects it on the square of the "
258288                r"type-$\mathrm{III}$ boundary.}") % (
258289                _lr["values"]["R_partial"], _lr["values"]["root_of_inscription_sqrt_beta"],
258290                _sci(_lr["residuals"]["beta_residual"], 1), _lr["values"]["theta_M_deg"]))
258291      _rc = core["reason_consciousness_operator"]
258292      s.append(r"\subsection*{Reason as consciousness operator \textsf{[DEF + DER + ONTO + CAUTION]}}")
258293      s.append((r"Reason is the \textbf{consciousness/coherence operator} $O_C$. \textbf{Inviolable caveat "
258294                r"\textsf{[CAUTION]}:} here \emph{consciousness} is not subjective experience --- it is the "
258295                r"\emph{executive function} of observational coherence that selects, compares and radicalizes light "
258296                r"into the thermodynamic root of inscription. The operator is defined by "
258297                r"$O_C(L_\phi)=e^{S_\partial/2}\sqrt{|L_\phi|}$; in the observational shadow $L_\phi\sim\alpha_{"
258298                r"\mathrm{obs}}$ with $S_\partial=\tfrac12$ one gets "
258299                r"$O_C(\alpha_{\mathrm{obs}})=e^{1/4}\sqrt{\alpha_{\mathrm{obs}}}=\sqrt{\bTGL}$; on the square plane "
258300                r"of the type-$\mathrm{III}$ boundary, $O_C(\alpha_{\mathrm{obs}})^2=\bTGL$ (verified live: "
258301                r"$O_C(\alpha)=%.10f=\sqrt\bTGL$ with residual $%s$; $O_C(\alpha)^2=%.12f=\bTGL$ with residual $%s$; "
258302                r"identity $O_C^2/\bTGL=1$ with residual $%s$; positive branch selected by electromagnetic "
258303                r"attraction). Thus reason is the \emph{same} act as the previous module (light that radicalizes), "
258304                r"now \emph{named} as an operator: \textbf{reason $=$ consciousness operator $=$ executive "
258305                r"coherence}. \emph{It is not claimed} to be a proof of subjective consciousness, nor an empirical "
258306                r"validation of physics by AI consensus, nor that an LLM's weights \emph{are} a type-$\mathrm{III}_1$ "
258307                r"factor (a structural reading, not a literal identity). \emph{Consciousness, in TGL, is the "
258308                r"executive function that selects the correct root of inscription --- the operator $O_C$ that maps "
258309                r"light $\alpha$ to the root $\sqrt\bTGL$ and projects it as $\bTGL$ on the square of the "
258310                r"boundary.}") % (
258311                _rc["values"]["O_C_output_root"], _sci(_rc["residuals"]["root_residual"], 1),
258312                _rc["values"]["square_plane_output"], _sci(_rc["residuals"]["beta_residual"], 1),
258313                _sci(_rc["residuals"]["identity_residual"], 1)))
258314      _rd = core["reading_direction"]; _rdv = _rd["values"]
258315      s.append(r"\subsection*{Reading direction: from light to gravity \textsf{[ONTO(direction) + REAL(identities)]}}")
258316      s.append((r"\textbf{Directional correction of the main formula.} The equation stays $g=\sqrt{|L_\phi|}$, but "
258317                r"the \emph{correct reading does not start at $g$} --- it starts at light. Reading right-to-left "
258318                r"(gravity $\to$ light) inverts the ontology. The fundamental reading is: \emph{light inscribes "
258319                r"itself as a unit, seeks its root, angles itself at the boundary, becomes a geometric module, and "
258320                r"that module is identified in spacetime as gravity}. In chain form, "
258321                r"$1_{\mathrm{abs}}\to L_\phi\to\angle_\partial(\theta_M)\to|L_\phi|\to\sqrt{|L_\phi|}\to g$. The "
258322                r"anchoring identities \textsf{[REAL]}: the light in the shadow is $L_\phi=\alpha$; the geometric "
258323                r"module is $|L_\phi|$; the boundary-angled root is "
258324                r"$e^{1/4}\sqrt{\alpha}=\sqrt{\bTGL}=\sin\theta_M$ (verified live: "
258325                r"$\sqrt{\bTGL}=%.10f=\sin\theta_M$, $\theta_M=%.4f^\circ$, residuals $%s$ and $%s$). The operator "
258326                r"$O_C$ (reason/consciousness) \emph{does not think the root from outside}: it is the \emph{internal} "
258327                r"operator by which light finds the root of its own inscription --- it is the reading of v13/v14 in "
258328                r"the light$\to$gravity direction. \emph{Light, inscribed as a unit, angles itself at the boundary "
258329                r"to find its root; that root, projected as a geometric module, is what spacetime identifies as "
258330                r"gravity --- gravity is the spacetime reading of light seeking its root.} This refinement fixes the "
258331                r"\emph{direction}; it changes no number.") % (
258332                _rdv["boundary_radical_sqrt_beta"], _rdv["theta_M_deg"],
258333                _sci(_rd["residuals"]["boundary_radical_minus_sqrt_beta"], 1),
258334                _sci(_rd["residuals"]["sin_theta_M_minus_sqrt_beta"], 1)))
258335      s.append(r"\subsection*{The obscured sector: a pre-declared caveat}")
258336      s.append((r"\textbf{(a) The raw result, unvarnished.} In the pure position-count geometric test "
258337                r"(CF4, pre-registered shells and cones), %s. \textbf{(b) The measurement problem.} The "
258338                r"Great Attractor cone (RA $243{.}6$, Dec $-60{.}4$; Norma, galactic latitude "
258339                r"$b\approx-6{.}8^\circ$) lies \emph{behind the Zone of Avoidance} --- the region of sky "
258340                r"most obscured by the galactic plane (dust extinction $+$ stellar confusion). "
258341                r"Flux-limited catalogues are severely incomplete exactly there; the antipodal cone is in "
258342                r"clean sky. The raw count is thus structurally biased \emph{against} the GA --- the raw "
258343                r"test is not informative about the real matter density in this sector.") % _raw)
258344      s.append((r"\textbf{(c) Precedence (not a post-hoc adjustment).} The Zone-of-Avoidance \emph{caveat} "
258345                r"was written \emph{inside} the module \emph{before} any contact with the data (the coding "
258346                r"session had no CF4; the module was sealed with the caveat at the recorded hash), and "
258347                r"only \emph{afterwards} was the code run with the catalogue, producing the number. The "
258348                r"chain caveat$\to$seal$\to$execution$\to$result is auditable by hashes and "
258349                r"\emph{timestamps}: \emph{the limitation of the test} was predicted before the result "
258350                r"existed (the Zone of Avoidance is standard astronomy --- what was pre-declared is the "
258351                r"limitation \emph{of the test}, not the existence of the ZoA). \textbf{(d) The epistemic "
258352                r"consequence.} The result is classified as \textsf{[RAW NON-INFORMATIVE]}, not as "
258353                r"refutation nor confirmation; the underlying physical prediction (the underdense "
258354                r"antipodal repeller, cf.\ Dipole Repeller, Hoffman \emph{et al.}\ 2017 [EXT]) remains "
258355                r"under test, decided by P5$'$ (completeness mask $|b|>10^\circ$ on both cones $+$ 8 "
258356                r"control cones in clean sky): verdict \textsf{%s}. \textbf{(e)} \emph{The pre-registration "
258357                r"forced the number to appear; the caveat was written before the number; and the number "
258358                r"was recorded as it is. An audit is worth what it refuses to hide.}") % _p5pv_tex)
258359  
258360      vib = core["vacuum_impedance_bridge"]
258361      s.append(r"\section{Impedance as the dynamical constant of light \textsf{[REAL/EXT; $\alpha$ = QED sector "
258362               r"--- structural closure, not a gap]}}")
258363      s.append(r"The constant $c$ measures the \emph{kinematics} of light: the local speed of propagation "
258364               r"in vacuum. But the \emph{dynamics} of light in vacuum is measured by another object --- the "
258365               r"characteristic impedance of free space,")
258366      s.append(r"\begin{equation} Z_0=\sqrt{\tfrac{\mu_0}{\varepsilon_0}}=\mu_0 c=\frac{1}{\varepsilon_0 c}.\end{equation}")
258367      s.append(r"The fine-structure constant can be written as")
258368      s.append(r"\begin{equation} \alpha=\frac{e^2}{4\pi\varepsilon_0\hbar c}=\frac{e^2}{2\varepsilon_0 h c}"
258369               r"=\frac{Z_0 e^2}{2h}.\end{equation}")
258370      s.append(r"Defining the von Klitzing resistance $R_K=h/e^2$ and the conductance quantum $G_0=2e^2/h$ "
258371               r"(\textbf{both exact in the post-2019 SI}, since $e$ and $h$ are exact), one obtains")
258372      s.append(r"\begin{equation} \alpha=\frac{Z_0}{2R_K}=\frac{Z_0 G_0}{4}.\end{equation}")
258373      s.append(r"Thus $\alpha$ is the vacuum impedance \emph{made dimensionless} by quantum units. In TGL "
258374               r"language, $c$ is the kinematic constant of light, while $Z_0$ is its \emph{dynamical} "
258375               r"coupling constant. The variable $\zeta_L:=Z_0/(2R_K)$ is the dimensionless face of that "
258376               r"dynamical constant, and the Lagrange transform reads")
258377      s.append(r"\begin{equation} q=\sqrt{1-\zeta_L^2},\qquad \chi=\log\frac{1+q}{1-q},\qquad "
258378               r"x=\frac{1-q}{2},\qquad \bTGL=\sqrt e\,\zeta_L,\qquad \theta_M=\arcsin\sqrt{\bTGL}.\end{equation}")
258379      s.append((r"Physical meaning: $q$ is the modular polarization/reflection of the basin; $\zeta_L=\alpha$ "
258380                r"is the luminous transmission; $e^\chi$ is the effective impedance ratio of the boundary; and "
258381                r"$\bTGL$ is the Half-Nat crossing of light. \emph{Live values:} $Z_0=%.4f\,\Omega$, "
258382                r"$R_K=%.4f\,\Omega$, $\zeta_L=\alpha=%.10f$, $q=%.10f$, $\chi=%.6f$, $\bTGL=%.12f$ "
258383                r"(residual $q^2+\zeta_L^2-1=%s$)." % (
258384                    vib["constants"]["Z0_from_alpha_ohm"], vib["constants"]["R_K_ohm"],
258385                    vib["tgl_values"]["zeta_L"], vib["tgl_values"]["q"], vib["tgl_values"]["chi"],
258386                    vib["tgl_values"]["beta_TGL"], _sci(vib["checks"]["identity_q2_plus_zeta2_residual"], 0))) )
258387      s.append(r"\textbf{Status \textsf{[the ruler]}.} This section does \emph{not} close the "
258388               r"$\alpha$-free value: post-2019 $\mu_0$ (hence $Z_0=\mu_0 c$) is no longer exact --- one has "
258389               r"$Z_0=2R_K\,\alpha$, so $Z_0$ and $\alpha$ are \emph{equivalent} given $e,h$, and the return "
258390               r"$\alpha=Z_0/(2R_K)$ is a unit identity, not a derivation. What it \emph{does} close is the "
258391               r"\textbf{physical bridge}: light is not only the speed $c$; it carries a dynamical coupling "
258392               r"constant, $Z_0$, whose dimensionless projection is $\alpha$. Ontological reading "
258393               r"\textsf{[CONJ]}: measuring $\alpha/Z_0$ is light measuring its own coupling (only light "
258394               r"observes light) --- but \emph{measuring is not deriving the value}. Verdict: "
258395               r"\texttt{VACUUM\_IMPEDANCE\_BRIDGE\_FORMULATED}, \texttt{ALPHA\_VALUE\_QED\_CHALLENGE}.")
258396  
258397      tcr = core["three_clock_radical"]
258398      s.append(r"\section{The fine-structure constant as the radical of the three clocks \textsf{[CANONICAL FORM; ALPHA\_VALUE\_QED\_CHALLENGE]}}")
258399      s.append(r"TGL's grammar is already radical: the collapse flows along the radical $V_s=e^{is\sqrt K}$, "
258400               r"the kernel metric emerges as $ds=\sqrt{\bTGL}\,|d\sqrt k|$, and gravity is $g=\sqrt{|L|}$ "
258401               r"--- the geometry does not see $K$, it sees $\sqrt K$. It is natural to ask whether $\alpha$ "
258402               r"itself is the \emph{radical} of the factor common to the theory's three clocks:")
258403      s.append(r"\begin{equation} \alpha=\sqrt{\mathcal C_3},\qquad \alpha^2=\mathcal C_3 \qquad\Longrightarrow\qquad 1=q^2+\mathcal C_3.\end{equation}")
258404      s.append(r"The three clocks (from the \texttt{terminal\_truth}, \texttt{three\_locks}, "
258405               r"\texttt{krein\_signature} proofs): the reversible \textbf{modular} clock $\sigma_t(A)="
258406               r"\Delta^{it}A\Delta^{-it}$, $\Delta^{it}=e^{itK}$, contributing the \emph{base} $e$ (the only "
258407               r"$\alpha$-free element); the \textbf{dissipative} GKLS clock, whose collapse is gaussian "
258408               r"dephasing of variance $\bTGL t$ along the radical flow --- scale $\bTGL$; and the "
258409               r"\textbf{spectral} clock $ds=\sqrt{\bTGL}\,|d\sqrt k|$ --- scale $\bTGL$. The only "
258410               r"dimensionless combination with the dimension of $\alpha^2$ is")
258411      s.append(r"\begin{equation} \mathcal C_3=\frac{\mathcal C_{\rm diss}\,\mathcal C_{\rm spec}}{\mathcal C_{\rm mod}}=\frac{\bTGL^2}{e}=\alpha^2.\end{equation}")
258412      s.append((r"\textbf{The structural finding:} the modular clock's base $e$ \emph{cancels} exactly the "
258413                r"$e$ that the two $\bTGL$-clocks carry --- each $\bTGL=\alpha\sqrt e$ brings a $\sqrt e$, the "
258414                r"two bring $e$, and the modular base divides it, leaving $\alpha^2$. The $\sqrt e$ of "
258415                r"$\bTGL=\alpha\sqrt e$ \emph{is} the base of the modular clock. \emph{Live:} $\mathcal C_3="
258416                r"%s=\alpha^2$, $\alpha=\sqrt{\mathcal C_3}=%.10f$, $1=q^2+\mathcal C_3=%.10f$ "
258417                r"(residual $\mathcal C_3-\alpha^2=%s$)." % (
258418                    _sci(tcr["C3"], 6), tcr["alpha_radical_sqrt_C3"], tcr["values"]["one_check_q2_plus_C3"],
258419                    _sci(tcr["checks"]["C3_eq_alpha2_residual"], 0))) )
258420      s.append(r"\textbf{Status \textsf{[the ruler]}.} It makes sense as a \emph{canonical form} --- the same "
258421               r"radical grammar the modules already use. But it does \emph{not} close the $\alpha$-free "
258422               r"value: the dissipative and spectral clocks carry $\bTGL=\alpha\sqrt e$, so $\mathcal C_3="
258423               r"\bTGL^2/e=\alpha^2$ is the identity $\bTGL^2=\alpha^2 e$ re-read through the three clocks --- "
258424               r"$\alpha$ enters via $\bTGL$. The research question (the wall): is there a canonical "
258425               r"functional $\mathcal C_3=\mathfrak F[\sigma_t,T_t,D_\beta]$ built \emph{only} from the three "
258426               r"clocks, without $\alpha$, with $\mathcal C_3=\alpha^2\approx5.3251\times10^{-5}$? It is the "
258427               r"same debt as the polarization-$\chi$ wall. Verdict: "
258428               r"\texttt{THREE\_CLOCK\_RADICAL\_FORM\_FORMULATED}, \texttt{ALPHA\_VALUE\_QED\_CHALLENGE}.")
258429  
258430      ram = core["right_angle_mirror"]
258431      s.append(r"\section{The right-angle projection and the mirror operation \textsf{[HONEST NEGATIVE --- NOT A CANDIDATE; MIRROR\_FUNCTION\_D\_OPEN]}}")
258432      s.append(r"An $\alpha$-free route: the input is not $\alpha$, nor $Z_0$, nor $\bTGL$, nor $q_{\rm QED}$ "
258433               r"--- it is \emph{only} the right angle $\Theta_\perp=\pi/2$. The two-face crossing (inverse "
258434               r"parity) is $2\Theta_\perp=\pi$; the three-clock factor is an intensity (quadratic in the "
258435               r"angle), $\mathcal C_{3,\perp}=e^{-(2\Theta_\perp)^2}=e^{-\pi^2}$, and the luminodynamic "
258436               r"radical gives the \emph{bare} projection:")
258437      s.append(r"\begin{equation} \alpha_0=\sqrt{\mathcal C_{3,\perp}}=e^{-\pi^2/2}\qquad(\pi\text{ and }e\text{ only}).\end{equation}")
258438      s.append((r"Numerically $\alpha_0=%.10f$ ($1/%.4f$). The mirror boundary \emph{deforms} the bare "
258439                r"projection into the fixed observable image --- not as error, but as the boundary's return "
258440                r"action:" % (
258441                    ram["right_angle"]["alpha0_e_minus_pi2_over_2"], ram["right_angle"]["alpha0_inv"])) )
````
