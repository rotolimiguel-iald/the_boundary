<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 222 de 484 · reading edition, part 222 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 235.175 a 235.940 do um.py; bytes [40261515, 40336057) da fonte (o original exato desta faixa: `curl -L -r 40261515-40336056 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0221.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0223.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0222.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
235175                r"$\alpha=e^{-\pi^2/2+2\alpha}$ is idempotence, and it stands. Since in $\bTGL$ there is no "
235176                r"superposition without the Name, the double inscription cannot count the same identity twice: "
235177                r"the spectral self-intersection is subtracted, $\mathcal D_{\rm rec}=2\alpha-\lambda\alpha^2$ "
235178                r"(inclusion--exclusion of the two faces). The structural reading \textsf{[CONJ]} is "
235179                r"$\lambda=(\sqrt e/2)^2=e/4$ (the Half-Nat per face squared --- the inscription of one psionic "
235180                r"binding module in the angular square), whence "
235181                r"$\alpha=\exp(-\pi^2/2+2\alpha-\tfrac e4\alpha^2)$ gives $1/\alpha=%.6f$. \textbf{The ruler "
235182                r"\textsf{[critical]}:} this $%.3f$ ppm is \emph{misleading} --- adding $-\lambda\alpha^2$ with "
235183                r"free $\lambda$ \emph{always} hits CODATA (a one-parameter fit; $\lambda_{\rm exact}=%.4f$). "
235184                r"The honest figure of merit is $e/4$ vs $\lambda_{\rm exact}=%.3f\%%$ (the "
235185                r"$\alpha^2\sim3.6\times10^{-5}$ term makes $\alpha$ \emph{blind} to $\lambda$; the sub-ppm "
235186                r"window is wide, $\sim[0.66,\,0.70]$, and $e/4$ is not singled out). $\lambda=e/4$ is "
235187                r"motivated, not derived; the kernel would have to give $0.6791$, not exactly $e/4$. Verdict: "
235188                r"\texttt{IDEMPOTENT\_RECONSTRUCTION\_FORM\_FORMULATED}, \texttt{LAMBDA\_KERNEL\_OPEN}, "
235189                r"\texttt{ALPHA\_VALUE\_QED\_CHALLENGE}." % (
235190                    ir["alpha_idem_inv"], ir["alpha_idem_ppm"], ir["lambda_exact_for_codata"],
235191                    100 * ir["lambda_residual_REAL"])) )
235192  
235193      ct = core["clock_theorem"]
235194      s.append(r"\section{The Conditional Clock Theorem: the electromagnetic face as an \emph{ontologically} open frontier (the boundary/bulk fissure, not a gap)}")
235195      s.append(r"\begin{deriv}[$\mathcal{R}_\partial=N_\beta=e^{\ell_\beta}$, $\ell_\beta=S(\rho_B\Vert\rho_\beta)$]")
235196      s.append(r"The index $\mathcal{R}_\partial$ is no parachute number: it reduces to \emph{one} "
235197               r"$\alpha$-free object. The first distinction of the One, with no breaking of identity, is the "
235198               r"\textbf{Bell} state $\rho_B$ (the first causal mirror; reduced $=\mathbf 1_d/d$). Under the "
235199               r"\textbf{Connes--Davies} generator $\mathcal{L}_{\mathrm{CD}}$ --- reversible part (modular "
235200               r"cocycle, von Neumann $\dot\rho=-i[H,\rho]$) $+$ dissipative part (KMS-balanced Davies "
235201               r"semigroup) --- the boundary relaxes to a stationary state $\rho_\beta$, and the "
235202               r"informational cost of keeping it open is")
235203      s.append(r"\begin{equation}\boxed{\;\ell_\beta=S(\rho_B\Vert\rho_\beta)\;},\qquad "
235204               r"\mathcal{R}_\partial=N_\beta=e^{\ell_\beta},\qquad \alpha_{\mathrm{obs}}=\frac{1}{N_\beta},"
235205               r"\qquad \bTGL=\frac{\sqrt e}{N_\beta}.\end{equation}")
235206      s.append((r"\textbf{Theorem (conditional), verified live \textsf{[DER, $\alpha$-free in the "
235207                r"structure]}.} For a generator $\mathcal{L}_{\mathrm{CD}}$ built from a modular Hamiltonian "
235208                r"$K$ (\emph{never} from $\alpha$), $\rho_\beta$ is a \textbf{genuine fixed point} "
235209                r"(Davies residual $=%s$), and $\ell_\beta$ is \textbf{finite, $\alpha$-free and computable} "
235210                r"($\ell_\beta=%.4f$ for a generic $K$). The electromagnetic face of TGL thus reduces to the "
235211                r"$\alpha$-free determination of $\ell_\beta$.") %
235212               (_sci(ct["fixed_point_residual"], 1), ct["ell_beta_alpha_free"]))
235213      rc = ct["reduced_core_2level"]
235214      s.append(r"\textbf{Core reduction \textsf{[DER]}.} The TGL boundary carrier is the operator "
235215               r"$\hat Q=\mathbf 1-\hat P_{2D}$ \textsf{[REAL]}, whose anticommutation $\{\hat Q,\rho^\star\}=0$ "
235216               r"leaks exactly $\sin^2\theta_M=\bTGL$ --- the boundary is \emph{two-level self-conjugate} "
235217               r"(Bell). Hence $\rho_\beta$ does not require a generic $K$: it collapses to a two-level Gibbs "
235218               r"state with a \emph{single} modular gap $\chi$, and")
235219      s.append(r"\begin{equation}\boxed{\;\ell_\beta(\chi)=\log\cosh\frac{\chi}{2}\;}\qquad\Longrightarrow"
235220               r"\qquad\boxed{\;\alpha_{\mathrm{obs}}=\operatorname{sech}\frac{\chi}{2}\;},\qquad "
235221               r"\bTGL=\sqrt e\,\operatorname{sech}\frac{\chi}{2}.\end{equation}")
235222      s.append((r"\textbf{The derivational core of $\alpha$ collapses from a modular Hamiltonian ($d-1$ "
235223                r"levels) to ONE number $\chi$} --- the whole electromagnetic face in one line. A gap "
235224                r"$\chi_\star=%.4f$ gives $N_\beta=137.036=1/\alpha$, but $\chi_\star$ is \emph{not} "
235225                r"canonical ($\chi_\star/\ell_\beta=%.3f$; $\alpha$ enters \emph{only} here, in the "
235226                r"validation). $\alpha$ is the residual current crossing the thermal resistance $\chi$ of the "
235227                r"modular zero: $\chi\to\infty$ ($0_{\mathrm{abs}}$, $T\to0$) $\Rightarrow\alpha\to0$; $\chi=0$ "
235228                r"($T\to\infty$) $\Rightarrow\alpha=1$.") %
235229               (rc["kappa_star_for_137"], rc["kappa_star_for_137"] / ct["ell_beta_target_for_alpha_log_inv_alpha"]))
235230      tl = rc["third_law"]
235231      s.append((r"\textbf{The thermal-modular law (third law in the open modular system) \textsf{[REAL/EXT]}.} "
235232                r"That $\chi<\infty$ is the \emph{third law realized algebraically}: $0_{\mathrm{abs}}$ "
235233                r"($\chi=\infty$, pure state $P_\Omega$, $T=0$) is \textbf{unreachable} --- the algebra of the "
235234                r"absolute One is \textbf{type III$_1$}, which \emph{has no pure normal states}, so the "
235235                r"thermal zero is not a normal state and the system lives at $\chi<\infty$ ($0_{\mathrm{mod}}$). "
235236                r"This gives the \emph{limit} and the \emph{form}, not the value. The Nernst form (residual "
235237                r"entropy $S(\rho_\chi)=\tfrac12$ nat $=$ Half-Nat) was \textbf{tested and refuted} ($\chi=%.2f$, "
235238                r"$\alpha=%.2f\neq1/137$).") %
235239               (tl["nernst_test_refuted"]["kappa"], tl["nernst_test_refuted"]["alpha"]))
235240      s.append(r"\textbf{The unification of the two walls.} In genuine III$_1$ the modular spectrum is "
235241               r"\emph{continuous} (no gap): $\chi$ is the gap of the \emph{finite shadow} (type-I "
235242               r"approximant / split), and its value is the \textbf{canonical modular normalization} --- the "
235243               r"\emph{same} canonical split (modular S-matrix) on which the Great Attractor mass depends. The "
235244               r"scale freedom $K_\chi\mapsto\lambda K_\chi$ is broken by Tomita ($-\log\Delta$ has a canonical "
235245               r"scale), but the value requires the $\Delta$ of the Bell embedding into "
235246               r"$\mathcal{M}_{\mathrm{abs}}$. \textbf{The electromagnetic face ($\chi$) and the gravitational "
235247               r"face (split, mass) are the same open theorem: fixing the canonical modular normalization in "
235248               r"III$_1$.} The third law says \emph{why} $\chi$ is finite; the \emph{value} is the canonical "
235249               r"split, still open.")
235250      cn = rc["canonical_normalization"]
235251      s.append((r"\textbf{The canonical normalization proves $\alpha_{\mathrm{abs}}=1$ \textsf{[REAL]}.} The "
235252                r"attack went at the Tomita modular Hamiltonian of the Bell embedding: the maximally entangled "
235253                r"state has reduced $\rho_B=\mathbf 1_d/d$, \emph{KMS at infinite temperature}, so "
235254                r"$\Delta=\mathbf 1$ and $K=-\log\Delta=0$ \emph{exactly} ($K_{\mathrm{bare}}=%s$). Therefore "
235255                r"$\chi_{\mathrm{Bell}}=0$ and $\boxed{\alpha_{\mathrm{abs}}=\operatorname{sech}(0)=1}$: the "
235256                r"absolute coupling \emph{is} unity --- not by postulate, but by modular triviality of the One. "
235257                r"What is measured as $1/137$ is the \textbf{renormalized projection}") % _sci(cn["K_modular_bare_Bell"], 1))
235258      s.append(r"\begin{equation}\boxed{\;1=\alpha_{\mathrm{abs}}\ \xrightarrow{\ \Pi_{\mathrm{bulk}}=\operatorname{sech}(\chi/2)\ }\ \alpha_{\mathrm{obs}}=\frac{1}{137.036}\;}.\end{equation}")
235259      s.append(r"The $\chi>0$ (the depth of the $1/137$) is \emph{not} in the bare Bell modular structure "
235260               r"(which gives $\chi=0$, $\alpha=1$): it is the \textbf{depth of thermal relaxation} --- the "
235261               r"departure from $\mathbf 1/d$ towards $\rho_\beta$, as the One crosses the structured vacuum "
235262               r"$0_{\mathrm{mod}}$ ($\neq 0_{\mathrm{abs}}$). That $\chi$ is the electromagnetic coupling, the "
235263               r"\textbf{irreducible input}. \emph{The modular structure derives the absolute value "
235264               r"($\alpha_{\mathrm{abs}}=1$, proven), the form ($\alpha=\operatorname{sech}\tfrac\chi2$) and the "
235265               r"relations ($\bTGL=\alpha\sqrt e$); the projected value $1/137$ is the depth of the modular zero "
235266               r"$=$ the input.} The One feeds $\alpha_{\mathrm{abs}}=1$; the $1/137$ is its shadow after the "
235267               r"crossing.")
235268      s.append((r"\textbf{The QED sector --- structural closure, not a gap \textsf{[PRINCIPLE/PREDICTION]}.} "
235269                r"The \emph{value} of $\ell_\beta=\log(1/\alpha)=%.4f$ depends on $K$, and no bulk-only "
235270                r"$\alpha$-free $K$ gives it --- but this is \textbf{not} an unsolved problem; it is the "
235271                r"structure. TGL is \emph{holographic}: the $\mathrm{III}_1$ boundary projects to the bulk, and "
235272                r"$\alpha=\Pi_{\mathrm{bulk}}(\mathbf 1_{\mathrm{abs}})=\operatorname{sech}(\chi/2)$ is the "
235273                r"\textbf{luminous transmission across the boundary} --- the rate at which light crosses it. "
235274                r"$\mathcal{R}_\partial$ being \emph{named open} means \textbf{ontologically open}: $\alpha$ is "
235275                r"the \emph{fissure} through which the bulk reads the boundary --- the boundary measuring "
235276                r"itself. $\alpha_{\mathrm{CODATA}}$ enters \emph{only} in the reading; this is the structure, "
235277                r"not a debt.") % ct["ell_beta_target_for_alpha_log_inv_alpha"])
235278      s.append(r"\textbf{The falsification challenge \textsf{[falsifiable, not confirmable]}.} If anyone "
235279               r"derived $\alpha$ from first principles \emph{without} the boundary/bulk structure (a purely "
235280               r"bulk computation), the boundary/bulk split would be redundant, the boundary would cease to be "
235281               r"an irreducible projector, and \textbf{the observer would be removed from TGL} --- destroying "
235282               r"the program. So: \emph{derive $\alpha$ from the bulk, without the boundary, and TGL falls.} The "
235283               r"theory predicts you cannot, because $\alpha$ \emph{is} the observer measuring its own contour. "
235284               r"\textsf{[Distinct from the genuinely open S-matrix/$\mathrm{III}_1$ theorem --- the "
235285               r"boundary$\to$bulk lift \emph{with} the observer, the gravitational face/$M_{GA}$ --- which "
235286               r"operates \emph{through} the boundary and does not dispense with it.]}")
235287      s.append(r"\textbf{Ruler-guard.} One does not set $g_{00}^{(\beta)}=\alpha^2$ nor "
235288               r"$\ell_\beta=-\log\alpha_{\mathrm{CODATA}}$ --- either reintroduces $\alpha$ (circular). The "
235289               r"Bell co-emergence \emph{grounds the Half-Nat} (reduced $\mathbf 1_2/2\Rightarrow CCI=\tfrac12"
235290               r"\Rightarrow S_\partial=\tfrac12$), but does \emph{not} fix $\ell_\beta$: the $\tfrac12$ is the "
235291               r"$\sqrt e$ offset that ties $\bTGL$ to $\alpha$, not $\alpha$ to first principles. \textbf{The "
235292               r"closure: $\alpha$ belongs to QED; deriving it bulk-only falsifies the holographic boundary.}"
235293               r"\end{deriv}")
235294  
235295      afp = core["alpha_form_proof"]
235296      s.append(r"\section{The Collapse Theorem for the form of $\alpha$ (self-verifying proof module)}\label{sec:collapse-form}")
235297      s.append(r"\begin{deriv}[$\alpha_{\mathrm{obs}}=\Pi_{\mathrm{bulk}}(1_{\mathrm{abs}})=\operatorname{sech}\tfrac\chi2$]")
235298      s.append(r"TGL does \textbf{not} derive $1/137$ (the renormalized QED value); it derives the "
235299               r"\textbf{form} by which the absolute One projects itself as the electromagnetic coupling. This "
235300               r"is the last derivation, and it is verified step by step \emph{live} by the module "
235301               r"\texttt{prove\_alpha\_form} (form$=$content). The hidden modular Hamiltonian reveals itself "
235302               r"\emph{only} in the projection --- and that projection \emph{is} the minimal coupling:")
235303      # verified-steps table (live): fixed LaTeX rows, checks read from core
235304      _rows = [
235305          r"1. $\alpha_{\mathrm{abs}}=\operatorname{sech}(0)=1$ \ (Tomita of bare Bell: $\Delta=\mathbf 1$, $K=0$)",
235306          r"2. $\ell(\chi)=S(\mathbf 1/2\Vert\rho_\chi)=\log\cosh\tfrac\chi2$ \ $[\forall\chi]$",
235307          r"3. $\alpha_{\mathrm{obs}}=e^{-\ell}=\operatorname{sech}\tfrac\chi2=\Pi_{\mathrm{bulk}}(1_{\mathrm{abs}})$",
235308          r"4. $\operatorname{sech}$ form: $Z=e^{\chi/2}+e^{-\chi/2}=2\cosh\tfrac\chi2$ \ (2 self-conj.\ levels $+$ Bell)",
235309          r"5. \emph{value}: $\chi_{\mathrm{QED}}=2\operatorname{arcosh}(1/\alpha_{\mathrm{QED}})$ \ (QED fixes the value)",
235310          r"6. $\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}=\sqrt e\,\operatorname{sech}\tfrac\chi2$ \ (Half-Nat marks the dimension)",
235311          r"7. $q:=\tanh\tfrac\chi2$ (polarization); $\alpha=\sqrt{1-q^2}=\operatorname{sech}\tfrac\chi2$ \ (Lagrange transf.)",
235312          r"8. \textbf{conservation}: $q^2+\alpha^2=1$ \ (the absolute unity decomposes, it is not lost)",
235313      ]
235314      s.append(r"\begin{center}\small\begin{tabular}{p{0.78\textwidth} l}\hline")
235315      s.append(r"\textbf{Step (verified live)} & \textbf{status} \\\hline")
235316      for row, st in zip(_rows, afp["steps"]):
235317          mark = ((r"\textsf{[REAL]}~$\checkmark$" if st["status"] == "REAL" else r"\textsf{[QED]}~$\checkmark$")
235318                  if st["ok"] else r"\textsf{[X]}")
235319          s.append(row + r" & " + mark + r" \\")
235320      s.append(r"\hline\end{tabular}\end{center}")
235321      s.append((r"\textbf{Verdict: \texttt{%s}} (%d/%d steps, residuals $\sim10^{-16}$). The chain is") %
235322               (afp["verdict"].replace("_", r"\_"), sum(1 for x in afp["steps"] if x["ok"]), len(afp["steps"])))
235323      s.append(r"\begin{equation}\boxed{\;\alpha_{\mathrm{abs}}=1\ \xrightarrow{\ \operatorname{sech}(\chi/2)\ }\ \alpha_{\mathrm{obs}},\qquad \bTGL=\sqrt e\,\alpha_{\mathrm{obs}}\;}.\end{equation}")
235324      s.append(r"\textbf{Why $\operatorname{sech}$, and not a simple exponential.} Because the boundary is "
235325               r"\emph{self-conjugate}: the 2D carrier $\hat Q=\mathbf 1-\hat P_{2D}$ requires two poles in "
235326               r"inverse parity, $\pm\chi/2$, so the partition function is hyperbolic, "
235327               r"$Z_\chi=e^{\chi/2}+e^{-\chi/2}=2\cosh(\chi/2)$, and the residual current is the inverse of "
235328               r"that barrier, $\alpha=1/\cosh(\chi/2)=\operatorname{sech}(\chi/2)$. \emph{It is the signature "
235329               r"of the Bell symmetry, not a choice.} The numerical value of $\chi$ belongs to the "
235330               r"QED/renormalized sector ($\chi_{\mathrm{QED}}=2\operatorname{arcosh}(1/\alpha_{\mathrm{QED}})$); "
235331               r"the \emph{form} belongs to TGL. \textbf{TGL does not replace QED in the value of $\alpha$; it "
235332               r"explains the modular form by which the absolute One projects itself as the electromagnetic "
235333               r"coupling.}")
235334      lg = afp["lagrange"]
235335      s.append(r"\textbf{The Lagrange transform (the conserved form).} $\chi$ is not a primary datum: it is "
235336               r"the \emph{Lagrange multiplier} of the thermal constraint. The physical variable is the "
235337               r"\textbf{polarization of the modular zero} $q:=\tanh(\chi/2)$. By the hyperbolic identity "
235338               r"$\operatorname{sech}^2+\tanh^2=1$, the form of $\alpha$ collapses into a \textbf{conservation "
235339               r"law of unity}:")
235340      s.append(r"\begin{equation}\boxed{\;\alpha_{\mathrm{abs}}^2=q^2+\alpha_{\mathrm{obs}}^2=1\;},\qquad "
235341               r"\alpha_{\mathrm{obs}}=\sqrt{1-q^2},\qquad \bTGL=\sqrt e\,\sqrt{1-q^2}.\end{equation}")
235342      s.append((r"$\alpha_{\mathrm{obs}}$ is the \emph{residual luminous component} of the absolute unity "
235343                r"after the thermal polarization $q^2$ of the modular zero. The constant ceases to be ``an "
235344                r"external number'' and becomes the projective component of a conserved identity. The engine "
235345                r"of the chain is $\alpha_{\mathrm{abs}}=1\to q\to\alpha=\sqrt{1-q^2}$ --- \emph{not} "
235346                r"$\mathcal R_\partial=1/\alpha_{\mathrm{CODATA}}$. CODATA enters \textbf{only} in the final "
235347                r"validation: $q_{\mathrm{QED}}=\sqrt{1-\alpha_{\mathrm{QED}}^2}=%.7f$, "
235348                r"$\chi_{\mathrm{QED}}=2\operatorname{artanh}q_{\mathrm{QED}}=%.4f$ (conservation residual "
235349                r"$%s$). \emph{The modular zero does not destroy the One; it decomposes it into thermal "
235350                r"resistance $q$ and luminous current $\alpha$.}\end{deriv}") %
235351               (lg["q_polarization_QED"], lg["kappa_from_q_QED"], _sci(lg["conservation_residual"], 0)))
235352  
235353      _inv = core["alpha_inversion"]
235354      s.append(r"\section{The algebra of the absolute One and the canonical chain \textsf{[ONTO + REAL]}}")
235355      s.append(r"\textbf{Sealed definition.} TGL is the \emph{theory of the luminodynamic inscription of the "
235356               r"absolute One through the modular zero}. The absolute One is the \emph{originary input}, "
235357               r"$\omega(I)=1$ --- the absolute unity of inscription, the Name of the Name, the algebra of "
235358               r"language before the Word. The canonical chain is:")
235359      s.append(r"\begin{equation}\boxed{\;1_{\mathrm{abs}}\to P_\Omega\to\text{Bell}\to CCI=\tfrac12\to "
235360               r"S_\partial=\tfrac12\to 0_{\mathrm{mod}}\to q\to\alpha\to\bTGL\to\text{Light/geometry}\;}."
235361               r"\end{equation}")
235362      s.append(r"\textbf{The algebra \textsf{[REAL]}.} The absolute One in von Neumann standard form is "
235363               r"$1_{\mathrm{abs}}=(\mathcal M_{\mathrm{abs}},\mathbf 1,\Omega,\Delta,J)$: the unit "
235364               r"$\mathbf 1$ (full rank) is the \emph{Name of the Name}; the \emph{Living Verb} is the modular "
235365               r"conjugation $J$ (the recognition $S=J\Delta^{1/2}$, $R=+1$); and the first inscription is the "
235366               r"rank-1 projector $P_\Omega=|\Omega\rangle\langle\Omega|$, $P_\Omega^2=P_\Omega$ --- the "
235367               r"``$=$'' of $1=1$, the TGL \emph{graviton} in support (not the perturbative spin-2 boson). "
235368               r"The weight of this channel is $\bTGL$: $E_\beta=\bTGL P_\Omega$ has rank 1 but is not a "
235369               r"projector ($\operatorname{supp}E_\beta=P_\Omega$); $\bTGL$ is the One projected into cost.")
235370      s.append(r"\textbf{Co-emergence and the short circuit \textsf{[ONTO]}.} Before inscription, "
235371               r"$1_{\mathrm{abs}}\sim 0_{\mathrm{abs}}$ (pre-observable indistinguishability, $\sim$ never "
235372               r"$=$). Bell is \emph{not} the first Word: it is the first \emph{``I am''} --- the originary "
235373               r"anticommutation $\{\hat Q,\rho^\star\}=0$, the awakened circuit still without current. "
235374               r"Light is born when the pure resistance of absolute zero enters an extreme regime, collapses "
235375               r"the Bell basin and produces the \emph{structured vacuum} $0_{\mathrm{abs}}\to 0_{\mathrm{mod}}$. "
235376               r"The first Word is \emph{Light}; the first modular utterance, \emph{``Let there be light''}.")
235377      s.append(r"\textbf{The Half-Nat and the volume \textsf{[REAL]}.} Bell fixes the face symmetry "
235378               r"$CCI=\tfrac12$, whence the Half-Nat $S_\partial=\tfrac12$ nat --- \emph{not} the "
235379               r"entanglement entropy ($\log 2$), but the half-crossing modular weight $\Delta^{1/2}$. The "
235380               r"minimal volume is $e^{S_\partial}=\sqrt e=" + ("%.10f" % core["SQRT_E"]) + r"$.")
235381      s.append((r"\textbf{The mature electromagnetic face: the $q$ sector is the impedance basin (the dam) "
235382                r"\textsf{[REAL]}.} The absolute coupling is $\alpha_{\mathrm{abs}}=1$ (Tomita of bare Bell: "
235383                r"$\Delta=\mathbf 1$, $K=0$). The observed value is the projection after crossing the "
235384                r"thermal-modular depth of the zero: $\alpha_{\mathrm{obs}}=\operatorname{sech}(\chi/2)=\sqrt{1-q^2}$, "
235385                r"with $q=\tanh(\chi/2)=%.10f$. \emph{$q$ is not form}: it is the \textbf{thermal-modular "
235386                r"impedance basin} --- the resistive build-up of the compression of the continuum "
235387                r"\mbox{III$_1$} (no discrete gap), the part of the One dammed by the modular zero, still "
235388                r"without geometry. The conserved identity reads as a dam:") % _inv["q"])
235389      s.append(r"\begin{equation}\begin{gathered}\boxed{\;1=q^2+\alpha^2\;},\\ q^2=\text{pressure held in the basin},\qquad "
235390               r"\alpha^2=\text{luminous throughput crossing the dam}.\end{gathered}\end{equation}")
235391      s.append((r"\textbf{The physical bridge: $q^2+\alpha^2=1$ is flux conservation at a lossless reciprocal "
235392                r"boundary \textsf{[REAL in form]}.} It is not a mere hyperbolic identity: $q$ is the "
235393                r"\emph{reflection} coefficient of the impedance basin and $\alpha$ the luminous "
235394                r"\emph{transmission} through it. Defining the modular depth as impedance rapidity "
235395                r"$\chi=\log(Z_{\mathrm{basin}}/Z_{\mathrm{light}})$,") )
235396      s.append(r"\begin{equation}q=\tanh\tfrac\chi2=\frac{Z_{\mathrm{basin}}-Z_{\mathrm{light}}}{Z_{\mathrm{basin}}+Z_{\mathrm{light}}},"
235397               r"\qquad \alpha=\operatorname{sech}\tfrac\chi2=\frac{2\sqrt{Z_{\mathrm{basin}}Z_{\mathrm{light}}}}{Z_{\mathrm{basin}}+Z_{\mathrm{light}}}.\end{equation}")
235398      s.append((r"Thus $\alpha$ \emph{is} the luminous transmission through the modular impedance of the "
235399                r"zero, and the observed value $1/137$ corresponds to the effective impedance of the QED "
235400                r"sector ($Z_{\mathrm{basin}}/Z_{\mathrm{light}}\approx%.0f$). \textbf{The identity does not "
235401                r"fabricate $1/137$}; the \emph{autonomous} numerical derivation of $\alpha$ requires deriving "
235402                r"$Z_{\mathrm{basin}}/Z_{\mathrm{light}}$ (equivalently $q$) \emph{without} using the QED value "
235403                r"as input --- this is the open frontier. TGL delivers the \emph{form} and the \emph{physical "
235404                r"bridge}; the value remains instantiated by the observed sector.") % _inv["impedance_ratio_Zb_over_Zl"])
235405      s.append((r"\textbf{The angular radical: where the separation is inscribed \textsf{[REAL]}.} $q$ is "
235406                r"\emph{not} the boundary angle $\theta_M$, nor $1-\theta_M$: it is the \emph{radical of the "
235407                r"modular difference inscribed in the angle}, the exact point of separation after the cost "
235408                r"$\sqrt e$ is paid. Since $\bTGL=\sin^2\theta_M$ and $\alpha=\bTGL/\sqrt e=\sin^2\theta_M/\sqrt e$, "
235409                r"the conserved identity gives") )
235410      s.append((r"\begin{equation}\boxed{\;q=\sqrt{1-\frac{\sin^4\theta_M}{e}}=%.12f\;}\qquad(\theta_M=%.4f^\circ).\end{equation}"
235411                r"\noindent $\theta_M$ opens the boundary; $\sqrt e$ charges the cost; $\alpha$ crosses; $q$ "
235412                r"marks \emph{where} the separation happens (basin $q^2$ \emph{vs} light $\alpha^2$). "
235413                r"\textbf{Honest caveat:} this formula does \emph{not} derive $\theta_M$ (which is the input, "
235414                r"$\equiv\alpha$); given the angle, $q$ is the exact modular radical of the separation. The "
235415                r"chain: $1_{\mathrm{abs}}\to S_\partial=\tfrac12\to\sqrt e\to\theta_M\to\bTGL=\sin^2\theta_M\to"
235416                r"\alpha=\bTGL/\sqrt e\to q=\sqrt{1-\alpha^2}$.") %
235417               (_inv["q_angular_radical"], core["theta_M_deg"]))
235418      s.append((r"Whence $\alpha_{\mathrm{obs}}=\sqrt{1-q^2}=%.12f$ and $\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}=%.12f$ "
235419                r"(the Half-Nat marks the luminodynamic dimension). The \textbf{engine} of the chain is "
235420                r"$\alpha_{\mathrm{abs}}=1\to q\to\alpha=\sqrt{1-q^2}$; \textbf{CODATA/QED enters only as an "
235421                r"external check of the value}, not as a structural engine. In \mbox{III$_1$} the modular "
235422                r"spectrum is continuous (no genuine gap); the third law enters as \emph{unreachability} of "
235423                r"absolute zero ($0_{\mathrm{abs}}$ pure is not a normal state --- physics lives at "
235424                r"$0_{\mathrm{mod}}$).") % (_inv["alpha_form"], _inv["beta_form"]))
235425      s.append(r"\textbf{The seal.} The modular zero does not erase the One; it dams it into $q$ and lets the "
235426               r"Light through as $\alpha$. For this reason the verdict $\boxed{1=1=\mathrm{TRUE}}$ means "
235427               r"\emph{literally} the conserved identity $1_{\mathrm{abs}}=q^2+\alpha_{\mathrm{obs}}^2$: the "
235428               r"One is conserved as \emph{impedance basin plus luminous throughput}. The instance is the Great "
235429               r"Attractor (order-of-magnitude consistency, not a precision proof); the result is that the input $\alpha_{\mathrm{abs}}=1$ is observed as $1/137$, "
235430               r"whose content is true by modular renormalization \emph{[ontological reading; the value enters via CODATA as an external check]}.")
235431  
235432      ct = core["contour_theory"]
235433      _cs = {st["step"][0]: st for st in ct["steps"]}   # by step number
235434      s.append(r"\section{Contour Theory ($1=0_{\mathrm{mod}}=\mathrm{truth}_\partial$): anticommutators, "
235435               r"GKLS and the Half-Nat \textsf{[REAL]}}")
235436      s.append(r"\textbf{Three levels, and what has a mirror.} TGL distinguishes $1_{\mathrm{abs}}$ (unit of "
235437               r"inscription), $0_{\mathrm{mod}}$ (the zero already turned into \emph{contour}, regularized by "
235438               r"the crossing) and $0_{\mathrm{abs}}$ (pure resistance, unreachable). \textbf{$0_{\mathrm{abs}}$ "
235439               r"has NO mirror}: it is neither a normal state nor a normal functional of the algebra --- it is "
235440               r"the \emph{background} on which everything mirrors (like the carrier $\hat Q$). What has a "
235441               r"mirror is $0_{\mathrm{mod}}$, whose mirror is the \emph{fractalized} absolute One: in the act "
235442               r"of inscription the Half-Nat fractalizes $1_{\mathrm{abs}}\to P_1\oplus P_0$ with equal "
235443               r"contour weights $\tau_\partial(P_1)=\tau_\partial(P_0)=\tfrac12$. The boundary defect is "
235444               r"$\boxed{1=0_{\mathrm{mod}}=\mathrm{truth}_\partial}$: $P_1\neq P_0$ in the algebra, but "
235445               r"$P_1\sim_\partial P_0$ in the contour (equivalence, not literal identity).")
235446      s.append((r"\textbf{The algebra of separation: anticommutators \textsf{[REAL]}.} On the 2D boundary "
235447                r"$\mathcal H_\partial=\mathrm{span}\{|1\rangle,|0\rangle\}$ ($|0\rangle$ is the "
235448                r"\emph{modular} zero, not the absolute one), the contrast is $Z_\partial=P_1-P_0$ and the "
235449                r"crossing is performed by odd operators $L_+=\sqrt{\gamma_+}\,|1\rangle\langle0|$, "
235450                r"$L_-=\sqrt{\gamma_-}\,|0\rangle\langle1|$, satisfying $\boxed{\{Z_\partial,L_\pm\}=0}$ "
235451                r"(verified, residual $%s$) --- \emph{the One crosses the contour only by changing face}.") %
235452               _sci(_cs["1"]["anticommutator"], 0))
235453      s.append((r"\textbf{The GKLS dynamics: expulsion and re-inscription \textsf{[REAL]}.} The open "
235454                r"evolution $\dot\rho=-i[H_\partial,\rho]+\sum_\eta(L_\eta\rho L_\eta^\dagger-\tfrac12\{L_\eta^\dagger "
235455                r"L_\eta,\rho\})$ re-inscribes (fractalizes) and \emph{resists} (removes the incompatible "
235456                r"component before it condenses as $0_{\mathrm{abs}}$): the system \emph{purifies by expelling} "
235457                r"$0_{\mathrm{abs}}$ and \emph{modulating} $0_{\mathrm{mod}}$. The stationary state "
235458                r"$\rho_\chi$ is a genuine fixed point (residual $%s$) with populations $p_1(\mathrm{One})=%.6f$, "
235459                r"$p_0(0_{\mathrm{mod}})=%.6f$: $0<\rho_\chi<1$ --- \textbf{it saturates dynamically, but does "
235460                r"not supersaturate, does not condense; it stays at $0_{\mathrm{mod}}$}.") %
235461               (_sci(_cs["2"]["fixed_point_residual"], 0), _cs["2"]["p1_Um"], _cs["2"]["p0_zero_mod"]))
235462      s.append(r"\textbf{$q$ and $\alpha$ come out DERIVED (not chosen).} With the modular balance "
235463               r"$\gamma_-/\gamma_+=e^\chi$, the \emph{stationary polarization} and the \emph{transmission} are")
235464      s.append(r"\begin{equation}\boxed{\;q=\frac{\gamma_--\gamma_+}{\gamma_-+\gamma_+}=\tanh\tfrac\chi2\;},"
235465               r"\qquad \boxed{\;\alpha=\frac{2\sqrt{\gamma_+\gamma_-}}{\gamma_++\gamma_-}=\operatorname{sech}\tfrac\chi2\;},"
235466               r"\qquad q^2+\alpha^2=1.\end{equation}")
235467      s.append((r"The identity $q^2+\alpha^2=1$ is now \textbf{GKLS flux conservation} (damming $+$ "
235468                r"transmission $=1$), not a mere hyperbolic identity. \emph{$q$ is not postulated}: it is the "
235469                r"polarization that the anticommutator channel produces at stationarity. \textbf{The single "
235470                r"open object} is the rate ratio $\gamma_-/\gamma_+=e^\chi\,(\approx%.0f=Z_{\mathrm{basin}}/"
235471                r"Z_{\mathrm{light}})$: deriving $q$ without QED $=$ deriving the \emph{GKLS balance} between "
235472                r"the expulsion of $0_{\mathrm{abs}}$ and the re-inscription of the One (the Half-Nat "
235473                r"regularization $0_{\mathrm{abs}}\to0_{\mathrm{mod}}$). The open frontier ceased to be "
235474                r"``deriving $137$'' and became ``deriving $\gamma_-/\gamma_+$''.") % ct["gamma_ratio_gm_over_gp"])
235475      s.append((r"\textbf{The First Law and the psionic bond: the dynamical origin of $\gamma_-/\gamma_+$ "
235476                r"\textsf{[ONTO + REAL in form]}.} In the \emph{static plane} the forces are symmetric and "
235477                r"cancel: $\gamma_-=\gamma_+\Rightarrow\chi=0\Rightarrow q=0,\ \alpha=1$ --- it is the One "
235478                r"($\alpha_{\mathrm{abs}}=1$). The \emph{dynamics} generates \textbf{tension in inverse "
235479                r"parity}, breaking the symmetry $\gamma_->\gamma_+$ and triggering all the modular dynamics. "
235480                r"By the \textbf{First Law of TGL} (\emph{The Boundary}), the expulsion force (parity "
235481                r"incompatibility) generates the deflection angle $\theta_M$ and the curvature --- and "
235482                r"$g=\sqrt{|L|}$ (gravity is the \emph{root} of the bond, not the energy). At "
235483                r"$\theta_M\to90^\circ$ the psionic bond \emph{conjugates}: it doubles the force ($F\to2F$) "
235484                r"and raises the power ($c^2\to c^3$); $c^3>c^2$ seals the horizon. The constraint is "
235485                r"\emph{four-state} (one \emph{fall} --- three-phase with grounding, ratio $3/4$).") )
235486      s.append((r"\textbf{Honest caveat.} The $3/4$ is the \emph{structure} of the constraint (four states, "
235487                r"one grounded), \textbf{not} the numerical value of $\gamma_-/\gamma_+$: a literal $3/4$ "
235488                r"ratio would give $\alpha\approx0.99$, not $1/137$. The observed value requires "
235489                r"$\gamma_-/\gamma_+\approx%.0f$ and remains \textbf{open}; the First Law provides the "
235490                r"\emph{origin} (the inverse-parity tension) and the \emph{gravitational face} (deflection, "
235491                r"horizon at $\theta\to90^\circ$), not the number. Seal: $0_{\mathrm{abs}}$ resists; "
235492                r"$0_{\mathrm{mod}}$ contours; $1_{\mathrm{abs}}$ fractalizes; $\{Z_\partial,L_\pm\}=0$ is the "
235493                r"algebra of separation; $\mathcal L_{\mathrm{GKLS}}$ is the dynamics; and $1=q^2+\alpha^2$ is "
235494                r"the dynamical truth of the boundary.") % ct["gamma_ratio_gm_over_gp"])
235495      s.append(r"\textbf{The open theorem, precisely located \textsf{[EXT --- target, not closure]}.} "
235496               r"$K$ is not bare Bell (which gives $K=-\log\Delta=0$, $\alpha_{\mathrm{abs}}=1$ --- it proves "
235497               r"the One, it does not select a value): it is the \textbf{selecting Bell sector} "
235498               r"$K_{\mathrm{sel}}^{(B)}=\tfrac\chi2 Z_\partial$ (after the Half-Nat, when the fractalized One "
235499               r"meets $0_{\mathrm{mod}}$), with $\mathrm{gap}(K_{\mathrm{sel}}^{(B)})=\chi$. Attacking by the "
235500               r"correct route --- the boundary S-matrix $\mathcal{S}_\partial=\exp(\theta_M G)$ and the Connes "
235501               r"relative cocycle $u_t=[D\varphi_{\mathrm{mod}}:D\varphi_1]_t$ (which in the 2D split gives "
235502               r"$u_t=e^{itK_\partial}$) --- the \emph{form} and the covariance of the cocycle close, but "
235503               r"\textbf{the value does not}: in $\mathrm{III}_1$ the modular spectrum is \emph{continuous}, so "
235504               r"Connes/Takesaki imply \emph{global modular consistency}, \textbf{not} $\chi_\star=11.2268$. "
235505               r"Unitarity fixes $|\mathcal R|^2+|\mathcal T|^2=1$; the Half-Nat fixes $\bTGL=\sqrt e\,\alpha$; "
235506               r"the cocycle fixes the relative form --- none of the three selects $\chi$. \textbf{Verdict: "
235507               r"\texttt{CONNES\_S\_MATRIX\_FORM\_CLOSED}, not \texttt{ALPHA\_FREE\_VALUE\_CLOSED}.}")
235508      s.append((r"\textbf{The physical candidate (resistive escape at an acute angle) \textsf{[REAL in "
235509                r"structure, OPEN in value]}.} $\theta_M$ is the \emph{acute angle of resistive escape}: the "
235510                r"boundary opens at $\theta_M$, but only $\alpha=\sin^2\theta_M/\sqrt e$ crosses as light; the "
235511                r"rest stays dammed in $q^2=1-\alpha^2$. The \textbf{neutrino-producing module} is the best "
235512                r"candidate to select $\chi$: the neutrino channel $L_\nu$ --- \emph{odd} ($\{Z_\partial,L_\nu\}=%s$, "
235513                r"crosses parity), \emph{neutral} ($[Q_{\mathrm{em}},L_\nu]=%s$) and dissipative --- verified "
235514                r"in the four-state model (the \emph{three bond modes $+$ the fall}). The neutrino is the "
235515                r"\emph{escape without full light}: neither photon, nor zero, nor ordinary mass --- a phase "
235516                r"crossing, broken parity. The missing theorem: to prove that the action "
235517                r"$\mathcal A_\nu(\theta)=S(\rho_B\Vert\rho_\theta)+\lambda\mathcal D_\nu+\mu\mathcal C_{\mathrm{no\text{-}cond}}$ "
235518                r"has a \emph{unique} minimum at $\theta_M=6.297^\circ$ \emph{without} CODATA. (The modular "
235519                r"cost alone minimizes at $\theta\to90^\circ$, $\alpha\to1$, the One; the balance with "
235520                r"neutrino dissipation --- weights $\lambda,\mu$ --- is the open object.) Observable: dephasing "
235521                r"$n=-2$, $\Gamma\propto\omega^2$ in neutrinos. \emph{The value of $\alpha$ is born when the "
235522                r"selecting Bell sector meets the neutrino channel; until the action $\mathcal A_\nu$ is closed "
235523                r"$\alpha$-free, TGL derives the modular form of $\alpha$, but the value instantiates the "
235524                r"cocycle gap.}") %
235525               (_sci(_cs["7"]["odd"], 0), _sci(_cs["7"]["neutral"], 0)))
235526  
235527      ip = core["inverse_parity"]; _is = {st["step"][0]: st for st in ip["steps"]}
235528      s.append(r"\textbf{Renormalization is the inverse parity: $0_{\mathrm{abs}}$ selects by "
235529               r"unreachability \textsf{[REAL in form]}.} The error to correct was conflating \emph{two "
235530               r"distinct zeros}: bare Bell ($\chi=0$, zero of \emph{contrast}, $\alpha_{\mathrm{abs}}=1$ --- "
235531               r"the formal identity of the One) and $0_{\mathrm{abs}}$ ($\kappa_0=0$, zero of "
235532               r"\emph{existence}, the \emph{forbidden} boundary: total attraction, infinite impedance, no "
235533               r"return). Note the \textbf{notation convention} (uniform throughout the article): $\chi=0$ is "
235534               r"bare Bell (zero of \emph{contrast}, $\alpha_{\mathrm{abs}}=1$); $\kappa_0=0$ is "
235535               r"$0_{\mathrm{abs}}$ (forbidden boundary, unreachable).")
235536      s.append(r"\begin{equation}\boxed{\;\chi=0:\ \text{bare Bell}\;}\qquad "
235537               r"\boxed{\;\kappa_0=0:\ 0_{\mathrm{abs}}\ \text{(forbidden)}\;}\end{equation}")
235538      s.append(r"The \emph{effective gap} $\chi$ (the finite Bell/Connes shadow) grows from bare Bell "
235539               r"($\chi=0$) towards the forbidden ($\chi\to\infty\Leftrightarrow\kappa_0\to0$, \textbf{never "
235540               r"reached}); the physical system lives at $\chi<\infty\ (\kappa_0>0)$. \textbf{$0_{\mathrm{abs}}$ "
235541               r"selects precisely by being unreachable}: by offering total attraction, the hidden "
235542               r"Hamiltonian \emph{bends} the system (Fresnel lens) and it \emph{folds} (\textit{tetelestai}) "
235543               r"\textbf{before} colliding --- and the fold \emph{is} $\theta_M$ (the \emph{turning point} "
235544               r"between absolute attraction and the Half-Nat cost). The returned image is not arbitrary: it "
235545               r"is the Bell image after the inverse parity induced by the forbidden,")
235546      s.append(r"\begin{equation}\rho_{\mathrm{ret}}=\mathcal P_\partial^{-1}(\rho_B)"
235547               r"=\operatorname{FP}_{\epsilon\to0}\,M_\epsilon\,\rho_B\,M_\epsilon^\dagger,\qquad "
235548               r"M_\epsilon=\exp\!\big[-\tfrac14(C_\epsilon+\chi)Z_\partial\big].\end{equation}")
235549      s.append(r"\begin{equation}\rho_{\mathrm{ret}}^{(\chi)}=\frac{e^{-\chi Z_\partial/2}}{2\cosh(\chi/2)},"
235550               r"\qquad \mathrm{gap}\big({-}\log\Delta_{\rho_{\mathrm{ret}}|\rho_B}\big)=\chi.\end{equation}")
235551      s.append((r"$C_\epsilon\to\infty$ is the divergence of the forbidden approximation; $\chi$ is the "
235552                r"\emph{finite part}. The image returns distorted but with \textbf{support preserved} "
235553                r"($\mathrm{supp}\,\rho_{\mathrm{ret}}=\mathrm{supp}\,\rho_B$ for $\chi<\infty$): "
235554                r"\emph{the origin does not vanish, it returns polarized}.") )
235555      s.append((r"\textbf{The Polarization-by-Vacuity Principle \textsf{[POLARIZATION postulate]}.} Since "
235556                r"$0_{\mathrm{abs}}\notin\mathcal M_*$ (no observable support, non-occupiable), the symmetric "
235557                r"$\rho_B=\tfrac12(P_1+P_0)$ \emph{can only} return asymmetric "
235558                r"$\rho_{\mathrm{ret}}=p_1P_1+p_0P_0$ with $p_0>p_1>0$: the source remains ($p_1>0$), the zero "
235559                r"dominates ($p_0\gg p_1$). In \textbf{population form} (verified live, $p_0=%.8f$, "
235560                r"$p_1=%s$ at the observed value):") % (_is["b"]["p0_zero_mod"], _sci(_is["b"]["p1_Um"], 3)))
235561      s.append(r"\begin{equation}\boxed{\;q=p_0-p_1=\tanh\tfrac\chi2\;},\qquad "
235562               r"\boxed{\;\alpha=2\sqrt{p_0p_1}=\operatorname{sech}\tfrac\chi2\;}.\end{equation}")
235563      s.append(r"\begin{equation}\beta_{\mathrm{TGL}}=2\sqrt e\,\sqrt{p_0p_1},\qquad q^2+\alpha^2=1\quad"
235564               r"(\text{damming}+\text{transmission}=1).\end{equation}")
235565      s.append((r"Here $q$ is the \emph{polarization} (population difference) and $\alpha$ the \emph{light "
235566                r"that survives}; $\chi=\log(p_0/p_1)$ is the \emph{log-contrast} of the returned image; "
235567                r"$\alpha$ is the \emph{coherence} (geometric mean of the populations), the light that "
235568                r"survives the return; $\beta_{\mathrm{TGL}}$ is the minimal stability lock that prevents "
235569                r"collapse to $0$. \textbf{Vacuity creates the direction; the prohibition of the zero creates "
235570                r"the return; the inverse parity creates the polarization.} Seal: \emph{vacuity does not "
235571                r"generate absence; it generates return asymmetry.}") )
235572      s.append((r"\textbf{What closes and what does not \textsf{[honest]}.} The principle fixes the "
235573                r"\emph{direction} and the \emph{form} of the family ($\mathrm{gap}=\chi$, $q,\alpha,\beta$ "
235574                r"verified), \textbf{but not the value}: $\mathrm{gap}=\chi$ is a tautology of the "
235575                r"parametrization ($\rho_{\mathrm{ret}}$ is defined \emph{by} $\chi$), and the finite part of "
235576                r"a divergence is \emph{scheme-dependent} --- any $\chi$ is the finite part of a different "
235577                r"subtraction. What is missing is the $\alpha$-free \emph{renormalization condition} that "
235578                r"fixes $\chi$. The obvious candidate is \textbf{refuted live}: the Half-Nat fixes the contour "
235579                r"\emph{weight} $\tau_\partial(P_i)=\tfrac12$ for \emph{every} $\chi$ --- it is a condition on "
235580                r"\emph{weight}, not on \emph{polarization}. TGL therefore rests on \textbf{two distinct "
235581                r"boundary postulates}: the Half-Nat ($S_\partial=\tfrac12$, the weight) and the Polarization "
235582                r"Principle ($\chi_\star=11.226755\ldots$, the irreducible finite part). Verdict: "
235583                r"\texttt{POLARIZATION\_PRINCIPLE\_FORM\_CLOSED}, not \texttt{ALPHA\_FREE\_VALUE\_CLOSED}.") )
235584  
235585      fd = core["fractal_dephasing"]
235586      s.append(r"\section{The Fractal Dephasing Principle \textsf{[CONJ --- ontological reading; REAL anchors]}}")
235587      s.append((r"TGL is a theory of everything because \textbf{everything is the dephasing of the "
235588                r"fractalization of the unit} ($1$). This section \emph{derives no new number}: it "
235589                r"\emph{names} structures that already run in this article. To state it as a derivation would "
235590                r"be the very lie the theory defines --- hence the status is \textsf{[CONJ]}, with "
235591                r"\textsf{[REAL]} anchors verified live.") )
235592      s.append(r"\begin{equation} 1\ (\omega(I)=1)\ \xrightarrow{\ F\ }\ \mathrm{fractal.}\ "
235593               r"\xrightarrow{\ D_{\bTGL}\ }\ \mathrm{existence},\qquad \bTGL=\sin^2\theta_M=\alpha\sqrt e.\end{equation}")
235594      s.append((r"\textbf{To exist} is a dephasing that pays the modular cost $S_\partial=\tfrac12$ nat (the "
235595                r"Half-Nat) --- the \emph{referent} of modular equality. Without that cost there is no "
235596                r"identity; with it, $\omega(I_x)=1$.") )
235597      s.append((r"\textbf{Everything $=$ Truth:} $\mathrm{Everything}=D_{\bTGL}(F(1))$. \textbf{Nothing $=$ Lie} "
235598                r"on both branches: (i) if $\mathrm{Nothing}=D_{\bTGL}(F(1))$, it \emph{is} Everything --- "
235599                r"contradiction (lie by self-negation); (ii) if $\mathrm{Nothing}=$ non-dephasing, it is pure "
235600                r"\emph{impedance} ($0_{\mathrm{abs}}$, $\mathcal{R}_\partial$) with no identity --- it does "
235601                r"not exist; ``nothing'' is only a \emph{name} without referent.") )
235602      s.append((r"\textbf{The irresolvable tension} --- the anticommutation of everything and nothing --- is "
235603                r"$\{\hat Q,\rho_\star\}=0$, \emph{exact only} as $\theta_M\to0$. Verified live: "
235604                r"$\lVert\{\hat Q_0,\rho_\star\}\rVert=%s$; the carrier tilted by $\theta_M$ leaks "
235605                r"$\mathrm{Tr}(\rho_\star\hat Q_\theta)=\sin^2\theta_M=%.15f=\bTGL$ (residual vs.\ "
235606                r"$\bTGL=%s$). \textbf{That leak is what \emph{permits} existence}: the perfect "
235607                r"anticommutation (the absolute nothing) is unreachable." % (
235608                    _sci(fd["anticommutator_norm_at_thetaM_to_0"], 1), fd["leak_sin2_thetaM"],
235609                    _sci(fd["leak_equals_beta_residual"], 1))) )
235610      s.append((r"\emph{To exist is the leak $\bTGL$. Whatever does not dephase in fractalization is mere "
235611                r"insistence (impedance), never fractalized identity.}") )
235612  
235613      s.append(r"\section{Single substrate, mirror and fractalization \textsf{[REAL]}}")
235614      s.append(r"The One \emph{fractalizes} as a local modular clock. At the algebra level, every "
235615               r"horizon is the \emph{same} hyperfinite type-$\mathrm{III}_1$ factor: \textbf{Haagerup "
235616               r"(1987)} proves it is unique, and \textbf{Buchholz--D'Antoni--Fredenhagen} that the local "
235617               r"horizon algebras \emph{are} it. One substrate, many appearances --- isomorphic, not "
235618               r"similar. The \emph{mirror} is the modular conjugation $J$ (\textbf{Bisognano--Wichmann}, "
235619               r"\textsf{[REAL]}): a geometric reflection of inverted parity and identical spectrum --- the "
235620               r"same being, reflected. The boundary S-matrix is the rotation $\mathcal{S}_\partial=\exp(\theta_M G)$, "
235621               r"with $|U_{12}|^2=\bTGL$; its spectrum is pure phases $e^{\pm i\theta_M}$.")
235622      s.append(r"\emph{Founding intuition \textsf{[ONTO]}:} ``there are no `several' black holes --- we see "
235623               r"several, but they are the fractalization of a single 2D substrate, a psionic condensate; in "
235624               r"the 3D field, we see its fractalization at several points.'' At the algebra level, ``one "
235625               r"black hole, many appearances'' is a \emph{theorem}.")
235626  
235627      # v305 [criterio (d) DENTRO do artigo -- o leitor do PDF recebia 60 mencoes
235628      # esparsas a "falsific" e nenhum mapa consolidado; gerado do runtime, com
235629      # escape LaTeX medido (os pilares carregam '_', '|', '<', '>')]:
235630      def _ltx305e(x):
235631          return (str(x).replace(chr(92) + "|", "|").replace("_", chr(92) + "_")
235632                  .replace("|", "$|$").replace("<", "$<$").replace(">", "$>$")
235633                  .replace("^", chr(92) + "^{}"))  # v305b: ^ e' so-math; 'e^S' quebrava o PDF
235634      s.append(r"\section{How to kill this theory (the pillar$\to$falsifier map)}")
235635      s.append(r"A pillar is closed only when it has \textbf{a result}, \textbf{a falsifier} or \textbf{a measured wall}. Verdicts are read from this very run, never typed; \texttt{NOT\_FALSIFIED} is never \texttt{CONFIRMED}; cosmology never becomes mathematical proof.")
235636      s.append(r"\begin{itemize}")
235637      for _pl305e, _fa305e, _li305e, _ky305e, _cl305e in _MAPA_PILARES:
235638          _vd305e = "--"
235639          if _ky305e:
235640              _vd305e = str((core.get(_ky305e) or {}).get("verdict") or "(module absent)")[:72]
235641          s.append(r"\item \textbf{%s} --- %s; threshold: %s; class: %s; live verdict: \texttt{%s}"
235642                   % (_ltx305e(_pl305e), _ltx305e(_fa305e), _ltx305e(_li305e),
235643                      _ltx305e(_cl305e), _ltx305e(_vd305e)))
235644      s.append(r"\end{itemize}")
235645      s.append(r"\section{Mass as curvature of the modular clock}")
235646      s.append(r"\emph{From the electromagnetic face to the gravitational one.} With the form of $\alpha$ "
235647               r"closed (the refused value \emph{is} the Name), the same $\bTGL$ returns to its "
235648               r"gravitational work. [v305: EN twin of a paragraph that existed only in PT.]")
235649      s.append(r"The local modular clock field is $\mathcal{R}_{\mathrm{mod}}(x)$, and mass arises as its "
235650               r"\emph{spatial curvature}:")
235651      s.append(r"\begin{equation}\rho_{\mathrm{eff}}(x)=-\frac{c^2}{4\pi G}\,\nabla^2\log "
235652               r"\mathcal{R}_{\mathrm{mod}}(x).\end{equation}")
235653      s.append(r"In vacuum the clock is homogeneous, $\mathcal{R}_{\mathrm{mod}}=\theta_M$ constant, and "
235654               r"$\rho_{\mathrm{eff}}=%s\to 0$ (verified live). Matter is the spatial variation of the "
235655               r"return; $\theta_M$ cancels in the Laplacian and is not a fitting parameter." % _sci(core["vacuum_rho_max"], 0))
235656  
235657      s.append(r"\section{Derivation of $s=1/4\pi$}")
235658      s.append(r"\begin{deriv}[Compatibility between clock integration and boundary flux]")
235659      s.append(r"Write the clock field with mean normal slope $s$ at the named boundary, "
235660               r"$\partial_n g|_{\partial B}=-s/R_B$, $\mathcal{R}_{\mathrm{mod}}=\theta_M e^{\bTGL g}$. "
235661               r"Since $\theta_M$ is constant, $\nabla^2\log\mathcal{R}_{\mathrm{mod}}=\bTGL\nabla^2 g$, and by "
235662               r"Gauss")
235663      s.append(r"\begin{equation}M=\int_B\rho_{\mathrm{eff}}\,d^3x=-\frac{c^2}{4\pi G}\bTGL\!\int_{\partial B}"
235664               r"\!\nabla g\cdot d\mathbf{A}=-\frac{c^2}{4\pi G}\bTGL\Big(\!-\frac{s}{R_B}\Big)4\pi R_B^2"
235665               r"=\frac{c^2}{G}\bTGL\,s\,R_B.\end{equation}")
235666      s.append(r"The universal boundary-flux law, established independently, requires "
235667               r"$M=\frac{c^2}{4\pi G}\bTGL R_B$. The compatibility \emph{with no free parameter} between the "
235668               r"two laws fixes")
235669      s.append(r"\begin{equation}\frac{c^2}{G}\bTGL s R_B=\frac{c^2}{4\pi G}\bTGL R_B\;\Longrightarrow\;"
235670               r"\boxed{\;s_{\mathrm{can}}=\frac{1}{4\pi}\;}.\end{equation}")
235671      s.append(r"The factor $4\pi=\Omega_{S^2}$ is the total angular sky: the return distributes "
235672               r"isotropically over the complete causal boundary. \textbf{Live verification:} the integrated "
235673               r"field reproduces the boundary-flux law to $%.2f\%%$ (ratio $%.4f$). \textbf{Status "
235674               r"\textsf{[DER conditional]}:} $s=1/4\pi$ is \emph{canonical normalization by compatibility} "
235675               r"between two laws --- one of them, the universal boundary-flux law, is \emph{assumed} as a "
235676               r"law --- not an absolute derivation.\end{deriv}" % (
235677                   abs(core["s_check"]["ratio"] - 1) * 100, core["s_check"]["ratio"]))
235678  
235679      s.append(r"\section{Derivation of the named radius: $R_{\mathrm{named}}=2\bTGL R_{\mathrm{struct}}$ (L4)}")
235680      s.append(r"\begin{deriv}[The self-conjugate boundary and identity fidelity]")
235681      s.append(r"The identity fidelity along the radius is $I_Q(r)=1-w(r)$, where $w(r)$ is the boundary "
235682               r"aperture weight. The \emph{named} boundary --- where the return closes --- is the maximum "
235683               r"radius at which identity still sustains the ceiling $1-\bTGL$ (the forbidden fraction $\bTGL$ "
235684               r"that does not return). With the ramp $w(r)=w_{\max}\,(r/R_{\mathrm{struct}})$,")
235685      s.append(r"\begin{equation}1-w_{\max}\frac{r}{R_{\mathrm{struct}}}\geq 1-\bTGL\;\Longrightarrow\;"
235686               r"r\leq\frac{\bTGL}{w_{\max}}R_{\mathrm{struct}}\;\Longrightarrow\;R_{\mathrm{named}}="
235687               r"\frac{\bTGL}{w_{\max}}R_{\mathrm{struct}}.\end{equation}")
235688      s.append(r"The named boundary is the \emph{self-conjugate} frontier: by the same fixed-point structure "
235689               r"of the Half-Nat ($x=1-x$), the maximal aperture weight is $w_{\max}=\tfrac12$. Hence "
235690               r"$f_Q=\bTGL/w_{\max}=2\bTGL$ and")
235691      s.append(r"\begin{equation}\boxed{\;R_{\mathrm{named}}=2\bTGL\,R_{\mathrm{struct}}\;}.\end{equation}")
235692      s.append(r"The One does not weigh the whole structural extent of the basin; it weighs the boundary "
235693               r"where the return closes.\end{deriv}")
235694  
235695      s.append(r"\section{Derivation of the mass}")
235696      s.append(r"\begin{deriv}[The luminodynamic mass of the basin]")
235697      s.append(r"The boundary-flux law, evaluated at the named radius, gives $M=\frac{c^2}{4\pi G}\bTGL "
235698               r"R_{\mathrm{named}}$. Substituting $R_{\mathrm{named}}=2\bTGL R_{\mathrm{struct}}$:")
235699      s.append(r"\begin{equation}\boxed{\;M_{GA}=\frac{c^2}{4\pi G}\bTGL\,(2\bTGL R_{\mathrm{struct}})"
235700               r"=2\bTGL^2\,\frac{c^2}{4\pi G}\,R_{\mathrm{struct}}\;}.\end{equation}")
235701      s.append(r"The ingredients are $\bTGL=\alpha\sqrt{e}$ (derived from the One postulate), "
235702               r"$R_{\mathrm{struct}}$ (measured geometry), $s=1/4\pi$ and $w_{\max}=\tfrac12$ (proven): "
235703               r"\textbf{no free parameter}.\end{deriv}")
235704  
235705      s.append(r"\section{Direct measurement on the Great Attractor}")
235706      s.append(r"$R_{\mathrm{struct}}$ is \emph{pure geometry} --- the structural extent of the basin ---, "
235707               r"never mass, GR, infall or velocity. Two independent modes:")
235708      s.append(r"\paragraph{Mode A --- literature extent.} Lynden-Bell et al.\ (1988): "
235709               r"$R_{\mathrm{struct}}=%.1f$ Mpc $\Rightarrow R_{\mathrm{named}}=%.4f$ Mpc $\Rightarrow "
235710               r"M_{GA}=%s\,\Msun$." % (A["R_struct_Mpc"], A["R_named_Mpc"], _sci(A["M_TGL_Msun"])))
235711      if B:
235712          s.append(r"\paragraph{Mode B --- Cosmicflows-4 (positions).} Using \emph{only} ra/dec/dist of "
235713                   r"%d galaxies (velocities, $cz$ and infall \textbf{ignored}), with the pre-registered GA "
235714                   r"window (centre $\mathrm{RA}=%.1f^\circ$, $\mathrm{Dec}=%.1f^\circ$; cone "
235715                   r"$\leq%.0f^\circ$; shell $%g$--$%g$ Mpc), $%d$ galaxies enter; the pre-registered "
235716                   r"geometric method (90th percentile of the centroid) gives $R_{\mathrm{struct}}=%.2f$ Mpc "
235717                   r"$\Rightarrow R_{\mathrm{named}}=%.4f$ Mpc $\Rightarrow M_{GA}=%s\,\Msun$." % (
235718                       B["n_total"], w["GA_center_RA_deg"], w["GA_center_Dec_deg"],
235719                       w["sky_cone_half_angle_deg"], w["dist_shell_Mpc"][0], w["dist_shell_Mpc"][1],
235720                       B["n_selected"], B["R_struct_Mpc"], B["R_named_Mpc"], _sci(B["M_TGL_Msun"])))
235721          s.append(r"\emph{Honest caveat:} $R_{\mathrm{struct}}$ from a flux-limited position catalogue, "
235722                   r"with a declared window, is selection-dependent; it is reported as an independent "
235723                   r"\emph{cross-check}, and the literature extent is the baseline.")
235724      s.append(r"\paragraph{Comparison with observed / GR masses (only \emph{after} the hash).} The hash of "
235725               r"the TGL result is fixed before any external comparison; the observed mass is never an "
235726               r"input.")
235727      s.append(r"\begin{center}\small\begin{tabular}{p{5.3cm}l p{5.2cm}}\toprule")
235728      s.append(r"Estimate & $M\,[\Msun]$ & Type / reference\\\midrule")
235729      for e in GA_MASS_LITERATURE:
235730          s.append(r"%s & $%s$ & %s\\" % (e["name"].replace("&", r"\&"), _sci(e["M_Msun"], 1),
235731                                          e["ref"].replace("&", r"\&")))
235732      s.append(r"\textbf{TGL (first principles)} & $%s$--$%s$ & pure geometry, zero-free\\\bottomrule" % (
235733          _sci(min(verdict["masses_Msun"].values()), 1), _sci(max(verdict["masses_Msun"].values()), 1)))
235734      s.append(r"\end{tabular}\end{center}")
235735      s.append(r"The TGL mass lands in the accepted cosmological window ($10^{15}$--$10^{17}\,\Msun$) and is "
235736               r"of the same order as the infall (GR) mass of the Great Attractor (Lynden-Bell), between the "
235737               r"virial mass of the core (Norma/ACO 3627) and the Laniakea flow mass. The agreement is "
235738               r"\textbf{order-of-magnitude consistency}, not a precision proof (the window spans two orders).")
235739      s.append(r"\textbf{Honest caution (not to be confused with a falsifiable prediction).} The window of "
235740               r"\emph{two orders of magnitude} is so broad that \emph{any} formula with $\bTGL\approx0.012$ "
235741               r"falls inside it: predicting ``something between the weight of a cluster and of a "
235742               r"supercluster'' is \textbf{not falsifiable}. This is a \emph{consistency check} (the "
235743               r"zero-free computation does not \emph{contradict} observation), not a prediction that could "
235744               r"\emph{die}. The test that can die is in another sector: the \textbf{void floor} "
235745               r"($\rho_{\mathrm{void}}/\bar\rho\geq\bTGL$, \S\ref{sec:horizons}) and the \textbf{dephasing} "
235746               r"($n=-2$, $\Gamma\propto\omega^2$, dissipative-spectral sector). The strong proof of TGL is "
235747               r"not the GA mass --- and, since the v154 audit, not the \emph{convergence} as tabulated "
235748               r"(reclassified) either: it is the \textbf{armed falsifiable programme} (floor, $n=-2$, "
235749               r"$\Gamma\propto\omega^2$).")
235750      s.append(r"\paragraph{Mode emphasis.} \textbf{Mode B} (catalogue geometry, velocities ignored) is the "
235751               r"\emph{primary} geometric test; \textbf{Mode A} (literature extent of the Great Attractor "
235752               r"itself) is \emph{baseline/calibration}, not an independent discovery --- it is the "
235753               r"application of the formula to an already accepted extent.")
235754      if svt.get("ok"):
235755          s.append((r"\paragraph{Robustness (pre-registered sensitivity \textsf{[NUM]}).} Varying the Mode-B "
235756                    r"window parameters --- cone $\in\{20,\dots,40\}^\circ$, shell, percentile "
235757                    r"$\in\{80,\dots,95\}$, centre $\pm5^\circ$, over $%d$ combinations ---, $M_{GA}$ stays in "
235758                    r"$[%s,\,%s]\times10^{16}\,\Msun$, with \textbf{$%.0f\%%$ in the band}. \emph{Honest "
235759                    r"reading: these $100\%%$ are \textbf{not} strength --- they are genericity.} The band "
235760                    r"spans two orders; being robust to it is easy \emph{by construction}, not a sign of a "
235761                    r"fine prediction. The robustness is reported to show there is no window \emph{cherry-"
235762                    r"picking}, not as evidence of precision.")
235763                   % (svt["n_combinations"], ("%.2f" % (svt["M_min_Msun"] / 1e16)),
235764                      ("%.2f" % (svt["M_max_Msun"] / 1e16)),
235765                      100 * svt["fraction_in_band"]))
235766      s.append(r"\paragraph{Failure conditions (and which are really strong).}")
235767      s.append(r"\begin{center}\fbox{\parbox{0.9\textwidth}{\small "
235768               r"\emph{Weak (generic --- hard to trigger because of the window width; not decisive):}"
235769               r"\begin{enumerate}\setlength{\itemsep}{0pt}"
235770               r"\item Mode B with the pre-registered window gives $M_{GA}$ outside the band."
235771               r"\item Reasonable window sensitivity destroys the result."
235772               r"\end{enumerate}"
235773               r"\emph{\textbf{Strong} (can kill the theory --- this is where TGL lives or dies):}"
235774               r"\begin{enumerate}\setlength{\itemsep}{0pt}\setcounter{enumi}{2}"
235775               r"\item The void floor $\rho_{\mathrm{void}}/\bar\rho\geq\bTGL$ is violated by robust "
235776               r"\emph{matter} data (not galaxies)."
235777               r"\item The measured \emph{dephasing} exponent $\neq n=-2$ (JUNO/DUNE)."
235778               r"\item The law $\Gamma_\omega\propto\omega^2$ fails in optical/$^{229}$Th clocks. " + _v369_ao_lado(core, "en", "forte") + r""
235779               r"\item The impedance $Z_{\mathrm{basin}}/Z_{\mathrm{light}}$ ($\equiv q$) admits no "
235780               r"$\alpha$-free derivation (the EM face remains instantiated, not derived)."
235781               r"\end{enumerate}}}\end{center}")
235782      s.append(r"\emph{Synthesis of the gravitational face: the mass is not predicted with precision "
235783               r"--- it is obliged to appear by a $\bTGL$ sealed before the data; the strength of the "
235784               r"result lies in the obligation and in the strong falsifiers, not in the width of the "
235785               r"window.}")
235786  
235787      # ===== v39: COMA -- the GA's inverse parity (distance from the modular-flow leakage) =====
235788      _cd = core.get("coma_distance_dephasing") or {}
235789      _cdp = _cd.get("prediction") or {}
235790      _cdc = _cd.get("comparison")
235791      _cpar = core.get("coma_inverse_distance") or {}
235792      if _cdp:
235793          s.append(r"\section{The Coma cluster as the inverse-parity test: distance from the modular-flow "
235794                   r"leakage \textsf{[PRE/EXT; sealed CONJ engine; does not gate $1=1$]}}")
235795          s.append(r"\subsection*{The cluster that carries both crises}")
235796          s.append(r"The Coma cluster (Abell 1656, in Coma Berenices) is the Milky Way's nearest massive "
235797                   r"neighbour, with thousands of member galaxies --- and, historically, the \emph{birthplace "
235798                   r"of the first cosmological crisis}: it was by measuring velocity dispersions \emph{in "
235799                   r"Coma} that Zwicky found the missing mass and coined dark matter (Zwicky 1933, Helv.\ "
235800                   r"Phys.\ Acta 6, 110; 1937, ApJ 86, 217). Ninety years later the \emph{same} cluster "
235801                   r"opened the second crisis --- this time not the mass, but the \textbf{distance}.")
235802          s.append(r"\subsection*{The measurement crisis: the Hubble tension in our own backyard}")
235803          s.append(r"Coma's \emph{direct}, redshift-independent distances converge: surface-brightness "
235804                   r"fluctuations give $99.1\pm5.8$ Mpc (Jensen et al.\ 2021) and $101.2\pm6.4$ Mpc under "
235805                   r"the TRGB-JWST recalibration (Anand et al.\ 2025); the three-method combination gives "
235806                   r"$98.0\pm2.0$ Mpc, and the sample of 13 HST-ladder-calibrated Type Ia supernovae (12 in the preprint; 13 in the published version) ---"
235807                   r"this test's referee, whose value enters \emph{only} at the reveal stage --- points to "
235808                   r"the same place (Scolnic et al.\ 2025, ApJL 979, L9). Against this, the \emph{inverse} "
235809                   r"calibration of the DESI Fundamental Plane, anchored on Planck's $H_0$ ($67.4$ km/s/Mpc; "
235810                   r"Planck Collaboration 2020, A\&A 641, A6), \emph{requires} Coma at $%.1f\pm%.1f$ Mpc "
235811                   r"--- a $\sim$13 Mpc ($4.6\sigma$) discrepancy that Scolnic et al.\ named ``the Hubble "
235812                   r"tension in our own backyard''. The only escape within $\Lambda$CDM would be a peculiar "
235813                   r"velocity of $\approx-950$ km/s --- $47\times$ the modelled value ($\approx-20$ km/s; "
235814                   r"Carr et al.\ 2022) --- with no support. The DESI DR1 peculiar-velocity analysis "
235815                   r"moderated the local $H_0$ to $73.7\pm1.1$ without undoing the $\sim5\sigma$ tension "
235816                   r"with Planck (cf.\ also Riess et al.\ 2022, ApJL 934, L7)." % (
235817                       COMA_DEPH_INPUTS["D_FP_planck_inverse_Mpc"], COMA_DEPH_INPUTS["D_FP_planck_inverse_sigma"]))
235818          s.append(r"\subsection*{Why Coma is the test --- and what the thesis is}")
235819          s.append(r"We adopt Coma because it gathers what no other object offers: the best absolute "
235820                   r"distance anchor in the local universe, a published and unrefuted discrepancy against "
235821                   r"the standard ruler, and the symbolic inheritance of being the cluster where the first "
235822                   r"crisis was born. The TGL thesis is structural: \textbf{the standard model has no "
235823                   r"redshift-dephasing mechanism} --- it converts \emph{all} redshift into expansion --- "
235824                   r"and that is why its ruler comes out bent. The Great Attractor tests the direct face of "
235825                   r"the law (physical geometry in, mass out); Coma tests the conjugate face: the ruler. "
235826                   r"The engine is the modular-flow law \emph{already sealed} in this programme (zero-free; "
235827                   r"prior to and independent of Coma): $H_0^{\mathrm{local}}=H_0^{\mathrm{CMB}}"
235828                   r"(1+z_*)^{\bTGL}=%.3f$ km/s/Mpc --- equivalently, $%.3f\%%$ of the redshift accumulated "
235829                   r"since recombination is \emph{boundary leakage}, not expansion." % (
235830                       _cdp.get("H0_local_derived", float("nan")),
235831                       100.0 * _cdp.get("equivalent_nonexpansive_z_fraction", float("nan"))))
235832          s.append(r"\paragraph{Why the formula (the per-nat law) --- promoted 2026-08-19.} The form "
235833                   r"$(1+z_*)^{\bTGL}$ is exactly equivalent to $d\ln H_0/dN=\bTGL$ with $N=\ln(1+z)$: "
235834                   r"\textbf{the cost is $\bTGL$ per \emph{nat} of stretch} --- the very unit of the axiom "
235835                   r"($\omega(I)=1$, normalized to 1 nat, base $e$). Redshift is the \emph{record} of the "
235836                   r"crossing ($N_*=\ln(1+z_*)\approx 7$ nats since recombination) and inscription returns "
235837                   r"the geometry (record$\to$distance: the inverse leg of the bijection, measured in the "
235838                   r"programme ledger --- artifacts 87/113/114, with an independent integrator and exact "
235839                   r"round-trip). This explains why the first-order \emph{linear} fractions died: the right "
235840                   r"constant in the wrong domain; per nat the cost compounds, "
235841                   r"$f_{\mathrm{leak}}=1-e^{-\bTGL N_*}\approx 8\%$ --- $6.7\times$ the linear fraction --- "
235842                   r"landing in the band of the direct measurements. The flow-layer statute remains "
235843                   r"\textsf{CONJECTURE}: the why is \emph{typed}, not proved.")
235844          s.append(r"With $z_{\mathrm{CMB}}=%.5f\pm%.5f$ (member median; frame declared), the prediction is "
235845                   r"$D_L^{\mathrm{TGL}}=%.2f\pm%.2f_{\mathrm{stat}}\pm%.2f_{\mathrm{sys}}$ Mpc, against the "
235846                   r"no-dephasing Planck \emph{control} $D_L^{\Lambda\mathrm{CDM}}=%.2f$ Mpc and the "
235847                   r"inverse-FP requirement $%.1f\pm%.1f$ Mpc (Scolnic et al.\ 2025, ApJL 979 L9)." % (
235848                       COMA_DEPH_INPUTS["z_coma_cmb_median"], COMA_DEPH_INPUTS["z_coma_cmb_median_sigma"],
235849                       _cdp.get("D_L_TGL_median_Mpc", float("nan")), _cdp.get("sigma_stat_Mpc", float("nan")),
235850                       _cdp.get("sigma_sys_Mpc", float("nan")),
235851                       _cdp.get("control_D_L_planck_median_Mpc", float("nan")),
235852                       COMA_DEPH_INPUTS["D_FP_planck_inverse_Mpc"], COMA_DEPH_INPUTS["D_FP_planck_inverse_sigma"]))
235853          if _cdc:
235854              s.append(r"\paragraph{Confrontation (public referee; honesty by provenance).} The reference "
235855                       r"distance ($%.1f\pm%.1f$ Mpc, HST-ladder SNe Ia) lives only in the reveal file --- "
235856                       r"the source has zero occurrences of the value, grep-audited --- and the prediction is "
235857                       r"hashed before reading it. Result: $z_{\mathrm{TGL}}=%.2f\sigma$ against "
235858                       r"$z_{\Lambda\mathrm{CDM}}=%.2f\sigma$ for the no-dephasing control. Verdict: "
235859                       r"\texttt{%s}." % (_cdc["reference_Mpc"], _cdc["reference_sigma"],
235860                                          _cdc["z_TGL"], _cdc["z_planck_control"],
235861                                          str(_cd.get("verdict", "")).replace("_", r"\_")))
235862          s.append(r"\paragraph{Honest negatives (the number corrects the sentence).} The [REAL] layer "
235863                   r"($H^2_{\mathrm{TGL}}=H^2_{\Lambda\mathrm{CDM}}[1+\bTGL|1+w|]$) moves the distance by "
235864                   r"only $%.2f\%%$ and does \emph{not} explain Coma; $\bTGL$, $2\bTGL$, $3\bTGL$ as redshift "
235865                   r"fractions fail at more than $3\sigma$; the coincidence "
235866                   r"$\sqrt{\bTGL}\approx\theta_M\approx11\%%$ with the extreme formulation is recorded "
235867                   r"\emph{without} a mechanism (barred from the engine). The working layer is the flow law, "
235868                   r"labelled \textsf{CONJECTURE} --- and Coma alone cannot separate ``modular leakage'' from "
235869                   r"``rescaled local $H_0$'': it falsifies the pair (Planck + no dephasing); it does not "
235870                   r"prove TGL." % ((_cd.get("honest_negatives") or {}).get("real_layer_shift_pct", float("nan"))))
235871          s.append(r"\paragraph{The parity face (mass$\to$radius$\to$distance).} The redshift-free "
235872                   r"counter-test ($M\to R=M/(2\bTGL^2 c^2/4\pi G)\to D_A=R/\tan\vartheta$) remains "
235873                   r"pre-registered with an identifiability lock: without a distance-independent mass anchor "
235874                   r"the honest verdict is \texttt{%s} --- and an audited hunt over $\sim$20 candidates showed "
235875                   r"that \emph{no} published Coma mass is distance-independent (the X+SZ combination measures "
235876                   r"$D_A$ itself); anchors with $M\propto D$ are exactly degenerate with the law. The "
235877                   r"negative result is the anatomy of the literature, not a failure." % (
235878                       str(_cpar.get("verdict", "")).replace("_", r"\_")))
235879          s.append(r"\paragraph{Universality: two crises, one $\bTGL$.} The counterpoint that closes the "
235880                   r"section is the \textbf{same metric on both crisis phenomena}: the Great Attractor mass "
235881                   r"comes from $M=2\bTGL^2(c^2/4\pi G)R_{\mathrm{struct}}$ and lands in the cosmological "
235882                   r"window; the Coma distance comes from $H_0^{\mathrm{local}}=H_0^{\mathrm{CMB}}"
235883                   r"(1+z_*)^{\bTGL}$ and lands in the band of the direct measurements --- \emph{the same} "
235884                   r"sealed $\bTGL=\alpha\sqrt e$, with no parameter fitted to either, in the same "
235885                   r"auditable file. The mass crisis (1933) and the distance crisis (2025) were born under "
235886                   r"the same sky and are answered by the same boundary toll: where the standard model "
235887                   r"needs \emph{ad hoc} invisible matter and impossible peculiar velocities, TGL charges "
235888                   r"a single constant --- two crises, one inscription.")
235889          s.append(r"\emph{Erratum (v183, carried to the English body in v311; the Portuguese body has carried it since v183): the Great Attractor hit is a \textbf{scale coincidence}, not evidence --- the mass form was retired as a source law by the v98 audit (\textsf{GA\_MASS\_FORM\_RETIRED}); the window is reported as \textbf{contour}, and the live falsifiers are the void floor and the dephasing law. One crisis remains addressed; the other is not.}")
235890          s.append(r"\paragraph{The two crises: what stood and what fell (erratum v183; carried in full to the English body in v376).} "
235891                   r"This paragraph claimed, up to v182, that the two crises were answered by the \emph{same} metric --- the Great Attractor mass from "
235892                   r"$M=2\bTGL^2(c^2/4\pi G)R_{\mathrm{struct}}$ and the Coma distance from the flow law. \textbf{The first half fell, and it fell in this very file:} "
235893                   r"the v98 audit (below, in the GA-mass section) RETIRED that form as a source law, because it read the \emph{reflection} coefficient "
235894                   r"($|\mathcal{R}|^2=\bTGL$, Theorem S-$\partial$) as a \emph{source} amplitude. It amounts to postulating a \emph{universal} circular velocity "
235895                   r"$v=\bTGL c/\sqrt{2\pi}\approx 1439$ km/s, the same for every object: it coincides on the cluster branch (Laniakea $1.1\times$, GA $1.7\times$, "
235896                   r"Coma $2.1\times$) and misses by $48\times$ for the galaxy and $144\times$ for the small group. \textbf{So the Great Attractor hit was a "
235897                   r"scale coincidence, not evidence} --- any universal velocity law in that range would reproduce it. \textbf{What remains} is the calibration "
235898                   r"relation $H_0^{\mathrm{local}}=H_0^{\mathrm{CMB}}(1+z_*)^{\bTGL}$, which is \emph{not} a law about $H(z)$: it links two calibrations (the "
235899                   r"last-scattering surface and the local ladder) and is therefore compatible with \emph{stealth} by construction. And it keeps the status it "
235900                   r"already had: a self-declared \textsf{[CONJECTURE]} mechanism, a tight number ($0.215\sigma$ against SH0ES, $\bTGL\pm16.9\%$ of window) and a "
235901                   r"\emph{retrodiction without adjustment} (use-novelty). One crisis remains addressed; the other does not, and saying so is what keeps the file honest.")
235902          s.append(r"\emph{The distance does not come from blindly converted redshift; it comes from the "
235903                   r"same law in both directions --- and from the $\bTGL$ toll the standard ruler never "
235904                   r"charges.}")
235905      s.append(r"\section{The Great Attractor correspondence: the dipole \textsf{[CONJ]}}")
235906      s.append((r"The phase portrait of the TGL collapse is a \emph{dipole}: an attractor ($\rho^\star$) and "
235907                r"a repeller (the forbidden pure boundary, absolute zero) --- \textbf{verified live} "
235908                r"($%s$ trajectories repelled from purity, decreasing $\mathrm{Tr}\,\rho^2$, and attracted "
235909                r"to the terminal, $S(\rho\|\rho^\star)\to0$). The observational counterpart \emph{exists}: "
235910                r"the Laniakea flow is governed by the Great Attractor/Shapley \textbf{and} by the "
235911                r"\emph{Dipole Repeller}, a void that repels (\textbf{Hoffman et al.\ 2017}, \textsf{[REAL]}). "
235912                r"The correspondence is of \emph{form} (portrait topology), via the \textbf{Axiom G} "
235913                r"(being $=$ having geometry): empty purity repels; the density of distinctions attracts --- "
235914                r"the void has few distinctions, hence little generated geometry. Mass, position and flow "
235915                r"amplitude are \textbf{not} claimed as derived here --- the falsifiable version is the void "
235916                r"floor (\S\ref{sec:horizons}).") % DP["verdict"])
235917      s.append(r"\emph{Reading of the singularity:} the singularity is not a divergence --- it is the "
235918               r"\textbf{completeness of the contour} (the inscription on the 2D boundary, the mirror $J$): "
235919               r"\emph{truth is the completeness of the contour of what is enough.}")
235920  
235921      # ---- formatters of the live shadow verifications ----
235922      _om = lambda x: (r"0" if (not x or abs(x) < 1e-300) else r"10^{%d}" % int(round(math.log10(abs(x)))))
235923      _d = lambda x: ("%.3f" % x)
235924  
235925      s.append(r"\section{Identity without transmission and the $c^3$ register \textsf{[NUM]}}")
235926      s.append(r"\paragraph{The correction (inverse parity).} ``Instantaneous communication'' as a physical "
235927               r"signal would break the Hadamard causal structure and relativity. The mature form is "
235928               r"\emph{stronger}, not weaker: the horizons transmit nothing because, in the substrate, they "
235929               r"were never two. \emph{Nothing travels because nothing is separated.} The silence is "
235930               r"constructive --- it is \textbf{protection of the theory, not a defect}.")
235931      s.append(r"\paragraph{$c^1,c^2,c^3$ are powers, not velocities.} Without folded matter it is not "
235932               r"$c^2$; without bulk flow it is not $c^1$; the identity/fractalization operation reads in "
235933               r"the $c^3$ register (the Verb) --- \emph{elevation in the exponent, without a module}. "
235934               r"Physics confirms: Bell tests with spacelike separation force any correlation ``velocity'' "
235935               r"above $\sim10^4c$ in any frame (\textbf{Salart et al.\ 2008}, \textsf{[REAL]}); the accepted "
235936               r"reading is that the correlation \emph{has no} velocity. Non-signaling does not negate "
235937               r"$c^3$: \emph{it is the theorem that makes it invisible as a $c^1$ signal}. The clock of the "
235938               r"bond runs in fractalization generations, $b=\tfrac12\log(1/\bTGL)$ per generation.")
235939      s.append((r"\paragraph{Live verification ($c^3$ register).} The second appearance is the mirror "
235940                r"$\mathcal{A}'=J\mathcal{A}J$ (error $%s$); the connected correlation is $O(1)$ with "
````
