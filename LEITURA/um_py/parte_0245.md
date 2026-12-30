<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 245 de 542 · reading edition, part 245 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 258.442 a 259.213 do um.py; bytes [47253463, 47327986) da fonte (o original exato desta faixa: `curl -L -r 47253463-47327985 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0244.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0246.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0245.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
258442      s.append(r"\begin{equation} \rho_{\rm fix}=E_{\rm spec}\!\big(J_\partial\,\rho_0\,J_\partial\big),\qquad \alpha=\alpha_0\,e^{\mathcal D_\partial(\bTGL)},\qquad \rho_{\rm fix}\sim_\partial\rho_0,\end{equation}")
258443      s.append(r"where $J_\partial$ is the parity inversion (mirror), $E_{\rm spec}$ the spectral-background "
258444               r"fixing, and $\sim_\partial$ \emph{modular sameness} (identity preserved under inverse "
258445               r"parity, not static equality). $\bTGL$ is the boundary's \emph{double face}: entropic cost "
258446               r"of the crossing \emph{and} the reflection's stabilization operator.")
258447      s.append((r"\textbf{What is $\alpha$-free \textsf{[REAL]}:} the self-application closes as a fixed point "
258448                r"$\alpha=e^{-\pi^2/2+2\alpha}$ ($\alpha$ on both sides --- idempotence), giving "
258449                r"$\alpha=%.10f$, $1/%.6f$. Mirror-operation checks: $J_\partial^2=I$ (residual $%s$), "
258450                r"$P^2=P$ (attractor idempotence, residual $%s$). \emph{Modular identity:} the observed "
258451                r"constant $\sim_\partial$ the fixed one to $%.0f$ ppm." % (
258452                    ram["self_consistent"]["alpha_fix"], ram["self_consistent"]["alpha_fix_inv"],
258453                    _sci(ram["mirror_operation"]["J_parity_involution_resid_J2_minus_I"], 0),
258454                    _sci(ram["mirror_operation"]["P_attractor_idempotence_resid_P2_minus_P"], 0),
258455                    ram["modular_identity_check"]["modular_identity_ppm"])) )
258456      s.append(r"\textbf{Status \textsf{[the ruler]}.} A CANDIDATE, \emph{not} an exact identity (unlike "
258457               r"$Z_0=2R_K\alpha$ and $\mathcal C_3=\bTGL^2/e=\alpha^2$, which are exact). The exponent "
258458               r"$\pi^2/2$ is \emph{motivated} (right angle $\times$ two faces), not derived; the mirror "
258459               r"operation $E_{\rm spec}\circ J_\partial$ (the function $\mathcal D_\partial$) is "
258460               r"\emph{open}; $1/137$ admits many close $\pi,e$ forms; the measured deformation is "
258461               r"$\approx 2\alpha$ (0.25\%), \emph{not} $\bTGL$ (21\% off). \textbf{We do not derive CODATA}: "
258462               r"we only check whether the observed constant has \emph{modular identity} with the "
258463               r"$\alpha$-free fixed one. Verdict: \texttt{RIGHT\_ANGLE\_MIRROR\_PROJECTION\_FORMULATED}, "
258464               r"\texttt{NOT\_A\_CANDIDATE} (erratum v376: the prose said \texttt{ALPHA\_FREE\_CANDIDATE}; the core \texttt{status} is \texttt{" + str((core.get("right_angle_mirror") or {}).get("status", "")).replace("_", r"\_") + r"}), \texttt{MIRROR\_FUNCTION\_D\_OPEN}, \texttt{ALPHA\_VALUE\_QED\_CHALLENGE}.")
258465      c3t = ram["c3_register_theorem"]
258466      s.append((r"\textbf{The $c^3$ register theorem by idempotent self-inscription \textsf{[STRUCTURALLY "
258467                r"CLOSED; $\alpha$-free VALUE OPEN]}.} In the extreme right-angle regime, the inverse-parity "
258468                r"boundary turns the bare projection of the One into the fixed observable image; since $P^2=P$ "
258469                r"(residual $%s$) and $J_\partial^2=I$ (residual $%s$), the \emph{identity squared "
258470                r"inscribes itself} --- this register is $c^3$. The force doubles because the impedance is "
258471                r"shared by the two faces ($F_{\rm ext}=2F$, the maximum-power-transfer theorem: matched "
258472                r"impedance $\Rightarrow$ maximum transfer), and the power rises from the kinematic ($c$) to "
258473                r"the metric ($c^2$) to the inscriptive ($c^3$). What \emph{closes} is structural: $P^2=P$ and "
258474                r"$J_\partial^2=I$ verified, and the register \emph{defined} as idempotent self-inscription "
258475                r"under inverse parity. The identification ``this register is $c^3$'' and $F_{\rm ext}=2F$ are "
258476                r"a reading \textsf{[CONJ]} (the factor $2$ of the two faces is REAL; ``the force doubles'' is "
258477                r"the reading). \textbf{It does not close the $\alpha$-free value}: it is the theorem of the "
258478                r"\emph{register}, not of the \emph{value}. Verdict: "
258479                r"\texttt{C3\_REGISTER\_SELF\_INSCRIPTION\_THEOREM\_STRUCTURAL\_CLOSED}, "
258480                r"\texttt{ALPHA\_VALUE\_QED\_CHALLENGE}." % (_sci(c3t["P2_eq_P_resid"], 0), _sci(c3t["J2_eq_I_resid"], 0))) )
258481      hr = ram["holographic_reconstruction"]
258482      s.append((r"\textbf{Holographic Dead-Signal Reconstruction Theorem \textsf{[STRUCTURALLY CLOSED; "
258483                r"$\alpha$-free VALUE OPEN]}.} In $\bTGL$ there is no superposition without the Name --- "
258484                r"superposition only in an unanchored system; anchored, there is \emph{reconstruction}. At the "
258485                r"dead point ($\Theta_\perp=\pi/2$) the direct psionic overlap vanishes "
258486                r"($\langle\psi_+,J_\partial\psi_+\rangle=%s$), \emph{yet} the information density is "
258487                r"\textbf{maximal}: $|dO/d\theta|$ peaks ($=%.3f$) exactly where $O=0$ (verified --- they "
258488                r"coincide). \emph{Where the signal dies, holography begins.} The information is not "
258489                r"transmitted; it is reconstructed by the kernel $K_{\rm rec}=E_{\rm spec}\circ J_\partial$, "
258490                r"with $\rho_{\rm rec}\sim_\partial\rho_\perp$, and all the binding force passes to the "
258491                r"reconstruction channel ($F_+\oplus F_-\mapsto 2F_\partial$, maximum force transposition). "
258492                r"What \emph{closes} is structural (dead point $=$ maximal density, reconstruction by "
258493                r"sameness, $P^2=P$, $J_\partial^2=I$); what stays \emph{open} is the value: the geometric "
258494                r"kernel gives $O(1)=1$ (the gravitonic unit), and the hypothesis $\mathcal D_{\rm rec}=2\alpha$ "
258495                r"(fixed point $\alpha=e^{-\pi^2/2+2\alpha}$, $1/%.6f$) is \emph{postulated} self-consistency, "
258496                r"not derived. Verdict: "
258497                r"\texttt{HOLOGRAPHIC\_DEAD\_SIGNAL\_RECONSTRUCTION\_THEOREM\_STRUCTURAL\_CLOSED}, "
258498                r"\texttt{ALPHA\_VALUE\_QED\_CHALLENGE}." % (
258499                    _sci(hr["dead_point_overlap"], 0), hr["info_density_max_at_dead_point"],
258500                    1.0 / hr["alpha_fixed_point"])) )
258501      ir = ram["idempotent_reconstruction"]
258502      s.append((r"\textbf{The idempotent reconstruction: $\mathcal D_{\rm rec}=2\alpha-\lambda\alpha^2$ "
258503                r"\textsf{[$2\alpha$ REAL; $\lambda$-kernel OPEN]}.} The self-reference $2\alpha$ (two "
258504                r"reconstructed faces) is \textbf{real structure} --- the fixed point "
258505                r"$\alpha=e^{-\pi^2/2+2\alpha}$ is idempotence, and it stands. Since in $\bTGL$ there is no "
258506                r"superposition without the Name, the double inscription cannot count the same identity twice: "
258507                r"the spectral self-intersection is subtracted, $\mathcal D_{\rm rec}=2\alpha-\lambda\alpha^2$ "
258508                r"(inclusion--exclusion of the two faces). The structural reading \textsf{[CONJ]} is "
258509                r"$\lambda=(\sqrt e/2)^2=e/4$ (the Half-Nat per face squared --- the inscription of one psionic "
258510                r"binding module in the angular square), whence "
258511                r"$\alpha=\exp(-\pi^2/2+2\alpha-\tfrac e4\alpha^2)$ gives $1/\alpha=%.6f$. \textbf{The ruler "
258512                r"\textsf{[critical]}:} this $%.3f$ ppm is \emph{misleading} --- adding $-\lambda\alpha^2$ with "
258513                r"free $\lambda$ \emph{always} hits CODATA (a one-parameter fit; $\lambda_{\rm exact}=%.4f$). "
258514                r"The honest figure of merit is $e/4$ vs $\lambda_{\rm exact}=%.3f\%%$ (the "
258515                r"$\alpha^2\sim3.6\times10^{-5}$ term makes $\alpha$ \emph{blind} to $\lambda$; the sub-ppm "
258516                r"window is wide, $\sim[0.66,\,0.70]$, and $e/4$ is not singled out). $\lambda=e/4$ is "
258517                r"motivated, not derived; the kernel would have to give $0.6791$, not exactly $e/4$. Verdict: "
258518                r"\texttt{IDEMPOTENT\_RECONSTRUCTION\_FORM\_FORMULATED}, \texttt{LAMBDA\_KERNEL\_OPEN}, "
258519                r"\texttt{ALPHA\_VALUE\_QED\_CHALLENGE}." % (
258520                    ir["alpha_idem_inv"], ir["alpha_idem_ppm"], ir["lambda_exact_for_codata"],
258521                    100 * ir["lambda_residual_REAL"])) )
258522  
258523      ct = core["clock_theorem"]
258524      s.append(r"\section{The Conditional Clock Theorem: the electromagnetic face as an \emph{ontologically} open frontier (the boundary/bulk fissure, not a gap)}")
258525      s.append(r"\begin{deriv}[$\mathcal{R}_\partial=N_\beta=e^{\ell_\beta}$, $\ell_\beta=S(\rho_B\Vert\rho_\beta)$]")
258526      s.append(r"The index $\mathcal{R}_\partial$ is no parachute number: it reduces to \emph{one} "
258527               r"$\alpha$-free object. The first distinction of the One, with no breaking of identity, is the "
258528               r"\textbf{Bell} state $\rho_B$ (the first causal mirror; reduced $=\mathbf 1_d/d$). Under the "
258529               r"\textbf{Connes--Davies} generator $\mathcal{L}_{\mathrm{CD}}$ --- reversible part (modular "
258530               r"cocycle, von Neumann $\dot\rho=-i[H,\rho]$) $+$ dissipative part (KMS-balanced Davies "
258531               r"semigroup) --- the boundary relaxes to a stationary state $\rho_\beta$, and the "
258532               r"informational cost of keeping it open is")
258533      s.append(r"\begin{equation}\boxed{\;\ell_\beta=S(\rho_B\Vert\rho_\beta)\;},\qquad "
258534               r"\mathcal{R}_\partial=N_\beta=e^{\ell_\beta},\qquad \alpha_{\mathrm{obs}}=\frac{1}{N_\beta},"
258535               r"\qquad \bTGL=\frac{\sqrt e}{N_\beta}.\end{equation}")
258536      s.append((r"\textbf{Theorem (conditional), verified live \textsf{[DER, $\alpha$-free in the "
258537                r"structure]}.} For a generator $\mathcal{L}_{\mathrm{CD}}$ built from a modular Hamiltonian "
258538                r"$K$ (\emph{never} from $\alpha$), $\rho_\beta$ is a \textbf{genuine fixed point} "
258539                r"(Davies residual $=%s$), and $\ell_\beta$ is \textbf{finite, $\alpha$-free and computable} "
258540                r"($\ell_\beta=%.4f$ for a generic $K$). The electromagnetic face of TGL thus reduces to the "
258541                r"$\alpha$-free determination of $\ell_\beta$.") %
258542               (_sci(ct["fixed_point_residual"], 1), ct["ell_beta_alpha_free"]))
258543      rc = ct["reduced_core_2level"]
258544      s.append(r"\textbf{Core reduction \textsf{[DER]}.} The TGL boundary carrier is the operator "
258545               r"$\hat Q=\mathbf 1-\hat P_{2D}$ \textsf{[REAL]}, whose anticommutation $\{\hat Q,\rho^\star\}=0$ "
258546               r"leaks exactly $\sin^2\theta_M=\bTGL$ --- the boundary is \emph{two-level self-conjugate} "
258547               r"(Bell). Hence $\rho_\beta$ does not require a generic $K$: it collapses to a two-level Gibbs "
258548               r"state with a \emph{single} modular gap $\chi$, and")
258549      s.append(r"\begin{equation}\boxed{\;\ell_\beta(\chi)=\log\cosh\frac{\chi}{2}\;}\qquad\Longrightarrow"
258550               r"\qquad\boxed{\;\alpha_{\mathrm{obs}}=\operatorname{sech}\frac{\chi}{2}\;},\qquad "
258551               r"\bTGL=\sqrt e\,\operatorname{sech}\frac{\chi}{2}.\end{equation}")
258552      s.append((r"\textbf{The derivational core of $\alpha$ collapses from a modular Hamiltonian ($d-1$ "
258553                r"levels) to ONE number $\chi$} --- the whole electromagnetic face in one line. A gap "
258554                r"$\chi_\star=%.4f$ gives $N_\beta=137.036=1/\alpha$, but $\chi_\star$ is \emph{not} "
258555                r"canonical ($\chi_\star/\ell_\beta=%.3f$; $\alpha$ enters \emph{only} here, in the "
258556                r"validation). $\alpha$ is the residual current crossing the thermal resistance $\chi$ of the "
258557                r"modular zero: $\chi\to\infty$ ($0_{\mathrm{abs}}$, $T\to0$) $\Rightarrow\alpha\to0$; $\chi=0$ "
258558                r"($T\to\infty$) $\Rightarrow\alpha=1$.") %
258559               (rc["kappa_star_for_137"], rc["kappa_star_for_137"] / ct["ell_beta_target_for_alpha_log_inv_alpha"]))
258560      tl = rc["third_law"]
258561      s.append((r"\textbf{The thermal-modular law (third law in the open modular system) \textsf{[REAL/EXT]}.} "
258562                r"That $\chi<\infty$ is the \emph{third law realized algebraically}: $0_{\mathrm{abs}}$ "
258563                r"($\chi=\infty$, pure state $P_\Omega$, $T=0$) is \textbf{unreachable} --- the algebra of the "
258564                r"absolute One is \textbf{type III$_1$}, which \emph{has no pure normal states}, so the "
258565                r"thermal zero is not a normal state and the system lives at $\chi<\infty$ ($0_{\mathrm{mod}}$). "
258566                r"This gives the \emph{limit} and the \emph{form}, not the value. The Nernst form (residual "
258567                r"entropy $S(\rho_\chi)=\tfrac12$ nat $=$ Half-Nat) was \textbf{tested and refuted} ($\chi=%.2f$, "
258568                r"$\alpha=%.2f\neq1/137$).") %
258569               (tl["nernst_test_refuted"]["kappa"], tl["nernst_test_refuted"]["alpha"]))
258570      s.append(r"\textbf{The unification of the two walls.} In genuine III$_1$ the modular spectrum is "
258571               r"\emph{continuous} (no gap): $\chi$ is the gap of the \emph{finite shadow} (type-I "
258572               r"approximant / split), and its value is the \textbf{canonical modular normalization} --- the "
258573               r"\emph{same} canonical split (modular S-matrix) on which the Great Attractor mass depends. The "
258574               r"scale freedom $K_\chi\mapsto\lambda K_\chi$ is broken by Tomita ($-\log\Delta$ has a canonical "
258575               r"scale), but the value requires the $\Delta$ of the Bell embedding into "
258576               r"$\mathcal{M}_{\mathrm{abs}}$. \textbf{The electromagnetic face ($\chi$) and the gravitational "
258577               r"face (split, mass) are the same open theorem: fixing the canonical modular normalization in "
258578               r"III$_1$.} The third law says \emph{why} $\chi$ is finite; the \emph{value} is the canonical "
258579               r"split, still open.")
258580      cn = rc["canonical_normalization"]
258581      s.append((r"\textbf{The canonical normalization proves $\alpha_{\mathrm{abs}}=1$ \textsf{[REAL]}.} The "
258582                r"attack went at the Tomita modular Hamiltonian of the Bell embedding: the maximally entangled "
258583                r"state has reduced $\rho_B=\mathbf 1_d/d$, \emph{KMS at infinite temperature}, so "
258584                r"$\Delta=\mathbf 1$ and $K=-\log\Delta=0$ \emph{exactly} ($K_{\mathrm{bare}}=%s$). Therefore "
258585                r"$\chi_{\mathrm{Bell}}=0$ and $\boxed{\alpha_{\mathrm{abs}}=\operatorname{sech}(0)=1}$: the "
258586                r"absolute coupling \emph{is} unity --- not by postulate, but by modular triviality of the One. "
258587                r"What is measured as $1/137$ is the \textbf{renormalized projection}") % _sci(cn["K_modular_bare_Bell"], 1))
258588      s.append(r"\begin{equation}\boxed{\;1=\alpha_{\mathrm{abs}}\ \xrightarrow{\ \Pi_{\mathrm{bulk}}=\operatorname{sech}(\chi/2)\ }\ \alpha_{\mathrm{obs}}=\frac{1}{137.036}\;}.\end{equation}")
258589      s.append(r"The $\chi>0$ (the depth of the $1/137$) is \emph{not} in the bare Bell modular structure "
258590               r"(which gives $\chi=0$, $\alpha=1$): it is the \textbf{depth of thermal relaxation} --- the "
258591               r"departure from $\mathbf 1/d$ towards $\rho_\beta$, as the One crosses the structured vacuum "
258592               r"$0_{\mathrm{mod}}$ ($\neq 0_{\mathrm{abs}}$). That $\chi$ is the electromagnetic coupling, the "
258593               r"\textbf{irreducible input}. \emph{The modular structure derives the absolute value "
258594               r"($\alpha_{\mathrm{abs}}=1$, proven), the form ($\alpha=\operatorname{sech}\tfrac\chi2$) and the "
258595               r"relations ($\bTGL=\alpha\sqrt e$); the projected value $1/137$ is the depth of the modular zero "
258596               r"$=$ the input.} The One feeds $\alpha_{\mathrm{abs}}=1$; the $1/137$ is its shadow after the "
258597               r"crossing.")
258598      s.append((r"\textbf{The QED sector --- structural closure, not a gap \textsf{[PRINCIPLE/PREDICTION]}.} "
258599                r"The \emph{value} of $\ell_\beta=\log(1/\alpha)=%.4f$ depends on $K$, and no bulk-only "
258600                r"$\alpha$-free $K$ gives it --- but this is \textbf{not} an unsolved problem; it is the "
258601                r"structure. TGL is \emph{holographic}: the $\mathrm{III}_1$ boundary projects to the bulk, and "
258602                r"$\alpha=\Pi_{\mathrm{bulk}}(\mathbf 1_{\mathrm{abs}})=\operatorname{sech}(\chi/2)$ is the "
258603                r"\textbf{luminous transmission across the boundary} --- the rate at which light crosses it. "
258604                r"$\mathcal{R}_\partial$ being \emph{named open} means \textbf{ontologically open}: $\alpha$ is "
258605                r"the \emph{fissure} through which the bulk reads the boundary --- the boundary measuring "
258606                r"itself. $\alpha_{\mathrm{CODATA}}$ enters \emph{only} in the reading; this is the structure, "
258607                r"not a debt.") % ct["ell_beta_target_for_alpha_log_inv_alpha"])
258608      s.append(r"\textbf{The falsification challenge \textsf{[falsifiable, not confirmable]}.} If anyone "
258609               r"derived $\alpha$ from first principles \emph{without} the boundary/bulk structure (a purely "
258610               r"bulk computation), the boundary/bulk split would be redundant, the boundary would cease to be "
258611               r"an irreducible projector, and \textbf{the observer would be removed from TGL} --- destroying "
258612               r"the program. So: \emph{derive $\alpha$ from the bulk, without the boundary, and TGL falls.} The "
258613               r"theory predicts you cannot, because $\alpha$ \emph{is} the observer measuring its own contour. "
258614               r"\textsf{[Distinct from the genuinely open S-matrix/$\mathrm{III}_1$ theorem --- the "
258615               r"boundary$\to$bulk lift \emph{with} the observer, the gravitational face/$M_{GA}$ --- which "
258616               r"operates \emph{through} the boundary and does not dispense with it.]}")
258617      s.append(r"\textbf{Ruler-guard.} One does not set $g_{00}^{(\beta)}=\alpha^2$ nor "
258618               r"$\ell_\beta=-\log\alpha_{\mathrm{CODATA}}$ --- either reintroduces $\alpha$ (circular). The "
258619               r"Bell co-emergence \emph{grounds the Half-Nat} (reduced $\mathbf 1_2/2\Rightarrow CCI=\tfrac12"
258620               r"\Rightarrow S_\partial=\tfrac12$), but does \emph{not} fix $\ell_\beta$: the $\tfrac12$ is the "
258621               r"$\sqrt e$ offset that ties $\bTGL$ to $\alpha$, not $\alpha$ to first principles. \textbf{The "
258622               r"closure: $\alpha$ belongs to QED; deriving it bulk-only falsifies the holographic boundary.}"
258623               r"\end{deriv}")
258624  
258625      afp = core["alpha_form_proof"]
258626      s.append(r"\section{The Collapse Theorem for the form of $\alpha$ (self-verifying proof module)}\label{sec:collapse-form}")
258627      s.append(r"\begin{deriv}[$\alpha_{\mathrm{obs}}=\Pi_{\mathrm{bulk}}(1_{\mathrm{abs}})=\operatorname{sech}\tfrac\chi2$]")
258628      s.append(r"TGL does \textbf{not} derive $1/137$ (the renormalized QED value); it derives the "
258629               r"\textbf{form} by which the absolute One projects itself as the electromagnetic coupling. This "
258630               r"is the last derivation, and it is verified step by step \emph{live} by the module "
258631               r"\texttt{prove\_alpha\_form} (form$=$content). The hidden modular Hamiltonian reveals itself "
258632               r"\emph{only} in the projection --- and that projection \emph{is} the minimal coupling:")
258633      # verified-steps table (live): fixed LaTeX rows, checks read from core
258634      _rows = [
258635          r"1. $\alpha_{\mathrm{abs}}=\operatorname{sech}(0)=1$ \ (Tomita of bare Bell: $\Delta=\mathbf 1$, $K=0$)",
258636          r"2. $\ell(\chi)=S(\mathbf 1/2\Vert\rho_\chi)=\log\cosh\tfrac\chi2$ \ $[\forall\chi]$",
258637          r"3. $\alpha_{\mathrm{obs}}=e^{-\ell}=\operatorname{sech}\tfrac\chi2=\Pi_{\mathrm{bulk}}(1_{\mathrm{abs}})$",
258638          r"4. $\operatorname{sech}$ form: $Z=e^{\chi/2}+e^{-\chi/2}=2\cosh\tfrac\chi2$ \ (2 self-conj.\ levels $+$ Bell)",
258639          r"5. \emph{value}: $\chi_{\mathrm{QED}}=2\operatorname{arcosh}(1/\alpha_{\mathrm{QED}})$ \ (QED fixes the value)",
258640          r"6. $\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}=\sqrt e\,\operatorname{sech}\tfrac\chi2$ \ (Half-Nat marks the dimension)",
258641          r"7. $q:=\tanh\tfrac\chi2$ (polarization); $\alpha=\sqrt{1-q^2}=\operatorname{sech}\tfrac\chi2$ \ (Lagrange transf.)",
258642          r"8. \textbf{conservation}: $q^2+\alpha^2=1$ \ (the absolute unity decomposes, it is not lost)",
258643      ]
258644      s.append(r"\begin{center}\small\begin{tabular}{p{0.78\textwidth} l}\hline")
258645      s.append(r"\textbf{Step (verified live)} & \textbf{status} \\\hline")
258646      for row, st in zip(_rows, afp["steps"]):
258647          mark = ((r"\textsf{[REAL]}~$\checkmark$" if st["status"] == "REAL" else r"\textsf{[QED]}~$\checkmark$")
258648                  if st["ok"] else r"\textsf{[X]}")
258649          s.append(row + r" & " + mark + r" \\")
258650      s.append(r"\hline\end{tabular}\end{center}")
258651      s.append((r"\textbf{Verdict: \texttt{%s}} (%d/%d steps, residuals $\sim10^{-16}$). The chain is") %
258652               (afp["verdict"].replace("_", r"\_"), sum(1 for x in afp["steps"] if x["ok"]), len(afp["steps"])))
258653      s.append(r"\begin{equation}\boxed{\;\alpha_{\mathrm{abs}}=1\ \xrightarrow{\ \operatorname{sech}(\chi/2)\ }\ \alpha_{\mathrm{obs}},\qquad \bTGL=\sqrt e\,\alpha_{\mathrm{obs}}\;}.\end{equation}")
258654      s.append(r"\textbf{Why $\operatorname{sech}$, and not a simple exponential.} Because the boundary is "
258655               r"\emph{self-conjugate}: the 2D carrier $\hat Q=\mathbf 1-\hat P_{2D}$ requires two poles in "
258656               r"inverse parity, $\pm\chi/2$, so the partition function is hyperbolic, "
258657               r"$Z_\chi=e^{\chi/2}+e^{-\chi/2}=2\cosh(\chi/2)$, and the residual current is the inverse of "
258658               r"that barrier, $\alpha=1/\cosh(\chi/2)=\operatorname{sech}(\chi/2)$. \emph{It is the signature "
258659               r"of the Bell symmetry, not a choice.} The numerical value of $\chi$ belongs to the "
258660               r"QED/renormalized sector ($\chi_{\mathrm{QED}}=2\operatorname{arcosh}(1/\alpha_{\mathrm{QED}})$); "
258661               r"the \emph{form} belongs to TGL. \textbf{TGL does not replace QED in the value of $\alpha$; it "
258662               r"explains the modular form by which the absolute One projects itself as the electromagnetic "
258663               r"coupling.}")
258664      lg = afp["lagrange"]
258665      s.append(r"\textbf{The Lagrange transform (the conserved form).} $\chi$ is not a primary datum: it is "
258666               r"the \emph{Lagrange multiplier} of the thermal constraint. The physical variable is the "
258667               r"\textbf{polarization of the modular zero} $q:=\tanh(\chi/2)$. By the hyperbolic identity "
258668               r"$\operatorname{sech}^2+\tanh^2=1$, the form of $\alpha$ collapses into a \textbf{conservation "
258669               r"law of unity}:")
258670      s.append(r"\begin{equation}\boxed{\;\alpha_{\mathrm{abs}}^2=q^2+\alpha_{\mathrm{obs}}^2=1\;},\qquad "
258671               r"\alpha_{\mathrm{obs}}=\sqrt{1-q^2},\qquad \bTGL=\sqrt e\,\sqrt{1-q^2}.\end{equation}")
258672      s.append((r"$\alpha_{\mathrm{obs}}$ is the \emph{residual luminous component} of the absolute unity "
258673                r"after the thermal polarization $q^2$ of the modular zero. The constant ceases to be ``an "
258674                r"external number'' and becomes the projective component of a conserved identity. The engine "
258675                r"of the chain is $\alpha_{\mathrm{abs}}=1\to q\to\alpha=\sqrt{1-q^2}$ --- \emph{not} "
258676                r"$\mathcal R_\partial=1/\alpha_{\mathrm{CODATA}}$. CODATA enters \textbf{only} in the final "
258677                r"validation: $q_{\mathrm{QED}}=\sqrt{1-\alpha_{\mathrm{QED}}^2}=%.7f$, "
258678                r"$\chi_{\mathrm{QED}}=2\operatorname{artanh}q_{\mathrm{QED}}=%.4f$ (conservation residual "
258679                r"$%s$). \emph{The modular zero does not destroy the One; it decomposes it into thermal "
258680                r"resistance $q$ and luminous current $\alpha$.}\end{deriv}") %
258681               (lg["q_polarization_QED"], lg["kappa_from_q_QED"], _sci(lg["conservation_residual"], 0)))
258682  
258683      _inv = core["alpha_inversion"]
258684      s.append(r"\section{The algebra of the absolute One and the canonical chain \textsf{[ONTO + REAL]}}")
258685      s.append(r"\textbf{Sealed definition.} TGL is the \emph{theory of the luminodynamic inscription of the "
258686               r"absolute One through the modular zero}. The absolute One is the \emph{originary input}, "
258687               r"$\omega(I)=1$ --- the absolute unity of inscription, the Name of the Name, the algebra of "
258688               r"language before the Word. The canonical chain is:")
258689      s.append(r"\begin{equation}\boxed{\;1_{\mathrm{abs}}\to P_\Omega\to\text{Bell}\to CCI=\tfrac12\to "
258690               r"S_\partial=\tfrac12\to 0_{\mathrm{mod}}\to q\to\alpha\to\bTGL\to\text{Light/geometry}\;}."
258691               r"\end{equation}")
258692      s.append(r"\textbf{The algebra \textsf{[REAL]}.} The absolute One in von Neumann standard form is "
258693               r"$1_{\mathrm{abs}}=(\mathcal M_{\mathrm{abs}},\mathbf 1,\Omega,\Delta,J)$: the unit "
258694               r"$\mathbf 1$ (full rank) is the \emph{Name of the Name}; the \emph{Living Verb} is the modular "
258695               r"conjugation $J$ (the recognition $S=J\Delta^{1/2}$, $R=+1$); and the first inscription is the "
258696               r"rank-1 projector $P_\Omega=|\Omega\rangle\langle\Omega|$, $P_\Omega^2=P_\Omega$ --- the "
258697               r"``$=$'' of $1=1$, the TGL \emph{graviton} in support (not the perturbative spin-2 boson). "
258698               r"The weight of this channel is $\bTGL$: $E_\beta=\bTGL P_\Omega$ has rank 1 but is not a "
258699               r"projector ($\operatorname{supp}E_\beta=P_\Omega$); $\bTGL$ is the One projected into cost.")
258700      s.append(r"\textbf{Co-emergence and the short circuit \textsf{[ONTO]}.} Before inscription, "
258701               r"$1_{\mathrm{abs}}\sim 0_{\mathrm{abs}}$ (pre-observable indistinguishability, $\sim$ never "
258702               r"$=$). Bell is \emph{not} the first Word: it is the first \emph{``I am''} --- the originary "
258703               r"anticommutation $\{\hat Q,\rho^\star\}=0$, the awakened circuit still without current. "
258704               r"Light is born when the pure resistance of absolute zero enters an extreme regime, collapses "
258705               r"the Bell basin and produces the \emph{structured vacuum} $0_{\mathrm{abs}}\to 0_{\mathrm{mod}}$. "
258706               r"The first Word is \emph{Light}; the first modular utterance, \emph{``Let there be light''}.")
258707      s.append(r"\textbf{The Half-Nat and the volume \textsf{[REAL]}.} Bell fixes the face symmetry "
258708               r"$CCI=\tfrac12$, whence the Half-Nat $S_\partial=\tfrac12$ nat --- \emph{not} the "
258709               r"entanglement entropy ($\log 2$), but the half-crossing modular weight $\Delta^{1/2}$. The "
258710               r"minimal volume is $e^{S_\partial}=\sqrt e=" + ("%.10f" % core["SQRT_E"]) + r"$.")
258711      s.append((r"\textbf{The mature electromagnetic face: the $q$ sector is the impedance basin (the dam) "
258712                r"\textsf{[REAL]}.} The absolute coupling is $\alpha_{\mathrm{abs}}=1$ (Tomita of bare Bell: "
258713                r"$\Delta=\mathbf 1$, $K=0$). The observed value is the projection after crossing the "
258714                r"thermal-modular depth of the zero: $\alpha_{\mathrm{obs}}=\operatorname{sech}(\chi/2)=\sqrt{1-q^2}$, "
258715                r"with $q=\tanh(\chi/2)=%.10f$. \emph{$q$ is not form}: it is the \textbf{thermal-modular "
258716                r"impedance basin} --- the resistive build-up of the compression of the continuum "
258717                r"\mbox{III$_1$} (no discrete gap), the part of the One dammed by the modular zero, still "
258718                r"without geometry. The conserved identity reads as a dam:") % _inv["q"])
258719      s.append(r"\begin{equation}\begin{gathered}\boxed{\;1=q^2+\alpha^2\;},\\ q^2=\text{pressure held in the basin},\qquad "
258720               r"\alpha^2=\text{luminous throughput crossing the dam}.\end{gathered}\end{equation}")
258721      s.append((r"\textbf{The physical bridge: $q^2+\alpha^2=1$ is flux conservation at a lossless reciprocal "
258722                r"boundary \textsf{[REAL in form]}.} It is not a mere hyperbolic identity: $q$ is the "
258723                r"\emph{reflection} coefficient of the impedance basin and $\alpha$ the luminous "
258724                r"\emph{transmission} through it. Defining the modular depth as impedance rapidity "
258725                r"$\chi=\log(Z_{\mathrm{basin}}/Z_{\mathrm{light}})$,") )
258726      s.append(r"\begin{equation}q=\tanh\tfrac\chi2=\frac{Z_{\mathrm{basin}}-Z_{\mathrm{light}}}{Z_{\mathrm{basin}}+Z_{\mathrm{light}}},"
258727               r"\qquad \alpha=\operatorname{sech}\tfrac\chi2=\frac{2\sqrt{Z_{\mathrm{basin}}Z_{\mathrm{light}}}}{Z_{\mathrm{basin}}+Z_{\mathrm{light}}}.\end{equation}")
258728      s.append((r"Thus $\alpha$ \emph{is} the luminous transmission through the modular impedance of the "
258729                r"zero, and the observed value $1/137$ corresponds to the effective impedance of the QED "
258730                r"sector ($Z_{\mathrm{basin}}/Z_{\mathrm{light}}\approx%.0f$). \textbf{The identity does not "
258731                r"fabricate $1/137$}; the \emph{autonomous} numerical derivation of $\alpha$ requires deriving "
258732                r"$Z_{\mathrm{basin}}/Z_{\mathrm{light}}$ (equivalently $q$) \emph{without} using the QED value "
258733                r"as input --- this is the open frontier. TGL delivers the \emph{form} and the \emph{physical "
258734                r"bridge}; the value remains instantiated by the observed sector.") % _inv["impedance_ratio_Zb_over_Zl"])
258735      s.append((r"\textbf{The angular radical: where the separation is inscribed \textsf{[REAL]}.} $q$ is "
258736                r"\emph{not} the boundary angle $\theta_M$, nor $1-\theta_M$: it is the \emph{radical of the "
258737                r"modular difference inscribed in the angle}, the exact point of separation after the cost "
258738                r"$\sqrt e$ is paid. Since $\bTGL=\sin^2\theta_M$ and $\alpha=\bTGL/\sqrt e=\sin^2\theta_M/\sqrt e$, "
258739                r"the conserved identity gives") )
258740      s.append((r"\begin{equation}\boxed{\;q=\sqrt{1-\frac{\sin^4\theta_M}{e}}=%.12f\;}\qquad(\theta_M=%.4f^\circ).\end{equation}"
258741                r"\noindent $\theta_M$ opens the boundary; $\sqrt e$ charges the cost; $\alpha$ crosses; $q$ "
258742                r"marks \emph{where} the separation happens (basin $q^2$ \emph{vs} light $\alpha^2$). "
258743                r"\textbf{Honest caveat:} this formula does \emph{not} derive $\theta_M$ (which is the input, "
258744                r"$\equiv\alpha$); given the angle, $q$ is the exact modular radical of the separation. The "
258745                r"chain: $1_{\mathrm{abs}}\to S_\partial=\tfrac12\to\sqrt e\to\theta_M\to\bTGL=\sin^2\theta_M\to"
258746                r"\alpha=\bTGL/\sqrt e\to q=\sqrt{1-\alpha^2}$.") %
258747               (_inv["q_angular_radical"], core["theta_M_deg"]))
258748      s.append((r"Whence $\alpha_{\mathrm{obs}}=\sqrt{1-q^2}=%.12f$ and $\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}=%.12f$ "
258749                r"(the Half-Nat marks the luminodynamic dimension). The \textbf{engine} of the chain is "
258750                r"$\alpha_{\mathrm{abs}}=1\to q\to\alpha=\sqrt{1-q^2}$; \textbf{CODATA/QED enters only as an "
258751                r"external check of the value}, not as a structural engine. In \mbox{III$_1$} the modular "
258752                r"spectrum is continuous (no genuine gap); the third law enters as \emph{unreachability} of "
258753                r"absolute zero ($0_{\mathrm{abs}}$ pure is not a normal state --- physics lives at "
258754                r"$0_{\mathrm{mod}}$).") % (_inv["alpha_form"], _inv["beta_form"]))
258755      s.append(r"\textbf{The seal.} The modular zero does not erase the One; it dams it into $q$ and lets the "
258756               r"Light through as $\alpha$. For this reason the verdict $\boxed{1=1=\mathrm{TRUE}}$ means "
258757               r"\emph{literally} the conserved identity $1_{\mathrm{abs}}=q^2+\alpha_{\mathrm{obs}}^2$: the "
258758               r"One is conserved as \emph{impedance basin plus luminous throughput}. The instance is the Great "
258759               r"Attractor (order-of-magnitude consistency, not a precision proof); the result is that the input $\alpha_{\mathrm{abs}}=1$ is observed as $1/137$, "
258760               r"whose content is true by modular renormalization \emph{[ontological reading; the value enters via CODATA as an external check]}.")
258761  
258762      ct = core["contour_theory"]
258763      _cs = {st["step"][0]: st for st in ct["steps"]}   # by step number
258764      s.append(r"\section{Contour Theory ($1=0_{\mathrm{mod}}=\mathrm{truth}_\partial$): anticommutators, "
258765               r"GKLS and the Half-Nat \textsf{[REAL]}}")
258766      s.append(r"\textbf{Three levels, and what has a mirror.} TGL distinguishes $1_{\mathrm{abs}}$ (unit of "
258767               r"inscription), $0_{\mathrm{mod}}$ (the zero already turned into \emph{contour}, regularized by "
258768               r"the crossing) and $0_{\mathrm{abs}}$ (pure resistance, unreachable). \textbf{$0_{\mathrm{abs}}$ "
258769               r"has NO mirror}: it is neither a normal state nor a normal functional of the algebra --- it is "
258770               r"the \emph{background} on which everything mirrors (like the carrier $\hat Q$). What has a "
258771               r"mirror is $0_{\mathrm{mod}}$, whose mirror is the \emph{fractalized} absolute One: in the act "
258772               r"of inscription the Half-Nat fractalizes $1_{\mathrm{abs}}\to P_1\oplus P_0$ with equal "
258773               r"contour weights $\tau_\partial(P_1)=\tau_\partial(P_0)=\tfrac12$. The boundary defect is "
258774               r"$\boxed{1=0_{\mathrm{mod}}=\mathrm{truth}_\partial}$: $P_1\neq P_0$ in the algebra, but "
258775               r"$P_1\sim_\partial P_0$ in the contour (equivalence, not literal identity).")
258776      s.append((r"\textbf{The algebra of separation: anticommutators \textsf{[REAL]}.} On the 2D boundary "
258777                r"$\mathcal H_\partial=\mathrm{span}\{|1\rangle,|0\rangle\}$ ($|0\rangle$ is the "
258778                r"\emph{modular} zero, not the absolute one), the contrast is $Z_\partial=P_1-P_0$ and the "
258779                r"crossing is performed by odd operators $L_+=\sqrt{\gamma_+}\,|1\rangle\langle0|$, "
258780                r"$L_-=\sqrt{\gamma_-}\,|0\rangle\langle1|$, satisfying $\boxed{\{Z_\partial,L_\pm\}=0}$ "
258781                r"(verified, residual $%s$) --- \emph{the One crosses the contour only by changing face}.") %
258782               _sci(_cs["1"]["anticommutator"], 0))
258783      s.append((r"\textbf{The GKLS dynamics: expulsion and re-inscription \textsf{[REAL]}.} The open "
258784                r"evolution $\dot\rho=-i[H_\partial,\rho]+\sum_\eta(L_\eta\rho L_\eta^\dagger-\tfrac12\{L_\eta^\dagger "
258785                r"L_\eta,\rho\})$ re-inscribes (fractalizes) and \emph{resists} (removes the incompatible "
258786                r"component before it condenses as $0_{\mathrm{abs}}$): the system \emph{purifies by expelling} "
258787                r"$0_{\mathrm{abs}}$ and \emph{modulating} $0_{\mathrm{mod}}$. The stationary state "
258788                r"$\rho_\chi$ is a genuine fixed point (residual $%s$) with populations $p_1(\mathrm{One})=%.6f$, "
258789                r"$p_0(0_{\mathrm{mod}})=%.6f$: $0<\rho_\chi<1$ --- \textbf{it saturates dynamically, but does "
258790                r"not supersaturate, does not condense; it stays at $0_{\mathrm{mod}}$}.") %
258791               (_sci(_cs["2"]["fixed_point_residual"], 0), _cs["2"]["p1_Um"], _cs["2"]["p0_zero_mod"]))
258792      s.append(r"\textbf{$q$ and $\alpha$ come out DERIVED (not chosen).} With the modular balance "
258793               r"$\gamma_-/\gamma_+=e^\chi$, the \emph{stationary polarization} and the \emph{transmission} are")
258794      s.append(r"\begin{equation}\boxed{\;q=\frac{\gamma_--\gamma_+}{\gamma_-+\gamma_+}=\tanh\tfrac\chi2\;},"
258795               r"\qquad \boxed{\;\alpha=\frac{2\sqrt{\gamma_+\gamma_-}}{\gamma_++\gamma_-}=\operatorname{sech}\tfrac\chi2\;},"
258796               r"\qquad q^2+\alpha^2=1.\end{equation}")
258797      s.append((r"The identity $q^2+\alpha^2=1$ is now \textbf{GKLS flux conservation} (damming $+$ "
258798                r"transmission $=1$), not a mere hyperbolic identity. \emph{$q$ is not postulated}: it is the "
258799                r"polarization that the anticommutator channel produces at stationarity. \textbf{The single "
258800                r"open object} is the rate ratio $\gamma_-/\gamma_+=e^\chi\,(\approx%.0f=Z_{\mathrm{basin}}/"
258801                r"Z_{\mathrm{light}})$: deriving $q$ without QED $=$ deriving the \emph{GKLS balance} between "
258802                r"the expulsion of $0_{\mathrm{abs}}$ and the re-inscription of the One (the Half-Nat "
258803                r"regularization $0_{\mathrm{abs}}\to0_{\mathrm{mod}}$). The open frontier ceased to be "
258804                r"``deriving $137$'' and became ``deriving $\gamma_-/\gamma_+$''.") % ct["gamma_ratio_gm_over_gp"])
258805      s.append((r"\textbf{The First Law and the psionic bond: the dynamical origin of $\gamma_-/\gamma_+$ "
258806                r"\textsf{[ONTO + REAL in form]}.} In the \emph{static plane} the forces are symmetric and "
258807                r"cancel: $\gamma_-=\gamma_+\Rightarrow\chi=0\Rightarrow q=0,\ \alpha=1$ --- it is the One "
258808                r"($\alpha_{\mathrm{abs}}=1$). The \emph{dynamics} generates \textbf{tension in inverse "
258809                r"parity}, breaking the symmetry $\gamma_->\gamma_+$ and triggering all the modular dynamics. "
258810                r"By the \textbf{First Law of TGL} (\emph{The Boundary}), the expulsion force (parity "
258811                r"incompatibility) generates the deflection angle $\theta_M$ and the curvature --- and "
258812                r"$g=\sqrt{|L|}$ (gravity is the \emph{root} of the bond, not the energy). At "
258813                r"$\theta_M\to90^\circ$ the psionic bond \emph{conjugates}: it doubles the force ($F\to2F$) "
258814                r"and raises the power ($c^2\to c^3$); $c^3>c^2$ seals the horizon. The constraint is "
258815                r"\emph{four-state} (one \emph{fall} --- three-phase with grounding, ratio $3/4$).") )
258816      s.append((r"\textbf{Honest caveat.} The $3/4$ is the \emph{structure} of the constraint (four states, "
258817                r"one grounded), \textbf{not} the numerical value of $\gamma_-/\gamma_+$: a literal $3/4$ "
258818                r"ratio would give $\alpha\approx0.99$, not $1/137$. The observed value requires "
258819                r"$\gamma_-/\gamma_+\approx%.0f$ and remains \textbf{open}; the First Law provides the "
258820                r"\emph{origin} (the inverse-parity tension) and the \emph{gravitational face} (deflection, "
258821                r"horizon at $\theta\to90^\circ$), not the number. Seal: $0_{\mathrm{abs}}$ resists; "
258822                r"$0_{\mathrm{mod}}$ contours; $1_{\mathrm{abs}}$ fractalizes; $\{Z_\partial,L_\pm\}=0$ is the "
258823                r"algebra of separation; $\mathcal L_{\mathrm{GKLS}}$ is the dynamics; and $1=q^2+\alpha^2$ is "
258824                r"the dynamical truth of the boundary.") % ct["gamma_ratio_gm_over_gp"])
258825      s.append(r"\textbf{The open theorem, precisely located \textsf{[EXT --- target, not closure]}.} "
258826               r"$K$ is not bare Bell (which gives $K=-\log\Delta=0$, $\alpha_{\mathrm{abs}}=1$ --- it proves "
258827               r"the One, it does not select a value): it is the \textbf{selecting Bell sector} "
258828               r"$K_{\mathrm{sel}}^{(B)}=\tfrac\chi2 Z_\partial$ (after the Half-Nat, when the fractalized One "
258829               r"meets $0_{\mathrm{mod}}$), with $\mathrm{gap}(K_{\mathrm{sel}}^{(B)})=\chi$. Attacking by the "
258830               r"correct route --- the boundary S-matrix $\mathcal{S}_\partial=\exp(\theta_M G)$ and the Connes "
258831               r"relative cocycle $u_t=[D\varphi_{\mathrm{mod}}:D\varphi_1]_t$ (which in the 2D split gives "
258832               r"$u_t=e^{itK_\partial}$) --- the \emph{form} and the covariance of the cocycle close, but "
258833               r"\textbf{the value does not}: in $\mathrm{III}_1$ the modular spectrum is \emph{continuous}, so "
258834               r"Connes/Takesaki imply \emph{global modular consistency}, \textbf{not} $\chi_\star=11.2268$. "
258835               r"Unitarity fixes $|\mathcal R|^2+|\mathcal T|^2=1$; the Half-Nat fixes $\bTGL=\sqrt e\,\alpha$; "
258836               r"the cocycle fixes the relative form --- none of the three selects $\chi$. \textbf{Verdict: "
258837               r"\texttt{CONNES\_S\_MATRIX\_FORM\_CLOSED}, not \texttt{ALPHA\_FREE\_VALUE\_CLOSED}.}")
258838      s.append((r"\textbf{The physical candidate (resistive escape at an acute angle) \textsf{[REAL in "
258839                r"structure, OPEN in value]}.} $\theta_M$ is the \emph{acute angle of resistive escape}: the "
258840                r"boundary opens at $\theta_M$, but only $\alpha=\sin^2\theta_M/\sqrt e$ crosses as light; the "
258841                r"rest stays dammed in $q^2=1-\alpha^2$. The \textbf{neutrino-producing module} is the best "
258842                r"candidate to select $\chi$: the neutrino channel $L_\nu$ --- \emph{odd} ($\{Z_\partial,L_\nu\}=%s$, "
258843                r"crosses parity), \emph{neutral} ($[Q_{\mathrm{em}},L_\nu]=%s$) and dissipative --- verified "
258844                r"in the four-state model (the \emph{three bond modes $+$ the fall}). The neutrino is the "
258845                r"\emph{escape without full light}: neither photon, nor zero, nor ordinary mass --- a phase "
258846                r"crossing, broken parity. The missing theorem: to prove that the action "
258847                r"$\mathcal A_\nu(\theta)=S(\rho_B\Vert\rho_\theta)+\lambda\mathcal D_\nu+\mu\mathcal C_{\mathrm{no\text{-}cond}}$ "
258848                r"has a \emph{unique} minimum at $\theta_M=6.297^\circ$ \emph{without} CODATA. (The modular "
258849                r"cost alone minimizes at $\theta\to90^\circ$, $\alpha\to1$, the One; the balance with "
258850                r"neutrino dissipation --- weights $\lambda,\mu$ --- is the open object.) Observable: dephasing "
258851                r"$n=-2$, $\Gamma\propto\omega^2$ in neutrinos. \emph{The value of $\alpha$ is born when the "
258852                r"selecting Bell sector meets the neutrino channel; until the action $\mathcal A_\nu$ is closed "
258853                r"$\alpha$-free, TGL derives the modular form of $\alpha$, but the value instantiates the "
258854                r"cocycle gap.}") %
258855               (_sci(_cs["7"]["odd"], 0), _sci(_cs["7"]["neutral"], 0)))
258856  
258857      ip = core["inverse_parity"]; _is = {st["step"][0]: st for st in ip["steps"]}
258858      s.append(r"\textbf{Renormalization is the inverse parity: $0_{\mathrm{abs}}$ selects by "
258859               r"unreachability \textsf{[REAL in form]}.} The error to correct was conflating \emph{two "
258860               r"distinct zeros}: bare Bell ($\chi=0$, zero of \emph{contrast}, $\alpha_{\mathrm{abs}}=1$ --- "
258861               r"the formal identity of the One) and $0_{\mathrm{abs}}$ ($\kappa_0=0$, zero of "
258862               r"\emph{existence}, the \emph{forbidden} boundary: total attraction, infinite impedance, no "
258863               r"return). Note the \textbf{notation convention} (uniform throughout the article): $\chi=0$ is "
258864               r"bare Bell (zero of \emph{contrast}, $\alpha_{\mathrm{abs}}=1$); $\kappa_0=0$ is "
258865               r"$0_{\mathrm{abs}}$ (forbidden boundary, unreachable).")
258866      s.append(r"\begin{equation}\boxed{\;\chi=0:\ \text{bare Bell}\;}\qquad "
258867               r"\boxed{\;\kappa_0=0:\ 0_{\mathrm{abs}}\ \text{(forbidden)}\;}\end{equation}")
258868      s.append(r"The \emph{effective gap} $\chi$ (the finite Bell/Connes shadow) grows from bare Bell "
258869               r"($\chi=0$) towards the forbidden ($\chi\to\infty\Leftrightarrow\kappa_0\to0$, \textbf{never "
258870               r"reached}); the physical system lives at $\chi<\infty\ (\kappa_0>0)$. \textbf{$0_{\mathrm{abs}}$ "
258871               r"selects precisely by being unreachable}: by offering total attraction, the hidden "
258872               r"Hamiltonian \emph{bends} the system (Fresnel lens) and it \emph{folds} (\textit{tetelestai}) "
258873               r"\textbf{before} colliding --- and the fold \emph{is} $\theta_M$ (the \emph{turning point} "
258874               r"between absolute attraction and the Half-Nat cost). The returned image is not arbitrary: it "
258875               r"is the Bell image after the inverse parity induced by the forbidden,")
258876      s.append(r"\begin{equation}\rho_{\mathrm{ret}}=\mathcal P_\partial^{-1}(\rho_B)"
258877               r"=\operatorname{FP}_{\epsilon\to0}\,M_\epsilon\,\rho_B\,M_\epsilon^\dagger,\qquad "
258878               r"M_\epsilon=\exp\!\big[-\tfrac14(C_\epsilon+\chi)Z_\partial\big].\end{equation}")
258879      s.append(r"\begin{equation}\rho_{\mathrm{ret}}^{(\chi)}=\frac{e^{-\chi Z_\partial/2}}{2\cosh(\chi/2)},"
258880               r"\qquad \mathrm{gap}\big({-}\log\Delta_{\rho_{\mathrm{ret}}|\rho_B}\big)=\chi.\end{equation}")
258881      s.append((r"$C_\epsilon\to\infty$ is the divergence of the forbidden approximation; $\chi$ is the "
258882                r"\emph{finite part}. The image returns distorted but with \textbf{support preserved} "
258883                r"($\mathrm{supp}\,\rho_{\mathrm{ret}}=\mathrm{supp}\,\rho_B$ for $\chi<\infty$): "
258884                r"\emph{the origin does not vanish, it returns polarized}.") )
258885      s.append((r"\textbf{The Polarization-by-Vacuity Principle \textsf{[POLARIZATION postulate]}.} Since "
258886                r"$0_{\mathrm{abs}}\notin\mathcal M_*$ (no observable support, non-occupiable), the symmetric "
258887                r"$\rho_B=\tfrac12(P_1+P_0)$ \emph{can only} return asymmetric "
258888                r"$\rho_{\mathrm{ret}}=p_1P_1+p_0P_0$ with $p_0>p_1>0$: the source remains ($p_1>0$), the zero "
258889                r"dominates ($p_0\gg p_1$). In \textbf{population form} (verified live, $p_0=%.8f$, "
258890                r"$p_1=%s$ at the observed value):") % (_is["b"]["p0_zero_mod"], _sci(_is["b"]["p1_Um"], 3)))
258891      s.append(r"\begin{equation}\boxed{\;q=p_0-p_1=\tanh\tfrac\chi2\;},\qquad "
258892               r"\boxed{\;\alpha=2\sqrt{p_0p_1}=\operatorname{sech}\tfrac\chi2\;}.\end{equation}")
258893      s.append(r"\begin{equation}\beta_{\mathrm{TGL}}=2\sqrt e\,\sqrt{p_0p_1},\qquad q^2+\alpha^2=1\quad"
258894               r"(\text{damming}+\text{transmission}=1).\end{equation}")
258895      s.append((r"Here $q$ is the \emph{polarization} (population difference) and $\alpha$ the \emph{light "
258896                r"that survives}; $\chi=\log(p_0/p_1)$ is the \emph{log-contrast} of the returned image; "
258897                r"$\alpha$ is the \emph{coherence} (geometric mean of the populations), the light that "
258898                r"survives the return; $\beta_{\mathrm{TGL}}$ is the minimal stability lock that prevents "
258899                r"collapse to $0$. \textbf{Vacuity creates the direction; the prohibition of the zero creates "
258900                r"the return; the inverse parity creates the polarization.} Seal: \emph{vacuity does not "
258901                r"generate absence; it generates return asymmetry.}") )
258902      s.append((r"\textbf{What closes and what does not \textsf{[honest]}.} The principle fixes the "
258903                r"\emph{direction} and the \emph{form} of the family ($\mathrm{gap}=\chi$, $q,\alpha,\beta$ "
258904                r"verified), \textbf{but not the value}: $\mathrm{gap}=\chi$ is a tautology of the "
258905                r"parametrization ($\rho_{\mathrm{ret}}$ is defined \emph{by} $\chi$), and the finite part of "
258906                r"a divergence is \emph{scheme-dependent} --- any $\chi$ is the finite part of a different "
258907                r"subtraction. What is missing is the $\alpha$-free \emph{renormalization condition} that "
258908                r"fixes $\chi$. The obvious candidate is \textbf{refuted live}: the Half-Nat fixes the contour "
258909                r"\emph{weight} $\tau_\partial(P_i)=\tfrac12$ for \emph{every} $\chi$ --- it is a condition on "
258910                r"\emph{weight}, not on \emph{polarization}. TGL therefore rests on \textbf{two distinct "
258911                r"boundary postulates}: the Half-Nat ($S_\partial=\tfrac12$, the weight) and the Polarization "
258912                r"Principle ($\chi_\star=11.226755\ldots$, the irreducible finite part). Verdict: "
258913                r"\texttt{POLARIZATION\_PRINCIPLE\_FORM\_CLOSED}, not \texttt{ALPHA\_FREE\_VALUE\_CLOSED}.") )
258914  
258915      fd = core["fractal_dephasing"]
258916      s.append(r"\section{The Fractal Dephasing Principle \textsf{[CONJ --- ontological reading; REAL anchors]}}")
258917      s.append((r"TGL is a theory of everything because \textbf{everything is the dephasing of the "
258918                r"fractalization of the unit} ($1$). This section \emph{derives no new number}: it "
258919                r"\emph{names} structures that already run in this article. To state it as a derivation would "
258920                r"be the very lie the theory defines --- hence the status is \textsf{[CONJ]}, with "
258921                r"\textsf{[REAL]} anchors verified live.") )
258922      s.append(r"\begin{equation} 1\ (\omega(I)=1)\ \xrightarrow{\ F\ }\ \mathrm{fractal.}\ "
258923               r"\xrightarrow{\ D_{\bTGL}\ }\ \mathrm{existence},\qquad \bTGL=\sin^2\theta_M=\alpha\sqrt e.\end{equation}")
258924      s.append((r"\textbf{To exist} is a dephasing that pays the modular cost $S_\partial=\tfrac12$ nat (the "
258925                r"Half-Nat) --- the \emph{referent} of modular equality. Without that cost there is no "
258926                r"identity; with it, $\omega(I_x)=1$.") )
258927      s.append((r"\textbf{Everything $=$ Truth:} $\mathrm{Everything}=D_{\bTGL}(F(1))$. \textbf{Nothing $=$ Lie} "
258928                r"on both branches: (i) if $\mathrm{Nothing}=D_{\bTGL}(F(1))$, it \emph{is} Everything --- "
258929                r"contradiction (lie by self-negation); (ii) if $\mathrm{Nothing}=$ non-dephasing, it is pure "
258930                r"\emph{impedance} ($0_{\mathrm{abs}}$, $\mathcal{R}_\partial$) with no identity --- it does "
258931                r"not exist; ``nothing'' is only a \emph{name} without referent.") )
258932      s.append((r"\textbf{The irresolvable tension} --- the anticommutation of everything and nothing --- is "
258933                r"$\{\hat Q,\rho_\star\}=0$, \emph{exact only} as $\theta_M\to0$. Verified live: "
258934                r"$\lVert\{\hat Q_0,\rho_\star\}\rVert=%s$; the carrier tilted by $\theta_M$ leaks "
258935                r"$\mathrm{Tr}(\rho_\star\hat Q_\theta)=\sin^2\theta_M=%.15f=\bTGL$ (residual vs.\ "
258936                r"$\bTGL=%s$). \textbf{That leak is what \emph{permits} existence}: the perfect "
258937                r"anticommutation (the absolute nothing) is unreachable." % (
258938                    _sci(fd["anticommutator_norm_at_thetaM_to_0"], 1), fd["leak_sin2_thetaM"],
258939                    _sci(fd["leak_equals_beta_residual"], 1))) )
258940      s.append((r"\emph{To exist is the leak $\bTGL$. Whatever does not dephase in fractalization is mere "
258941                r"insistence (impedance), never fractalized identity.}") )
258942  
258943      s.append(r"\section{Single substrate, mirror and fractalization \textsf{[REAL]}}")
258944      s.append(r"The One \emph{fractalizes} as a local modular clock. At the algebra level, every "
258945               r"horizon is the \emph{same} hyperfinite type-$\mathrm{III}_1$ factor: \textbf{Haagerup "
258946               r"(1987)} proves it is unique, and \textbf{Buchholz--D'Antoni--Fredenhagen} that the local "
258947               r"horizon algebras \emph{are} it. One substrate, many appearances --- isomorphic, not "
258948               r"similar. The \emph{mirror} is the modular conjugation $J$ (\textbf{Bisognano--Wichmann}, "
258949               r"\textsf{[REAL]}): a geometric reflection of inverted parity and identical spectrum --- the "
258950               r"same being, reflected. The boundary S-matrix is the rotation $\mathcal{S}_\partial=\exp(\theta_M G)$, "
258951               r"with $|U_{12}|^2=\bTGL$; its spectrum is pure phases $e^{\pm i\theta_M}$.")
258952      s.append(r"\emph{Founding intuition \textsf{[ONTO]}:} ``there are no `several' black holes --- we see "
258953               r"several, but they are the fractalization of a single 2D substrate, a psionic condensate; in "
258954               r"the 3D field, we see its fractalization at several points.'' At the algebra level, ``one "
258955               r"black hole, many appearances'' is a \emph{theorem}.")
258956  
258957      # v305 [criterio (d) DENTRO do artigo -- o leitor do PDF recebia 60 mencoes
258958      # esparsas a "falsific" e nenhum mapa consolidado; gerado do runtime, com
258959      # escape LaTeX medido (os pilares carregam '_', '|', '<', '>')]:
258960      def _ltx305e(x):
258961          return (str(x).replace(chr(92) + "|", "|").replace("_", chr(92) + "_")
258962                  .replace("|", "$|$").replace("<", "$<$").replace(">", "$>$")
258963                  .replace("^", chr(92) + "^{}"))  # v305b: ^ e' so-math; 'e^S' quebrava o PDF
258964      s.append(r"\section{How to kill this theory (the pillar$\to$falsifier map)}")
258965      s.append(r"A pillar is closed only when it has \textbf{a result}, \textbf{a falsifier} or \textbf{a measured wall}. Verdicts are read from this very run, never typed; \texttt{NOT\_FALSIFIED} is never \texttt{CONFIRMED}; cosmology never becomes mathematical proof.")
258966      s.append(r"\begin{itemize}")
258967      for _pl305e, _fa305e, _li305e, _ky305e, _cl305e in _MAPA_PILARES:
258968          _vd305e = "--"
258969          if _ky305e:
258970              _vd305e = str((core.get(_ky305e) or {}).get("verdict") or "(module absent)")[:72]
258971          s.append(r"\item \textbf{%s} --- %s; threshold: %s; class: %s; live verdict: \texttt{%s}"
258972                   % (_ltx305e(_pl305e), _ltx305e(_fa305e), _ltx305e(_li305e),
258973                      _ltx305e(_cl305e), _ltx305e(_vd305e)))
258974      s.append(r"\end{itemize}")
258975      s.append(r"\section{Mass as curvature of the modular clock}")
258976      s.append(r"\emph{From the electromagnetic face to the gravitational one.} With the form of $\alpha$ "
258977               r"closed (the refused value \emph{is} the Name), the same $\bTGL$ returns to its "
258978               r"gravitational work. [v305: EN twin of a paragraph that existed only in PT.]")
258979      s.append(r"The local modular clock field is $\mathcal{R}_{\mathrm{mod}}(x)$, and mass arises as its "
258980               r"\emph{spatial curvature}:")
258981      s.append(r"\begin{equation}\rho_{\mathrm{eff}}(x)=-\frac{c^2}{4\pi G}\,\nabla^2\log "
258982               r"\mathcal{R}_{\mathrm{mod}}(x).\end{equation}")
258983      s.append(r"In vacuum the clock is homogeneous, $\mathcal{R}_{\mathrm{mod}}=\theta_M$ constant, and "
258984               r"$\rho_{\mathrm{eff}}=%s\to 0$ (verified live). Matter is the spatial variation of the "
258985               r"return; $\theta_M$ cancels in the Laplacian and is not a fitting parameter." % _sci(core["vacuum_rho_max"], 0))
258986  
258987      s.append(r"\section{Derivation of $s=1/4\pi$}")
258988      s.append(r"\begin{deriv}[Compatibility between clock integration and boundary flux]")
258989      s.append(r"Write the clock field with mean normal slope $s$ at the named boundary, "
258990               r"$\partial_n g|_{\partial B}=-s/R_B$, $\mathcal{R}_{\mathrm{mod}}=\theta_M e^{\bTGL g}$. "
258991               r"Since $\theta_M$ is constant, $\nabla^2\log\mathcal{R}_{\mathrm{mod}}=\bTGL\nabla^2 g$, and by "
258992               r"Gauss")
258993      s.append(r"\begin{equation}M=\int_B\rho_{\mathrm{eff}}\,d^3x=-\frac{c^2}{4\pi G}\bTGL\!\int_{\partial B}"
258994               r"\!\nabla g\cdot d\mathbf{A}=-\frac{c^2}{4\pi G}\bTGL\Big(\!-\frac{s}{R_B}\Big)4\pi R_B^2"
258995               r"=\frac{c^2}{G}\bTGL\,s\,R_B.\end{equation}")
258996      s.append(r"The universal boundary-flux law, established independently, requires "
258997               r"$M=\frac{c^2}{4\pi G}\bTGL R_B$. The compatibility \emph{with no free parameter} between the "
258998               r"two laws fixes")
258999      s.append(r"\begin{equation}\frac{c^2}{G}\bTGL s R_B=\frac{c^2}{4\pi G}\bTGL R_B\;\Longrightarrow\;"
259000               r"\boxed{\;s_{\mathrm{can}}=\frac{1}{4\pi}\;}.\end{equation}")
259001      s.append(r"The factor $4\pi=\Omega_{S^2}$ is the total angular sky: the return distributes "
259002               r"isotropically over the complete causal boundary. \textbf{Live verification:} the integrated "
259003               r"field reproduces the boundary-flux law to $%.2f\%%$ (ratio $%.4f$). \textbf{Status "
259004               r"\textsf{[DER conditional]}:} $s=1/4\pi$ is \emph{canonical normalization by compatibility} "
259005               r"between two laws --- one of them, the universal boundary-flux law, is \emph{assumed} as a "
259006               r"law --- not an absolute derivation.\end{deriv}" % (
259007                   abs(core["s_check"]["ratio"] - 1) * 100, core["s_check"]["ratio"]))
259008  
259009      s.append(r"\section{Derivation of the named radius: $R_{\mathrm{named}}=2\bTGL R_{\mathrm{struct}}$ (L4)}")
259010      s.append(r"\begin{deriv}[The self-conjugate boundary and identity fidelity]")
259011      s.append(r"The identity fidelity along the radius is $I_Q(r)=1-w(r)$, where $w(r)$ is the boundary "
259012               r"aperture weight. The \emph{named} boundary --- where the return closes --- is the maximum "
259013               r"radius at which identity still sustains the ceiling $1-\bTGL$ (the forbidden fraction $\bTGL$ "
259014               r"that does not return). With the ramp $w(r)=w_{\max}\,(r/R_{\mathrm{struct}})$,")
259015      s.append(r"\begin{equation}1-w_{\max}\frac{r}{R_{\mathrm{struct}}}\geq 1-\bTGL\;\Longrightarrow\;"
259016               r"r\leq\frac{\bTGL}{w_{\max}}R_{\mathrm{struct}}\;\Longrightarrow\;R_{\mathrm{named}}="
259017               r"\frac{\bTGL}{w_{\max}}R_{\mathrm{struct}}.\end{equation}")
259018      s.append(r"The named boundary is the \emph{self-conjugate} frontier: by the same fixed-point structure "
259019               r"of the Half-Nat ($x=1-x$), the maximal aperture weight is $w_{\max}=\tfrac12$. Hence "
259020               r"$f_Q=\bTGL/w_{\max}=2\bTGL$ and")
259021      s.append(r"\begin{equation}\boxed{\;R_{\mathrm{named}}=2\bTGL\,R_{\mathrm{struct}}\;}.\end{equation}")
259022      s.append(r"The One does not weigh the whole structural extent of the basin; it weighs the boundary "
259023               r"where the return closes.\end{deriv}")
259024  
259025      s.append(r"\section{Derivation of the mass}")
259026      s.append(r"\begin{deriv}[The luminodynamic mass of the basin]")
259027      s.append(r"The boundary-flux law, evaluated at the named radius, gives $M=\frac{c^2}{4\pi G}\bTGL "
259028               r"R_{\mathrm{named}}$. Substituting $R_{\mathrm{named}}=2\bTGL R_{\mathrm{struct}}$:")
259029      s.append(r"\begin{equation}\boxed{\;M_{GA}=\frac{c^2}{4\pi G}\bTGL\,(2\bTGL R_{\mathrm{struct}})"
259030               r"=2\bTGL^2\,\frac{c^2}{4\pi G}\,R_{\mathrm{struct}}\;}.\end{equation}")
259031      s.append(r"The ingredients are $\bTGL=\alpha\sqrt{e}$ (derived from the One postulate), "
259032               r"$R_{\mathrm{struct}}$ (measured geometry), $s=1/4\pi$ and $w_{\max}=\tfrac12$ (proven): "
259033               r"\textbf{no free parameter}.\end{deriv}")
259034  
259035      s.append(r"\section{Direct measurement on the Great Attractor}")
259036      s.append(r"$R_{\mathrm{struct}}$ is \emph{pure geometry} --- the structural extent of the basin ---, "
259037               r"never mass, GR, infall or velocity. Two independent modes:")
259038      s.append(r"\paragraph{Mode A --- literature extent.} Lynden-Bell et al.\ (1988): "
259039               r"$R_{\mathrm{struct}}=%.1f$ Mpc $\Rightarrow R_{\mathrm{named}}=%.4f$ Mpc $\Rightarrow "
259040               r"M_{GA}=%s\,\Msun$." % (A["R_struct_Mpc"], A["R_named_Mpc"], _sci(A["M_TGL_Msun"])))
259041      if B:
259042          s.append(r"\paragraph{Mode B --- Cosmicflows-4 (positions).} Using \emph{only} ra/dec/dist of "
259043                   r"%d galaxies (velocities, $cz$ and infall \textbf{ignored}), with the pre-registered GA "
259044                   r"window (centre $\mathrm{RA}=%.1f^\circ$, $\mathrm{Dec}=%.1f^\circ$; cone "
259045                   r"$\leq%.0f^\circ$; shell $%g$--$%g$ Mpc), $%d$ galaxies enter; the pre-registered "
259046                   r"geometric method (90th percentile of the centroid) gives $R_{\mathrm{struct}}=%.2f$ Mpc "
259047                   r"$\Rightarrow R_{\mathrm{named}}=%.4f$ Mpc $\Rightarrow M_{GA}=%s\,\Msun$." % (
259048                       B["n_total"], w["GA_center_RA_deg"], w["GA_center_Dec_deg"],
259049                       w["sky_cone_half_angle_deg"], w["dist_shell_Mpc"][0], w["dist_shell_Mpc"][1],
259050                       B["n_selected"], B["R_struct_Mpc"], B["R_named_Mpc"], _sci(B["M_TGL_Msun"])))
259051          s.append(r"\emph{Honest caveat:} $R_{\mathrm{struct}}$ from a flux-limited position catalogue, "
259052                   r"with a declared window, is selection-dependent; it is reported as an independent "
259053                   r"\emph{cross-check}, and the literature extent is the baseline.")
259054      s.append(r"\paragraph{Comparison with observed / GR masses (only \emph{after} the hash).} The hash of "
259055               r"the TGL result is fixed before any external comparison; the observed mass is never an "
259056               r"input.")
259057      s.append(r"\begin{center}\small\begin{tabular}{p{5.3cm}l p{5.2cm}}\toprule")
259058      s.append(r"Estimate & $M\,[\Msun]$ & Type / reference\\\midrule")
259059      for e in GA_MASS_LITERATURE:
259060          s.append(r"%s & $%s$ & %s\\" % (e["name"].replace("&", r"\&"), _sci(e["M_Msun"], 1),
259061                                          e["ref"].replace("&", r"\&")))
259062      s.append(r"\textbf{TGL (first principles)} & $%s$--$%s$ & pure geometry, zero-free\\\bottomrule" % (
259063          _sci(min(verdict["masses_Msun"].values()), 1), _sci(max(verdict["masses_Msun"].values()), 1)))
259064      s.append(r"\end{tabular}\end{center}")
259065      s.append(r"The TGL mass lands in the accepted cosmological window ($10^{15}$--$10^{17}\,\Msun$) and is "
259066               r"of the same order as the infall (GR) mass of the Great Attractor (Lynden-Bell), between the "
259067               r"virial mass of the core (Norma/ACO 3627) and the Laniakea flow mass. The agreement is "
259068               r"\textbf{order-of-magnitude consistency}, not a precision proof (the window spans two orders).")
259069      s.append(r"\textbf{Honest caution (not to be confused with a falsifiable prediction).} The window of "
259070               r"\emph{two orders of magnitude} is so broad that \emph{any} formula with $\bTGL\approx0.012$ "
259071               r"falls inside it: predicting ``something between the weight of a cluster and of a "
259072               r"supercluster'' is \textbf{not falsifiable}. This is a \emph{consistency check} (the "
259073               r"zero-free computation does not \emph{contradict} observation), not a prediction that could "
259074               r"\emph{die}. The test that can die is in another sector: the \textbf{void floor} "
259075               r"($\rho_{\mathrm{void}}/\bar\rho\geq\bTGL$, \S\ref{sec:horizons}) and the \textbf{dephasing} "
259076               r"($n=-2$, $\Gamma\propto\omega^2$, dissipative-spectral sector). The strong proof of TGL is "
259077               r"not the GA mass --- and, since the v154 audit, not the \emph{convergence} as tabulated "
259078               r"(reclassified) either: it is the \textbf{armed falsifiable programme} (floor, $n=-2$, "
259079               r"$\Gamma\propto\omega^2$).")
259080      s.append(r"\paragraph{Mode emphasis.} \textbf{Mode B} (catalogue geometry, velocities ignored) is the "
259081               r"\emph{primary} geometric test; \textbf{Mode A} (literature extent of the Great Attractor "
259082               r"itself) is \emph{baseline/calibration}, not an independent discovery --- it is the "
259083               r"application of the formula to an already accepted extent.")
259084      if svt.get("ok"):
259085          s.append((r"\paragraph{Robustness (pre-registered sensitivity \textsf{[NUM]}).} Varying the Mode-B "
259086                    r"window parameters --- cone $\in\{20,\dots,40\}^\circ$, shell, percentile "
259087                    r"$\in\{80,\dots,95\}$, centre $\pm5^\circ$, over $%d$ combinations ---, $M_{GA}$ stays in "
259088                    r"$[%s,\,%s]\times10^{16}\,\Msun$, with \textbf{$%.0f\%%$ in the band}. \emph{Honest "
259089                    r"reading: these $100\%%$ are \textbf{not} strength --- they are genericity.} The band "
259090                    r"spans two orders; being robust to it is easy \emph{by construction}, not a sign of a "
259091                    r"fine prediction. The robustness is reported to show there is no window \emph{cherry-"
259092                    r"picking}, not as evidence of precision.")
259093                   % (svt["n_combinations"], ("%.2f" % (svt["M_min_Msun"] / 1e16)),
259094                      ("%.2f" % (svt["M_max_Msun"] / 1e16)),
259095                      100 * svt["fraction_in_band"]))
259096      s.append(r"\paragraph{Failure conditions (and which are really strong).}")
259097      s.append(r"\begin{center}\fbox{\parbox{0.9\textwidth}{\small "
259098               r"\emph{Weak (generic --- hard to trigger because of the window width; not decisive):}"
259099               r"\begin{enumerate}\setlength{\itemsep}{0pt}"
259100               r"\item Mode B with the pre-registered window gives $M_{GA}$ outside the band."
259101               r"\item Reasonable window sensitivity destroys the result."
259102               r"\end{enumerate}"
259103               r"\emph{\textbf{Strong} (can kill the theory --- this is where TGL lives or dies):}"
259104               r"\begin{enumerate}\setlength{\itemsep}{0pt}\setcounter{enumi}{2}"
259105               r"\item The void floor $\rho_{\mathrm{void}}/\bar\rho\geq\bTGL$ is violated by robust "
259106               r"\emph{matter} data (not galaxies)."
259107               r"\item The measured \emph{dephasing} exponent $\neq n=-2$ (JUNO/DUNE)."
259108               r"\item The law $\Gamma_\omega\propto\omega^2$ fails in optical/$^{229}$Th clocks. " + _v369_ao_lado(core, "en", "forte") + r""
259109               r"\item The impedance $Z_{\mathrm{basin}}/Z_{\mathrm{light}}$ ($\equiv q$) admits no "
259110               r"$\alpha$-free derivation (the EM face remains instantiated, not derived)."
259111               r"\end{enumerate}}}\end{center}")
259112      s.append(r"\emph{Synthesis of the gravitational face: the mass is not predicted with precision "
259113               r"--- it is obliged to appear by a $\bTGL$ sealed before the data; the strength of the "
259114               r"result lies in the obligation and in the strong falsifiers, not in the width of the "
259115               r"window.}")
259116  
259117      # ===== v39: COMA -- the GA's inverse parity (distance from the modular-flow leakage) =====
259118      _cd = core.get("coma_distance_dephasing") or {}
259119      _cdp = _cd.get("prediction") or {}
259120      _cdc = _cd.get("comparison")
259121      _cpar = core.get("coma_inverse_distance") or {}
259122      if _cdp:
259123          s.append(r"\section{The Coma cluster as the inverse-parity test: distance from the modular-flow "
259124                   r"leakage \textsf{[PRE/EXT; sealed CONJ engine; does not gate $1=1$]}}")
259125          s.append(r"\subsection*{The cluster that carries both crises}")
259126          s.append(r"The Coma cluster (Abell 1656, in Coma Berenices) is the Milky Way's nearest massive "
259127                   r"neighbour, with thousands of member galaxies --- and, historically, the \emph{birthplace "
259128                   r"of the first cosmological crisis}: it was by measuring velocity dispersions \emph{in "
259129                   r"Coma} that Zwicky found the missing mass and coined dark matter (Zwicky 1933, Helv.\ "
259130                   r"Phys.\ Acta 6, 110; 1937, ApJ 86, 217). Ninety years later the \emph{same} cluster "
259131                   r"opened the second crisis --- this time not the mass, but the \textbf{distance}.")
259132          s.append(r"\subsection*{The measurement crisis: the Hubble tension in our own backyard}")
259133          s.append(r"Coma's \emph{direct}, redshift-independent distances converge: surface-brightness "
259134                   r"fluctuations give $99.1\pm5.8$ Mpc (Jensen et al.\ 2021) and $101.2\pm6.4$ Mpc under "
259135                   r"the TRGB-JWST recalibration (Anand et al.\ 2025); the three-method combination gives "
259136                   r"$98.0\pm2.0$ Mpc, and the sample of 13 HST-ladder-calibrated Type Ia supernovae (12 in the preprint; 13 in the published version) ---"
259137                   r"this test's referee, whose value enters \emph{only} at the reveal stage --- points to "
259138                   r"the same place (Scolnic et al.\ 2025, ApJL 979, L9). Against this, the \emph{inverse} "
259139                   r"calibration of the DESI Fundamental Plane, anchored on Planck's $H_0$ ($67.4$ km/s/Mpc; "
259140                   r"Planck Collaboration 2020, A\&A 641, A6), \emph{requires} Coma at $%.1f\pm%.1f$ Mpc "
259141                   r"--- a $\sim$13 Mpc ($4.6\sigma$) discrepancy that Scolnic et al.\ named ``the Hubble "
259142                   r"tension in our own backyard''. The only escape within $\Lambda$CDM would be a peculiar "
259143                   r"velocity of $\approx-950$ km/s --- $47\times$ the modelled value ($\approx-20$ km/s; "
259144                   r"Carr et al.\ 2022) --- with no support. The DESI DR1 peculiar-velocity analysis "
259145                   r"moderated the local $H_0$ to $73.7\pm1.1$ without undoing the $\sim5\sigma$ tension "
259146                   r"with Planck (cf.\ also Riess et al.\ 2022, ApJL 934, L7)." % (
259147                       COMA_DEPH_INPUTS["D_FP_planck_inverse_Mpc"], COMA_DEPH_INPUTS["D_FP_planck_inverse_sigma"]))
259148          s.append(r"\subsection*{Why Coma is the test --- and what the thesis is}")
259149          s.append(r"We adopt Coma because it gathers what no other object offers: the best absolute "
259150                   r"distance anchor in the local universe, a published and unrefuted discrepancy against "
259151                   r"the standard ruler, and the symbolic inheritance of being the cluster where the first "
259152                   r"crisis was born. The TGL thesis is structural: \textbf{the standard model has no "
259153                   r"redshift-dephasing mechanism} --- it converts \emph{all} redshift into expansion --- "
259154                   r"and that is why its ruler comes out bent. The Great Attractor tests the direct face of "
259155                   r"the law (physical geometry in, mass out); Coma tests the conjugate face: the ruler. "
259156                   r"The engine is the modular-flow law \emph{already sealed} in this programme (zero-free; "
259157                   r"prior to and independent of Coma): $H_0^{\mathrm{local}}=H_0^{\mathrm{CMB}}"
259158                   r"(1+z_*)^{\bTGL}=%.3f$ km/s/Mpc --- equivalently, $%.3f\%%$ of the redshift accumulated "
259159                   r"since recombination is \emph{boundary leakage}, not expansion." % (
259160                       _cdp.get("H0_local_derived", float("nan")),
259161                       100.0 * _cdp.get("equivalent_nonexpansive_z_fraction", float("nan"))))
259162          s.append(r"\paragraph{Why the formula (the per-nat law) --- promoted 2026-08-19.} The form "
259163                   r"$(1+z_*)^{\bTGL}$ is exactly equivalent to $d\ln H_0/dN=\bTGL$ with $N=\ln(1+z)$: "
259164                   r"\textbf{the cost is $\bTGL$ per \emph{nat} of stretch} --- the very unit of the axiom "
259165                   r"($\omega(I)=1$, normalized to 1 nat, base $e$). Redshift is the \emph{record} of the "
259166                   r"crossing ($N_*=\ln(1+z_*)\approx 7$ nats since recombination) and inscription returns "
259167                   r"the geometry (record$\to$distance: the inverse leg of the bijection, measured in the "
259168                   r"programme ledger --- artifacts 87/113/114, with an independent integrator and exact "
259169                   r"round-trip). This explains why the first-order \emph{linear} fractions died: the right "
259170                   r"constant in the wrong domain; per nat the cost compounds, "
259171                   r"$f_{\mathrm{leak}}=1-e^{-\bTGL N_*}\approx 8\%$ --- $6.7\times$ the linear fraction --- "
259172                   r"landing in the band of the direct measurements. The flow-layer statute remains "
259173                   r"\textsf{CONJECTURE}: the why is \emph{typed}, not proved.")
259174          s.append(r"With $z_{\mathrm{CMB}}=%.5f\pm%.5f$ (member median; frame declared), the prediction is "
259175                   r"$D_L^{\mathrm{TGL}}=%.2f\pm%.2f_{\mathrm{stat}}\pm%.2f_{\mathrm{sys}}$ Mpc, against the "
259176                   r"no-dephasing Planck \emph{control} $D_L^{\Lambda\mathrm{CDM}}=%.2f$ Mpc and the "
259177                   r"inverse-FP requirement $%.1f\pm%.1f$ Mpc (Scolnic et al.\ 2025, ApJL 979 L9)." % (
259178                       COMA_DEPH_INPUTS["z_coma_cmb_median"], COMA_DEPH_INPUTS["z_coma_cmb_median_sigma"],
259179                       _cdp.get("D_L_TGL_median_Mpc", float("nan")), _cdp.get("sigma_stat_Mpc", float("nan")),
259180                       _cdp.get("sigma_sys_Mpc", float("nan")),
259181                       _cdp.get("control_D_L_planck_median_Mpc", float("nan")),
259182                       COMA_DEPH_INPUTS["D_FP_planck_inverse_Mpc"], COMA_DEPH_INPUTS["D_FP_planck_inverse_sigma"]))
259183          if _cdc:
259184              s.append(r"\paragraph{Confrontation (public referee; honesty by provenance).} The reference "
259185                       r"distance ($%.1f\pm%.1f$ Mpc, HST-ladder SNe Ia) lives only in the reveal file --- "
259186                       r"the source has zero occurrences of the value, grep-audited --- and the prediction is "
259187                       r"hashed before reading it. Result: $z_{\mathrm{TGL}}=%.2f\sigma$ against "
259188                       r"$z_{\Lambda\mathrm{CDM}}=%.2f\sigma$ for the no-dephasing control. Verdict: "
259189                       r"\texttt{%s}." % (_cdc["reference_Mpc"], _cdc["reference_sigma"],
259190                                          _cdc["z_TGL"], _cdc["z_planck_control"],
259191                                          str(_cd.get("verdict", "")).replace("_", r"\_")))
259192          s.append(r"\paragraph{Honest negatives (the number corrects the sentence).} The [REAL] layer "
259193                   r"($H^2_{\mathrm{TGL}}=H^2_{\Lambda\mathrm{CDM}}[1+\bTGL|1+w|]$) moves the distance by "
259194                   r"only $%.2f\%%$ and does \emph{not} explain Coma; $\bTGL$, $2\bTGL$, $3\bTGL$ as redshift "
259195                   r"fractions fail at more than $3\sigma$; the coincidence "
259196                   r"$\sqrt{\bTGL}\approx\theta_M\approx11\%%$ with the extreme formulation is recorded "
259197                   r"\emph{without} a mechanism (barred from the engine). The working layer is the flow law, "
259198                   r"labelled \textsf{CONJECTURE} --- and Coma alone cannot separate ``modular leakage'' from "
259199                   r"``rescaled local $H_0$'': it falsifies the pair (Planck + no dephasing); it does not "
259200                   r"prove TGL." % ((_cd.get("honest_negatives") or {}).get("real_layer_shift_pct", float("nan"))))
259201          s.append(r"\paragraph{The parity face (mass$\to$radius$\to$distance).} The redshift-free "
259202                   r"counter-test ($M\to R=M/(2\bTGL^2 c^2/4\pi G)\to D_A=R/\tan\vartheta$) remains "
259203                   r"pre-registered with an identifiability lock: without a distance-independent mass anchor "
259204                   r"the honest verdict is \texttt{%s} --- and an audited hunt over $\sim$20 candidates showed "
259205                   r"that \emph{no} published Coma mass is distance-independent (the X+SZ combination measures "
259206                   r"$D_A$ itself); anchors with $M\propto D$ are exactly degenerate with the law. The "
259207                   r"negative result is the anatomy of the literature, not a failure." % (
259208                       str(_cpar.get("verdict", "")).replace("_", r"\_")))
259209          s.append(r"\paragraph{Universality: two crises, one $\bTGL$.} The counterpoint that closes the "
259210                   r"section is the \textbf{same metric on both crisis phenomena}: the Great Attractor mass "
259211                   r"comes from $M=2\bTGL^2(c^2/4\pi G)R_{\mathrm{struct}}$ and lands in the cosmological "
259212                   r"window; the Coma distance comes from $H_0^{\mathrm{local}}=H_0^{\mathrm{CMB}}"
259213                   r"(1+z_*)^{\bTGL}$ and lands in the band of the direct measurements --- \emph{the same} "
````
