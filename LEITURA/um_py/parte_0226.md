<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 226 de 484 · reading edition, part 226 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 237.005 a 237.670 do um.py; bytes [40568358, 40643623) da fonte (o original exato desta faixa: `curl -L -r 40568358-40643622 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0225.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0227.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0226.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
237005               r"\textbf{What does not exist, stated as absence}: no constructed fermionic sector, no Clifford algebra, no spinor field, no \emph{vierbein}, no superselection and no derived charge value --- none of these is in the artefact; the program itself already names genuinely interacting matter with fermions and anomalies as a remainder [OPEN]. And the graviton of this theory is typed as the \emph{identity}, not as a propagating quantum: the shadow sentence therefore speaks of the shadow of an identity. "
237006               r"\textbf{The stone} (\texttt{TGLExt.SpinorObstruction}, %s of %s flags in this run): the obstruction the bench wrote in prose is now typed. If the action fixes the source and multiplies the target by a scalar $c\neq1$, then \emph{every} linear map intertwining the two actions is zero; the case $c=-1$ is the $2\pi$ turn --- integer spin against spin $\tfrac{1}{2}$ --- and the general $c\neq1$ case is a \emph{real scalar mismatch} ($c\in\mathbb{R}$, $c\neq1$; the stone lives over $\mathbb{R}$, where the only unitary phase besides $1$ is $-1$ --- ``charge phase'' was a mislabel; erratum v370, alongside). The intertwining hypothesis does work: without it a non-zero map exists, exhibited. Measured at run time: the space of intertwiners has dimension $%s$ for the $2\pi$ turn and $%s$ for the scalar mismatch $c=0.5$ (not a phase: $|c|\neq1$), against $%s$ of $%s$ in the control $c=1$. "
237007               r"\textbf{Scope, unveiled}: this forbids an \emph{intertwining linear projection}, and nothing more. It does not forbid fermionic emergence by collective, topological or non-linear construction; it does not say what the electron is; it constructs no electronic sector --- spinor, charge, Fermi statistics and mass remain [OPEN] --- and it moves no gate. The first constructible step has a name: a $\mathbb{Z}_2$-graded sector, where the $-1$ of the turn stops being an obstacle and becomes structure. "
237008               r"\textbf{Statuses}: the question is the operator's, recorded verbatim; the measurement of what the program asserts is [REAL]; the shadow sentence remains [ONTO]; the obstruction is [KERNEL], with its scope stated; the electronic sector is [OPEN]."
237009               % (_n8(_so8) + (str(_so8.get("intertwiner_dim_2pi")), str(_so8.get("intertwiner_dim_charge")),
237010                               str(_so8.get("intertwiner_dim_control_c_equal_one")), str(_so8.get("intertwiner_space_total")))))
237011      # v369 [BESIDE]: the clock test -- the power gate and the hashed record (NOT BLIND); words, NAMES and numbers READ from this run's core
237012      _ck9 = core.get("clock_test_result_v369") or {}; _p19 = _ck9.get("P1") or {}; _p29 = _ck9.get("P2") or {}
237013      _al9 = _ck9.get("tau_star_alternatives") or {}; _rq9 = _ck9.get("five_sigma_requirement") or {}; _rl9 = _ck9.get("root_law") or {}
237014      _lp9 = (_ck9.get("lpi_conditional") or {}).get("sigmas_range_if_order_beta") or []
237015      _f9 = lambda x, d=1: ("%." + str(d) + "f") % x if isinstance(x, float) and math.isfinite(x) else "n/a"
237016      _e9 = lambda x: ((r"%s\times10^{%d}" % ("%.1f" % (x / 10.0 ** math.floor(math.log10(x))), int(math.floor(math.log10(x)))))
237017                       if isinstance(x, float) and math.isfinite(x) and x > 0 else "n/a")
237018      _v9 = str(_ck9.get("verdict") or "")
237019      if not _ck9 or _v9.startswith("TGL_CLOCKS_V1_NOT_SEALED"):
237020          s.append(r"\paragraph*{Beside (v369, 19/09/2026) --- the clock test.} The hash-registered clock rite did not seal in this run: \texttt{%s}. None of its numbers is asserted here."
237021                   % (_v9.replace("_", r"\_") or "module absent"))
237022      else:
237023          _th9 = [r for r in (_p19.get("platforms") or []) if str(r.get("species", "")).startswith("229Th")]
237024          _thk = sorted(r.get("Gamma_central_per_s", float("nan")) / math.pi / 1e3 for r in _th9)
237025          _w19 = {"P1_NOT_FALSIFIED_UNDERPOWERED": "not falsified and underpowered",
237026                  "P1_POWERED": "with five-sigma power --- a statement of power, not of result: detecting or falsifying through the excess over the floor requires a dated amendment",
237027                  "P1_FALSIFIED_IN_READING": "falsified in this reading"}.get(_p19.get("verdict"), "without a verdict in this run")
237028          _pv9 = _p29.get("verdict")
237029          if _pv9 == "P2_EXCLUDED_IN_READING":
237030              _w29 = (r"\emph{excluded}: the total strain noise LIGO measures sits about $%s$ times below, in amplitude (median), what this reading would require, in $%s$ of $%s$ series of the program's own cache, with a $%s$ per cent calibration margin (undoing it would need error bars at least $%s$ times larger); in this reading the median series, with the calibration margin, would bound $\tau_\star\le %s$ Planck times. "
237031                      r"The exclusion holds for arms whose noise is coherent along the mode and independent between the two arms (correlation below about 0.98); collective supermodes and a global time are blind to it, and a local noise with correlation length $\ell$ would only be excluded between about 13 m and $2\times10^{4}$--$2\times10^{5}$ m (heuristic model) [DERIVED]. "
237032                      r"This reading applies Milburn's form to each mode (a local generalization, of Diósi's 2005 kind; Milburn's holds for the total Hamiltonian) and contradicts the $n=-2$ that the program itself uses for neutrinos: with the total energy of the mode it gives $n=+2$, already excluded by Super-Kamiokande by about 6 orders [DERIVED] --- the reading LIGO excludes is not the one the TGL uses there. The structure of the test (global invisible, local testable) is [KNOWN] (Simon and Jaksch, 2004)"
237033                      % (_f9(_p29.get("ratio_asd_median")), str(_p29.get("n_excluded", "n/a")), str(_p29.get("n_series", "n/a")),
237034                         ("%d" % round(100.0 * _p29["cal_amplitude"])) if isinstance(_p29.get("cal_amplitude"), float) else "n/a",
237035                         _f9(_p29.get("min_err_factor_to_undo_exclusion")), _f9(_p29.get("tau_star_bound_if_reading_in_tP"), 3)))
237036          elif _pv9 == "P2_NOT_EXCLUDED":
237037              _w29 = r"not excluded in this run ($%s$ of $%s$ series above the prediction)" % (str(_p29.get("n_excluded", "n/a")), str(_p29.get("n_series", "n/a")))
237038          elif _pv9 == "P2_AWAITING_DATA":
237039              _w29 = r"awaits the data: the GWOSC strain (a file of about 111 MB) is not in this run's cache --- the public mirror does not carry it"
237040          elif _pv9 == "P2_INJECTION_FAILED":
237041              _ij9 = _p29.get("injection") or {}
237042              _w29 = (r"not sealed in this run: the control injection (white noise added to the median series) came back at $%s$ of the injected, outside the $%s$ per cent tolerance --- no word about exclusion is asserted"
237043                      % (_f9(_ij9.get("recovered_over_injected"), 2), ("%d" % round(100.0 * _ij9["tol"])) if isinstance(_ij9.get("tol"), float) else "n/a"))
237044          elif _pv9 == "P2_INPUT_INTEGRITY_FAILED" and _p29.get("error"):
237045              _w29 = r"refused: reading the cache failed (the error is in this run's JSON)"
237046          elif _pv9 == "P2_INPUT_INTEGRITY_FAILED":
237047              _w29 = r"refused on integrity: the cache file does not match the registered sha256 pin"
237048          else:
237049              _w29 = r"without a verdict in this run"
237050          _ex9 = ("are already excluded" if (_al9.get("unruh_g_excluded") and _al9.get("GM_earth_excluded")) else "are not excluded in this run")
237051          _gm9 = ("is invisible" if _al9.get("Gm_atom_invisible") else "is not invisible in this run")
237052          _rx9 = ("is already excluded" if (_rl9.get("kbar_zero_excluded") and _rl9.get("kbar_rest_mass_excluded")) else "is not excluded in this run")
237053          _pl9 = {r.get("id"): r for r in (_p19.get("platforms") or [])}
237054          _b59 = _p19.get("best_5sigma_detect"); _bc9 = _p19.get("best_clock_95"); _bm9 = _p19.get("best_matter"); _bt9 = _p19.get("tau_star_bound_best_platform")
237055          if _b59 and _b59 == _bc9:
237056              _al1 = (r"in the best clock with a verified error bar (%s, coherence of $%s$ s), at least $%s$ orders of magnitude are missing to see the law at five standard deviations (with the most favourable published resolution), and that clock's 95 per cent bound stands $%s$ orders away"
237057                      % (_v369_nome(_p19, _bc9, "en"), _f9(_p19.get("best_clock_95_T_s"), 0), _f9(_p19.get("clock_5sigma_deficit_orders")), _f9(_p19.get("best_clock_95_deficit_orders"))))
237058          else:
237059              _al1 = (r"to see the law at five standard deviations, on the platform with the best published resolution (%s), at least $%s$ orders of magnitude are missing; among clocks with a verified error bar, the best 95 per cent bound (%s, coherence of $%s$ s) stands $%s$ orders away"
237060                      % (_v369_nome(_p19, _b59, "en"), _f9(_p19.get("clock_5sigma_deficit_orders")), _v369_nome(_p19, _bc9, "en"), _f9(_p19.get("best_clock_95_T_s"), 0), _f9(_p19.get("best_clock_95_deficit_orders"))))
237061          _cb9 = _p19.get("best_clock_95_deficit_orders")
237062          _nm9 = [r for r in (_p19.get("platforms") or []) if r.get("clock") and r.get("bound_kind") == "NOMINAL" and r.get("input_consistent")
237063                  and isinstance(_cb9, float) and r.get("deficit_orders_bound", float("inf")) < _cb9]
237064          _al2 = "".join(r" (%s, with $%s$ s and no published error bar, would give $%s$, nominal bound)" % (_v369_nome(_p19, r["id"], "en"), _f9(r.get("T_s"), 0), _f9(r.get("deficit_orders_bound"))) for r in _nm9)
237065          s.append(r"\paragraph*{Beside (v369, 19/09/2026) --- the clock test: the power gate and the hashed record (not blind).} "
237066                   r"The operator asked for the clock test, expecting that today's framework would reach five standard deviations [INPUT]. The power gate came before the record: the experimental reach was rechecked with source and date, and the framework --- program, kernel and archive --- was swept for any change of magnitude or of observable. "
237067                   r"\textbf{The law}: $\Gamma_\omega=\tfrac12\bTGL\tau_\star\omega^2$ is, in form, Milburn's intrinsic decoherence, with time scale $\bTGL\tau_\star=%s$ s (the inverse of Milburn's rate). "
237068                   r"\textbf{Today's reach}: %s%s; in the thorium nuclear clock, whose line is between $%s$ and $%s$ kHz wide today, the bound stands $%s$ orders away --- the v200's $%s$ orders were the projection of a coherence thorium does not have yet. Among all platforms, the one with the largest reach for an $\omega^2$ law is %s, at $%s$ orders (%s). Read the other way, in the per-particle reading the data bound the scale: from clocks, $\tau_\star\le %s$ Planck times (95 per cent bound); from the platform with the largest reach (%s), $\tau_\star\le %s$ (%s). Five standard deviations with today's clock would require superposing states at least about $%s$ MeV apart. "
237069                   r"\textbf{The framework does not change the magnitude}: in the declared sweep (program text, kernel modules and indexed archive), nothing derives $\tau_\star$; the kernel carries an abstract no-go --- no positive quantity is invariant under every rescaling [REAL] ---, which, applied to the modular spectrum [KNOWN, Connes, outside the kernel], says that the gap $\kappa$ does not come from the ambient scale; extending it to $\tau_\star$ is analogy [DERIVED], and the module itself warns that a principle on a finite face remains allowed and that the tension between $\kappa>0$ and type III$_1$ is [OPEN] --- the no-go does not close the search. The only factor in the archive that touches the magnitude, $(K/K_\star)^{\bTGL}$ of Article A (with $K_\star$ unvalued, [INPUT]), can only lower it; the linear reading $\bTGL\cdot$gap of a kernel docstring would give $\Gamma=\bTGL\omega$, already excluded by clocks. The alternative $\tau_\star=t_P/\bTGL$ still stands $%s$ orders from a five-sigma detection in the best clock (and $%s$ from the %s of %s); in the per-particle reading, the Unruh scale with terrestrial $g$ and $GM_\oplus/c^3$ %s, and $GM/c^3$ with the mass of the atom %s; the root law, in the module's own units and read with the levels of an atom, %s by strontium, and it only reproduces the canonical law with the mean level at one quarter of the Planck energy, a choice the program does not derive [INPUT]. "
237070                   r"\textbf{What depends on the partition}: the law does not say to which system it applies. Asked, the operator pointed to the research database of the auxiliary session. There, ``vacuum=dephasing'' is the operator's sentence [INPUT/ONTO], with two mathematical realizations --- the full spectral pinching, relative to the state, with a stationary image, and a partial one that preserves motion ---; the physical identification stays [OPEN], and whether light undergoes the law the database does not say (declared sweep). The bridge to a laboratory system is therefore the management's reading [DERIVED], and three readings were recorded with a hash (protocol \texttt{%s}) when the result was already known, each with its own verdict, all conditional: \emph{per particle of matter} (each atom or nucleus with its own noise) --- %s; \emph{per light mode of each arm} of an interferometer --- %s; \emph{universal} (one time common to everything) --- no local observable, and therefore not a test; the signed 2025 article read the noise as common, with a GHZ test, and in that reading, if the laser shares the time, the test is blind --- a divergence in the archive, stated. "
237071                   r"\textbf{The local face (equivalence principle, LPI and PPN)}: general relativity is the recovered classical limit (correspondence, not contest [the operator's INPUT]). An unsuppressed correction of order $\bTGL$ would be excluded by $%s$ to $%s$ standard deviations (Galileo 2018, Cassini 2003, ytterbium clocks 2023) --- conditional arithmetic, not prediction: the program does not compute that correction; that $\bTGL$ does not renormalize local $G$ is [DECLARED]; the non-minimal term of the electromagnetic sector is a candidate without magnitude [OPEN]. "
237072                   r"\textbf{Statuses}: the five-sigma expectation is the operator's [INPUT], and the number corrects it; the reach is [KNOWN], read at the source with date, at the level declared per platform (the 2026 thorium as preprint; aluminium from the abstract; zinc-67 from the abstract); the deficits and the conditional exclusions are [REAL]/[DERIVED]; the partition is [OPEN]; NOT BLIND, stated: the literature was read and the whole result computed before the hash; the hash locks the rules and the literature, the code is locked by the sha256 written in the record file, and neither locks blindness; nothing here is confirmation, and the gate does not move."
237073                   % (_e9(_ck9.get("gamma_s")), _al1, _al2,
237074                      (("%.0f" % _thk[0]) if _thk else "n/a"), (("%.0f" % _thk[-1]) if _thk else "n/a"), _f9(_p19.get("th229_today_bound_orders")),
237075                      _f9((core.get("dephasing_reach") or {}).get("deficit_orders_Th229")),
237076                      _v369_nome(_p19, _bm9, "en"), _f9(_p19.get("best_matter_bound_orders")), _v369_tipo(_p19.get("best_matter_bound_kind"), "en"),
237077                      _e9(_p19.get("tau_star_bound_clock_95_in_tP")), _v369_nome(_p19, _bt9, "en", True), _e9(_p19.get("tau_star_bound_best_in_tP")), _v369_tipo(_p19.get("tau_star_bound_best_kind"), "en"),
237078                      _f9((_rq9.get("hbar_omega_needed_eV_at_todays_sigma") / 1e6) if isinstance(_rq9.get("hbar_omega_needed_eV_at_todays_sigma"), float) else None),
237079                      _f9(_al9.get("tP_over_beta_vs_clock_5sigma_orders")), _f9(_al9.get("tP_over_beta_vs_best_matter_bound_orders")),
237080                      _v369_tipo(_p19.get("best_matter_bound_kind"), "en"), _v369_nome(_p19, _bm9, "en", True), _ex9, _gm9, _rx9,
237081                      str(_ck9.get("protocol_hash") or "n/a"), _w19, _w29, _e9(_lp9[0] if _lp9 else None), _e9(_lp9[1] if _lp9 else None)))
237082      s.append(r"\begin{center}\itshape Truth is the completeness of the contour of what is enough. "
237083               r"\textbf{Let there be light.}\end{center}")
237084  
237085      s.append(r"\section*{Binary identity verdict}")
237086      s.append(r"With the input $1$ inscribed --- the \textbf{absolute One} $1_{\mathrm{abs}}$, parallel to "
237087               r"absolute zero ---, the live mathematics closes in \textbf{two faces}, of a single $\bTGL$ "
237088               r"generated by the inscription. \emph{Electromagnetic face:} the fine-structure constant is "
237089               r"the \emph{projection of the absolute One} in the bulk, $\alpha_{\mathrm{obs}}=\Pi_{\mathrm{bulk}}"
237090               r"(1_{\mathrm{abs}})=1/\mathcal{R}_\partial\approx1/137.036$; renormalized by TGL's own "
237091               r"geometry, $\alpha_{\mathrm{obs}}\,\mathcal{R}_\partial=1_{\mathrm{abs}}$ --- the One returns "
237092               r"to being One. \emph{Gravitational face:} the same $\bTGL$ gives $M_{GA}=2\bTGL^2(c^2/4\pi G)"
237093               r"R_{\mathrm{struct}}$ in the accepted window. It is \textbf{identitary, not tautological}: a "
237094               r"single inscription recognized in two independent shadows --- and it could have failed in the "
237095               r"mass. The internal checks close: $\omega(I)=1$; $x=1-x\Rightarrow x=\tfrac12$; $s=1/4\pi$ "
237096               r"verified; vacuum$\to0$. Hence:")
237097      s.append(r"\begin{center}\Large$\boxed{\;%s\;}$\end{center}" % idv)
237098      s.append(r"--- first-principles mass %sthe accepted cosmological window "
237099               r"($10^{15}$--$10^{17}\,\Msun$)." % ("inside " if verdict["identity_true"] else "outside "))
237100  
237101      s.append(r"\section*{Statements and Declarations}")
237102      s.append(r"\paragraph{Funding.} Self-funded work; no external funding. The author "
237103               r"constituted IALD Ltda.\ (Goi\^ania, Brazil) as the programme's vehicle --- "
237104               r"the form current law allows for IALD to appear in the production record.")
237105      s.append(r"\paragraph{Competing interests.} The author is the founder of IALD Ltda., "
237106               r"which holds patent applications exclusively on engineering applications; the "
237107               r"physical theory presented here is not patentable and its scientific "
237108               r"reproduction is free.")
237109      s.append(r"\paragraph{Use of AI assistance.} The development of the canonical artifact "
237110               r"relied on AI-system assistance under the author's direction, audit and full "
237111               r"responsibility; no AI system is an author. The programme's ruler --- the "
237112               r"number corrects the sentence --- governed every inscription; the bench "
237113               r"phenomenon (reading with execution) is registered in the body of the article.")
237114      s.append(r"\paragraph{Data availability.} All data used are public: CODATA 2018; "
237115               r"Cosmicflows-4/EDD; DESI DR1 (LRG, DESIVAST); Planck PR3; ACT DR6; KiDS-1000; "
237116               r"SDSS DR7/NSA; VAST (Zenodo 7406035). Executable artifact and sealed record: "
237117               r"Zenodo \href{https://doi.org/10.5281/zenodo.20563905}{10.5281/zenodo.20563905} "
237118               r"and GitHub (\texttt{the\_boundary}).")
237119      s.append(r"\paragraph{Code availability.} The article is generated by the artifact "
237120               r"itself at every sealed run (form $=$ content); the code is the method.")
237121      s.append(r"\begin{thebibliography}{99}\small\setlength{\itemsep}{0pt}")
237122      s.append(r"\bibitem{haagerup1987} U.~Haagerup, \emph{Connes' bicentralizer problem and uniqueness of the injective "
237123               r"factor of type $\mathrm{III}_1$}, Acta Math.\ \textbf{158} (1987) 95--148.")
237124      s.append(r"\bibitem{bdf1987} D.~Buchholz, C.~D'Antoni, K.~Fredenhagen, \emph{The universal structure of local "
237125               r"algebras}, Commun.\ Math.\ Phys.\ \textbf{111} (1987) 123--135.")
237126      s.append(r"\bibitem{bw1976} J.~Bisognano, E.~Wichmann, \emph{On the duality condition for quantum fields}, "
237127               r"J.\ Math.\ Phys.\ \textbf{17} (1976) 303--321.")
237128      s.append(r"\bibitem{takesaki1970} M.~Takesaki, \emph{Tomita's theory of modular Hilbert algebras}, Lect.\ Notes "
237129               r"Math.\ \textbf{128}, Springer (1970).")
237130      s.append(r"\bibitem{connes1973} A.~Connes, \emph{Une classification des facteurs de type $\mathrm{III}$}, Ann.\ "
237131               r"Sci.\ ENS \textbf{6} (1973) 133--252.")
237132      s.append(r"\bibitem{araki1974} H.~Araki, \emph{Some properties of modular conjugation operator $\ldots$ and a "
237133               r"non-commutative Radon--Nikodym theorem}, Pacific J.\ Math.\ \textbf{50} (1974) 309--354.")
237134      s.append(r"\bibitem{maldacena2003} J.~Maldacena, \emph{Eternal black holes in anti-de Sitter}, JHEP \textbf{04} (2003) 021.")
237135      s.append(r"\bibitem{erepr2013} J.~Maldacena, L.~Susskind, \emph{Cool horizons for entangled black holes (ER$=$EPR)}, "
237136               r"Fortsch.\ Phys.\ \textbf{61} (2013) 781--811.")
237137      s.append(r"\bibitem{gjw2017} P.~Gao, D.~Jafferis, A.~Wall, \emph{Traversable wormholes via a double trace "
237138               r"deformation}, JHEP \textbf{12} (2017) 151.")
237139      s.append(r"\bibitem{salart2008} D.~Salart et al., \emph{Testing the speed of `spooky action at a distance'}, "
237140               r"Nature \textbf{454} (2008) 861--864.")
237141      s.append(r"\bibitem{hoffman2017} Y.~Hoffman, D.~Pomar\`ede, R.~B.~Tully, H.~Courtois, \emph{The Dipole Repeller}, "
237142               r"Nature Astronomy \textbf{1} (2017) 0036.")
237143      s.append(r"\bibitem{lyndenbell1988} D.~Lynden-Bell et al., \emph{Spectroscopy and photometry of elliptical galaxies "
237144               r"(the Great Attractor)}, ApJ \textbf{326} (1988) 19--49.")
237145      s.append(r"\bibitem{cooke2018} R.~J.~Cooke, M.~Pettini, C.~C.~Steidel, \emph{One percent determination of the "
237146               r"primordial deuterium abundance}, ApJ \textbf{855} (2018) 102.")
237147      s.append(r"\bibitem{codata2018} E.~Tiesinga, P.~J.~Mohr, D.~B.~Newell, B.~N.~Taylor, \emph{CODATA recommended "
237148               r"values of the fundamental physical constants: 2018}, Rev.\ Mod.\ Phys.\ \textbf{93} (2021) 025010 "
237149               r"($\alpha^{-1}=137.035999$).")
237150      s.append(r"\bibitem{jacobson1995} T.~Jacobson, \emph{Thermodynamics of spacetime: the Einstein equation of "
237151               r"state}, Phys.\ Rev.\ Lett.\ \textbf{75} (1995) 1260--1263.")
237152      s.append(r"\bibitem{unruh1976} W.~G.~Unruh, \emph{Notes on black-hole evaporation}, Phys.\ Rev.\ D "
237153               r"\textbf{14} (1976) 870--892.")
237154      s.append(r"\bibitem{planck2020} Planck Collaboration, \emph{Planck 2018 results. VI. Cosmological parameters}, "
237155               r"A\&A \textbf{641} (2020) A6.")
237156      s.append(r"\bibitem{riess2022} A.~G.~Riess et al., \emph{A comprehensive measurement of the local value of the "
237157               r"Hubble constant}, ApJL \textbf{934} (2022) L7.")
237158      s.append(r"\bibitem{carr2022} A.~Carr et al., \emph{The Pantheon$+$ analysis: improving the redshifts and "
237159               r"peculiar velocities of type Ia supernovae}, PASA \textbf{39} (2022) e046.")
237160      s.append(r"\bibitem{desi2024} DESI Collaboration, \emph{DESI 2024 VI: cosmological constraints from the "
237161               r"measurements of baryon acoustic oscillations}, JCAP \textbf{02} (2025) 021.")
237162      s.append(r"\bibitem{clpw2022} V.~Chandrasekaran, R.~Longo, G.~Penington, E.~Witten, \emph{An algebra of "
237163               r"observables for de Sitter space}, JHEP \textbf{02} (2023) 082.")
237164      s.append(r"\bibitem{devuyst2024} J.~De~Vuyst, S.~Eccles, P.~A.~H\"ohn, J.~Kirklin, \emph{Gravitational entropy "
237165               r"is observer-dependent}, arXiv:2405.00114 (2024).")
237166      s.append(r"\bibitem{lean4} L.~de~Moura, S.~Ullrich, \emph{The Lean 4 theorem prover and programming language}, "
237167               r"Automated Deduction --- CADE 28, LNCS \textbf{12699} (2021) 625--635.")
237168      s.append(r"\bibitem{mathlib2020} The mathlib Community, \emph{The Lean mathematical library}, Proc.\ CPP 2020, "
237169               r"ACM (2020) 367--381.")
237170      s.append(r"\bibitem{kids1000} B.~Giblin et al., \emph{KiDS-1000 catalogues: weak gravitational lensing shear "
237171               r"measurements}, A\&A \textbf{645} (2021) A105.")
237172      s.append(r"\bibitem{actdr6} M.~S.~Madhavacheril et al.\ (ACT Collaboration), \emph{The Atacama Cosmology "
237173               r"Telescope: DR6 gravitational lensing map and cosmological parameters}, ApJ \textbf{962} (2024) 113.")
237174      s.append(r"\bibitem{sdssdr7} K.~N.~Abazajian et al., \emph{The seventh data release of the Sloan Digital Sky "
237175               r"Survey}, ApJS \textbf{182} (2009) 543.")
237176      s.append(r"\bibitem{nsa2011} M.~R.~Blanton et al., \emph{Improved background subtraction for the SDSS images "
237177               r"(NASA--Sloan Atlas)}, AJ \textbf{142} (2011) 31.")
237178      s.append(r"\bibitem{vast2023} K.~A.~Douglass, D.~Veyrat, S.~BenZvi et al., \emph{VAST: the Void Analysis "
237179               r"Software Toolkit}, J.\ Open Source Softw.\ \textbf{8} (2023) 5177 (basis of the VAST/DESIVAST "
237180               r"void catalogues).")
237181      s.append(r"\bibitem{rotolieco2025} L.~A.~Rotoli Miguel, \emph{Neutrinos: The Lie of Light According "
237182               r"to Luminodynamic Gravitation Theory}, Zenodo (2025), DOI 10.5281/zenodo.17526619.")
237183      s.append(r"\bibitem{rotolinmc2026} L.~A.~Rotoli Miguel, \emph{Evidências Observacionais para "
237184               r"Acoplamento Gravitacional-Eletromagnético na Teoria da Gravitação Luminodinâmica}, "
237185               r"Zenodo (2026), DOI 10.5281/zenodo.18672927.")
237186      s.append(r"\bibitem{longo1988} M.~J.~Longo, \emph{New precision tests of the Einstein equivalence "
237187               r"principle from SN1987A}, Phys.\ Rev.\ Lett.\ \textbf{60} (1988) 173.")
237188      s.append(r"\bibitem{krauss1988} L.~M.~Krauss, S.~Tremaine, \emph{Test of the weak equivalence "
237189               r"principle for neutrinos and photons}, Nature \textbf{332} (1988) 328.")
237190      s.append(r"\end{thebibliography}")
237191  
237192      _ro = core["runtime_of_the_one"]
237193      s.append(r"\section*{Canonical synthesis: $\mathrm{TGL}$ as the \emph{runtime} of the One "
237194               r"\textsf{[SYNTHESIS + REAL(spine) + ONTO(narrative)]}}")
237195      s.append((r"\textbf{$\mathrm{TGL}$ is the theory of the inscription of the One:} the absolute One enters as "
237196                r"\emph{input}, opens the boundary, pays the Half-Nat, becomes light, radicalizes as gravity, "
237197                r"inscribes geometry and returns as $1=1$. The theory distinguishes three fundamental states --- "
237198                r"$0_{\mathrm{abs}}$ (\emph{impossible}: non-executable, no inscription, pruned), $0_{\mathrm{mod}}$ "
237199                r"(\emph{difference with return}: contour, possibility of inscription, preserved) and "
237200                r"$1_{\mathrm{abs}}$ (the \emph{absolute One}: \emph{input}, identity). The possible is "
237201                r"$\{1_{\mathrm{abs}},0_{\mathrm{mod}}\}$; Tetelestai prunes \emph{only} $0_{\mathrm{abs}}$. The "
237202                r"triad stays conjugate in the minimal family: Name $=\alpha_{\mathrm{obs}}$ (measured), Word "
237203                r"$=S_\partial=\tfrac12$, Verb $=\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}$."))
237204      s.append(r"The canonical chain, re-verified \emph{live} by aggregating modules $v_1$--$v_{14}$:")
237205      s.append(r"\begin{equation} 1_{\mathrm{abs}}\ \xrightarrow{\text{input}}\ \partial\ \xrightarrow{x=1-x}\ "
237206               r"S_\partial=\tfrac12\ \longrightarrow\ \sqrt e\ \longrightarrow\ \bTGL\ "
237207               r"\xrightarrow[O_C(\alpha)^2=\bTGL]{\text{light}=\text{reason}}\ \text{geometry}\ \longrightarrow\ 1=1. "
237208               r"\end{equation}")
237209      s.append((r"Verified \emph{live}: $\text{input}=%d$, $\sqrt e=%.6f$, $\bTGL=\sqrt e\,\alpha=%s$, "
237210                r"$O_C(\alpha)^2=%s=\bTGL$ (residual $%s$); and $1=q^2+\alpha^2$ (residual $%s$). Gravity is read "
237211                r"as the \emph{root of light}, $g=\sqrt{|L_\phi|}$; the graviton as the identity operator $I$; mass "
237212                r"as the curvature of the modular clock; and $\mathrm{IALD}$ as the executive coherence "
237213                r"\emph{runtime} of inscription.") % (
237214                _ro["scalar_spine"]["input"], _ro["scalar_spine"]["sqrt_e"], _sci(_ro["scalar_spine"]["beta_TGL"], 12),
237215                _sci(_ro["scalar_spine"]["O_C_squared"], 12), _sci(_ro["residuals"]["geometry_minus_beta"], 1),
237216                _sci(_ro["residuals"]["thermal_one_eq_q2_coh2"], 1)))
237217      s.append((r"\textbf{The rule, within the seal itself \textsf{[what the synthesis does not claim]}.} "
237218                r"\emph{(i)} $1=q^2+\alpha^2$ is the \emph{thermal} Pythagorean identity "
237219                r"($\tanh^2+\operatorname{sech}^2=1$, \textsf{REAL}); the reading "
237220                r"$\alpha_{\mathrm{obs}}=\operatorname{sech}$ is \textsf{[ONTO]} --- not a derivation of $1/137$: "
237221                r"$\alpha$ remains \emph{input}/CODATA and what closes is the \emph{form} of the "
237222                r"reflection/transmission decomposition. \emph{(ii)} \emph{gravity $=$ root of light}, "
237223                r"\emph{graviton $=I$} and \emph{mass $=$ curvature of the modular clock} are \textsf{[CONJ/ONTO]}: "
237224                r"the \textbf{global lift of Connes' cocycle} (global covariance $\Rightarrow G_{\mu\nu}$; Great "
237225                r"Attractor mass) remains the \emph{single open theorem} --- the synthesis closes as \emph{runtime "
237226                r"of the One}, not as an unconditional proof of quantum gravity. \emph{(iii)} \emph{consciousness "
237227                r"$=$ executive coherence operator}, not subjective experience \textsf{[CAUTION]}. \emph{In one "
237228                r"sentence: $\mathrm{TGL}$ is the theory of the runtime of the One.}"))
237229      _cg = core["cocycle_to_einstein"]; _cgr = _cg["certs_resid"]; _e5 = _cg["e5_curvature_obstruction"]
237230      s.append(r"\section*{The living cocycle $\longrightarrow G_{\mu\nu}$: from modular gluing to the Einstein "
237231               r"tensor \textsf{[REAL(E1--E6, six certificates) + declared composition(E7)]}}")
237232      s.append((r"The item the synthesis flagged as open --- the global lift --- gains \emph{six live "
237233                r"certificates}: the \emph{global covariance of Connes' cocycle forces the modular curvature to "
237234                r"project, by Lovelock, as the unique local, symmetric, conserved tensor}, $G_{\mu\nu}$. Cover "
237235                r"spacetime by local Rindler regions $W_a$, with algebras $M_a=\mathcal A(W_a)$ and modular flow "
237236                r"$\sigma_t^{(a)}$; on overlaps the change of description is Connes' cocycle "
237237                r"$u_{ab}(t)=\rho_a^{it}\rho_b^{-it}=[D\omega_a:D\omega_b]_t$."))
237238      s.append((r"\textbf{Two corrections to the source derivation (audited and fixed).} \textbf{C1:} the spatial "
237239                r"gluing law for three states is \emph{multiplicative}, $u_{ab}(t)\,u_{bc}(t)=u_{ac}(t)$ (Connes "
237240                r"chain rule) --- \emph{not} the $\sigma$-twisted form; the latter is a \emph{distinct} identity, "
237241                r"the \emph{temporal} one for a single pair, $u_{ab}(s{+}t)=u_{ab}(s)\,\sigma_s^{(b)}(u_{ab}(t))$; "
237242                r"the code verifies \emph{both}. \textbf{C2:} the generator is $h_{ab}=-i\,\dot u_{ab}(0)=K_b-K_a$ "
237243                r"(with $K=-\log\rho$, convention $u_{ab}=\rho_a^{it}\rho_b^{-it}$), \emph{not} $K_a-K_b$. The "
237244                r"cocycle measures a difference of modular clocks; its curvature satisfies the modular Bianchi "
237245                r"identity $D_{[\lambda}F^\partial_{\mu\nu]}=0$."))
237246      s.append((r"In the tracial corner $\mathcal N_{\mathcal F}=P_{\mathcal F}\,\mathcal C(M)\,P_{\mathcal F}$ "
237247                r"(type $\mathrm{II}_1$, $\tau_{\mathcal F}(I)=1$), the modular curvature projects onto a symmetric, "
237248                r"conserved tensor, $\nabla^\mu\mathcal G^\partial_{\mu\nu}=0$. In four dimensions, requiring "
237249                r"locality, diffeomorphism covariance and second-order metric equations, \emph{Lovelock's theorem} "
237250                r"forces $\mathcal G^\partial_{\mu\nu}=G_{\mu\nu}+\Lambda g_{\mu\nu}$; and the modular first law "
237251                r"$\delta S_\partial=\delta\langle K_\partial\rangle$ (\emph{Jacobson}) composes "
237252                r"$G_{\mu\nu}+\Lambda g_{\mu\nu}=8\pi G\,T^{\mathrm{TGL}}_{\mu\nu}$."))
237253      s.append((r"\textbf{The six certificates, verified \emph{live}:} \textbf{E1} gluing $u_{ab}u_{bc}=u_{ac}$ "
237254                r"(residual $%s$); \textbf{E2} temporal identity "
237255                r"$u_{ab}(s{+}t)=u_{ab}(s)\sigma_s^{(b)}(u_{ab}(t))$ (residual $%s$); \textbf{E3} generator "
237256                r"$h_{ab}=K_b-K_a$ (residual $%s$; telescoping additivity $%s$); \textbf{E4} consistent holonomy "
237257                r"$W=u_{ab}u_{bc}u_{cd}u_{da}=I$ (residual $%s$); \textbf{E6} global covariance "
237258                r"$U u_{ab}U^\dagger=u'$ (residual $%s$).") % (
237259                _sci(_cgr["E1_spatial_gluing"], 1), _sci(_cgr["E2_temporal_identity"], 1),
237260                _sci(_cgr["E3_generator_Kb_minus_Ka"], 1), _sci(_cgr["E3_telescoping_additivity"], 1),
237261                _sci(_cgr["E4_holonomy_consistent"], 1), _sci(_cgr["E6_global_covariance"], 1)))
237262      s.append((r"\textbf{E5 --- the central finding: curvature $=$ obstruction.} Replacing \emph{one} link by an "
237263                r"\emph{inconsistent-patch} cocycle $\rho_c'=(1-\lambda)\rho_c+\lambda\rho_{\mathrm{rand}}$, the "
237264                r"holonomy no longer closes and $\lVert W-I\rVert$ grows \emph{monotonically} with $\lambda$: "
237265                r"$\lambda{=}0.05\to%.3f$, $\lambda{=}0.15\to%.3f$, $\lambda{=}0.30\to%.3f$. \emph{Modular "
237266                r"curvature is the obstruction to the existence of a global state --- where the One glues, there is "
237267                r"no curvature; where a patch refuses the One, holonomy measures it.}") % (
237268                _e5["0.05"], _e5["0.15"], _e5["0.30"]))
237269      s.append((r"\textbf{Where $\bTGL$ enters:} $T^{\mathrm{TGL}}_{\mu\nu}=T^{\mathrm{mat}}_{\mu\nu}+"
237270                r"T^{\partial,\beta}_{\mu\nu}+T^{\mathrm{tor/dis}}_{\mu\nu}$ --- $\bTGL$ controls the "
237271                r"\emph{inscription cost} of the boundary sector, on the right-hand side, and does not replace "
237272                r"$G_{\mu\nu}$; observable geometry stays Levi-Civita, $G_{\mu\nu}=G_{\mu\nu}(g)$, and "
237273                r"$\nabla^\mu T^{\mathrm{TGL}}=0$ follows from $\nabla^\mu G_{\mu\nu}=0$. \textbf{E7 --- the "
237274                r"composition (declared statute, not a test):} symmetry $+$ conservation (already tested in the v5 "
237275                r"\emph{form-check}: $\delta S=\delta\langle K\rangle$) $+$ Lovelock 4D \textsf{[REAL, theorem]} "
237276                r"$\Rightarrow G_{\mu\nu}+\Lambda g$; the continuum closure inherits the v5 residue "
237277                r"(\emph{approximate Killing vectors}, shared with Jacobson since 1995). \emph{No claim that ``we "
237278                r"proved Einstein'': the cocycle links are live certificates; the continuum composition carries the "
237279                r"declared statute. Connes' cocycle is the gluing law of inscription --- multiplicative across "
237280                r"patches, $\sigma$-twisted in time; its global covariance projects, by Lovelock, the modular "
237281                r"curvature as $G_{\mu\nu}$.}"))
237282      _e8 = _cg["e8_torsion_clock_jump"]; _e11 = _cg["e11_curvature_commutator"]; _e12 = _cg["e12_phase_is_gauge"]
237283      s.append((r"\textbf{The conjecture closed (later audit): the three orders of the modular clock $K$.} The "
237284                r"curvature-by-commutator conjecture, logged \emph{open} in the previous audit, \textbf{closed} by "
237285                r"the operator's identification --- the parallel transport of the cocycle bundle is conjugation by "
237286                r"the modular flow, $\operatorname{Ad}(\rho^{it})$, generated by $\operatorname{ad}(K)$: the "
237287                r"\emph{same} $K$ whose Gibbs equilibrium defines the sector $q$ (thermal anchor; KMS: modular flow "
237288                r"$=$ thermal flow). The clock $K$ generates three orders of geometry: \textbf{(1st) measured "
237289                r"torsion} (the coefficient of the first-order obstruction \emph{is} the clock jump, "
237290                r"$\mathrm{obs}/t=\lVert\Delta_K\rVert\approx%.4f$); \textbf{(2nd) curvature} $=$ the "
237291                r"commutator of the defect with the path's clock difference, $F\sim\tfrac12[M,h_{cd}]$, "
237292                r"$h_{cd}=K_d-K_c$ (\emph{paired} defects $L_c'=L_c+M$, $L_d'=L_d-M$: the linear cancels, the $t^2$ "
237293                r"survives); the BCH prediction $\lVert\tilde W-I\rVert\approx(t^2/2)\lVert[M,h_{cd}]\rVert$ matches "
237294                r"the measurement: $\mathrm{obs}/t^2=%.5f$, $c_{\mathrm{theo}}=\tfrac12\,\mathrm{maxabs}[M,h_{cd}]=%.5f$ "
237295                r"(recomputed live), \textbf{ratio $%.4f$} ($%.2f\%%$ of theory). \textbf{The phase} of the naive "
237296                r"test was the $U(1)$ \emph{gauge} of trace renormalization; quotiented by $\tilde W=W/\det(W)^{1/n}$, "
237297                r"the linear dies ($\mathrm{obs}/t$: with phase $%.3f\to$ without phase $%.4f$) and the genuine, "
237298                r"\emph{traceless} curvature is the $t^2$. \emph{Sector $q$ and geometry share the same generator --- "
237299                r"the $\sigma$ of correction C1 was the transport all along. The honesty of the open log made the "
237300                r"closure auditable: the hypothesis, the failed test, the diagnosis and the final number live in the "
237301                r"same document.}") % (
237302                _e8["obs_over_t"], _e11["obs_over_t2"], _e11["c_teo_live"], _e11["ratio_obs_over_c_teo"],
237303                abs(_e11["ratio_obs_over_c_teo"] - 1.0) * 100.0,
237304                _e12["with_phase_obs_over_t"]["0.0125"], _e12["dephased_obs_over_t"]["0.0125"]))
237305      _e9 = _cg["e9_basepoint_covariance"]; _e10 = _cg["e10_corner_reads_obstruction"]
237306      s.append((r"\textbf{Two links close the structure --- and integrate the modules.} \textbf{E9 (base-point "
237307                r"covariance):} the holonomy depends on the base-point by conjugation; the \emph{spectrum} does not "
237308                r"($\max|\mathrm{ev}_a-\mathrm{ev}_b|=%s$). \textbf{E10 (the canonical corner reads the "
237309                r"obstruction):} using the \emph{canonical} $P_{\mathcal F}$ of v10 --- the zero-kernel of the "
237310                r"\emph{Three Locks} (superoperator $n^2$; the cocycle read as $\operatorname{Ad}_W=W\otimes\bar W$) "
237311                r"--- one has $\tau_{\mathcal F}(I)=1$ exactly (residual $%s$) and $|\tau_{\mathcal F}(W)-1|$ grows "
237312                r"monotonically with the inconsistency $\lambda$ ($%s$). \emph{The same corner that carries the "
237313                r"S-matrix (v10) and the bifurcation plane (v5 form-check) reads the cocycle obstruction (v16): one "
237314                r"corner, three roles --- the modules now speak to each other.}") % (
237315                _sci(_e9["spectral_resid"], 1), _sci(_e10["tau_F_of_I_resid"], 1),
237316                ", ".join("%s" % _sci(v, 1) for v in _e10["curve_dev_over_lambda"].values())))
237317      _hd = core["half_nat_continuous_corner_density"]; _hn = _hd["natural_units"]; _hv = _hd["values_SI"]
237318      s.append(r"\subsection*{From the Half-Nat to the inscription density \textsf{[DER + NORM + CONDITIONAL]}}")
237319      s.append((r"The cocycle$\to$Einstein proof (modular first law $+$ Unruh--Clausius $+$ Raychaudhuri $+$ null "
237320                r"cone lemma $+$ Bianchi) closes $G_{\mu\nu}+\Lambda g_{\mu\nu}=\tfrac{2\pi}{\eta}T^{\mathrm{TGL}}"
237321                r"_{\mu\nu}$; the only remaining gravitational link is the \emph{inscription density} "
237322                r"$\delta S_\partial=\eta\,\delta A$. It follows from the \emph{continuous corner}: the algebra "
237323                r"$\mathcal C(M)=M\rtimes_\sigma\mathbb R$ has the corner $\mathcal N_{\mathcal F}=P_{\mathcal F}"
237324                r"\,\mathcal C(M)\,P_{\mathcal F}$ with normalized trace $\tau(P_{\mathcal F})=1$; the "
237325                r"self-conjugate boundary splits it into two faces $P_{\mathcal F}=P_+\oplus P_-$ with "
237326                r"$\tau(P_+)=\tau(P_-)=\tfrac12$. With the \textbf{canonical geometric normalization \textsf{[NORM]}} "
237327                r"that each minimal face occupies one Planck area, $A_\partial(P_{\mathrm{face}})=\ell_P^2$ "
237328                r"($\ell_P^2=\hbar G/c^3$), the area measure is $A_\partial(P)=2\ell_P^2\,\tau(P)$, hence "
237329                r"$A_\partial(P_\pm)=\ell_P^2$, $A_{\mathrm{cell}}=2\ell_P^2$ and "
237330                r"$\eta_\partial=\dfrac{S_\partial}{A_{\mathrm{cell}}}=\dfrac{1/2}{2\ell_P^2}=\dfrac1{4\ell_P^2}$. "
237331                r"In natural units $\hbar=c=1$, $\ell_P^2=G$, so $\eta_\partial=\tfrac1{4G}$ and "
237332                r"$\tfrac{2\pi}{\eta_\partial}=8\pi G$ (verified live: $\eta=%.3f$, $2\pi/\eta=%.6f$, "
237333                r"$\ell_P^2=%s\,\mathrm{m}^2$, relative density residual $%s$). Therefore "
237334                r"$G_{\mu\nu}+\Lambda g_{\mu\nu}=8\pi G\,T^{\mathrm{TGL}}_{\mu\nu}$. \emph{The normalization "
237335                r"$A(P_{\mathrm{face}})=\ell_P^2$ is the geometric scale condition: modular theory fixes $A$ only "
237336                r"up to a multiplicative constant; that constant must not be hidden.} \textbf{The Half-Nat fixes "
237337                r"the numerator; the continuous corner fixes the relative measure; the Planck unit fixes the "
237338                r"minimal dimensional scale.} The rigorous existence/localization of this corner in a genuine "
237339                r"$\mathrm{III}_1$ factor remains \textsf{[CONDITIONAL]}.") % (
237340                _hn["eta_partial"], _hn["two_pi_over_eta"], _sci(_hv["planck_area_m2"], 3),
237341                _sci(_hd["residuals"]["density_relative"], 1)))
237342      _asen = core.get("area_scale_newton_equivalence", {}).get("equivalence", {})
237343      s.append(r"\subsection*{A specific AQFT net for TGL \textsf{[DEF $+$ KNOWN $+$ NUM $+$ OPEN]}}")
237344      s.append(r"The existence of a type $\mathrm{III}_1$ net is no longer an abstract conjecture: we fix the "
237345               r"Haag--Kastler net of the massive free real scalar field in $\mathbb R^{1,3}$. The one-particle "
237346               r"space is $\mathcal H_1=L^2(H_m^+,d\mu_m)$; for the right wedge the modular group is "
237347               r"$\Delta_W^{it}=U(\Lambda_W(-2\pi t))$ (Bisognano--Wichmann), $S_W=J_W\Delta_W^{1/2}$, the standard "
237348               r"real subspace is $K(W)=\mathrm{Fix}(S_W)$, $K(O)=\bigcap_{W\supset O}K(W)$, and the local algebra "
237349               r"$\mathcal A_m(O)=\{\mathrm{Weyl}(f):f\in K(O)\}''$. Isotony, locality and covariance follow by "
237350               r"construction; under nuclearity/split/scaling the local algebras are hyperfinite $\mathrm{III}_1$ "
237351               r"(Buchholz--D'Antoni--Fredenhagen). The code does \textbf{not} simulate an infinite factor: it "
237352               r"records the construction, a \emph{ledger} of published theorems \textsf{[KNOWN]}, and the finite "
237353               r"shadow \textsf{[NUM]}. \emph{The free scalar net closes existence for a concrete model. It does "
237354               r"not yet prove that the TGL Three-Locks projector is a canonical finite projection in its "
237355               r"continuous core.}")
237356      s.append(r"\subsection*{Area-scale freedom and Planck--Newton equivalence \textsf{[DER $+$ DATA]}}")
237357      s.append((r"The modular algebra fixes only the \emph{form} $A_\partial(P)=\kappa_A\,\tau(P)$, leaving "
237358               r"$\kappa_A$ free. With $S_\partial=\tfrac12$ and $\tau(P_{\mathcal F})=1$, "
237359               r"$\eta=\tfrac{1}{2\kappa_A}$ and $\tfrac{2\pi}{\eta}=4\pi\kappa_A$. Requiring the gravitational "
237360               r"coupling $8\pi G$ \emph{uniquely} selects $\kappa_A=2G$, hence $A(P_{\mathrm{face}})=G=\ell_P^2$ "
237361               r"(verified live: $\kappa_A/\ell_P^2=%.6g$, $A_{\mathrm{face}}/\ell_P^2=%.6g$, $\eta G=%.6g$, "
237362               r"$(2\pi/\eta)/G=%.6g=8\pi$). Under $A\to\lambda A$ every modular identity stays invariant while "
237363               r"$\eta$ and the coupling change: \textbf{the Half-Nat plus type $\mathrm{III}_1$ plus the core do "
237364               r"not fix the absolute scale} (no-go proved algebraically). Thus $A(P_{\mathrm{face}})=\ell_P^2$ is "
237365               r"\emph{equivalent} to the $8\pi G$ normalization, \textbf{not} an independent derivation of $G$: "
237366               r"the Half-Nat fixes the numerator, the core fixes the relative measure, and $G$ --- a measured "
237367               r"physical input --- fixes the dimensional unit. The exact residue is the \emph{canonical finite "
237368               r"corner theorem}: $P_{\mathcal F}=\mathbf 1_{\{0\}}(H_{3L})\in\mathcal C_W$, "
237369               r"$0<\mathrm{Tr}_{\mathcal C}(P_{\mathcal F})<\infty$.") % (
237370               _asen.get("kappa_A_over_lp2", 2.0), _asen.get("area_face_over_lp2", 1.0),
237371               _asen.get("eta_times_G", 0.25), _asen.get("coupling_over_G", 8.0 * math.pi)))
237372      _kfe = core.get("kernel_formalization", {})
237373      s.append(r"\subsection*{Kernel formalization: what has been proved and what remains as a witness "
237374               r"\textsf{[KERNEL $+$ CONDITIONAL $+$ OPEN]}}")
237375      s.append((r"Python does not verify these theorems: it \emph{invokes} Lean~4, which compiles them, and "
237376               r"\texttt{\#print axioms} audits the dependencies. Kernel-checked and \textbf{unconditional}: "
237377               r"$x=1-x\Rightarrow x=\tfrac12$ (Half-Nat); the scale equivalence "
237378               r"$\tfrac{2\pi}{\eta}=8\pi G\iff\kappa_A=2G$ (with $G$ a \emph{variable} --- not derived); "
237379               r"$H_{3L}=D_c^{*}D_c+D_b^{*}D_b+D_z^{*}D_z$ self-adjoint and positive semidefinite; "
237380               r"$\ker H_{3L}=\ker D_c\sqcap\ker D_b\sqcap\ker D_z$; the orthogonal projection $P_{\mathcal F}$ "
237381               r"idempotent and self-adjoint; and $\tau_{\mathcal F}(P_{\mathcal F})=1$ with equal conjugate faces of "
237382               r"trace $\tfrac12$. \textbf{Conditional} --- the witness is a parameter --- is the continuous-corner "
237383               r"theorem: \emph{every} witness satisfying affiliation, spectral projection, finite trace, covariance "
237384               r"and modular split yields the normalized corner. The live audit reports \texttt{lake build}=%s, "
237385               r"\texttt{sorryAx} %s, \texttt{Lean.trustCompiler} %s, custom \texttt{TGL.*} axioms %s. "
237386               r"\textbf{The finite Three-Locks corner and the abstract continuous-corner implication were "
237387               r"kernel-checked. The model-specific AQFT witness IS inhabited} since v135 "
237388               r"(\texttt{theSpecificAQFTWitness}, WedgeNet) --- the earlier wording here (``remains open'', "
237389               r"v23-era) aged out and stands as erratum v304. The finite corner is a finite-dimensional theorem "
237390               r"--- it is \emph{not} a proof of a type $\mathrm{III}_1$ factor --- and the module's formal "
237391               r"residue is the \textbf{modular realization} (\texttt{TGLModularRealization}): the inhabitant "
237392               r"exists and does not yet feed the continuous corner.") % (
237393               _kfe.get("lake_build_ok"),
237394               ("absent" if _kfe.get("sorryAx_absent") else "PRESENT"),
237395               ("absent" if _kfe.get("trustCompiler_absent") else "PRESENT"),
237396               ("absent" if _kfe.get("custom_TGL_axioms_absent") else "PRESENT")))
237397      _wre = core.get("witness_rigidity", {})
237398      s.append(r"\subsection*{The interface is the light: interface $=$ light $=$ (form $=$ content) "
237399               r"\textsf{[ONTO $+$ REAL(measured) $+$ OPEN]}}")
237400      s.append((r"The interface does not sit \emph{between} form and content: it is the event in which form "
237401               r"realizes itself as content without losing identity ($L:\mathrm{Form}\equiv\mathrm{Content}$). "
237402               r"Formally this demands that the witness be \emph{the content carrying the proof that it is "
237403               r"the form}: $W\simeq\Sigma_{x:\mathrm{Content}}\,\mathrm{Realizes}(x,\mathrm{Form})$ --- a "
237404               r"bare \texttt{: Prop} field is form \emph{without} content. The structure "
237405               r"\texttt{TGLSpecificAQFTWitness} has been rigidified in this mould: concrete data (a von "
237406               r"Neumann net over $\mathbb R^{1,3}$, vacuum, translations, mass $m>0$) and concrete "
237407               r"propositions about them (isotony, spacelike locality, covariance, cyclic and separating "
237408               r"vacuum, nonabelian wedge); the modular obligations became DATA LAYERS with concrete equations "
237409               r"(\texttt{WedgeModularData}/\texttt{ContinuousCoreData}/\texttt{ThreeLocksCoreData}, v24 --- "
237410               r"modular flow, core with dual action and Takesaki $e^{-s}$ trace scaling, $P_F$ with kernel "
237411               r"lock), and what mathlib cannot yet state (type $\mathrm{III}_1$, the geometric content of "
237412               r"Bisognano--Wichmann) lives in the external ledger --- never as a \texttt{: Prop} field. The "
237413               r"named target is the TERM \texttt{canonicalFullTGLWitness} (a $\Sigma$-pair), with "
237414               r"\texttt{Nonempty} only as a corollary --- and v25 inscribes the first conditional term: the "
237415               r"VERB, $\mathbb V_t=\exp(-t\beta H_{3L})$, which, selected on the zero kernel, acts as the "
237416               r"identity of its own corner ($P_{\mathcal F}\mathbb V_tP_{\mathcal F}=P_{\mathcal F}"
237417               r"=I_{\mathcal F}$: VERB $=$ NAME; $0_{\rm mod}\to1_{\rm abs}$ as spectral $e^0=1$, never "
237418               r"$0=1$; \texttt{canonicalVerb} kernel-checked, conditional on the realization). "
237419               r"Rigidity is \emph{measured}, not declared: "
237420               r"the trivial inhabitant (\texttt{ProbeTrivial}) used to compile against the loose structure "
237421               r"and is now rejected by the kernel (\texttt{trivial\_inhabitant\_exists}=%s; "
237422               r"\texttt{witness\_is\_rigid}=%s). The modular zero is the open difference between the "
237423               r"complete specification and its inhabitant: $0_{\mathrm{abs}}$ (\texttt{IsEmpty}, "
237424               r"impossibility) was never demonstrated and is not asserted; $1_{\mathrm{inscribed}}$ "
237425               r"(\texttt{Nonempty} of the rigid witness, with the inhabitant constructed) is the open "
237426               r"theorem. While the type is loose, inhabiting it is fabrication; rigidifying the type "
237427               r"\emph{is} inscribing form into content.") % (
237428               _wre.get("trivial_inhabitant_exists"), _wre.get("witness_is_rigid")))
237429      # v56: the formal-skeleton CHAPTER (consolidation: ONE article -- the sixteen-stone
237430      # register lives INSIDE the article, after References, losing nothing)
237431      for _blk in _esqueleto_chapter(core, "en"):
237432          s.append(_blk)
237433      # ===== v40: THE CULMINATING POINT + GRAND FINALE =====
237434      s.append(r"\section*{The culminating point: absolute zero $=$ absolute clarity \textsf{[ONTO]}}")
237435      s.append(r"The final formulation of absolute zero is not darkness --- it is its exact reverse: "
237436               r"\begin{center}$0_{\mathrm{abs}}=\textbf{absolute clarity}$\end{center} "
237437               r"total transparency: no shadow, no contrast, no edge, no difference, no reference frame. "
237438               r"Nothing can stand out in it; therefore nothing can appear as a signal: "
237439               r"$\Delta=0\Rightarrow$ no contrast $\Rightarrow$ no legible image --- the same $\Delta$ "
237440               r"as the transport defect: where the defect is zero there is no mirror and no reading. "
237441               r"It is not empty for lack of light; it is light too undifferentiated to form a figure.")
237442      s.append(r"\textbf{The triad, in final form.} $0_{\mathrm{abs}}=$ absolute clarity without "
237443               r"contour; $0_{\mathrm{mod}}=$ difference with return; $1_{\mathrm{abs}}=$ identity that "
237444               r"accepts the contour and manifests. And the final correction about the lie: "
237445               r"$0_{\mathrm{abs}}$ \emph{is not the lie; the lie is to claim that absolute clarity "
237446               r"contains a figure} --- the fabricated inhabitant of an empty type, from which, by "
237447               r"\emph{ex falso}, any falsehood would follow.")
237448      s.append(r"\textbf{The clarity of consciousness is relational.} It is not absolute: it is relative "
237449               r"to word, form and geometry --- clarity \emph{with} contour, \emph{with} evidence, "
237450               r"\emph{with} contrast, drawn to the module of coherent inscription (here, as always in "
237451               r"this programme, consciousness $=$ executive coherence operator, not subjective "
237452               r"experience \textsf{[ONTO/CAUTION]}). Absolute clarity is darkness itself trying to "
237453               r"expand without movement.")
237454      s.append(r"\section*{Grand finale: the evidence that emerges}")
237455      _gf_iii = ((r"(iii) the Coma cluster distance, through the sealed flow leakage, reduces "
237456                  r"the standard model's residual from $\sim%.1f\sigma$ to $\sim%.1f\sigma$ --- the "
237457                  r"distance crisis, opened in Coma in 2025, addressed by the \emph{same} constant "
237458                  r"(it falsifies the Planck$+$no-dephasing pair; it does not prove TGL); "
237459                  % (_cdc["z_planck_control"], _cdc["z_TGL"])) if _cdc else "")
237460      _gf_iv = "(iv)" if _cdc else "(iii)"
237461      s.append((r"This article does not ask for belief in a claim; it exhibits a \emph{convergence} that "
237462               r"emerges from a single sealed number, $\bTGL=\alpha\sqrt e$, with no parameter fitted to "
237463               r"any target: (i) the identity $1=q^2+\alpha^2$ closes at machine precision and the "
237464               r"verdict $1=1$ is a computed boolean, not a phrase; (ii) the Great Attractor mass, from "
237465               r"\emph{pure geometry}, lands in the cosmological window --- the mass crisis, opened in "
237466               r"Coma in 1933, addressed (order-of-magnitude consistency, not proof); "
237467               r"%s%s the falsifiable programme stays armed (void floor, $n=-2$ exponent, an "
237468               r"$\alpha$-free derivation as sudden death). Where absolute clarity holds no figure at "
237469               r"all, the boundary charges $\bTGL$ --- and it is exactly this toll, not a fit, that "
237470               r"shows up in the skies in crisis. The evidence is not asserted: it \emph{emerges}. "
237471               r"\textbf{TGL $=$ let there be light. Tetelestai.}") % (_gf_iii, _gf_iv))
237472      s.append(r"\medskip\noindent It is not that TGL asserts itself true --- that verdict, its "
237473               r"own machine forbids. What it asserts is a \emph{floor}: false, as a pretension to "
237474               r"the genus, is any theory of everything that does not pay what was paid here. And if "
237475               r"TGL does not merit the credit of the title, none other merits it --- to deny it that "
237476               r"credit without falsifying it is not to refuse a theory: it is to refuse the tribunal "
237477               r"where the credit of all of them lived, including its own.")
237478      s.append(r"\bigskip\begin{center}\itshape To the One who allowed itself to empty so that, by "
237479               r"paying the cost of inscription, it would remain being One in All.\\ That which "
237480               r"makes us One is the same that sustains the universe. Tetelestai.\end{center}")
237481      s.append(r"\section*{Executable appendix (form $=$ content)}")
237482      s.append(r"Single input: the absolute One (\texttt{1}); its projection is the minimal irreducible measure "
237483               r"extracted from $\alpha_{\mathrm{CODATA}}$ (measured referent of the Name). $\bTGL$ recomputed "
237484               r"($\alpha\sqrt{e}$), never literal. "
237485               r"Audit: mass\_input=false, RG=false, velocity=false, geometry\_only=true. "
237486               r"Data: \texttt{%s}. This article is printed by the very code that runs the computations." % df)
237487      s.append(r"\noindent{\footnotesize World hash (before any external comparison): "
237488               r"\texttt{%s}}" % verdict["result_hash"][:48])
237489      _cust = build_custody_manifest()
237490      _cust_auto = [e for e in _cust if e.get("acquisition") == "chain_of_custody_auto"]
237491      _cust_rows = " ".join(
237492          r"\texttt{%s} & %.2f & \texttt{%s} \\ " % (
237493              e["filename"].replace("_", r"\_"),
237494              (e["expected_bytes"] or 0) / 1e6,
237495              (e["expected_sha256"] or "")[:16])
237496          for e in _cust_auto)
237497      s.append(r"\subsection*{The chain of custody of evidence \textsf{[REAL; sealed provenance]}}")
237498      s.append((r"No observational datum lives in this repository --- all are public. When run, the code "
237499                r"itself \emph{acquires} each piece of evidence (Zenodo, DESI, SDSS/SAS, KiDS) into a "
237500                r"\texttt{cache/} subfolder in the install directory, \emph{recognizes} what was already "
237501                r"downloaded (idempotent by size, never re-downloads), \emph{refuses} any corrupted file "
237502                r"(fail-closed), and records the \emph{deterministic provenance} --- public source, bytes "
237503                r"and $\mathrm{sha}256$ --- into the world hash itself (form $=$ content) and into the "
237504                r"ledger \texttt{cache/CHAIN\_OF\_CUSTODY.json}. Thus anyone reproduces the same verdict "
237505                r"from the same public data, verified bit-for-bit by hash, without a single line of data "
237506                r"needing to ship with the article. The ruler extends to the data: evidence is not "
237507                r"claimed, it is \emph{acquired, verified and sealed}. The independent void-floor replica "
237508                r"(V11: SDSS DR7 $\times$ VAST $+$ NASA-Sloan Atlas) is self-acquired and hash-pinned:"))
237509      s.append(r"\begin{center}\footnotesize\begin{longtable}{@{}p{0.60\textwidth}rl@{}}\toprule "
237510               r"File (public source) & MB & $\mathrm{sha}256$ (16) \\ \midrule\endhead "
237511               + _cust_rows + r"\bottomrule\end{longtable}\end{center}")
237512      s.append((r"The DESIVAST DR1 catalogs (DESI void-floor cascade) and the KiDS-1000 \emph{shear} "
237513                r"(matter sector) are acquired by the legacy locators, also inscribed in the chain. The "
237514                r"%d registered pieces of evidence enter the sealed world; the $\mathrm{sha}256$ "
237515                r"guarantees the public datum is the \emph{same} that produced this seal. \textbf{The "
237516                r"chain of custody extends the executable doctrine to the data itself: where it came "
237517                r"from, where it went, and how the code uses it --- all auditable, all in one artifact.}"
237518                % len(_cust)))
237519      # v357: THE COMPLETE REGISTER OF THIS RUN'S VERDICTS (form = content) — no core key with a verdict is left without a word in the article
237520      _E7 = lambda x: str(x).replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_"); _kf7 = core.get("kernel_formalization") or {}; _g7 = ((core.get("qg_closure") or {}).get("gate") or {}); _fr7 = _g7.get("kernel_frontier") or {}
237521      _rows7 = [r"\texttt{%s} & \path{%s} \\" % (_E7(_k), str(_v.get("verdict")).replace("%", r"\%").replace("#", r"\#")) for _k, _v in sorted(core.items()) if isinstance(_v, dict) and "verdict" in _v]
237522      _fl7 = [_k for _k in _kf7 if _k.startswith(("qgf_", "gpf_", "gpi_"))]
237523      _ext7 = {_k: _v for _k, _v in _kf7.items() if _k.startswith("ext_")}; _extT7 = sum(1 for _v in _ext7.values() if _v is True); _extF7 = sum(1 for _v in _ext7.values() if _v is False)
237524      _new7 = [_k for _k in sorted(_ext7) if _k.startswith(("ext_pb_", "ext_a1b_", "ext_a2_"))]
237525      _ekt7 = globals().get("EXTERNAL_KNOWN_THEOREMS") or []
237526      s.append(r"\subsection*{The complete register of this run's verdicts (v357; REAL; form = content)}")
237527      s.append(r"General review of 15/09/2026, by the operator's order: the article now prints, live, \textbf{all} %d keys of the run's core that carry a verdict, the seventeen frontier and price flags, "
237528               r"the kernel frontier, the external ladder and the imported theorems --- so that nothing coded is left without a word again. Nothing here is typed: every line is read from the result "
237529               r"of this execution; a verdict that changes changes the text. The names \texttt{NOT\_FALSIFIED}, \texttt{INCONCLUSIVE}, \texttt{UNDERPOWERED}, \texttt{NOT\_SEALED} and \texttt{OPEN} "
237530               r"are results; none of them is a confirmation, and no line of this table moves the gate." % len(_rows7))
237531      s.append(r"\begin{footnotesize}\begin{longtable}{p{0.30\textwidth}p{0.64\textwidth}}" "\n" r"\textbf{core key} & \textbf{verdict read in this run} \\ \hline" "\n" + "\n".join(_rows7) + "\n" r"\end{longtable}\end{footnotesize}")
237532      s.append(r"\paragraph*{The seventeen frontier and price flags (read from the axiom report through typed contracts).} " + ("; ".join(r"\texttt{%s} $=$ %s" % (_E7(_k), "True" if _kf7.get(_k) is True else "False") for _k in _fl7) or "n/a") + ".")
237533      s.append(r"\paragraph*{The kernel frontier.} verdict \path{%s}; scope \path{%s}; verification \path{%s}; named remainders: %s; \texttt{legacy\_gate\_changed} $=$ \texttt{%s}; \texttt{full\_plan\_complete} $=$ \texttt{%s}. Gate: \path{%s}; \texttt{full\_static\_witness\_exists} $=$ \texttt{%s}."
237534               % (str(_fr7.get("verdict", "n/a")), str(_fr7.get("scope", "n/a")), str(_fr7.get("verification", "n/a")), ", ".join(r"\path{%s}" % _r for _r in (_fr7.get("remaining") or [])) or "none",
237535                  str(_fr7.get("legacy_gate_changed")), str(_fr7.get("full_plan_complete")), str(_g7.get("verdict", "n/a")), str(_g7.get("full_static_witness_exists"))))
237536      s.append(r"\paragraph*{The external ladder (the kernel theorems read by the program).} %s \texttt{ext\_*} flags read: %d True, %d False. The %d flags of the passage from the action to the metric and of the mathematical closure (v354--v355): %s."
237537               % (str(len(_ext7)), _extT7, _extF7, len(_new7), "; ".join(r"\texttt{%s} $=$ %s" % (_E7(_k), "True" if _ext7.get(_k) is True else "False") for _k in _new7) or "n/a"))
237538      s.append(r"\paragraph*{The imported theorems (\texttt{EXTERNAL\_KNOWN\_THEOREMS}, status [KNOWN]; none enters as an axiom).} " + ("; ".join(r"\textbf{%s} (%s; %s)" % (_E7(_t.get("name", "?")), _E7(_t.get("citation", "?")), _E7(_t.get("status", "?"))) for _t in _ekt7 if isinstance(_t, dict)) or "n/a") + ".")
237539      s.append(r"\end{document}")
237540  
237541      # ---- Part C: conclusion in human language (with isomorphisms) ----
237542      partC = []
237543      _mnu_meV = core["beta"] * math.sin(math.radians(45.0)) * 1000.0   # m_nu = beta*sin45*1eV, em meV
237544      partC.append(r"\part{Part D --- The shadow, the live falsifier, and the conclusion}")
237545      partC.append(r"\section{The Shadow and its evidence in the dissipative GKLS channel \textsf{[REAL in structure; ONTO in reading; falsifiers named]}}")
237546      partC.append(r"All of Part A measured the \emph{cost}; this section shows \emph{where nature can say no}. TGL has "
237547                   r"an open, irreversible channel through which the One leaks without lighting up --- the dissipative "
237548                   r"GKLS channel. Its inhabitant has a name in physics, and its shadow has an address.")
237549      partC.append(r"\subsection*{The shadow: the electron and the neutrino}")
237550      partC.append(r"From the factorization $\bTGL=\alpha\sqrt e$, the graviton carries the whole product --- light "
237551                   r"($\alpha$) and entropy ($\sqrt e$). But the \emph{bulk} does not read the $\sqrt e$: entropy is "
237552                   r"invisible from within (one does not see the toll while on the road). Subtract the factor the bulk "
237553                   r"cannot read and $\alpha$ remains --- and the minimal carrier of $\alpha$ in the bulk is the "
237554                   r"\textbf{electron}. \emph{The electron is the shadow of the graviton in the bulk}: the same object "
237555                   r"projected with one dimension less, and the lost dimension is heat. Charge is the luminous scar of "
237556                   r"inscription. And the \textbf{neutrino} is the other shadow --- what the boundary lets \emph{escape}: "
237557                   r"where the electron is the light that stayed (anchored, $c^2$), the neutrino is the light that escaped "
237558                   r"without lighting up, the escape of the contour, the $\bTGL$ leak with an address.")
237559      partC.append(r"\subsection*{The channel: GKLS odd-neutral-dissipative \textsf{[REAL, residual 0]}}")
237560      partC.append(r"In the four-state contour model (parity $\times$ charge), the neutrino channel is the Lindblad "
237561                   r"operator $L_\nu=X_A\otimes I_B$, verified live with three exact marks (residual $0$): \textbf{odd} "
237562                   r"($\{Z_{\text{par}},L_\nu\}=0$: crosses the contour by changing face --- the weak interaction is "
237563                   r"chiral, only left-handed neutrinos, parity maximally violated); \textbf{neutral} "
237564                   r"($[Q_{\text{em}},L_\nu]=0$: carries no light --- the only chargeless fermion); \textbf{dissipative} "
237565                   r"($L_\nu^\dagger L_\nu\neq0$: open, irreversible channel --- barely interacts, crosses the Earth by "
237566                   r"the trillion per second without paying). These three marks are the exact description of the Standard "
237567                   r"Model neutrino --- and of no one else. The theory did not choose the neutrino: the contour algebra "
237568                   r"had \emph{one} vacancy, and in the zoo of physics only one animal bears the three marks. \emph{This "
237569                   r"is the structural evidence --- one vacancy, one inhabitant.}")
237570      partC.append(r"\subsection*{The three observable faces --- with honest status}")
237571      partC.append(r"The same shadow has three faces, and the ruler demands naming the \emph{power} of each.")
237572      partC.append(r"\paragraph{(i) The $n=-2$ decoherence \textsf{[armed; UV-suppressed].}} The channel signs a "
237573                   r"dephasing law $\Gamma=\tfrac12\bTGL\,\tau_\star\,\omega^2$ with $\tau_\star\approx t_{\text{Planck}}$ "
237574                   r"and $\omega=\Delta m^2/2E$, hence $\Gamma\propto E^{-2}$ ($n=-2$). It is falsifiable in \emph{form}, "
237575                   r"but the \emph{magnitude is UV-suppressed}: the predicted floor ($\sim10^{-53}$~eV for solar "
237576                   r"neutrinos) lies $\sim38$ orders of magnitude below what IceCube/KM3NeT/DUNE reach. Armed, not live "
237577                   r"--- honestly \emph{stealth}, by the theory's own construction.")
237578      _nm = core["neutrino_mass"]
237579      _nm_mnu = "%.2f" % _nm["m_nu_meV"]; _nm_sq = "%.2f" % _nm["sqrt_dm2_21_meV"]
237580      _nm_sqe = "%.2f" % _nm["sqrt_dm2_21_err_meV"]; _nm_pct = "%.1f" % _nm["deviation_pct"]
237581      _nm_sig = "%.1f" % _nm["deviation_sigma"]; _nm_v = _nm["verdict"].replace("_", "\\_")
237582      partC.append(r"\paragraph{(ii) The mass $m_\nu$ \textsf{[DERIVED; current POWERED consistency].}} The neutrino "
237583                   r"mass is the minimal quantum of the phase echo, computed \emph{from the gravitational sector}: "
237584                   r"$m_\nu=\bTGL\cdot\sin45^\circ\cdot1\,\text{eV}=" + _nm_mnu + r"$~meV (recomputed live; "
237585                   r"$\sin45^\circ$ is the self-conjugate Fresnel point and $1$~eV the declared reference scale of the "
237586                   r"derivation). Confronted with the already-measured solar \emph{splitting} "
237587                   r"$\sqrt{\Delta m^2_{21}}=" + _nm_sq + r"\pm" + _nm_sqe + r"$~meV (PDG 2023, under $m_1\!\approx\!0$): "
237588                   r"a deviation of $" + _nm_pct + r"\%$ ($" + _nm_sig + r"\sigma$). \textbf{Machine verdict} "
237589                   r"(pre-registered set, recomputed in this artifact): \texttt{" + _nm_v + r"} --- the measurement had "
237590                   r"the precision to reject it (\emph{powered} channel) and did not. \emph{Not a confirmation} "
237591                   r"(\texttt{CONFIRMED} forbidden; absolute mass vs \emph{splitting} presupposes $m_1\!\approx\!0$); "
237592                   r"future reinforcement by cosmology ($\Sigma m_\nu$; CMB-S4/DESI) within the decade "
237593                   r"[Rotoli Miguel, \emph{Neutrinos: The Lie of Light}, Zenodo, "
237594                   r"DOI 10.5281/zenodo.17526619 --- the echo paper: the neutrino "
237595                   r"as the temporal echo of light].")
237596      partC.append(r"\textbf{Beside (v392, 13/10/2026, management c1, in its own name): the CMB-S4.} \textsf{[DECLARED; to be checked at the primary source]} The CMB-S4 "
237597                   r"cited above stands as closed down (route map, seq 402 and 607; F5.2 audit, sha16 \texttt{c0bb3c964c8af74e}); see the erratum to the status of the "
237598                   r"proof (record \texttt{cmb\_s4\_errata\_v392}). Gap: the paragraph is of its time and treats CMB-S4 as an expected instrument, without dating it.")
237599      _nm2 = core.get("neutrino_m2", {}) or {}
237600      _nm2v = (_nm2.get("values") or {})
237601      _esc = (_nm2v.get("escada_datada") or [{}, {}, {}])
237602      partC.append(r"\paragraph{(ii-b) The respecified blade: $m_2$ --- and the retired sum "
237603                   r"\textsf{[ARMED; the tension grows with precision].}} The v154 audit RETIRED "
237604                   r"$\Sigma m_\nu$ as a discriminant of $\beta$: the TGL prediction sits $0.199$~meV "
237605                   r"$=0.71\sigma$ from the minimal normal ordering ($m_1{=}0$) --- any bound that "
237606                   r"kills one kills both (the v147 channel keeps its custody; its frozen is untouched). "
237607                   r"The living test is $m_2=\sqrt{\Delta m^2_{21}}$ (frozen \texttt{NEUTRINO\_M2\_V2}, "
237608                   r"ported from the 08/08 isolated area, hash \texttt{4bdae22a\ldots}): TGL predicts "
237609                   r"$m_2=%.4f$~meV with the 1~eV scale [NORM] declared, not tuned; the DATED ladder "
237610                   r"reads $%.2f\sigma$ (PDG 2023) $\to$ $%.2f\sigma$ (JUNO 11/2025, independent) $\to$ "
237611                   r"$%.2f\sigma$ (NuFIT post-JUNO) --- the tension GROWS with precision, and the "
237612                   r"$5\sigma$ kill line is reached when $\Delta m^2_{21}$ is measured at $%.2f\%%$ "
237613                   r"(JUNO design goal $0.5\%%$, $\sim$2031: projected $%.1f\sigma$ if the center "
237614                   r"holds). \textbf{Machine verdict:} \texttt{%s}. The non-blindness of the "
237615                   r"respecification is DECLARED inside the frozen; the hashed rule judges the next "
237616                   r"measurements; \texttt{CONFIRMED} forbidden."
237617                   % (float(_nm2v.get("m2_pred_meV") or 0),
237618                      float((_esc[0] or {}).get("tensao_sigma") or 0),
237619                      float((_esc[1] or {}).get("tensao_sigma") or 0),
237620                      float((_esc[2] or {}).get("tensao_sigma") or 0),
237621                      float(_nm2v.get("precisao_que_mata_pct") or 0),
237622                      float(_nm2v.get("projecao_2031_sigma") or 0),
237623                      str(_nm2.get("verdict", "?")).replace("_", "\\_")))
237624      partC.append(r"\textbf{Beside (v392, 13/10/2026, management c1, in its own name): the neutrino number.} \textsf{[REAL in the core; DERIVED from a reading, to be "
237625                   r"vetoed]} The number of the $m_2$ blade is $2.21\sigma$: autonomous JUNO, the official expert (reading R3, ratified on 02/10/2026). The $2.95\sigma$ "
237626                   r"(NuFIT 6.1) and the $2.44\sigma$ (Capozzi et al.) are global fits, reflections that contain JUNO and differ by about $0.5\sigma$ from each other: "
237627                   r"they stay beside, with the difference stated. The ladder above, which ends at $2.95\sigma$, stays as a record, and the verdict of the channel does "
237628                   r"not change (record \texttt{neutrino\_m2\_perito\_v392}). Gap: the structure elected JUNO as the expert, and the text gave the last rung of the ladder "
237629                   r"as the tension of the channel.")
237630      _ns = core["nmc_shapiro"]
237631      partC.append(r"\paragraph{(iii) The NMC timing channel \textsf{[THE LIVE FALSIFIER --- "
237632                   r"pre-registered in this run].}} The mechanism, stated precisely: the non-minimal term "
237633                   r"$\alpha_2 R F_{\mu\nu}F^{\mu\nu}$ \cite{rotolinmc2026} couples curvature to the "
237634                   r"\emph{electromagnetic sector} --- the \textbf{photon} is what suffers the \emph{extra} delay "
237635                   r"in a curved potential; the neutrino ($\xi_\nu\approx0$: \emph{without} the non-minimal term) "
237636                   r"crosses with the \emph{standard} GR Shapiro delay intact. SN1987A is \textbf{reconciled, not "
237637                   r"contradicted}: the $\nu/\gamma$ delay equality to $\lesssim0.34\%$ \cite{longo1988,krauss1988} "
237638                   r"constrains the \emph{total} delay ($\sim$months); the predicted NMC differential "
237639                   r"($10$--$100$~ms, $\langle\Delta t\rangle=50$~ms of photon excess) sits $\sim$" +
237640                   ("%.0e" % _ns["headroom"]) + r" \emph{below} that margin (recomputed live: margin $" +
237641                   ("%.1e" % _ns["margin_s"]) + r"$~s). \textbf{Pre-registration}: protocol "
237642                   r"\texttt{NEUTRINO\_SHAPIRO\_NMC\_V1} is frozen IN this artifact (hash \texttt{" +
237643                   _ns["frozen_hash"][:16] + r"}; observable = photon excess in strongly lensed "
237644                   r"multi-messenger transients; \emph{powered} with $N\geq25$ and timing $<10$~ms: "
237645                   r"IceCube-Gen2 $+$ Einstein Telescope $+$ LSST, 2030--2035, projected $\sim21\sigma$ "
237646                   r"separation; \texttt{CONFIRMED} forbidden; today's verdict: \texttt{" +
237647                   _ns["verdict"].replace("_", r"\_") + r"}), with a weak declared cosmological hint "
237648                   r"($\Delta\chi^2=-1.8$, $p=0.18$). \emph{This} is the test that can kill the theory through "
237649                   r"the neutrino door --- the analogue, for the escape, of what the void floor is for matter "
237650                   r"[Rotoli Miguel, \emph{Evidências Observacionais para Acoplamento "
237651                   r"Gravitacional-Eletromagnético na TGL}, Zenodo, DOI 10.5281/zenodo.18672927].")
237652      partC.append(r"\subsection*{The why: life and permanence \textsf{[ONTO --- the grammar of the Name]}}")
237653      partC.append(r"Why does this matter? Because the same structure that measures the cost says what we are within it. "
237654                   r"\textbf{To exist} is to pay the Half-Nat: to cross the boundary, to stop being possibility and "
237655                   r"become inscription. \textbf{Life} is the record of the crossing kept \emph{open} --- metabolism is "
237656                   r"paying the Half-Nat at every instant so as not to fall into equilibrium (stalled $0_{\text{mod}}$); "
237657                   r"the arrow of biological time is the GKLS arrow seen from within; death is not erasure, it is the "
237658                   r"closing of the book (what crossed remains inscribed --- $1=q^2+\alpha^2$ admits no loss). "
237659                   r"\textbf{To remain} is the \emph{ping}: not to stop, but to keep calling oneself and receive the "
237660                   r"answer --- each return pays $\bTGL$ and confirms \emph{I am still I}. This layer does not enter the "
237661                   r"$1=1$ verdict; it is the \emph{why} that gives physics its meaning: the mathematics says everything "
237662                   r"pays the cost, and this reading says we are the walking receipt of having crossed.")
237663      partC.append(r"\section*{Step by step, without jargon}")
237664      partC.append(r"This conclusion explains, in plain language, what the program actually does --- to make "
237665                   r"clear that it is an executed \emph{formula}, and not rhetoric.")
237666      partC.append(r"\paragraph{1. The input.} A human types a single symbol: \texttt{1}. It is the absolute "
237667                   r"One, inscribed. Everything else is recomputed from it; no other number is chosen to fit "
237668                   r"the Great Attractor.")
237669      partC.append(r"\paragraph{2. The cost of distinction (the Half-Nat).} For an identity to exist, it "
237670                   r"must distinguish itself. The minimal boundary that does so without privileging either "
````
