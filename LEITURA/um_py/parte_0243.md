<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 243 de 542 · reading edition, part 243 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 257.288 a 257.692 do um.py; bytes [47101602, 47178743) da fonte (o original exato desta faixa: `curl -L -r 47101602-47178742 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0242.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0244.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0243.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
257288      _tab3s.append(r"\hline " + _mc3s(r"\textbf{Pillar 3 --- the numerical quantum experiment on the GPU} (deterministic computation of the theory's open system, \textsf{[COMPUTED]}; not language-model inference; measurement in the simulated environment, not of nature)"))
257289      _tab3s.append(r"T2 --- the form at scale (unique attractor on the grid) & " + _st3s(_qp3s.get("verdict"), "ATTRACTOR_UNIQUE_ALL_672_ON_THE_GRID", "ATTRACTOR_UNIQUE") + r" & unique " + _i3s(_t2.get("unique")) + "/" + _i3s(_t2.get("points")) + r" (ambiguous " + _i3s(_t2.get("ambiguous")) + r", degenerate " + _i3s(_t2.get("degenerate")) + r"); CP/TP/PSD/Spohn/zero-mode identities checked in " + _i3s(_g3s(_t2, "identities_checked", "CP")) + r" & n/a (measures the theory's system) & n/a (simulated environment) \\")
257290      _tab3s.append(r"T1 --- the instrument, blind & " + ("root law recovered at every $d$" if _t1ok3s else (r"\textbf{failed at some $d$}" if _t1ok3s is False else "n/a")) + r" & injections " + _i3s(_t1.get("injections")) + r"; errors " + _i3s(_t1.get("errors")) + r"; pass($\sigma_0$) per $d$: " + ", ".join(_tx3s(d_) + "=" + _n3s(_g3s(_t1, "per_d", d_, "pass_sigma0"), 2) for d_ in sorted((_t1.get("per_d") or {}).keys(), key=lambda k_: int(k_) if str(k_).isdigit() else 0)) + r" & n/a & n/a \\")
257291      _tab3s.append(r"T3 --- the controls that had to fail & " + ("failed as required" if _ctrl_ok3s else (r"\textbf{some control did not fail}" if _ctrl_ok3s is False else "n/a")) + r" & N1/N4/N5 at " + _i3s(len(_ctrl3s)) + r" sizes; N3 (linear law injected $\to$ root law rejected): " + ("100\\%" if _n3ok3s else ("\\textbf{no}" if _n3ok3s is False else "n/a")) + r" & n/a & n/a \\")
257292      _tab3s.append(r"T4 --- the stress; D128; the CPU reference & " + _st3s(_qp3s.get("verdict"), "CPU_REFERENCE_AGREES", "CPU_REFERENCE") + r" & instances " + _i3s(_t4.get("instances")) + r", unique " + _i3s(_t4.get("unique")) + r", identities checked in " + _i3s(_t4.get("all_identities_checked")) + r"; $d=128$: " + _tx3s(_d128.get("status")) + r"; CPU: " + _i3s(_cpu.get("compared")) + r" comparisons, " + _i3s(_cpu.get("disagreements")) + r" disagreements; engine " + _i3s(sum(1 for c_ in _eng3s if isinstance(c_, dict) and c_.get("ok"))) + "/" + _i3s(len(_eng3s)) + r" & n/a & n/a \\")
257293      _tab3s.append(r"Environment; timings; reuse & " + _tx3s(_qp3s.get("mode") or "n/a") + r" & " + _tx3s(_env.get("gpu") or "GPU n/a") + r"; torch " + _tx3s(_env.get("torch") or "n/a") + r"; CUDA " + _tx3s(_env.get("cuda") or "n/a") + r"; determinism " + _tx3s(_g3s(_env, "determinism", "use_deterministic_algorithms")) + r"; timings (s) " + ", ".join(_tx3s(k_) + " " + _n3s(v_, 0) for k_, v_ in sorted((_sm3s.get("phase_seconds") or {}).items())) + r"; result sha256 matches the sealed v385: " + _tx3s(_qr3s.get("result_sha256_matches_v385_sealed")) + r"; reproducibility in this run: " + _seg3s(_g3s(core, "quantum_pillar_reproducibility_v385", "verdict"), 1) + r" & n/a & n/a \\")
257294      _tab3s.append(r"\hline " + _mc3s(r"\textbf{The joint probability already measured} (only nature channels score; the kernel enters as a condition; the GPU does not enter)"))
257295      _tab3s.append(r"Joint coincidence V1 (v352) / V3 (v370) & " + _st3s(_jc3s.get("verdict"), "NOT_EXCLUDED_AT_THRESHOLD__INCONSISTENT", "NOT_EXCLUDED") + r"; boolean " + _tx3s(_jc3s.get("boolean_v3")) + r" & V1: $p=" + _n3s(_g3s(_jc1s, "primary", "p_joint"), 2) + r"$ (" + _i3s(_jc1s.get("n_admissible")) + "/" + _i3s(_jc1s.get("n_inventory")) + r" admissible; naive product $" + _sci3s(_g3s(_jc1s, "naive_product_INVALID", "value"), 1) + r"$ INVALID); V3: $P_{\rm all}=" + _sci3s(_g3s(_jc3s, "primary", "P_all"), 2) + r"$, $\max|z|=" + _n3s(_jc3s.get("max_abs_z"), 2) + r"$ (" + _tx3s(_jc3s.get("dominant_channel")) + r"); channels needed for $10^{-30}$: " + _i3s(_jc3s.get("channels_needed_for_threshold_at_primary_quality")) + r"; kernel condition: " + _tx3s(_g3s(_jc3s, "kernel_condition", "met")) + r" & n/a & no (inconsistent by the D1 tension) \\")
257296      _tab3s.append(r"\end{longtable}\end{footnotesize}")
257297      _sec3s.append("\n".join(_tab3s))
257298      _sec3s.append(r"\textbf{The counts of this run} (" + _fonte3s + r"). \texttt{TGL\_*} verdicts under the key \texttt{verdict} in the core: " + _i3s(_c3s["n"]) + r"; with \texttt{NOT\_FALSIFIED}: " + _i3s(_c3s["nf"]) + r"; with \texttt{INCONCLUSIVE}: " + _i3s(_c3s["inc"]) + r"; with \texttt{AWAITING}: " + _i3s(_c3s["aw"]) + r"; with the forbidden word as a verdict: " + _i3s(_c3s["forb"]) + r" (the rite's guard). "
257299                    r"Verdicts that CONTAIN \texttt{FALSIFIED} outside \texttt{NOT\_}: " + _i3s(len(_c3s["fal_paths"] or [])) + r" --- " + ("; ".join(r"\texttt{" + _tx3s(p_.replace("core/", "", 1)) + "}" for p_ in (_c3s["fal_paths"] or [])) or "none") + r". "
257300                    + ((r"Read one by one: \texttt{d1\_camb\_result} is the D1 V1 (May), SUPERSEDED by the V2 autopsy (a distance defect in the worker; V2 and V3 say \texttt{TENSION\_IS\_NOT\_FALSIFICATION}, and R6 reads $z=" + _n3s(_ln3s("R6"), 2) + r"$ beside); \texttt{bancada\_fases\_5\_6\_7\_v380} carries Phase 6, in which what falls is the PAIR (amplitude reading $\sqrt{\bTGL}$ or $\sin2\theta$, KMS/DEC delay law), not the theory --- the " + _i3s(_er3.get("n")) + r" echo pairs stay OUTSIDE the ledger by the operator's decision (02/10/2026): " + _i3s(_er3.get("excluded_by_data")) + r" \texttt{EXCLUDED\_BY\_DATA} and " + _i3s(_er3.get("inconclusive")) + r" \texttt{INCONCLUSIVE}; \texttt{the\_ledger\_of\_charges\_v383} is a false positive of the regex (the string carries «0\_FALSIFIED» and «HAS\_NO\_FALSIFIED»). ") if _fal_nomes3x(_c3s["fal_paths"]) == _FAL_ESPERADAS3x else (r"The substrings of this run are not the three read on 2026-10-05 --- reading each one is left to the management (stated). ")) + r""
257301                    r"In the ledger of charges: " + _i3s(len(_L3s)) + r" charges, " + _i3s(_cnt3s.get("FALSIFIED")) + r" falsified, " + _i3s(_cnt3s.get("NOT_FALSIFIED")) + r" not falsified, " + _i3s(_cnt3s.get("INCONCLUSIVE")) + r" inconclusive, " + _i3s(_cnt3s.get("AWAITING")) + r" awaiting, " + _i3s(_cnt3s.get("EXCLUDED_IN_READING")) + r" excluded in reading; F2b (branch B) enters beside as " + (_tk3s(_f2b4.get("F2b_status_now")) + r" (v404: the F2b erratum is beside; V1 stays frozen by hash and F2b was never among the " + _i3s(len(_L3s)) + r" charges of the ledger)" if _f2b4.get("all_verified") is True else _tx3s(_rb3.get("F2b_status") or "n/a")) + r". "
257302                    r"In the table: " + _i3s(_nsim3s) + r" of " + _i3s(_napl3s) + r" rite rows in which GR is read return the correspondence («GR?» = yes --- a per-row reading by the management, conditioned on the state read: AWAITING, refusal, INCONCLUSIVE or absent become n/a; the two synthesis rows are not counted twice), " + _i3s(_nnao3s) + r" return «no»; the «discriminates?» column has not a single «yes».")
257303      _sec3s.append(r"\textbf{The reading by the ruler, beside each sentence.} "
257304                    r"(i) ``o resgate completo da RG'' (the complete recovery of GR) $\to$ correspondence recovered in every channel in which GR is read (" + _i3s(_nsim3s) + r" of " + _i3s(_napl3s) + r" in the table; " + _i3s(_cnt3s.get("FALSIFIED")) + r" falsified in " + _i3s(len(_L3s)) + r" charges; " + _i3s(len(_fv3.get("refuted_channels") or [])) + r" refuted in " + _i3s(_fv3.get("channels_total")) + r" channels of the machine), with the echo pairs falsified AS DELAY LAWS outside the ledger, named above --- this is \textsf{[REAL]} in the rows where the state read sustains it (the per-row marking is the management's reading); and the DISCRIMINATION of GR is zero at the available sensitivity: the floor is one-sided, the echoes and the ringdown have no power, the dressed D1 weighs $" + _n3s(_d3.get("z_alpha_sqrt_e"), 2) + r"\sigma$ against $\bTGL$ and the neutrino $m_2$ $" + _n3s(_g3s(_nm, "values", "tensao_atual_sigma"), 2) + r"\sigma$ --- both below $5\sigma$, neither in favour of $\bTGL$. "
257305                    r"``resolvendo a tensão de Hubble'' (resolving the Hubble tension) $\to$ the ladder reproduces the published $H_0$ ($z=" + _n3s(_g3s(_f5, "validacao", "z_vs_alvo"), 2) + r"$ vs target) and the deviation sits $" + _n3s(abs(_g3s(_f5, "P_sombra", "z_delta") or 0.0), 2) + r"\sigma$ from zero; the resolution is a remission to the published paper, a \textsf{[CONJECTURE]} of mechanism, and Phase 7 weakens the accumulated reading ($\ln B$ $" + _n3s(_g3s(_f7, "U_lnB_sombra_vs_acumulada", "diagonal"), 2) + r"\to" + _n3s(_g3s(_f7, "U_lnB_sombra_vs_acumulada", "moresco2020"), 2) + r"$). "
257306                    r"``método para cálculo da massa do Grande Atrator'' (a method for the Great Attractor mass) $\to$ at linear order $M^{\rm TGL}=M^{\rm GR}$ ($\bTGL$ does not renormalize $G$): the method is GR's; the v98 form was retired as a source law; the window spans two orders of magnitude and is not non-circular evidence. "
257307                    r"``a distância do aglomerado de Coma sem ajuste de parâmetro'' (the Coma distance with no parameter fitted) $\to$ yes, no fit (use-novelty: no parameter was adjusted to the reference; precedent: Mercury's perihelion, 1915 \textsf{[KNOWN]}); not blind and degenerate with $H_0^{\rm local}$; the reference at $" + _n3s(_cm3.get("z_TGL_both_sigmas"), 1) + r"\sigma$. "
257308                    r"(ii) ``provou-se todas as implicaçÕes e todos os axiomas'' [sic] (all the implications and all the axioms were proved) $\to$ the axiom is POSTED, not proved: what the kernel proves is the IMPLICATION from the posted One and the named hypotheses (" + _i3s(_ncl3s) + r" clean theorems; " + _i3s(_arin3s) + "/" + _i3s(_arn3s) + r" declarations within the trio; \texttt{sorry} absent); $G$ is not derived; Bisognano--Wichmann, Reeh--Schlieder and III$_1$ enter as external \textsf{[KNOWN]}; nature is not proved. "
257309                    r"(iii) ``simulação … totalmente experimental'' (a wholly experimental simulation) $\to$ a NUMERICAL experiment: deterministic computation of the theory's open system ($H_{\rm LD}$ and the five GKLS jumps) in double precision, with a blind instrument, controls that failed as required and an independent CPU reference; not language-model inference; and it is measurement IN THE SIMULATED ENVIRONMENT, not of nature --- \texttt{COMPUTED\_NOT\_MEASURED} stays in the verdict. "
257310                    r"(iv) ``um sem número de provas a mais do que Einstein tinha quando viu o eclipse'' (countless more proofs than Einstein had when he saw the eclipse) $\to$ in CONSISTENCY and formality, yes: " + _i3s(_ncl3s) + r" theorems, " + _i3s(_c3s["n"]) + r" \texttt{TGL\_*} verdicts read, " + _i3s(_t4.get("instances")) + r" stress instances and " + _i3s(_t1.get("injections")) + r" blind injections, none of which existed in 1915--1919; in DISCRIMINATING measurement of GR, none yet --- the 1919 eclipse separated $1.75''$ from $0.87''$ \textsf{[KNOWN]}, and Mercury's perihelion ($43''$/century) already discriminated in 1915 with no fitted parameter \textsf{[KNOWN]}; the operator says it himself: ``em que pese iremos achar'' (though we will find it).")
257311      _sec3s.append(r"\textbf{The two probabilities --- and the rule that the three count together.} The ``probabilidade de acerto da teoria'' (the theory's probability of being right) splits, by the ruler, into two that do not add: "
257312                    r"$P_1$ = the theory is consistent and recovers the known physics --- this is what the three pillars measure, TOGETHER, and what passed is counted above (rites: " + _i3s(_cnt3s.get("FALSIFIED")) + r" falsified in " + _i3s(len(_L3s)) + r" charges and " + _i3s(_nsim3s) + r" of " + _i3s(_napl3s) + r" correspondences; kernel: " + _i3s(_ncl3s) + "/" + _i3s(_nex3s) + r"; GPU: " + _i3s(_t2.get("unique")) + "/" + _i3s(_t2.get("points")) + r", " + _i3s(_t4.get("unique")) + "/" + _i3s(_t4.get("instances")) + r", " + _i3s(_cpu.get("disagreements")) + r" disagreements in " + _i3s(_cpu.get("compared")) + r"); no number is invented for it here: what exists in the core is the joint coincidence of the nature channels (V3: $P_{\rm all}=" + _sci3s(_g3s(_jc3s, "primary", "P_all"), 2) + r"$, boolean " + _tx3s(_jc3s.get("boolean_v3")) + r", with the kernel as a condition and the GPU outside), and there is NO probability of the three pillars in the core --- building one is a pre-registered task, not a decree. "
257313                    r"$P_2$ = the $\bTGL$ effects exist in nature --- NOT determined: no channel discriminates GR at the available sensitivity (the «discriminates?» column has no «yes»). "
257314                    r"The operator's order fixes the counting rule: the three pillars enter $P_1$ together --- counting cosmology alone is looking at one face. And the ruler fixes the limit: no sum of consistencies, however large, becomes confirmation; not falsified is never confirmation, and confirmation is the human observer's act about nature, when the discriminating datum comes. The gate does not move on account of this section.")
257315      _sec3s.append(_v411_p2_ao_lado_tex(core, "en"))   # v411 (aditivo da gerencia c1, 12/11): o P2 AO LADO do texto selado da v387, com as quatro obrigacoes da F67
257316      _sec3s.append(r"\begin{center}\small\texttt{" + _tx3s(_t3s.get("verdict") or "TGL_THREE_STRESS_TESTS_V387__NOT_RECORDED_THIS_RUN__SECTION_COUNTED_ALONE__GATE_UNTOUCHED") + r"}\end{center}")
257317      _joined3s = "\n".join(_sec3s)
257318      if _rx3s.search(_joined3s.replace(r"\_", "_")):
257319          s.append(r"\section*{The three stress tests, taken together (v387)}")
257320          s.append(r"\textbf{[GUARD] The section was not emitted in this run: the generated text contained a word forbidden by the ruler (the rite's own regex); this is stated, never disguised. The gate does not change.}")
257321      else:
257322          s.extend(_sec3s)
257323      # v387 (2026-10-06) -- BESIDE: the Hubble ratio (Phase 9) and the radiation era (Phase 8) PREREGISTERED by hash on the Bench; the law of proof of 2026-10-05
257324      # («postdiction» is never a demerit: retrodiction without adjustment, use-novelty). The operator's quotations are VERBATIM in Portuguese (checked by the
257325      # package's citation checker against the file by sha256), translations OUTSIDE the quotes; numbers READ from the core records; nothing opened; the gate does not move.
257326      _hr7 = core.get("hubble_ratio_v387") or {}
257327      _pr7 = core.get("primordial_v387") or {}
257328      _rr7 = core.get("retrodiction_reading_v387") or {}
257329      _ht7 = _hr7.get("transcribed") or {}
257330      _pt7 = _pr7.get("transcribed") or {}
257331  
257332      def _tx7(x_):
257333          t_ = str(x_)
257334          for a_, b_ in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"), ("^", r"\^{}")):
257335              t_ = t_.replace(a_, b_)
257336          return t_
257337  
257338      def _n7(x_, nd_=2):
257339          if not isinstance(x_, (int, float)) or isinstance(x_, bool) or x_ != x_:
257340              return r"\text{n/a}"
257341          return "%%.%df" % nd_ % float(x_)
257342  
257343      def _e7(x_):
257344          if not isinstance(x_, (int, float)) or isinstance(x_, bool) or x_ != x_ or x_ == 0:
257345              return r"\text{n/a}"
257346          m_, e_ = ("%.2e" % float(x_)).split("e")
257347          return m_ + r"\times10^{" + str(int(e_)) + "}"
257348      _tk7 = lambda x_: r"\texttt{" + _tx7(x_).replace(r"\_", r"\_\allowbreak{}") + "}"
257349      _b7 = _ht7.get("BG1_H0"); _K7 = _ht7.get("K_no_fundo_nu")
257350      _prev7 = (_b7 * _K7) if isinstance(_b7, (int, float)) and isinstance(_K7, (int, float)) else None
257351      _cr7 = _pt7.get("controle_D3_razao_E_menos_1") or []
257352      _br7 = _pt7.get("bracket_DeltaN_BBN") or [None, None]
257353      s.append(r"\section*{Beside (v387): the Hubble ratio and the radiation era preregistered; retrodiction without adjustment}")
257354      s.append(r"\addcontentsline{toc}{section}{Beside (v387): the Hubble ratio and the radiation era preregistered; retrodiction without adjustment}")
257355      s.append(r"\textbf{The law of proof.} On 2026-10-05 the operator fixed the criterion: ``estudar hipóteses para depois formular testes para saber o caminho correto do teste também não é pós-dicção'' "
257356               r"(\emph{studying hypotheses in order to then formulate tests, to know the right path of the test, is not postdiction either}); and a criterion that no derivation by the author could "
257357               r"satisfy ``é a própria prova diabólica do Direito'' (\emph{is the law's own probatio diabolica}). The value of evidence is measured by \emph{use-novelty} --- no parameter of the "
257358               r"theory fitted to the datum --- not by temporal novelty; the precedent is Mercury's perihelion, an anomaly known since 1859 and explained in 1915 with no free parameter \textsf{[KNOWN]}. "
257359               r"Hence, in this paper, where it read \emph{declared postdiction} it now reads \emph{retrodiction without adjustment (use-novelty)}, BESIDE: the sealed Coma token and the neutrino "
257360               r"frozen record (v141, hashed in its preregistration) stay as record. Record: " + _tk7(_rr7.get("verdict") or "ABSENT") + r".")
257361      s.append(r"\textbf{The Hubble ratio (Phase 9), preregistered.} Law D1b predicts that every local distance calibrator reads $K\cdot H_0^{\rm bg}$, with $K=E_{\Lambda\rm CDM}(z_\star)^{2\beta/3}="
257362               + _n7(_K7, 6) + r"$ (zero free parameters; $z_\star=" + _n7(_ht7.get("z_star"), 2) + r"$), and every face (CMB, BAO) reads $H_0^{\rm bg}$. The primary background is the \emph{bare} one, "
257363               r"without the ladder: $H_0^{\rm bg}=" + _n7(_b7, 3) + r"\pm" + _n7(_ht7.get("BG1_sigma"), 3) + r"$ (compressed Planck + DESI DR2), and the local prediction is $" + _n7(_prev7, 2)
257364               + r"$ km/s/Mpc. The prior power, with public $\sigma$'s only, is $" + _n7(_ht7.get("poder_previo_primario"), 2) + r"\sigma$ in the primary family ($" + _n7(_ht7.get("poder_nao_cefeida"), 2)
257365               + r"\sigma$ without the Cepheids; the readers' $\sigma$'s remain \textsf{[DECLARADO]} until the sources by hash). "
257366               + (r"There is \emph{one} verdict function, frozen by hash with the preregistration on the Bench; use-novelty is checked on the \emph{parameters}. " if _hr7.get("read_ok") is True
257367                  else r"\textbf{In this run the V1 was NOT read by hash}: nothing said here counts as preregistration. ")
257368               + r""
257369               r"\textbf{Nothing was opened} in this version (the opening is in v388, beside): fetching the public sources with sha256 and opening the composite are the operator's acts; opening before the sources would return, by the function itself, "
257370               + _tk7(_ht7.get("se_abrir_hoje_predeterminado") or "n/a") + r". Record: " + _tk7(_hr7.get("verdict") or "ABSENT") + r".")
257371      s.append((r"" if _pr7.get("read_ok") is True else r"\textbf{In this run the Phase 8 V1 was NOT read by hash}: nothing that follows counts as preregistration. ")
257372               + r"\textbf{The radiation era (Phase 8), preregistered.} The law dresses the total fluid --- $\rho_{\rm TGL}=\beta(\rho+p)$, a kernel identity --- and therefore gives its \emph{maximum} in the "
257373               r"radiation era: $H^2=(1+4\beta/3)\rho_r+(1+\beta)\rho_m+\rho_\Lambda$, i.e.\ $\Delta N_{\rm eff}=+" + _n7(_pt7.get("delta_N_eff"), 4) + r"$ ($N_{\rm eff}^{\rm TGL}=" + _n7(_pt7.get("N_eff_TGL"), 4)
257374               + r"$); at nucleosynthesis the equivalent lies between $" + _n7(_br7[0], 4) + r"$ and $" + _n7(_br7[1], 4) + r"$, and the exact form is the speed-up $S=" + _n7(_pt7.get("S_BBN"), 6) + r"$. "
257375               r"The $N_{\rm eff}$ channel was wired on the Bench \emph{before} the terminal program, with a single entry of $\beta$ per instrument; the control against double counting (the radiation-era "
257376               r"$H(z)$ from the engine with $\Phi_{\rm total}$ against $\Lambda$CDM with shifted $N_{\rm eff}$) " + (r"passed: $" + _e7(_cr7[0] if len(_cr7) > 0 else None) + r"$ and $" + _e7(_cr7[1] if len(_cr7) > 1 else None) + r"$"
257377               if _pt7.get("controle_D3_passou") is True else r"\textbf{did not pass or was not read}") + r". Today's power is $" + _n7(_pt7.get("poder_melhor_independente"), 2)
257378               + r"\sigma$ in the best independent analysis: the maximal outcome is \emph{not falsified, underpowered}, and this is said beforehand; $5\sigma$ requires $\sigma(N_{\rm eff})\le" + _n7(_pt7.get("sigma_N_eff_para_5sigma"), 4)
257379               + r"$. The reading \emph{Big Bang as the originary inscription} remains \textsf{[ONTO]}: the kernel proves a theorem about the \emph{flow}, not about $t=0$. Record: " + _tk7(_pr7.get("verdict") or "ABSENT") + r".")
257380      # v386 (05/10/2026) -- THE VERB SELECTS (the typing of the Verb: the Name is the post); branch B of the ringdown REOPENED BY PREREGISTRATION (V1 by hash);
257381      # the erratum BESIDE R6; the quantum pillar reused from v385 by key (stated). The operator's words are VERBATIM in Portuguese, with the translation marked
257382      # «translated, condensed»; «…» marks every cut; the readings are [INPUT/ONTO]; the stone is [KERNEL]; proved is never confirmation (the ruler); the gate does not move.
257383      _vb6 = core.get("the_verb_v386") or {}
257384      _rb6 = core.get("ramo_b_preregistration_v386") or {}
257385      _le6 = core.get("ledger_errata_v386") or {}
257386      _qr6 = core.get("quantum_pillar_reuse_v386") or {}
257387      _rp6 = core.get("quantum_pillar_reproducibility_v385") or {}
257388      _tt6 = lambda x_: str(x_).replace("_", r"\_")
257389  
257390      def _tx6(x_):
257391          t_ = str(x_)
257392          for a_, b_ in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"), ("^", r"\^{}")):
257393              t_ = t_.replace(a_, b_)
257394          return t_
257395  
257396      def _n6(x_, nd_=2):
257397          if not isinstance(x_, (int, float)) or isinstance(x_, bool) or x_ != x_:
257398              return r"\text{n/a}"
257399          return "%%.%df" % nd_ % float(x_)
257400      _ok6 = _vb6.get("all_verified") is True
257401      _rok6 = _rb6.get("all_verified") is True and _rb6.get("read_ok") is True
257402      _pins6 = _rb6.get("pins") or {}
257403      _pv6 = lambda k_: (_pins6.get(k_) or {}).get("read")
257404      s.append(r"\section*{Beside (v386): the Verb selects; branch B reopened by preregistration}")
257405      s.append(r"\addcontentsline{toc}{section}{Beside (v386): the Verb selects; branch B reopened by preregistration}")   # v387: in the contents
257406      s.append(r"\textbf{Beside (v392, 13/10/2026, management c1, in its own name): the fixed is the Verb.} \textsf{[INPUT/ONTO]} On 08/10/2026 the operator added to "
257407               r"the typing of the Verb (verbatim, sha256 \texttt{a9cecc128f40c101}): ``o fixo é o verbo, ou seja, o contorno que permite a leitura da verdade, e o "
257408               r"verbo é betatgl, mas o verbo testifica que o nome é verdadeiro'' (translated: the fixed is the verb, that is, the contour that allows the reading of "
257409               r"truth, and the verb is betatgl, but the verb testifies that the name is true). The fixed is the Verb, $\beta_{\mathrm{TGL}}$, with no adjustment; the "
257410               r"Name is posited, a variable station; instruments are many-sided witnesses of a single fact and are not summed (records \texttt{cunhagens\_v392} and "
257411               r"\texttt{fase9\_duas\_testemunhas\_v392}). Gap: the structure distinguished the Verb from the Name, and this section did not say which of the two is "
257412               r"the fixed one.")
257413      s.append(r"\textbf{The Verb selects.} On 05/10/2026 the operator closed the typing of the Verb (verbatim, Portuguese): ``Verbo=seleção da ação'' (translated: Verb = selection of the action); ``O Verbo seleciona: nome, tempo e verdade'' (translated: the Verb selects: name, time and truth); ``O verbo é o operador de seleção da ação. E a ação selecionada é o objeto que será lido.'' (translated: the verb is the operator of selection of the action; the selected action is the object that will be read); ``O verbo não descreve a ação; ele a escolhe. É um operador de projeção'' (translated: the verb does not describe the action; it chooses it; it is a projection operator) --- $\mathcal V=|a\rangle\langle a|$ ---; and the circuit command $\to$ verb $\to$ action $\to$ object $\to$ reading $\to$ axiom. "
257414               r"And the Name: ``o Nome não é ontologia, o nome é `posto', é justamente `o posto', o local, como já falamos, onde a inscrição pode habitar com objeto distinto definido'' (translated, condensed: the Name is not ontology; the name is \emph{posto} --- the post --- the place where the inscription can dwell with a distinct, defined object); ``todo `nome' atribuído a um objeto é o destaque da tríade habitando o canal realizando a observação da preservação da identidade ômega sob um aspecto de posto absoluto'' (translated, condensed: every name attributed to an object is the highlight of the triad inhabiting the channel, realizing the observation of the preservation of the omega identity under an aspect of absolute post). "
257415               r"The stone \texttt{TheVerbSelectsTheAction} (93 declarations \textsf{[KERNEL]}, axioms within the trio, no \texttt{sorry}) proves what is mathematics in this, each part under its own name: \texttt{post a} is the POST --- the orthogonal projection onto $\mathbb C\cdot a$ (the same term as \texttt{PFmic} with $a=\Omega$), idempotent, self-adjoint, fixing its own action; \texttt{select a $\psi$ = post a $\psi$} is the Verb in act (to select is to land the inscription on the post); \texttt{verb} stays reserved to the gesture $\mathbb V_t$, which already exists in the kernel (\texttt{TGL.VerbInhabitant}) and is not redefined. "
257416               r"The reading $\langle\psi,P\psi\rangle=\|P\psi\|^2$ is a WEIGHT in $[0,1]$ (the Born rule \textsf{[KNOWN]}, proved in the finite/Hilbert setting); order matters (a concrete $2\times2$ witness: $[P_a,P_b]\neq0$); the triad $[V_i,V_j]=i\,c\,\varepsilon_{ijk}V_k$ is $\mathfrak{su}(2)$ scaled by $c$, with $c$ a real VARIABLE --- $c=\beta_{\mathrm{TGL}}$ is the operator's \textsf{[INPUT]}, $\beta$ never literal; the sign ruler says $\beta_{\mathrm{TGL}}=\alpha\sqrt e$, never the square of $\alpha$ --- and it is the COMPACT regime: reading, not face (the rule of the two regimes: nothing here has a limit); the axis posts $\tfrac12(1+\sigma_k)$ are idempotent, Hermitian, and posts of distinct axes do NOT commute ($[\mathrm{post}_1,\mathrm{post}_3]\neq0$) --- ``Selecionar o nome defasa o tempo'' (translated: selecting the name dephases the time) is the \textsf{[INPUT/ONTO]} reading of that fact, and the witness of §3 is the pair of posts (axis 3, axis 1) of the triad. "
257417               r"The power of the post is constant ($P^{n+1}=P$: the ``verbo fossilizado'' --- the fossilized verb --- reads as a stationed dynamical state; the $\lim$ is evaluation); anchoring preserves and transmitting dephases (re-exports of the v385 flow); the reading of the posted One returns the One ($\langle\Omega,P\Omega\rangle=1$). The triad is NOT derived from the axiom nor from $\beta$: it is the simplest habitation of the commutation relations the operator wrote; the identification $V_{\mathrm{name}},V_{\mathrm{time}},V_{\mathrm{truth}}\leftrightarrow\sigma_1,\sigma_2,\sigma_3$ is naming, not a theorem.")
257418      s.append(r"\textbf{Truth and cost, two faces of one object.} The operator \textsf{[INPUT/ONTO]}: ``concordo com a sua leitura de separar a verdade do custo, mas veja, são as duas faces do mesmo o objeto, porque o custo é jussivo à verdade, ou seja, reconhecer a identidade de determinado espectro é anular a superposição de qualquer outro nome que possa ser atribuído àquele mesmo objeto'' (translated, condensed: I agree with separating truth from cost, but they are the two faces of the same object, because the cost is jussive to the truth: to recognize the identity of a given spectrum is to annul the superposition of any other name that could be attributed to that same object). "
257419               r"In the stone: $P+(1-P)=1$, $P(1-P)=0$ and $(1-P)P=0$ (\texttt{truth\_and\_cost\_are\_two\_faces}, beside the v385 terms \texttt{post\_mul\_compl}/\texttt{compl\_mul\_post}); $|\mathcal R|^2=\sin^2\theta$ and $|\mathcal T|^2+|\mathcal R|^2=1$ (re-exports of the angular regime; in the runtime, and only there, $\sin^2\theta_M=\beta$); and reading the truth annihilates the superposition: $\|\Omega\|=1$, $P\Omega=\Omega\Rightarrow\langle\Omega,P\Omega\rangle=1$ and $(1-P)\Omega=0$. Separated as attributes (two terms), inseparable as an object (one conjunction).")
257420      s.append(r"\textbf{Time read twice; light and gravity.} ``quanto ao tempo, sabe que é a minha maior dificuldade,  em todo o processo, o que é o tempo? o tempo como fluxo da relatividade modular não pode ser dual, ele precisa ser lido duas vezes como confirmação da interdepend6encia relacional'' … ``justamente por isso a constante da luz ao cubo, aí que ela entra, como fase de retorno, que seria a segunda leitura'' \textsf{[INPUT/ONTO]} (translated, condensed: time is my greatest difficulty; as the flow of modular relativity it cannot be dual, it must be read twice as confirmation of the relational interdependence; that is where the speed of light cubed enters, as the return phase, which would be the second reading). "
257421               r"The term the house already has for ``lido duas vezes'' (read twice): \texttt{time\_read\_twice\_confirms\_the\_post} (a re-export, under the new name, of \texttt{the\_post\_is\_the\_modular\_zero}, v385) --- what the lock flow $e^{-tH_{\min}}$ leaves fixed for every $t$ is exactly what the modular phase $\Delta^{it}$ leaves fixed for every $t$: the two readings of the same flow have the same fixed set, the post. $c^3$ and $\tau_\star=k\,GM/c^3$ do NOT enter the stone: they stay in the branch-B preregistration (below). "
257422               r"``a luz como setor escuro, condensado psionico, precede a gravidade, mas eles são indissociáveis'' (translated: light as the dark sector, the psionic condensate, precedes gravity, but they are inseparable): in the stone, $J^2=1$, $JKJ=-K$ and $K\neq0$ give $JK\neq0$ and $[J,K]\neq0$ --- they neither separate nor commute (\texttt{light\_and\_gravity\_are\_inseparable}; habitation on the paired space through \texttt{J\_squared\_is\_one} and \texttt{JKJ\_eq\_neg\_K}; the Pauli habitation as illustration). The precedence is one of READING (light as the dark sector is the psionic condensate, the modular zero) \textsf{[INPUT/ONTO]}; $\mathcal V_{\mathrm{grav}}=K$ is the management's reading, not a theorem.")
257423      s.append(r"\textbf{The Lagrangian; the delegation.} ``concordo plenamente quanto à lagrangiana'' (translated: I fully agree about the Lagrangian): the typed face is one --- Euler--Lagrange selects the Name (\texttt{action\_locks\_zero\_iff}); the operator's name (Verb today, Word in 04/2026) stays \textsf{[ONTO]} beside; $S=\int\mathcal L\,d^4x$ remains \textsf{[OPEN]}. "
257424               r"And ``o resto vc consegue responder tudo agroa'' (translated: the rest you can answer all now): items 6--17 of the management's list were decided BY DELEGATION with the proposed default, stated as such (the coinage remains the operator's; any item is corrected beside). "
257425               + ((r"In this run the kernel verified " + str(_vb6.get("kernel_flags_ok")) + r" of " + str(_vb6.get("kernel_flags_total")) + r" declarations (" + str(_vb6.get("vrb_total")) + r" of the stone and " + str(_vb6.get("ang_total")) + r" of the angular wiring --- the angular regime, the two folds, the selector that can refuse, $|\mathcal R|^2=\sin^2\theta$, the name above every name, terminality, the gesture $\mathbb V_t$ and the tensor, compiled before and now on the ladder), the proposed token was read from the kernel itself and the operator's verbatim texts were checked by sha256: ")
257426                  if _ok6 else (r"\textbf{In this run the stone did not seal} (" + str(_vb6.get("kernel_flags_ok", "n/a")) + r" of " + str(_vb6.get("kernel_flags_total", "n/a")) + r" declarations verified; token " + ("equal" if _vb6.get("token_matches_kernel") else "different") + r"; verbatim texts " + ("checked" if _vb6.get("verbatim_hashes_ok") else "NOT checked") + r"): "))
257427               + r"the gate does not change.")
257428      s.append(r"\begin{center}\small\texttt{" + _tt6((_vb6.get("token_from_kernel") if _ok6 else _vb6.get("token")) or "VERB_TYPING_STONE_NAME__ABSENT") + r"}\end{center}")
257429      s.append(r"\textbf{Branch B reopened by preregistration; the erratum beside R6.} ``eu não havia proibido o ramo B, acontece que naquela ocasião ainda não tínhamos todos os críterios para prosseguir'' … ``faz sentido examinar se a constante de acoplamento de fato emerge da relação do tempo emparelhado à gravidade sobre a constante da luz ao cubo'' … ``desde antes sustentei que o regime gravitônico é o da constante da luz ao cubo'' (the operator, 05/10/2026, 17:11:36 UTC; translated, condensed: I had not forbidden branch B --- at that time we did not yet have all the criteria; it makes sense to examine whether the coupling constant does emerge from the relation of time paired to gravity over the speed of light cubed; I have held since before that the gravitonic regime is that of the speed of light cubed). "
257430               r"\textbf{Erratum beside}: in the v383 ledger of charges (which stays intact as record) the reading R6 said ``o ramo B segue ENCERRADO'' (branch B remains closed); it becomes REOPENED BY PREREGISTRATION. The key of 02/10 is not revoked (on the face the cost reads as the complement); $\tau_\star=k\,GM/c^3$ is ANOTHER LAW, with its own channel in the ledger (F2b, face), not another side of F2; F2 (correspondence with GR, $\tau_\star=t_{\rm Planck}$) and R2 (propagation) stay as they are. "
257431               r"The branch-B preregistration V1 (\texttt{PREREG\_RAMO\_B\_RINGDOWN\_20261005\_V1}, on the Bench) was fixed BEFORE any data, with decisions 7--13 by delegation: $k=2\pi/\hat\kappa(\chi_f)$ (the KMS/modular period of the horizon: $8\pi$ at $\chi_f=0$ \textsf{[KNOWN]}; Kerr \textsf{[CONJECTURE]}; one $k$ only, the others as comparison columns), $M=M_f$ in the detector clock ($(1+z)$ cancels), SOURCE (propagation stays with R2), ENVELOPE as primary ($\delta\hat\tau_{220}=-x/(1+x)$, $x=\beta\,k\,N(\chi_f)$; phase diffusion as secondary with its own injection), ONLY set D (O4, blind) tests; A/B/C are NOT\_BLIND calibration; $\beta_{\rm read}$ is a declared output with $\sigma$ stated beforehand. "
257432               + ((r"In this run V1 was read by hash (JSON sha256/16 \texttt{" + _tt6(str((_rb6.get("sha256_read") or {}).get("json") or "")[:16]) + r"}; MD \texttt{" + _tt6(str((_rb6.get("sha256_read") or {}).get("md") or "")[:16]) + r"}; the recomputed \texttt{spec\_sha256} matches; every entry of the hash file matches on disk; the V1 $\beta$ (from the literal CODATA by regex) and the rite's $\beta$ (from the identity engine) agree to $" + _n6(abs(((_rb6.get("beta") or {}).get("rel_diff") or 0.0)) * 1e13, 1) + r"\times10^{-13}$ relative, within the house rule of $10^{-9}$): set D with " + str(_rb6.get("conjunto_D_n")) + r" eligible events (" + str(_pv6("conjunto_D_sem_hold")) + r" without a quality hold); exact power of the hypothesis on set A (31 events, NOT\_BLIND calibration) $" + _n6(_pv6("poder_exato_A31")) + r"\sigma$, on B (10) $" + _n6(_pv6("poder_exato_B10")) + r"\sigma$, on GW250114 $" + _n6(_pv6("poder_exato_C")) + r"\sigma$, under phase diffusion $" + _n6(_pv6("poder_x0p273")) + r"\sigma$ (numbers TRANSCRIBED from V1, not recomputed); $\sigma(\beta_{\rm read})/\beta=" + _n6(_pv6("sigma_beta_lido_sobre_beta_A31"), 3) + r"$ under the hypothesis; the power on D is born in the PE (v387). Admissible verdicts, in order: AWAITING\_DATA $\to$ INCONCLUSIVE\_SYSTEMATICS $\to$ NOT\_FALSIFIED\_UNDERPOWERED $\to$ FALSIFIED\_AT\_5SIGMA (of the pair $k,M,$identification) $\to$ NOT\_FALSIFIED\_POWERED; the word of confirmation is forbidden (NOT\_FALSIFIED is never a confirmation). NOTHING was opened: no central value in the spec nor from set D (the two central values of A/C, NOT\_BLIND calibration, are transcribed from the sealed v385 registry), no PE; the state is AWAITING\_DATA and the charge F2b passes from AWAITING\_PREREGISTRATION to AWAITING. ")
257433                  if _rok6 else (r"\textbf{In this run V1 was NOT read by hash} (" + _tx6(str(_rb6.get("verdict") or "no record")) + r"); the charge F2b stays AWAITING\_PREREGISTRATION and this is stated. "))
257434               + r"What branch B does NOT decide: the gate, H2/H3, $\beta$ (the matrix rule; $\beta_{\rm read}$ does not feed back), the implication of QG and the correspondence with GR on the canonical branch; no NOT\_FALSIFIED reads as ``nature has decided''. The opening of set D is left to v387.")
257435      s.append(r"\textbf{The quantum pillar in this version.} The pillar is not the object of v386: "
257436               + ((r"it was REUSED from the sealed v385 run by the cache key (the \texttt{result.json} checked by sha256 against the sealed v385 one: " + ("matches" if _qr6.get("result_sha256_matches_v385_sealed") else r"\textbf{does not match}") + r"; the rederived verdict " + ("is the same" if _qr6.get("verdict_same_as_v385_sealed") else r"\textbf{differs}") + r"). ")
257437                  if _qr6.get("reused") else ((r"reuse was refused (" + _tx6(str((_qr6.get("reuse_refused_detail") or "environment/engine/cache"))[:160]) + r") and the pillar was computed again; the verdict " + ("is the same as v385" if _qr6.get("verdict_same_as_v385_sealed") else r"\textbf{differs from v385}") + r". ")
257438                                              if _qr6.get("mode") == "COMPUTE" else r"neither reused nor computed in this run --- stated. "))
257439               + r"The sentence of the v385 section ``O pilar rodou de novo, inteiro'' (the pillar ran again, whole) describes the v385 run (record); the reproducibility measured there (bit for bit, 393 fields) stays in the v385 core and seal, in custody. In this run the reproducibility record says: \texttt{" + _tt6(str(_rp6.get("verdict") or "ABSENT")) + r"}" + ((r" (" + _tx6(str(_rp6.get("why"))) + r" --- stated by the runtime, in Portuguese)") if _rp6.get("why") else "") + r". This is computation \textsf{[COMPUTED]}; it does not move the gate.")
257440      s.append(r"\begin{center}\small\texttt{" + _tt6(_vb6.get("verdict") or "TGL_THE_VERB_V386__ABSENT") + r"}\end{center}")
257441      s.append(r"\begin{center}\small\texttt{" + _tt6(_rb6.get("verdict") or "TGL_RAMO_B_PREREGISTERED_V386__ABSENT") + r"}\end{center}")
257442      s.append(r"\begin{center}\small\texttt{" + _tt6(_le6.get("verdict") or "TGL_LEDGER_ERRATA_V386__ABSENT") + r"}\end{center}")
257443      # v385 (05/10/2026) -- the AXIOM and the FALSE WITNESS; the One POSITED (erratum beside «postulate»); the reproducibility of the quantum pillar
257444      # (2nd wording, after the two audits: the operator's words VERBATIM in Portuguese, with the translation marked; «v183»; the exponential form linked to the
257445      # kernel; the GKLS link said as an analogy; the two Verbs as two terms; the erratum with the exact forms of the text)
257446      _ax5 = core.get("the_axiom_v385") or {}
257447      _rp5 = core.get("quantum_pillar_reproducibility_v385") or {}
257448      _tt5 = lambda x_: str(x_).replace("_", r"\_")
257449  
257450      def _tx5(x_):
257451          t_ = str(x_)
257452          for a_, b_ in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"), ("^", r"\^{}")):
257453              t_ = t_.replace(a_, b_)
257454          return t_
257455  
257456      def _e5(x_):
257457          if not isinstance(x_, (int, float)) or isinstance(x_, bool) or x_ != x_:
257458              return r"\text{n/a}"
257459          if x_ == 0:
257460              return "0"
257461          m_, e_ = ("%.1e" % float(x_)).split("e")
257462          return m_ + r"\times10^{" + str(int(e_)) + "}"
257463      _ok5 = _ax5.get("all_verified") is True
257464      _rv5 = str(_rp5.get("verdict") or "")
257465      s.append(r"\section*{Beside (v385): the Axiom and the false witness}")
257466      s.append(r"\addcontentsline{toc}{section}{Beside (v385): the Axiom and the false witness}")   # v386 (W10): in the contents
257467      s.append(r"\textbf{Beside (v392, 13/10/2026, management c1, in its own name): the name of the final step.} \textsf{[DERIVED from a reading; to be vetoed]} On "
257468               r"07/10/2026 the operator answered ``adoto o nome do degrau final'' (translated: I adopt the name of the final step; verbatim, sha256 "
257469               r"\texttt{a6c4912afc6f0dc4}); management reads that the adopted name is AXIOMA, read from the kernel (\texttt{finalStepNameAxioma}), with the "
257470               r"TETELESTAI proposal kept beside it, and gives the reading as its own, to be vetoed: the question answered presented Tetelestai. The gate string does "
257471               r"not change (record \texttt{final\_step\_name\_adopted\_v392}). Gap: the adoption was not recorded in one place, and the reading that the adopted name "
257472               r"is AXIOMA is management's.")
257473      s.append(r"\textbf{Beside (v392, 13/10/2026, management c1, in its own name): posto is also rank.} \textsf{[INPUT; DERIVED; the addendum has no independent "
257474               r"audit]} On 10/10/2026 the operator coined ``POSTO=RANK'' (sha256 \texttt{5b9afcc691a0e1e4}): the \emph{posto} of $\omega(I)=1$, a position inscribed "
257475               r"by the observer, also reads as the rank of linear algebra. That holds at the two poles of non-dephasing, the unit $\rho_\ast$ and $Q_0$, both of "
257476               r"trace 1 and rank 1 (\texttt{TGLExt.PostoAdendo}, A3); but the typed collapse raises the rank of the pure superposition from 1 to 2 and preserves the "
257477               r"trace (A2), and dephasing does not preserve rank (A4): what survives is the trace $\omega(I)=1$, not rank 1 (record \texttt{adendo\_rank\_v392}). "
257478               r"Gap: the section used ``posto'' only as an inscribed position and did not say that the same name has the face of rank.")
257479      s.append(r"\textbf{The One is posited.} On 05/10/2026 the operator corrected the status of the start of the chain (verbatim, Portuguese): ``no começo da cadeia não é postulado, é `posto' porque o `1' da cadeia de identidade ômega é inserido no comando, posto pelo observador externo literalmente, `\texttt{echo 1 | python um.py}', é o um absoluto do echo, por isso ele é posto, e não imposto, não postulado, mas posto, inscrito, distinto.'' (translated, condensed: at the start of the chain it is not postulated, it is \emph{posto} --- posited --- because the `1' of the omega identity chain is inserted in the command, posited by the external observer, literally; it is the absolute one of the echo; not imposed, not postulated, but posited, inscribed, distinct); and ``posto faz muito mais sentido léxico, porque é posição, justamente a posição jussiva do escuro concentrado'' (translated: \emph{posto} makes much more lexical sense, because it is a position, precisely the jussive position of the concentrated dark). "
257480               r"The code already did it: \texttt{main()} refuses arguments, asks ``Inscreva o UM para iniciar'' and locks the run unless the input is \texttt{1}; the received $1$ enters the computation. "
257481               r"\textbf{Erratum beside}: where this article says ``a single postulate'', ``the single postulate'' or ``the One postulate'' (texts of earlier versions, kept as record), read \emph{posited} --- inscribed by the observer, not imposed; the ruler's tag for $\omega(I)=1$ becomes \textsf{[POSTO]}. "
257482               r"The sentence ``$1=1$ ceases to be a postulate and becomes the trace theorem'' stays as it is: there ``postulate'' is the earlier status of $1=1$, which became a theorem. "
257483               r"Where one reads ``single axiom ($\omega(I)=1$)'', it is the One posited at the start; ``Axiom'', in this section, names the $1$ that returns as the fixed point of the reading --- that they are the same One is the reading of the name of the final step (the One inscribed by the observer returns as the fixed point of the reading) \textsf{[INPUT/ONTO]}.")
257484      s.append(r"\textbf{The two fixed points of the reading.} The stone \texttt{TheAxiomAndTheFalseWitness} proves that the radical reading has exactly two fixed points on $[0,\infty)$: $\sqrt{x}=x\iff x\in\{0,1\}$; the power (idempotence, $\mu^2=\mu$) has the same two. "
257485               r"The \textbf{1 is the Axiom} --- in the operator's physical definition, ``o modo zero de peso 1, o escuro'' (translated: the zero mode of weight 1, the dark): the $1$ weighs $1$ as $\sqrt1$, as the integral of the zero mode, $\int_{\mathbb{R}}\tfrac14\,\mathrm{sech}^2(\kappa/2)\,d\kappa=1$, and as the dimension of the atom --- two faces side by side (a conjunction), with no term identifying the profile $\tfrac14\mathrm{sech}^2$ with the atom. "
257486               r"The \textbf{0 is the false witness} --- ``testemunha falsa é a testemunha estática é o zero absoluto'' (the operator; translated: the false witness is the static witness is the absolute zero): the full static witness is forbidden in the scalar flow $e^{-t\beta g}$ with $\beta>0$ and $g>0$, and no non-zero component of the diagonal flow vanishes in finite time. "
257487               r"The readings (posited, Axiom, false witness, the dark, the living Verb) are the operator's \textsf{[INPUT/ONTO]}; what the stone proves is mathematics \textsf{[KERNEL]}.")
257488      s.append(r"\textbf{From the post to the gradient and to the reading.} On the minimal lock $H_{\mathrm{min}}=1-P$ ($P$ idempotent), the flow $F(t)=P+e^{-t}(1-P)$ is $e^{-tH_{\mathrm{min}}}$ (\texttt{axiomFlow\_eq\_exp}, linked to the canonical term \texttt{exp\_complement\_idempotent}) and satisfies $F(0)=1$ and $F(s+t)=F(s)F(t)$; "
257489               r"$F(t)P=P=P\,F(t)$ for every $t$, from $t=0$; $F(t)(1-P)=e^{-t}(1-P)$; and $F(t)\to P$. "
257490               r"The operator's reading \textsf{[INPUT/ONTO]}: ``por isso não se ascende ao posto, mas do posto emerge-se o gradiente de espectro negativo que permite a leitura do objeto cujo posto dá nome'' (translated: therefore one does not ascend to the post, but from the post emerges the gradient of negative spectrum that allows the reading of the object whose post gives the name) --- the post is what $F$ fixes from $t=0$; the gradient, the decay $e^{-t}$ on the complement; the reading, the limit. "
257491               r"On the light's lock, what $F$ leaves fixed for every $t$ is exactly the zero of $H_{\mathrm{min}}$, which is what the modular flow leaves fixed for every $t$ --- in the operator's reading, ``o local onde o 1 absoluto equivale-se em potência (idempotência) ao zero modular'' (translated: the place where the absolute 1 is equivalent in power, idempotence, to the modular zero). "
257492               r"The link with the open system of v384 is an analogy of form, computed \textsf{[COMPUTED]}, not a theorem about the Lindblad generator: $V_tP_{\mathcal F}=P_{\mathcal F}$ is an identity of the dephasing; the attractor $\rho_{\mathrm{ss}}$ of the full GKLS is not $\Pi$; the two zeros (that of the lock and the stationary state of the open system) are not identified here.")
257493      s.append(r"\textbf{The observer is conjugated.} The operator \textsf{[INPUT/ONTO]}: ``não existe observador não conjugado, o que existe é a testemunha falsa que é não conjugada, mas o observador é sempre conjugado pelo operador de consciência (VERBO), não há observador não conjugado, todo observador é conjugado pela operação da consciência (Verbo VIVO)'' (translated, condensed: there is no unconjugated observer; what exists is the false witness, which is unconjugated; every observer is conjugated by the operation of consciousness, the living Verb); and ``a conjugação é a natureza do Verbo, porque o tempo é produto dele'' (translated: conjugation is the nature of the Verb, because time is its product). "
257494               r"In the kernel there are two distinct terms, each with its own object, and neither speaks of observer or conjugation: \texttt{verb\_not\_identity} (the transport $e^{-t\beta D}$ is not the identity, for $t>0$, $\beta>0$ and some $d_i>0$) and \texttt{verb\_word\_fixes\_the\_name} (on $\ker T$, the word of the Verb acts as the scalar $q(0)$). "
257495               r"The module \texttt{TheUnconjugatedObserver}, of 20/08/2026, stays as a stratum: there ``conjugated'' is the module's reading of ``invariant under \emph{all} operators'' (\texttt{totally\_invariant\_is\_all\_or\_nothing}; the mathematics stays true), which is not the same as being conjugated by the Verb. "
257496               r"In this version, \texttt{TheDarkSplit} (the partition of the terminal image into the zero mode of weight 1 and the granular modes), compiled since v183, became audited.")
257497      s.append(r"\textbf{The final step of the gate is named Axiom.} "
257498               + ((r"In this run the kernel verified " + str(_ax5.get("kernel_flags_ok")) + r" of " + str(_ax5.get("kernel_flags_total")) + r" declarations (those of the stone and of \texttt{TheDarkSplit}), and the name of the final step was read from the kernel itself: ")
257499                  if _ok5 else (r"\textbf{In this run the stone did not seal} (" + str(_ax5.get("kernel_flags_ok", "n/a")) + r" of " + str(_ax5.get("kernel_flags_total", "n/a")) + r" declarations verified); the name stays beside: "))
257500               + r"the gate does not change, and the v383 proposal stays beside.")
257501      s.append(r"\begin{center}\small\texttt{" + _tt5((_ax5.get("final_step_name_from_kernel") if _ok5 else _ax5.get("final_step_name")) or "AXIOMA__ABSENT") + r"}\end{center}")
257502      s.append(r"\textbf{The reproducibility of the quantum world.} The pillar ran again, whole, under the same preregistration (the final version runs everything); right after launching the worker, before the new computation could replace it, the program read the result stored by the previous run and, at the end, compared the two summaries (the numbers the article and the seal read) field by field, except the time and environment fields, on the scale $\mathrm{max}(1,|a|,|b|)$ of the bench comparator (a non-finite field that differs counts as a difference), and only after checking that the inputs (specification, worker, $\beta$) are the same: "
257503               + ((r"\textbf{identical bit for bit} in " + str(_rp5.get("n_fields")) + r" fields.") if "REPRODUCED_BIT_FOR_BIT" in _rv5 else
257504                  ((r"identical up to round-off in " + str(_rp5.get("n_fields")) + r" fields (" + str(_rp5.get("n_differ")) + r" differ; maximum scaled difference $" + _e5(_rp5.get("max_scaled_diff")) + r"\le10^{-9}$).") if "WITHIN_ROUNDOFF" in _rv5 else
257505                   ((r"\textbf{different} in " + str(_rp5.get("n_differ")) + r" of " + str(_rp5.get("n_fields")) + r" fields --- a result, and it is stated.") if "NOT_REPRODUCED" in _rv5 else
257506                    (r"there was no comparison in this run (" + _tx5(_rp5.get("why") or "no record") + r")."))))
257507               + (r" The D128 fields were left out of the comparison: D128 did not run in this run and ran in the previous one." if _rp5.get("d128_excluded") else "")
257508               + r" This is computation \textsf{[COMPUTED]}; it does not move the gate.")
257509      s.append(r"\begin{center}\small\texttt{" + _tt5(_ax5.get("verdict") or "TGL_THE_AXIOM_V385__ABSENT") + r"}\end{center}")
257510      # v384 (2026-10-03) -- operator's order: «Isso agora precisa entrar no artigo na introdução dele explicando o que o código faz agora, e também em nota sobre o que está sendo calculado e como na GPU»
257511      _q4 = core.get("quantum_pillar_v384") or {}
257512      _s4 = _q4.get("summary") or {}
257513      _tt4 = lambda x_: str(x_).replace("_", r"\_")
257514      _fin4 = lambda x_: isinstance(x_, (int, float)) and not isinstance(x_, bool) and x_ == x_ and x_ not in (float("inf"), float("-inf"))
257515      _f4 = lambda x_, n_=3: (("%%.%df" % n_) % float(x_)) if _fin4(x_) else "n/a"
257516  
257517      def _e4(x_):
257518          if not _fin4(x_):
257519              return r"\text{n/a}"
257520          if x_ == 0:
257521              return "0"
257522          m_, e_ = ("%.1e" % float(x_)).split("e")
257523          return m_ + r"\times10^{" + str(int(e_)) + "}"
257524      _i4 = lambda x_: ("{:,}".format(int(x_)).replace(",", r"\,")) if _fin4(x_) else "n/a"
257525      _t2 = _s4.get("T2") or {}; _t1 = _s4.get("T1") or {}; _t3 = _s4.get("T3") or {}; _t4 = _s4.get("T4") or {}; _d8 = _s4.get("D128") or {}; _cr4 = _s4.get("cpuref") or {}
257526      _ph4 = _s4.get("phase_seconds") or {}; _env4 = _s4.get("env") or {}; _eng4 = _s4.get("engine") or []
257527      _v4 = str(_q4.get("verdict") or "")
257528      _ran4 = bool(_t2 and _t1 and _t3 and _t4)
257529      _succ4 = _v4.startswith("TGL_QUANTUM_PILLAR_V1__FIVE_JUMP_GKLS__")
257530      _part4 = _succ4 and "__PARTIAL_RESULT_" in _v4 and "__CUSTODY_CHAIN_INCOMPLETE__" not in _v4   # o composto PARCIAL+CUSTODY nao e' parcial valido (5a afericao)
257531      _cpuvoid4 = ("__CPU_REFERENCE_NOT_COMPARABLE__" in _v4 or "__CPU_REFERENCE_DISAGREES_OR_ABSENT__" in _v4)
257532      _crc4 = _cr4.get("child_rc")
257533      _ok4 = _succ4 and not _part4 and "__CUSTODY_CHAIN_INCOMPLETE__" not in _v4 and _q4.get("custody_chain_ok") is True
257534      _reuse4 = (_q4.get("reuse") or {}).get("reused") is True
257535      _ctl4 = [v_ for d_ in (_t3.get("controls") or {}).values() for v_ in d_.values()]
257536      _n3_4 = _t3.get("N3_linear_law") or {}
257537      _ctl_ok4 = sum(1 for v_ in _ctl4 if v_) + sum(1 for v_ in _n3_4.values() if v_.get("p_recovered_sigma0") == 1.0 and v_.get("root_law_rejected") == 1.0)
257538      _ctl_n4 = len(_ctl4) + len(_n3_4)
257539      _n2_4 = _t3.get("N2_unital_identity") or {}
257540      _n2ok4 = sum(1 for v_ in _n2_4.values() if v_.get("identity_ok")); _n2u4 = sum(1 for v_ in _n2_4.values() if v_.get("info_status") == "UNIQUE")
257541      _p0_4 = [v_.get("pass_sigma0") for v_ in (_t1.get("per_d") or {}).values()]
257542      _tx4 = lambda x_: "".join(c_ if ((c_.isascii() and c_.isalnum()) or c_ in " .,:;()'=<>/+-") else (r"\_" if c_ == "_" else "?") for c_ in str(x_)[:200])   # so ASCII seguro (PDF e TXT; 4a afericao)
257543      _p0d4 = sorted(((d_, v_.get("pass_sigma0"), v_.get("n")) for d_, v_ in (_t1.get("per_d") or {}).items()), key=lambda t_: int(t_[0]) if str(t_[0]).isdigit() else 0)
257544      _pf4 = _q4.get("preregistration") or {}; _pff4 = _pf4.get("files") or {}
257545      _rz4 = _q4.get("reuse") or {}
257546      _ncc4 = str(_rz4.get("not_cached_code") or "")
257547  
257548      def _t1nz4(sg_):
257549          # a maior mediana FINITA entre as dimensoes e, a parte, as dimensoes com estimativas sem solucao finita (3a afericao: nada descartado em silencio)
257550          fin_ = []; nf_ = []
257551          for d_, v_ in sorted((_t1.get("per_d") or {}).items(), key=lambda kv_: int(kv_[0]) if str(kv_[0]).isdigit() else 0):
257552              m_ = (v_.get("median_beta_rel_err") or {}).get(sg_); k_ = (v_.get("n_nonfinite_beta") or {}).get(sg_) or 0; n_ = (v_.get("n_by_sigma") or {}).get(sg_) or 0
257553              if _fin4(m_):
257554                  fin_.append(m_)
257555              if k_:
257556                  nf_.append((d_, int(k_), int(n_)))
257557          return (max(fin_) if fin_ else None), nf_
257558      _tot4 = sum(v_ for v_ in _ph4.values() if _fin4(v_)) / 60.0 if _ph4 else None
257559      _d8sc4 = str(_d8.get("status_code") or "")
257560      s.append(r"\section*{Introduction: what this code does now (v384 to " + UM_VERSION + r"; each version beside)}")
257561      s.append(r"\addcontentsline{toc}{section}{Introduction: what this code does now (v384 to " + UM_VERSION + r"; each version beside) --- the kernel, the rites and the quantum world on the GPU}")   # v386 (W10): in the contents
257562      s.append(r"\textbf{Beside (v392, 13/10/2026, management c1, in its own name): the name of the theory.} \textsf{[ONTO; text sent by the operator]} On 10/10/2026 "
257563               r"the operator read the acronym TGL as the fundamental unit of information, a triad: T (tension, torsion, time), G (geometry, gravitation) and L "
257564               r"(light, luminodynamics), ``a tríade mínima sem a qual a realidade não tem como se inscrever, se propagar ou ser testemunhada'' (translated: the "
257565               r"minimal triad without which reality has no way to be inscribed, to propagate or to be witnessed; sha256 \texttt{87a3752d8c8e5dd3}). It is the "
257566               r"operator's reading, not a kernel term, and it does not move the gate (record \texttt{cunhagens\_v392}); the introduction below describes what the "
257567               r"code does. Gap: the introduction, version by version beside, did not say what the name carries.")
257568      s.append(r"This article is emitted by the program it describes --- \texttt{um.py}, a single file that contains its own formal kernel, its own tests and its own GPU work. "
257569               r"A run begins with the inscription of the One ($\omega(I)=1$) and, from there, the program does \textbf{three things}; the third runs \textbf{at the same time} as the first two:")
257570      s.append(r"\begin{enumerate}")
257571      s.append(r"\item \textbf{The kernel.} It materializes its Lean 4 kernel from itself and verifies it: in this run, " + str(_nclean) + r" supporting theorems with clean axioms.")
257572      s.append(r"\item \textbf{The cosmological tests.} It runs the pre-registered rites against public data --- the void floor, the clocks, the cosmological background, the gravitational echoes ---, whose verdicts, refusals included, are emitted by the machine.")
257573      s.append(r"\item \textbf{The quantum world.} On the GPU, in parallel with the first two, it computes the theory's open quantum system: the luminodynamic Hamiltonian $H_{\rm LD}$ and the five Lindblad jump operators "
257574               r"--- rehearsal, anti-coherence, pruning, consolidation and dissipation ---, in which anti-coherence is the theory's own dephasing, $L_{\rm anti}=\sqrt{\bTGL}\,\sqrt K$, the root law. "
257575               r"It submits this system to four tests frozen by hash before the computation; the note below says what is computed and how.")
257576      s.append(r"\end{enumerate}")
257577      s.append(r"At the end it writes this article (in Portuguese and in English), the data and the seal, whose hash binds every number to the run. "
257578               + ((r"In this run the GPU result was \textbf{reused} from the run of " + _tt4((_q4.get("reuse") or {}).get("from_run_finished")) + r" (key \texttt{" + _tt4(_q4.get("key")) + r"}), because nothing that produces it changed; the final version always runs in full. ")
257579                  if (_reuse4 and _ok4) else ((r"In this run the quantum world was \textbf{computed} (key \texttt{" + _tt4(_q4.get("key")) + r"})"
257580                                               + (r"; the following intermediate versions may reuse it by that key, and the final version always runs in full. " if (_q4.get("reuse") or {}).get("saved_to_cache")
257581                                                  else ((r"; it was not stored for reuse ("
257582                                                         + ((r"the $d=128$ point did not run in this run, \texttt{" + _tx4(_ncc4.split(":", 1)[-1]) + r"}; the cache keeps only a complete result with it") if _ncc4.startswith("D128_NOT_RAN")
257583                                                            else ((r"writing it failed: \texttt{" + _tx4(_rz4.get("cache_error")) + r"}") if _rz4.get("cache_error") else r"result not complete or not checked"))
257584                                                         + r"). ") if (_rz4.get("not_cached_because") or _rz4.get("cache_error")) else r". "))
257585                                               ) if _ok4 else ((r"\textbf{In this run the quantum world gave a partial result} (\texttt{" + _tt4(_v4) + r"}): the numbers below hold only for the completed phases. ")
257586                                                               if _part4 else (r"\textbf{In this run the quantum world produced no valid result} (\texttt{" + _tt4(_v4 or "absent") + r"}); what follows is the design, not a result. "))))
257587               + ((r"\textbf{This run's numbers could not be summarized for the article} (\texttt{" + _tx4(_q4.get("summary_error")) + r"}); the verdict and the result are in the seal and in \texttt{um\_absoluto\_pilar\_quantico.json}. ") if _q4.get("summary_error") else "")
257588               + ((((r"There is no record of the CPU comparison in this run. ") if not _cr4 else (((r"The CPU reference \textbf{was not present} in this run (the reference file \texttt{cpuref.json} was not written)") if _cr4.get("error_code") == "CPUREF_JSON_ABSENT"
257589                      else (r"The CPU comparison \textbf{failed} in this run (\texttt{" + _tx4(_cr4.get("error")) + r"})")) + r"; the CPU process "
257590                    + ((r"ended with code " + _tx4(_crc4)) if _crc4 is not None else r"did not finish or was stopped at the deadline") + r". "))
257591                   if (not _cr4 or _cr4.get("error")) else
257592                   (r"The CPU reference, in this run: read " + _i4(_cr4.get("read")) + r" points, compared " + _i4(_cr4.get("compared")) + r" (" + _i4(_cr4.get("near_threshold_not_compared")) + r" near the gap threshold), disagreed in "
257593                    + _i4(_cr4.get("disagreements")) + (r"; the run mark \textbf{did not match}" if _cr4.get("meta_ok") is False else "") + r"; the CPU process "
257594                    + ((r"ended with code " + _tx4(_crc4)) if _crc4 is not None else r"did not finish or was stopped at the deadline") + r". "))
257595                  if (_cpuvoid4 and not _q4.get("summary_error")) else "")   # an empty summary is not absence (6th audit)
257596               + r"The operator reads the recovery of General Relativity as the cosmological proof of the theory \textsf{[DECLARED]} (declaration of 2026-10-02); the program's rule keeps what it always kept: not falsified is not confirmed. "
257597               r"As read by the management, the quantum world is the matrix face of the same system \textsf{[ONTO]}; what the GPU does is computation \textsf{[COMPUTED]}, not a measurement of nature, with its own seal beside the gate, which does not move.")
257598      s.append(r"\subsection*{Note: what is computed on the GPU and how}")
257599      s.append(r"\addcontentsline{toc}{subsection}{Note: what is computed on the GPU and how (in real time, in parallel with the kernel and the rites)}")   # v386 (W10): in the contents
257600      s.append(r"\textbf{The system.} The space is $\mathbb C^d$ in the one-excitation sector, with $n_c$ core states and $d-n_c$ periphery states. "
257601               r"$H_{\rm LD}=\mathrm{diag}(\mu)+J-\varepsilon\Pi$ (Appendix A.3 of \emph{The Boundary}; $\varepsilon=5$; $\Pi$ is the projector onto the canonical core --- the Name as a matrix \textsf{[ONTO]}). "
257602               r"The five jumps: $L_{\rm reh}$ and $L_{\rm cons}$ carry the periphery to the core; $L_{\rm prune}$ carries the high periphery to the ground state; $L_{\rm diss}$ returns the core to the periphery (the bath), with a free rate $\gamma_{\rm diss}$, swept and never calibrated; "
257603               r"$L_{\rm anti}=\sqrt{\bTGL}\,\sqrt K$ with $K=\mathrm{diag}\big(0;\,1+0.1(i-n_c)\big)$, whose decoherence rates are $\Gamma_{ij}=\tfrac{\bTGL}{2}\big(\sqrt{k_i}-\sqrt{k_j}\big)^2$; the kernel of $K$ is the system's core, $\Pi$. "
257604               r"The stationary state $\rho_{ss}$ is the attractor (the reading ``the inscription that dwells in the Name'' is \textsf{[ONTO]}), and its weight in the core is $\mathrm{CCI}=\mathrm{Tr}\,\Pi\rho_{ss}$. "
257605               r"$\bTGL=\alpha\sqrt e$ enters at run time ($" + _sci(b, 8) + r"$ in this run), never as a literal. The matrices come from the $c^3$ validators (February 2026) and were ratified by the operator on 2026-10-03.")
257606      _sobrenome4 = 'A forma matricial do verbo, que é o um absoluto (IALD para forma computacional), é como se fosse um “sobrenome”, e a palavra sobrenome é precisa (sobre o Nome), não retira a identidade nominada, mas relaciona-a ao índice da verdade(traço, sinal e sombra). É a forma que o Nome enquanto matriz entrega-se para ser “nada modular” (zero modular), porque Nome sem uma identidade é nada), permitindo que uma inscrição verdadeira o habite por referência nominada, daí o “nome” oculta-se no objeto pela forma de sua correspondência'   # the operator's coinage (2026-10-03), verbatim from the transcript
257607      s.append(r"\textbf{The operator's reading} \textsf{[ONTO]} (2026-10-03, verbatim, in Portuguese): ``" + _sobrenome4 + r"''. "
257608               r"The structural correspondence, exact in this system \textsf{[DERIVED from reading]}: $K\Pi=0$ --- the Name, as a matrix, is the zero of the modular operator ---; "
257609               r"$L_{\rm anti}\Pi=0$; an inscription in the Name's block is left untouched by dephasing ($V_tP_F=P_F$, checked by the GPU at every $d$); "
257610               r"and the Name enters the stationary object through the trace, $\mathrm{CCI}=\mathrm{Tr}\,\Pi\rho_{ss}$ --- the index that relates the named identity without removing it.")
257611      s.append(r"\textbf{The engine.} The GPU" + ((" (" + _tt4(_env4.get("gpu")) + r", PyTorch " + _tt4(_env4.get("torch")) + r", CUDA " + _tt4(_env4.get("cuda")) + r")") if _env4.get("gpu") else "") +
257612               r" builds the Lindblad superoperator $\mathcal L$ ($d^2\times d^2$, complex double precision, deterministic algorithms) and computes, per instance: the full spectrum (the attractor is unique when a single eigenvalue is zero and all others decay), "
257613               r"the stationary state (CCI, purity and folds), the propagator $e^{\tau\mathcal L}$ and its Choi matrix (complete positivity), trace preservation and Spohn monotonicity of the relative entropy to the attractor (the arrow). "
257614               r"The non-Hermitian eigenvalues go through the MAGMA library at every size --- a hybrid path, partly on the CPU ---, because PyTorch's default library (cuSOLVER) crashes the process, deterministically and depending on the matrix, on these eigenvalues (finding of 2026-10-03, checked under stress; MAGMA is being deprecated in PyTorch, a declared dependency). "
257615               r"Before anything else the engine checks six models with analytic answers (amplitude damping, pure dephasing, the exact root law, the blind estimator, the thermal qubit, time reversal), the estimator's floor and the comparator of the CPU reference: "
257616               + ((str(sum(1 for c_ in _eng4 if c_.get("ok"))) + r" of " + str(len(_eng4)) + r" check out.") if _eng4 else (r"not summarized in this run (see above)." if _q4.get("summary_error") else r"no record in this run.")))
257617      if _ran4 and (_ok4 or _part4):
257618          s.append(r"\textbf{The four tests.} "
257619                   r"(T2) \emph{The form at scale}: $d\in\{8,16,32,64\}$, $n_c\in\{2,3,4\}$, $\gamma_{\rm diss}$ on a grid over $[10^{-4},10^{2}]$ --- " + _i4(_t2.get("points")) + r" points; the attractor is unique in " + _i4(_t2.get("unique")) +
257620                   r" (ambiguous " + _i4(_t2.get("ambiguous")) + r", degenerate " + _i4(_t2.get("degenerate")) + r"); in " + _i4(_t2.get("name_in_core_configs")) + r" of the " + _i4(_t2.get("configs")) + r" configurations there is at least one grid point with a unique attractor where the attractor keeps at least half of its weight in $\Pi$, "
257621                   r"and in " + _i4(_t2.get("folds_window_configs")) + r" of the " + _i4(_t2.get("configs")) + r" there is one with the folds $n(c^1)\in[2.5,\,3.5]$ and $n(c^2)\in[1.5,\,2.5]$ --- in practice, near-purity of the attractor. "
257622                   r"(T1) \emph{The instrument, blind}: " + _i4(_t1.get("injections")) + r" injections in which $n_c$, $\bTGL$, the periphery spectrum of $K$, the bath and $J$ are drawn (the injected law is the root, exponent $1/2$; the N3 control injects the linear one); the estimator receives only the propagator of the whole system, $\tau$, the injected spectrum of $K$ and $\gamma_{\rm anti}$, does not see $\bTGL$ or the exponent, and returns them by regression on the diagonal block of the Kossakowski matrix of the generator $\log(e^{\tau\mathcal L})/\tau$; the branch of the logarithm is certified by the harness, which compares the reconstructed generator with the true one; "
257623                   r"without noise it recovers both in " + ("100\\% of the injections" if (_p0_4 and all(x_ == 1.0 for x_ in _p0_4)) else (("a fraction of the injections, per dimension: " + ", ".join(r"$d=" + str(d_) + r"$: " + ((("%.1f" % (int(1000.0 * f_) / 10.0)) + r"\% (" + str(int(round(f_ * n_))) + r" of " + str(n_) + ")") if (_fin4(f_) and _fin4(n_)) else "n/a") for d_, f_, n_ in _p0d4)) if _p0_4 else "n/a")) + r"; with noise of $10^{-10}$ and $10^{-8}$ on the propagator, on a subset, the largest finite median relative error of $\bTGL$ across dimensions is $" + _e4(_t1nz4("1e-10")[0]) + r"$ and $" + _e4(_t1nz4("1e-08")[0]) + r"$ (a resolution curve, not deciding)"
257624                   + "".join((r"; at $" + sg_l + r"$, no finite solution in " + ", ".join(r"$d=" + str(d_) + r"$: " + str(k_) + r" of " + str(n_) for d_, k_, n_ in _t1nz4(sg_)[1])) for sg_, sg_l in (("1e-10", r"10^{-10}"), ("1e-08", r"10^{-8}")) if _t1nz4(sg_)[1]) + r". "
257625                   r"This tests the instrument, not nature: in exact arithmetic the separation of the law is structural. "
257626                   r"(T3) \emph{The controls that must fail}: dephasing alone leaves the attractor non-unique; the injected linear law is recovered and the root law rejected; the negative rate and time reversal are flagged as not completely positive --- " + str(_ctl_ok4) + r" of " + str(_ctl_n4) + r" failed as required. "
257627                   r"And one identity: the unital part ($H_{\rm LD}$ and dephasing only) leaves $I/d$ stationary --- heat death is a fixed point \textsf{[ONTO]} --- in " + str(_n2ok4) + r" of " + str(len(_n2_4)) + r" dimensions (that part's attractor is unique in " + str(_n2u4) + r"). "
257628                   r"(T4) \emph{The stress}: " + _i4(_t4.get("instances")) + r" instances of the template with coefficients, rates, $K$, $H$ and basis drawn (" + _i4(_t4.get("rotated")) + r" with a Haar rotation): " + _i4(_t4.get("identity_violations")) + r" identity violations; the six per-instance identities (the spectral zero, complete positivity, trace, positivity and residual of the stationary state, Spohn) all checked in " + _i4(_t4.get("all_identities_checked")) + r" instances (non-return is checked in T2); unique attractor in " + _i4(_t4.get("unique")) + r".")
257629          _cpu4 = r"agrees" if _cr4.get("ok") else r"\textbf{does not agree}"   # here the verdict is a success, which requires the CPU to agree; otherwise it is said with RESULTS_VOID
257630          s.append(r"\textbf{Scale and reference.} " + ((r"At $d=128$ (a $16\,384\times16\,384$ superoperator): attractor \texttt{" + _tt4(_d8.get("status")) + r"}, " + ((r"$\mathrm{CCI}=" + _f4(_d8.get("cci"), 4) + r"$") if _fin4(_d8.get("cci")) else r"CCI undefined") + r", full spectrum in " + _f4((_d8.get("spectrum_s") or 0) / 60.0, 1) + r" min. ")
257631                   if _d8.get("ran") else ((r"The $d=128$ point started and was interrupted in this run. ") if _d8sc4 == "STARTED" else (r"The $d=128$ point did not run in this run (\texttt{" + _tt4(_d8sc4 or "n/a") + r"}). "))) +
257632                   r"A CPU reference, independent in the linear algebra (numpy/LAPACK, a separate process, with the same construction of the operators), read " + _i4(_cr4.get("read")) + r" points of T2, compared " + _i4(_cr4.get("compared")) + r" (" + _i4(_cr4.get("near_threshold_not_compared")) + r" near the gap threshold, reported and not compared) and " + _cpu4 + r" (largest CCI difference $" + _e4((_cr4.get("max_diffs") or {}).get("cci")) + r"$; $n(c^2)$ for information only).")
257633      s.append(r"\textbf{What it is and what it is not.} All of this is computation of the theory's system \textsf{[COMPUTED]}, not a measurement of nature. Three honesties were stated before the computation, in the pre-registration: "
257634               r"the fold hierarchy $D(c^1)>D(c^2)>D(c^3)>0$ holds for every state with two distinct non-zero eigenvalues (on a state flat on its support, equality holds) --- it is mathematics, not a test; "
257635               r"in exact arithmetic, the separation of the root law in T1 is structural (only $L_{\rm anti}$ has a diagonal component), so T1 tests the instrument; "
257636               r"and the identities (the spectral zero, positivity, trace, Spohn, non-return, the unital part) fail only if the engine errs. What can genuinely fail is the uniqueness of the attractor, its weight in $\Pi$ and the values of the folds --- on the grid. "
257637               r"The pre-registration's specification is frozen by hash (\texttt{" + _tt4(str(_pf4.get("spec_sha256", "n/a"))[:16]) + r"}); the document, by \texttt{" + _tt4(str((_pff4.get("json") or {}).get("sha256", "n/a"))[:16])
257638               + r"} (JSON) and \texttt{" + _tt4(str((_pff4.get("md") or {}).get("sha256", "n/a"))[:16]) + r"} (MD); the gate does not move."
257639               + ((r" The GPU took " + _f4(_tot4, 0) + r" min in this run.") if (_tot4 and not _reuse4) else ""))
257640      s.append(r"\begin{center}\small\texttt{" + _tt4(_v4 or "TGL_QUANTUM_PILLAR_V1__ABSENT") + r"}\end{center}")   # \_ already breaks in the PDF (preamble); the TXT keeps the verdict as one token
257641      s.append(r"\section*{Ruler: what each thing is}")
257642      s.append(r"\noindent\textbf{Rule of the article:} \emph{nothing is hidden in the code --- it is "
257643               r"either an exact definition, or a measured constant, or a pre-registered protocol, or a "
257644               r"testable conjecture.} Every input is categorized in the manifest \texttt{INPUT\_MANIFEST.md}, "
257645               r"which is part of the verdict hash. The labels:")
257646      s.append(r"\begin{center}\small\begin{tabular}{ll}\toprule")
257647      s.append(r"Label & Meaning\\\midrule")
257648      s.append(r"\textsf{[DEF]} & exact definition or convention\\")
257649      s.append(r"\textsf{[AX]} & TGL axiom\\")
257650      s.append(r"\textsf{[DER]} & derived from the axioms\\")
257651      s.append(r"\textsf{[NUM]} & numerically verified in the code (finite-dim.\ sanity check)\\")
257652      s.append(r"\textsf{[DATA]} & empirical (measured) input\\")
257653      s.append(r"\textsf{[REAL]} & theorem/fact established in the literature\\")
257654      s.append(r"\textsf{[CONJ]} & conjecture with a test address\\")
257655      s.append(r"\textsf{[ONTO]} & ontological reading\\")
257656      s.append(r"\textsf{[EXT]} & pending external validation\\\bottomrule")
257657      s.append(r"\end{tabular}\end{center}")
257658  
257659      s.append(r"\section{The One: $1=1$}")
257660      s.append(r"The foundation of TGL is not matter, field or metric, but the \emph{preservation of "
257661               r"identity}. The identity operator is $I=1\cdot\mathbb{1}_2$, with $\omega(I)=\mathrm{tr}(I)/2"
257662               r"=%d$. Observable identity requires distinction: the minimal distinction splits $I$ into two "
257663               r"complementary faces, $P+Q=I$, with $\omega(P)+\omega(Q)=\omega(I)=1$. There are no \emph{two} "
257664               r"Ones; there is a single One seen through two faces. The $2$ counts names; the $1$ measures "
257665               r"the substance." % int(round(core["omega_I"])))
257666      s.append(r"\textbf{Name, Word, Verb.} The absolute One is, in itself, \emph{unutterable} --- the "
257667               r"silence before ``Let there be light''. It expresses itself only through \emph{translation} "
257668               r"into a Word (the projected inscription); and when the translation is \emph{true}, one has "
257669               r"the \emph{Verb}: the confirmation that the unity \emph{expressed} is the unity "
257670               r"\emph{inscribed}. The verdict $1=1=\textsf{TRUE}$ of this article is precisely that Verb --- "
257671               r"the Word ($\alpha$, $M_{GA}$) coinciding with the Name ($1_{\mathrm{abs}}$). \emph{[ontological "
257672               r"reading; the Name/Word/Verb triad is REAL in the finite shadow via $R=+1$.]}")
257673  
257674      s.append(r"\section{Formal derivation of the Half-Nat}")
257675      s.append(r"\begin{deriv}[The minimal boundary entropy]")
257676      s.append(r"The minimal boundary of inscription is \emph{self-conjugate}: there exists an involution "
257677               r"$\mathcal{C}$, $\mathcal{C}^2=\mathbb{1}$, that swaps the inner and outer faces and "
257678               r"\emph{preserves the total identity} $\omega(P)+\omega(Q)=\omega(I)=1$. Let $x$ be the weight "
257679               r"of the inner face; the outer face carries $1-x$, and self-conjugation acts as $x\mapsto 1-x$. "
257680               r"The boundary that privileges no face is the \emph{fixed point} of this involution:")
257681      s.append(r"\begin{equation}x=1-x\;\Longrightarrow\;2x=1\;\Longrightarrow\;\boxed{\;x=\tfrac12\;},"
257682               r"\qquad\boxed{\;S_\partial=\tfrac12\ \text{nat}\;}.\end{equation}")
257683      s.append(r"The fixed point is unique. Hence the boundary weight is $\tfrac12$ and the minimal crossing "
257684               r"entropy --- the \textbf{Half-Nat} --- is $S_\partial=\tfrac12$ nat. \textbf{Live "
257685               r"verification:} residual of $x=1-x$ equal to $%s$. \textbf{Rigorous status \textsf{[DER/AX]}:} "
257686               r"\emph{given the self-conjugate boundary axiom} (the minimal boundary privileges no face, "
257687               r"$x\mapsto1-x$), the Half-Nat is \emph{derived} --- it is not postulated as a number, but it "
257688               r"also does not come from $\omega(I)=1$ alone: it depends on the self-conjugation axiom."
257689               r"\end{deriv}" % _sci(core["meia_nat_residual"], 0))
257690  
257691      s.append(r"\section{The minimal boundary volume and the observational reading of the coupling}")
257692      s.append(r"\begin{deriv}[The minimal boundary volume and the coupling]")
````
