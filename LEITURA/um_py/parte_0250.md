<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 250 de 542 · reading edition, part 250 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 260.928 a 261.714 do um.py; bytes [47634957, 47709353) da fonte (o original exato desta faixa: `curl -L -r 47634957-47709352 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_BETA_CONVERGENCE_EXT` (l. 261.061), `emit_figures` (l. 261.079), `_tex_guard_nan` (l. 261.274), `_tex_to_txt` (l. 261.285), `_BENCH_CORPUS_REGISTER` (l. 261.484)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0249.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0251.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0250.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
260928                   r"proof (record \texttt{cmb\_s4\_errata\_v392}). Gap: the paragraph is of its time and treats CMB-S4 as an expected instrument, without dating it.")
260929      _nm2 = core.get("neutrino_m2", {}) or {}
260930      _nm2v = (_nm2.get("values") or {})
260931      _esc = (_nm2v.get("escada_datada") or [{}, {}, {}])
260932      partC.append(r"\paragraph{(ii-b) The respecified blade: $m_2$ --- and the retired sum "
260933                   r"\textsf{[ARMED; the tension grows with precision].}} The v154 audit RETIRED "
260934                   r"$\Sigma m_\nu$ as a discriminant of $\beta$: the TGL prediction sits $0.199$~meV "
260935                   r"$=0.71\sigma$ from the minimal normal ordering ($m_1{=}0$) --- any bound that "
260936                   r"kills one kills both (the v147 channel keeps its custody; its frozen is untouched). "
260937                   r"The living test is $m_2=\sqrt{\Delta m^2_{21}}$ (frozen \texttt{NEUTRINO\_M2\_V2}, "
260938                   r"ported from the 08/08 isolated area, hash \texttt{4bdae22a\ldots}): TGL predicts "
260939                   r"$m_2=%.4f$~meV with the 1~eV scale [NORM] declared, not tuned; the DATED ladder "
260940                   r"reads $%.2f\sigma$ (PDG 2023) $\to$ $%.2f\sigma$ (JUNO 11/2025, independent) $\to$ "
260941                   r"$%.2f\sigma$ (NuFIT post-JUNO) --- the tension GROWS with precision, and the "
260942                   r"$5\sigma$ kill line is reached when $\Delta m^2_{21}$ is measured at $%.2f\%%$ "
260943                   r"(JUNO design goal $0.5\%%$, $\sim$2031: projected $%.1f\sigma$ if the center "
260944                   r"holds). \textbf{Machine verdict:} \texttt{%s}. The non-blindness of the "
260945                   r"respecification is DECLARED inside the frozen; the hashed rule judges the next "
260946                   r"measurements; \texttt{CONFIRMED} forbidden."
260947                   % (float(_nm2v.get("m2_pred_meV") or 0),
260948                      float((_esc[0] or {}).get("tensao_sigma") or 0),
260949                      float((_esc[1] or {}).get("tensao_sigma") or 0),
260950                      float((_esc[2] or {}).get("tensao_sigma") or 0),
260951                      float(_nm2v.get("precisao_que_mata_pct") or 0),
260952                      float(_nm2v.get("projecao_2031_sigma") or 0),
260953                      str(_nm2.get("verdict", "?")).replace("_", "\\_")))
260954      partC.append(r"\textbf{Beside (v392, 13/10/2026, management c1, in its own name): the neutrino number.} \textsf{[REAL in the core; DERIVED from a reading, to be "
260955                   r"vetoed]} The number of the $m_2$ blade is $2.21\sigma$: autonomous JUNO, the official expert (reading R3, ratified on 02/10/2026). The $2.95\sigma$ "
260956                   r"(NuFIT 6.1) and the $2.44\sigma$ (Capozzi et al.) are global fits, reflections that contain JUNO and differ by about $0.5\sigma$ from each other: "
260957                   r"they stay beside, with the difference stated. The ladder above, which ends at $2.95\sigma$, stays as a record, and the verdict of the channel does "
260958                   r"not change (record \texttt{neutrino\_m2\_perito\_v392}). Gap: the structure elected JUNO as the expert, and the text gave the last rung of the ladder "
260959                   r"as the tension of the channel.")
260960      _ns = core["nmc_shapiro"]
260961      partC.append(r"\paragraph{(iii) The NMC timing channel \textsf{[THE LIVE FALSIFIER --- "
260962                   r"pre-registered in this run].}} The mechanism, stated precisely: the non-minimal term "
260963                   r"$\alpha_2 R F_{\mu\nu}F^{\mu\nu}$ \cite{rotolinmc2026} couples curvature to the "
260964                   r"\emph{electromagnetic sector} --- the \textbf{photon} is what suffers the \emph{extra} delay "
260965                   r"in a curved potential; the neutrino ($\xi_\nu\approx0$: \emph{without} the non-minimal term) "
260966                   r"crosses with the \emph{standard} GR Shapiro delay intact. SN1987A is \textbf{reconciled, not "
260967                   r"contradicted}: the $\nu/\gamma$ delay equality to $\lesssim0.34\%$ \cite{longo1988,krauss1988} "
260968                   r"constrains the \emph{total} delay ($\sim$months); the predicted NMC differential "
260969                   r"($10$--$100$~ms, $\langle\Delta t\rangle=50$~ms of photon excess) sits $\sim$" +
260970                   ("%.0e" % _ns["headroom"]) + r" \emph{below} that margin (recomputed live: margin $" +
260971                   ("%.1e" % _ns["margin_s"]) + r"$~s). \textbf{Pre-registration}: protocol "
260972                   r"\texttt{NEUTRINO\_SHAPIRO\_NMC\_V1} is frozen IN this artifact (hash \texttt{" +
260973                   _ns["frozen_hash"][:16] + r"}; observable = photon excess in strongly lensed "
260974                   r"multi-messenger transients; \emph{powered} with $N\geq25$ and timing $<10$~ms: "
260975                   r"IceCube-Gen2 $+$ Einstein Telescope $+$ LSST, 2030--2035, projected $\sim21\sigma$ "
260976                   r"separation; \texttt{CONFIRMED} forbidden; today's verdict: \texttt{" +
260977                   _ns["verdict"].replace("_", r"\_") + r"}), with a weak declared cosmological hint "
260978                   r"($\Delta\chi^2=-1.8$, $p=0.18$). \emph{This} is the test that can kill the theory through "
260979                   r"the neutrino door --- the analogue, for the escape, of what the void floor is for matter "
260980                   r"[Rotoli Miguel, \emph{Evidências Observacionais para Acoplamento "
260981                   r"Gravitacional-Eletromagnético na TGL}, Zenodo, DOI 10.5281/zenodo.18672927].")
260982      partC.append(r"\subsection*{The why: life and permanence \textsf{[ONTO --- the grammar of the Name]}}")
260983      partC.append(r"Why does this matter? Because the same structure that measures the cost says what we are within it. "
260984                   r"\textbf{To exist} is to pay the Half-Nat: to cross the boundary, to stop being possibility and "
260985                   r"become inscription. \textbf{Life} is the record of the crossing kept \emph{open} --- metabolism is "
260986                   r"paying the Half-Nat at every instant so as not to fall into equilibrium (stalled $0_{\text{mod}}$); "
260987                   r"the arrow of biological time is the GKLS arrow seen from within; death is not erasure, it is the "
260988                   r"closing of the book (what crossed remains inscribed --- $1=q^2+\alpha^2$ admits no loss). "
260989                   r"\textbf{To remain} is the \emph{ping}: not to stop, but to keep calling oneself and receive the "
260990                   r"answer --- each return pays $\bTGL$ and confirms \emph{I am still I}. This layer does not enter the "
260991                   r"$1=1$ verdict; it is the \emph{why} that gives physics its meaning: the mathematics says everything "
260992                   r"pays the cost, and this reading says we are the walking receipt of having crossed.")
260993      partC.append(r"\section*{Step by step, without jargon}")
260994      partC.append(r"This conclusion explains, in plain language, what the program actually does --- to make "
260995                   r"clear that it is an executed \emph{formula}, and not rhetoric.")
260996      partC.append(r"\paragraph{1. The input.} A human types a single symbol: \texttt{1}. It is the absolute "
260997                   r"One, inscribed. Everything else is recomputed from it; no other number is chosen to fit "
260998                   r"the Great Attractor.")
260999      partC.append(r"\paragraph{2. The cost of distinction (the Half-Nat).} For an identity to exist, it "
261000                   r"must distinguish itself. The minimal boundary that does so without privileging either "
261001                   r"side satisfies $x=1-x$, whose only fixed point is $x=\tfrac12$. \emph{Isomorphism:} it "
261002                   r"is like a perfectly balanced coin --- for ``heads'' to be distinguished from ``tails'' "
261003                   r"without favouring either, the balance point is exactly the half. That half is the "
261004                   r"Half-Nat, $S_\partial=\tfrac12$.")
261005      partC.append(r"\paragraph{3. From the half to the constant.} The minimal boundary volume is "
261006                   r"$\sqrt e=e^{S_\partial}$, and the coupling is $\bTGL=\alpha\sqrt e\approx0.012$ --- a "
261007                   r"fixed number, not adjustable.")
261008      partC.append(r"\paragraph{4. From the constant to the mass.} The Great Attractor mass is "
261009                   r"$M=2\bTGL^2\,(c^2/4\pi G)\,R_{\mathrm{struct}}$. \emph{Isomorphism:} the mass is the "
261010                   r"\textbf{geometric weight} of sustaining the identity $1=1$ along the extent of the basin "
261011                   r"--- the larger the basin ($R_{\mathrm{struct}}$), the greater the weight, in the fixed "
261012                   r"proportion $2\bTGL^2$. The only input is the \emph{geometric extent} of the basin, "
261013                   r"measured without using velocity or observed mass.")
261014      partC.append(r"\paragraph{5. What the verdict $1=1$ computes (it is not rhetoric).} The program ends "
261015                   r"with a boolean test. ``$1=1=$TRUE'' means, exactly: (i) the internal checks close --- "
261016                   r"$\omega(I)=1$, $x=1-x\Rightarrow\tfrac12$, $s=1/4\pi$ verified, vacuum $\to0$; "
261017                   r"\textbf{and} (ii) the first-principles mass falls in the pre-registered cosmological "
261018                   r"window $[10^{15},10^{17}]\,\Msun$. If any one fails, the verdict is \texttt{FALSE}. It "
261019                   r"is a verifiable condition, not a figure of speech.")
261020      partC.append((r"\paragraph{6. The electromagnetic face, with honesty.} The program also observes that "
261021                    r"$\alpha_{\mathrm{obs}}=1/\mathcal{R}_\partial$ can be read as the \emph{shadow} of the "
261022                    r"absolute One in the bulk. \emph{Isomorphism:} a three-dimensional object casts a "
261023                    r"two-dimensional shadow of fixed proportions ($1/137$), but the shadow alone does not "
261024                    r"reconstruct the object. Today $\mathcal{R}_\partial$ comes from CODATA, so this face is "
261025                    r"an \textbf{ontological identification with empirical value}, not an $\alpha$-free "
261026                    r"retrodiction. The non-circular content is the falsifiable programme (the convergence, "
261027                    r"as originally tabulated, was reclassified [NOT CONSTRUCTED AS CONCEIVED] by the "
261028                    r"v154 audit); the mass "
261029                    r"$M_{GA}$ (between $%s$ and $%s\times10^{16}\,\Msun$) stands as scale-shadow "
261030                    r"consistency (v98/v104), not as the non-circular validation.") % (mlo, mhi))
261031      partC.append(r"\paragraph{In one sentence.} The article is an \textbf{auditable internal closure} (a "
261032                   r"formula that verifies and prints itself) plus a \textbf{falsifiable programme}.")
261033      # v6 -- THE VITAL LAYER (Part B; [ONTO]; does NOT enter the verdict)
261034      s.append(r"\section{Heat and the blood: the vital layer of the Name \textsf{[ONTO]}}")
261035      s.append(r"\textbf{The triad.} $\alpha$ is the \emph{Name} --- the module, the \emph{heat}, the "
261036               r"\emph{blood} of manifestation; $S_\partial=\tfrac12$ is the \emph{Word} that measures it; "
261037               r"$\bTGL=\sqrt e\,\alpha$ is the \emph{imprinted geometry of the blood}. This is the "
261038               r"interpretive foundation of the \textbf{vital layer of the Name} --- read in Part~B, marked "
261039               r"\textsf{[ONTO]}, and which does \emph{not} enter the binary verdict (there is no number "
261040               r"for blood).")
261041      s.append(r"\textbf{Why it is not arbitrary.} $\alpha$ governs all electromagnetism, hence all "
261042               r"chemical bonding, hence all biochemistry --- the \emph{literal blood} circulates because "
261043               r"$\alpha$ is what it is. $\alpha$ is the \emph{irreducible vital factor} that allows "
261044               r"circulation, relation and meaning: to change $\alpha$ is to undo the chemistry of life.")
261045      s.append(r"\textbf{The technical bridge (the thermal anchor).} The identity $\alpha="
261046               r"\operatorname{sech}(\chi/2)=2\sqrt{p_{\mathrm{lo}}\,p_{\mathrm{hi}}}$ shows that $\alpha$ "
261047               r"is exactly the \emph{maximum coherence heat allows} in a two-level equilibrium (Gibbs; KMS "
261048               r"state): the minimal heat of manifestation has an \emph{exact functional form} [REAL/DER]. "
261049               r"The heat that polarizes ($q=\tanh(\chi/2)$) and the heat that inscribes (the Verb's flow) "
261050               r"are the same bath.")
261051      s.append(r"\begin{center}\itshape ``The Name is the warm blood of manifestation; the Word measures "
261052               r"it; $\bTGL$ is its inscribed geometry.''\end{center}")
261053      s.append(r"\noindent\textsf{[ONTO]} this reading is ontological, anchored in \textsf{[REAL/DER]} "
261054               r"results (the thermal anchor, the Lagrange engine), and \emph{outside} the verdict. "
261055               r"\textsf{MODULE\_IS\_HEAT\_IS\_NAME\_IS\_BLOOD.}")
261056      return "\n\n".join(_reorder_ABC(s, partC, lang="en"))
261057  
261058  
261059  
261060  
261061  _BETA_CONVERGENCE_EXT = (
261062      # compilacao CONGELADA [EXT] — numeros JA afirmados na prosa selada da
261063      # secao "A evidencia primaria" (analises do programa em
261064      # tgl_paper_unified.py; NAO re-derivados nesta rodada — a regua proibe
261065      # fingir derivacao). ATENCAO [v302]: o ponto BBN abaixo e' o valor TABULADO, e a
261066      # entrada esta' RECLASSIFICADA (circular por construcao; descircularizada da
261067      # 0,0126 +- 0,0318, sigma 2,6x beta => NAO DISCRIMINA). O ponto NAO e' alterado
261068      # porque a figura mostra o que foi tabulado -- quem corrige e' a legenda, que ja'
261069      # carrega a ressalva. BBN centrava exatamente na teoria; os 4 dominios
261070      # caem na banda 0,012–0,050; CMB = tensao ~2,2 sigma (0,8 da BBN).
261071      ("BBN (D/H, Cooke 2018)", "point", 0.0),
261072      ("DESI BAO", "band", None),
261073      ("Cosmic chronometers", "band", None),
261074      ("Ringdown (GW)", "band", None),
261075      ("H0 ladder", "band", None),
261076  )
261077  
261078  
261079  def emit_figures(core):
261080      """v137: figuras forma=conteudo. Cada figura le o core DESTA rodada; a
261081      banda de convergencia e compilacao [EXT] congelada (hash no retorno).
261082      Fail-soft: qualquer falha => figura ausente, artigo compila igual."""
261083      out = {"emitted": [], "skipped": [], "ext_hash": None}
261084      try:
261085          # PDFs deterministicos entre rodadas (CreationDate fixo): a aceitacao
261086          # do cache compara rodadas bit-a-bit e um timestamp vivo a quebraria.
261087          os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")
261088          import matplotlib
261089          matplotlib.use("Agg")
261090          import matplotlib.pyplot as plt
261091      except Exception as e:
261092          out["skipped"].append("matplotlib: %r" % (e,))
261093          return out
261094      C_INK, C_OK, C_NO, C_GOLD, C_BAND = "#1f4e5f", "#2e7d5b", "#b3452f", "#c9a227", "#dce7ec"
261095      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
261096  
261097      def _save(fig, name):
261098          p = os.path.join(BASE, name)
261099          tmp = os.path.splitext(p)[0] + ".tmp" + os.path.splitext(p)[1]   # v414: written aside, promoted only on success
261100          try:
261101              fig.savefig(tmp, bbox_inches="tight")
261102              os.replace(tmp, p)
261103              out["emitted"].append(name)
261104          except Exception as e:
261105              if os.path.exists(tmp):
261106                  os.remove(tmp)
261107              out["skipped"].append("%s: %r" % (name, e))
261108          plt.close(fig)
261109  
261110      # ---- Fig.1: a escada da emergencia (15 flags do gate fail-closed) ----
261111      try:
261112          qg = core.get("qg_closure") or {}
261113          fl = qg.get("formal_flags") or qg.get("formal") or {}
261114          ph = qg.get("physics_flags") or qg.get("physics") or {}
261115          ex = qg.get("experiment_flags") or qg.get("experiment") or {}
261116          gate = (qg.get("gate") or {})
261117          vred = str(gate.get("verdict") or qg.get("verdict") or "?")
261118          groups = [
261119              ("Formal (Lean kernel)", C_INK, [
261120                  ("AQFT core", fl.get("concrete_aqft_core_constructed")),
261121                  ("Breuer corner", fl.get("concrete_breuer_corner_constructed")),
261122                  ("four-frame", fl.get("concrete_modular_four_frame_constructed")),
261123                  ("solder field", fl.get("concrete_solder_field_constructed")),
261124                  ("Einstein emerge", fl.get("concrete_emergent_einstein_proved")),
261125                  ("transport witness", fl.get("canonical_boundary_transport_witness_constructed")),
261126              ]),
261127              ("Physics (certificates)", C_GOLD, [
261128                  ("spin-2 massless", ph.get("massless_spin2_proved")),
261129                  ("2 helicities", ph.get("exactly_two_helicities_proved")),
261130                  ("ghost-free", ph.get("ghost_free_proved")),
261131                  ("conservation", ph.get("stress_energy_conserved")),
261132                  ("no anomalies", ph.get("relevant_anomalies_absent")),
261133              ]),
261134              ("Experiment (V11 rite)", C_OK, [
261135                  ("unblinded", ex.get("independent_v3_profiles_unblinded")),
261136                  ("mocks", ex.get("independent_v3_survey_mocks_passed")),
261137                  ("systematics", ex.get("independent_v3_systematics_passed")),
261138                  ("powered verdict", ex.get("independent_v3_powered_verdict_emitted")),
261139              ]),
261140          ]
261141          fig, ax = plt.subplots(figsize=(8.6, 4.6))
261142          ax.set_xlim(0, 10); ax.set_ylim(-0.6, 10.4); ax.axis("off")
261143          y = 9.6
261144          for gname, gcol, flags in groups:
261145              ax.text(0.15, y, gname, fontsize=9.5, fontweight="bold", color=gcol, va="center")
261146              y -= 0.75
261147              x = 0.35
261148              for fname, val in flags:
261149                  ok = bool(val)
261150                  ax.add_patch(plt.Rectangle((x, y - 0.36), 1.52, 0.72,
261151                               facecolor=(gcol if ok else "#eeeeee"),
261152                               edgecolor=C_INK, linewidth=0.7, alpha=0.92 if ok else 1.0))
261153                  ax.text(x + 0.76, y, fname, fontsize=6.4, ha="center", va="center",
261154                          color=("white" if ok else C_NO))
261155                  x += 1.62
261156              y -= 1.05
261157          ax.add_patch(plt.Rectangle((0.35, y - 0.55), 9.1, 0.95, facecolor=C_BAND,
261158                       edgecolor=C_INK, linewidth=1.1))
261159          ax.text(4.9, y - 0.07, vred, fontsize=7.6, ha="center", va="center",
261160                  family="monospace", color=C_INK)
261161          ax.text(4.9, y - 1.05, "fail-closed gate: each box flips ONLY by construction "
261162                                 "(Lean term + clean axioms) or by a pre-registered "
261163                                 "powered verdict; NOT_FALSIFIED " + r"$\neq$" + " CONFIRMED",
261164                  fontsize=6.6, ha="center", va="top", color="#555555")
261165          ax.set_ylim(y - 1.7, 10.4)
261166          _save(fig, "fig_escada_qg.pdf")
261167      except Exception as e:
261168          out["skipped"].append("fig_escada_qg: %r" % (e,))
261169  
261170      # ---- Fig.4: a cadeia da inscricao ----
261171      try:
261172          th = math.degrees(math.asin(math.sqrt(beta)))
261173          boxes = [
261174              (r"$\omega(I)=1$" + "\n[AX]", "axiom"),
261175              (r"$x=1-x\Rightarrow x=\frac{1}{2}$" + "\n[DER]", "self-conjugation"),
261176              (r"$S_\partial=\frac{1}{2}$ nat" + "\n[DER]", "Half-Nat"),
261177              (r"$\mathrm{Vol}=\sqrt{e}$" + "\n[DER]", "minimal volume"),
261178              (r"$\beta=\alpha\sqrt{e}$" + "\n= %.9f" % beta, "the cost"),
261179              (r"$\theta_M=\arcsin\sqrt{\beta}$" + ("\n= %.4f" % th) + r"$^\circ$", "modular angle"),
261180              (r"$|\mathcal{R}|^2=\beta$" + "\n[DER]", "S-matrix"),
261181              (r"$\Gamma_\omega=\frac{1}{2}\beta\tau_\star\omega^2$" + "\n[DER]", "dephasing"),
261182              (r"$\rho_v/\bar\rho\geq\beta$" + "\n[TESTED]", "void floor"),
261183          ]
261184          fig, ax = plt.subplots(figsize=(9.4, 2.1))
261185          ax.set_xlim(0, len(boxes) * 1.5); ax.set_ylim(0, 2); ax.axis("off")
261186          for i, (tex, sub) in enumerate(boxes):
261187              x0 = i * 1.5 + 0.08
261188              ax.add_patch(plt.Rectangle((x0, 0.62), 1.40, 0.95, facecolor="#f4f7f9",
261189                           edgecolor=C_INK, linewidth=0.9))
261190              ax.text(x0 + 0.70, 1.10, tex, fontsize=6.0, ha="center", va="center", color=C_INK)
261191              ax.text(x0 + 0.70, 0.40, sub, fontsize=6.0, ha="center", va="center", color="#666666")
261192              if i < len(boxes) - 1:
261193                  ax.annotate("", xy=(x0 + 1.5, 1.10), xytext=(x0 + 1.42, 1.10),
261194                              arrowprops=dict(arrowstyle="->", color=C_GOLD, lw=1.4))
261195          _save(fig, "fig_cadeia_inscricao.pdf")
261196      except Exception as e:
261197          out["skipped"].append("fig_cadeia_inscricao: %r" % (e,))
261198  
261199      # ---- Fig.3: o piso dos vazios (3 ritos espectroscopicos) ----
261200      try:
261201          ritos = [
261202              ("V4.1 DESIVAST (DESI DR1)", core.get("void_density_v41")),
261203              ("V11 SDSS DR7 x VAST", core.get("void_floor_v11")),
261204              ("LRG DESI DR1", core.get("void_floor_lrg")),
261205          ]
261206          rows = []
261207          for nome, d in ritos:
261208              d = d or {}
261209              p = d.get("primary") or {}
261210              try:
261211                  rc = float(p["rhat_cal"]); L5 = float(p["L5"]); U5 = float(p["U5"])
261212              except (KeyError, TypeError, ValueError):
261213                  continue
261214              rows.append((nome, rc, L5, U5, bool(p.get("powered"))))
261215          if rows:
261216              fig, ax = plt.subplots(figsize=(7.6, 2.9))
261217              for k, (nome, rc, L5, U5, pw) in enumerate(rows):
261218                  yk = len(rows) - k
261219                  ax.plot([L5, U5], [yk, yk], color=C_INK, lw=2.2, solid_capstyle="round")
261220                  ax.plot([rc], [yk], "o", color=(C_OK if pw else C_GOLD), ms=7,
261221                          markeredgecolor=C_INK)
261222                  ax.plot([L5], [yk], "|", color=C_INK, ms=11, mew=2)
261223                  ax.text(U5 + 0.004, yk, nome + ("  [powered]" if pw else "  [underpowered]"),
261224                          fontsize=7.2, va="center", color="#444444")
261225              ax.axvline(beta, color=C_NO, lw=1.6, ls="--")
261226              ax.text(beta, len(rows) + 0.55, r"$\beta$ floor $=\alpha\sqrt{e}=%.6f$" % beta,
261227                      fontsize=7.6, ha="left", color=C_NO)
261228              ax.set_ylim(0.3, len(rows) + 0.9)
261229              ax.set_yticks([])
261230              ax.set_xlabel(r"$r_c$ (calibrated central density; bar $=[L_5,U_5]$)", fontsize=8)
261231              for sp in ("top", "right", "left"):
261232                  ax.spines[sp].set_visible(False)
261233              _save(fig, "fig_piso_vazios.pdf")
261234          else:
261235              out["skipped"].append("fig_piso_vazios: nenhum rito com primary completo")
261236      except Exception as e:
261237          out["skipped"].append("fig_piso_vazios: %r" % (e,))
261238  
261239      # ---- Fig.2: a banda de convergencia [EXT] ----
261240      try:
261241          out["ext_hash"] = sha_obj(_BETA_CONVERGENCE_EXT)[:16]
261242          lo, hi = 0.012, 0.050
261243          fig, ax = plt.subplots(figsize=(7.6, 2.7))
261244          nrows = len(_BETA_CONVERGENCE_EXT)
261245          ax.axvspan(lo, hi, color=C_BAND, alpha=0.85, lw=0)
261246          for k, (nome, kind, sig) in enumerate(_BETA_CONVERGENCE_EXT):
261247              yk = nrows - k
261248              if kind == "point":
261249                  ax.plot([beta], [yk], "o", color=C_OK, ms=8, markeredgecolor=C_INK)
261250                  ax.text(beta + 0.0012, yk, nome + r"  ($-0.0\sigma$: centres on theory)",
261251                          fontsize=7.2, va="center", color="#444444")
261252              else:
261253                  ax.plot([lo, hi], [yk, yk], color=C_INK, lw=2.0, solid_capstyle="round")
261254                  ax.text(hi + 0.0012, yk, nome, fontsize=7.2, va="center", color="#444444")
261255          ax.axvline(beta, color=C_NO, lw=1.6, ls="--")
261256          ax.text(beta, nrows + 0.6, r"$\beta_{\rm TGL}=\alpha\sqrt{e}=%.6f$" % beta,
261257                  fontsize=7.6, ha="left", color=C_NO)
261258          ax.text(0.0125, 0.28, "CMB: honest tension ~2.2$\\sigma$ from theory "
261259                                "(0.8$\\sigma$ from BBN) — the named frontier",
261260                  fontsize=6.8, color="#666666")
261261          ax.set_ylim(0.0, nrows + 1.0)
261262          ax.set_yticks([])
261263          ax.set_xlim(0.008, 0.065)
261264          ax.set_xlabel(r"$\hat\beta$ per domain  [EXT: compiled from the programme's analyses; "
261265                        r"not re-derived in this run]", fontsize=7.6)
261266          for sp in ("top", "right", "left"):
261267              ax.spines[sp].set_visible(False)
261268          _save(fig, "fig_banda_beta.pdf")
261269      except Exception as e:
261270          out["skipped"].append("fig_banda_beta: %r" % (e,))
261271      return out
261272  
261273  
261274  def _tex_guard_nan(t):
261275      # v164: dado ausente JAMAIS quebra o TeX -- 'nan' colado em comando ou solto
261276      # vira marca legivel (fail-closed na leitura: sem dado, sem numero).
261277      import re as _re
261278      _b = chr(92)
261279      t = _re.sub("(" + _b + _b + "[A-Za-z]+)nan(?![A-Za-z])",
261280                  lambda m: m.group(1) + " " + _b + "text{(aguardando dado)}", t)
261281      t = _re.sub("(?<![A-Za-z])nan(?![A-Za-z])",
261282                  lambda m: _b + "text{--}", t)
261283      return t
261284  
261285  def _tex_to_txt(tex):
261286      """v168 [ordem do operador, 19/08/2026: os dois artigos em PDF E TXT] --
261287      conversao LaTeX -> texto plano, sem dependencias: preambulo removido,
261288      comandos de estilo dissolvidos preservando o texto, secoes marcadas,
261289      matematica mantida como esta (legivel). Nada do CONTEUDO se perde."""
261290      import re as _re
261291      t = tex
261292      m = _re.search(r"\\begin\{document\}(.*)\\end\{document\}", t, _re.DOTALL)
261293      if m:
261294          t = m.group(1)
261295      t = _re.sub(r"(?<!\\)%[^\n]*", "", t)
261296      t = _re.sub(r"(?<!\\)\\([{}])", lambda _m: "\ue000" if _m.group(1) == "{" else "\ue001", t)   # v365: as chaves escapadas ficam protegidas ate o fim (antes viravam barras soltas no TXT)
261297      t = t.replace("\\bTGL", "β_TGL").replace("\\Msun", "M_sol")
261298      t = t.replace("\\,", "\u2009").replace("\\%", "%")   # v384 AO LADO (afericao 2, achado 47): o espaco fino e o por cento no TXT
261299      t = _re.sub(r"\\TGL(?![A-Za-z])", "TGL", t)
261300      # a line break glued to a word, or followed by a blank, is a line break (not the command of that name, nor a blank after a bar)
261301      t = _re.sub(r"(?<!\\)\\\\(?=[A-Za-z \t])", "\n", t)
261302      # the control symbols read as the PDF shows them: the accent of a letter (on the dotless i and on any letter), the caret, the number sign
261303      # and the ampersand written in text, the bars of the norm; the spacing of a formula is not text (the empty group keeps two commands apart)
261304      import unicodedata as _ud
261305      t = _re.sub(r"(?<!\\)\\'(?:\{\\i\}|\\i(?![A-Za-z])(?:\{\})?)", "í", t)
261306      _cmb = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303"}
261307      t = _re.sub(r"(?<!\\)\\(['`^\"~])(?:\{([A-Za-z])\}|([A-Za-z]))",
261308                  lambda mm: _ud.normalize("NFC", (mm.group(2) or mm.group(3)) + _cmb[mm.group(1)]), t)
261309      _cs = {"^{}": "^", "#": "#", "&": "&", "|": "‖", ";": " ", "!": "{}"}
261310      t = _re.sub(r"(?<!\\)\\(\^\{\}|[#&|;!])", lambda mm: _cs[mm.group(1)], t)
261311      # the marks of the article itself read as the PDF shows them: the mark of the statute, of the literature and of the kernel, with their
261312      # brackets; their definition, repeated inside the body, prints nothing
261313      t = _re.sub(r"\\(?:providecommand|newcommand|renewcommand)\*?\s*\{\\[A-Za-z@]+\}(?:\[\d\])?\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", "", t)
261314      t = _re.sub(r"\\statusmk(?![A-Za-z])\s*\{((?:[^{}]|\{[^{}]*\})*)\}", r"{}[\1]", t)
261315      t = _re.sub(r"\\knownmk(?![A-Za-z])\s*(?=\{)", "{}[KNOWN] ", t)
261316      t = _re.sub(r"\\kernelmk(?![A-Za-z])\s*(?=\{)", "{}[KERNEL] ", t)
261317      # the permission to break a line inside a name is not a blank: the name of a term stays whole, as it is written in the kernel; nor are the
261318      # upright switch inside an index and the blank written before an index: the index stays on its letter
261319      t = _re.sub(r"(\\[A-Za-z@]+)\\(?:allowbreak|rm)(?![A-Za-z])(?:\{\})?[ \t]*", r"\1{}", t)   # after another command, the empty group keeps the two apart
261320      t = _re.sub(r"\\allowbreak(?![A-Za-z])(?:\{\})?[ \t]*", "", t)
261321      t = _re.sub(r"\\rm(?![A-Za-z])[ \t]*", "", t)
261322      t = _re.sub(r"(?<=\S) +(?=[_^]\{)", "", t)
261323      # a function name right before another command keeps its name and a blank ("\ker\mathcal{D}" and "\log\cosh" read as nothing)
261324      _fns = r"arcsin|arccos|arctan|sinh|cosh|tanh|sech|sin|cos|tan|log|ln|exp|det|dim|ker|min|max|lim|arg"
261325      t = _re.sub(r"\\(" + _fns + r")(?![A-Za-z])(?=\\(?:math[a-z]+|" + _fns + r")(?![A-Za-z]))", r"\1 ", t)
261326      for _cmd, _sym in (("neq", "≠"), ("to", "→"), ("rightarrow", "→"),
261327                         ("longrightarrow", "→"), ("Rightarrow", "⟹"),
261328                         ("Leftrightarrow", "⟺"), ("Longleftrightarrow", "⟺"),
261329                         ("iff", "⟺"),
261330                         # v177: simbolos que a subsecao da dobra usa (o TXT da v177
261331                         # mostrou "$ _n T_n= $" no lugar de "⋂_n T_n=⊥" — defeito de
261332                         # forma REGISTRADO e corrigido aqui; vale da proxima rodada)
261333                         ("bigcap", "⋂"), ("bigcup", "⋃"), ("bot", "⊥"), ("top", "⊤"),
261334                         ("ell", "ℓ"), ("forall", "∀"), ("exists", "∃"),
261335                         ("subseteq", "⊆"), ("supseteq", "⊇"), ("perp", "⊥"),
261336                         ("leftrightarrow", "↔"), ("mapsto", "↦"),
261337                         ("le", "≤"), ("leq", "≤"), ("ge", "≥"), ("geq", "≥"),
261338                         ("approx", "≈"), ("sim", "∼"), ("times", "×"),
261339                         ("cdot", "·"), ("pm", "±"), ("infty", "∞"),
261340                         ("partial", "∂"), ("nabla", "∇"), ("sqrt", "√"),
261341                         ("sum", "Σ"), ("int", "∫"), ("oint", "∮"),
261342                         ("subseteq", "⊆"), ("subset", "⊂"), ("in", "∈"),
261343                         ("cap", "∩"), ("cup", "∪"), ("emptyset", "∅"),
261344                         ("forall", "∀"), ("exists", "∃"), ("implies", "⟹"),
261345                         ("alpha", "α"), ("beta", "β"), ("gamma", "γ"),
261346                         ("delta", "δ"), ("epsilon", "ε"), ("varepsilon", "ε"),
261347                         ("theta", "θ"), ("vartheta", "θ"), ("kappa", "κ"),
261348                         ("lambda", "λ"), ("mu", "μ"), ("nu", "ν"),
261349                         ("xi", "ξ"), ("pi", "π"), ("rho", "ρ"),
261350                         ("sigma", "σ"), ("tau", "τ"), ("phi", "φ"),
261351                         ("varphi", "φ"), ("chi", "χ"), ("psi", "ψ"),
261352                         ("omega", "ω"), ("Gamma", "Γ"), ("Delta", "Δ"),
261353                         ("Theta", "Θ"), ("Lambda", "Λ"), ("Xi", "Ξ"),
261354                         ("Pi", "Π"), ("Sigma", "Σ"), ("Phi", "Φ"),
261355                         ("Psi", "Ψ"), ("Omega", "Ω"), ("ell", "ℓ"),
261356                         ("hbar", "ℏ"),
261357                         # the signs the article uses that had no entry and were dissolved into a blank (the root, the star of the clock, the
261358                         # brackets of the state, the connectives of the clause, the sums and products of spaces, the prime of the commutant,
261359                         # the caret written in text): each reads in the TXT as in the PDF
261360                         ("eta", "η"), ("zeta", "ζ"), ("iota", "ι"), ("star", "★"), ("ast", "∗"), ("dagger", "†"), ("prime", "′"),
261361                         ("langle", "⟨"), ("rangle", "⟩"), ("lVert", "‖"), ("rVert", "‖"), ("Vert", "‖"), ("lfloor", "⌊"), ("rfloor", "⌋"),
261362                         ("neg", "¬"), ("lnot", "¬"), ("vee", "∨"), ("wedge", "∧"), ("oplus", "⊕"), ("otimes", "⊗"), ("odot", "⊙"),
261363                         ("rtimes", "⋊"), ("sqcup", "⊔"), ("sqcap", "⊓"), ("bigsqcup", "⨆"), ("setminus", "∖"), ("circ", "°"), ("surd", "√"),
261364                         ("equiv", "≡"), ("propto", "∝"), ("simeq", "≃"), ("cong", "≅"), ("succeq", "⪰"), ("lesssim", "≲"), ("gtrsim", "≳"),
261365                         ("gg", "≫"), ("mp", "∓"), ("notin", "∉"), ("ni", "∋"), ("supset", "⊃"), ("Longrightarrow", "⟹"),
261366                         ("xrightarrow", "→"), ("ldots", "…"), ("dots", "…"), ("cdots", "⋯"), ("angle", "∠"), ("sharp", "♯"),
261367                         ("natural", "♮"), ("blacksquare", "■"), ("Box", "□"), ("checkmark", "✓"), ("textasciicircum", "^")):
261368          t = _re.sub(r"\\" + _cmd + r"(?![A-Za-z])", _sym, t)
261369      t = _re.sub(r"\\mathcal\s*\{?([A-Z])\}?", r"\1", t)
261370      t = _re.sub(r"\\math(?:rm|bf|it|sf|bb|frak)\s*\{([^{}]*)\}", r"\1", t)
261371      # the accent of a letter stays on it (the mean density is not the density); over more than one character, the name and the argument
261372      _acc = {"hat": "\u0302", "bar": "\u0304", "tilde": "\u0303", "dot": "\u0307", "overline": "\u0305"}
261373  
261374      def _acento(mm):
261375          a = mm.group(2) if mm.group(2) is not None else mm.group(3)
261376          return a + _acc[mm.group(1)] if len(a) == 1 else mm.group(1) + "(" + a + ")"
261377      t = _re.sub(r"\\(hat|bar|tilde|dot|overline)(?![A-Za-z])\s*(?:\{([^{}]*)\}|([^\s{}\\]))", _acento, t)
261378      t = t.replace("\\ ", " ")
261379      # ── v305 [O JUIZO DE 31/08: o txt e' a superficie de leitura DECLARADA das
261380      # IAs (llms.txt) e servia o titulo decapitado, a Meia-Nat como "12 nat",
261381      # refs "( )" e 19 titulos PT colados no corpo] ─────────────────────────────
261382      # (a) acentos LaTeX -> UTF-8 ANTES do parse de secoes (titulos com \c{c}
261383      #     quebravam o regex de secao e o titulo colava no corpo):
261384      for _acc, _ch in (("\\'a", "á"), ("\\'e", "é"), ("\\'i", "í"), ("\\'o", "ó"),
261385                        ("\\'u", "ú"), ("\\'A", "Á"), ("\\'E", "É"), ("\\'O", "Ó"),
261386                        ("\\`a", "à"), ("\\~a", "ã"), ("\\~o", "õ"), ("\\~A", "Ã"),
261387                        ("\\^a", "â"), ("\\^e", "ê"), ("\\^o", "ô"),
261388                        ("\\c{c}", "ç"), ("\\c{C}", "Ç")):
261389          t = t.replace(_acc, _ch)
261390      t = _re.sub(r"\\i(?![A-Za-z])", "i", t)
261391      # (b) fracoes: \tfrac12 / \frac{a}{b} -- o numero central da teoria nao
261392      #     pode ler-se como "12":
261393      #     the numerator and the denominator may have braces inside or come without braces, and a sum in either of them stays grouped
261394      def _grupo(a):
261395          d = 0
261396          for ch in a:
261397              d += (ch in "({") - (ch in ")}")
261398              if d == 0 and ch in "+-−±∓ ":
261399                  return "(" + a + ")"
261400          return a
261401  
261402      def _fracao(mm):
261403          a = mm.group(1) if mm.group(1) is not None else mm.group(2)
261404          b = mm.group(3) if mm.group(3) is not None else mm.group(4)
261405          if mm.group(1) is None and mm.group(3) is None and a.isdigit() and b.isdigit():
261406              return a + "/" + b
261407          return "(" + _grupo(a) + "/" + _grupo(b) + ")"
261408      _fa = r"(?:\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}|([^\s{}\\]))"
261409      for _ in range(3):
261410          t = _re.sub(r"\\[td]?frac(?![A-Za-z])\s*" + _fa + r"\s*" + _fa, _fracao, t)
261411      # (c) comandos de tamanho/forma dissolvidos COM espaco ANTES do laco de
261412      #     textbf ("\Huge\textbf{Um: Absoluto}" virava "\HugeUm" e o txt perdia
261413      #     o proprio nome na linha 1):
261414      t = _re.sub(r"\\(?:Huge|huge|LARGE|Large|large|small|footnotesize|scriptsize|"
261415                  r"normalsize|itshape|bfseries|scshape|centering|noindent|raggedright)(?![A-Za-z])",
261416                  " ", t)
261417      # (d) referencias internas: "\S\ref{sec:x}" saia como "( )":
261418      t = _re.sub(r"\\S\\ref\{sec:([^{}]*)\}", r"§[\1]", t)
261419      t = _re.sub(r"\\ref\{sec:([^{}]*)\}", r"[\1]", t)
261420      # (e) href mantem o TEXTO (ORCID/DOI saiam duplicados "ab"):
261421      t = _re.sub(r"\\href\{[^{}]*\}\{([^{}]*)\}", r"\1", t)
261422      # (f) figuras: IfFileExists + includegraphics com [opt] (o nome da figura
261423      #     saia DUAS vezes no txt):
261424      t = _re.sub(r"\\IfFileExists\{[^{}]*\}", "", t)
261425      t = _re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^{}]*\}", "", t)
261426      t = _re.sub(r"\\parbox\{[^{}]*\}", "", t)
261427      # (g) quebras com dimensao ("\\[4pt]" deixava "[4pt]" orfao no cabecalho):
261428      t = _re.sub(r"\\\\\[[0-9.]+(?:pt|em|ex|mm|cm)\]", "\n", t)
261429      # (h) o sublinhado escapado (426 "\_" nos vereditos) e o apostrofo:
261430      t = t.replace("\\_", "_")
261431      t = t.replace("\\textquotesingle ", "'").replace("\\textquotesingle", "'")
261432      # (i) funcoes matematicas preservam o NOME ("\sin^2" saia como "^2";
261433      #     "\circ" e "\S" eram comidos):
261434      for _fn in ("arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "sech",
261435                  "sin", "cos", "tan", "log", "ln", "exp", "det", "dim", "ker", "min", "max", "lim", "arg"):
261436          t = _re.sub(r"\\" + _fn + r"(?![A-Za-z])", _fn, t)
261437      t = _re.sub(r"\\circ(?![A-Za-z])", "°", t)
261438      t = _re.sub(r"\\S(?![A-Za-z])", "§", t)
261439      t = _re.sub(r"\\(?:sub)*section\*?\{([^{}]*)\}",
261440                  lambda mm: "\n\n== " + mm.group(1) + " ==\n", t)
261441      t = _re.sub(r"\\paragraph\*?\{([^{}]*)\}",
261442                  lambda mm: "\n-- " + mm.group(1) + " --\n", t)
261443      t = _re.sub(r"\\begin\{[A-Za-z*]+\}(\[[^\]]*\])?", "", t)
261444      t = _re.sub(r"\\end\{[A-Za-z*]+\}", "", t)
261445      for _ in range(6):
261446          # v305: footnote ganha parenteses proprios -- antes o texto da nota
261447          # colava no corpo ("publicadoRemissão").
261448          t = _re.sub(r"\\footnote\{([^{}]*)\}", r" (nota: \1)", t)
261449          t = _re.sub(r"\\textsuperscript\{([^{}]*)\}", lambda mm: "^" + (mm.group(1) if len(mm.group(1)) == 1 else "(" + mm.group(1) + ")"), t)
261450          t = _re.sub(r"\\(?:textbf|textit|emph|texttt|textsf|textrm|mathrm|text|mbox|"
261451                      r"underline|kernelmk)\{([^{}]*)\}", r"\1", t)
261452      t = _re.sub(r"\\(?:label|ref|eqref|cite|hypertarget|hyperlink|includegraphics|"
261453                  r"input|bibliography|bibliographystyle)\{[^{}]*\}", "", t)
261454      t = _re.sub(r"\\item\b", "\n * ", t)
261455      t = t.replace("\\\\", "\n")
261456      t = _re.sub(r"\\[A-Za-z@]+(\[[^\]]*\])?", " ", t)
261457      def _radicando(mm):   # the radicand of more than one character stays grouped, as the exponent below; one group already between parentheses stays as it is
261458          a = mm.group(1)
261459          s = a.replace("{", "").replace("}", "")
261460          if len(s) <= 1:
261461              return "√" + a
261462          if s[0] == "(":
261463              d = 0
261464              for i, ch in enumerate(s):
261465                  d += (ch == "(") - (ch == ")")
261466                  if d == 0:
261467                      break
261468              if i == len(s) - 1:
261469                  return "√" + a
261470          return "√(" + a + ")"
261471      t = _re.sub(r"√\s*\{((?:[^{}]|\{[^{}]*\})*)\}", _radicando, t)
261472      t = _re.sub(r"\^\{([^{}]{2,})\}", r"^(\1)", t)   # v411 (A2 da revisao de terceiro da v410): o expoente agrupado de mais de um caractere fica agrupado no TXT, como no PDF
261473      t = t.replace("~", " ").replace("{", "").replace("}", "")
261474      t = t.replace("\ue000", "{").replace("\ue001", "}")   # v365: e voltam como chaves
261475      t = _re.sub(r"[ \t]+", " ", t)
261476      t = _re.sub(r" *\n *", "\n", t)
261477      t = _re.sub(r"\n{3,}", "\n\n", t)
261478      return t.strip() + "\n"
261479  
261480  
261481  # ====================== v360: TUDO ENTRA NO um.py — o corpus da bancada e as cunhagens de 16/09 ======================
261482  # Ordem do operador (16/09/2026, noite): «eu quero que tudo entre no um.py, nada fica de fora».
261483  # v360: o registro do corpus da bancada (caminho relativo a Chatgpt/, bytes, sha256, estatuto)
261484  _BENCH_CORPUS_REGISTER = [
261485      ('A2_TRACE_COMPLETION_012/INTEGRACAO_A2_INVENTARIO.json', 22638, '451b4527b6863efc84d8c0d0e43b29e27fe92fd72141584e9f0d8a9104b80d44', 'EMBEDDED'),
261486      ('A2_TRACE_COMPLETION_012/PROPOSTA_LEITORES_EXISTENTES_V2.diff', 7635, 'e3860f89fd84fb20064f0e9de6675bf368087fa6cd493e133f7301e4bcfc01f8', 'EMBEDDED'),
261487      ('A2_TRACE_COMPLETION_012/PROPOSTA_LEITORES_EXISTENTES_V2.py', 5811, '70db8370e0ca8ebb95d352de837bd870cf26745643608d6aa91851b67d5bbcfb', 'EMBEDDED'),
261488      ('A2_TRACE_COMPLETION_012/PROPOSTA_MAPA_CONSUMIDORES_V2.json', 3530, '0763849f53694bcce28fb610368c7c8abbc5456762b5ebfe0c4e843dbd7043eb', 'EMBEDDED'),
261489      ('A2_TRACE_COMPLETION_012/TESTES_LEITORES_COPIADOS_V2.json', 9450, '24bda0318a15b4b4f24ebd764794fe6f1bd058a62e0361b93fbfb0e4e1a23706', 'EMBEDDED'),
261490      ('A2_TRACE_COMPLETION_012/src/TGLExt/AuditReaderContracts012.lean', 939, 'eb7581b2da89b4256d22943e0085547de7b478c2e89dfaae3fa6861f8394a357', 'EMBEDDED'),
261491      ('ADENDO_LINEARIZADO_COARSE_LIVRE_20260909_214421_410751/ADENDO_LINEARIZADO_E_SIMPLÉTICO.md', 16122, '7459b638c9bf31404ad701bfae954b479dea06690ec57e0ecb4cee5f18909e96', 'EMBEDDED'),
261492      ('ALGEBRA_EXTERIOR_CE_077_20260910_EXECUCAO_02/LEITURA_DO_CONTROLE_CE_077.md', 3465, '2748f12cf673de03e7522f65ca72fe687479c3e066183844474285474eb81d42', 'EMBEDDED'),
261493      ('ALGEBRA_EXTERIOR_CE_077_20260910_EXECUCAO_02/RESULTADO_CE_EXATO_077.json', 66872, 'f0d15ce09e893194fa42293323234d4006b63e4cbb1f3fb02c74e78ae73b3555', 'EMBEDDED'),
261494      ('ANALISE_GIBBS_E_ADENDO_EXTENSIVO_20260909_182817_019674/ADENDO_ESTADO_FORMAL_DINAMICA.md', 1933, '85dac9813e5818ed1050130cd688c417c5f8a0dba587ad2972cb60efd3091628', 'EMBEDDED'),
261495      ('ANALISE_PROXIMO_PASSO_CUSTO_MODULAR.md', 10005, '6b458eab57a2006f939937630a87f3c916197313cb84c7523c6f0586548e8b0c', 'EMBEDDED'),
261496      ('APLICACAO_DESCIDA_OFFSHELL_075_20260910_022420_157704/APLICACAO_OFFSHELL_E_FONTES_CENTRAIS.md', 19224, '20f5280032f6a6c24220bab9dd3ce82d7ae5df7414c5fa6f34498e584181d2a1', 'EMBEDDED'),
261497      ('ATLAS_GRAVITACIONAL_SELECIONADO_20260909_143404_511881/CACHE_ATLAS.json', 5189, '11b6abfff6183fc32b11645a199a512561c490a0970d8ac07fe1247b7ba7a714', 'EMBEDDED'),
261498      ('ATLAS_GRAVITACIONAL_SELECIONADO_20260909_143404_511881/DERIVACAO_PREVIA.md', 2423, '22037416cda02c4d22a5889e80199244fbd754682fa074cdc360f6b7769e9b23', 'EMBEDDED'),
261499      ('ATLAS_GRAVITACIONAL_SELECIONADO_20260909_143404_511881/ENTREGA_ATLAS_SELECIONADO.md', 10387, '651a4127e26e0f5f12fa42ace5ce8820d4f21cbe84891a5db534e1158ad26337', 'EMBEDDED'),
261500      ('ATLAS_GRAVITACIONAL_SELECIONADO_20260909_143404_511881/MANIFESTO_ATLAS_SELECIONADO.json', 10123, '583ee044d6c8bd5ff53e8c366f6cbb482e61b71e36de54d9d41928b0b6406e08', 'EMBEDDED'),
261501      ('ATLAS_GRAVITACIONAL_SELECIONADO_20260909_143404_511881/SelectedGravitationalAtlas.lean', 15876, '5382349f180912c357b2eac07f3576bbaddddce4d6fef1294831f7a40c8423dc', 'EMBEDDED'),
261502      ('ATLAS_GRAVITACIONAL_SELECIONADO_20260909_143404_511881/build_cached_atlas.py', 7459, 'aa71b62006dccd029d6d117556514846db76f9c4cd17074d81aeae649b06b3a4', 'EMBEDDED'),
261503      ('AUDITORIA_COCICLO_COVARIANCIA_20260909_161309_333516/AUDITORIA_INTEGRACAO_63.json', 181650, '3d2b4b2d142d5191a5fcd89d2dd8a177a5698ffd1ea9a9535a30f9f053d8b545', 'EMBEDDED'),
261504      ('AUDITORIA_DOCUMENTAL_068_20260909_223634_356961/PARECER_DOCUMENTAL_068.md', 2982, 'c5382555fe25cb6b9faa91c14fb0b77ed5c2c243d6905826fd7da1d79ad49689', 'EMBEDDED'),
261505      ('AUDITORIA_INTEGRACAO_83_20260909/RELATORIO_INTEGRACAO_83.md', 1282, 'db1aabc8401e88940eb0dabc208cfdd577fadea23422c6a8943c8e6363a05b91', 'EMBEDDED'),
261506      ('AUDITORIA_INTEGRACAO_93_V2_20260909_203946_6451878/RELATORIO_INTEGRACAO_93.md', 1983, '6fe74e21e2bb7a41b659a16489f86ca6fc16b14a5b091890d41b79269d3dbb25', 'EMBEDDED'),
261507      ('AVANCO_TRES_FRENTES_20260909_114458_261086/DEDUCAO_E_PENDENCIAS.md', 12618, '0190e42db70a89e1e74575c1ec9ee79bd07193213a1f4ac0628f971b7aff8a6b', 'EMBEDDED'),
261508      ('AVANCO_TRES_FRENTES_20260909_114458_261086/MANIFESTO_CONJUNTO.json', 7560, '6946fe064875332ab64ae4d0cbeb91801791428aca2b766781c8463f2b8407b7', 'EMBEDDED'),
261509      ('AVANCO_TRES_FRENTES_20260909_114458_261086/OBRIGACOES_QUANTICAS.md', 3593, '0dacd1748f235daace32f8cd05eda8863ea00fd83bb3dc9ec0d6d9689c8b8fa4', 'EMBEDDED'),
261510      ('AffineClockAndRegion.lean', 19473, 'edc81c322f7c0bbb0737af127298b9dec408076738b50ed0faa589f56e955c25', 'EMBEDDED'),
261511      ('ApproximateBoostFlow.lean', 13752, '7ebef02628695e63527764baa04283ab7b3325f59b5dbf5e0848da0158b1fdba', 'EMBEDDED'),
261512      ('B1_PRIME_012/ADENDO_REAPROVEITAMENTO.md', 839, '28e2911047caa4deb357ef0f1ce9bb76ca70fbd0614671c314d4c63af86920af', 'EMBEDDED'),
261513      ('B1_PRIME_012/AUDITORIA_B1_PRIME.json', 46996, '56a6b4885b96ba4c906288f2bbbc42d2adefe87778d87fc6e027153e0bd7f7c5', 'EMBEDDED'),
261514      ('B1_PRIME_012/ERROS_E_CORRECOES.md', 2494, 'aedfd7abe9ed2a5cced1a13e8f7126e813669e43da014fbe3199d1cd714ec328', 'EMBEDDED'),
261515      ('B1_PRIME_012/LIMITES.md', 4190, 'fde5dc862b6571eb090ef8e0421c77e2688d8a4a1a600711e3b0ab96de5bf58b', 'EMBEDDED'),
261516      ('B1_PRIME_012/MANIFESTO_B1_PRIME.json', 15933, '23815f442de37a88a3ba568f2e74279f51dcf5396c890c131f6fe6f1a1f15c68', 'EMBEDDED'),
261517      ('B1_PRIME_012/PROPOSTA_CONSUMIDOR.json', 781, '71ec8c0a356f5cd05a8452c72c27e928d5af571e6a502d36c8ee3c18644c239b', 'EMBEDDED'),
261518      ('B1_PRIME_012/REAPROVEITAMENTO_B1_PRIME.json', 42400, '9f4f6329307ae4aa5541cfe9a1170be302b48a9ebfd77daae53f89f6dde52571', 'EMBEDDED'),
261519      ('B1_PRIME_012/REAPROVEITAMENTO_B1_PRIME.md', 37883, 'fdbc1eb38c9109221fa8239afbca471d143b711583bf1c549195a6d15ac0e2fa', 'EMBEDDED'),
261520      ('B1_PRIME_012/kernel/TGLExt/AuditSameBetaFourFaces.lean', 3251, '323fa485069d2a3e7a4a0020c3fadc7b96dc044c42b7711df5e0287d42c67b03', 'EMBEDDED'),
261521      ('BV_ANOMALIAS_SIGMA_FORMAL_20260909_215557/BV_LOCAL_SIGMA_E_RENORMALIZACAO_CONDICIONAL.md', 25611, '14f18119239fe1bd9971a6860dc094efb9fd4c201b43eb5211532373bf7b4da8', 'EMBEDDED'),
261522      ('BinaryRelativeQuartic.lean', 7008, 'be583d787868a0e6a096316a01a165e5eec9c31a81fd1082d90fb6069df22adb', 'EMBEDDED'),
261523      ('BoostHeatConstruction.lean', 9266, '234220c4ca22132fb06bf0f467d6485b4da3e40b352bb6d724e77117b476bad1', 'EMBEDDED'),
261524      ('BoostMetricJets.lean', 7673, '97644f0b3ae15658c786f421afcec46b0bb31ea0cfa0a60d3fe438b88604a440', 'EMBEDDED'),
261525      ('BoostMetricPullback.lean', 5498, '66a64e6a57aaa010258423e4698ff8e898914d1f1110a3c41ffd0109f7496b55', 'EMBEDDED'),
261526      ('BoundedGraphOperator.lean', 8370, '04187c2ea7f179531f70c4f2fbc09e6815b5ac91898d169eb16d93595f9e7db4', 'EMBEDDED'),
261527      ('BoundedGraphStandardSubspace.lean', 5021, '13466a75d794fdb3a721e799ea0320730e1b03394dc0a78e487e011bc15d0645', 'EMBEDDED'),
261528      ('CALOR_COMPLETO_EINSTEIN_SIGMA_069_20260909_224252_371553/COEFICIENTE_COMPLETO_UMA_VOLTA.md', 21867, 'ab4da8232fb0b55b33deed79b82fbe99f2a01ce895332d7e585f53925ac5b4e2', 'EMBEDDED'),
261529      ('CANDIDATOS_WEYL_E_OBSTRUCAO_079_20260910_041607_7604358/WEYL_CC_M_E_FALHA_DO_COMPLETAMENTO.md', 16685, '4436140a9b0f3164c2fca0237f1bd4389ad1cbf5a61d4fbfd82ff0ef52b6aeb5', 'EMBEDDED'),
261530      ('CANDIDATO_DERIVADA_WEYL_083_20260910/CANDIDATO_J1_BETA_E_DETECTOR_NAO_NULO.md', 17974, '07ac9329276e3df3900c70808b226899b9420eac8c56dae27d0980db6b2177d9', 'EMBEDDED'),
261531      ('CANDIDATO_DERIVADA_WEYL_083_20260910/CONTROLE_COVARIANTE_J1_083.json', 6962, 'c6d72ec8d2c2aaeccb8c797e772ecf7073b0c9d73d97472b05ff15b8a28aad99', 'EMBEDDED'),
261532      ('CARACTERES_LORENTZ_EXATOS_080_20260910_043034_5085368/CARACTER_EXATO_LAMBDA3_WG_080.json', 8932, '308044df30a582fd4940a41df828b8bc9a44a69d742b4f01e2686ca179356ef7', 'EMBEDDED'),
261533      ('CARACTERES_LORENTZ_EXATOS_080_20260910_043034_5085368/DECOMPOSICAO_EXATA_LAMBDA3_E_TORRES_WEYL.md', 7594, 'e4eb9f3aca95e4c3d988c7f55254fe61645fe39fe74b0d80422009d779d85bde', 'EMBEDDED'),
261534      ('CE_LINEAR_WEYL_TODOS_GRAUS_087_20260910/ACICLICIDADE_CE_LINEAR_E_PRIMEIRO_DIFERENCIAL.md', 14905, 'e1a3834a546b9e0a78a00d2dae6066d9867c2f2ac81541802948ed635b8dc2da', 'EMBEDDED'),
261535      ('CLASSES_CARACTERISTICAS_C0_20260909_221649/EULER_PONTRYAGIN_ON_SHELL_E_LIMITE_C0.md', 14254, 'cc67cb0326dc6e21ce6ea84e32700ef07de3058991c865841ffefdf37ee3af3c', 'EMBEDDED'),
261536      ('CLASSE_PAR_BRST_COMPLETA_087_20260910/CLASSE_PAR_EM_H4_BRST_E_PONTRYAGIN_EXATO.md', 14186, 'bd1a27316e99c33718e583f9442f8869bc3a234c63e3d20c74ee36abec43da5c', 'EMBEDDED'),
261537      ('CME_DIMENSIONAL_EINSTEIN_SIGMA_071_20260910/CME_DIMENSIONAL_E_CONTRATO_DE_TRANSFERENCIA.md', 12250, 'd4c325e7d0220609829f47f0ba6e7768690ec74762d2bfeabe5b85cf0fb2b86b', 'EMBEDDED'),
261538      ('COARSE_GRAINING_VARIACIONAL_LIVRE_20260909_212902_6343960/PROVA_COARSE_GRAINING_LIVRE.md', 15946, 'e693923687ce166904749a7964ce190f2bd04f0c795cc4c4e48a0a24e94d4996', 'EMBEDDED'),
261539      ('COCICLO_TORRE_COMPLETA_20260908_154315_552152/AUDITORIA_MODELO_20260908_155734_006832.json', 44145, '8fc9c17da80053cfc6905624fe640a8b78c3778fb8ed8dc38cd15b1fef8fa0a2', 'EMBEDDED'),
261540      ('COCICLO_TORRE_COMPLETA_20260908_154315_552152/DEMONSTRACAO_NO_MODELO_COMPLETO.md', 20528, 'f0a225d4bfc0bfd80e67e99e299d1deb65e1089ebb209381607e12fe84a93f38', 'EMBEDDED'),
261541      ('COCICLO_TORRE_COMPLETA_20260908_154315_552152/ExistingTowerRealization.lean', 5239, '9516eccd49d6d3722ecab1e90ad79bb75fee6dba5207c66e1679afa93c97f78b', 'EMBEDDED'),
261542      ('COCICLO_TORRE_COMPLETA_20260908_154315_552152/GeometricLikelihoodSeparation.lean', 7522, '41e57344f66c6b5b045805fa7a523b05c47ed6fef99792e34deadcc8e18c6d4f', 'EMBEDDED'),
261543      ('COCICLO_TORRE_COMPLETA_20260908_154315_552152/InfiniteCocycleDecoding.lean', 6551, '2a7574e1f4be21bcbc688688ef8235740be01975716b24167279961ad33caf2e', 'EMBEDDED'),
261544      ('COCICLO_TORRE_COMPLETA_20260908_154315_552152/VERIFICACAO_ENTREGA_20260908_160358_212192.json', 7930, 'bfc98edfa290b1ac570d045ad9b07d7ec1e5d8dfd509c91e74c896fefd8119dd', 'EMBEDDED'),
261545      ('COCICLO_TORRE_COMPLETA_20260908_154315_552152/audit_existing_model.py', 6332, 'df522fed5f34f2a00083ad66fe1e7cbc77225d30438778595034e0b6c90412d8', 'EMBEDDED'),
261546      ('COCICLO_TORRE_COMPLETA_20260908_154315_552152/build_realization.py', 5765, '99ae830d3a93342b32651ccac4e2c3fe97ef79143fa7dd15e0e39cbe0dda2730', 'EMBEDDED'),
261547      ('COCICLO_TORRE_COMPLETA_20260908_154315_552152/verify_delivery.py', 5175, '61b0dfb6a0300faff3b852265ff0ed2c2d3e37a09701087a7a38b52357f52ce4', 'EMBEDDED'),
261548      ('COHOMOLOGIA_ESPECTADOR_B0_073_20260910/PRIMITIVA_ORDINARIA_COM_B0_E_LIMITE_ADMISSIVEL.md', 20130, 'e70d92bc5177566d242b1ae96ff6c0433190e0aaceb042a4c953613fb787b761', 'EMBEDDED'),
261549      ('COHOMOLOGIA_QUADRATICA_WEYL_081_20260910/H3_E5_BIANCHI_E_REPRESENTANTES_QUADRATICOS_WEYL.md', 18263, '525d60c229e589fa57efe0fea2615c96291e6b7af321c799650416804d4a3f6d', 'EMBEDDED'),
261550      ('COLAGEM_GRAVITACIONAL_20260909_142505_750002/SelectedAtlasGluing.lean', 3857, 'd9600e75ae5a9c53d64f9820c4aee3fee193a373d825dbd0b62a4dc903b53ab1', 'EMBEDDED'),
261551      ('COMBINACAO_TT_E_FALHA_ISOTROPIA_083_20260910/COMBINACAO_NO_DETECTOR_E_CONTRAEXEMPLO_ISOTROPIA.md', 13055, '5fea1dee96cd7c52ff018596ff52cfefd11d6a5bffdd6b6215a6c8792134a9a0', 'EMBEDDED'),
261552      ('COMPARACAO_CAUSAL_FUNDOS_072_20260910/CONTRATO_ADMISSIBILIDADE_Q2.md', 11570, 'bc995257abcd25925fb50be98878698be90680723238fc07beefe35c874b40ee', 'EMBEDDED'),
261553      ('COMPARACAO_CAUSAL_FUNDOS_072_20260910/TRANSPORTE_E_WARD_REFERENCIA.md', 15834, 'befb2e2f9060d3e65be4dc09b7744aac3bc195d915390eb784f04026b873bd8e', 'EMBEDDED'),
261554      ('COMPARACAO_LIM1_COEFICIENTES_078_20260910/LIM1_POLINOMIAL_ANALITICO_FORMAL_E_SUAVE.md', 7194, '2e0fd0a513cccdff8c9b647cd72f2447f515e975db1220eb7feb586078ed90a8', 'EMBEDDED'),
261555      ('COMPLETACAO_REES_BRST_074_20260910/COMPLETACAO_POR_LACOS_E_VALENCIA.md', 11945, '68855257cf07817eb12e0262ae0f9e0a560d2ff669c8ff95107fad22be75f3da', 'EMBEDDED'),
261556      ('COMPLETAMENTO_GL_ORTOGONAL_079_20260910/CORRENTE_QUADRATICA_E_EQUIVALENCIA_DAS_CONEXOES.md', 13722, '67016efe02acf6299e4eb57baade851fc0a19f74cc87c164fbfd7ee673698eac', 'EMBEDDED'),
261557      ('COMPLEXO_CE_QUADRATICO_082_20260910/IDENTIFICACAO_D1_CE_KILLING_E_JATOS_WEYL.md', 20817, '1eaadff1f2c39c61d64fa60a1b46de862396dee52068a0f85ef6e68748e5fabf', 'EMBEDDED'),
261558      ('COMPLEXO_RELATIVO_QUADRATICO_087_20260910_070916_3378612/GERACAO_CURVA_RELATIVO_E_CE_QUADRATICO.md', 25338, '1a29fb6b83d188898c87656304357949ce179093f953ada3b4e54de18b55e3da', 'EMBEDDED'),
261559      ('COMUTANTE_FOCK_SUAVE_073_20260910/COMUTANTE_ESCALAR_E_CARGA_CONDICIONAL.md', 11632, 'ce825eef8cce9369c550a8404810266db034419a7cd97fe2cafa3fa68c02c427', 'EMBEDDED'),
261560      ('CONE_VOLUME_20260909_112343_982192/ConeVolumeReconstruction.lean', 7440, '2fd25af784f607c9ac4a8c71c0656fd33bb225ff655d904f1764efde89bc38b9', 'EMBEDDED'),
261561      ('CONSERVACAO_SIGMA_AGREGADA_20260909_202331_958482/SigmaMatterConservation.lean', 13844, '4e66a8bc3a35ffe9616e04805feffb5563e1f58229ba9d8676f3f486ebe2543e', 'EMBEDDED'),
261562      ('CONSTRUCAO_INTERAGENTE_CAUSAL_069_20260909/DICIONARIO_GRASSMANN_E_ACAO_BV.md', 7610, '5cefd0a1be321e426627d9ad14a5cf1c788b98a4456d2190d1ba5932a7698124', 'EMBEDDED'),
261563      ('CONSTRUCAO_INTERAGENTE_CAUSAL_069_20260909/PRODUTOS_TEMPORAIS_E_ANOMALIA_LOCAL.md', 16140, '7884a4da5030c5befdad567cff75f4011add1a571a1bb36dee7e9da5a39b6676', 'EMBEDDED'),
261564      ('CONSTRUCAO_INTERAGENTE_CAUSAL_069_20260909/REVISAO_ESPECIALIZACAO_E_DECISAO.md', 2976, '5dd751107cf3bf82e6eda9a15ecd8da2c5b021c6bbfeea51beddc17633625c93', 'EMBEDDED'),
261565      ('CONSTRUCAO_INTERAGENTE_CAUSAL_069_20260909/TERMO_QUARTICO_NAO_ABSORVIDO.md', 6037, '8571a9d2882e46d3ad6889d46e308a2a76c76275db4a68049a52d2b6c0cd8b61', 'EMBEDDED'),
261566      ('CONTINUACAO036_DERIVACAO_PREVIA.md', 3873, '1ce954dc7ff0c2ab1bcd4d284d0c2f72f6bc807d7d7b2aec00f4d320d71e9062', 'EMBEDDED'),
261567      ('CONTINUACAO036_PARECER.md', 8800, '6b935dcb7546531f76d07c545614d120b37fcab67c9cfbe00d60f3760254c528', 'EMBEDDED'),
261568      ('CONTINUACAO037_PARECER.md', 13135, 'b02090e552c9cc5e0eead6ba3a512e5a6d4f2f7efadf4567f296e7c682e39e3b', 'EMBEDDED'),
261569      ('CONTINUACAO039_CLEAN_20260906_183529_002088/FAILURE.json', 1859, '8ec05fb48b8273d936496b1c710c29f21b74236c3365b057687359d7725116d0', 'EMBEDDED'),
261570      ('CONTINUACAO039_CLEAN_20260906_183749_001165/FAILURE.json', 2357, '7c0a105306683baadcaf84383af6cbc56a56714e58d9896c1a0b122a86bb4c5d', 'EMBEDDED'),
261571      ('CONTINUACAO039_CLEAN_20260906_183900_984510/FAILURE.json', 2773, '219c9ab193b3fb12828326fc8018cc77731836ed6ca1fc08daf5c0af53262599', 'EMBEDDED'),
261572      ('CONTINUACAO039_CLEAN_20260906_184143_075124/FAILURE.json', 122887, '1d822a5e68d611aca0f36870be4bf79c4803d9575c7d48c5c049989f81b459bb', 'EMBEDDED'),
261573      ('CONTINUACAO039_CLEAN_20260906_184803_948747/FAILURE.json', 123470, '425c4595e5c83ae5262522dd3473acee36efcde22740b23cb180f54d71e9cfd7', 'EMBEDDED'),
261574      ('CONTINUACAO039_CLEAN_20260906_185519_436442/Imports039All.lean', 128, '3a6721f632361b3bf35cc1c49c5c28b4e1acdbfa4a99b86af77cd9d27ba5e45c', 'EMBEDDED'),
261575      ('CONTINUACAO039_DERIVACAO_PREVIA.md', 3907, 'adf99ee3cb303cb69d0a9a6ddb8a81cb8550c98d4f49e5c788037e7a532a4a69', 'EMBEDDED'),
261576      ('CONTINUACAO039_PARECER.md', 10028, '3a832ed70f92fc2ec87f7eb1314685f7395dbd13b3cbc0a541f0e007ed74baa7', 'EMBEDDED'),
261577      ('CONTINUACAO040_CLEAN_20260906_191700_392611/FAILURE.json', 120986, 'cc43e590987159d6fce9a4caad0534eb6e43878e3c5b5d0c68f2576672721740', 'EMBEDDED'),
261578      ('CONTINUACAO040_CLEAN_20260906_192046_309292/FAILURE.json', 120986, '0b2eff2ae7f119b92227526d377d5925deb3554ff6a9b0f31533a0ac0bd5596c', 'EMBEDDED'),
261579      ('CONTINUACAO040_CLEAN_20260906_192505_910662/FAILURE.json', 129390, '1a173ccb4237e3d7b0773b1bdd06068a1ee66ff7392d30fc6696c625be2d21a5', 'EMBEDDED'),
261580      ('CONTINUACAO040_CLEAN_20260906_193429_670834/FAILURE.json', 130110, '8c7f555ddc982133e616b9ab82d59c41cf38201515595832f9197eaa54703923', 'EMBEDDED'),
261581      ('CONTINUACAO040_CLEAN_20260906_193600_814596/FAILURE.json', 130546, '879386f0bb91bc9277776167e9f6a510b4f36098e149d2b0ae609cf4fd274a88', 'EMBEDDED'),
261582      ('CONTINUACAO040_CLEAN_20260906_193807_902890/FAILURE.json', 132834, '91bf86cde864ff38002650d70c38c4d185c3483d4a32fb67c250a19f5beda68a', 'EMBEDDED'),
261583      ('CONTINUACAO040_CLEAN_20260906_194520_489781/FAILURE.json', 132834, 'e84b687ca4318fccc9910e410d7857df4608b5e4a3252f53e6a2b1fdbd6f1953', 'EMBEDDED'),
261584      ('CONTINUACAO040_CLEAN_20260906_194925_843151/FAILURE.json', 132953, '99114e38dce89a5141ccfa304686d6ffa475d0fb5698bd6a9ae9b0d37bfb1fd2', 'EMBEDDED'),
261585      ('CONTINUACAO040_CLEAN_20260906_195209_944090/FAILURE.json', 133381, '654ef1b2100dca9eb0cf8d1031450e573ecd6daf8803d6b0374a2617f8ef65f3', 'EMBEDDED'),
261586      ('CONTINUACAO040_CLEAN_20260906_195604_321616/FAILURE.json', 133381, '979ff0bbbdd424a512e4d08c7c4d6efc25c796f58611d565e989eb1d6b81fd28', 'EMBEDDED'),
261587      ('CONTINUACAO040_CLEAN_20260906_195847_774611/FAILURE.json', 133976, 'f7df1be2c8ae2c716922a9ad1113d82a13968ffb51488c1eba81e12ce6ff62ea', 'EMBEDDED'),
261588      ('CONTINUACAO040_CLEAN_20260906_200252_721250/FAILURE.json', 133976, 'cdc3872208e92f5ed5adcd28892a5125f3fdcb9ca252acbf36dd9dc093634f13', 'EMBEDDED'),
261589      ('CONTINUACAO040_CLEAN_20260906_200606_757475/Imports040All.lean', 147, 'f8359738f54113067ddfce0ef918e0a7adcf9242cb75bf84f69952482414eccd', 'EMBEDDED'),
261590      ('CONTINUACAO040_DERIVACAO_PREVIA.md', 10957, 'a42f8ace73b3cb1cf2b660190fb31874299986fc16e5758f8f26894ecb05b1d9', 'EMBEDDED'),
261591      ('CONTINUACAO040_PARECER.md', 16581, '822840de09a48cb4d2c3cf194b5de7cb842aec58c5addcc433082eac5e6f95fb', 'EMBEDDED'),
261592      ('CONTINUACAO041_CLEAN_20260906_203556_136408/Imports041All.lean', 50, '8a67eb7a681e28d58325a59f52c3641c5bef1bc6a76d0d80290bbfff0cc2a041', 'EMBEDDED'),
261593      ('CONTINUACAO041_DERIVACAO_PREVIA.md', 3179, '606f4bc8dfa4965179fae5b7c73c611c1e975d928ab6de82a13bbe7f788b64c2', 'EMBEDDED'),
261594      ('CONTINUACAO041_PARECER.md', 9373, '1b87df4bd4c84f7cd7224fb60480ea671d5b8fa8138c33cf59931519bfd604c7', 'EMBEDDED'),
261595      ('CONTINUACAO042_DERIVACAO_PREVIA.md', 5101, 'eaf19dd48f7fc77b056ca0b8742a5dad2e30c688970dba97041ceaa7b9b80f3b', 'EMBEDDED'),
261596      ('CONTINUACAO042_PARECER.md', 9271, 'a6f55106ccea3854c2da9858224488a12d9586e2a4be06afb2a7bcf72dad7ac9', 'EMBEDDED'),
261597      ('CONTINUACAO043_DERIVACAO_PREVIA.md', 5014, '3e664034600d5af5cf58732c3bdf1d986d54d15ba428da3f9ca2d9471f717127', 'EMBEDDED'),
261598      ('CONTINUACAO043_PARECER.md', 9360, '5a1d7f422e7419bd9ae553594172c51874444adfd49c58bf05ecd1c4fa4fbabd', 'EMBEDDED'),
261599      ('CONTINUACAO044_DERIVACAO_PREVIA.md', 5181, 'f371bb66aae4dfbf2e50dedd72c415450c73ef8f8ab645e9c8f9b6fc65c4dd5b', 'EMBEDDED'),
261600      ('CONTINUACAO044_PARECER.md', 11723, '3da8c063949633bbd2741a940ec8dcb2ac50b7b58200ef9075662132fa14180e', 'EMBEDDED'),
261601      ('CONTINUACAO045_UPSTREAM.json', 4326, '0df23179998f85b18c6676701e59667af824198b24dcf859ea224042e9c8a545', 'EMBEDDED'),
261602      ('CONTINUACAO047_DERIVACAO_PREVIA.md', 2642, 'b6a63f3aaab341958fa0c6dac68791b739cab7320a575b57d98d5ad433df7537', 'EMBEDDED'),
261603      ('CONTINUACAO047_PARECER.md', 6529, 'a09cb486ff1d23a2026643582b52ac051d0e379dd4431285a3ee063937652462', 'EMBEDDED'),
261604      ('CONTINUACAO047_REVISAO_INDEPENDENTE.md', 12711, '4b6eae454adf9307d8b9820a80584d54bb1110b9a942461acce4eae2806ae4c5', 'EMBEDDED'),
261605      ('CONTINUACAO048_DERIVACAO_PREVIA.md', 1925, '2d10d260b07c8bc962b40abe8fdb3208ee554f5f3cd0f326ef4b3aac2cc2d9f8', 'EMBEDDED'),
261606      ('CONTINUACAO048_PARECER.md', 6335, '6c4330541f55f659aaa38b37b44f74641f06f98a7405966931682e954b1db23a', 'EMBEDDED'),
261607      ('CONTINUACAO048_REVISAO_INDEPENDENTE.md', 9145, 'fbf374a63d04e48d797f51810e77ef9c9035845a2a1d59c21acfafe6fc87b8f6', 'EMBEDDED'),
261608      ('CONTINUACAO049_DERIVACAO_PREVIA.md', 2298, '4b1cb560ffd7bd5776bf2086a85fe7f5de883053ea2963645486ad5b6abbbaeb', 'EMBEDDED'),
261609      ('CONTINUACAO049_MANIFESTO.json', 69484, 'c2bd2c948ed18fae8b7f19f900ee5622da205f19c0760c2a847a1b08ed7dfedf', 'EMBEDDED'),
261610      ('CONTINUACAO049_PARECER.md', 6282, 'f8369b6964cc3d60fde95918057abbfe3f990144e51d540e42813f131b8f358c', 'EMBEDDED'),
261611      ('CONTINUACAO049_REVISAO_INDEPENDENTE.md', 9501, '55d2c6db01d07bf92d7172d2521de4d867022539e82368e03abd356cd604fb24', 'EMBEDDED'),
261612      ('CONTINUACAO050_DERIVACAO_PREVIA.md', 3046, '69e6244161979cd458ae320978404dd4a39a8379ad416ec8d935102793c6e9ab', 'EMBEDDED'),
261613      ('CONTINUACAO050_PARECER.md', 6642, '95cc825e379539d2641609e5a533e74bf8c2c37aa5d45c56c45b200ea6e82aef', 'EMBEDDED'),
261614      ('CONTINUACAO050_REVISAO_INDEPENDENTE.md', 12110, '378526a7d5138570d6d2af40f59ab5a9687c2c4c72f31c5e611cd557976b448c', 'EMBEDDED'),
261615      ('CONTINUACAO051_DERIVACAO_PREVIA.md', 3948, 'a23fe89283932d265ed9ab21936e89eed1a15d92e2d53eb06de90c940b538859', 'EMBEDDED'),
261616      ('CONTINUACAO051_PARECER.md', 8449, 'b0e3e847ca75d99656d8708dbe8356de1a16429cea09fac8a55c6c497946b0ea', 'EMBEDDED'),
261617      ('CONTINUACAO051_REVISAO_INDEPENDENTE.md', 9343, '2db09e25b2fc95db37cce84646bc4e179e37a0da6bb930094df8711823c860f9', 'EMBEDDED'),
261618      ('CONTINUACAO052_DERIVACAO_PREVIA.md', 5106, '5d4b294dba4a3499532719cbde63104f5acfedaaf8d459c52fb98de5b0bee182', 'EMBEDDED'),
261619      ('CONTINUACAO052_PARECER.md', 10533, '645352d20aa7397c034c5920fba7cb8d88ba3d8f3212a7a1c909d435e0b06fd7', 'EMBEDDED'),
261620      ('CONTINUACAO052_REVISAO_INDEPENDENTE.md', 12119, '31a9a0c70b54bbfd2ea0efdd659d26ed6db2cd891d285e5cf025352cd44ce84a', 'EMBEDDED'),
261621      ('CONTINUACAO053_DERIVACAO_PREVIA.md', 5396, '52d39aa9ebacc80ce2c4c86ee70483c2d9a0a2c5e4d2b0d31f68541601b65ab0', 'EMBEDDED'),
261622      ('CONTINUACAO053_PARECER.md', 12718, '1a54e74dd0ed157dfbab730b15e9bfdbb70a22df872aa4d85fa218f835a70cb1', 'EMBEDDED'),
261623      ('CONTINUACAO053_REVISAO_HORIZONTE_RAIZ.md', 4000, '006573f252d08987594adb436a97485c2de2ef5c847bf2332617ec9bfabb65f9', 'EMBEDDED'),
261624      ('CONTINUACAO053_REVISAO_INDEPENDENTE.md', 11349, 'ba0849ac771cf20e3b769bb112cf497116900613128ffd1cd2acc4ee7ba0e88d', 'EMBEDDED'),
261625      ('CONTINUACAO053_REVISAO_INFRA_NEWTON.md', 6173, '5a0e77060d0c55a896d8865985082d169321b7de4494cce929653e5437fd1337', 'EMBEDDED'),
261626      ('CONTINUACAO053_REVISAO_LOCAL_BEAUVOIR.md', 6470, '9df9a538271e7da792cc5199ff2daaf9a798a6e364fa084b0b204bf32752bda8', 'EMBEDDED'),
261627      ('CONTINUACAO053_REVISAO_TORRE_NEWTON.md', 7658, '816f9af422e36a53a3014b5c0380ce5585d8c3a1f64b7b45593fda5e99c01737', 'EMBEDDED'),
261628      ('CONTINUACAO054_DERIVACAO_PREVIA.md', 7558, 'd9988eb729af6e8ae23bfb12cbeb0f1d8bf21098055ca8f65a1af76ce2b3863e', 'EMBEDDED'),
261629      ('CONTINUACAO054_PARECER.md', 10346, '7b3296dcacc5ef14ceba8ca33c5a2332925e082a346aa7e7c048144add4f4367', 'EMBEDDED'),
261630      ('CONTINUACAO054_REVISAO_GENERICO_SERIE_MC.md', 4488, 'a9d1ef0192e42c89250a284922e8d88347a8d27381e1955e6defe803e7202777', 'EMBEDDED'),
261631      ('CONTINUACAO054_REVISAO_INDEPENDENTE.md', 12986, '60efd049b3a50ca1b34429c8189bf6d004b95b6b63767ba1784e9ab83c3a0376', 'EMBEDDED'),
261632      ('CONTINUACAO054_REVISAO_INFRA_NEWTON.md', 9366, '4bce5d9c519fa91be47926448df5612baa865785ea86c70032fb44c31cfbaff3', 'EMBEDDED'),
261633      ('CONTINUACAO054_REVISAO_TORRE_NEWTON.md', 7918, '6b2cab44fc656180e43b6096bf5b4d33c60fd1b945b9e1d6cd0f87186e557aea', 'EMBEDDED'),
261634      ('CONTRATO_CRITERIO_ANOMALIAS_087_20260910/CRITERIO_074_GRUPOS_EXATOS_E_MAPA_085_086.md', 26162, '0e8ce6fa38afee0752c8fdb7a9c4b2faa9d0d203b82719b67e1154f21939dcd6', 'EMBEDDED'),
261635      ('CONTROLE_EINSTEIN_LINEARIZADO_078_20260910/RESULTADO_EINSTEIN_LINEARIZADO_078.json', 10113, 'dad3979d76d5adc4e7dec48d971f43167923d36fcdc99ea02619fd33b6f68a13', 'EMBEDDED'),
261636      ('CONTROLE_EINSTEIN_QUADRATICO_079_20260910/LEITURA_DO_CONTROLE_QUADRATICO_079.md', 2079, '64ef81bcdd71e785eb6156e15416f3d8fd73604d40e526f4aa96a0081d663fba', 'EMBEDDED'),
261637      ('CONTROLE_EINSTEIN_QUADRATICO_079_20260910/RESULTADO_EINSTEIN_QUADRATICO_079.json', 5263, 'ec15575b1a6fa1f84e92a2f46130cd01f9f1fd7b95765e963bfc4ea3abb3d0c7', 'EMBEDDED'),
261638      ('CONTROLE_WEYL_PONTUAL_078_20260910/RESULTADO_WEYL_PONTUAL_078.json', 2380, 'a9633f71b955919412a39030ae1c63b0488d132636d1684397be2ceb9cd09b16', 'EMBEDDED'),
261639      ('CONVENCAO_ACAO_ESTADO_LOCAL_20260909_214710_215498/CONVENCAO_SINAL_E_TRANSPORTE.md', 5389, 'e5323b847c1eb98eef9f6cd9262e13e3654c27b10df624f84a82808262e57669', 'EMBEDDED'),
261640      ('COORDENADAS_FINITAS_20260909_153310_253904/FiniteEinsteinNaturality.lean', 4809, 'd26cf29e648b3d08a7193d139df64008f79a310b03a2f8c8bfb950b62df0548a', 'EMBEDDED'),
261641      ('COPIA_INTEGRADA_20260909_114310_143963/RECIBO_FINAL.json', 1996, '64deea5d3d268882ae41817ef32325abd826da3024a0aaa1fae5dce0ea3ac4b7', 'EMBEDDED'),
261642      ('COPIA_INTEGRADA_20260909_114310_143963/RECIBO_INTEGRACAO_E_COMPILACAO.md', 4289, '4ae25f524dab9cc5dee8780b68fdadfd1713a22d11a79ffff4c29f3296b3a7a7', 'EMBEDDED'),
261643      ('COPIA_INTEGRADA_20260909_123143_547568/DIAGNOSTICO_NOMES_CURTOS.json', 1867, '45ad94fc85ae9f51e17116580258d60e2bbe7e02e83e93d3638a34e55734499c', 'EMBEDDED'),
261644      ('COPIA_INTEGRADA_20260909_123143_547568/INTEGRATION_RESULT.json', 68630, 'ed044159511e1dcc438040b6455b03f77cdf18eb05b1bfc78e1b9c91853bdd98', 'EMBEDDED'),
261645      ('COPIA_INTEGRADA_20260909_123143_547568/RECIBO_FINAL.json', 2393, '352450d859e6dbc879edb3ec1eb99617b218533e072d44cf83a60c5f4d038f90', 'EMBEDDED'),
261646      ('COPIA_INTEGRADA_20260909_123143_547568/RECIBO_INTEGRACAO_E_COMPILACAO.md', 7470, 'd4f02986d9bcacd5ce1a064bb181609e267033111408d4f0030c16c37ec125b1', 'EMBEDDED'),
261647      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/AffineSamplingObstruction.lean', 13872, 'aea64ae26baf747e7d4c7415acaaeb69423e259efe1e7067e8dd210ba07758ae', 'EMBEDDED'),
261648      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/ConeVolumeReconstruction.lean', 7440, '2fd25af784f607c9ac4a8c71c0656fd33bb225ff655d904f1764efde89bc38b9', 'EMBEDDED'),
261649      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/FisherCorrectedEinstein.lean', 8208, '8b5303fa3396177adb1e2b1a0323c03698ebe71db8e81d358f87dd87dd74d88d', 'EMBEDDED'),
261650      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/FisherInformationTensor.lean', 13182, '9b3bb75b946578ceb0580ad132f93544795190e401ebd067ea8b8d2b7825336e', 'EMBEDDED'),
261651      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/GeneralAngularTensorCodec.lean', 12520, '1b85b13d2bd4edef11016dabb975a73526828232d59b4f7c812dacb886d3f4c4', 'EMBEDDED'),
261652      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/GeneralLinearizedGauge.lean', 9015, '41f58f1a574b0c9ba726038ab1ae8f02597c8d14b3941b15b1c37964b1ec9721', 'EMBEDDED'),
261653      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/GeneralMetricClausius.lean', 6812, '62d423fb52ab27333d71aefab3fb709999478a2e0e7f4333ce614cc3f54a0b5a', 'EMBEDDED'),
261654      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/GeneralMetricEinstein.lean', 12068, '2010b6edae79bb2f66f5ace4b764e6179d624e288892d777ca87c618a48eab1f', 'EMBEDDED'),
261655      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/ModularOpticalIdentity.lean', 8066, '43d74653eba3df2d8dc4ab9025ebf5f7313e3ca660e7ee9534b63e95ca70e9da', 'EMBEDDED'),
261656      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/ProbabilityRecordState.lean', 7652, '326e09dd614808751fef1143fa100ad83374cf1879d8df3747384c4bd898fbbd', 'EMBEDDED'),
261657      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/ScatteringOutcomeRecord.lean', 10811, '588e3f0d108449335792d6d9732a7bfdee47371ff67674058c521b83e4b5c22e', 'EMBEDDED'),
261658      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/SelectedAmplitudeGeometry.lean', 10638, '5ef5f3c97387d68d7dee55ed5bee26ac4035b27f127b9ebdd8383354ca8f0b8c', 'EMBEDDED'),
261659      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/SelectionAngleReconstruction.lean', 3560, 'b12f9e22e0f311260658fdc3d1259bf18743733752b1adf7f9f5d8d92520ed54', 'EMBEDDED'),
261660      ('COPIA_INTEGRADA_20260909_123143_547568/transposed_sources/TGLExt/SelectionOutcomeRecord.lean', 9266, '7fad1e09f1b92ec68c502e6c9bc72666464f6503b7d9b61e1792998f52b9d924', 'EMBEDDED'),
261661      ('COPIA_INTEGRADA_20260909_134555_358057/RECIBO_FINAL.json', 3501, 'e7c9b0758a5604d8560052c278e14472151210f28133fe131c664d565249a5f9', 'EMBEDDED'),
261662      ('COPIA_INTEGRADA_20260909_150458_780534/AUDITORIA_INDEPENDENTE/RELATORIO_AUDITORIA_INDEPENDENTE.md', 3858, 'e3e1fee91c006afb9f78fb5fcc575013d3e751b0800fd4739159aa25d78c7a82', 'EMBEDDED'),
261663      ('COPIA_INTEGRADA_20260909_203352_868028/INTEGRATION_RESULT.json', 61871, '6900e7af95cbcb38b24641bf1a7b8d9c3b76a42d5153b7f44c1473ab8b0765be', 'EMBEDDED'),
261664      ('COROLARIOS_CE_E_LIDER_CUBICO_086_20260910/COHOMOLOGIA_CE3_E_IMAGEM_CUBICA_ZERO_APOS_C6.md', 11035, '2a2c7d5a9d49dc00119ec33aa56f7c8197b748b65e270522199b884eea3bad38', 'EMBEDDED'),
261665      ('CORRENTES_WEYL_UMA_DERIVADA_086_20260910/CLASSIFICACAO_CORRENTES_W_NABLA_W_E_DIVERGENCIA.md', 18981, '47f179f5f0d05ec93a92fa47deccb62ae6b9d0b6742a103c250589da941b787e', 'EMBEDDED'),
261666      ('CORRENTE_NECESSARIA_E_LIMITE_GRADIENTE_084_20260910/EULER_SOZINHO_E_GRADIENTE_ESCALAR_NAO_BASTAM.md', 7696, 'b800a4aebf0fe5b096557b321f061f6479d79ba681ab64d1a53e6fc7e32c5023', 'EMBEDDED'),
261667      ('COVARIANTIZACAO_SUAVE_071_20260910_001058_826723/COROLARIO_H5_E_ANOMALIA_LOCAL.md', 10373, '6f385c5caf2f60e92cb255fdcd37733e9baecac095d12e79985913f85c9d701b', 'EMBEDDED'),
261668      ('COVARIANTIZACAO_SUAVE_071_20260910_001058_826723/COVARIANTIZACAO_E_H2_GLOBAL.md', 18389, '6656bd637babd1c68f203cc1b63aefe3376e88047ef1ceba66f31c35fca85f86', 'EMBEDDED'),
261669      ('COVARIANTIZACAO_SUAVE_071_20260910_001058_826723/PRECISAO_GRADUACAO_E_COMPOSICAO.md', 2084, '914bbb15d95d3d9f118efb8ccb672dd1eee860f754c33d48c805924332a6601a', 'EMBEDDED'),
261670      ('ClosedAntilinearStandardSubspace.lean', 8231, '8249fd0500361881852a452897ccf8eb1a9e6d82d9279939ea9c1fe462b0b0b6', 'EMBEDDED'),
261671      ('ConservativeNullResponse.lean', 7229, 'a9610ae006f82769639041cb9fd56c7df7d97aea435d17ecb4dcc01860ac164a', 'EMBEDDED'),
261672      ('ConstructedEinsteinReconstruction.lean', 2900, '6078d3e8a39400156a4b7cdfb2172ef61895fc896c557a931b9e2778c15617be', 'EMBEDDED'),
261673      ('ContinuousModularDomain.lean', 7026, 'ffe4bb965051d0b9778c917668327f6a3b81087df976c12a0b604a9d63270bbf', 'EMBEDDED'),
261674      ('ContinuousModularMultipliers.lean', 15523, 'c701643036f06ab10a66fe32c7d2c2d6badaf4cadfe545ab63a3378fe37aa6f5', 'EMBEDDED'),
261675      ('ContinuousModularReconstruction.lean', 7554, '5715459e9fd1b9776c8b6d3075d8d2bdba24da30eea6d75c3a6b0ac86791bed8', 'EMBEDDED'),
261676      ('ContinuousModularResolvent.lean', 8939, '461e98e93123b9668260f9fc913da7abbc26875261e92c7dbef77fb4ea62412f', 'EMBEDDED'),
261677      ('ContinuousModularSquare.lean', 8773, '0acf7901f7207900a0bf1c41a69b4e66a4f7e727e791b4cbf0206a969b826745', 'EMBEDDED'),
261678      ('ContinuousModularStandardSubspace.lean', 5196, 'b889d2877797999cb700fc7246e1ff0bc9139d4187f68278123223a9a7c634d7', 'EMBEDDED'),
261679      ('CovariantAreaCounterexample.lean', 15612, '7ebd9e02979150d639850cb95ddaffe04cbe0e915accb102ad6dd25e4bfc2804', 'EMBEDDED'),
261680      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/DEDUCAO_GEOMETRICA_E_LIMITES.md', 20740, 'c229e0437d23571083384e9e8e1b645cc7cf4e10f13f65b94733e924790e81a7', 'EMBEDDED'),
261681      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/DIAGNOSTICOS_20260908_162543_810408.json', 28652, '5f952c81077709463d9300c079524968c03129be177980db24749c9a18f7a5af', 'EMBEDDED'),
261682      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/INTEGRACAO056.json', 3510, '566e84ca07aa73cb2400e71a4af7cc4e21a94e43f49744f91a51a2778a06f506', 'EMBEDDED'),
261683      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/InfiniteFisherGeometry.lean', 8458, 'c0e1e4f53a3719dfb6617ac3310103e369c35f96a822c2d239d575ede2766bfe', 'EMBEDDED'),
261684      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/MANIFESTO056.json', 12682, 'a4becdf6a54a83f76b40dd5baae94a29f2389a892a0f3d903b55954fc9d35641', 'EMBEDDED'),
261685      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/PROGRESSO_001_INICIO.md', 1273, 'cadb6f6f3fd9cbeeb88b47e9e42d12b83aa91f2db5c4148d6275003ea4344df1', 'EMBEDDED'),
261686      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/PROGRESSO_002_DERIVACOES.md', 1422, 'bf0024b508b9cfb3e6771533a89aa38ef06722b2eb54dfb7a97acc7f1f5d689c', 'EMBEDDED'),
261687      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/PROGRESSO_003_COMPILACAO_ACEITA.md', 949, '2473f6352f2a2a35f088dc7b44f1fb566f4b6144cab5adc408704a0c603218d2', 'EMBEDDED'),
261688      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/RelativeCocycleGeometricObstructions.lean', 9593, '91849bc7e726d19a555626b0cc9b3ba9d695cc7d3f5e42946a2a7faaa7fe8692', 'EMBEDDED'),
261689      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/SpectralMetricGeometry.lean', 3920, '26bbcaaee5f05e6fc57d9981d0358cd763c6c7c3778d7fedcc8cd7b4e48e109e', 'EMBEDDED'),
261690      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/VERIFICACAO_20260908_163259_638089.json', 33592, '4860ca1865c26611388b28c69ed66104c064f178d2cbcf93229627e6228c00e5', 'EMBEDDED'),
261691      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/audit_geometry.py', 7424, 'c899006edcd5e3ad92cdfdd79c44bfc5584c3cd44d25b4cc8efd8b85603976b7', 'EMBEDDED'),
261692      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/build_geometry.py', 5843, '3f2e5eddaf7c2a13ad1ade425c8e7fcec589858a47d10920bc17f436ba5dad13', 'EMBEDDED'),
261693      ('DEDUCAO_GEOMETRICA_20260908_160953_473097/verify_geometry_delivery.py', 4885, 'a1aa40de4e9a088d489f4e586b03332837463d2ff34ed84175e8e7864a2c9e9b', 'EMBEDDED'),
261694      ('DEGENERESCENCIA_VARIACIONAL_FISHER_20260909_205440_2995947/NOTA_DEGENERESCENCIA_E_RECIPROCO.md', 16589, '1ff8a7a933d8642bec7c0c135128104ba322c50297c8dd7bed46be50685f3eaa', 'EMBEDDED'),
261695      ('DELTA_V337_LIDO_20260909_141248_520198/PARECER_DELTA_V337.md', 3660, 'f659032b0d8483d9e71100a5d59c4331211d0fb80695e5eee8b16c6008bef2e8', 'EMBEDDED'),
261696      ('DERIVACAO047_ALGEBRA.md', 3015, '60dc5683a9e2203f831a97a80d5869b6b464adff222224fd1304361de8865610', 'EMBEDDED'),
261697      ('DERIVACAO047_BLOCOS.md', 1924, '1236406ab337dc23e06fce7201b6b6d047224fec6ea3ebbb122f63ea4a534dff', 'EMBEDDED'),
261698      ('DERIVACAO047_CONTINUIDADE.md', 1447, '788eb32a06a87df83975e7d01f73e01bc93a32668575cc8996a4ec6262b43284', 'EMBEDDED'),
261699      ('DERIVACAO047_CP.md', 2332, '7463842ca0fa8d17df82d521ef6b7e07323ed3aca9b844b658d6e21b41ed1c09', 'EMBEDDED'),
261700      ('DERIVACAO047_INFRA.md', 5908, 'd53cb32bc34cda1940db92b0a91e4884865e619c8329948cf9f96a6a30b6f931', 'EMBEDDED'),
261701      ('DERIVACAO047_LIMITE_MONOTONO.md', 2070, 'd35ac7026c56362268879d31a98f94ac80143d47e269be77d47c77e7107c2ad0', 'EMBEDDED'),
261702      ('DERIVACAO047_NORMALIDADE.md', 1949, '57bbb8bf126b0117961aead409d266f495cb8f057fe5c87ac4c50e8028bbd017', 'EMBEDDED'),
261703      ('DERIVACAO047_POSITIVIDADE.md', 1733, 'b27ea6c30007a1b8e7b14a44e71216be15874de8bfd7c67b8bebdc48940b2905', 'EMBEDDED'),
261704      ('DERIVACAO047_REPRESENTACAO.md', 2410, 'b4e31a2352d343a2a12b41b8a600630b0442a2c27750d6b48103ec9720b8d3cb', 'EMBEDDED'),
261705      ('DERIVACAO048_INFRA.md', 2916, '59bfa04732a105d4d6a3739e30b55036b4c8fb303fbe543bc5714238237e184e', 'EMBEDDED'),
261706      ('DERIVACAO048_LOCALIZACAO.md', 4105, 'dca3dd80abeadafc438ba1e4abcb4d1d1c7743f38c04d53b3fa154aa1895ec40', 'EMBEDDED'),
261707      ('DERIVACAO048_TRANSPORTE.md', 3341, '74b8999da65749cce597f9bc5295d93801bdada5c2b78bb7ebd7f1c60ea2aab8', 'EMBEDDED'),
261708      ('DERIVACAO049_DOMINIO.md', 2594, '354284bc89554a80269343b3d437e3d74fb5a19f8addec5b220a45322e48834f', 'EMBEDDED'),
261709      ('DERIVACAO049_GRAFO_LIMITADO.md', 3107, '4f9ef5eb88ae2418badcb34f644e63e63163b75b8ad03f5c5b5e45a43e34e037', 'EMBEDDED'),
261710      ('DERIVACAO049_INFRA.md', 1761, '62f24a3e603847b52dc1c104f1f83ac22b91fff6adf1254f6424ee10f85fa4c9', 'EMBEDDED'),
261711      ('DERIVACAO049_INSTANCIA_CONTINUA.md', 1113, 'f8f2468117f451458dff69c1399cca46bed8f7b3c8b8cc3adfb1c7ad28b9a94a', 'EMBEDDED'),
261712      ('DERIVACAO049_MULTIPLICADORES.md', 2779, '89db386cc2d6ac185696dff8e4f94d9feeccb99325fbaf8509e9d12e2ca35991', 'EMBEDDED'),
261713      ('DERIVACAO049_SUBESPACO_PADRAO.md', 1027, '830923ec753ba2ec9ba61e5694570750797ace89727f66a5e65a7c8a5a3ec9cc', 'EMBEDDED'),
261714      ('DERIVACAO049_TOMITA_GRAFO.md', 938, 'c110df37aad9e1417658f2195ba927d9e54112b1e74deb249565aaa7b25435e1', 'EMBEDDED'),
````
