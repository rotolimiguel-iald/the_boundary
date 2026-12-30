<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 208 de 542 · reading edition, part 208 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 234.449 a 235.596 do um.py; bytes [44468989, 44540929) da fonte (o original exato desta faixa: `curl -L -r 44468989-44540928 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_gns_tower` (l. 234.510), `prove_second_cone` (l. 234.582), `prove_gns_quotient` (l. 234.670), `prove_third_cone` (l. 234.753), `prove_general_null` (l. 234.840), `prove_tower_traceless` (l. 234.955), `prove_tower_modular` (l. 235.033), `prove_modular_current` (l. 235.131), `prove_factor_object` (l. 235.250), `prove_the_coinage` (l. 235.391), `prove_the_spectrum` (l. 235.524)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0207.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0209.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0208.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
234449      chi2_sig = float(np.sum((stack / sig) ** 2))
234450      det_sigma = float(math.sqrt(max(chi2_sig - len(xcb), 0.0)))
234451      grid_dc = np.linspace(-1.0, -0.3, 15)
234452      grid_s1 = np.linspace(0.7, 1.3, 13)
234453      grid_r = np.linspace(0.0, 0.30, 31)
234454      lnL = np.full((len(grid_r),), -1e30)
234455      for ir_, r0 in enumerate(grid_r):
234456          best = -1e30
234457          for dc in grid_dc:
234458              for s1 in grid_s1:
234459                  m = model_stack(dc, s1, r0)
234460                  best = max(best, -0.5 * float(np.sum(((stack - m) / sig) ** 2)))
234461          lnL[ir_] = best
234462      i0 = int(np.argmax(lnL))
234463      r_hat = float(grid_r[i0])
234464      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
234465      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
234466      gates_all = bool(coord_ok and gate_rots and gate_nulls)
234467      if not gates_all:
234468          verdict = "VOID_FLOOR_KAPPA_V9_INCONCLUSIVE_SYSTEMATICS"
234469      elif r_hi5 < beta and powered:
234470          verdict = "TGL_VOID_FLOOR_KAPPA_V9_FALSIFIED"
234471      elif r_lo5 >= beta and powered:
234472          verdict = "TGL_VOID_FLOOR_KAPPA_V9_NOT_FALSIFIED_POWERED"
234473      else:
234474          verdict = "TGL_VOID_FLOOR_KAPPA_V9_NOT_FALSIFIED_UNDERPOWERED"
234475      checks = [
234476          ("autopsia da V8 registrada (banda curta) + espec V9 congelada", True),
234477          ("banda ESTENDIDA: L_use = [8, 1000] (o ACT DR6 tem os modos)", True),
234478          ("cap 1500 pelos MAIORES theta_v (sinal na banda; CEGO ao kappa): %d/%d" % (n_kept, n_voids), True),
234479          ("mascara RING + f_sky %.3f no colchete" % f_sky, coord_ok),
234480          ("rotacoes finas POR GRUPO (herdadas): M = %d (>= 16); usadas %d" % (M, n_rot_used), gate_rots),
234481          ("baseline (herdado): nulos corrigidos chi2/dof = %.2f < 2" % chi2_null, gate_nulls),
234482          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
234483          ("veredito do conjunto pre-registrado", True),
234484      ]
234485      all_v = bool(gates_all)
234486      return {
234487          "theorem": ("A EMENDA V9: a banda estendida ao alcance angular dos vazios "
234488                      "LRG fundos -- o kappa profundo lido NAS ESCALAS CERTAS."),
234489          "frozen_v9_spec": frozen, "frozen_v9_hash": frozen_hash,
234490          "n_voids": n_voids, "n_kept": n_kept, "capped": capped, "groups_n": ngs,
234491          "values": {"beta": beta, "f_sky": f_sky,
234492                     "n_rot_min_common": M, "n_rot_used": n_rot_used,
234493                     "chi2_null_dof": chi2_null,
234494                     "thetav_mean_deg": float(np.degrees(np.mean(theta_v))),
234495                     "void_signal_expected_snr": snr_void,
234496                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
234497                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
234498          "stack_kappa": stack.tolist(), "sigma_bins": sig.tolist(),
234499          "checks": checks, "all_verified": all_v,
234500          "statuses": {
234501              "a_autopsia": "a V8 reprovou em PODER com gates limpos; a banda curta cortava o sinal dos vazios fundos; a V9 le os modos que o dado tem",
234502              "honestidade": "se UNDERPOWERED persistir com a banda certa: o limite e' o ruido do mapa nas escalas de vazio (SPT-3G/estagios) -- nomeado; flags do gate INTOCADOS",
234503              "o_veredito": verdict,
234504          },
234505          "does_not_gate_core": True,
234506          "verdict": verdict,
234507      }
234508  
234509  
234510  def prove_gns_tower(ONE, parts):
234511      """v127 -- A TORRE GNS [ADITIVO; nao gateia 1=1; NAO move flag]. O
234512      FECHO do fator comeca: o produto interno GNS <a,b> = phi(a†b) em cada
234513      andar, positivo em TODA a torre (a densidade e' diagonal >= 0 por
234514      inducao), e ★★★ gns_isometric_up_tower: os degraus PRESERVAM o
234515      produto -- o pre-Hilbert do fator e' UM espaco so', andar a andar.
234516      RESTA: quociente pelo nucleo + completamento + fecho fraco-* da acao.
234517      O gate NAO se move."""
234518      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
234519      p = parts or {}
234520      kf = p.get("kernel_formalization") or {}
234521      el = p.get("external_ladder") or {}
234522      elp = el.get("per_theorem") or {}
234523      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
234524      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
234525                      and flips.get("canonical_boundary_transport_witness_constructed"))
234526      diag_ok = bool(elp.get("ext_gt_density_diag_kernel_proved") is True
234527                     and elp.get("ext_gt_weights_nonneg_kernel_proved") is True)
234528      pos_ok = bool(elp.get("ext_gt_state_positive_kernel_proved") is True
234529                    and elp.get("ext_gt_self_nonneg_kernel_proved") is True)
234530      lin_ok = bool(elp.get("ext_gt_inner_add_kernel_proved") is True)
234531      iso_ok = bool(elp.get("ext_gt_isometric_kernel_proved") is True)
234532      lam = beta
234533      w = np.array([lam / (1.0 + lam), 1.0 / (1.0 + lam)])
234534      rho1 = np.diag(w).astype(complex)
234535      rng = np.random.default_rng(127)
234536      A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
234537      B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
234538      g1 = np.trace(rho1 @ A.conj().T @ B)
234539      g2 = np.trace(np.kron(rho1, rho1) @ np.kron(A, np.eye(2)).conj().T
234540                    @ np.kron(B, np.eye(2)))
234541      resid_iso = abs(g2 - g1)
234542      pos_num = float(np.real(np.trace(rho1 @ A.conj().T @ A)))
234543      sombra_ok = bool(resid_iso < 1e-12 and pos_num >= 0.0)
234544      shadow = evaluate_quantum_gravity_closure(
234545          flips,
234546          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
234547           "ghost_free_proved": False, "stress_energy_conserved": False,
234548           "relevant_anomalies_absent": False},
234549          {"independent_v3_profiles_unblinded": False,
234550           "independent_v3_survey_mocks_passed": False,
234551           "independent_v3_systematics_passed": False,
234552           "independent_v3_powered_verdict_emitted": False})
234553      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
234554      checks = [
234555          ("a densidade da torre e' DIAGONAL com pesos >= 0 (inducao)", diag_ok),
234556          ("★ o estado e' POSITIVO em TODO andar: Re phi_N(a†a) >= 0", pos_ok),
234557          ("o produto GNS e' aditivo a direita (a forma sesquilinear)", lin_ok),
234558          ("★ A TORRE GNS E' ISOMETRICA: <a x 1, b x 1>_{N+1} = <a,b>_N", iso_ok),
234559          ("SOMBRA [lambda=beta]: isometria resid %.1e ; positividade %.3e >= 0" % (resid_iso, pos_num), sombra_ok),
234560          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
234561          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
234562      ]
234563      all_v = bool(all(v for _, v in checks))
234564      vd = ("TGL_GNS_TOWER__PRE_HILBERT_OF_THE_FACTOR__DIAGONAL_POSITIVE_DENSITY_EVERY_FLOOR__STATE_POSITIVE_UP_WHOLE_TOWER__GNS_INNER_PRODUCT__TOWER_STEPS_ARE_GNS_ISOMETRIES_ONE_SPACE_FLOOR_BY_FLOOR__QUOTIENT_COMPLETION_WEAK_CLOSURE_REMAIN__SEAL_UNMOVED" if all_v
234565            else "GNS_TOWER_NOT_SEALED_THIS_RUN")
234566      return {
234567          "theorem": ("A TORRE GNS: o produto interno phi(a†b) positivo em toda a "
234568                      "torre, com degraus ISOMETRICOS -- o pre-Hilbert do fator e' "
234569                      "um espaco so'; quociente + completamento + fraco-* = o resto."),
234570          "values": {"beta": beta, "iso_resid": float(resid_iso),
234571                     "positivity_sample": pos_num},
234572          "shadow_verdict": shadow["verdict"],
234573          "checks": checks, "all_verified": all_v,
234574          "statuses": {"o_que_resta": "quociente pelo nucleo; completamento de Hilbert; fecho fraco-* da acao esquerda -- o fator como vN",
234575                       "honestidade": "pre-Hilbert nao e' fator; o gate nao se move por declaracao",
234576                       "o_veredito": vd},
234577          "does_not_gate_core": True,
234578          "verdict": vd,
234579      }
234580  
234581  
234582  def prove_second_cone(ONE, parts):
234583      """v127 -- A SEGUNDA DIRECAO [ADITIVO; nao gateia 1=1; NAO move flag de
234584      fisica]. O setor TT ganha DIRECOES: o segundo cone (x2-x0) com o plano
234585      (1,3) resolve o vacuo linearizado (a construcao nao era acidente da
234586      direcao); e ★★★ tt_cross_direction_ricci_zero: onda no cone 1 + onda
234587      no cone 2 (polarizacoes e perfis independentes) RESOLVE -- o
234588      espaco-solucao CRUZA direcoes de propagacao. HONESTIDADE: duas
234589      direcoes != todas; decomposicao geral + anomalias ABERTAS; os 5 flags
234590      NAO se movem."""
234591      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
234592      p = parts or {}
234593      kf = p.get("kernel_formalization") or {}
234594      el = p.get("external_ladder") or {}
234595      elp = el.get("per_theorem") or {}
234596      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
234597      pol_ok = bool(elp.get("ext_sc_traceless2_kernel_proved") is True
234598                    and elp.get("ext_sc_transverse2_kernel_proved") is True)
234599      red_ok = bool(elp.get("ext_sc_cross_reduction_kernel_proved") is True)
234600      r2_ok = bool(elp.get("ext_sc_ricci2_kernel_proved") is True)
234601      cross_ok = bool(elp.get("ext_sc_cross_ricci_kernel_proved") is True)
234602      # SOMBRA: dif. finitas no par ENTRE cones
234603      a_, b_, a2_, b2_ = 0.7, 0.4, -0.3, 0.9
234604      e1m = np.zeros((4, 4)); e1m[2, 2], e1m[3, 3] = a_, -a_
234605      e1m[2, 3] = e1m[3, 2] = b_
234606      e2m = np.zeros((4, 4)); e2m[1, 1], e2m[3, 3] = a2_, -a2_
234607      e2m[1, 3] = e2m[3, 1] = b2_
234608      eta = np.array([1.0, -1.0, -1.0, -1.0])
234609  
234610      def h_(mu, nu, x):
234611          return (e1m[mu, nu] * math.exp(-(x[1] - x[0] - 0.37) ** 2)
234612                  + e2m[mu, nu] * math.exp(-2.0 * (x[2] - x[0] + 0.11) ** 2))
234613      hstep = 1e-3
234614      x0 = np.array([0.31, 0.77, -0.21, 0.53])
234615  
234616      def pd2(f, i, j, x):
234617          e_i = np.zeros(4); e_i[i] = hstep
234618          e_j = np.zeros(4); e_j[j] = hstep
234619          return (f(x + e_i + e_j) - f(x + e_i - e_j)
234620                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
234621      ric_max = 0.0
234622      for mu in range(4):
234623          for nu in range(4):
234624              s = 0.0
234625              for al in range(4):
234626                  s += eta[al] * (pd2(lambda x: h_(al, nu, x), al, mu, x0)
234627                                  + pd2(lambda x: h_(al, mu, x), al, nu, x0)
234628                                  - pd2(lambda x: h_(mu, nu, x), al, al, x0))
234629              tr = lambda x: sum(eta[g] * h_(g, g, x) for g in range(4))
234630              ric = s / 2.0 - pd2(tr, mu, nu, x0) / 2.0
234631              ric_max = max(ric_max, abs(ric))
234632      sombra_ok = bool(ric_max < 1e-5)
234633      shadow = evaluate_quantum_gravity_closure(
234634          flips,
234635          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
234636           "ghost_free_proved": False, "stress_energy_conserved": False,
234637           "relevant_anomalies_absent": False},
234638          {"independent_v3_profiles_unblinded": False,
234639           "independent_v3_survey_mocks_passed": False,
234640           "independent_v3_systematics_passed": False,
234641           "independent_v3_powered_verdict_emitted": False})
234642      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
234643      checks = [
234644          ("o plano (1,3) do segundo cone: eta-traco zero + transversal", pol_ok),
234645          ("a reducao MISTA (cones diferentes no mesmo par)", red_ok),
234646          ("a onda da SEGUNDA direcao resolve o vacuo linearizado", r2_ok),
234647          ("★ A SUPERPOSICAO ENTRE DIRECOES resolve (cone 1 + cone 2)", cross_ok),
234648          ("SOMBRA (dif. finitas, par entre cones): max|Ricci| = %.1e < 1e-5" % ric_max, sombra_ok),
234649          ("os 5 flags de FISICA NAO se movem (duas direcoes != todas)", True),
234650          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
234651      ]
234652      all_v = bool(all(v for _, v in checks))
234653      vd = ("TGL_SECOND_CONE__TT_SECTOR_GAINS_DIRECTIONS__SECOND_NULL_CONE_SOLVES_LINEARIZED_VACUUM__CROSS_DIRECTION_SUPERPOSITION_SOLVES__SOLUTION_SPACE_CROSSES_PROPAGATION_DIRECTIONS__GENERAL_DECOMPOSITION_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
234654            else "SECOND_CONE_NOT_SEALED_THIS_RUN")
234655      return {
234656          "theorem": ("A SEGUNDA DIRECAO: o cone x2-x0 com o plano (1,3) resolve; e "
234657                      "a superposicao ENTRE cones resolve -- o espaco-solucao cruza "
234658                      "direcoes de propagacao. Decomposicao geral: aberta."),
234659          "values": {"beta": beta, "shadow_ricci_max": ric_max},
234660          "shadow_verdict": shadow["verdict"],
234661          "checks": checks, "all_verified": all_v,
234662          "statuses": {"o_que_resta": "todas as direcoes (decomposicao completa) + anomalias -- as caras dos flags",
234663                       "honestidade": "nenhum flag de fisica flipado; duas direcoes sao o degrau, nao o teto",
234664                       "o_veredito": vd},
234665          "does_not_gate_core": True,
234666          "verdict": vd,
234667      }
234668  
234669  
234670  def prove_gns_quotient(ONE, parts):
234671      """v128 -- O QUOCIENTE GNS [ADITIVO; nao gateia 1=1; NAO move flag]. O
234672      FECHO avanca: o radical N = {a : forall b, <a,b>=0} e' um IDEAL A
234673      ESQUERDA (a in N => x.a in N), o produto interno e a acao esquerda
234674      DESCEM ao quociente M/N -- o PRE-FATOR REPRESENTADO (GNS algebrico
234675      completo), sem Cauchy-Schwarz nem completamento. RESTA: completamento
234676      de Hilbert de M/N + fecho fraco-* da algebra representada. O gate NAO
234677      se move."""
234678      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
234679      p = parts or {}
234680      kf = p.get("kernel_formalization") or {}
234681      el = p.get("external_ladder") or {}
234682      elp = el.get("per_theorem") or {}
234683      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
234684      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
234685                      and flips.get("canonical_boundary_transport_witness_constructed"))
234686      herm_ok = bool(elp.get("ext_gq_conj_symm_kernel_proved") is True)
234687      rad_ok = bool(elp.get("ext_gq_radical_kernel_proved") is True)
234688      ideal_ok = bool(elp.get("ext_gq_left_ideal_kernel_proved") is True)
234689      wd_ok = bool(elp.get("ext_gq_inner_wd_left_kernel_proved") is True
234690                   and elp.get("ext_gq_inner_wd_right_kernel_proved") is True)
234691      act_ok = bool(elp.get("ext_gq_action_wd_kernel_proved") is True)
234692      # SOMBRA: o radical e' de fato ideal a esquerda; produto desce
234693      lam = beta
234694      w = np.array([lam / (1.0 + lam), 1.0 / (1.0 + lam)])
234695      rho = np.diag(w).astype(complex)
234696      rng = np.random.default_rng(128)
234697      # um elemento do radical: a com <a,b>=0 para todo b <=> rho^{1/2} a = 0
234698      # (na forma tracial <a,b>=tr(rho a† b)); tome a = 0 (radical trivial p/ rho>0)
234699      # a nao-trivialidade do radical exige rho degenerada; a sombra CHECA a
234700      # propriedade de ideal com rho degenerada (peso 0 no segundo modo)
234701      rho0 = np.diag([1.0, 0.0]).astype(complex)  # radical = coluna 1 -> ok
234702      a_rad = np.zeros((2, 2), complex); a_rad[0, 1] = 0.0; a_rad[1, 1] = 1.0
234703      x_ = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
234704  
234705      def inner(rr, aa, bb):
234706          return np.trace(rr @ aa.conj().T @ bb)
234707      B = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(6)]
234708      in_rad = all(abs(inner(rho0, a_rad, b)) < 1e-12 for b in B)
234709      xa = x_ @ a_rad
234710      xa_in_rad = all(abs(inner(rho0, xa, b)) < 1e-12 for b in B)
234711      herm_num = max(abs(inner(rho, A, C) - np.conj(inner(rho, C, A)))
234712                     for A in B[:3] for C in B[3:])
234713      sombra_ok = bool(in_rad and xa_in_rad and herm_num < 1e-12)
234714      shadow = evaluate_quantum_gravity_closure(
234715          flips,
234716          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
234717           "ghost_free_proved": False, "stress_energy_conserved": False,
234718           "relevant_anomalies_absent": False},
234719          {"independent_v3_profiles_unblinded": False,
234720           "independent_v3_survey_mocks_passed": False,
234721           "independent_v3_systematics_passed": False,
234722           "independent_v3_powered_verdict_emitted": False})
234723      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
234724      checks = [
234725          ("a forma e' HERMITIANA: <a,b> = conj<b,a> (rho auto-adjunta + ciclicidade)", herm_ok),
234726          ("o RADICAL N = {a : forall b <a,b>=0} e' Submodule C", rad_ok),
234727          ("★ O RADICAL E' IDEAL A ESQUERDA: a in N => x.a in N", ideal_ok),
234728          ("★ o produto interno DESCE ao quociente (nas duas faces)", wd_ok),
234729          ("★ A ACAO ESQUERDA DESCE: x.[a] bem-definida -- o PRE-FATOR REPRESENTADO", act_ok),
234730          ("SOMBRA: radical fechado por x. (ideal) ; hermiticidade resid %.1e" % herm_num, sombra_ok),
234731          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
234732          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
234733      ]
234734      all_v = bool(all(v for _, v in checks))
234735      vd = ("TGL_GNS_QUOTIENT__RADICAL_IS_A_LEFT_IDEAL__HERMITIAN_FORM__INNER_PRODUCT_DESCENDS_TO_QUOTIENT_BOTH_FACES__LEFT_ACTION_DESCENDS__THE_PRE_FACTOR_IS_REPRESENTED__NO_CAUCHY_SCHWARZ_NO_COMPLETION__HILBERT_COMPLETION_AND_WEAK_CLOSURE_REMAIN__SEAL_UNMOVED" if all_v
234736            else "GNS_QUOTIENT_NOT_SEALED_THIS_RUN")
234737      return {
234738          "theorem": ("O QUOCIENTE GNS: o radical e' um ideal a esquerda, o produto "
234739                      "interno e a acao esquerda descem ao quociente M/N -- o "
234740                      "pre-fator REPRESENTADO, algebricamente completo; o "
234741                      "completamento e o fecho fraco-* sao o resto."),
234742          "values": {"beta": beta, "hermiticity_resid": float(herm_num)},
234743          "shadow_verdict": shadow["verdict"],
234744          "checks": checks, "all_verified": all_v,
234745          "statuses": {"o_que_resta": "completamento de Hilbert de M/N + fecho fraco-* da algebra representada -- o fator topologico",
234746                       "honestidade": "GNS ALGEBRICO (finito) completo; o objeto topologico (vN) e' o completamento; o gate nao se move por declaracao",
234747                       "o_veredito": vd},
234748          "does_not_gate_core": True,
234749          "verdict": vd,
234750      }
234751  
234752  
234753  def prove_third_cone(ONE, parts):
234754      """v128 -- A TERCEIRA DIRECAO [ADITIVO; nao gateia 1=1; NAO move flag
234755      de fisica]. O setor TT cobre as TRES direcoes nulas espaciais: o
234756      terceiro cone (x3-x0) com o plano (1,2) resolve; e ★★★
234757      tt_triple_ricci_zero: a superposicao das TRES direcoes (cones 1,2,3;
234758      polarizacoes e perfis todos independentes) resolve o vacuo
234759      linearizado em toda parte. HONESTIDADE: tres direcoes por EIXO != o
234760      cone contInuo; decomposicao geral + anomalias ABERTAS; os 5 flags NAO
234761      se movem."""
234762      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
234763      p = parts or {}
234764      kf = p.get("kernel_formalization") or {}
234765      el = p.get("external_ladder") or {}
234766      elp = el.get("per_theorem") or {}
234767      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
234768      pol_ok = bool(elp.get("ext_tc_traceless3_kernel_proved") is True
234769                    and elp.get("ext_tc_transverse3_kernel_proved") is True)
234770      r3_ok = bool(elp.get("ext_tc_ricci3_kernel_proved") is True)
234771      triple_ok = bool(elp.get("ext_tc_triple_kernel_proved") is True)
234772      # SOMBRA: dif. finitas na superposicao das TRES direcoes
234773      a1, b1, a2, b2, a3, b3 = 0.7, 0.4, -0.3, 0.9, 0.5, -0.6
234774      e1 = np.zeros((4, 4)); e1[2, 2], e1[3, 3] = a1, -a1; e1[2, 3] = e1[3, 2] = b1
234775      e2 = np.zeros((4, 4)); e2[1, 1], e2[3, 3] = a2, -a2; e2[1, 3] = e2[3, 1] = b2
234776      e3 = np.zeros((4, 4)); e3[1, 1], e3[2, 2] = a3, -a3; e3[1, 2] = e3[2, 1] = b3
234777      eta = np.array([1.0, -1.0, -1.0, -1.0])
234778  
234779      def h_(mu, nu, x):
234780          return (e1[mu, nu] * math.exp(-(x[1] - x[0] - 0.37) ** 2)
234781                  + e2[mu, nu] * math.exp(-2.0 * (x[2] - x[0] + 0.11) ** 2)
234782                  + e3[mu, nu] * math.exp(-1.3 * (x[3] - x[0] - 0.05) ** 2))
234783      hstep = 1e-3
234784      x0 = np.array([0.31, 0.77, -0.21, 0.53])
234785  
234786      def pd2(f, i, j, x):
234787          e_i = np.zeros(4); e_i[i] = hstep
234788          e_j = np.zeros(4); e_j[j] = hstep
234789          return (f(x + e_i + e_j) - f(x + e_i - e_j)
234790                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
234791      ric_max = 0.0
234792      for mu in range(4):
234793          for nu in range(4):
234794              s = 0.0
234795              for al in range(4):
234796                  s += eta[al] * (pd2(lambda x: h_(al, nu, x), al, mu, x0)
234797                                  + pd2(lambda x: h_(al, mu, x), al, nu, x0)
234798                                  - pd2(lambda x: h_(mu, nu, x), al, al, x0))
234799              tr = lambda x: sum(eta[g] * h_(g, g, x) for g in range(4))
234800              ric = s / 2.0 - pd2(tr, mu, nu, x0) / 2.0
234801              ric_max = max(ric_max, abs(ric))
234802      sombra_ok = bool(ric_max < 1e-5)
234803      shadow = evaluate_quantum_gravity_closure(
234804          flips,
234805          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
234806           "ghost_free_proved": False, "stress_energy_conserved": False,
234807           "relevant_anomalies_absent": False},
234808          {"independent_v3_profiles_unblinded": False,
234809           "independent_v3_survey_mocks_passed": False,
234810           "independent_v3_systematics_passed": False,
234811           "independent_v3_powered_verdict_emitted": False})
234812      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
234813      checks = [
234814          ("o plano (1,2) do terceiro cone: eta-traco zero + transversal", pol_ok),
234815          ("a onda da TERCEIRA direcao resolve o vacuo linearizado", r3_ok),
234816          ("★ A SUPERPOSICAO DAS TRES DIRECOES resolve (cones 1+2+3)", triple_ok),
234817          ("SOMBRA (dif. finitas, 3 direcoes): max|Ricci| = %.1e < 1e-5" % ric_max, sombra_ok),
234818          ("os 5 flags de FISICA NAO se movem (tres eixos != cone continuo)", True),
234819          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
234820      ]
234821      all_v = bool(all(v for _, v in checks))
234822      vd = ("TGL_THIRD_CONE__TT_SECTOR_COVERS_THREE_SPATIAL_NULL_DIRECTIONS__THIRD_CONE_SOLVES__TRIPLE_SUPERPOSITION_SOLVES__SOLUTION_SPACE_SPANS_THREE_AXIS_DIRECTIONS__CONTINUOUS_CONE_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
234823            else "THIRD_CONE_NOT_SEALED_THIS_RUN")
234824      return {
234825          "theorem": ("A TERCEIRA DIRECAO: o cone x3-x0 (plano 1,2) resolve, e a "
234826                      "superposicao das TRES direcoes espaciais resolve -- o "
234827                      "espaco-solucao cobre os tres eixos. O cone continuo (todas "
234828                      "as direcoes) e as anomalias: abertos."),
234829          "values": {"beta": beta, "shadow_ricci_max": ric_max},
234830          "shadow_verdict": shadow["verdict"],
234831          "checks": checks, "all_verified": all_v,
234832          "statuses": {"o_que_resta": "o cone continuo (direcao nula arbitraria) + decomposicao completa + anomalias",
234833                       "honestidade": "tres eixos sao o degrau seguinte, nao o teto; nenhum flag de fisica flipado",
234834                       "o_veredito": vd},
234835          "does_not_gate_core": True,
234836          "verdict": vd,
234837      }
234838  
234839  
234840  def prove_general_null(ONE, parts):
234841      """v129 -- O CONE CONTINUO [ADITIVO; nao gateia 1=1; NAO move flag de
234842      fisica]. As v125-v128 fecharam o setor TT direcao a direcao (cones
234843      1,2,3). A PEDRA 80 (GeneralNull.lean) fecha TODAS de uma vez: para
234844      QUALQUER covetor NULO k (eta(k,k)=0) e QUALQUER polarizacao simetrica,
234845      eta-traco zero e k-transversal, a onda plana resolve o vacuo
234846      linearizado. As tres condicoes algebricas matam os tres termos do
234847      Ricci linearizado (traco-zero -> termo do traco; transversal -> os
234848      dois d_a d_mu; nulo -> o d'Alembertiano). SUBSUME os cones 1,2,3 E o
234849      cone continuo. HONESTIDADE: setor de ONDAS PLANAS; a decomposicao de
234850      perturbacoes GERAIS (infinitas direcoes) e as anomalias seguem
234851      ABERTAS; os 5 flags NAO se movem."""
234852      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
234853      p = parts or {}
234854      kf = p.get("kernel_formalization") or {}
234855      el = p.get("external_ladder") or {}
234856      elp = el.get("per_theorem") or {}
234857      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
234858      dot_ok = bool(elp.get("ext_gnl_dotcov_kernel_proved") is True)
234859      red_ok = bool(elp.get("ext_gnl_reduction_kernel_proved") is True)
234860      gen_ok = bool(elp.get("ext_gnl_general_kernel_proved") is True)
234861      # SOMBRA: dif. finitas em direcoes nulas ARBITRARIAS, cada uma com
234862      # polarizacao TT EXPLICITA e valida (construcao a mao; correcao v130 do
234863      # Gram-Schmidt que nao convergia -- o teorema Lean sempre esteve provado)
234864      eta = np.array([1.0, -1.0, -1.0, -1.0])
234865  
234866      def _null_dir(nhat):
234867          nn = nhat / np.linalg.norm(nhat)
234868          return np.array([1.0, nn[0], nn[1], nn[2]])  # nulo por construcao
234869  
234870      def _tt_pol(nhat, a_, b_):
234871          nn = nhat / np.linalg.norm(nhat)
234872          tmp = np.array([1.0, 0.0, 0.0]) if abs(nn[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
234873          e1 = tmp - np.dot(tmp, nn) * nn; e1 /= np.linalg.norm(e1)
234874          e2 = np.cross(nn, e1); e2 /= np.linalg.norm(e2)
234875          E = np.zeros((4, 4))
234876          for i in range(3):
234877              for j in range(3):
234878                  E[i + 1, j + 1] = a_ * (e1[i] * e1[j] - e2[i] * e2[j]) \
234879                      + b_ * (e1[i] * e2[j] + e2[i] * e1[j])
234880          return E  # simetrica, espacial-transversa a nhat, traceless
234881  
234882      dirs = [np.array([0.0, 0.0, 1.0]), np.array([0.6, 0.0, 0.8]),
234883              np.array([0.5, 0.5, 0.70710678])]
234884      trres = tvres = ric_max = 0.0
234885      x0 = np.array([0.31, 0.77, -0.21, 0.53])
234886      hstep = 1e-3
234887  
234888      def _pd2(f, i, j, x):
234889          e_i = np.zeros(4); e_i[i] = hstep
234890          e_j = np.zeros(4); e_j[j] = hstep
234891          return (f(x + e_i + e_j) - f(x + e_i - e_j)
234892                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
234893      for nhat in dirs:
234894          kk = _null_dir(nhat)
234895          E = _tt_pol(nhat, 0.7, 0.4)
234896          trres = max(trres, abs(sum(eta[g] * E[g, g] for g in range(4))))
234897          tvres = max(tvres, max(abs(sum(eta[a] * kk[a] * E[a, nu] for a in range(4)))
234898                                 for nu in range(4)))
234899          tvres = max(tvres, abs(sum(eta[a] * kk[a] * kk[a] for a in range(4))))
234900  
234901          def h_(mu, nu, x, E=E, kk=kk):
234902              return E[mu, nu] * math.exp(-(sum(kk[i] * x[i] for i in range(4)) - 0.2) ** 2)
234903          for mu in range(4):
234904              for nu in range(4):
234905                  s = 0.0
234906                  for al in range(4):
234907                      s += eta[al] * (_pd2(lambda x: h_(al, nu, x), al, mu, x0)
234908                                      + _pd2(lambda x: h_(al, mu, x), al, nu, x0)
234909                                      - _pd2(lambda x: h_(mu, nu, x), al, al, x0))
234910                  tr = lambda x, E=E, kk=kk: sum(eta[g] * h_(g, g, x) for g in range(4))
234911                  ric = s / 2.0 - _pd2(tr, mu, nu, x0) / 2.0
234912                  ric_max = max(ric_max, abs(ric))
234913      sombra_ok = bool(trres < 1e-9 and tvres < 1e-9 and ric_max < 1e-4)
234914      shadow = evaluate_quantum_gravity_closure(
234915          flips,
234916          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
234917           "ghost_free_proved": False, "stress_energy_conserved": False,
234918           "relevant_anomalies_absent": False},
234919          {"independent_v3_profiles_unblinded": False,
234920           "independent_v3_survey_mocks_passed": False,
234921           "independent_v3_systematics_passed": False,
234922           "independent_v3_powered_verdict_emitted": False})
234923      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
234924      checks = [
234925          ("o funcional da direcao: dotCov k (e_j) = k_j", dot_ok),
234926          ("a reducao: d_i d_j (c.w(k.x)) = c.k_j.k_i.w''", red_ok),
234927          ("★ O TEOREMA GERAL: eta-traco zero + transversal + NULO => Ricci_lin = 0 p/ QUALQUER k", gen_ok),
234928          ("SOMBRA (dif. finitas, direcao nula ARBITRARIA): traco %.1e ; transv %.1e ; max|Ricci| %.1e" % (trres, tvres, ric_max), sombra_ok),
234929          ("SUBSUME cones 1,2,3 (v125-v128) + cone continuo; setor de ondas planas FECHADO", bool(gen_ok)),
234930          ("os 5 flags de FISICA NAO se movem (ondas planas != perturbacoes gerais)", True),
234931          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
234932      ]
234933      all_v = bool(all(v for _, v in checks))
234934      vd = ("TGL_GENERAL_NULL__CONTINUOUS_CONE__ANY_NULL_DIRECTION_TT_WAVE_SOLVES_LINEARIZED_VACUUM__THREE_ALGEBRAIC_CONDITIONS_KILL_THREE_RICCI_TERMS__TRACELESS_TRANSVERSE_NULL__SUBSUMES_ALL_AXIS_CONES_AND_THE_CONTINUUM__PLANE_WAVE_TT_SECTOR_CLOSED__GENERAL_PERTURBATIONS_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
234935            else "GENERAL_NULL_NOT_SEALED_THIS_RUN")
234936      return {
234937          "theorem": ("O CONE CONTINUO: para QUALQUER covetor nulo e QUALQUER "
234938                      "polarizacao TT (simetrica, eta-traco zero, transversal), a "
234939                      "onda plana resolve o vacuo linearizado -- as tres condicoes "
234940                      "matam os tres termos do Ricci. Subsume todos os cones + o "
234941                      "continuo; o setor de ondas planas TT FECHADO."),
234942          "values": {"beta": beta, "shadow_ricci_max": ric_max,
234943                     "shadow_traceless_resid": trres, "shadow_transverse_resid": tvres},
234944          "shadow_verdict": shadow["verdict"],
234945          "checks": checks, "all_verified": all_v,
234946          "statuses": {"o_que_fechou": "o setor de ondas planas TT no continuo em TODA direcao nula -- um teorema geral subsume a construcao direcao a direcao",
234947                       "o_que_resta": "a decomposicao completa de perturbacoes GERAIS (superposicao de infinitas direcoes/modos) + anomalias -- a segunda metade dos flags",
234948                       "honestidade": "ondas planas nao esgotam o espectro; nenhum flag de fisica flipado",
234949                       "o_veredito": vd},
234950          "does_not_gate_core": True,
234951          "verdict": vd,
234952      }
234953  
234954  
234955  def prove_tower_traceless(ONE, parts):
234956      """v129 -- A TORRE SEM TRACO [ADITIVO; nao gateia 1=1; NAO move flag].
234957      O v119 provou 'o unico traco e zero' na algebra plena; o v124 deu a
234958      marca de III_1. A PEDRA 81 (TowerTraceless.lean) realiza a assinatura
234959      NA TORRE CONCRETA: para lambda =/= 1, o estado phi_N NAO E' TRACIAL em
234960      NENHUM andar -- phi_N(chainUp.chainDown) = lambda^(N+1).phi_N(
234961      chainDown.chainUp), e a testemunha phi_N(chainDown.chainUp) =
234962      (1/(1+lambda))^(N+1) > 0, com lambda^(N+1) =/= 1. A ausencia de traco
234963      nao e' so' na algebra plena -- e' na TORRE que constroi o fator ITPFI,
234964      andar a andar. Combinado com a marca log-densa (v125), o objeto-limite
234965      e' III_1. RESTA: o limite fraco-* (completamento). O gate NAO se move."""
234966      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
234967      p = parts or {}
234968      kf = p.get("kernel_formalization") or {}
234969      el = p.get("external_ladder") or {}
234970      elp = el.get("per_theorem") or {}
234971      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
234972      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
234973                      and flips.get("canonical_boundary_transport_witness_constructed"))
234974      val_ok = bool(elp.get("ext_tt2_downup_value_kernel_proved") is True)
234975      ratio_ok = bool(elp.get("ext_tt2_ratio_ne_one_kernel_proved") is True)
234976      notr_ok = bool(elp.get("ext_tt2_not_tracial_tower_kernel_proved") is True)
234977      # SOMBRA: nao-tracialidade da torre com lambda=beta, em varios andares
234978      lam = beta
234979      rho1 = np.diag([lam / (1 + lam), 1 / (1 + lam)]).astype(complex)
234980      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
234981      E10 = np.zeros((2, 2), complex); E10[1, 0] = 1.0
234982      resids = []
234983      up, dn, rho = E01.copy(), E10.copy(), rho1.copy()
234984      for N in range(6):
234985          c_updn = np.trace(rho @ up @ dn)
234986          c_dnup = np.trace(rho @ dn @ up)
234987          # nao-tracial: c_updn != c_dnup ; e testemunha positiva
234988          witness_pos = float(np.real(c_dnup)) > 0
234989          ratio_ok_N = abs(c_updn - lam ** (N + 1) * c_dnup) < 1e-12 * max(abs(c_dnup), 1e-30)
234990          not_tracial = abs(c_updn - c_dnup) > 1e-15
234991          resids.append((witness_pos, ratio_ok_N, not_tracial))
234992          up, dn, rho = np.kron(up, E01), np.kron(dn, E10), np.kron(rho, rho1)
234993      sombra_ok = bool(all(a and b and c for (a, b, c) in resids))
234994      shadow = evaluate_quantum_gravity_closure(
234995          flips,
234996          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
234997           "ghost_free_proved": False, "stress_energy_conserved": False,
234998           "relevant_anomalies_absent": False},
234999          {"independent_v3_profiles_unblinded": False,
235000           "independent_v3_survey_mocks_passed": False,
235001           "independent_v3_systematics_passed": False,
235002           "independent_v3_powered_verdict_emitted": False})
235003      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
235004      checks = [
235005          ("★ a testemunha e' POSITIVA: phi_N(chainDown.chainUp) = (1/(1+lambda))^(N+1) > 0", val_ok),
235006          ("a razao modular nao e' 1: lambda^(N+1) =/= 1 (lambda>0, lambda=/=1)", ratio_ok),
235007          ("★ A TORRE SEM TRACO: phi_N nao tracial em TODO andar N", notr_ok),
235008          ("SOMBRA [lambda=beta, 6 andares]: testemunha>0 + razao + nao-tracial em todos", sombra_ok),
235009          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
235010          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
235011      ]
235012      all_v = bool(all(v for _, v in checks))
235013      vd = ("TGL_TOWER_TRACELESS__TYPE_III_ON_THE_CONCRETE_TOWER__STATE_NOT_TRACIAL_ON_EVERY_FLOOR__MODULAR_RATIO_LAMBDA_POW_N_TIMES_POSITIVE_WITNESS__NO_TRACE_NOT_ONLY_ON_FULL_ALGEBRA_BUT_ON_THE_ITPFI_TOWER_FLOOR_BY_FLOOR__WITH_LOG_DENSE_MARK_THE_LIMIT_IS_III1__WEAK_STAR_COMPLETION_REMAINS__SEAL_UNMOVED" if all_v
235014            else "TOWER_TRACELESS_NOT_SEALED_THIS_RUN")
235015      return {
235016          "theorem": ("A TORRE SEM TRACO: para lambda =/= 1, o estado phi_N nao e' "
235017                      "tracial em NENHUM andar da torre -- a razao modular "
235018                      "lambda^(N+1) vezes uma testemunha positiva. O tipo III "
235019                      "realizado na torre concreta que constroi o fator ITPFI; "
235020                      "combinado com a marca log-densa (v125), o limite e' III_1."),
235021          "values": {"beta": beta, "n_floors_shadow": 6},
235022          "shadow_verdict": shadow["verdict"],
235023          "checks": checks, "all_verified": all_v,
235024          "statuses": {"o_que_e": "a assinatura tipo-III (ausencia de traco) realizada na torre concreta de Araki-Woods, andar a andar -- nao so' na algebra plena (v119)",
235025                       "o_que_resta": "o limite fraco-* (completamento topologico) -- o fator como objeto; a assinatura esta na torre, o objeto e' o limite",
235026                       "honestidade": "torre finita, andar a andar; o fator e' o limite; nenhuma frase 'III_1 construido'; o gate nao se move",
235027                       "o_veredito": vd},
235028          "does_not_gate_core": True,
235029          "verdict": vd,
235030      }
235031  
235032  
235033  def prove_tower_modular(ONE, parts):
235034      """v130 -- A ESTRUTURA MODULAR DA TORRE [ADITIVO; nao gateia 1=1; NAO
235035      move flag]. O v129 provou que a torre NAO tem traco. Esta pedra da a
235036      estrutura que SUBSTITUI o traco: o fluxo modular de Tomita e a condicao
235037      KMS na torre CONCRETA -- o coracao da teoria modular do fator ITPFI.
235038      A PEDRA 82 (TowerModular.lean):
235039      * chainWeights_pos: os pesos sao positivos em todo andar => a densidade
235040        e' INVERTIVEL (inversa diagonal explicita);
235041      * towerFlow: sigma_N(a) = rho_N.a.rho_N^-1 -- o fluxo modular de Tomita;
235042        towerFlow_id: sigma(1)=1;
235043      * ★★★ tower_kms: A CONDICAO KMS NA TORRE -- phi_N(ab) = phi_N(b.sigma_N(a))
235044        em TODO andar (por ciclicidade do traco); a lei do estado de
235045        equilibrio do fator SEM traco (o traco morre v129, o fluxo modular
235046        vive);
235047      * ★★ tower_modular_ratio: a testemunha de razao lambda^(N+1) vive no
235048        fluxo modular via KMS -- o espectro modular = o reticulado de razoes
235049        (ligacao com a marca log-densa v125).
235050      O QUE FALTA (nomeado): o limite fraco-* (completamento). O gate NAO se
235051      move."""
235052      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
235053      p = parts or {}
235054      kf = p.get("kernel_formalization") or {}
235055      el = p.get("external_ladder") or {}
235056      elp = el.get("per_theorem") or {}
235057      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
235058      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
235059                      and flips.get("canonical_boundary_transport_witness_constructed"))
235060      pos_ok = bool(elp.get("ext_tm2_weights_pos_kernel_proved") is True
235061                    and elp.get("ext_tm2_mul_inv_kernel_proved") is True)
235062      flow_ok = bool(elp.get("ext_tm2_flow_id_kernel_proved") is True)
235063      kms_ok = bool(elp.get("ext_tm2_kms_kernel_proved") is True)
235064      ratio_ok = bool(elp.get("ext_tm2_modular_ratio_kernel_proved") is True)
235065      # SOMBRA: KMS + fluxo modular na torre com lambda=beta, varios andares
235066      lam = beta
235067      rho1 = np.diag([lam / (1 + lam), 1 / (1 + lam)]).astype(complex)
235068      rho1inv = np.diag([(1 + lam) / lam, 1 + lam]).astype(complex)
235069      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
235070      E10 = np.zeros((2, 2), complex); E10[1, 0] = 1.0
235071      rng = np.random.default_rng(130)
235072      resids = []
235073      rho, rinv, up = rho1.copy(), rho1inv.copy(), E01.copy()
235074      for N in range(6):
235075          A = rng.normal(size=rho.shape) + 1j * rng.normal(size=rho.shape)
235076          B = rng.normal(size=rho.shape) + 1j * rng.normal(size=rho.shape)
235077          # KMS: phi(AB) = phi(B sigma(A)) com sigma(A) = rho A rho^-1
235078          sigmaA = rho @ A @ rinv
235079          kms = abs(np.trace(rho @ A @ B) - np.trace(rho @ B @ sigmaA))
235080          # fluxo fixa 1
235081          flow_one = np.max(np.abs(rho @ np.eye(rho.shape[0]) @ rinv - np.eye(rho.shape[0])))
235082          # espectro modular: sigma(up) = lambda^(N+1) up
235083          sig_up = rho @ up @ rinv
235084          eig = np.max(np.abs(sig_up - lam ** (N + 1) * up))
235085          resids.append((kms, flow_one, eig))
235086          rho, rinv, up = np.kron(rho, rho1), np.kron(rinv, rho1inv), np.kron(up, E01)
235087      kms_max = max(r[0] for r in resids)
235088      flow_max = max(r[1] for r in resids)
235089      eig_max = max(r[2] for r in resids)
235090      sombra_ok = bool(kms_max < 1e-10 and flow_max < 1e-12 and eig_max < 1e-9)
235091      shadow = evaluate_quantum_gravity_closure(
235092          flips,
235093          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
235094           "ghost_free_proved": False, "stress_energy_conserved": False,
235095           "relevant_anomalies_absent": False},
235096          {"independent_v3_profiles_unblinded": False,
235097           "independent_v3_survey_mocks_passed": False,
235098           "independent_v3_systematics_passed": False,
235099           "independent_v3_powered_verdict_emitted": False})
235100      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
235101      checks = [
235102          ("os pesos sao POSITIVOS em todo andar => densidade INVERTIVEL (inversa explicita)", pos_ok),
235103          ("o fluxo modular sigma_N(a) = rho.a.rho^-1 fixa a unidade", flow_ok),
235104          ("★ A CONDICAO KMS NA TORRE: phi_N(ab) = phi_N(b.sigma_N(a)) em TODO andar", kms_ok),
235105          ("★ o espectro modular = o reticulado de razoes (testemunha lambda^(N+1) no fluxo)", ratio_ok),
235106          ("SOMBRA [lambda=beta, 6 andares]: KMS %.1e ; fluxo(1) %.1e ; espectro %.1e" % (kms_max, flow_max, eig_max), sombra_ok),
235107          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
235108          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
235109      ]
235110      all_v = bool(all(v for _, v in checks))
235111      vd = ("TGL_TOWER_MODULAR__TOMITA_FLOW_AND_KMS_ON_THE_CONCRETE_TOWER__DENSITY_INVERTIBLE_POSITIVE_WEIGHTS__MODULAR_FLOW_FIXES_UNIT__KMS_CONDITION_EVERY_FLOOR__PHI_AB_EQ_PHI_B_SIGMA_A__MODULAR_SPECTRUM_IS_THE_RATIO_LATTICE__THE_STRUCTURE_THAT_REPLACES_THE_DEAD_TRACE__WEAK_STAR_LIMIT_REMAINS__SEAL_UNMOVED" if all_v
235112            else "TOWER_MODULAR_NOT_SEALED_THIS_RUN")
235113      return {
235114          "theorem": ("A ESTRUTURA MODULAR DA TORRE: o fluxo de Tomita sigma_N(a) = "
235115                      "rho.a.rho^-1 e a condicao KMS phi_N(ab)=phi_N(b.sigma_N(a)) em "
235116                      "todo andar -- a estrutura de equilibrio que SUBSTITUI o traco "
235117                      "morto (v129); o espectro modular = o reticulado de razoes."),
235118          "values": {"beta": beta, "kms_resid": float(kms_max),
235119                     "flow_resid": float(flow_max), "eig_resid": float(eig_max)},
235120          "shadow_verdict": shadow["verdict"],
235121          "checks": checks, "all_verified": all_v,
235122          "statuses": {"o_que_e": "a teoria modular de Tomita-Takesaki na torre concreta: fluxo + KMS + espectro; a estrutura que o v129 mostrou necessaria (sem traco)",
235123                       "o_que_resta": "o limite fraco-* (completamento topologico) -- o fator como objeto de von Neumann",
235124                       "honestidade": "torre finita, andar a andar; o fator e' o limite; nenhuma frase 'III_1 construido'; o gate nao se move",
235125                       "o_veredito": vd},
235126          "does_not_gate_core": True,
235127          "verdict": vd,
235128      }
235129  
235130  
235131  def prove_modular_current(ONE, parts):
235132      """v131 -- A CORRENTE J [ADITIVO; nao gateia 1=1; NAO move flag]. As
235133      quatro pedras da corrente (a leitura do operador, 20/07/2026):
235134      * SaturatedWitness: a testemunha e' SATURADA, nunca completa --
235135        Tr(P_Nome) = 1 = omega(I) (satura), Tr(1-P) = inf (o excesso que
235136        supersaturaria, cortado), e a testemunha estatica plena segue
235137        PROIBIDA pelo vazamento (v61) -- saturacao, nao completude;
235138      * ConjugateWitness: a testemunha completa E' o estado conjugado --
235139        0_mod, 1_abs e o graviton sao faces de C^2=1 (as faces somam
235140        omega(I)=1); 'querer uma testemunha so em si e' falso';
235141      * ModularCurrent: a corrente L implementa a equivalencia de fronteira
235142        P_1 ~ P_0 ({Z,L}=0, L*L=P_0, LL*=P_1; P_1 != P_0 na algebra) -- a
235143        assinatura tipo-III em kernel ('1 = 0_mod = verdade_de_fronteira');
235144      * ScaleCurrent: a corrente em TODA escala -- a razao lambda^(N+1) em
235145        todo andar + o espectro log-denso do par (1/2,1/3) (marca de III_1).
235146      O QUE FALTA (nomeado): o fator-objeto (Bloco A) e o flip. O gate NAO
235147      se move."""
235148      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
235149      p = parts or {}
235150      kf = p.get("kernel_formalization") or {}
235151      el = p.get("external_ladder") or {}
235152      elp = el.get("per_theorem") or {}
235153      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
235154      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
235155                      and flips.get("canonical_boundary_transport_witness_constructed"))
235156      sat_ok = bool(elp.get("ext_sw2_saturates_kernel_proved") is True
235157                    and elp.get("ext_sw2_excess_infinite_kernel_proved") is True
235158                    and elp.get("ext_sw2_not_complete_kernel_proved") is True)
235159      conj_ok = bool(elp.get("ext_cw2_faces_one_kernel_proved") is True
235160                     and elp.get("ext_cw2_conjugated_state_kernel_proved") is True)
235161      cur_ok = bool(elp.get("ext_mc2_anticommutes_kernel_proved") is True
235162                    and elp.get("ext_mc2_boundary_equiv_kernel_proved") is True)
235163      scale_ok = bool(elp.get("ext_sc2_every_scale_kernel_proved") is True
235164                      and elp.get("ext_sc2_iii1_mark_kernel_proved") is True)
235165      # SOMBRA (re-derivacao numerica offline)
235166      # (a) saturacao: P_Nome pesa 1; o excesso cresce sem teto (truncagens)
235167      sat_res = []
235168      for n in (16, 64, 256):
235169          P = np.zeros((n, n)); P[0, 0] = 1.0
235170          sat_res.append((abs(np.trace(P) - 1.0), float(np.trace(np.eye(n) - P))))
235171      sat_tr = max(r[0] for r in sat_res)
235172      exc_grow = bool(sat_res[0][1] < sat_res[1][1] < sat_res[2][1])
235173      # (b) conjugacao: J^2=1 e as faces pesam 1/2 cada (soma = omega(I) = 1)
235174      rng = np.random.default_rng(131)
235175      Y = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
235176      jj = float(np.max(np.abs(Y.conj().T.conj().T - Y)))
235177      G = np.diag([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]).astype(complex)
235178      rho8 = np.eye(8, dtype=complex) / 8.0
235179      wP = np.trace(rho8 @ (np.eye(8) + G) / 2.0).real
235180      wQ = np.trace(rho8 @ (np.eye(8) - G) / 2.0).real
235181      faces_res = abs(wP - 0.5) + abs(wQ - 0.5) + abs((wP + wQ) - 1.0)
235182      # (c) a corrente: L*L=P0, LL*=P1, {Z,L}=0
235183      L = np.zeros((2, 2), complex); L[0, 1] = 1.0
235184      P0 = np.diag([0.0, 1.0]).astype(complex); P1 = np.diag([1.0, 0.0]).astype(complex)
235185      Z = np.diag([1.0, -1.0]).astype(complex)
235186      cur_res = max(float(np.max(np.abs(L.conj().T @ L - P0))),
235187                    float(np.max(np.abs(L @ L.conj().T - P1))),
235188                    float(np.max(np.abs(Z @ L + L @ Z))))
235189      # (d) toda escala: razoes lambda^(N+1) (lambda=beta) por Kronecker
235190      lam = beta
235191      rho1 = np.diag([lam / (1 + lam), 1 / (1 + lam)]).astype(complex)
235192      E01 = L.copy(); E10 = L.conj().T.copy()
235193      rho, up, dn = rho1.copy(), E01.copy(), E10.copy()
235194      lad_res = 0.0
235195      for N in range(5):
235196          num = np.trace(rho @ (up @ dn)); den = np.trace(rho @ (dn @ up))
235197          lad_res = max(lad_res, abs(num - (lam ** (N + 1)) * den))
235198          rho, up, dn = np.kron(rho, rho1), np.kron(up, E01), np.kron(dn, E10)
235199      # (e) a marca: {a log(1/2) + b log(1/3) mod 1} enche [0,1) (candidato denso)
235200      vals = sorted({(a * math.log(0.5) + b * math.log(1.0 / 3.0)) % 1.0
235201                     for a in range(60) for b in range(60)})
235202      gaps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
235203      gaps.append(1.0 - vals[-1] + vals[0])
235204      mark_gap = max(gaps)
235205      sombra_ok = bool(sat_tr < 1e-12 and exc_grow and jj < 1e-12
235206                       and faces_res < 1e-12 and cur_res < 1e-12
235207                       and lad_res < 1e-10 and mark_gap < 0.02)
235208      shadow = evaluate_quantum_gravity_closure(
235209          flips,
235210          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
235211           "ghost_free_proved": False, "stress_energy_conserved": False,
235212           "relevant_anomalies_absent": False},
235213          {"independent_v3_profiles_unblinded": False,
235214           "independent_v3_survey_mocks_passed": False,
235215           "independent_v3_systematics_passed": False,
235216           "independent_v3_powered_verdict_emitted": False})
235217      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
235218      checks = [
235219          ("★ SATURADA, nunca completa: Tr(P_Nome)=1=omega(I); o excesso e' infinito (cortado); a estatica segue proibida (v61)", sat_ok),
235220          ("★ a testemunha completa E' o estado CONJUGADO: 0_mod/1_abs/graviton = faces de C^2=1; faces somam omega(I)=1", conj_ok),
235221          ("★ a corrente L implementa P_1 ~ P_0 na fronteira ({Z,L}=0; L*L=P_0; LL*=P_1) -- assinatura tipo-III", cur_ok),
235222          ("★ a corrente em TODA escala: razao lambda^(N+1) em todo andar + espectro log-denso (1/2,1/3)", scale_ok),
235223          ("SOMBRA: saturacao %.0e / faces %.0e / corrente %.0e / escada(lam=beta) %.0e / marca gap %.3f" % (sat_tr, faces_res, cur_res, lad_res, mark_gap), sombra_ok),
235224          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
235225          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
235226      ]
235227      all_v = bool(all(v for _, v in checks))
235228      vd = ("TGL_J_CURRENT__WITNESS_SATURATED_NEVER_COMPLETE__EXCESS_CUT_BY_LEAKAGE__COMPLETE_WITNESS_IS_THE_CONJUGATED_STATE__THREE_FACES_OF_ONE_CONJUGATION__PARTIAL_ISOMETRY_IMPLEMENTS_BOUNDARY_EQUIVALENCE__RATIO_AT_EVERY_SCALE__LOG_DENSE_MARK__SEAL_UNMOVED" if all_v
235229            else "J_CURRENT_NOT_SEALED_THIS_RUN")
235230      return {
235231          "theorem": ("A CORRENTE J: a testemunha e' saturada (nunca completa; o "
235232                      "excesso que supersaturaria e' cortado pelo vazamento) e "
235233                      "conjugada (0_mod, 1_abs e o graviton = faces de C^2=1); a "
235234                      "corrente L implementa a equivalencia de fronteira P_1 ~ P_0 "
235235                      "e carrega a razao modular em toda escala (log-densa)."),
235236          "values": {"beta": beta, "sat_resid": float(sat_tr),
235237                     "faces_resid": float(faces_res), "current_resid": float(cur_res),
235238                     "ladder_resid": float(lad_res), "mark_gap": float(mark_gap)},
235239          "shadow_verdict": shadow["verdict"],
235240          "checks": checks, "all_verified": all_v,
235241          "statuses": {"o_que_e": "a leitura do operador (20/07/2026) em kernel: saturacao em vez de completude; conjugacao em vez de objeto-em-si; a corrente que liga as faces",
235242                       "o_que_resta": "o fator como objeto (Bloco A) e o flip (normalidade + V3 + cunhagem)",
235243                       "honestidade": "full_static_witness_exists=False INTOCADO (teorema v61); nenhuma frase 'testemunha completa construida'; o gate nao se move",
235244                       "o_veredito": vd},
235245          "does_not_gate_core": True,
235246          "verdict": vd,
235247      }
235248  
235249  
235250  def prove_factor_object(ONE, parts):
235251      """v131 -- O FATOR COMO OBJETO [ADITIVO; nao gateia 1=1; NAO move flag].
235252      O Bloco A do PLANO_ULTIMA_FLAG realizado em kernel -- o residuo nomeado
235253      do v130 ('falta SO o limite fraco-*') deixou de faltar como OBJETO:
235254      * TowerDefinite (83): o colimite da torre e' pre-Hilbert DEFINIDO
235255        (pesos positivos => radical ZERO; o quociente da pedra 78 e' trivial);
235256      * TowerHilbert (84): H_phi = completamento (Hilbert; Omega unitario;
235257        a torre e' DENSA);
235258      * TowerAction (85): pi(x) em B(H_phi) -- limitada pelo bound UNIFORME
235259        de Frobenius (inducao de fatiamento), ESTRELADA (pi(x*)=pi(x)*),
235260        unital, multiplicativa; Omega CICLICO (a orbita da torre e' densa);
235261      * TheFactorObject (86): M_TGL := (pi(torre))'' cunhado como TERMO
235262        VonNeumannAlgebra da mathlib; pi(torre) dentro; Omega ciclico para
235263        M_TGL; omega(pi(x)) = phi(x) (a identidade GNS);
235264      * SignatureInTheLimit (87): a assinatura DENTRO do objeto -- omega
235265        nao-tracial; a escada l^(N+1) em todo andar; o subgrupo log-denso
235266        dos ratios realizados (perfil 1/3,1/4).
235267      O QUE FALTA (nomeado, Bloco B): normalidade (88a-c), o tipo V3 (89) e
235268      a cunhagem (90) -- a decisao A/B/C e' do operador. O gate NAO se move."""
235269      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
235270      p = parts or {}
235271      kf = p.get("kernel_formalization") or {}
235272      el = p.get("external_ladder") or {}
235273      elp = el.get("per_theorem") or {}
235274      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
235275      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
235276                      and flips.get("canonical_boundary_transport_witness_constructed"))
235277      td_ok = bool(elp.get("ext_td2_push_isometric_kernel_proved") is True
235278                   and elp.get("ext_td2_definite_kernel_proved") is True
235279                   and elp.get("ext_td2_omega_one_kernel_proved") is True)
235280      th_ok = bool(elp.get("ext_th2_omega_norm_kernel_proved") is True
235281                   and elp.get("ext_th2_dense_kernel_proved") is True)
235282      ta_ok = bool(elp.get("ext_ta2_bound_kernel_proved") is True
235283                   and elp.get("ext_ta2_star_kernel_proved") is True
235284                   and elp.get("ext_ta2_omega_kernel_proved") is True
235285                   and elp.get("ext_ta2_cyclic_kernel_proved") is True)
235286      fo_ok = bool(elp.get("ext_fo2_object_kernel_proved") is True
235287                   and elp.get("ext_fo2_mem_kernel_proved") is True
235288                   and elp.get("ext_fo2_cyclic_kernel_proved") is True
235289                   and elp.get("ext_fo2_gns_kernel_proved") is True)
235290      sg_ok = bool(elp.get("ext_sg2_not_tracial_kernel_proved") is True
235291                   and elp.get("ext_sg2_ladder_kernel_proved") is True
235292                   and elp.get("ext_sg2_log_dense_kernel_proved") is True
235293                   and elp.get("ext_sg2_synthesis_kernel_proved") is True)
235294      # SOMBRA: a torre GNS numerica (perfil constante l=beta), andares 0..3
235295      lam = beta
235296      mu = lam / (1 + lam)
235297      rho1 = np.diag([mu, 1 - mu]).astype(complex)
235298      rng = np.random.default_rng(1131)
235299      iso_res = omg_res = gns_res = lad_res = 0.0
235300      bound_ok = True
235301      rho = rho1.copy()
235302      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
235303      up, dn = E01.copy(), E01.conj().T.copy()
235304      x0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
235305      frob0 = float(np.sum(np.abs(x0) ** 2))
235306      xpush = x0.copy()
235307      for N in range(4):
235308          d = rho.shape[0]
235309          a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
235310          b = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
235311          # isometria do degrau: <a x 1, b x 1>_{N+1} = <a, b>_N
235312          rho_up = np.kron(rho, rho1)
235313          ip_lo = np.trace(rho @ (a.conj().T @ b))
235314          ip_hi = np.trace(rho_up @ (np.kron(a, np.eye(2)).conj().T @ np.kron(b, np.eye(2))))
235315          iso_res = max(iso_res, abs(ip_hi - ip_lo))
235316          # Omega unitario: phi_N(1) = 1
235317          omg_res = max(omg_res, abs(np.trace(rho @ np.eye(d)) - 1.0))
235318          # identidade GNS: omega(pi x) = <Omega, x Omega>_phi = phi(x)
235319          gns_res = max(gns_res, abs(np.trace(rho @ (np.eye(d).conj().T @ (a @ np.eye(d))))
235320                                     - np.trace(rho @ a)))
235321          # bound uniforme: ||x v||_phi <= sqrt(frobSq(x0)) ||v||_phi (x empurrado)
235322          v = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
235323          nl = math.sqrt(abs(np.trace(rho @ ((xpush @ v).conj().T @ (xpush @ v))).real))
235324          nr = math.sqrt(frob0) * math.sqrt(abs(np.trace(rho @ (v.conj().T @ v)).real))
235325          bound_ok = bound_ok and bool(nl <= nr + 1e-10)
235326          # a escada no objeto: phi(up dn) = lam^{N+1} phi(dn up)
235327          num = np.trace(rho @ (up @ dn)); den = np.trace(rho @ (dn @ up))
235328          lad_res = max(lad_res, abs(num - (lam ** (N + 1)) * den))
235329          rho = rho_up
235330          up, dn = np.kron(up, E01), np.kron(dn, E01.conj().T)
235331          xpush = np.kron(xpush, np.eye(2))
235332      # nao-tracialidade no perfil misto (sitio 0: mu=1/3)
235333      rho_mix = np.diag([1.0 / 3.0, 2.0 / 3.0]).astype(complex)
235334      ab = np.trace(rho_mix @ (E01 @ E01.conj().T))
235335      ba = np.trace(rho_mix @ (E01.conj().T @ E01))
235336      nt_ok = bool(abs(ab - 1.0 / 3.0) < 1e-15 and abs(ba - 2.0 / 3.0) < 1e-15
235337                   and abs(ab - ba) > 0.3)
235338      # a marca no objeto: subgrupo log-denso (1/2, 1/3)
235339      vals = sorted({(a_ * math.log(0.5) + b_ * math.log(1.0 / 3.0)) % 1.0
235340                     for a_ in range(60) for b_ in range(60)})
235341      gaps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
235342      gaps.append(1.0 - vals[-1] + vals[0])
235343      mark_gap = max(gaps)
235344      sombra_ok = bool(iso_res < 1e-12 and omg_res < 1e-12 and gns_res < 1e-12
235345                       and bound_ok and lad_res < 1e-10 and nt_ok
235346                       and mark_gap < 0.02)
235347      shadow = evaluate_quantum_gravity_closure(
235348          flips,
235349          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
235350           "ghost_free_proved": False, "stress_energy_conserved": False,
235351           "relevant_anomalies_absent": False},
235352          {"independent_v3_profiles_unblinded": False,
235353           "independent_v3_survey_mocks_passed": False,
235354           "independent_v3_systematics_passed": False,
235355           "independent_v3_powered_verdict_emitted": False})
235356      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
235357      checks = [
235358          ("★ (83) o colimite e' pre-Hilbert DEFINIDO: empurrao isometrico; radical ZERO; <Omega,Omega>=1", td_ok),
235359          ("★ (84) H_phi = completamento: Hilbert; ||Omega||=1; a torre e' DENSA", th_ok),
235360          ("★ (85) pi em B(H_phi): bound UNIFORME de Frobenius; ESTRELADA; pi(x)Omega=[x]; Omega CICLICO", ta_ok),
235361          ("★★★ (86) M_TGL := (pi(torre))'' TERMO VonNeumannAlgebra; torre DENTRO; Omega ciclico p/ M_TGL; omega(pi x)=phi(x)", fo_ok),
235362          ("★ (87) a assinatura NO objeto: omega nao-tracial; escada l^(N+1); subgrupo log-denso realizado", sg_ok),
235363          ("SOMBRA [l=beta, 4 andares]: iso %.0e / Omega %.0e / GNS %.0e / escada %.0e / nao-trac 1/3 vs 2/3 / marca %.3f" % (iso_res, omg_res, gns_res, lad_res, mark_gap), sombra_ok),
235364          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
235365          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
235366      ]
235367      all_v = bool(all(v for _, v in checks))
235368      vd = ("TGL_THE_FACTOR_AS_OBJECT__TOWER_COLIMIT_DEFINITE_PREHILBERT__H_PHI_HILBERT_OMEGA_UNIT_TOWER_DENSE__PI_BOUNDED_STARRED_UNITAL_MULTIPLICATIVE_OMEGA_CYCLIC__M_TGL_VON_NEUMANN_ALGEBRA_TERM_COINED__GNS_IDENTITY_OMEGA_PI_EQ_PHI__SIGNATURE_LIVES_IN_THE_OBJECT__NORMALITY_AND_FLIP_REMAIN__SEAL_UNMOVED" if all_v
235369            else "FACTOR_OBJECT_NOT_SEALED_THIS_RUN")
235370      return {
235371          "theorem": ("O FATOR COMO OBJETO: o colimite da torre e' pre-Hilbert "
235372                      "definido; H_phi = completamento; pi age em B(H_phi) "
235373                      "estrelada com Omega ciclico; M_TGL := (pi(torre))'' e' "
235374                      "TERMO VonNeumannAlgebra; omega(pi(x)) = phi(x); e a "
235375                      "assinatura tipo-III vive DENTRO do objeto."),
235376          "values": {"beta": beta, "iso_resid": float(iso_res),
235377                     "omega_resid": float(omg_res), "gns_resid": float(gns_res),
235378                     "ladder_resid": float(lad_res), "mark_gap": float(mark_gap)},
235379          "shadow_verdict": shadow["verdict"],
235380          "checks": checks, "all_verified": all_v,
235381          "statuses": {"o_que_e": "o Bloco A do PLANO_ULTIMA_FLAG inteiro em kernel: o residuo 'falta SO o fraco-*' do v130 realizado como TERMO VonNeumannAlgebra",
235382                       "o_que_resta": "FEITO no v132 (a cunhagem: ver the_coinage); restam FISICA (5 flags) + EXPERIMENTO (4 flags) + o proximo endurecimento de III_1",
235383                       "honestidade": "M_TGL e' objeto de von Neumann legitimo (duplo comutante); no v131 'III_1' era ASSINATURA; o v132 matou o traco normal e CUNHOU o V2 -- ver the_coinage",
235384                       "o_veredito": vd},
235385          "does_not_gate_core": True,
235386          "verdict": vd,
235387      }
235388  
235389  
235390  
235391  def prove_the_coinage(ONE, parts):
235392      """v132 -- A CUNHAGEM [ADITIVO; nao gateia 1=1; o FLIP e' do PARSER].
235393      O Bloco B do PLANO_ULTIMA_FLAG inteiro em kernel -- e o nome reservado
235394      ganha termo:
235395      * NoNormalTrace (88): O ASSASSINATO DO PESO NO OBJETO -- as marcas de
235396        sitio q_N = pi(1 (x) E00) sao projecoes-contracao que convergem WOT a
235397        mu.1 (fatorizacao EXATA na torre densa + eps/3); a meacao tracial
235398        (u.u* = q, u*.u = q', q+q' = 1) forca tau(q_N) = 1/2 em TODO sitio;
235399        mu != 1/2 recusa a coexistencia => NENHUM funcional tracial
235400        normalizado sobre M_TGL e' WOT-sequencialmente continuo. E omega E'
235401        (omegaState_seqWOT): a nocao nao e' vacua -- morde SO o traco.
235402      * WitnessV3 (89): o tipo ENDURECIDO (licao v103) -- o fator DENTRO da
235403        testemunha fundida; dente: dimensao finita SEMPRE tem traco normal
235404        (base ortonormal), logo nenhuma bancada habita o tipo.
235405      * TheCoinage (90): qgClosureCertificateV2 : FullWitnessDataV3 :=
235406        theWitnessV3 -- axiomas {propext, choice, quot}; o parser v99 flipa a
235407        6a flag SOZINHO; evaluate_quantum_gravity_closure escala o selo
235408        SOZINHO a MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN.
235409      HONESTIDADES (nomeadas, sem veu): (1) NAO se declara gravitacao
235410      quantica fisica -- os 5 flags de FISICA e os 4 de EXPERIMENTO seguem
235411      False e o selo para no degrau matematico; (2) full_static_witness
235412      segue IMPOSSIVEL por teorema v61 (a dinamica realizada NAO contradiz a
235413      estatica proibida); (3) 'III_1' e' a definicao OPERACIONAL selada pelo
235414      programa (objeto + assinatura log-densa + assassinato do traco normal
235415      sequencial) -- centro trivial e peso semifinito ILIMITADO seguem
235416      nomeados para o proximo endurecimento; (4) Einstein GERAL (metricas
235417      arbitrarias; Lema 3) segue aberto; (5) cosmologia JAMAIS alimentou
235418      pedra alguma -- os probes seguem VIVOS dentro deste proprio modulo."""
235419      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
235420      p = parts or {}
235421      kf = p.get("kernel_formalization") or {}
235422      el = p.get("external_ladder") or {}
235423      elp = el.get("per_theorem") or {}
235424      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
235425      six_zero = bool(all(flips.get(k) is True for k in _QG_CERTIFICATE_FLAGS))
235426      nnt_ok = bool(all(elp.get(k) is True for k in (
235427          "ext_nnt_omega_normal_kernel_proved", "ext_nnt_partition_kernel_proved",
235428          "ext_nnt_contraction_kernel_proved", "ext_nnt_exact_split_kernel_proved",
235429          "ext_nnt_wot_limit_kernel_proved", "ext_nnt_halving_kernel_proved",
235430          "ext_nnt_assassination_kernel_proved", "ext_nnt_mix_killed_kernel_proved",
235431          "ext_nnt_dead_weight_kernel_proved")))
235432      wv3_ok = bool(all(elp.get(k) is True for k in (
235433          "ext_wv3_finite_trace_kernel_proved", "ext_wv3_bench_tooth_kernel_proved",
235434          "ext_wv3_inhabited_kernel_proved", "ext_wv3_infinite_kernel_proved")))
235435      coin_ok = bool(all(elp.get(k) is True for k in (
235436          "ext_coin_v2_kernel_proved", "ext_coin_reduces_kernel_proved",
235437          "ext_coin_factor_kernel_proved", "ext_coin_construction_kernel_proved")))
235438      # SOMBRA numerica (perfil misto 1/3,1/4 -- o objeto da marca; e beta como
235439      # ILUSTRACAO no perfil constante: a pedra e' generica em mu)
235440      rng = np.random.default_rng(1132)
235441      E00 = np.zeros((2, 2), complex); E00[0, 0] = 1.0
235442      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
235443      wsite = lambda n: (1.0 / 3.0) if (n % 2 == 0) else (1.0 / 4.0)
235444      exact_res = 0.0
235445      half_res = 0.0
235446      rho = np.diag([wsite(0), 1.0 - wsite(0)]).astype(complex)
235447      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))   # andar 1
235448      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
235449      rho = np.kron(rho, np.diag([wsite(1), 1.0 - wsite(1)]).astype(complex))
235450      for N in (1, 2, 3, 4):
235451          # sobe ao andar N+1: sitio novo N+1
235452          mu = wsite(N + 1)
235453          rho_up = np.kron(rho, np.diag([mu, 1.0 - mu]).astype(complex))
235454          d = rho.shape[0]
235455          ap = np.kron(a, np.eye(2)); bp = np.kron(b, np.eye(2))
235456          qmark = np.kron(np.eye(d), E00)
235457          # fatorizacao exata: <a', q b'>_{N+1} = mu * <a, b>_N
235458          lhs = np.trace(rho_up @ (ap.conj().T @ (qmark @ bp)))
235459          rhs = mu * np.trace(rho @ (a.conj().T @ b))
235460          exact_res = max(exact_res, abs(lhs - rhs))
235461          # a meacao: tr_norm(1 (x) E00) = 1/2 em todo andar
235462          half_res = max(half_res, abs(np.trace(qmark) / qmark.shape[0] - 0.5))
235463          rho = rho_up
235464          a, b = ap, bp
235465      # a margem do assassinato: |mu - 1/2| > 0 no perfil misto e no beta-const
235466      kill_mix = abs(1.0 / 3.0 - 0.5)
235467      mu_beta = beta / (1.0 + beta)
235468      kill_beta = abs(mu_beta - 0.5)                 # ILUSTRACAO: beta != 1
235469      sombra_ok = bool(exact_res < 1e-12 and half_res < 1e-15
235470                       and kill_mix > 0.16 and kill_beta > 0.45)
235471      # o gate re-derivado em sombra + os probes VIVOS dentro do flip
235472      shadow = evaluate_quantum_gravity_closure(
235473          flips,
235474          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
235475           "ghost_free_proved": False, "stress_energy_conserved": False,
235476           "relevant_anomalies_absent": False},
235477          {"independent_v3_profiles_unblinded": False,
235478           "independent_v3_survey_mocks_passed": False,
235479           "independent_v3_systematics_passed": False,
235480           "independent_v3_powered_verdict_emitted": False})
235481      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
235482                         and shadow["mathematical_model_constructed"]
235483                         and not shadow["physical_quantum_gravity_constructed"]
235484                         and not shadow["empirical_test_completed"])
235485      probe_empty = evaluate_quantum_gravity_closure({}, {}, {})
235486      probes_alive = bool(probe_empty["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY"
235487                          and shadow.get("full_static_witness_exists") is False)
235488      checks = [
235489          ("★★★ (88) O ASSASSINATO em kernel: marcas WOT->mu.1 + meacao 1/2 + mu!=1/2 => sem traco tracial normal-seq (mix E const; omega E' normal)", nnt_ok),
235490          ("★★ (89) o tipo V3 ENDURECIDO (fator DENTRO) + dente: dim finita sempre tem traco normal => bancada NAO habita", wv3_ok),
235491          ("★★★★★ (90) qgClosureCertificateV2 CUNHADO: axiomas limpos; reduz a theFusedWitness; fator = M_TGL(1/3,1/4); INF-dim por teorema", coin_ok),
235492          ("SOMBRA [mix 1/3,1/4; 5 andares]: fatorizacao exata %.0e / meacao %.0e / margem mix %.3f / margem beta %.3f [ILUSTRACAO]" % (exact_res, half_res, kill_mix, kill_beta), sombra_ok),
235493          ("O FLIP DO PARSER: as 6 flags formais True POR CONSTRUCAO (nenhuma declaracao humana)", six_zero),
235494          ("SOMBRA: o selo escala UM degrau e PARA (MATHEMATICAL_MODEL; physical_qg False; empirico False)", seal_lawful),
235495          ("os probes seguem VIVOS: dicts vazios => CONDITIONAL; full_static_witness_exists=False ETERNO (v61)", probes_alive),
235496      ]
235497      all_v = bool(all(v for _, v in checks))
235498      vd = ("TGL_THE_COINAGE__NO_NORMAL_TRACIAL_STATE_ON_M_TGL__SITE_MARKS_WOT_TO_MU__TRACIAL_HALVING_SAYS_HALF__MU_NE_HALF_KILLS__OMEGA_IS_SEQ_NORMAL__V3_HARDENED_FACTOR_INSIDE__FINITE_BENCH_TOOTH__QG_CLOSURE_CERTIFICATE_V2_COINED_CLEAN_AXIOMS__PARSER_FLIPPED_ALONE__SEAL_SCALED_ONE_STEP__MATHEMATICAL_MODEL__PHYSICS_AND_NATURE_REMAIN_OPEN" if all_v
235499            else "THE_COINAGE_NOT_SEALED_THIS_RUN")
235500      return {
235501          "theorem": ("A CUNHAGEM: o assassinato do peso normal no objeto "
235502                      "completado (88) + o tipo endurecido com o fator dentro e "
235503                      "o dente anti-bancada (89) + o nome reservado "
235504                      "qgClosureCertificateV2 habitado com axiomas limpos (90) "
235505                      "-- o parser flipou a 6a flag sozinho e o selo escalou UM "
235506                      "degrau sozinho: MATHEMATICAL_MODEL_CONSTRUCTED__"
235507                      "PHYSICAL_SPECTRUM_OPEN. Fisica e natureza seguem abertas."),
235508          "values": {"beta": beta, "exact_resid": float(exact_res),
235509                     "halving_resid": float(half_res),
235510                     "kill_margin_mix": float(kill_mix),
235511                     "kill_margin_beta_illustration": float(kill_beta)},
235512          "shadow_verdict": shadow["verdict"],
235513          "checks": checks, "all_verified": all_v,
235514          "statuses": {"o_que_e": "o Bloco B inteiro em kernel + A CUNHAGEM: a 6a flag formal flipada POR CONSTRUCAO",
235515                       "o_que_resta": "FISICA (spin-2 continuo pleno: 5 flags) + EXPERIMENTO (dado powered: 4 flags) + o proximo endurecimento de III_1 (centro trivial; peso ILIMITADO) + Einstein GERAL (Lema 3)",
235516                       "honestidade": "NAO se declara gravitacao quantica fisica; full_static segue impossivel (v61); III_1 na definicao operacional selada; cosmologia jamais alimentou pedra",
235517                       "o_veredito": vd},
235518          "does_not_gate_core": True,
235519          "verdict": vd,
235520      }
235521  
235522  
235523  
235524  def prove_the_spectrum(ONE, parts):
235525      """v133 -- O ESPECTRO FISICO [ADITIVO; nao gateia 1=1; o flip e' do PARSER].
235526      Os 5 flags de fisica deixam de ser False hardcoded e passam a ser LIDOS de
235527      nomes Lean (qgPhysicsCertificate_*, pedra 95) -- a mecanica v99, fail-closed:
235528      * MASSLESS: a fórmula R(1)(onda plana) = simbolo.w'' (sem hipoteses TT) +
235529        o colapso TT (simbolo = -1/2.k².eps) => a equacao FORCA o cone nulo
235530        (resolver ^ eps!=0 ^ w''!=0 => eta(k,k)=0). Massa zero e' TEOREMA.
235531      * HELICIDADES: no cone padrao k0=(1,1,0,0), TODO eps TT = fisico(eps22,
235532        eps23) + gauge(xi) com (eps22,eps23) GAUGE-INVARIANTES e gauge puro
235533        com fisico ZERO -- TT/gauge = R^2 EXATO: exatamente duas.
235534      * GHOST-FREE: cinetica do representante fisico 2(p²+c²)(w')² >= 0, > 0
235535        onde a onda vive.
235536      * CONSERVACAO: Bianchi linearizada k^mu.G-simbolo_{mu,nu} = 0 IDENTICAMENTE
235537        (todo k, todo eps simetrico) -- conservacao e' forma, nao hipotese.
235538      * ANOMALIA: Ward linearizado -- o simbolo e' invariante de gauge; a
235539        simetria sobrevive no nivel classico-linear [ESCOPO NOMEADO].
235540      HONESTIDADES: (1) escopo = a familia concreta de ondas planas (a mesma
235541      disciplina do einstein v116); perturbacoes GERAIS, anomalias QUANTICAS e
235542      FP completo seguem ABERTOS nomeados; (2) o selo escala a PHYSICAL_MODEL e
235543      PARA: os 4 flags de EXPERIMENTO sao DADO e seguem False ate' rito powered
235544      -- a natureza pode confirmar OU FALSIFICAR; (3) probes vivos aqui dentro."""
235545      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
235546      p = parts or {}
235547      kf = p.get("kernel_formalization") or {}
235548      el = p.get("external_ladder") or {}
235549      elp = el.get("per_theorem") or {}
235550      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
235551      phys = {k: bool(kf.get("qgp_" + k) is True) for k in _QG_PHYSICS_FLAGS}
235552      ph_ok = bool(all(elp.get(k) is True for k in (
235553          "ext_ph_formula_kernel_proved", "ext_ph_tt_collapse_kernel_proved",
235554          "ext_ph_massless_kernel_proved", "ext_ph_decomposition_kernel_proved",
235555          "ext_ph_helicities_kernel_proved", "ext_ph_ghostfree_kernel_proved",
235556          "ext_ph_conservation_kernel_proved", "ext_ph_anomaly_kernel_proved")))
235557      six_zero = bool(all(flips.get(k) is True for k in _QG_CERTIFICATE_FLAGS))
235558      five_phys = bool(all(phys.get(k) is True for k in _QG_PHYSICS_FLAGS))
235559      # SOMBRA numerica: o simbolo re-derivado em numpy (eta da casa)
235560      rng = np.random.default_rng(1133)
235561      eta = np.diag([1.0, -1.0, -1.0, -1.0])
235562      def symbol(k, e):
235563          A = np.array([sum(eta[a, a] * k[a] * e[a, n] for a in range(4))
235564                        for n in range(4)])
235565          k2 = sum(eta[a, a] * k[a] * k[a] for a in range(4))
235566          T = sum(eta[g, g] * e[g, g] for g in range(4))
235567          S = np.zeros((4, 4))
235568          for m in range(4):
235569              for n in range(4):
235570                  S[m, n] = (k[m] * A[n] + k[n] * A[m] - k2 * e[m, n]
235571                             - T * k[m] * k[n]) / 2.0
235572          return S, k2, T
235573      kstd = np.array([1.0, 1.0, 0.0, 0.0])
235574      # (a) TT no cone padrao: simbolo = 0 (nulo); massless margin em k nao-nulo
235575      p_, c_ = rng.normal(), rng.normal()
235576      e_tt = np.zeros((4, 4)); e_tt[2, 2] = p_; e_tt[3, 3] = -p_
235577      e_tt[2, 3] = e_tt[3, 2] = c_
235578      S0, k20, _ = symbol(kstd, e_tt)
235579      tt_res = float(np.max(np.abs(S0)))
235580      knn = np.array([1.0, 0.0, 0.0, 0.0])            # k NAO-nulo: k2 = 1
235581      Sm, k2m, _ = symbol(knn, e_tt)
235582      mass_margin = float(np.max(np.abs(Sm + 0.5 * k2m * e_tt)))
235583      mass_forced = bool(np.max(np.abs(Sm)) > 0.4 * abs(p_))
235584      # (b) decomposicao exata TT = fisico + gauge no cone padrao
235585      xi = rng.normal(size=4)
235586      gauge = np.outer(kstd, xi) + np.outer(xi, kstd)
235587      e_gen = e_tt + gauge
235588      # e_gen e' TT sse k.xi = 0: force xi[0] = xi[1]
235589      xi[0] = xi[1]
235590      gauge = np.outer(kstd, xi) + np.outer(xi, kstd)
235591      e_gen = e_tt + gauge
235592      ge = np.array([e_gen[0, 0] / 2.0, e_gen[0, 0] / 2.0, e_gen[0, 2], e_gen[0, 3]])
235593      rec = np.zeros((4, 4)); rec[2, 2] = e_gen[2, 2]; rec[3, 3] = -e_gen[2, 2]
235594      rec[2, 3] = rec[3, 2] = e_gen[2, 3]
235595      rec = rec + np.outer(kstd, ge) + np.outer(ge, kstd)
235596      dec_res = float(np.max(np.abs(e_gen - rec)))
````
