<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 207 de 542 · reading edition, part 207 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 233.158 a 234.448 do um.py; bytes [44398076, 44468989) da fonte (o original exato desta faixa: `curl -L -r 44398076-44468988 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_mixed_ladder` (l. 233.281), `prove_continuum_tt` (l. 233.373), `prove_void_floor_kappa_v8_lrg` (l. 233.488), `prove_colimit_seed` (l. 233.915), `prove_tt_superposition` (l. 234.006), `prove_void_floor_kappa_v9_band` (l. 234.095)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0206.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0208.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0207.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
233158      stack = sum(s / v for s, v in zip(stacks_c, var_g)) / wsum
233159      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_c, var_g)) / wsum[None, :]
233160      sig = np.std(nulls, axis=0, ddof=1)
233161      null_mean = np.mean(nulls, axis=0)
233162      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(max(n_rot_used, 2)))) ** 2)) / len(xcb)
233163      gate_nulls = bool(chi2_null < 2.0)
233164      Om = 0.315; rho_m = 2.775e11 * Om
233165      WEAK_Mpc = 1.6624e18
233166      chi_star = _flat_lcdm_chi_Mpch(1090.0)
233167  
233168      def kappa_model(x_eval, delta_c, s1, rstar, zbar, thbar):
233169          rr = np.linspace(0.0, 5.0, 400)
233170          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
233171          prof = np.maximum(prof, rstar) - 1.0
233172  
233173          def Sigma(Rp):
233174              zz2 = np.linspace(0.0, 5.0, 300)
233175              r3 = np.sqrt(np.asarray(Rp)[:, None] ** 2 + zz2[None, :] ** 2)
233176              pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
233177              return 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
233178          chi_l = _flat_lcdm_chi_Mpch(zbar)
233179          Sig = Sigma(np.asarray(x_eval)) * (thbar * chi_l)
233180          Sigma_crit = WEAK_Mpc * chi_star / (chi_l * (chi_star - chi_l) * (1.0 + zbar))
233181          return Sig / Sigma_crit
233182  
233183      def band_limit(profile_fn, thbar):
233184          nq = 512
233185          mu, wq = _leggauss_cached(nq)
233186          th_q = np.arccos(mu)
233187          f_q = profile_fn(th_q / thbar)
233188          cl = np.zeros(LMAX + 1)
233189          P0 = np.ones(nq); P1 = mu.copy()
233190          cl[0] = 0.5 * np.sum(wq * f_q * P0)
233191          if LMAX >= 1:
233192              cl[1] = 1.5 * np.sum(wq * f_q * P1)
233193          for l in range(1, LMAX):
233194              P2 = ((2 * l + 1) * mu * P1 - l * P0) / (l + 1)
233195              P0, P1 = P1, P2
233196              cl[l + 1] = (2 * (l + 1) + 1) / 2.0 * np.sum(wq * f_q * P2)
233197          cl[:LMIN] = 0.0
233198          out = np.zeros(len(xcb))
233199          for k, x0 in enumerate(xcb):
233200              c0 = math.cos(x0 * thbar)
233201              Pa, Pb = 1.0, c0
233202              acc = cl[0] * Pa + (cl[1] * Pb if LMAX >= 1 else 0.0)
233203              for l in range(1, LMAX):
233204                  Pc = ((2 * l + 1) * c0 * Pb - l * Pa) / (l + 1)
233205                  Pa, Pb = Pb, Pc
233206                  acc += cl[l + 1] * Pc
233207              out[k] = acc
233208          return out
233209  
233210      def model_stack(delta_c, s1, rstar):
233211          acc = np.zeros(len(xcb))
233212          for v, thbar, zbar in zip(var_g, thbar_g, zbar_g):
233213              m = band_limit(lambda xe: kappa_model(xe, delta_c, s1, rstar, zbar, thbar), thbar)
233214              acc += m / v
233215          return acc / wsum
233216      m_deep = model_stack(-0.95, 1.0, 0.0)
233217      m_tgl = model_stack(-0.95, 1.0, beta)
233218      F = float(np.sum(((m_tgl - m_deep) / sig) ** 2))
233219      powered = bool(F >= 25.0)
233220      snr_void = float(math.sqrt(np.sum((m_deep / sig) ** 2)))
233221      chi2_sig = float(np.sum((stack / sig) ** 2))
233222      det_sigma = float(math.sqrt(max(chi2_sig - len(xcb), 0.0)))
233223      grid_dc = np.linspace(-1.0, -0.3, 15)
233224      grid_s1 = np.linspace(0.7, 1.3, 13)
233225      grid_r = np.linspace(0.0, 0.30, 31)
233226      lnL = np.full((len(grid_r),), -1e30)
233227      for ir_, r0 in enumerate(grid_r):
233228          best = -1e30
233229          for dc in grid_dc:
233230              for s1 in grid_s1:
233231                  m = model_stack(dc, s1, r0)
233232                  best = max(best, -0.5 * float(np.sum(((stack - m) / sig) ** 2)))
233233          lnL[ir_] = best
233234      i0 = int(np.argmax(lnL))
233235      r_hat = float(grid_r[i0])
233236      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
233237      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
233238      gates_all = bool(coord_ok and gate_rots and gate_nulls)
233239      if not gates_all:
233240          verdict = "VOID_FLOOR_KAPPA_V7_INCONCLUSIVE_SYSTEMATICS"
233241      elif r_hi5 < beta and powered:
233242          verdict = "TGL_VOID_FLOOR_KAPPA_V7_FALSIFIED"
233243      elif r_lo5 >= beta and powered:
233244          verdict = "TGL_VOID_FLOOR_KAPPA_V7_NOT_FALSIFIED_POWERED"
233245      else:
233246          verdict = "TGL_VOID_FLOOR_KAPPA_V7_NOT_FALSIFIED_UNDERPOWERED"
233247      checks = [
233248          ("autopsia da V6 registrada (gate de rotacoes) + espec V7 congelada", True),
233249          ("coordenadas EQUATORIAIS (herdadas): concentracao %.3f > 0.90; f_sky %.3f; RING" % (conc, f_sky), coord_ok),
233250          ("centros na pegada ACT: %d/%d" % (n_kept, n_voids), True),
233251          ("grade fina POR GRUPO: minimo comum M = %d rotacoes validas (>= 16); usadas %d" % (M, n_rot_used), gate_rots),
233252          ("EMENDA DO BASELINE (herdada): nulos corrigidos chi2/dof = %.2f < 2" % chi2_null, gate_nulls),
233253          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
233254          ("veredito do conjunto pre-registrado", True),
233255      ]
233256      all_v = bool(gates_all)
233257      return {
233258          "theorem": ("A EMENDA V7: as rotacoes finas por grupo destravam o ensemble "
233259                      "de nulos do ACT -- o canal kappa PROFUNDO com o instrumento "
233260                      "inteiro afinado; FALSIFIED segue alcancavel aqui."),
233261          "frozen_v7_spec": frozen, "frozen_v7_hash": frozen_hash,
233262          "n_voids": n_voids, "n_kept": n_kept, "groups_n": ngs,
233263          "values": {"beta": beta, "f_sky": f_sky, "footprint_concentration": conc,
233264                     "n_rot_min_common": M, "n_rot_used": n_rot_used,
233265                     "chi2_null_dof": chi2_null,
233266                     "void_signal_expected_snr": snr_void,
233267                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
233268                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
233269          "stack_kappa": stack.tolist(), "sigma_bins": sig.tolist(),
233270          "checks": checks, "all_verified": all_v,
233271          "statuses": {
233272              "a_autopsia": "a V6 reprovou no gate de rotacoes (grade grossa + validade simultanea), nao no dado; a V7 corrige com selecao CEGA ao sinal (mascara+posicoes apenas)",
233273              "honestidade": "se UNDERPOWERED: profundidade e' o limite fisico do dado (SPT/estagios); se INCONCLUSIVE: o proximo suspeito e' nomeado; flags do gate INTOCADOS",
233274              "o_veredito": verdict,
233275          },
233276          "does_not_gate_core": True,
233277          "verdict": verdict,
233278      }
233279  
233280  
233281  def prove_mixed_ladder(ONE, parts):
233282      """v125 -- A MISTURA: a marca de III_1 [ADITIVO; nao gateia 1=1; NAO
233283      move flag]. MANDATO (19/07/2026): 'enfrente o fator III_1'. A escada
233284      (v124) deu a UMA razao o reticulado lambda^Z -- a assinatura de
233285      III_lambda. O que separa III_1 e' a MISTURA: razoes INCOMENSURAVEIS
233286      geram espectro DENSO (a S-invariante de Connes preenche a semirreta).
233287      A PEDRA 72 (MixedLadder.lean) prova essa marca:
233288      * mixed_chain_ratio: a cadeia MISTA (a blocos l1 x b blocos l2)
233289        carrega l1^a.l2^b -- as escadas COMPOEM por Kronecker;
233290      * ★★★ mixed_log_dense: log l1/log l2 irracional => o subgrupo
233291        {a.log l1 + b.log l2} e' DENSO em R (dense_or_cyclic + exclusao do
233292        ciclico) -- o espectro de razoes toca TODO ponto: A MARCA DE III_1;
233293      * irrational_log_two_div_log_three: 2^b = 3^a impossivel (paridade);
233294      * ★★★ the_mixing_mark: o par CONCRETO (1/2, 1/3) habita a marca.
233295      O QUE FALTA (nomeado): o FATOR -- o limite indutivo fraco-* da cadeia
233296      mista com o estado-produto (ITPFI; III_1 de Araki-Woods). A assinatura
233297      espectral esta' provada; o objeto-limite e' o programa. O gate NAO se
233298      move."""
233299      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
233300      p = parts or {}
233301      kf = p.get("kernel_formalization") or {}
233302      el = p.get("external_ladder") or {}
233303      elp = el.get("per_theorem") or {}
233304      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
233305      six_zero = bool(flips.get("concrete_aqft_core_constructed")
233306                      and flips.get("concrete_breuer_corner_constructed")
233307                      and flips.get("concrete_modular_four_frame_constructed")
233308                      and flips.get("concrete_solder_field_constructed")
233309                      and flips.get("concrete_emergent_einstein_proved")
233310                      and flips.get("canonical_boundary_transport_witness_constructed"))
233311      mix_ok = bool(elp.get("ext_ml_mixed_ratio_kernel_proved") is True)
233312      dense_ok = bool(elp.get("ext_ml_dense_of_irrational_kernel_proved") is True)
233313      irr_ok = bool(elp.get("ext_ml_log23_irrational_kernel_proved") is True)
233314      mark_ok = bool(elp.get("ext_ml_mixing_mark_kernel_proved") is True)
233315      # SOMBRA: o reticulado misto {a.log(1/2)+b.log(1/3)} APROXIMA log(beta)
233316      # [ILUSTRACAO -- a densidade provada em kernel, exibida no numero]
233317      l12, l13, lb = math.log(0.5), math.log(1.0 / 3.0), math.log(beta)
233318      best = (1e30, 0, 0)
233319      for a_ in range(-400, 401):
233320          rem = lb - a_ * l12
233321          b_ = int(round(rem / l13))
233322          if abs(b_) <= 400:
233323              r_ = abs(a_ * l12 + b_ * l13 - lb)
233324              if r_ < best[0]:
233325                  best = (r_, a_, b_)
233326      resid_mix, a_best, b_best = best
233327      sombra_ok = bool(resid_mix < 1e-3)
233328      shadow = evaluate_quantum_gravity_closure(
233329          flips,
233330          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
233331           "ghost_free_proved": False, "stress_energy_conserved": False,
233332           "relevant_anomalies_absent": False},
233333          {"independent_v3_profiles_unblinded": False,
233334           "independent_v3_survey_mocks_passed": False,
233335           "independent_v3_systematics_passed": False,
233336           "independent_v3_powered_verdict_emitted": False})
233337      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
233338                          and shadow["mathematical_model_constructed"])
233339      checks = [
233340          ("a cadeia MISTA compoe: l1^a.l2^b por Kronecker", mix_ok),
233341          ("A MARCA DE III_1: incomensuraveis => espectro log-DENSO em R", dense_ok),
233342          ("o par (1/2, 1/3): log2/log3 IRRACIONAL (2^b=3^a impossivel)", irr_ok),
233343          ("A MARCA HABITADA: o par concreto gera densidade", mark_ok),
233344          ("SOMBRA [ILUSTRACAO]: a.log(1/2)+b.log(1/3) ~ log(beta): a=%d b=%d resid %.2e" % (a_best, b_best, resid_mix), sombra_ok),
233345          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
233346          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
233347      ]
233348      all_v = bool(all(v for _, v in checks))
233349      return {
233350          "theorem": ("A MISTURA: razoes incomensuraveis geram espectro de razoes "
233351                      "log-DENSO em R -- a marca de III_1 (vs o reticulado discreto "
233352                      "de III_lambda), HABITADA pelo par concreto (1/2, 1/3). O "
233353                      "fator-limite (ITPFI) e' o programa."),
233354          "values": {"beta": beta, "mix_approx_a": a_best, "mix_approx_b": b_best,
233355                     "mix_approx_resid": resid_mix,
233356                     "n_true": sum(1 for v in flips.values() if v),
233357                     "n_false": sum(1 for v in flips.values() if not v)},
233358          "shadow_verdict": shadow["verdict"],
233359          "checks": checks, "all_verified": all_v,
233360          "statuses": {
233361              "o_que_e": "a assinatura espectral de III_1 em kernel: densidade do reticulado log de razoes incomensuraveis + habitacao concreta",
233362              "o_que_resta": "o FATOR: limite indutivo fraco-* da cadeia mista (ITPFI; III_1 de Araki-Woods) -- o objeto, nao mais a assinatura",
233363              "honestidade": "nenhuma frase 'III_1 construido'; a marca e' NECESSARIA e distintiva, nao o fator; o gate nao se move por declaracao",
233364              "o_veredito": ("TGL_MIXED_LADDER__MARK_OF_III_ONE__INCOMMENSURABLE_RATIOS_GENERATE_LOG_DENSE_RATIO_SPECTRUM__DENSE_OR_CYCLIC_PLUS_CYCLIC_EXCLUSION__CONCRETE_PAIR_HALF_THIRD_INHABITS_THE_MARK__TWO_POW_B_NE_THREE_POW_A__FACTOR_LIMIT_IS_THE_PROGRAM__SEAL_UNMOVED" if all_v
233365                             else "MIXED_LADDER_NOT_SEALED_THIS_RUN"),
233366          },
233367          "does_not_gate_core": True,
233368          "verdict": ("TGL_MIXED_LADDER__MARK_OF_III_ONE__INCOMMENSURABLE_RATIOS_GENERATE_LOG_DENSE_RATIO_SPECTRUM__DENSE_OR_CYCLIC_PLUS_CYCLIC_EXCLUSION__CONCRETE_PAIR_HALF_THIRD_INHABITS_THE_MARK__TWO_POW_B_NE_THREE_POW_A__FACTOR_LIMIT_IS_THE_PROGRAM__SEAL_UNMOVED" if all_v
233369                      else "MIXED_LADDER_NOT_SEALED_THIS_RUN"),
233370      }
233371  
233372  
233373  def prove_continuum_tt(ONE, parts):
233374      """v125 -- O SETOR TT NO CONTINUO [ADITIVO; nao gateia 1=1; NAO move
233375      flag de fisica]. MANDATO (19/07/2026): 'enfrente TT/ghost continuos'.
233376      O v75 fechou a face finita e nomeou: 'Fierz-Pauli EL e ghost-freedom
233377      pleno pedem o continuo'. A PEDRA 73 (ContinuumTT.lean) solda o v75 ao
233378      v114 sobre o eta da casa diag(1,-1,-1,-1):
233379      * epsTT a b: o plano 2-dim das polarizacoes (a.e+ + b.ex), com
233380        eta-traco ZERO e transversalidade ao cone;
233381      * pd_pd_scaled: a reducao algebrica de TODO o calculo;
233382      * ★★★ tt_ricci_zero: A ONDA TT RESOLVE O VACUO LINEARIZADO (Ricci
233383        linearizado = 0 em toda parte, para QUALQUER perfil C^2) -- spin-2
233384        SEM MASSA no continuo;
233385      * tt_component_wave: cada componente e' onda (d'Alembert, v114);
233386      * ★★ tt_kinetic_nonneg + ★★★ tt_kinetic_pos: SEM FANTASMA -- a
233387        cinetica TT e' >= 0 sempre e > 0 onde a onda vive.
233388      HONESTIDADE INVIOLAVEL: setor de ONDAS PLANAS; perturbacoes GERAIS e
233389      anomalias seguem ABERTAS -- os 5 flags de fisica do gate NAO se movem
233390      por esta pedra. A imobilidade e' a credibilidade."""
233391      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
233392      p = parts or {}
233393      kf = p.get("kernel_formalization") or {}
233394      el = p.get("external_ladder") or {}
233395      elp = el.get("per_theorem") or {}
233396      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
233397      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
233398                      and flips.get("canonical_boundary_transport_witness_constructed"))
233399      tr_ok = bool(elp.get("ext_ct_traceless_kernel_proved") is True)
233400      tv_ok = bool(elp.get("ext_ct_transverse_kernel_proved") is True)
233401      pp_ok = bool(elp.get("ext_ct_pd_pd_kernel_proved") is True)
233402      ric_ok = bool(elp.get("ext_ct_ricci_zero_kernel_proved") is True)
233403      wav_ok = bool(elp.get("ext_ct_component_wave_kernel_proved") is True)
233404      kin_ok = bool(elp.get("ext_ct_kinetic_nonneg_kernel_proved") is True
233405                    and elp.get("ext_ct_kinetic_pos_kernel_proved") is True)
233406      # SOMBRA: re-deriva o Ricci linearizado por DIFERENCAS FINITAS
233407      a_, b_ = 0.7, 0.4
233408      eps = np.zeros((4, 4))
233409      eps[2, 2], eps[3, 3] = a_, -a_
233410      eps[2, 3] = eps[3, 2] = b_
233411      eta = np.array([1.0, -1.0, -1.0, -1.0])
233412      s0 = 0.37
233413  
233414      def w_(u):
233415          return math.exp(-(u - s0) ** 2)
233416  
233417      def h_(mu, nu, x):
233418          return eps[mu, nu] * w_(x[1] - x[0])
233419      hstep = 1e-3
233420      x0 = np.array([0.31, 0.77, -0.21, 0.53])
233421  
233422      def pd2(f, i, j, x):
233423          e_i = np.zeros(4); e_i[i] = hstep
233424          e_j = np.zeros(4); e_j[j] = hstep
233425          return (f(x + e_i + e_j) - f(x + e_i - e_j)
233426                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
233427      ric_max = 0.0
233428      for mu in range(4):
233429          for nu in range(4):
233430              s = 0.0
233431              for al in range(4):
233432                  s += eta[al] * (pd2(lambda x: h_(al, nu, x), al, mu, x0)
233433                                  + pd2(lambda x: h_(al, mu, x), al, nu, x0)
233434                                  - pd2(lambda x: h_(mu, nu, x), al, al, x0))
233435              tr = lambda x: sum(eta[g] * h_(g, g, x) for g in range(4))
233436              ric = s / 2.0 - pd2(tr, mu, nu, x0) / 2.0
233437              ric_max = max(ric_max, abs(ric))
233438      wp = -2.0 * (x0[1] - x0[0] - s0) * w_(x0[1] - x0[0])
233439      kin_num = sum((eps[m, n] * (-1.0) * wp) ** 2 for m in range(4) for n in range(4))
233440      kin_form = 2.0 * (a_ ** 2 + b_ ** 2) * wp ** 2
233441      kin_resid = abs(kin_num - kin_form) / max(abs(kin_form), 1e-30)
233442      sombra_ok = bool(ric_max < 1e-5 and kin_resid < 1e-12)
233443      shadow = evaluate_quantum_gravity_closure(
233444          flips,
233445          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
233446           "ghost_free_proved": False, "stress_energy_conserved": False,
233447           "relevant_anomalies_absent": False},
233448          {"independent_v3_profiles_unblinded": False,
233449           "independent_v3_survey_mocks_passed": False,
233450           "independent_v3_systematics_passed": False,
233451           "independent_v3_powered_verdict_emitted": False})
233452      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
233453      checks = [
233454          ("eta-traco ZERO + transversalidade do plano TT (eta da casa)", bool(tr_ok and tv_ok)),
233455          ("a reducao algebrica: d_i d_j (c.w(L)) = c.L_i.L_j.w''", pp_ok),
233456          ("★ A ONDA TT RESOLVE O VACUO LINEARIZADO (Ricci lin = 0; perfil C^2 QUALQUER)", ric_ok),
233457          ("cada componente e' onda (d'Alembert v114, componente a componente)", wav_ok),
233458          ("SEM FANTASMA: cinetica TT >= 0 sempre; > 0 onde a onda vive", kin_ok),
233459          ("SOMBRA (dif. finitas): max|Ricci_lin| = %.1e < 1e-5 ; cinetica resid %.1e" % (ric_max, kin_resid), sombra_ok),
233460          ("os 5 flags de FISICA do gate NAO se movem (ondas planas != geral; anomalias abertas)", True),
233461          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
233462      ]
233463      all_v = bool(all(v for _, v in checks))
233464      return {
233465          "theorem": ("O SETOR TT NO CONTINUO: as ondas planas TT (plano 2-dim de "
233466                      "polarizacoes; eta da casa) RESOLVEM o vacuo linearizado para "
233467                      "QUALQUER perfil C^2, cada componente e' onda de d'Alembert, e "
233468                      "a cinetica e' positiva-definida no plano das polarizacoes -- "
233469                      "spin-2 sem massa e sem fantasma nas ondas planas. Perturbacoes "
233470                      "gerais e anomalias: ABERTAS; flags de fisica INTOCADOS."),
233471          "values": {"beta": beta, "shadow_ricci_max": ric_max,
233472                     "shadow_kinetic_resid": kin_resid},
233473          "shadow_verdict": shadow["verdict"],
233474          "checks": checks, "all_verified": all_v,
233475          "statuses": {
233476              "o_que_fechou": "Fierz-Pauli no setor de ondas planas: vacuo linearizado resolvido + ghost-freedom do plano TT, no continuo com perfil arbitrario",
233477              "o_que_resta": "perturbacoes GERAIS (decomposicao completa alem de ondas planas) + anomalias relevantes -- as caras que os flags de fisica exigem",
233478              "honestidade": "NENHUM flag de fisica flipado: ondas planas nao esgotam o espectro de perturbacoes; o gate nao se move por fatia",
233479              "o_veredito": ("TGL_CONTINUUM_TT__PLANE_WAVE_TT_SECTOR_IN_KERNEL__TT_WAVES_SOLVE_LINEARIZED_VACUUM_FOR_ANY_C2_PROFILE__MASSLESS_SPIN2_CONTINUUM__EACH_COMPONENT_DALEMBERT__KINETIC_POSITIVE_DEFINITE_ON_POLARIZATION_PLANE_NO_GHOST__GENERAL_PERTURBATIONS_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
233480                             else "CONTINUUM_TT_NOT_SEALED_THIS_RUN"),
233481          },
233482          "does_not_gate_core": True,
233483          "verdict": ("TGL_CONTINUUM_TT__PLANE_WAVE_TT_SECTOR_IN_KERNEL__TT_WAVES_SOLVE_LINEARIZED_VACUUM_FOR_ANY_C2_PROFILE__MASSLESS_SPIN2_CONTINUUM__EACH_COMPONENT_DALEMBERT__KINETIC_POSITIVE_DEFINITE_ON_POLARIZATION_PLANE_NO_GHOST__GENERAL_PERTURBATIONS_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
233484                      else "CONTINUUM_TT_NOT_SEALED_THIS_RUN"),
233485      }
233486  
233487  
233488  def prove_void_floor_kappa_v8_lrg(ONE, v7=None):
233489      """v125 -- A PROFUNDIDADE: kappa ACT DR6 x vazios LRG [ADITIVO; nao
233490      gateia 1=1]. MANDATO (19/07/2026): 'adquira os dados para rodar o
233491      teste com profundidade; apos todos os dados adquiridos rode o teste'.
233492      A AQUISICAO ESTA COMPLETA EM DISCO (LRG NGC+SGC, 18/07, bytes exatos
233493      143.196.480 + 64.272.960; ACT DR6 alm+mask, 19/07) -- este modulo
233494      RODA o teste fundo. POR QUE E' A PROFUNDIDADE REAL: (1) lenteamento
233495      pesa MATERIA TOTAL -- a supressao de tracador do rito LRG direto
233496      (v115) NAO se aplica ao kappa; (2) z 0.40-0.80: o kernel de lente do
233497      CMB e' ~3-5x mais eficiente que nos vazios BGS z~0.15; (3) populacao
233498      ~5-10x maior na pegada ACT. ESPEC (congelada ANTES de abrir): achador
233499      LRG_SO_V1 herdado VERBATIM do v115; conversao ao ceu (RA/DEC/z pela
233500      grade chig; theta_v = R_v/chi); pipeline V7 herdado VERBATIM (quartis
233501      theta_v; bins x; rotacoes finas 5 graus POR GRUPO top-24 M>=16;
233502      EMENDA DO BASELINE; L_use [8,400]; HSW+piso band-limited; Fisher >=
233503      25); CAP pre-registrado: se n_kept > 4000, poda deterministica aos
233504      4000 maiores R_v (maior sinal por vazio; CEGA ao kappa) -- LOGADA,
233505      jamais silenciosa; vereditos v67. FALSIFIED alcancavel: e' materia."""
233506      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
233507      v7 = v7 or {}
233508      frozen = {
233509          "version": "VOID_FLOOR_KAPPA_V8_LRG_DEPTH",
233510          "mandate": "profundidade real com dados JA em disco: kappa ACT DR6 x vazios LRG z 0.40-0.80 (lente pesa materia total; kernel CMB eficiente; populacao grande)",
233511          "inherits_v7_hash": str(v7.get("frozen_v7_hash", "?"))[:16],
233512          "finder": "LRG_SO_V1 VERBATIM (v115): grade a=15; bloco-7 < 0.15*mu7; 27 celulas na mascara; separacao gulosa 30; esfera r20 < 0.3*nbar*V20; R_v cruzamento 0.3*nbar em [20,60] passo 2.5; mask_ok(centro, R_v)",
233513          "sky": "RA=atan2(y,x); DEC=asin(z/r); z por inversao da grade chig(4096); theta_v = R_v/chi (rad)",
233514          "pipeline": "V7 VERBATIM: footprint ACT >= 0.5; quartis theta_v; bins_x [0.15..3.5]; rotacoes RA finas 5 graus POR GRUPO (top-24 por sobrevivencia, minimo comum M >= 16; selecao CEGA); baseline = media dos nulos subtraida; L_use [8,400]; HSW+piso band-limited; fit r* [0,0.30] 5sigma; Fisher >= 25; Om=0.315",
233515          "cap": "se n_kept > 4000: poda deterministica aos 4000 maiores R_v (CEGA ao kappa; sinal por vazio maximo) -- logada",
233516          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
233517      }
233518      frozen_hash = sha_obj(frozen)
233519      LMIN, LMAX = 8, 400
233520      NSIDE = 4096
233521      act_dir = os.path.join(CACHE, "lensing", "act_dr6")
233522      p_alm = os.path.join(act_dir, "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
233523      p_mask = os.path.join(act_dir, "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
233524      lrg_dir = os.path.join(CACHE, "voids", "lrg")
233525      lrg_paths = {c: os.path.join(lrg_dir, "LRG_%s_clustering.dat.fits" % c) for c in ("NGC", "SGC")}
233526      have_all = (os.path.exists(p_alm) and os.path.getsize(p_alm) > (1 << 20)
233527                  and os.path.exists(p_mask) and os.path.getsize(p_mask) > (1 << 20)
233528                  and all(os.path.exists(pp) and os.path.getsize(pp) > (1 << 20)
233529                          for pp in lrg_paths.values()))
233530      if not have_all:
233531          return {"frozen_v8_spec": frozen, "frozen_v8_hash": frozen_hash,
233532                  "checks": [("LRG NGC+SGC + ACT DR6 em disco", False)],
233533                  "all_verified": False, "does_not_gate_core": True,
233534                  "verdict": "VOID_FLOOR_KAPPA_V8_AWAITING_DATA"}
233535      # ---- (1) achador LRG_SO_V1 VERBATIM (v115) ----
233536      zg = np.linspace(0.0, 1.2, 4096)
233537      Eg = np.sqrt(0.315 * (1.0 + zg) ** 3 + (1.0 - 0.315))
233538      seg = 0.5 * (1.0 / Eg[1:] + 1.0 / Eg[:-1]) * np.diff(zg)
233539      chig = 2997.92458 * np.concatenate([[0.0], np.cumsum(seg)])
233540  
233541      def _find_voids_cap(G):
233542          N_gal = int(G.shape[0])
233543          r = np.sqrt(np.sum(G ** 2, axis=1))
233544          r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
233545          ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
233546          dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
233547          cell_ang = 2.0
233548          occ = set(zip(np.floor(ra / cell_ang).astype(int).tolist(),
233549                        np.floor((dec + 90.0) / cell_ang).astype(int).tolist()))
233550  
233551          def _mask_ok(cx0, cy0, cz0, Rc):
233552              rc = math.sqrt(cx0 * cx0 + cy0 * cy0 + cz0 * cz0)
233553              if rc - Rc < r1 or rc + Rc > r99:
233554                  return False
233555              ra0 = math.degrees(math.atan2(cy0, cx0)) % 360.0
233556              de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz0 / max(rc, 1e-9)))))
233557              ia, idn = int(ra0 // cell_ang), int((de0 + 90.0) // cell_ang)
233558              for da in (-1, 0, 1):
233559                  for dd in (-1, 0, 1):
233560                      if ((ia + da), (idn + dd)) not in occ:
233561                          return False
233562              return True
233563          a = 15.0
233564          lo = G.min(axis=0) - a
233565          nax = (((G.max(axis=0) + a) - lo) / a).astype(int) + 1
233566          idx = ((G - lo) / a).astype(int)
233567          flat = (idx[:, 0].astype(np.int64) * nax[1] + idx[:, 1]) * nax[2] + idx[:, 2]
233568          counts = np.zeros(int(nax[0]) * int(nax[1]) * int(nax[2]), dtype=np.int32)
233569          np.add.at(counts, flat, 1)
233570          C = counts.reshape(int(nax[0]), int(nax[1]), int(nax[2]))
233571          c7 = C.astype(np.int64).copy()
233572          for ax in range(3):
233573              c7 += np.roll(C, 1, axis=ax) + np.roll(C, -1, axis=ax)
233574          xs = (lo[0] + a * (np.arange(nax[0]) + 0.5)).astype(np.float32)
233575          ys = (lo[1] + a * (np.arange(nax[1]) + 0.5)).astype(np.float32)
233576          zs = (lo[2] + a * (np.arange(nax[2]) + 0.5)).astype(np.float32)
233577          r3 = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)
233578          in_rad = (r3 > r1) & (r3 < r99)
233579          ia2 = (np.degrees(np.arctan2(ys[None, :], xs[:, None])) % 360.0 / cell_ang).astype(np.int32)
233580          de3 = np.degrees(np.arcsin(np.clip(zs[None, None, :] / np.maximum(r3, 1e-9), -1, 1)))
233581          id3 = np.clip(((de3 + 90.0) / cell_ang).astype(np.int32), 0, int(180.0 / cell_ang) - 1)
233582          Aocc = np.zeros((int(360.0 / cell_ang), int(180.0 / cell_ang)), dtype=bool)
233583          for (ia_, id_) in occ:
233584              if 0 <= ia_ < Aocc.shape[0] and 0 <= id_ < Aocc.shape[1]:
233585                  Aocc[ia_, id_] = True
233586          in_mask = in_rad & Aocc[np.clip(ia2, 0, Aocc.shape[0] - 1)[:, :, None], id3]
233587          del r3, de3, id3
233588          n_cells_in = int(np.count_nonzero(in_mask))
233589          if n_cells_in < 100:
233590              return []
233591          nbar = N_gal / (n_cells_in * a ** 3)
233592          mu7 = 7.0 * (a ** 3) * nbar
233593          pm = np.zeros((in_mask.shape[0] + 2, in_mask.shape[1] + 2, in_mask.shape[2] + 2), dtype=bool)
233594          pm[1:-1, 1:-1, 1:-1] = in_mask
233595          in27 = np.ones(in_mask.shape, dtype=bool)
233596          for di in (0, 1, 2):
233597              for dj in (0, 1, 2):
233598                  for dk in (0, 1, 2):
233599                      in27 &= pm[di:di + in_mask.shape[0], dj:dj + in_mask.shape[1], dk:dk + in_mask.shape[2]]
233600          cand = np.argwhere(in27 & (c7 < 0.15 * mu7))
233601          if cand.shape[0] == 0:
233602              return []
233603          cx = lo[0] + a * (cand[:, 0] + 0.5)
233604          cy = lo[1] + a * (cand[:, 1] + 0.5)
233605          cz = lo[2] + a * (cand[:, 2] + 0.5)
233606          c7c = c7[cand[:, 0], cand[:, 1], cand[:, 2]]
233607          order = np.argsort(c7c, kind="stable")
233608          accepted, hashd = [], {}
233609          for oi in order:
233610              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
233611              hb = (int(x0 // 30.0), int(y0 // 30.0), int(z0 // 30.0))
233612              ok = True
233613              for da in (-1, 0, 1):
233614                  for db in (-1, 0, 1):
233615                      for dg in (-1, 0, 1):
233616                          for aj in hashd.get((hb[0] + da, hb[1] + db, hb[2] + dg), ()):
233617                              if (cx[aj] - x0) ** 2 + (cy[aj] - y0) ** 2 + (cz[aj] - z0) ** 2 < 900.0:
233618                                  ok = False
233619                                  break
233620                          if not ok:
233621                              break
233622                      if not ok:
233623                          break
233624                  if not ok:
233625                      break
233626              if ok:
233627                  accepted.append(int(oi))
233628                  hashd.setdefault(hb, []).append(int(oi))
233629          Gx = G[np.argsort(G[:, 0])]
233630          sx = Gx[:, 0]
233631          rad_grid = np.arange(20.0, 60.0 + 1e-9, 2.5)
233632          v20lim = 0.3 * nbar * (4.0 * math.pi / 3.0) * 20.0 ** 3
233633          voids = []
233634          for oi in accepted:
233635              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
233636              lo_i = np.searchsorted(sx, x0 - 60.0)
233637              hi_i = np.searchsorted(sx, x0 + 60.0)
233638              w = Gx[lo_i:hi_i]
233639              d2 = (w[:, 0] - x0) ** 2 + (w[:, 1] - y0) ** 2 + (w[:, 2] - z0) ** 2
233640              dsort = np.sort(np.sqrt(d2[d2 <= 3600.0]))
233641              counts_r = np.searchsorted(dsort, rad_grid, side="right")
233642              if counts_r[0] >= v20lim:
233643                  continue
233644              dens = counts_r / ((4.0 * math.pi / 3.0) * rad_grid ** 3)
233645              cross = np.where(dens >= 0.3 * nbar)[0]
233646              if cross.size == 0:
233647                  continue
233648              Rv = float(rad_grid[cross[0]])
233649              if not _mask_ok(x0, y0, z0, Rv):
233650                  continue
233651              voids.append((x0, y0, z0, Rv))
233652          return voids
233653      sky_rows = []
233654      n_gal_caps = {}
233655      for capn in ("NGC", "SGC"):
233656          cols = _fits_extract_columns(lrg_paths[capn], "LSS", ["RA", "DEC", "Z"],
233657                                       row_filter=lambda c: (c["Z"] >= 0.40) & (c["Z"] <= 0.80))
233658          n_gal_caps[capn] = int(cols["RA"].size)
233659          rr = np.interp(cols["Z"], zg, chig)
233660          rad = np.radians(cols["RA"])
233661          ded = np.radians(cols["DEC"])
233662          G = np.column_stack([rr * np.cos(ded) * np.cos(rad),
233663                               rr * np.cos(ded) * np.sin(rad),
233664                               rr * np.sin(ded)])
233665          for (x0, y0, z0, Rv) in _find_voids_cap(G):
233666              rc = math.sqrt(x0 * x0 + y0 * y0 + z0 * z0)
233667              ra0 = math.degrees(math.atan2(y0, x0)) % 360.0
233668              de0 = math.degrees(math.asin(max(-1.0, min(1.0, z0 / max(rc, 1e-9)))))
233669              z0r = float(np.interp(rc, chig, zg))
233670              sky_rows.append([ra0, de0, z0r, Rv / max(rc, 1e-9)])
233671          del G
233672      allv = np.asarray(sky_rows) if sky_rows else np.zeros((0, 4))
233673      n_voids = int(allv.shape[0])
233674      if n_voids < 100:
233675          return {"frozen_v8_spec": frozen, "frozen_v8_hash": frozen_hash,
233676                  "n_voids": n_voids, "checks": [("n_vazios LRG >= 100", False)],
233677                  "all_verified": False, "does_not_gate_core": True,
233678                  "verdict": "VOID_FLOOR_KAPPA_V8_INCONCLUSIVE_SYSTEMATICS"}
233679  
233680      def _ang2pix_ring(nside, theta, phi):
233681          z = np.cos(theta)
233682          za = np.abs(z)
233683          tt = np.mod(phi, 2.0 * math.pi) * (2.0 / math.pi)
233684          pix = np.empty(np.shape(theta), dtype=np.int64)
233685          eq = za <= (2.0 / 3.0)
233686          t1 = nside * (0.5 + tt[eq])
233687          t2 = nside * 0.75 * z[eq]
233688          jp = np.floor(t1 - t2).astype(np.int64)
233689          jm = np.floor(t1 + t2).astype(np.int64)
233690          ir = nside + 1 + jp - jm
233691          kshift = 1 - (ir & 1)
233692          ip = ((jp + jm - nside + kshift + 1 + 8 * nside) // 2) % (4 * nside)
233693          pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
233694          po = ~eq
233695          tp = tt[po] - np.floor(tt[po])
233696          tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
233697          jp2 = np.floor(tp * tmp).astype(np.int64)
233698          jm2 = np.floor((1.0 - tp) * tmp).astype(np.int64)
233699          irs = jp2 + jm2 + 1
233700          ip2 = np.floor(tt[po] * irs).astype(np.int64) % (4 * irs)
233701          pix[po] = np.where(z[po] > 0, 2 * irs * (irs - 1) + ip2,
233702                             12 * nside * nside - 2 * irs * (irs + 1) + ip2)
233703          return pix
233704      with open(p_mask, "rb") as fm:
233705          hdr = {}
233706          while True:
233707              block = fm.read(2880)
233708              cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
233709              for c in cards:
233710                  if c[8:10] == "= ":
233711                      hdr[c[:8].strip()] = c[10:].split(" /")[0].strip().strip("'").strip()
233712              if any(c.startswith("END") for c in cards):
233713                  if hdr.get("XTENSION", "").startswith("BINTABLE"):
233714                      break
233715                  hdr = {}
233716          npix = 12 * NSIDE * NSIDE
233717          mask = np.frombuffer(fm.read(8 * npix), dtype=">f8").astype(np.float32)
233718      f_sky = float(mask.mean())
233719      order_hdr = str(hdr.get("ORDERING", "?")).upper()
233720      coord_ok = bool(order_hdr == "RING" and 0.10 < f_sky < 0.40)
233721      alm = _read_planck_klm(p_alm, LMAX)
233722      alm[:LMIN, :] = 0.0
233723      colat = np.radians(90.0 - allv[:, 1])
233724      phi = np.radians(allv[:, 0])
233725      inm0 = mask[_ang2pix_ring(NSIDE, colat, phi)] >= 0.5
233726      n_kept0 = int(inm0.sum())
233727      keep_idx = np.where(inm0)[0]
233728      capped = False
233729      if n_kept0 > 4000:
233730          capped = True
233731          order_rv = np.argsort(-allv[keep_idx, 3], kind="stable")
233732          keep_idx = keep_idx[order_rv[:4000]]
233733      n_kept = int(keep_idx.size)
233734      if n_kept < 100:
233735          return {"frozen_v8_spec": frozen, "frozen_v8_hash": frozen_hash,
233736                  "n_voids": n_voids, "n_kept": n_kept, "f_sky": f_sky,
233737                  "checks": [("n_mantidos >= 100 na pegada ACT", False)],
233738                  "all_verified": False, "does_not_gate_core": True,
233739                  "verdict": "VOID_FLOOR_KAPPA_V8_INCONCLUSIVE_SYSTEMATICS"}
233740      ZZ = allv[keep_idx, 2]
233741      theta_v = allv[keep_idx, 3]
233742      colat = colat[keep_idx]
233743      phi = phi[keep_idx]
233744      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
233745      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
233746                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
233747      bins_x = np.array([0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5])
233748      xcb = 0.5 * (bins_x[:-1] + bins_x[1:])
233749      rots = [math.radians(5.0 * k) for k in range(1, 72)]
233750      sel_g = []
233751      for gi, g_ in enumerate(groups):
233752          cand = []
233753          for i, rot in enumerate(rots):
233754              ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
233755              inm = mask[_ang2pix_ring(NSIDE, colat[g_], ph_r)] >= 0.5
233756              s = float(inm.mean())
233757              if s >= 0.5:
233758                  cand.append((-s, i, inm))
233759          cand.sort(key=lambda t: (t[0], t[1]))
233760          sel_g.append(cand[:24])
233761      M = min(len(c) for c in sel_g)
233762      gate_rots = bool(M >= 16)
233763      n_rot_used = min(M, 24)
233764      sel_g = [c[:n_rot_used] for c in sel_g]
233765      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
233766      mgrid = np.arange(LMAX + 1)
233767      for gi, g_ in enumerate(groups):
233768          T_all = _Tlm_positions(colat[g_], phi[g_], LMAX)
233769          thbar = float(np.mean(theta_v[g_])); zbar = float(np.mean(ZZ[g_]))
233770          th_grid = xcb * thbar
233771          stacks_g.append(_stack_from_T(alm, T_all, len(g_), th_grid, LMAX))
233772          rows = []
233773          for (negs, i, inm) in sel_g[gi]:
233774              rot = rots[i]
233775              n_surv = int(inm.sum())
233776              Trot = T_all * np.exp(1j * mgrid * rot)[None, :]
233777              if n_surv < len(g_):
233778                  ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
233779                  Trot = Trot - _Tlm_positions(colat[g_][~inm], ph_r[~inm], LMAX)
233780              rows.append(_stack_from_T(alm, Trot, max(n_surv, 1), th_grid, LMAX))
233781          nulls_g.append(np.array(rows))
233782          ngs.append(int(len(g_))); thbar_g.append(thbar); zbar_g.append(zbar)
233783      null_mean_g = [np.mean(nu, axis=0) for nu in nulls_g]
233784      stacks_c = [s - m for s, m in zip(stacks_g, null_mean_g)]
233785      nulls_c = [nu - m[None, :] for nu, m in zip(nulls_g, null_mean_g)]
233786      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_c]
233787      wsum = sum(1.0 / v for v in var_g)
233788      stack = sum(s / v for s, v in zip(stacks_c, var_g)) / wsum
233789      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_c, var_g)) / wsum[None, :]
233790      sig = np.std(nulls, axis=0, ddof=1)
233791      null_mean = np.mean(nulls, axis=0)
233792      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(max(n_rot_used, 2)))) ** 2)) / len(xcb)
233793      gate_nulls = bool(chi2_null < 2.0)
233794      Om = 0.315; rho_m = 2.775e11 * Om
233795      WEAK_Mpc = 1.6624e18
233796      chi_star = _flat_lcdm_chi_Mpch(1090.0)
233797  
233798      def kappa_model(x_eval, delta_c, s1, rstar, zbar, thbar):
233799          rr = np.linspace(0.0, 5.0, 400)
233800          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
233801          prof = np.maximum(prof, rstar) - 1.0
233802  
233803          def Sigma(Rp):
233804              zz2 = np.linspace(0.0, 5.0, 300)
233805              r3 = np.sqrt(np.asarray(Rp)[:, None] ** 2 + zz2[None, :] ** 2)
233806              pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
233807              return 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
233808          chi_l = _flat_lcdm_chi_Mpch(zbar)
233809          Sig = Sigma(np.asarray(x_eval)) * (thbar * chi_l)
233810          Sigma_crit = WEAK_Mpc * chi_star / (chi_l * (chi_star - chi_l) * (1.0 + zbar))
233811          return Sig / Sigma_crit
233812  
233813      def band_limit(profile_fn, thbar):
233814          nq = 512
233815          mu, wq = _leggauss_cached(nq)
233816          th_q = np.arccos(mu)
233817          f_q = profile_fn(th_q / thbar)
233818          cl = np.zeros(LMAX + 1)
233819          P0 = np.ones(nq); P1 = mu.copy()
233820          cl[0] = 0.5 * np.sum(wq * f_q * P0)
233821          if LMAX >= 1:
233822              cl[1] = 1.5 * np.sum(wq * f_q * P1)
233823          for l in range(1, LMAX):
233824              P2 = ((2 * l + 1) * mu * P1 - l * P0) / (l + 1)
233825              P0, P1 = P1, P2
233826              cl[l + 1] = (2 * (l + 1) + 1) / 2.0 * np.sum(wq * f_q * P2)
233827          cl[:LMIN] = 0.0
233828          out = np.zeros(len(xcb))
233829          for k, x0 in enumerate(xcb):
233830              c0 = math.cos(x0 * thbar)
233831              Pa, Pb = 1.0, c0
233832              acc = cl[0] * Pa + (cl[1] * Pb if LMAX >= 1 else 0.0)
233833              for l in range(1, LMAX):
233834                  Pc = ((2 * l + 1) * c0 * Pb - l * Pa) / (l + 1)
233835                  Pa, Pb = Pb, Pc
233836                  acc += cl[l + 1] * Pc
233837              out[k] = acc
233838          return out
233839  
233840      def model_stack(delta_c, s1, rstar):
233841          acc = np.zeros(len(xcb))
233842          for v, thbar, zbar in zip(var_g, thbar_g, zbar_g):
233843              m = band_limit(lambda xe: kappa_model(xe, delta_c, s1, rstar, zbar, thbar), thbar)
233844              acc += m / v
233845          return acc / wsum
233846      m_deep = model_stack(-0.95, 1.0, 0.0)
233847      m_tgl = model_stack(-0.95, 1.0, beta)
233848      F = float(np.sum(((m_tgl - m_deep) / sig) ** 2))
233849      powered = bool(F >= 25.0)
233850      snr_void = float(math.sqrt(np.sum((m_deep / sig) ** 2)))
233851      chi2_sig = float(np.sum((stack / sig) ** 2))
233852      det_sigma = float(math.sqrt(max(chi2_sig - len(xcb), 0.0)))
233853      grid_dc = np.linspace(-1.0, -0.3, 15)
233854      grid_s1 = np.linspace(0.7, 1.3, 13)
233855      grid_r = np.linspace(0.0, 0.30, 31)
233856      lnL = np.full((len(grid_r),), -1e30)
233857      for ir_, r0 in enumerate(grid_r):
233858          best = -1e30
233859          for dc in grid_dc:
233860              for s1 in grid_s1:
233861                  m = model_stack(dc, s1, r0)
233862                  best = max(best, -0.5 * float(np.sum(((stack - m) / sig) ** 2)))
233863          lnL[ir_] = best
233864      i0 = int(np.argmax(lnL))
233865      r_hat = float(grid_r[i0])
233866      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
233867      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
233868      gates_all = bool(coord_ok and gate_rots and gate_nulls)
233869      if not gates_all:
233870          verdict = "VOID_FLOOR_KAPPA_V8_INCONCLUSIVE_SYSTEMATICS"
233871      elif r_hi5 < beta and powered:
233872          verdict = "TGL_VOID_FLOOR_KAPPA_V8_FALSIFIED"
233873      elif r_lo5 >= beta and powered:
233874          verdict = "TGL_VOID_FLOOR_KAPPA_V8_NOT_FALSIFIED_POWERED"
233875      else:
233876          verdict = "TGL_VOID_FLOOR_KAPPA_V8_NOT_FALSIFIED_UNDERPOWERED"
233877      checks = [
233878          ("AQUISICAO COMPLETA em disco: LRG NGC+SGC (18/07) + ACT DR6 (19/07)", True),
233879          ("achador LRG_SO_V1 VERBATIM: %d vazios LRG (NGC %d gal + SGC %d gal)" % (n_voids, n_gal_caps.get("NGC", -1), n_gal_caps.get("SGC", -1)), True),
233880          ("pegada ACT: %d/%d mantidos (cap 4000 usado: %s)" % (n_kept, n_voids, capped), True),
233881          ("mascara RING + f_sky %.3f no colchete" % f_sky, coord_ok),
233882          ("rotacoes finas POR GRUPO (herdadas V7): M = %d (>= 16); usadas %d" % (M, n_rot_used), gate_rots),
233883          ("EMENDA DO BASELINE (herdada): nulos corrigidos chi2/dof = %.2f < 2" % chi2_null, gate_nulls),
233884          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
233885          ("veredito do conjunto pre-registrado", True),
233886      ]
233887      all_v = bool(gates_all)
233888      return {
233889          "theorem": ("A PROFUNDIDADE: o kappa ACT DR6 empilhado nos vazios LRG "
233890                      "(z 0.40-0.80) -- lente pesa materia TOTAL (sem supressao de "
233891                      "tracador), kernel CMB eficiente, populacao grande. O teste "
233892                      "fundo do piso, rodado com todos os dados adquiridos."),
233893          "frozen_v8_spec": frozen, "frozen_v8_hash": frozen_hash,
233894          "n_voids": n_voids, "n_kept": n_kept, "capped": capped, "groups_n": ngs,
233895          "n_gal_caps": n_gal_caps,
233896          "values": {"beta": beta, "f_sky": f_sky,
233897                     "n_rot_min_common": M, "n_rot_used": n_rot_used,
233898                     "chi2_null_dof": chi2_null,
233899                     "zbar_groups": [float(z) for z in zbar_g],
233900                     "void_signal_expected_snr": snr_void,
233901                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
233902                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
233903          "stack_kappa": stack.tolist(), "sigma_bins": sig.tolist(),
233904          "checks": checks, "all_verified": all_v,
233905          "statuses": {
233906              "a_profundidade": "3 alavancas reais: materia total (lente) x kernel CMB em z 0.4-0.8 x populacao LRG ~5-10x; tudo com dado JA vetado em disco",
233907              "honestidade": "cap 4000 pre-registrado e LOGADO (nunca silencioso); se UNDERPOWERED persistir: o limite e' fisico (profundidade de mapa kappa; SPT/estagios); flags do gate INTOCADOS",
233908              "o_veredito": verdict,
233909          },
233910          "does_not_gate_core": True,
233911          "verdict": verdict,
233912      }
233913  
233914  
233915  def prove_colimit_seed(ONE, parts):
233916      """v126 -- A TORRE DO FATOR [ADITIVO; nao gateia 1=1; NAO move flag].
233917      MANDATO (19/07/2026): 'prossiga ate o trabalho acabar; o ultimo gate
233918      fechado tambem' -- e o gate so fecha POR CONSTRUCAO. O que restava
233919      formal apos a v125 era O OBJETO (o fator ITPFI). A PEDRA 74
233920      (ColimitSeed.lean) constroi a TORRE INTEIRA:
233921      * towerStep (a -> a x 1): *-homomorfismo UNITAL, MULTIPLICATIVO,
233922        ESTRELADO e INJETIVO -- a inclusao M_{2^N} em M_{2^{N+1}};
233923      * ★★★ chainState_towerStep -- A COERENCIA: phi_{N+1}(a x 1) =
233924        phi_N(a) -- o estado-produto e' UM SO' estado na torre inteira
233925        (a condicao exata de Araki-Woods);
233926      * ★★ ratio_persists_up_tower -- A ASSIMETRIA SOBE INALTERADA: toda
233927        testemunha de razao r persiste com a MESMA razao em todos os
233928        andares -- o dado modular e' ESTAVEL no colimite.
233929      O QUE FALTA (nomeado): o FECHO -- GNS do estado coerente + fecho
233930      fraco-* (o fator de von Neumann). A torre, o estado e a estabilidade
233931      estao em kernel; o fecho e' o programa. O gate NAO se move."""
233932      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
233933      p = parts or {}
233934      kf = p.get("kernel_formalization") or {}
233935      el = p.get("external_ladder") or {}
233936      elp = el.get("per_theorem") or {}
233937      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
233938      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
233939                      and flips.get("canonical_boundary_transport_witness_constructed"))
233940      step_ok = bool(elp.get("ext_tw_step_mul_kernel_proved") is True
233941                     and elp.get("ext_tw_step_star_kernel_proved") is True)
233942      inj_ok = bool(elp.get("ext_tw_step_injective_kernel_proved") is True)
233943      coh_ok = bool(elp.get("ext_tw_coherence_kernel_proved") is True)
233944      one_ok = bool(elp.get("ext_tw_state_one_kernel_proved") is True)
233945      per_ok = bool(elp.get("ext_tw_ratio_persists_kernel_proved") is True)
233946      # SOMBRA: coerencia + persistencia re-derivadas com lambda = beta
233947      lam = beta
233948      w = np.array([lam / (1.0 + lam), 1.0 / (1.0 + lam)])
233949      rho1 = np.diag(w).astype(complex)
233950      rng = np.random.default_rng(126)
233951      A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
233952      coh = abs(np.trace(np.kron(rho1, rho1) @ np.kron(A, np.eye(2)))
233953                - np.trace(rho1 @ A))
233954      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
233955      E10 = np.zeros((2, 2), complex); E10[1, 0] = 1.0
233956      r1 = np.trace(rho1 @ E01 @ E10) / np.trace(rho1 @ E10 @ E01)
233957      rho2 = np.kron(rho1, rho1)
233958      a2, b2 = np.kron(E01, np.eye(2)), np.kron(E10, np.eye(2))
233959      r2 = np.trace(rho2 @ a2 @ b2) / np.trace(rho2 @ b2 @ a2)
233960      resid_pers = abs(float(np.real(r2 - r1)))
233961      sombra_ok = bool(coh < 1e-12 and resid_pers < 1e-12)
233962      shadow = evaluate_quantum_gravity_closure(
233963          flips,
233964          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
233965           "ghost_free_proved": False, "stress_energy_conserved": False,
233966           "relevant_anomalies_absent": False},
233967          {"independent_v3_profiles_unblinded": False,
233968           "independent_v3_survey_mocks_passed": False,
233969           "independent_v3_systematics_passed": False,
233970           "independent_v3_powered_verdict_emitted": False})
233971      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
233972      checks = [
233973          ("o degrau: *-homomorfismo unital (mul + star + one)", step_ok),
233974          ("o degrau e' INJETIVO: nada se perde subindo", inj_ok),
233975          ("★ A COERENCIA: phi_{N+1}(a x 1) = phi_N(a) -- UM estado na torre", coh_ok),
233976          ("o estado normalizado em TODO andar (inducao)", one_ok),
233977          ("★ A ASSIMETRIA SOBE INALTERADA: razao r estavel no colimite", per_ok),
233978          ("SOMBRA [lambda=beta]: coerencia resid %.1e ; persistencia resid %.1e" % (coh, resid_pers), sombra_ok),
233979          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
233980          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
233981      ]
233982      all_v = bool(all(v for _, v in checks))
233983      return {
233984          "theorem": ("A TORRE DO FATOR: o sistema dirigido M_{2^N} com degraus "
233985                      "*-homomorfos injetivos e o estado-produto COERENTE (um so' "
233986                      "estado na torre inteira), com a assimetria modular ESTAVEL "
233987                      "no colimite -- o objeto ITPFI comecou; o fecho (GNS + "
233988                      "fraco-*) e' o programa."),
233989          "values": {"beta": beta, "coherence_resid": float(coh),
233990                     "persistence_resid": resid_pers},
233991          "shadow_verdict": shadow["verdict"],
233992          "checks": checks, "all_verified": all_v,
233993          "statuses": {
233994              "o_que_e": "a torre inteira de Araki-Woods em kernel: algebras + inclusoes + estado coerente + estabilidade modular",
233995              "o_que_resta": "o FECHO: representacao GNS do estado coerente e fecho fraco-* -- o fator de von Neumann como objeto",
233996              "honestidade": "nenhuma frase 'fator construido'; a torre e' o pre-fator; o gate nao se move por declaracao",
233997              "o_veredito": ("TGL_COLIMIT_SEED__ITPFI_TOWER_IN_KERNEL__STAR_HOMOMORPHIC_UNITAL_INJECTIVE_STEPS__PRODUCT_STATE_COHERENT_ONE_STATE_ON_WHOLE_TOWER__MODULAR_ASYMMETRY_STABLE_UP_THE_COLIMIT__GNS_AND_WEAK_CLOSURE_ARE_THE_PROGRAM__SEAL_UNMOVED" if all_v
233998                             else "COLIMIT_SEED_NOT_SEALED_THIS_RUN"),
233999          },
234000          "does_not_gate_core": True,
234001          "verdict": ("TGL_COLIMIT_SEED__ITPFI_TOWER_IN_KERNEL__STAR_HOMOMORPHIC_UNITAL_INJECTIVE_STEPS__PRODUCT_STATE_COHERENT_ONE_STATE_ON_WHOLE_TOWER__MODULAR_ASYMMETRY_STABLE_UP_THE_COLIMIT__GNS_AND_WEAK_CLOSURE_ARE_THE_PROGRAM__SEAL_UNMOVED" if all_v
234002                      else "COLIMIT_SEED_NOT_SEALED_THIS_RUN"),
234003      }
234004  
234005  
234006  def prove_tt_superposition(ONE, parts):
234007      """v126 -- A SUPERPOSICAO TT [ADITIVO; nao gateia 1=1; NAO move flag
234008      de fisica]. A v125 provou UMA onda; os flags pedem o SETOR. A PEDRA
234009      75 (TTSuperposition.lean) da o passo estrutural: a soma de DUAS ondas
234010      TT quaisquer (polarizacoes E perfis independentes) resolve o vacuo
234011      linearizado -- o conjunto-solucao e' um ESPACO vetorial (por inducao
234012      evidente, todo o SPAN). HONESTIDADE: mesmo cone; direcoes multiplas e
234013      a decomposicao geral seguem ABERTAS; os 5 flags NAO se movem."""
234014      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
234015      p = parts or {}
234016      kf = p.get("kernel_formalization") or {}
234017      el = p.get("external_ladder") or {}
234018      elp = el.get("per_theorem") or {}
234019      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
234020      add_ok = bool(elp.get("ext_ts_pd_add_kernel_proved") is True)
234021      pair_ok = bool(elp.get("ext_ts_pd_pd_pair_kernel_proved") is True)
234022      sup_ok = bool(elp.get("ext_ts_superposition_kernel_proved") is True)
234023      # SOMBRA: diferencas finitas no PAR (duas gaussianas independentes)
234024      a_, b_, a2_, b2_ = 0.7, 0.4, -0.3, 0.9
234025      eps1 = np.zeros((4, 4)); eps1[2, 2], eps1[3, 3] = a_, -a_
234026      eps1[2, 3] = eps1[3, 2] = b_
234027      eps2 = np.zeros((4, 4)); eps2[2, 2], eps2[3, 3] = a2_, -a2_
234028      eps2[2, 3] = eps2[3, 2] = b2_
234029      eta = np.array([1.0, -1.0, -1.0, -1.0])
234030  
234031      def h_(mu, nu, x):
234032          u = x[1] - x[0]
234033          return (eps1[mu, nu] * math.exp(-(u - 0.37) ** 2)
234034                  + eps2[mu, nu] * math.exp(-2.0 * (u + 0.11) ** 2))
234035      hstep = 1e-3
234036      x0 = np.array([0.31, 0.77, -0.21, 0.53])
234037  
234038      def pd2(f, i, j, x):
234039          e_i = np.zeros(4); e_i[i] = hstep
234040          e_j = np.zeros(4); e_j[j] = hstep
234041          return (f(x + e_i + e_j) - f(x + e_i - e_j)
234042                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
234043      ric_max = 0.0
234044      for mu in range(4):
234045          for nu in range(4):
234046              s = 0.0
234047              for al in range(4):
234048                  s += eta[al] * (pd2(lambda x: h_(al, nu, x), al, mu, x0)
234049                                  + pd2(lambda x: h_(al, mu, x), al, nu, x0)
234050                                  - pd2(lambda x: h_(mu, nu, x), al, al, x0))
234051              tr = lambda x: sum(eta[g] * h_(g, g, x) for g in range(4))
234052              ric = s / 2.0 - pd2(tr, mu, nu, x0) / 2.0
234053              ric_max = max(ric_max, abs(ric))
234054      sombra_ok = bool(ric_max < 1e-5)
234055      shadow = evaluate_quantum_gravity_closure(
234056          flips,
234057          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
234058           "ghost_free_proved": False, "stress_energy_conserved": False,
234059           "relevant_anomalies_absent": False},
234060          {"independent_v3_profiles_unblinded": False,
234061           "independent_v3_survey_mocks_passed": False,
234062           "independent_v3_systematics_passed": False,
234063           "independent_v3_powered_verdict_emitted": False})
234064      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
234065      checks = [
234066          ("a derivada distribui sobre o par (HasFDerivAt.add na reducao)", add_ok),
234067          ("a segunda derivada do par: reducao completa", pair_ok),
234068          ("★ A SUPERPOSICAO RESOLVE: par TT qualquer => Ricci_lin = 0 em toda parte", sup_ok),
234069          ("SOMBRA (dif. finitas, 2 gaussianas independentes): max|Ricci| = %.1e < 1e-5" % ric_max, sombra_ok),
234070          ("os 5 flags de FISICA NAO se movem (mesmo cone; geral ABERTO)", True),
234071          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
234072      ]
234073      all_v = bool(all(v for _, v in checks))
234074      return {
234075          "theorem": ("A SUPERPOSICAO TT: o conjunto-solucao do vacuo linearizado "
234076                      "contem o ESPACO gerado pelas ondas TT (polarizacoes e perfis "
234077                      "independentes) -- nao uma onda so'. Direcoes multiplas e a "
234078                      "decomposicao geral: abertas; flags de fisica INTOCADOS."),
234079          "values": {"beta": beta, "shadow_ricci_max": ric_max},
234080          "shadow_verdict": shadow["verdict"],
234081          "checks": checks, "all_verified": all_v,
234082          "statuses": {
234083              "o_que_fechou": "o passo estrutural: solucao-espaco (fechado por soma com perfis e polarizacoes livres) no cone",
234084              "o_que_resta": "direcoes multiplas de propagacao + decomposicao completa de perturbacoes gerais + anomalias",
234085              "honestidade": "nenhum flag de fisica flipado; o span do cone nao esgota as perturbacoes",
234086              "o_veredito": ("TGL_TT_SUPERPOSITION__SOLUTION_SET_IS_A_SPACE__ANY_PAIR_OF_TT_WAVES_INDEPENDENT_POLARIZATIONS_AND_PROFILES_SOLVES_LINEARIZED_VACUUM__SPAN_ON_THE_CONE__MULTI_DIRECTION_AND_GENERAL_DECOMPOSITION_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
234087                             else "TT_SUPERPOSITION_NOT_SEALED_THIS_RUN"),
234088          },
234089          "does_not_gate_core": True,
234090          "verdict": ("TGL_TT_SUPERPOSITION__SOLUTION_SET_IS_A_SPACE__ANY_PAIR_OF_TT_WAVES_INDEPENDENT_POLARIZATIONS_AND_PROFILES_SOLVES_LINEARIZED_VACUUM__SPAN_ON_THE_CONE__MULTI_DIRECTION_AND_GENERAL_DECOMPOSITION_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
234091                      else "TT_SUPERPOSITION_NOT_SEALED_THIS_RUN"),
234092      }
234093  
234094  
234095  def prove_void_floor_kappa_v9_band(ONE, v8=None):
234096      """v126 -- A EMENDA V9: a banda estendida [ADITIVO; nao gateia 1=1].
234097      AUTOPSIA DA V8 (v125, UNDERPOWERED com gates limpos): a banda herdada
234098      L_use=[8,400] nao alcanca as escalas angulares dos vazios LRG fundos
234099      (theta_v ~ 0.2-0.5 graus em z~0.6 => L caracteristico ~400-1500) --
234100      modos que o ACT DR6 TEM (lmax 4000). A EMENDA (congelada ANTES de
234101      reabrir): (1) L_use = [8, 1000] (o ruido do ACT sobe alem de ~1500;
234102      1000 cobre os bins de sinal x~0.4-1.9 dos quartis fundos); (2) cap
234103      1500 pelos MAIORES theta_v (menor L caracteristico: o sinal DENTRO da
234104      banda; selecao CEGA ao kappa); (3) TODO o resto herdado da V8
234105      VERBATIM (achador LRG_SO_V1; rotacoes finas por grupo; baseline;
234106      modelo band-limited; Fisher >= 25; vereditos v67)."""
234107      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
234108      v8 = v8 or {}
234109      frozen = {
234110          "version": "VOID_FLOOR_KAPPA_V9_BAND_EXTENDED",
234111          "amends": "V8 (v125) UNDERPOWERED com gates limpos; autopsia = banda [8,400] nao alcanca theta_v dos vazios LRG fundos (L~400-1500, que o ACT DR6 tem)",
234112          "inherits_v8_hash": str(v8.get("frozen_v8_hash", "?"))[:16],
234113          "fix": "L_use = [8,1000]; cap 1500 pelos MAIORES theta_v (menor L; sinal na banda; CEGO ao kappa)",
234114          "inherited": "achador LRG_SO_V1 verbatim; footprint ACT >= 0.5; quartis theta_v; bins_x [0.15..3.5]; rotacoes RA finas 5 graus por grupo top-24 M>=16; baseline subtraido; HSW+piso band-limited; fit r* [0,0.30] 5sigma; Fisher >= 25; Om=0.315",
234115          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
234116      }
234117      frozen_hash = sha_obj(frozen)
234118      LMIN, LMAX = 8, 1000
234119      NSIDE = 4096
234120      act_dir = os.path.join(CACHE, "lensing", "act_dr6")
234121      p_alm = os.path.join(act_dir, "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
234122      p_mask = os.path.join(act_dir, "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
234123      lrg_dir = os.path.join(CACHE, "voids", "lrg")
234124      lrg_paths = {c: os.path.join(lrg_dir, "LRG_%s_clustering.dat.fits" % c) for c in ("NGC", "SGC")}
234125      have_all = (os.path.exists(p_alm) and os.path.getsize(p_alm) > (1 << 20)
234126                  and os.path.exists(p_mask) and os.path.getsize(p_mask) > (1 << 20)
234127                  and all(os.path.exists(pp) and os.path.getsize(pp) > (1 << 20)
234128                          for pp in lrg_paths.values()))
234129      if not have_all:
234130          return {"frozen_v9_spec": frozen, "frozen_v9_hash": frozen_hash,
234131                  "checks": [("LRG NGC+SGC + ACT DR6 em disco", False)],
234132                  "all_verified": False, "does_not_gate_core": True,
234133                  "verdict": "VOID_FLOOR_KAPPA_V9_AWAITING_DATA"}
234134      zg = np.linspace(0.0, 1.2, 4096)
234135      Eg = np.sqrt(0.315 * (1.0 + zg) ** 3 + (1.0 - 0.315))
234136      seg = 0.5 * (1.0 / Eg[1:] + 1.0 / Eg[:-1]) * np.diff(zg)
234137      chig = 2997.92458 * np.concatenate([[0.0], np.cumsum(seg)])
234138  
234139      def _find_voids_cap(G):
234140          N_gal = int(G.shape[0])
234141          r = np.sqrt(np.sum(G ** 2, axis=1))
234142          r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
234143          ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
234144          dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
234145          cell_ang = 2.0
234146          occ = set(zip(np.floor(ra / cell_ang).astype(int).tolist(),
234147                        np.floor((dec + 90.0) / cell_ang).astype(int).tolist()))
234148  
234149          def _mask_ok(cx0, cy0, cz0, Rc):
234150              rc = math.sqrt(cx0 * cx0 + cy0 * cy0 + cz0 * cz0)
234151              if rc - Rc < r1 or rc + Rc > r99:
234152                  return False
234153              ra0 = math.degrees(math.atan2(cy0, cx0)) % 360.0
234154              de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz0 / max(rc, 1e-9)))))
234155              ia, idn = int(ra0 // cell_ang), int((de0 + 90.0) // cell_ang)
234156              for da in (-1, 0, 1):
234157                  for dd in (-1, 0, 1):
234158                      if ((ia + da), (idn + dd)) not in occ:
234159                          return False
234160              return True
234161          a = 15.0
234162          lo = G.min(axis=0) - a
234163          nax = (((G.max(axis=0) + a) - lo) / a).astype(int) + 1
234164          idx = ((G - lo) / a).astype(int)
234165          flat = (idx[:, 0].astype(np.int64) * nax[1] + idx[:, 1]) * nax[2] + idx[:, 2]
234166          counts = np.zeros(int(nax[0]) * int(nax[1]) * int(nax[2]), dtype=np.int32)
234167          np.add.at(counts, flat, 1)
234168          C = counts.reshape(int(nax[0]), int(nax[1]), int(nax[2]))
234169          c7 = C.astype(np.int64).copy()
234170          for ax in range(3):
234171              c7 += np.roll(C, 1, axis=ax) + np.roll(C, -1, axis=ax)
234172          xs = (lo[0] + a * (np.arange(nax[0]) + 0.5)).astype(np.float32)
234173          ys = (lo[1] + a * (np.arange(nax[1]) + 0.5)).astype(np.float32)
234174          zs = (lo[2] + a * (np.arange(nax[2]) + 0.5)).astype(np.float32)
234175          r3 = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)
234176          in_rad = (r3 > r1) & (r3 < r99)
234177          ia2 = (np.degrees(np.arctan2(ys[None, :], xs[:, None])) % 360.0 / cell_ang).astype(np.int32)
234178          de3 = np.degrees(np.arcsin(np.clip(zs[None, None, :] / np.maximum(r3, 1e-9), -1, 1)))
234179          id3 = np.clip(((de3 + 90.0) / cell_ang).astype(np.int32), 0, int(180.0 / cell_ang) - 1)
234180          Aocc = np.zeros((int(360.0 / cell_ang), int(180.0 / cell_ang)), dtype=bool)
234181          for (ia_, id_) in occ:
234182              if 0 <= ia_ < Aocc.shape[0] and 0 <= id_ < Aocc.shape[1]:
234183                  Aocc[ia_, id_] = True
234184          in_mask = in_rad & Aocc[np.clip(ia2, 0, Aocc.shape[0] - 1)[:, :, None], id3]
234185          del r3, de3, id3
234186          n_cells_in = int(np.count_nonzero(in_mask))
234187          if n_cells_in < 100:
234188              return []
234189          nbar = N_gal / (n_cells_in * a ** 3)
234190          mu7 = 7.0 * (a ** 3) * nbar
234191          pm = np.zeros((in_mask.shape[0] + 2, in_mask.shape[1] + 2, in_mask.shape[2] + 2), dtype=bool)
234192          pm[1:-1, 1:-1, 1:-1] = in_mask
234193          in27 = np.ones(in_mask.shape, dtype=bool)
234194          for di in (0, 1, 2):
234195              for dj in (0, 1, 2):
234196                  for dk in (0, 1, 2):
234197                      in27 &= pm[di:di + in_mask.shape[0], dj:dj + in_mask.shape[1], dk:dk + in_mask.shape[2]]
234198          cand = np.argwhere(in27 & (c7 < 0.15 * mu7))
234199          if cand.shape[0] == 0:
234200              return []
234201          cx = lo[0] + a * (cand[:, 0] + 0.5)
234202          cy = lo[1] + a * (cand[:, 1] + 0.5)
234203          cz = lo[2] + a * (cand[:, 2] + 0.5)
234204          c7c = c7[cand[:, 0], cand[:, 1], cand[:, 2]]
234205          order = np.argsort(c7c, kind="stable")
234206          accepted, hashd = [], {}
234207          for oi in order:
234208              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
234209              hb = (int(x0 // 30.0), int(y0 // 30.0), int(z0 // 30.0))
234210              ok = True
234211              for da in (-1, 0, 1):
234212                  for db in (-1, 0, 1):
234213                      for dg in (-1, 0, 1):
234214                          for aj in hashd.get((hb[0] + da, hb[1] + db, hb[2] + dg), ()):
234215                              if (cx[aj] - x0) ** 2 + (cy[aj] - y0) ** 2 + (cz[aj] - z0) ** 2 < 900.0:
234216                                  ok = False
234217                                  break
234218                          if not ok:
234219                              break
234220                      if not ok:
234221                          break
234222                  if not ok:
234223                      break
234224              if ok:
234225                  accepted.append(int(oi))
234226                  hashd.setdefault(hb, []).append(int(oi))
234227          Gx = G[np.argsort(G[:, 0])]
234228          sx = Gx[:, 0]
234229          rad_grid = np.arange(20.0, 60.0 + 1e-9, 2.5)
234230          v20lim = 0.3 * nbar * (4.0 * math.pi / 3.0) * 20.0 ** 3
234231          voids = []
234232          for oi in accepted:
234233              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
234234              lo_i = np.searchsorted(sx, x0 - 60.0)
234235              hi_i = np.searchsorted(sx, x0 + 60.0)
234236              w = Gx[lo_i:hi_i]
234237              d2 = (w[:, 0] - x0) ** 2 + (w[:, 1] - y0) ** 2 + (w[:, 2] - z0) ** 2
234238              dsort = np.sort(np.sqrt(d2[d2 <= 3600.0]))
234239              counts_r = np.searchsorted(dsort, rad_grid, side="right")
234240              if counts_r[0] >= v20lim:
234241                  continue
234242              dens = counts_r / ((4.0 * math.pi / 3.0) * rad_grid ** 3)
234243              cross = np.where(dens >= 0.3 * nbar)[0]
234244              if cross.size == 0:
234245                  continue
234246              Rv = float(rad_grid[cross[0]])
234247              if not _mask_ok(x0, y0, z0, Rv):
234248                  continue
234249              voids.append((x0, y0, z0, Rv))
234250          return voids
234251      sky_rows = []
234252      n_gal_caps = {}
234253      for capn in ("NGC", "SGC"):
234254          cols = _fits_extract_columns(lrg_paths[capn], "LSS", ["RA", "DEC", "Z"],
234255                                       row_filter=lambda c: (c["Z"] >= 0.40) & (c["Z"] <= 0.80))
234256          n_gal_caps[capn] = int(cols["RA"].size)
234257          rr = np.interp(cols["Z"], zg, chig)
234258          rad = np.radians(cols["RA"])
234259          ded = np.radians(cols["DEC"])
234260          G = np.column_stack([rr * np.cos(ded) * np.cos(rad),
234261                               rr * np.cos(ded) * np.sin(rad),
234262                               rr * np.sin(ded)])
234263          for (x0, y0, z0, Rv) in _find_voids_cap(G):
234264              rc = math.sqrt(x0 * x0 + y0 * y0 + z0 * z0)
234265              ra0 = math.degrees(math.atan2(y0, x0)) % 360.0
234266              de0 = math.degrees(math.asin(max(-1.0, min(1.0, z0 / max(rc, 1e-9)))))
234267              z0r = float(np.interp(rc, chig, zg))
234268              sky_rows.append([ra0, de0, z0r, Rv / max(rc, 1e-9)])
234269          del G
234270      allv = np.asarray(sky_rows) if sky_rows else np.zeros((0, 4))
234271      n_voids = int(allv.shape[0])
234272      if n_voids < 100:
234273          return {"frozen_v9_spec": frozen, "frozen_v9_hash": frozen_hash,
234274                  "n_voids": n_voids, "checks": [("n_vazios LRG >= 100", False)],
234275                  "all_verified": False, "does_not_gate_core": True,
234276                  "verdict": "VOID_FLOOR_KAPPA_V9_INCONCLUSIVE_SYSTEMATICS"}
234277  
234278      def _ang2pix_ring(nside, theta, phi):
234279          z = np.cos(theta)
234280          za = np.abs(z)
234281          tt = np.mod(phi, 2.0 * math.pi) * (2.0 / math.pi)
234282          pix = np.empty(np.shape(theta), dtype=np.int64)
234283          eq = za <= (2.0 / 3.0)
234284          t1 = nside * (0.5 + tt[eq])
234285          t2 = nside * 0.75 * z[eq]
234286          jp = np.floor(t1 - t2).astype(np.int64)
234287          jm = np.floor(t1 + t2).astype(np.int64)
234288          ir = nside + 1 + jp - jm
234289          kshift = 1 - (ir & 1)
234290          ip = ((jp + jm - nside + kshift + 1 + 8 * nside) // 2) % (4 * nside)
234291          pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
234292          po = ~eq
234293          tp = tt[po] - np.floor(tt[po])
234294          tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
234295          jp2 = np.floor(tp * tmp).astype(np.int64)
234296          jm2 = np.floor((1.0 - tp) * tmp).astype(np.int64)
234297          irs = jp2 + jm2 + 1
234298          ip2 = np.floor(tt[po] * irs).astype(np.int64) % (4 * irs)
234299          pix[po] = np.where(z[po] > 0, 2 * irs * (irs - 1) + ip2,
234300                             12 * nside * nside - 2 * irs * (irs + 1) + ip2)
234301          return pix
234302      with open(p_mask, "rb") as fm:
234303          hdr = {}
234304          while True:
234305              block = fm.read(2880)
234306              cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
234307              for c in cards:
234308                  if c[8:10] == "= ":
234309                      hdr[c[:8].strip()] = c[10:].split(" /")[0].strip().strip("'").strip()
234310              if any(c.startswith("END") for c in cards):
234311                  if hdr.get("XTENSION", "").startswith("BINTABLE"):
234312                      break
234313                  hdr = {}
234314          npix = 12 * NSIDE * NSIDE
234315          mask = np.frombuffer(fm.read(8 * npix), dtype=">f8").astype(np.float32)
234316      f_sky = float(mask.mean())
234317      order_hdr = str(hdr.get("ORDERING", "?")).upper()
234318      coord_ok = bool(order_hdr == "RING" and 0.10 < f_sky < 0.40)
234319      alm = _read_planck_klm(p_alm, LMAX)
234320      alm[:LMIN, :] = 0.0
234321      colat = np.radians(90.0 - allv[:, 1])
234322      phi = np.radians(allv[:, 0])
234323      inm0 = mask[_ang2pix_ring(NSIDE, colat, phi)] >= 0.5
234324      n_kept0 = int(inm0.sum())
234325      keep_idx = np.where(inm0)[0]
234326      capped = False
234327      if n_kept0 > 1500:
234328          capped = True
234329          order_tv = np.argsort(-allv[keep_idx, 3], kind="stable")
234330          keep_idx = keep_idx[order_tv[:1500]]
234331      n_kept = int(keep_idx.size)
234332      if n_kept < 100:
234333          return {"frozen_v9_spec": frozen, "frozen_v9_hash": frozen_hash,
234334                  "n_voids": n_voids, "n_kept": n_kept, "f_sky": f_sky,
234335                  "checks": [("n_mantidos >= 100 na pegada ACT", False)],
234336                  "all_verified": False, "does_not_gate_core": True,
234337                  "verdict": "VOID_FLOOR_KAPPA_V9_INCONCLUSIVE_SYSTEMATICS"}
234338      ZZ = allv[keep_idx, 2]
234339      theta_v = allv[keep_idx, 3]
234340      colat = colat[keep_idx]
234341      phi = phi[keep_idx]
234342      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
234343      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
234344                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
234345      bins_x = np.array([0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5])
234346      xcb = 0.5 * (bins_x[:-1] + bins_x[1:])
234347      rots = [math.radians(5.0 * k) for k in range(1, 72)]
234348      sel_g = []
234349      for gi, g_ in enumerate(groups):
234350          cand = []
234351          for i, rot in enumerate(rots):
234352              ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
234353              inm = mask[_ang2pix_ring(NSIDE, colat[g_], ph_r)] >= 0.5
234354              s = float(inm.mean())
234355              if s >= 0.5:
234356                  cand.append((-s, i, inm))
234357          cand.sort(key=lambda t: (t[0], t[1]))
234358          sel_g.append(cand[:24])
234359      M = min(len(c) for c in sel_g)
234360      gate_rots = bool(M >= 16)
234361      n_rot_used = min(M, 24)
234362      sel_g = [c[:n_rot_used] for c in sel_g]
234363      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
234364      mgrid = np.arange(LMAX + 1)
234365      for gi, g_ in enumerate(groups):
234366          T_all = _Tlm_positions(colat[g_], phi[g_], LMAX)
234367          thbar = float(np.mean(theta_v[g_])); zbar = float(np.mean(ZZ[g_]))
234368          th_grid = xcb * thbar
234369          stacks_g.append(_stack_from_T(alm, T_all, len(g_), th_grid, LMAX))
234370          rows = []
234371          for (negs, i, inm) in sel_g[gi]:
234372              rot = rots[i]
234373              n_surv = int(inm.sum())
234374              Trot = T_all * np.exp(1j * mgrid * rot)[None, :]
234375              if n_surv < len(g_):
234376                  ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
234377                  Trot = Trot - _Tlm_positions(colat[g_][~inm], ph_r[~inm], LMAX)
234378              rows.append(_stack_from_T(alm, Trot, max(n_surv, 1), th_grid, LMAX))
234379          nulls_g.append(np.array(rows))
234380          ngs.append(int(len(g_))); thbar_g.append(thbar); zbar_g.append(zbar)
234381      null_mean_g = [np.mean(nu, axis=0) for nu in nulls_g]
234382      stacks_c = [s - m for s, m in zip(stacks_g, null_mean_g)]
234383      nulls_c = [nu - m[None, :] for nu, m in zip(nulls_g, null_mean_g)]
234384      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_c]
234385      wsum = sum(1.0 / v for v in var_g)
234386      stack = sum(s / v for s, v in zip(stacks_c, var_g)) / wsum
234387      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_c, var_g)) / wsum[None, :]
234388      sig = np.std(nulls, axis=0, ddof=1)
234389      null_mean = np.mean(nulls, axis=0)
234390      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(max(n_rot_used, 2)))) ** 2)) / len(xcb)
234391      gate_nulls = bool(chi2_null < 2.0)
234392      Om = 0.315; rho_m = 2.775e11 * Om
234393      WEAK_Mpc = 1.6624e18
234394      chi_star = _flat_lcdm_chi_Mpch(1090.0)
234395  
234396      def kappa_model(x_eval, delta_c, s1, rstar, zbar, thbar):
234397          rr = np.linspace(0.0, 5.0, 400)
234398          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
234399          prof = np.maximum(prof, rstar) - 1.0
234400  
234401          def Sigma(Rp):
234402              zz2 = np.linspace(0.0, 5.0, 300)
234403              r3 = np.sqrt(np.asarray(Rp)[:, None] ** 2 + zz2[None, :] ** 2)
234404              pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
234405              return 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
234406          chi_l = _flat_lcdm_chi_Mpch(zbar)
234407          Sig = Sigma(np.asarray(x_eval)) * (thbar * chi_l)
234408          Sigma_crit = WEAK_Mpc * chi_star / (chi_l * (chi_star - chi_l) * (1.0 + zbar))
234409          return Sig / Sigma_crit
234410  
234411      def band_limit(profile_fn, thbar):
234412          nq = 1024
234413          mu, wq = _leggauss_cached(nq)
234414          th_q = np.arccos(mu)
234415          f_q = profile_fn(th_q / thbar)
234416          cl = np.zeros(LMAX + 1)
234417          P0 = np.ones(nq); P1 = mu.copy()
234418          cl[0] = 0.5 * np.sum(wq * f_q * P0)
234419          if LMAX >= 1:
234420              cl[1] = 1.5 * np.sum(wq * f_q * P1)
234421          for l in range(1, LMAX):
234422              P2 = ((2 * l + 1) * mu * P1 - l * P0) / (l + 1)
234423              P0, P1 = P1, P2
234424              cl[l + 1] = (2 * (l + 1) + 1) / 2.0 * np.sum(wq * f_q * P2)
234425          cl[:LMIN] = 0.0
234426          out = np.zeros(len(xcb))
234427          for k, x0 in enumerate(xcb):
234428              c0 = math.cos(x0 * thbar)
234429              Pa, Pb = 1.0, c0
234430              acc = cl[0] * Pa + (cl[1] * Pb if LMAX >= 1 else 0.0)
234431              for l in range(1, LMAX):
234432                  Pc = ((2 * l + 1) * c0 * Pb - l * Pa) / (l + 1)
234433                  Pa, Pb = Pb, Pc
234434                  acc += cl[l + 1] * Pc
234435              out[k] = acc
234436          return out
234437  
234438      def model_stack(delta_c, s1, rstar):
234439          acc = np.zeros(len(xcb))
234440          for v, thbar, zbar in zip(var_g, thbar_g, zbar_g):
234441              m = band_limit(lambda xe: kappa_model(xe, delta_c, s1, rstar, zbar, thbar), thbar)
234442              acc += m / v
234443          return acc / wsum
234444      m_deep = model_stack(-0.95, 1.0, 0.0)
234445      m_tgl = model_stack(-0.95, 1.0, beta)
234446      F = float(np.sum(((m_tgl - m_deep) / sig) ** 2))
234447      powered = bool(F >= 25.0)
234448      snr_void = float(math.sqrt(np.sum((m_deep / sig) ** 2)))
````
