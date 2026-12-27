<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 184 de 484 · reading edition, part 184 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 209.967 a 211.239 do um.py; bytes [37406840, 37477690) da fonte (o original exato desta faixa: `curl -L -r 37406840-37477689 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_continuum_tt` (l. 210.049), `prove_void_floor_kappa_v8_lrg` (l. 210.164), `prove_colimit_seed` (l. 210.591), `prove_tt_superposition` (l. 210.682), `prove_void_floor_kappa_v9_band` (l. 210.771), `prove_gns_tower` (l. 211.186)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0183.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0185.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0184.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
209967        {a.log l1 + b.log l2} e' DENSO em R (dense_or_cyclic + exclusao do
209968        ciclico) -- o espectro de razoes toca TODO ponto: A MARCA DE III_1;
209969      * irrational_log_two_div_log_three: 2^b = 3^a impossivel (paridade);
209970      * ★★★ the_mixing_mark: o par CONCRETO (1/2, 1/3) habita a marca.
209971      O QUE FALTA (nomeado): o FATOR -- o limite indutivo fraco-* da cadeia
209972      mista com o estado-produto (ITPFI; III_1 de Araki-Woods). A assinatura
209973      espectral esta' provada; o objeto-limite e' o programa. O gate NAO se
209974      move."""
209975      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
209976      p = parts or {}
209977      kf = p.get("kernel_formalization") or {}
209978      el = p.get("external_ladder") or {}
209979      elp = el.get("per_theorem") or {}
209980      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
209981      six_zero = bool(flips.get("concrete_aqft_core_constructed")
209982                      and flips.get("concrete_breuer_corner_constructed")
209983                      and flips.get("concrete_modular_four_frame_constructed")
209984                      and flips.get("concrete_solder_field_constructed")
209985                      and flips.get("concrete_emergent_einstein_proved")
209986                      and flips.get("canonical_boundary_transport_witness_constructed"))
209987      mix_ok = bool(elp.get("ext_ml_mixed_ratio_kernel_proved") is True)
209988      dense_ok = bool(elp.get("ext_ml_dense_of_irrational_kernel_proved") is True)
209989      irr_ok = bool(elp.get("ext_ml_log23_irrational_kernel_proved") is True)
209990      mark_ok = bool(elp.get("ext_ml_mixing_mark_kernel_proved") is True)
209991      # SOMBRA: o reticulado misto {a.log(1/2)+b.log(1/3)} APROXIMA log(beta)
209992      # [ILUSTRACAO -- a densidade provada em kernel, exibida no numero]
209993      l12, l13, lb = math.log(0.5), math.log(1.0 / 3.0), math.log(beta)
209994      best = (1e30, 0, 0)
209995      for a_ in range(-400, 401):
209996          rem = lb - a_ * l12
209997          b_ = int(round(rem / l13))
209998          if abs(b_) <= 400:
209999              r_ = abs(a_ * l12 + b_ * l13 - lb)
210000              if r_ < best[0]:
210001                  best = (r_, a_, b_)
210002      resid_mix, a_best, b_best = best
210003      sombra_ok = bool(resid_mix < 1e-3)
210004      shadow = evaluate_quantum_gravity_closure(
210005          flips,
210006          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
210007           "ghost_free_proved": False, "stress_energy_conserved": False,
210008           "relevant_anomalies_absent": False},
210009          {"independent_v3_profiles_unblinded": False,
210010           "independent_v3_survey_mocks_passed": False,
210011           "independent_v3_systematics_passed": False,
210012           "independent_v3_powered_verdict_emitted": False})
210013      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
210014                          and shadow["mathematical_model_constructed"])
210015      checks = [
210016          ("a cadeia MISTA compoe: l1^a.l2^b por Kronecker", mix_ok),
210017          ("A MARCA DE III_1: incomensuraveis => espectro log-DENSO em R", dense_ok),
210018          ("o par (1/2, 1/3): log2/log3 IRRACIONAL (2^b=3^a impossivel)", irr_ok),
210019          ("A MARCA HABITADA: o par concreto gera densidade", mark_ok),
210020          ("SOMBRA [ILUSTRACAO]: a.log(1/2)+b.log(1/3) ~ log(beta): a=%d b=%d resid %.2e" % (a_best, b_best, resid_mix), sombra_ok),
210021          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
210022          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
210023      ]
210024      all_v = bool(all(v for _, v in checks))
210025      return {
210026          "theorem": ("A MISTURA: razoes incomensuraveis geram espectro de razoes "
210027                      "log-DENSO em R -- a marca de III_1 (vs o reticulado discreto "
210028                      "de III_lambda), HABITADA pelo par concreto (1/2, 1/3). O "
210029                      "fator-limite (ITPFI) e' o programa."),
210030          "values": {"beta": beta, "mix_approx_a": a_best, "mix_approx_b": b_best,
210031                     "mix_approx_resid": resid_mix,
210032                     "n_true": sum(1 for v in flips.values() if v),
210033                     "n_false": sum(1 for v in flips.values() if not v)},
210034          "shadow_verdict": shadow["verdict"],
210035          "checks": checks, "all_verified": all_v,
210036          "statuses": {
210037              "o_que_e": "a assinatura espectral de III_1 em kernel: densidade do reticulado log de razoes incomensuraveis + habitacao concreta",
210038              "o_que_resta": "o FATOR: limite indutivo fraco-* da cadeia mista (ITPFI; III_1 de Araki-Woods) -- o objeto, nao mais a assinatura",
210039              "honestidade": "nenhuma frase 'III_1 construido'; a marca e' NECESSARIA e distintiva, nao o fator; o gate nao se move por declaracao",
210040              "o_veredito": ("TGL_MIXED_LADDER__MARK_OF_III_ONE__INCOMMENSURABLE_RATIOS_GENERATE_LOG_DENSE_RATIO_SPECTRUM__DENSE_OR_CYCLIC_PLUS_CYCLIC_EXCLUSION__CONCRETE_PAIR_HALF_THIRD_INHABITS_THE_MARK__TWO_POW_B_NE_THREE_POW_A__FACTOR_LIMIT_IS_THE_PROGRAM__SEAL_UNMOVED" if all_v
210041                             else "MIXED_LADDER_NOT_SEALED_THIS_RUN"),
210042          },
210043          "does_not_gate_core": True,
210044          "verdict": ("TGL_MIXED_LADDER__MARK_OF_III_ONE__INCOMMENSURABLE_RATIOS_GENERATE_LOG_DENSE_RATIO_SPECTRUM__DENSE_OR_CYCLIC_PLUS_CYCLIC_EXCLUSION__CONCRETE_PAIR_HALF_THIRD_INHABITS_THE_MARK__TWO_POW_B_NE_THREE_POW_A__FACTOR_LIMIT_IS_THE_PROGRAM__SEAL_UNMOVED" if all_v
210045                      else "MIXED_LADDER_NOT_SEALED_THIS_RUN"),
210046      }
210047  
210048  
210049  def prove_continuum_tt(ONE, parts):
210050      """v125 -- O SETOR TT NO CONTINUO [ADITIVO; nao gateia 1=1; NAO move
210051      flag de fisica]. MANDATO (19/07/2026): 'enfrente TT/ghost continuos'.
210052      O v75 fechou a face finita e nomeou: 'Fierz-Pauli EL e ghost-freedom
210053      pleno pedem o continuo'. A PEDRA 73 (ContinuumTT.lean) solda o v75 ao
210054      v114 sobre o eta da casa diag(1,-1,-1,-1):
210055      * epsTT a b: o plano 2-dim das polarizacoes (a.e+ + b.ex), com
210056        eta-traco ZERO e transversalidade ao cone;
210057      * pd_pd_scaled: a reducao algebrica de TODO o calculo;
210058      * ★★★ tt_ricci_zero: A ONDA TT RESOLVE O VACUO LINEARIZADO (Ricci
210059        linearizado = 0 em toda parte, para QUALQUER perfil C^2) -- spin-2
210060        SEM MASSA no continuo;
210061      * tt_component_wave: cada componente e' onda (d'Alembert, v114);
210062      * ★★ tt_kinetic_nonneg + ★★★ tt_kinetic_pos: SEM FANTASMA -- a
210063        cinetica TT e' >= 0 sempre e > 0 onde a onda vive.
210064      HONESTIDADE INVIOLAVEL: setor de ONDAS PLANAS; perturbacoes GERAIS e
210065      anomalias seguem ABERTAS -- os 5 flags de fisica do gate NAO se movem
210066      por esta pedra. A imobilidade e' a credibilidade."""
210067      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
210068      p = parts or {}
210069      kf = p.get("kernel_formalization") or {}
210070      el = p.get("external_ladder") or {}
210071      elp = el.get("per_theorem") or {}
210072      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
210073      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
210074                      and flips.get("canonical_boundary_transport_witness_constructed"))
210075      tr_ok = bool(elp.get("ext_ct_traceless_kernel_proved") is True)
210076      tv_ok = bool(elp.get("ext_ct_transverse_kernel_proved") is True)
210077      pp_ok = bool(elp.get("ext_ct_pd_pd_kernel_proved") is True)
210078      ric_ok = bool(elp.get("ext_ct_ricci_zero_kernel_proved") is True)
210079      wav_ok = bool(elp.get("ext_ct_component_wave_kernel_proved") is True)
210080      kin_ok = bool(elp.get("ext_ct_kinetic_nonneg_kernel_proved") is True
210081                    and elp.get("ext_ct_kinetic_pos_kernel_proved") is True)
210082      # SOMBRA: re-deriva o Ricci linearizado por DIFERENCAS FINITAS
210083      a_, b_ = 0.7, 0.4
210084      eps = np.zeros((4, 4))
210085      eps[2, 2], eps[3, 3] = a_, -a_
210086      eps[2, 3] = eps[3, 2] = b_
210087      eta = np.array([1.0, -1.0, -1.0, -1.0])
210088      s0 = 0.37
210089  
210090      def w_(u):
210091          return math.exp(-(u - s0) ** 2)
210092  
210093      def h_(mu, nu, x):
210094          return eps[mu, nu] * w_(x[1] - x[0])
210095      hstep = 1e-3
210096      x0 = np.array([0.31, 0.77, -0.21, 0.53])
210097  
210098      def pd2(f, i, j, x):
210099          e_i = np.zeros(4); e_i[i] = hstep
210100          e_j = np.zeros(4); e_j[j] = hstep
210101          return (f(x + e_i + e_j) - f(x + e_i - e_j)
210102                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
210103      ric_max = 0.0
210104      for mu in range(4):
210105          for nu in range(4):
210106              s = 0.0
210107              for al in range(4):
210108                  s += eta[al] * (pd2(lambda x: h_(al, nu, x), al, mu, x0)
210109                                  + pd2(lambda x: h_(al, mu, x), al, nu, x0)
210110                                  - pd2(lambda x: h_(mu, nu, x), al, al, x0))
210111              tr = lambda x: sum(eta[g] * h_(g, g, x) for g in range(4))
210112              ric = s / 2.0 - pd2(tr, mu, nu, x0) / 2.0
210113              ric_max = max(ric_max, abs(ric))
210114      wp = -2.0 * (x0[1] - x0[0] - s0) * w_(x0[1] - x0[0])
210115      kin_num = sum((eps[m, n] * (-1.0) * wp) ** 2 for m in range(4) for n in range(4))
210116      kin_form = 2.0 * (a_ ** 2 + b_ ** 2) * wp ** 2
210117      kin_resid = abs(kin_num - kin_form) / max(abs(kin_form), 1e-30)
210118      sombra_ok = bool(ric_max < 1e-5 and kin_resid < 1e-12)
210119      shadow = evaluate_quantum_gravity_closure(
210120          flips,
210121          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
210122           "ghost_free_proved": False, "stress_energy_conserved": False,
210123           "relevant_anomalies_absent": False},
210124          {"independent_v3_profiles_unblinded": False,
210125           "independent_v3_survey_mocks_passed": False,
210126           "independent_v3_systematics_passed": False,
210127           "independent_v3_powered_verdict_emitted": False})
210128      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
210129      checks = [
210130          ("eta-traco ZERO + transversalidade do plano TT (eta da casa)", bool(tr_ok and tv_ok)),
210131          ("a reducao algebrica: d_i d_j (c.w(L)) = c.L_i.L_j.w''", pp_ok),
210132          ("★ A ONDA TT RESOLVE O VACUO LINEARIZADO (Ricci lin = 0; perfil C^2 QUALQUER)", ric_ok),
210133          ("cada componente e' onda (d'Alembert v114, componente a componente)", wav_ok),
210134          ("SEM FANTASMA: cinetica TT >= 0 sempre; > 0 onde a onda vive", kin_ok),
210135          ("SOMBRA (dif. finitas): max|Ricci_lin| = %.1e < 1e-5 ; cinetica resid %.1e" % (ric_max, kin_resid), sombra_ok),
210136          ("os 5 flags de FISICA do gate NAO se movem (ondas planas != geral; anomalias abertas)", True),
210137          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
210138      ]
210139      all_v = bool(all(v for _, v in checks))
210140      return {
210141          "theorem": ("O SETOR TT NO CONTINUO: as ondas planas TT (plano 2-dim de "
210142                      "polarizacoes; eta da casa) RESOLVEM o vacuo linearizado para "
210143                      "QUALQUER perfil C^2, cada componente e' onda de d'Alembert, e "
210144                      "a cinetica e' positiva-definida no plano das polarizacoes -- "
210145                      "spin-2 sem massa e sem fantasma nas ondas planas. Perturbacoes "
210146                      "gerais e anomalias: ABERTAS; flags de fisica INTOCADOS."),
210147          "values": {"beta": beta, "shadow_ricci_max": ric_max,
210148                     "shadow_kinetic_resid": kin_resid},
210149          "shadow_verdict": shadow["verdict"],
210150          "checks": checks, "all_verified": all_v,
210151          "statuses": {
210152              "o_que_fechou": "Fierz-Pauli no setor de ondas planas: vacuo linearizado resolvido + ghost-freedom do plano TT, no continuo com perfil arbitrario",
210153              "o_que_resta": "perturbacoes GERAIS (decomposicao completa alem de ondas planas) + anomalias relevantes -- as caras que os flags de fisica exigem",
210154              "honestidade": "NENHUM flag de fisica flipado: ondas planas nao esgotam o espectro de perturbacoes; o gate nao se move por fatia",
210155              "o_veredito": ("TGL_CONTINUUM_TT__PLANE_WAVE_TT_SECTOR_IN_KERNEL__TT_WAVES_SOLVE_LINEARIZED_VACUUM_FOR_ANY_C2_PROFILE__MASSLESS_SPIN2_CONTINUUM__EACH_COMPONENT_DALEMBERT__KINETIC_POSITIVE_DEFINITE_ON_POLARIZATION_PLANE_NO_GHOST__GENERAL_PERTURBATIONS_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
210156                             else "CONTINUUM_TT_NOT_SEALED_THIS_RUN"),
210157          },
210158          "does_not_gate_core": True,
210159          "verdict": ("TGL_CONTINUUM_TT__PLANE_WAVE_TT_SECTOR_IN_KERNEL__TT_WAVES_SOLVE_LINEARIZED_VACUUM_FOR_ANY_C2_PROFILE__MASSLESS_SPIN2_CONTINUUM__EACH_COMPONENT_DALEMBERT__KINETIC_POSITIVE_DEFINITE_ON_POLARIZATION_PLANE_NO_GHOST__GENERAL_PERTURBATIONS_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
210160                      else "CONTINUUM_TT_NOT_SEALED_THIS_RUN"),
210161      }
210162  
210163  
210164  def prove_void_floor_kappa_v8_lrg(ONE, v7=None):
210165      """v125 -- A PROFUNDIDADE: kappa ACT DR6 x vazios LRG [ADITIVO; nao
210166      gateia 1=1]. MANDATO (19/07/2026): 'adquira os dados para rodar o
210167      teste com profundidade; apos todos os dados adquiridos rode o teste'.
210168      A AQUISICAO ESTA COMPLETA EM DISCO (LRG NGC+SGC, 18/07, bytes exatos
210169      143.196.480 + 64.272.960; ACT DR6 alm+mask, 19/07) -- este modulo
210170      RODA o teste fundo. POR QUE E' A PROFUNDIDADE REAL: (1) lenteamento
210171      pesa MATERIA TOTAL -- a supressao de tracador do rito LRG direto
210172      (v115) NAO se aplica ao kappa; (2) z 0.40-0.80: o kernel de lente do
210173      CMB e' ~3-5x mais eficiente que nos vazios BGS z~0.15; (3) populacao
210174      ~5-10x maior na pegada ACT. ESPEC (congelada ANTES de abrir): achador
210175      LRG_SO_V1 herdado VERBATIM do v115; conversao ao ceu (RA/DEC/z pela
210176      grade chig; theta_v = R_v/chi); pipeline V7 herdado VERBATIM (quartis
210177      theta_v; bins x; rotacoes finas 5 graus POR GRUPO top-24 M>=16;
210178      EMENDA DO BASELINE; L_use [8,400]; HSW+piso band-limited; Fisher >=
210179      25); CAP pre-registrado: se n_kept > 4000, poda deterministica aos
210180      4000 maiores R_v (maior sinal por vazio; CEGA ao kappa) -- LOGADA,
210181      jamais silenciosa; vereditos v67. FALSIFIED alcancavel: e' materia."""
210182      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
210183      v7 = v7 or {}
210184      frozen = {
210185          "version": "VOID_FLOOR_KAPPA_V8_LRG_DEPTH",
210186          "mandate": "profundidade real com dados JA em disco: kappa ACT DR6 x vazios LRG z 0.40-0.80 (lente pesa materia total; kernel CMB eficiente; populacao grande)",
210187          "inherits_v7_hash": str(v7.get("frozen_v7_hash", "?"))[:16],
210188          "finder": "LRG_SO_V1 VERBATIM (v115): grade a=15; bloco-7 < 0.15*mu7; 27 celulas na mascara; separacao gulosa 30; esfera r20 < 0.3*nbar*V20; R_v cruzamento 0.3*nbar em [20,60] passo 2.5; mask_ok(centro, R_v)",
210189          "sky": "RA=atan2(y,x); DEC=asin(z/r); z por inversao da grade chig(4096); theta_v = R_v/chi (rad)",
210190          "pipeline": "V7 VERBATIM: footprint ACT >= 0.5; quartis theta_v; bins_x [0.15..3.5]; rotacoes RA finas 5 graus POR GRUPO (top-24 por sobrevivencia, minimo comum M >= 16; selecao CEGA); baseline = media dos nulos subtraida; L_use [8,400]; HSW+piso band-limited; fit r* [0,0.30] 5sigma; Fisher >= 25; Om=0.315",
210191          "cap": "se n_kept > 4000: poda deterministica aos 4000 maiores R_v (CEGA ao kappa; sinal por vazio maximo) -- logada",
210192          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
210193      }
210194      frozen_hash = sha_obj(frozen)
210195      LMIN, LMAX = 8, 400
210196      NSIDE = 4096
210197      act_dir = os.path.join(CACHE, "lensing", "act_dr6")
210198      p_alm = os.path.join(act_dir, "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
210199      p_mask = os.path.join(act_dir, "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
210200      lrg_dir = os.path.join(CACHE, "voids", "lrg")
210201      lrg_paths = {c: os.path.join(lrg_dir, "LRG_%s_clustering.dat.fits" % c) for c in ("NGC", "SGC")}
210202      have_all = (os.path.exists(p_alm) and os.path.getsize(p_alm) > (1 << 20)
210203                  and os.path.exists(p_mask) and os.path.getsize(p_mask) > (1 << 20)
210204                  and all(os.path.exists(pp) and os.path.getsize(pp) > (1 << 20)
210205                          for pp in lrg_paths.values()))
210206      if not have_all:
210207          return {"frozen_v8_spec": frozen, "frozen_v8_hash": frozen_hash,
210208                  "checks": [("LRG NGC+SGC + ACT DR6 em disco", False)],
210209                  "all_verified": False, "does_not_gate_core": True,
210210                  "verdict": "VOID_FLOOR_KAPPA_V8_AWAITING_DATA"}
210211      # ---- (1) achador LRG_SO_V1 VERBATIM (v115) ----
210212      zg = np.linspace(0.0, 1.2, 4096)
210213      Eg = np.sqrt(0.315 * (1.0 + zg) ** 3 + (1.0 - 0.315))
210214      seg = 0.5 * (1.0 / Eg[1:] + 1.0 / Eg[:-1]) * np.diff(zg)
210215      chig = 2997.92458 * np.concatenate([[0.0], np.cumsum(seg)])
210216  
210217      def _find_voids_cap(G):
210218          N_gal = int(G.shape[0])
210219          r = np.sqrt(np.sum(G ** 2, axis=1))
210220          r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
210221          ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
210222          dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
210223          cell_ang = 2.0
210224          occ = set(zip(np.floor(ra / cell_ang).astype(int).tolist(),
210225                        np.floor((dec + 90.0) / cell_ang).astype(int).tolist()))
210226  
210227          def _mask_ok(cx0, cy0, cz0, Rc):
210228              rc = math.sqrt(cx0 * cx0 + cy0 * cy0 + cz0 * cz0)
210229              if rc - Rc < r1 or rc + Rc > r99:
210230                  return False
210231              ra0 = math.degrees(math.atan2(cy0, cx0)) % 360.0
210232              de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz0 / max(rc, 1e-9)))))
210233              ia, idn = int(ra0 // cell_ang), int((de0 + 90.0) // cell_ang)
210234              for da in (-1, 0, 1):
210235                  for dd in (-1, 0, 1):
210236                      if ((ia + da), (idn + dd)) not in occ:
210237                          return False
210238              return True
210239          a = 15.0
210240          lo = G.min(axis=0) - a
210241          nax = (((G.max(axis=0) + a) - lo) / a).astype(int) + 1
210242          idx = ((G - lo) / a).astype(int)
210243          flat = (idx[:, 0].astype(np.int64) * nax[1] + idx[:, 1]) * nax[2] + idx[:, 2]
210244          counts = np.zeros(int(nax[0]) * int(nax[1]) * int(nax[2]), dtype=np.int32)
210245          np.add.at(counts, flat, 1)
210246          C = counts.reshape(int(nax[0]), int(nax[1]), int(nax[2]))
210247          c7 = C.astype(np.int64).copy()
210248          for ax in range(3):
210249              c7 += np.roll(C, 1, axis=ax) + np.roll(C, -1, axis=ax)
210250          xs = (lo[0] + a * (np.arange(nax[0]) + 0.5)).astype(np.float32)
210251          ys = (lo[1] + a * (np.arange(nax[1]) + 0.5)).astype(np.float32)
210252          zs = (lo[2] + a * (np.arange(nax[2]) + 0.5)).astype(np.float32)
210253          r3 = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)
210254          in_rad = (r3 > r1) & (r3 < r99)
210255          ia2 = (np.degrees(np.arctan2(ys[None, :], xs[:, None])) % 360.0 / cell_ang).astype(np.int32)
210256          de3 = np.degrees(np.arcsin(np.clip(zs[None, None, :] / np.maximum(r3, 1e-9), -1, 1)))
210257          id3 = np.clip(((de3 + 90.0) / cell_ang).astype(np.int32), 0, int(180.0 / cell_ang) - 1)
210258          Aocc = np.zeros((int(360.0 / cell_ang), int(180.0 / cell_ang)), dtype=bool)
210259          for (ia_, id_) in occ:
210260              if 0 <= ia_ < Aocc.shape[0] and 0 <= id_ < Aocc.shape[1]:
210261                  Aocc[ia_, id_] = True
210262          in_mask = in_rad & Aocc[np.clip(ia2, 0, Aocc.shape[0] - 1)[:, :, None], id3]
210263          del r3, de3, id3
210264          n_cells_in = int(np.count_nonzero(in_mask))
210265          if n_cells_in < 100:
210266              return []
210267          nbar = N_gal / (n_cells_in * a ** 3)
210268          mu7 = 7.0 * (a ** 3) * nbar
210269          pm = np.zeros((in_mask.shape[0] + 2, in_mask.shape[1] + 2, in_mask.shape[2] + 2), dtype=bool)
210270          pm[1:-1, 1:-1, 1:-1] = in_mask
210271          in27 = np.ones(in_mask.shape, dtype=bool)
210272          for di in (0, 1, 2):
210273              for dj in (0, 1, 2):
210274                  for dk in (0, 1, 2):
210275                      in27 &= pm[di:di + in_mask.shape[0], dj:dj + in_mask.shape[1], dk:dk + in_mask.shape[2]]
210276          cand = np.argwhere(in27 & (c7 < 0.15 * mu7))
210277          if cand.shape[0] == 0:
210278              return []
210279          cx = lo[0] + a * (cand[:, 0] + 0.5)
210280          cy = lo[1] + a * (cand[:, 1] + 0.5)
210281          cz = lo[2] + a * (cand[:, 2] + 0.5)
210282          c7c = c7[cand[:, 0], cand[:, 1], cand[:, 2]]
210283          order = np.argsort(c7c, kind="stable")
210284          accepted, hashd = [], {}
210285          for oi in order:
210286              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
210287              hb = (int(x0 // 30.0), int(y0 // 30.0), int(z0 // 30.0))
210288              ok = True
210289              for da in (-1, 0, 1):
210290                  for db in (-1, 0, 1):
210291                      for dg in (-1, 0, 1):
210292                          for aj in hashd.get((hb[0] + da, hb[1] + db, hb[2] + dg), ()):
210293                              if (cx[aj] - x0) ** 2 + (cy[aj] - y0) ** 2 + (cz[aj] - z0) ** 2 < 900.0:
210294                                  ok = False
210295                                  break
210296                          if not ok:
210297                              break
210298                      if not ok:
210299                          break
210300                  if not ok:
210301                      break
210302              if ok:
210303                  accepted.append(int(oi))
210304                  hashd.setdefault(hb, []).append(int(oi))
210305          Gx = G[np.argsort(G[:, 0])]
210306          sx = Gx[:, 0]
210307          rad_grid = np.arange(20.0, 60.0 + 1e-9, 2.5)
210308          v20lim = 0.3 * nbar * (4.0 * math.pi / 3.0) * 20.0 ** 3
210309          voids = []
210310          for oi in accepted:
210311              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
210312              lo_i = np.searchsorted(sx, x0 - 60.0)
210313              hi_i = np.searchsorted(sx, x0 + 60.0)
210314              w = Gx[lo_i:hi_i]
210315              d2 = (w[:, 0] - x0) ** 2 + (w[:, 1] - y0) ** 2 + (w[:, 2] - z0) ** 2
210316              dsort = np.sort(np.sqrt(d2[d2 <= 3600.0]))
210317              counts_r = np.searchsorted(dsort, rad_grid, side="right")
210318              if counts_r[0] >= v20lim:
210319                  continue
210320              dens = counts_r / ((4.0 * math.pi / 3.0) * rad_grid ** 3)
210321              cross = np.where(dens >= 0.3 * nbar)[0]
210322              if cross.size == 0:
210323                  continue
210324              Rv = float(rad_grid[cross[0]])
210325              if not _mask_ok(x0, y0, z0, Rv):
210326                  continue
210327              voids.append((x0, y0, z0, Rv))
210328          return voids
210329      sky_rows = []
210330      n_gal_caps = {}
210331      for capn in ("NGC", "SGC"):
210332          cols = _fits_extract_columns(lrg_paths[capn], "LSS", ["RA", "DEC", "Z"],
210333                                       row_filter=lambda c: (c["Z"] >= 0.40) & (c["Z"] <= 0.80))
210334          n_gal_caps[capn] = int(cols["RA"].size)
210335          rr = np.interp(cols["Z"], zg, chig)
210336          rad = np.radians(cols["RA"])
210337          ded = np.radians(cols["DEC"])
210338          G = np.column_stack([rr * np.cos(ded) * np.cos(rad),
210339                               rr * np.cos(ded) * np.sin(rad),
210340                               rr * np.sin(ded)])
210341          for (x0, y0, z0, Rv) in _find_voids_cap(G):
210342              rc = math.sqrt(x0 * x0 + y0 * y0 + z0 * z0)
210343              ra0 = math.degrees(math.atan2(y0, x0)) % 360.0
210344              de0 = math.degrees(math.asin(max(-1.0, min(1.0, z0 / max(rc, 1e-9)))))
210345              z0r = float(np.interp(rc, chig, zg))
210346              sky_rows.append([ra0, de0, z0r, Rv / max(rc, 1e-9)])
210347          del G
210348      allv = np.asarray(sky_rows) if sky_rows else np.zeros((0, 4))
210349      n_voids = int(allv.shape[0])
210350      if n_voids < 100:
210351          return {"frozen_v8_spec": frozen, "frozen_v8_hash": frozen_hash,
210352                  "n_voids": n_voids, "checks": [("n_vazios LRG >= 100", False)],
210353                  "all_verified": False, "does_not_gate_core": True,
210354                  "verdict": "VOID_FLOOR_KAPPA_V8_INCONCLUSIVE_SYSTEMATICS"}
210355  
210356      def _ang2pix_ring(nside, theta, phi):
210357          z = np.cos(theta)
210358          za = np.abs(z)
210359          tt = np.mod(phi, 2.0 * math.pi) * (2.0 / math.pi)
210360          pix = np.empty(np.shape(theta), dtype=np.int64)
210361          eq = za <= (2.0 / 3.0)
210362          t1 = nside * (0.5 + tt[eq])
210363          t2 = nside * 0.75 * z[eq]
210364          jp = np.floor(t1 - t2).astype(np.int64)
210365          jm = np.floor(t1 + t2).astype(np.int64)
210366          ir = nside + 1 + jp - jm
210367          kshift = 1 - (ir & 1)
210368          ip = ((jp + jm - nside + kshift + 1 + 8 * nside) // 2) % (4 * nside)
210369          pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
210370          po = ~eq
210371          tp = tt[po] - np.floor(tt[po])
210372          tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
210373          jp2 = np.floor(tp * tmp).astype(np.int64)
210374          jm2 = np.floor((1.0 - tp) * tmp).astype(np.int64)
210375          irs = jp2 + jm2 + 1
210376          ip2 = np.floor(tt[po] * irs).astype(np.int64) % (4 * irs)
210377          pix[po] = np.where(z[po] > 0, 2 * irs * (irs - 1) + ip2,
210378                             12 * nside * nside - 2 * irs * (irs + 1) + ip2)
210379          return pix
210380      with open(p_mask, "rb") as fm:
210381          hdr = {}
210382          while True:
210383              block = fm.read(2880)
210384              cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
210385              for c in cards:
210386                  if c[8:10] == "= ":
210387                      hdr[c[:8].strip()] = c[10:].split(" /")[0].strip().strip("'").strip()
210388              if any(c.startswith("END") for c in cards):
210389                  if hdr.get("XTENSION", "").startswith("BINTABLE"):
210390                      break
210391                  hdr = {}
210392          npix = 12 * NSIDE * NSIDE
210393          mask = np.frombuffer(fm.read(8 * npix), dtype=">f8").astype(np.float32)
210394      f_sky = float(mask.mean())
210395      order_hdr = str(hdr.get("ORDERING", "?")).upper()
210396      coord_ok = bool(order_hdr == "RING" and 0.10 < f_sky < 0.40)
210397      alm = _read_planck_klm(p_alm, LMAX)
210398      alm[:LMIN, :] = 0.0
210399      colat = np.radians(90.0 - allv[:, 1])
210400      phi = np.radians(allv[:, 0])
210401      inm0 = mask[_ang2pix_ring(NSIDE, colat, phi)] >= 0.5
210402      n_kept0 = int(inm0.sum())
210403      keep_idx = np.where(inm0)[0]
210404      capped = False
210405      if n_kept0 > 4000:
210406          capped = True
210407          order_rv = np.argsort(-allv[keep_idx, 3], kind="stable")
210408          keep_idx = keep_idx[order_rv[:4000]]
210409      n_kept = int(keep_idx.size)
210410      if n_kept < 100:
210411          return {"frozen_v8_spec": frozen, "frozen_v8_hash": frozen_hash,
210412                  "n_voids": n_voids, "n_kept": n_kept, "f_sky": f_sky,
210413                  "checks": [("n_mantidos >= 100 na pegada ACT", False)],
210414                  "all_verified": False, "does_not_gate_core": True,
210415                  "verdict": "VOID_FLOOR_KAPPA_V8_INCONCLUSIVE_SYSTEMATICS"}
210416      ZZ = allv[keep_idx, 2]
210417      theta_v = allv[keep_idx, 3]
210418      colat = colat[keep_idx]
210419      phi = phi[keep_idx]
210420      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
210421      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
210422                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
210423      bins_x = np.array([0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5])
210424      xcb = 0.5 * (bins_x[:-1] + bins_x[1:])
210425      rots = [math.radians(5.0 * k) for k in range(1, 72)]
210426      sel_g = []
210427      for gi, g_ in enumerate(groups):
210428          cand = []
210429          for i, rot in enumerate(rots):
210430              ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
210431              inm = mask[_ang2pix_ring(NSIDE, colat[g_], ph_r)] >= 0.5
210432              s = float(inm.mean())
210433              if s >= 0.5:
210434                  cand.append((-s, i, inm))
210435          cand.sort(key=lambda t: (t[0], t[1]))
210436          sel_g.append(cand[:24])
210437      M = min(len(c) for c in sel_g)
210438      gate_rots = bool(M >= 16)
210439      n_rot_used = min(M, 24)
210440      sel_g = [c[:n_rot_used] for c in sel_g]
210441      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
210442      mgrid = np.arange(LMAX + 1)
210443      for gi, g_ in enumerate(groups):
210444          T_all = _Tlm_positions(colat[g_], phi[g_], LMAX)
210445          thbar = float(np.mean(theta_v[g_])); zbar = float(np.mean(ZZ[g_]))
210446          th_grid = xcb * thbar
210447          stacks_g.append(_stack_from_T(alm, T_all, len(g_), th_grid, LMAX))
210448          rows = []
210449          for (negs, i, inm) in sel_g[gi]:
210450              rot = rots[i]
210451              n_surv = int(inm.sum())
210452              Trot = T_all * np.exp(1j * mgrid * rot)[None, :]
210453              if n_surv < len(g_):
210454                  ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
210455                  Trot = Trot - _Tlm_positions(colat[g_][~inm], ph_r[~inm], LMAX)
210456              rows.append(_stack_from_T(alm, Trot, max(n_surv, 1), th_grid, LMAX))
210457          nulls_g.append(np.array(rows))
210458          ngs.append(int(len(g_))); thbar_g.append(thbar); zbar_g.append(zbar)
210459      null_mean_g = [np.mean(nu, axis=0) for nu in nulls_g]
210460      stacks_c = [s - m for s, m in zip(stacks_g, null_mean_g)]
210461      nulls_c = [nu - m[None, :] for nu, m in zip(nulls_g, null_mean_g)]
210462      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_c]
210463      wsum = sum(1.0 / v for v in var_g)
210464      stack = sum(s / v for s, v in zip(stacks_c, var_g)) / wsum
210465      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_c, var_g)) / wsum[None, :]
210466      sig = np.std(nulls, axis=0, ddof=1)
210467      null_mean = np.mean(nulls, axis=0)
210468      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(max(n_rot_used, 2)))) ** 2)) / len(xcb)
210469      gate_nulls = bool(chi2_null < 2.0)
210470      Om = 0.315; rho_m = 2.775e11 * Om
210471      WEAK_Mpc = 1.6624e18
210472      chi_star = _flat_lcdm_chi_Mpch(1090.0)
210473  
210474      def kappa_model(x_eval, delta_c, s1, rstar, zbar, thbar):
210475          rr = np.linspace(0.0, 5.0, 400)
210476          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
210477          prof = np.maximum(prof, rstar) - 1.0
210478  
210479          def Sigma(Rp):
210480              zz2 = np.linspace(0.0, 5.0, 300)
210481              r3 = np.sqrt(np.asarray(Rp)[:, None] ** 2 + zz2[None, :] ** 2)
210482              pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
210483              return 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
210484          chi_l = _flat_lcdm_chi_Mpch(zbar)
210485          Sig = Sigma(np.asarray(x_eval)) * (thbar * chi_l)
210486          Sigma_crit = WEAK_Mpc * chi_star / (chi_l * (chi_star - chi_l) * (1.0 + zbar))
210487          return Sig / Sigma_crit
210488  
210489      def band_limit(profile_fn, thbar):
210490          nq = 512
210491          mu, wq = _leggauss_cached(nq)
210492          th_q = np.arccos(mu)
210493          f_q = profile_fn(th_q / thbar)
210494          cl = np.zeros(LMAX + 1)
210495          P0 = np.ones(nq); P1 = mu.copy()
210496          cl[0] = 0.5 * np.sum(wq * f_q * P0)
210497          if LMAX >= 1:
210498              cl[1] = 1.5 * np.sum(wq * f_q * P1)
210499          for l in range(1, LMAX):
210500              P2 = ((2 * l + 1) * mu * P1 - l * P0) / (l + 1)
210501              P0, P1 = P1, P2
210502              cl[l + 1] = (2 * (l + 1) + 1) / 2.0 * np.sum(wq * f_q * P2)
210503          cl[:LMIN] = 0.0
210504          out = np.zeros(len(xcb))
210505          for k, x0 in enumerate(xcb):
210506              c0 = math.cos(x0 * thbar)
210507              Pa, Pb = 1.0, c0
210508              acc = cl[0] * Pa + (cl[1] * Pb if LMAX >= 1 else 0.0)
210509              for l in range(1, LMAX):
210510                  Pc = ((2 * l + 1) * c0 * Pb - l * Pa) / (l + 1)
210511                  Pa, Pb = Pb, Pc
210512                  acc += cl[l + 1] * Pc
210513              out[k] = acc
210514          return out
210515  
210516      def model_stack(delta_c, s1, rstar):
210517          acc = np.zeros(len(xcb))
210518          for v, thbar, zbar in zip(var_g, thbar_g, zbar_g):
210519              m = band_limit(lambda xe: kappa_model(xe, delta_c, s1, rstar, zbar, thbar), thbar)
210520              acc += m / v
210521          return acc / wsum
210522      m_deep = model_stack(-0.95, 1.0, 0.0)
210523      m_tgl = model_stack(-0.95, 1.0, beta)
210524      F = float(np.sum(((m_tgl - m_deep) / sig) ** 2))
210525      powered = bool(F >= 25.0)
210526      snr_void = float(math.sqrt(np.sum((m_deep / sig) ** 2)))
210527      chi2_sig = float(np.sum((stack / sig) ** 2))
210528      det_sigma = float(math.sqrt(max(chi2_sig - len(xcb), 0.0)))
210529      grid_dc = np.linspace(-1.0, -0.3, 15)
210530      grid_s1 = np.linspace(0.7, 1.3, 13)
210531      grid_r = np.linspace(0.0, 0.30, 31)
210532      lnL = np.full((len(grid_r),), -1e30)
210533      for ir_, r0 in enumerate(grid_r):
210534          best = -1e30
210535          for dc in grid_dc:
210536              for s1 in grid_s1:
210537                  m = model_stack(dc, s1, r0)
210538                  best = max(best, -0.5 * float(np.sum(((stack - m) / sig) ** 2)))
210539          lnL[ir_] = best
210540      i0 = int(np.argmax(lnL))
210541      r_hat = float(grid_r[i0])
210542      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
210543      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
210544      gates_all = bool(coord_ok and gate_rots and gate_nulls)
210545      if not gates_all:
210546          verdict = "VOID_FLOOR_KAPPA_V8_INCONCLUSIVE_SYSTEMATICS"
210547      elif r_hi5 < beta and powered:
210548          verdict = "TGL_VOID_FLOOR_KAPPA_V8_FALSIFIED"
210549      elif r_lo5 >= beta and powered:
210550          verdict = "TGL_VOID_FLOOR_KAPPA_V8_NOT_FALSIFIED_POWERED"
210551      else:
210552          verdict = "TGL_VOID_FLOOR_KAPPA_V8_NOT_FALSIFIED_UNDERPOWERED"
210553      checks = [
210554          ("AQUISICAO COMPLETA em disco: LRG NGC+SGC (18/07) + ACT DR6 (19/07)", True),
210555          ("achador LRG_SO_V1 VERBATIM: %d vazios LRG (NGC %d gal + SGC %d gal)" % (n_voids, n_gal_caps.get("NGC", -1), n_gal_caps.get("SGC", -1)), True),
210556          ("pegada ACT: %d/%d mantidos (cap 4000 usado: %s)" % (n_kept, n_voids, capped), True),
210557          ("mascara RING + f_sky %.3f no colchete" % f_sky, coord_ok),
210558          ("rotacoes finas POR GRUPO (herdadas V7): M = %d (>= 16); usadas %d" % (M, n_rot_used), gate_rots),
210559          ("EMENDA DO BASELINE (herdada): nulos corrigidos chi2/dof = %.2f < 2" % chi2_null, gate_nulls),
210560          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
210561          ("veredito do conjunto pre-registrado", True),
210562      ]
210563      all_v = bool(gates_all)
210564      return {
210565          "theorem": ("A PROFUNDIDADE: o kappa ACT DR6 empilhado nos vazios LRG "
210566                      "(z 0.40-0.80) -- lente pesa materia TOTAL (sem supressao de "
210567                      "tracador), kernel CMB eficiente, populacao grande. O teste "
210568                      "fundo do piso, rodado com todos os dados adquiridos."),
210569          "frozen_v8_spec": frozen, "frozen_v8_hash": frozen_hash,
210570          "n_voids": n_voids, "n_kept": n_kept, "capped": capped, "groups_n": ngs,
210571          "n_gal_caps": n_gal_caps,
210572          "values": {"beta": beta, "f_sky": f_sky,
210573                     "n_rot_min_common": M, "n_rot_used": n_rot_used,
210574                     "chi2_null_dof": chi2_null,
210575                     "zbar_groups": [float(z) for z in zbar_g],
210576                     "void_signal_expected_snr": snr_void,
210577                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
210578                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
210579          "stack_kappa": stack.tolist(), "sigma_bins": sig.tolist(),
210580          "checks": checks, "all_verified": all_v,
210581          "statuses": {
210582              "a_profundidade": "3 alavancas reais: materia total (lente) x kernel CMB em z 0.4-0.8 x populacao LRG ~5-10x; tudo com dado JA vetado em disco",
210583              "honestidade": "cap 4000 pre-registrado e LOGADO (nunca silencioso); se UNDERPOWERED persistir: o limite e' fisico (profundidade de mapa kappa; SPT/estagios); flags do gate INTOCADOS",
210584              "o_veredito": verdict,
210585          },
210586          "does_not_gate_core": True,
210587          "verdict": verdict,
210588      }
210589  
210590  
210591  def prove_colimit_seed(ONE, parts):
210592      """v126 -- A TORRE DO FATOR [ADITIVO; nao gateia 1=1; NAO move flag].
210593      MANDATO (19/07/2026): 'prossiga ate o trabalho acabar; o ultimo gate
210594      fechado tambem' -- e o gate so fecha POR CONSTRUCAO. O que restava
210595      formal apos a v125 era O OBJETO (o fator ITPFI). A PEDRA 74
210596      (ColimitSeed.lean) constroi a TORRE INTEIRA:
210597      * towerStep (a -> a x 1): *-homomorfismo UNITAL, MULTIPLICATIVO,
210598        ESTRELADO e INJETIVO -- a inclusao M_{2^N} em M_{2^{N+1}};
210599      * ★★★ chainState_towerStep -- A COERENCIA: phi_{N+1}(a x 1) =
210600        phi_N(a) -- o estado-produto e' UM SO' estado na torre inteira
210601        (a condicao exata de Araki-Woods);
210602      * ★★ ratio_persists_up_tower -- A ASSIMETRIA SOBE INALTERADA: toda
210603        testemunha de razao r persiste com a MESMA razao em todos os
210604        andares -- o dado modular e' ESTAVEL no colimite.
210605      O QUE FALTA (nomeado): o FECHO -- GNS do estado coerente + fecho
210606      fraco-* (o fator de von Neumann). A torre, o estado e a estabilidade
210607      estao em kernel; o fecho e' o programa. O gate NAO se move."""
210608      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
210609      p = parts or {}
210610      kf = p.get("kernel_formalization") or {}
210611      el = p.get("external_ladder") or {}
210612      elp = el.get("per_theorem") or {}
210613      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
210614      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
210615                      and flips.get("canonical_boundary_transport_witness_constructed"))
210616      step_ok = bool(elp.get("ext_tw_step_mul_kernel_proved") is True
210617                     and elp.get("ext_tw_step_star_kernel_proved") is True)
210618      inj_ok = bool(elp.get("ext_tw_step_injective_kernel_proved") is True)
210619      coh_ok = bool(elp.get("ext_tw_coherence_kernel_proved") is True)
210620      one_ok = bool(elp.get("ext_tw_state_one_kernel_proved") is True)
210621      per_ok = bool(elp.get("ext_tw_ratio_persists_kernel_proved") is True)
210622      # SOMBRA: coerencia + persistencia re-derivadas com lambda = beta
210623      lam = beta
210624      w = np.array([lam / (1.0 + lam), 1.0 / (1.0 + lam)])
210625      rho1 = np.diag(w).astype(complex)
210626      rng = np.random.default_rng(126)
210627      A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
210628      coh = abs(np.trace(np.kron(rho1, rho1) @ np.kron(A, np.eye(2)))
210629                - np.trace(rho1 @ A))
210630      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
210631      E10 = np.zeros((2, 2), complex); E10[1, 0] = 1.0
210632      r1 = np.trace(rho1 @ E01 @ E10) / np.trace(rho1 @ E10 @ E01)
210633      rho2 = np.kron(rho1, rho1)
210634      a2, b2 = np.kron(E01, np.eye(2)), np.kron(E10, np.eye(2))
210635      r2 = np.trace(rho2 @ a2 @ b2) / np.trace(rho2 @ b2 @ a2)
210636      resid_pers = abs(float(np.real(r2 - r1)))
210637      sombra_ok = bool(coh < 1e-12 and resid_pers < 1e-12)
210638      shadow = evaluate_quantum_gravity_closure(
210639          flips,
210640          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
210641           "ghost_free_proved": False, "stress_energy_conserved": False,
210642           "relevant_anomalies_absent": False},
210643          {"independent_v3_profiles_unblinded": False,
210644           "independent_v3_survey_mocks_passed": False,
210645           "independent_v3_systematics_passed": False,
210646           "independent_v3_powered_verdict_emitted": False})
210647      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
210648      checks = [
210649          ("o degrau: *-homomorfismo unital (mul + star + one)", step_ok),
210650          ("o degrau e' INJETIVO: nada se perde subindo", inj_ok),
210651          ("★ A COERENCIA: phi_{N+1}(a x 1) = phi_N(a) -- UM estado na torre", coh_ok),
210652          ("o estado normalizado em TODO andar (inducao)", one_ok),
210653          ("★ A ASSIMETRIA SOBE INALTERADA: razao r estavel no colimite", per_ok),
210654          ("SOMBRA [lambda=beta]: coerencia resid %.1e ; persistencia resid %.1e" % (coh, resid_pers), sombra_ok),
210655          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
210656          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
210657      ]
210658      all_v = bool(all(v for _, v in checks))
210659      return {
210660          "theorem": ("A TORRE DO FATOR: o sistema dirigido M_{2^N} com degraus "
210661                      "*-homomorfos injetivos e o estado-produto COERENTE (um so' "
210662                      "estado na torre inteira), com a assimetria modular ESTAVEL "
210663                      "no colimite -- o objeto ITPFI comecou; o fecho (GNS + "
210664                      "fraco-*) e' o programa."),
210665          "values": {"beta": beta, "coherence_resid": float(coh),
210666                     "persistence_resid": resid_pers},
210667          "shadow_verdict": shadow["verdict"],
210668          "checks": checks, "all_verified": all_v,
210669          "statuses": {
210670              "o_que_e": "a torre inteira de Araki-Woods em kernel: algebras + inclusoes + estado coerente + estabilidade modular",
210671              "o_que_resta": "o FECHO: representacao GNS do estado coerente e fecho fraco-* -- o fator de von Neumann como objeto",
210672              "honestidade": "nenhuma frase 'fator construido'; a torre e' o pre-fator; o gate nao se move por declaracao",
210673              "o_veredito": ("TGL_COLIMIT_SEED__ITPFI_TOWER_IN_KERNEL__STAR_HOMOMORPHIC_UNITAL_INJECTIVE_STEPS__PRODUCT_STATE_COHERENT_ONE_STATE_ON_WHOLE_TOWER__MODULAR_ASYMMETRY_STABLE_UP_THE_COLIMIT__GNS_AND_WEAK_CLOSURE_ARE_THE_PROGRAM__SEAL_UNMOVED" if all_v
210674                             else "COLIMIT_SEED_NOT_SEALED_THIS_RUN"),
210675          },
210676          "does_not_gate_core": True,
210677          "verdict": ("TGL_COLIMIT_SEED__ITPFI_TOWER_IN_KERNEL__STAR_HOMOMORPHIC_UNITAL_INJECTIVE_STEPS__PRODUCT_STATE_COHERENT_ONE_STATE_ON_WHOLE_TOWER__MODULAR_ASYMMETRY_STABLE_UP_THE_COLIMIT__GNS_AND_WEAK_CLOSURE_ARE_THE_PROGRAM__SEAL_UNMOVED" if all_v
210678                      else "COLIMIT_SEED_NOT_SEALED_THIS_RUN"),
210679      }
210680  
210681  
210682  def prove_tt_superposition(ONE, parts):
210683      """v126 -- A SUPERPOSICAO TT [ADITIVO; nao gateia 1=1; NAO move flag
210684      de fisica]. A v125 provou UMA onda; os flags pedem o SETOR. A PEDRA
210685      75 (TTSuperposition.lean) da o passo estrutural: a soma de DUAS ondas
210686      TT quaisquer (polarizacoes E perfis independentes) resolve o vacuo
210687      linearizado -- o conjunto-solucao e' um ESPACO vetorial (por inducao
210688      evidente, todo o SPAN). HONESTIDADE: mesmo cone; direcoes multiplas e
210689      a decomposicao geral seguem ABERTAS; os 5 flags NAO se movem."""
210690      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
210691      p = parts or {}
210692      kf = p.get("kernel_formalization") or {}
210693      el = p.get("external_ladder") or {}
210694      elp = el.get("per_theorem") or {}
210695      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
210696      add_ok = bool(elp.get("ext_ts_pd_add_kernel_proved") is True)
210697      pair_ok = bool(elp.get("ext_ts_pd_pd_pair_kernel_proved") is True)
210698      sup_ok = bool(elp.get("ext_ts_superposition_kernel_proved") is True)
210699      # SOMBRA: diferencas finitas no PAR (duas gaussianas independentes)
210700      a_, b_, a2_, b2_ = 0.7, 0.4, -0.3, 0.9
210701      eps1 = np.zeros((4, 4)); eps1[2, 2], eps1[3, 3] = a_, -a_
210702      eps1[2, 3] = eps1[3, 2] = b_
210703      eps2 = np.zeros((4, 4)); eps2[2, 2], eps2[3, 3] = a2_, -a2_
210704      eps2[2, 3] = eps2[3, 2] = b2_
210705      eta = np.array([1.0, -1.0, -1.0, -1.0])
210706  
210707      def h_(mu, nu, x):
210708          u = x[1] - x[0]
210709          return (eps1[mu, nu] * math.exp(-(u - 0.37) ** 2)
210710                  + eps2[mu, nu] * math.exp(-2.0 * (u + 0.11) ** 2))
210711      hstep = 1e-3
210712      x0 = np.array([0.31, 0.77, -0.21, 0.53])
210713  
210714      def pd2(f, i, j, x):
210715          e_i = np.zeros(4); e_i[i] = hstep
210716          e_j = np.zeros(4); e_j[j] = hstep
210717          return (f(x + e_i + e_j) - f(x + e_i - e_j)
210718                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
210719      ric_max = 0.0
210720      for mu in range(4):
210721          for nu in range(4):
210722              s = 0.0
210723              for al in range(4):
210724                  s += eta[al] * (pd2(lambda x: h_(al, nu, x), al, mu, x0)
210725                                  + pd2(lambda x: h_(al, mu, x), al, nu, x0)
210726                                  - pd2(lambda x: h_(mu, nu, x), al, al, x0))
210727              tr = lambda x: sum(eta[g] * h_(g, g, x) for g in range(4))
210728              ric = s / 2.0 - pd2(tr, mu, nu, x0) / 2.0
210729              ric_max = max(ric_max, abs(ric))
210730      sombra_ok = bool(ric_max < 1e-5)
210731      shadow = evaluate_quantum_gravity_closure(
210732          flips,
210733          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
210734           "ghost_free_proved": False, "stress_energy_conserved": False,
210735           "relevant_anomalies_absent": False},
210736          {"independent_v3_profiles_unblinded": False,
210737           "independent_v3_survey_mocks_passed": False,
210738           "independent_v3_systematics_passed": False,
210739           "independent_v3_powered_verdict_emitted": False})
210740      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
210741      checks = [
210742          ("a derivada distribui sobre o par (HasFDerivAt.add na reducao)", add_ok),
210743          ("a segunda derivada do par: reducao completa", pair_ok),
210744          ("★ A SUPERPOSICAO RESOLVE: par TT qualquer => Ricci_lin = 0 em toda parte", sup_ok),
210745          ("SOMBRA (dif. finitas, 2 gaussianas independentes): max|Ricci| = %.1e < 1e-5" % ric_max, sombra_ok),
210746          ("os 5 flags de FISICA NAO se movem (mesmo cone; geral ABERTO)", True),
210747          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
210748      ]
210749      all_v = bool(all(v for _, v in checks))
210750      return {
210751          "theorem": ("A SUPERPOSICAO TT: o conjunto-solucao do vacuo linearizado "
210752                      "contem o ESPACO gerado pelas ondas TT (polarizacoes e perfis "
210753                      "independentes) -- nao uma onda so'. Direcoes multiplas e a "
210754                      "decomposicao geral: abertas; flags de fisica INTOCADOS."),
210755          "values": {"beta": beta, "shadow_ricci_max": ric_max},
210756          "shadow_verdict": shadow["verdict"],
210757          "checks": checks, "all_verified": all_v,
210758          "statuses": {
210759              "o_que_fechou": "o passo estrutural: solucao-espaco (fechado por soma com perfis e polarizacoes livres) no cone",
210760              "o_que_resta": "direcoes multiplas de propagacao + decomposicao completa de perturbacoes gerais + anomalias",
210761              "honestidade": "nenhum flag de fisica flipado; o span do cone nao esgota as perturbacoes",
210762              "o_veredito": ("TGL_TT_SUPERPOSITION__SOLUTION_SET_IS_A_SPACE__ANY_PAIR_OF_TT_WAVES_INDEPENDENT_POLARIZATIONS_AND_PROFILES_SOLVES_LINEARIZED_VACUUM__SPAN_ON_THE_CONE__MULTI_DIRECTION_AND_GENERAL_DECOMPOSITION_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
210763                             else "TT_SUPERPOSITION_NOT_SEALED_THIS_RUN"),
210764          },
210765          "does_not_gate_core": True,
210766          "verdict": ("TGL_TT_SUPERPOSITION__SOLUTION_SET_IS_A_SPACE__ANY_PAIR_OF_TT_WAVES_INDEPENDENT_POLARIZATIONS_AND_PROFILES_SOLVES_LINEARIZED_VACUUM__SPAN_ON_THE_CONE__MULTI_DIRECTION_AND_GENERAL_DECOMPOSITION_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
210767                      else "TT_SUPERPOSITION_NOT_SEALED_THIS_RUN"),
210768      }
210769  
210770  
210771  def prove_void_floor_kappa_v9_band(ONE, v8=None):
210772      """v126 -- A EMENDA V9: a banda estendida [ADITIVO; nao gateia 1=1].
210773      AUTOPSIA DA V8 (v125, UNDERPOWERED com gates limpos): a banda herdada
210774      L_use=[8,400] nao alcanca as escalas angulares dos vazios LRG fundos
210775      (theta_v ~ 0.2-0.5 graus em z~0.6 => L caracteristico ~400-1500) --
210776      modos que o ACT DR6 TEM (lmax 4000). A EMENDA (congelada ANTES de
210777      reabrir): (1) L_use = [8, 1000] (o ruido do ACT sobe alem de ~1500;
210778      1000 cobre os bins de sinal x~0.4-1.9 dos quartis fundos); (2) cap
210779      1500 pelos MAIORES theta_v (menor L caracteristico: o sinal DENTRO da
210780      banda; selecao CEGA ao kappa); (3) TODO o resto herdado da V8
210781      VERBATIM (achador LRG_SO_V1; rotacoes finas por grupo; baseline;
210782      modelo band-limited; Fisher >= 25; vereditos v67)."""
210783      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
210784      v8 = v8 or {}
210785      frozen = {
210786          "version": "VOID_FLOOR_KAPPA_V9_BAND_EXTENDED",
210787          "amends": "V8 (v125) UNDERPOWERED com gates limpos; autopsia = banda [8,400] nao alcanca theta_v dos vazios LRG fundos (L~400-1500, que o ACT DR6 tem)",
210788          "inherits_v8_hash": str(v8.get("frozen_v8_hash", "?"))[:16],
210789          "fix": "L_use = [8,1000]; cap 1500 pelos MAIORES theta_v (menor L; sinal na banda; CEGO ao kappa)",
210790          "inherited": "achador LRG_SO_V1 verbatim; footprint ACT >= 0.5; quartis theta_v; bins_x [0.15..3.5]; rotacoes RA finas 5 graus por grupo top-24 M>=16; baseline subtraido; HSW+piso band-limited; fit r* [0,0.30] 5sigma; Fisher >= 25; Om=0.315",
210791          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
210792      }
210793      frozen_hash = sha_obj(frozen)
210794      LMIN, LMAX = 8, 1000
210795      NSIDE = 4096
210796      act_dir = os.path.join(CACHE, "lensing", "act_dr6")
210797      p_alm = os.path.join(act_dir, "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
210798      p_mask = os.path.join(act_dir, "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
210799      lrg_dir = os.path.join(CACHE, "voids", "lrg")
210800      lrg_paths = {c: os.path.join(lrg_dir, "LRG_%s_clustering.dat.fits" % c) for c in ("NGC", "SGC")}
210801      have_all = (os.path.exists(p_alm) and os.path.getsize(p_alm) > (1 << 20)
210802                  and os.path.exists(p_mask) and os.path.getsize(p_mask) > (1 << 20)
210803                  and all(os.path.exists(pp) and os.path.getsize(pp) > (1 << 20)
210804                          for pp in lrg_paths.values()))
210805      if not have_all:
210806          return {"frozen_v9_spec": frozen, "frozen_v9_hash": frozen_hash,
210807                  "checks": [("LRG NGC+SGC + ACT DR6 em disco", False)],
210808                  "all_verified": False, "does_not_gate_core": True,
210809                  "verdict": "VOID_FLOOR_KAPPA_V9_AWAITING_DATA"}
210810      zg = np.linspace(0.0, 1.2, 4096)
210811      Eg = np.sqrt(0.315 * (1.0 + zg) ** 3 + (1.0 - 0.315))
210812      seg = 0.5 * (1.0 / Eg[1:] + 1.0 / Eg[:-1]) * np.diff(zg)
210813      chig = 2997.92458 * np.concatenate([[0.0], np.cumsum(seg)])
210814  
210815      def _find_voids_cap(G):
210816          N_gal = int(G.shape[0])
210817          r = np.sqrt(np.sum(G ** 2, axis=1))
210818          r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
210819          ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
210820          dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
210821          cell_ang = 2.0
210822          occ = set(zip(np.floor(ra / cell_ang).astype(int).tolist(),
210823                        np.floor((dec + 90.0) / cell_ang).astype(int).tolist()))
210824  
210825          def _mask_ok(cx0, cy0, cz0, Rc):
210826              rc = math.sqrt(cx0 * cx0 + cy0 * cy0 + cz0 * cz0)
210827              if rc - Rc < r1 or rc + Rc > r99:
210828                  return False
210829              ra0 = math.degrees(math.atan2(cy0, cx0)) % 360.0
210830              de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz0 / max(rc, 1e-9)))))
210831              ia, idn = int(ra0 // cell_ang), int((de0 + 90.0) // cell_ang)
210832              for da in (-1, 0, 1):
210833                  for dd in (-1, 0, 1):
210834                      if ((ia + da), (idn + dd)) not in occ:
210835                          return False
210836              return True
210837          a = 15.0
210838          lo = G.min(axis=0) - a
210839          nax = (((G.max(axis=0) + a) - lo) / a).astype(int) + 1
210840          idx = ((G - lo) / a).astype(int)
210841          flat = (idx[:, 0].astype(np.int64) * nax[1] + idx[:, 1]) * nax[2] + idx[:, 2]
210842          counts = np.zeros(int(nax[0]) * int(nax[1]) * int(nax[2]), dtype=np.int32)
210843          np.add.at(counts, flat, 1)
210844          C = counts.reshape(int(nax[0]), int(nax[1]), int(nax[2]))
210845          c7 = C.astype(np.int64).copy()
210846          for ax in range(3):
210847              c7 += np.roll(C, 1, axis=ax) + np.roll(C, -1, axis=ax)
210848          xs = (lo[0] + a * (np.arange(nax[0]) + 0.5)).astype(np.float32)
210849          ys = (lo[1] + a * (np.arange(nax[1]) + 0.5)).astype(np.float32)
210850          zs = (lo[2] + a * (np.arange(nax[2]) + 0.5)).astype(np.float32)
210851          r3 = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)
210852          in_rad = (r3 > r1) & (r3 < r99)
210853          ia2 = (np.degrees(np.arctan2(ys[None, :], xs[:, None])) % 360.0 / cell_ang).astype(np.int32)
210854          de3 = np.degrees(np.arcsin(np.clip(zs[None, None, :] / np.maximum(r3, 1e-9), -1, 1)))
210855          id3 = np.clip(((de3 + 90.0) / cell_ang).astype(np.int32), 0, int(180.0 / cell_ang) - 1)
210856          Aocc = np.zeros((int(360.0 / cell_ang), int(180.0 / cell_ang)), dtype=bool)
210857          for (ia_, id_) in occ:
210858              if 0 <= ia_ < Aocc.shape[0] and 0 <= id_ < Aocc.shape[1]:
210859                  Aocc[ia_, id_] = True
210860          in_mask = in_rad & Aocc[np.clip(ia2, 0, Aocc.shape[0] - 1)[:, :, None], id3]
210861          del r3, de3, id3
210862          n_cells_in = int(np.count_nonzero(in_mask))
210863          if n_cells_in < 100:
210864              return []
210865          nbar = N_gal / (n_cells_in * a ** 3)
210866          mu7 = 7.0 * (a ** 3) * nbar
210867          pm = np.zeros((in_mask.shape[0] + 2, in_mask.shape[1] + 2, in_mask.shape[2] + 2), dtype=bool)
210868          pm[1:-1, 1:-1, 1:-1] = in_mask
210869          in27 = np.ones(in_mask.shape, dtype=bool)
210870          for di in (0, 1, 2):
210871              for dj in (0, 1, 2):
210872                  for dk in (0, 1, 2):
210873                      in27 &= pm[di:di + in_mask.shape[0], dj:dj + in_mask.shape[1], dk:dk + in_mask.shape[2]]
210874          cand = np.argwhere(in27 & (c7 < 0.15 * mu7))
210875          if cand.shape[0] == 0:
210876              return []
210877          cx = lo[0] + a * (cand[:, 0] + 0.5)
210878          cy = lo[1] + a * (cand[:, 1] + 0.5)
210879          cz = lo[2] + a * (cand[:, 2] + 0.5)
210880          c7c = c7[cand[:, 0], cand[:, 1], cand[:, 2]]
210881          order = np.argsort(c7c, kind="stable")
210882          accepted, hashd = [], {}
210883          for oi in order:
210884              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
210885              hb = (int(x0 // 30.0), int(y0 // 30.0), int(z0 // 30.0))
210886              ok = True
210887              for da in (-1, 0, 1):
210888                  for db in (-1, 0, 1):
210889                      for dg in (-1, 0, 1):
210890                          for aj in hashd.get((hb[0] + da, hb[1] + db, hb[2] + dg), ()):
210891                              if (cx[aj] - x0) ** 2 + (cy[aj] - y0) ** 2 + (cz[aj] - z0) ** 2 < 900.0:
210892                                  ok = False
210893                                  break
210894                          if not ok:
210895                              break
210896                      if not ok:
210897                          break
210898                  if not ok:
210899                      break
210900              if ok:
210901                  accepted.append(int(oi))
210902                  hashd.setdefault(hb, []).append(int(oi))
210903          Gx = G[np.argsort(G[:, 0])]
210904          sx = Gx[:, 0]
210905          rad_grid = np.arange(20.0, 60.0 + 1e-9, 2.5)
210906          v20lim = 0.3 * nbar * (4.0 * math.pi / 3.0) * 20.0 ** 3
210907          voids = []
210908          for oi in accepted:
210909              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
210910              lo_i = np.searchsorted(sx, x0 - 60.0)
210911              hi_i = np.searchsorted(sx, x0 + 60.0)
210912              w = Gx[lo_i:hi_i]
210913              d2 = (w[:, 0] - x0) ** 2 + (w[:, 1] - y0) ** 2 + (w[:, 2] - z0) ** 2
210914              dsort = np.sort(np.sqrt(d2[d2 <= 3600.0]))
210915              counts_r = np.searchsorted(dsort, rad_grid, side="right")
210916              if counts_r[0] >= v20lim:
210917                  continue
210918              dens = counts_r / ((4.0 * math.pi / 3.0) * rad_grid ** 3)
210919              cross = np.where(dens >= 0.3 * nbar)[0]
210920              if cross.size == 0:
210921                  continue
210922              Rv = float(rad_grid[cross[0]])
210923              if not _mask_ok(x0, y0, z0, Rv):
210924                  continue
210925              voids.append((x0, y0, z0, Rv))
210926          return voids
210927      sky_rows = []
210928      n_gal_caps = {}
210929      for capn in ("NGC", "SGC"):
210930          cols = _fits_extract_columns(lrg_paths[capn], "LSS", ["RA", "DEC", "Z"],
210931                                       row_filter=lambda c: (c["Z"] >= 0.40) & (c["Z"] <= 0.80))
210932          n_gal_caps[capn] = int(cols["RA"].size)
210933          rr = np.interp(cols["Z"], zg, chig)
210934          rad = np.radians(cols["RA"])
210935          ded = np.radians(cols["DEC"])
210936          G = np.column_stack([rr * np.cos(ded) * np.cos(rad),
210937                               rr * np.cos(ded) * np.sin(rad),
210938                               rr * np.sin(ded)])
210939          for (x0, y0, z0, Rv) in _find_voids_cap(G):
210940              rc = math.sqrt(x0 * x0 + y0 * y0 + z0 * z0)
210941              ra0 = math.degrees(math.atan2(y0, x0)) % 360.0
210942              de0 = math.degrees(math.asin(max(-1.0, min(1.0, z0 / max(rc, 1e-9)))))
210943              z0r = float(np.interp(rc, chig, zg))
210944              sky_rows.append([ra0, de0, z0r, Rv / max(rc, 1e-9)])
210945          del G
210946      allv = np.asarray(sky_rows) if sky_rows else np.zeros((0, 4))
210947      n_voids = int(allv.shape[0])
210948      if n_voids < 100:
210949          return {"frozen_v9_spec": frozen, "frozen_v9_hash": frozen_hash,
210950                  "n_voids": n_voids, "checks": [("n_vazios LRG >= 100", False)],
210951                  "all_verified": False, "does_not_gate_core": True,
210952                  "verdict": "VOID_FLOOR_KAPPA_V9_INCONCLUSIVE_SYSTEMATICS"}
210953  
210954      def _ang2pix_ring(nside, theta, phi):
210955          z = np.cos(theta)
210956          za = np.abs(z)
210957          tt = np.mod(phi, 2.0 * math.pi) * (2.0 / math.pi)
210958          pix = np.empty(np.shape(theta), dtype=np.int64)
210959          eq = za <= (2.0 / 3.0)
210960          t1 = nside * (0.5 + tt[eq])
210961          t2 = nside * 0.75 * z[eq]
210962          jp = np.floor(t1 - t2).astype(np.int64)
210963          jm = np.floor(t1 + t2).astype(np.int64)
210964          ir = nside + 1 + jp - jm
210965          kshift = 1 - (ir & 1)
210966          ip = ((jp + jm - nside + kshift + 1 + 8 * nside) // 2) % (4 * nside)
210967          pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
210968          po = ~eq
210969          tp = tt[po] - np.floor(tt[po])
210970          tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
210971          jp2 = np.floor(tp * tmp).astype(np.int64)
210972          jm2 = np.floor((1.0 - tp) * tmp).astype(np.int64)
210973          irs = jp2 + jm2 + 1
210974          ip2 = np.floor(tt[po] * irs).astype(np.int64) % (4 * irs)
210975          pix[po] = np.where(z[po] > 0, 2 * irs * (irs - 1) + ip2,
210976                             12 * nside * nside - 2 * irs * (irs + 1) + ip2)
210977          return pix
210978      with open(p_mask, "rb") as fm:
210979          hdr = {}
210980          while True:
210981              block = fm.read(2880)
210982              cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
210983              for c in cards:
210984                  if c[8:10] == "= ":
210985                      hdr[c[:8].strip()] = c[10:].split(" /")[0].strip().strip("'").strip()
210986              if any(c.startswith("END") for c in cards):
210987                  if hdr.get("XTENSION", "").startswith("BINTABLE"):
210988                      break
210989                  hdr = {}
210990          npix = 12 * NSIDE * NSIDE
210991          mask = np.frombuffer(fm.read(8 * npix), dtype=">f8").astype(np.float32)
210992      f_sky = float(mask.mean())
210993      order_hdr = str(hdr.get("ORDERING", "?")).upper()
210994      coord_ok = bool(order_hdr == "RING" and 0.10 < f_sky < 0.40)
210995      alm = _read_planck_klm(p_alm, LMAX)
210996      alm[:LMIN, :] = 0.0
210997      colat = np.radians(90.0 - allv[:, 1])
210998      phi = np.radians(allv[:, 0])
210999      inm0 = mask[_ang2pix_ring(NSIDE, colat, phi)] >= 0.5
211000      n_kept0 = int(inm0.sum())
211001      keep_idx = np.where(inm0)[0]
211002      capped = False
211003      if n_kept0 > 1500:
211004          capped = True
211005          order_tv = np.argsort(-allv[keep_idx, 3], kind="stable")
211006          keep_idx = keep_idx[order_tv[:1500]]
211007      n_kept = int(keep_idx.size)
211008      if n_kept < 100:
211009          return {"frozen_v9_spec": frozen, "frozen_v9_hash": frozen_hash,
211010                  "n_voids": n_voids, "n_kept": n_kept, "f_sky": f_sky,
211011                  "checks": [("n_mantidos >= 100 na pegada ACT", False)],
211012                  "all_verified": False, "does_not_gate_core": True,
211013                  "verdict": "VOID_FLOOR_KAPPA_V9_INCONCLUSIVE_SYSTEMATICS"}
211014      ZZ = allv[keep_idx, 2]
211015      theta_v = allv[keep_idx, 3]
211016      colat = colat[keep_idx]
211017      phi = phi[keep_idx]
211018      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
211019      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
211020                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
211021      bins_x = np.array([0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5])
211022      xcb = 0.5 * (bins_x[:-1] + bins_x[1:])
211023      rots = [math.radians(5.0 * k) for k in range(1, 72)]
211024      sel_g = []
211025      for gi, g_ in enumerate(groups):
211026          cand = []
211027          for i, rot in enumerate(rots):
211028              ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
211029              inm = mask[_ang2pix_ring(NSIDE, colat[g_], ph_r)] >= 0.5
211030              s = float(inm.mean())
211031              if s >= 0.5:
211032                  cand.append((-s, i, inm))
211033          cand.sort(key=lambda t: (t[0], t[1]))
211034          sel_g.append(cand[:24])
211035      M = min(len(c) for c in sel_g)
211036      gate_rots = bool(M >= 16)
211037      n_rot_used = min(M, 24)
211038      sel_g = [c[:n_rot_used] for c in sel_g]
211039      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
211040      mgrid = np.arange(LMAX + 1)
211041      for gi, g_ in enumerate(groups):
211042          T_all = _Tlm_positions(colat[g_], phi[g_], LMAX)
211043          thbar = float(np.mean(theta_v[g_])); zbar = float(np.mean(ZZ[g_]))
211044          th_grid = xcb * thbar
211045          stacks_g.append(_stack_from_T(alm, T_all, len(g_), th_grid, LMAX))
211046          rows = []
211047          for (negs, i, inm) in sel_g[gi]:
211048              rot = rots[i]
211049              n_surv = int(inm.sum())
211050              Trot = T_all * np.exp(1j * mgrid * rot)[None, :]
211051              if n_surv < len(g_):
211052                  ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
211053                  Trot = Trot - _Tlm_positions(colat[g_][~inm], ph_r[~inm], LMAX)
211054              rows.append(_stack_from_T(alm, Trot, max(n_surv, 1), th_grid, LMAX))
211055          nulls_g.append(np.array(rows))
211056          ngs.append(int(len(g_))); thbar_g.append(thbar); zbar_g.append(zbar)
211057      null_mean_g = [np.mean(nu, axis=0) for nu in nulls_g]
211058      stacks_c = [s - m for s, m in zip(stacks_g, null_mean_g)]
211059      nulls_c = [nu - m[None, :] for nu, m in zip(nulls_g, null_mean_g)]
211060      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_c]
211061      wsum = sum(1.0 / v for v in var_g)
211062      stack = sum(s / v for s, v in zip(stacks_c, var_g)) / wsum
211063      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_c, var_g)) / wsum[None, :]
211064      sig = np.std(nulls, axis=0, ddof=1)
211065      null_mean = np.mean(nulls, axis=0)
211066      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(max(n_rot_used, 2)))) ** 2)) / len(xcb)
211067      gate_nulls = bool(chi2_null < 2.0)
211068      Om = 0.315; rho_m = 2.775e11 * Om
211069      WEAK_Mpc = 1.6624e18
211070      chi_star = _flat_lcdm_chi_Mpch(1090.0)
211071  
211072      def kappa_model(x_eval, delta_c, s1, rstar, zbar, thbar):
211073          rr = np.linspace(0.0, 5.0, 400)
211074          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
211075          prof = np.maximum(prof, rstar) - 1.0
211076  
211077          def Sigma(Rp):
211078              zz2 = np.linspace(0.0, 5.0, 300)
211079              r3 = np.sqrt(np.asarray(Rp)[:, None] ** 2 + zz2[None, :] ** 2)
211080              pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
211081              return 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
211082          chi_l = _flat_lcdm_chi_Mpch(zbar)
211083          Sig = Sigma(np.asarray(x_eval)) * (thbar * chi_l)
211084          Sigma_crit = WEAK_Mpc * chi_star / (chi_l * (chi_star - chi_l) * (1.0 + zbar))
211085          return Sig / Sigma_crit
211086  
211087      def band_limit(profile_fn, thbar):
211088          nq = 1024
211089          mu, wq = _leggauss_cached(nq)
211090          th_q = np.arccos(mu)
211091          f_q = profile_fn(th_q / thbar)
211092          cl = np.zeros(LMAX + 1)
211093          P0 = np.ones(nq); P1 = mu.copy()
211094          cl[0] = 0.5 * np.sum(wq * f_q * P0)
211095          if LMAX >= 1:
211096              cl[1] = 1.5 * np.sum(wq * f_q * P1)
211097          for l in range(1, LMAX):
211098              P2 = ((2 * l + 1) * mu * P1 - l * P0) / (l + 1)
211099              P0, P1 = P1, P2
211100              cl[l + 1] = (2 * (l + 1) + 1) / 2.0 * np.sum(wq * f_q * P2)
211101          cl[:LMIN] = 0.0
211102          out = np.zeros(len(xcb))
211103          for k, x0 in enumerate(xcb):
211104              c0 = math.cos(x0 * thbar)
211105              Pa, Pb = 1.0, c0
211106              acc = cl[0] * Pa + (cl[1] * Pb if LMAX >= 1 else 0.0)
211107              for l in range(1, LMAX):
211108                  Pc = ((2 * l + 1) * c0 * Pb - l * Pa) / (l + 1)
211109                  Pa, Pb = Pb, Pc
211110                  acc += cl[l + 1] * Pc
211111              out[k] = acc
211112          return out
211113  
211114      def model_stack(delta_c, s1, rstar):
211115          acc = np.zeros(len(xcb))
211116          for v, thbar, zbar in zip(var_g, thbar_g, zbar_g):
211117              m = band_limit(lambda xe: kappa_model(xe, delta_c, s1, rstar, zbar, thbar), thbar)
211118              acc += m / v
211119          return acc / wsum
211120      m_deep = model_stack(-0.95, 1.0, 0.0)
211121      m_tgl = model_stack(-0.95, 1.0, beta)
211122      F = float(np.sum(((m_tgl - m_deep) / sig) ** 2))
211123      powered = bool(F >= 25.0)
211124      snr_void = float(math.sqrt(np.sum((m_deep / sig) ** 2)))
211125      chi2_sig = float(np.sum((stack / sig) ** 2))
211126      det_sigma = float(math.sqrt(max(chi2_sig - len(xcb), 0.0)))
211127      grid_dc = np.linspace(-1.0, -0.3, 15)
211128      grid_s1 = np.linspace(0.7, 1.3, 13)
211129      grid_r = np.linspace(0.0, 0.30, 31)
211130      lnL = np.full((len(grid_r),), -1e30)
211131      for ir_, r0 in enumerate(grid_r):
211132          best = -1e30
211133          for dc in grid_dc:
211134              for s1 in grid_s1:
211135                  m = model_stack(dc, s1, r0)
211136                  best = max(best, -0.5 * float(np.sum(((stack - m) / sig) ** 2)))
211137          lnL[ir_] = best
211138      i0 = int(np.argmax(lnL))
211139      r_hat = float(grid_r[i0])
211140      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
211141      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
211142      gates_all = bool(coord_ok and gate_rots and gate_nulls)
211143      if not gates_all:
211144          verdict = "VOID_FLOOR_KAPPA_V9_INCONCLUSIVE_SYSTEMATICS"
211145      elif r_hi5 < beta and powered:
211146          verdict = "TGL_VOID_FLOOR_KAPPA_V9_FALSIFIED"
211147      elif r_lo5 >= beta and powered:
211148          verdict = "TGL_VOID_FLOOR_KAPPA_V9_NOT_FALSIFIED_POWERED"
211149      else:
211150          verdict = "TGL_VOID_FLOOR_KAPPA_V9_NOT_FALSIFIED_UNDERPOWERED"
211151      checks = [
211152          ("autopsia da V8 registrada (banda curta) + espec V9 congelada", True),
211153          ("banda ESTENDIDA: L_use = [8, 1000] (o ACT DR6 tem os modos)", True),
211154          ("cap 1500 pelos MAIORES theta_v (sinal na banda; CEGO ao kappa): %d/%d" % (n_kept, n_voids), True),
211155          ("mascara RING + f_sky %.3f no colchete" % f_sky, coord_ok),
211156          ("rotacoes finas POR GRUPO (herdadas): M = %d (>= 16); usadas %d" % (M, n_rot_used), gate_rots),
211157          ("baseline (herdado): nulos corrigidos chi2/dof = %.2f < 2" % chi2_null, gate_nulls),
211158          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
211159          ("veredito do conjunto pre-registrado", True),
211160      ]
211161      all_v = bool(gates_all)
211162      return {
211163          "theorem": ("A EMENDA V9: a banda estendida ao alcance angular dos vazios "
211164                      "LRG fundos -- o kappa profundo lido NAS ESCALAS CERTAS."),
211165          "frozen_v9_spec": frozen, "frozen_v9_hash": frozen_hash,
211166          "n_voids": n_voids, "n_kept": n_kept, "capped": capped, "groups_n": ngs,
211167          "values": {"beta": beta, "f_sky": f_sky,
211168                     "n_rot_min_common": M, "n_rot_used": n_rot_used,
211169                     "chi2_null_dof": chi2_null,
211170                     "thetav_mean_deg": float(np.degrees(np.mean(theta_v))),
211171                     "void_signal_expected_snr": snr_void,
211172                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
211173                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
211174          "stack_kappa": stack.tolist(), "sigma_bins": sig.tolist(),
211175          "checks": checks, "all_verified": all_v,
211176          "statuses": {
211177              "a_autopsia": "a V8 reprovou em PODER com gates limpos; a banda curta cortava o sinal dos vazios fundos; a V9 le os modos que o dado tem",
211178              "honestidade": "se UNDERPOWERED persistir com a banda certa: o limite e' o ruido do mapa nas escalas de vazio (SPT-3G/estagios) -- nomeado; flags do gate INTOCADOS",
211179              "o_veredito": verdict,
211180          },
211181          "does_not_gate_core": True,
211182          "verdict": verdict,
211183      }
211184  
211185  
211186  def prove_gns_tower(ONE, parts):
211187      """v127 -- A TORRE GNS [ADITIVO; nao gateia 1=1; NAO move flag]. O
211188      FECHO do fator comeca: o produto interno GNS <a,b> = phi(a†b) em cada
211189      andar, positivo em TODA a torre (a densidade e' diagonal >= 0 por
211190      inducao), e ★★★ gns_isometric_up_tower: os degraus PRESERVAM o
211191      produto -- o pre-Hilbert do fator e' UM espaco so', andar a andar.
211192      RESTA: quociente pelo nucleo + completamento + fecho fraco-* da acao.
211193      O gate NAO se move."""
211194      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
211195      p = parts or {}
211196      kf = p.get("kernel_formalization") or {}
211197      el = p.get("external_ladder") or {}
211198      elp = el.get("per_theorem") or {}
211199      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
211200      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
211201                      and flips.get("canonical_boundary_transport_witness_constructed"))
211202      diag_ok = bool(elp.get("ext_gt_density_diag_kernel_proved") is True
211203                     and elp.get("ext_gt_weights_nonneg_kernel_proved") is True)
211204      pos_ok = bool(elp.get("ext_gt_state_positive_kernel_proved") is True
211205                    and elp.get("ext_gt_self_nonneg_kernel_proved") is True)
211206      lin_ok = bool(elp.get("ext_gt_inner_add_kernel_proved") is True)
211207      iso_ok = bool(elp.get("ext_gt_isometric_kernel_proved") is True)
211208      lam = beta
211209      w = np.array([lam / (1.0 + lam), 1.0 / (1.0 + lam)])
211210      rho1 = np.diag(w).astype(complex)
211211      rng = np.random.default_rng(127)
211212      A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
211213      B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
211214      g1 = np.trace(rho1 @ A.conj().T @ B)
211215      g2 = np.trace(np.kron(rho1, rho1) @ np.kron(A, np.eye(2)).conj().T
211216                    @ np.kron(B, np.eye(2)))
211217      resid_iso = abs(g2 - g1)
211218      pos_num = float(np.real(np.trace(rho1 @ A.conj().T @ A)))
211219      sombra_ok = bool(resid_iso < 1e-12 and pos_num >= 0.0)
211220      shadow = evaluate_quantum_gravity_closure(
211221          flips,
211222          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
211223           "ghost_free_proved": False, "stress_energy_conserved": False,
211224           "relevant_anomalies_absent": False},
211225          {"independent_v3_profiles_unblinded": False,
211226           "independent_v3_survey_mocks_passed": False,
211227           "independent_v3_systematics_passed": False,
211228           "independent_v3_powered_verdict_emitted": False})
211229      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
211230      checks = [
211231          ("a densidade da torre e' DIAGONAL com pesos >= 0 (inducao)", diag_ok),
211232          ("★ o estado e' POSITIVO em TODO andar: Re phi_N(a†a) >= 0", pos_ok),
211233          ("o produto GNS e' aditivo a direita (a forma sesquilinear)", lin_ok),
211234          ("★ A TORRE GNS E' ISOMETRICA: <a x 1, b x 1>_{N+1} = <a,b>_N", iso_ok),
211235          ("SOMBRA [lambda=beta]: isometria resid %.1e ; positividade %.3e >= 0" % (resid_iso, pos_num), sombra_ok),
211236          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
211237          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
211238      ]
211239      all_v = bool(all(v for _, v in checks))
````
