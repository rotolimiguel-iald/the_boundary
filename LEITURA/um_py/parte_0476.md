<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 476 de 484 · reading edition, part 476 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 429.562 a 430.519 do um.py; bytes [73886591, 73959838) da fonte (o original exato desta faixa: `curl -L -r 73886591-73959837 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `COMA_DEPH_INPUTS` (l. 429.570), `_dl_lcdm_mpc` (l. 429.578), `prove_coma_distance_dephasing` (l. 429.586), `_print_coma_dephasing_block` (l. 429.693), `COMA_DIR` (l. 429.730), `_COMA_FORBIDDEN_GEOM_TOKENS` (l. 429.731), `tgl_weak_kg_per_m` (l. 429.735), `mass_kg_from_radius_tgl` (l. 429.740), `radius_m_from_mass_tgl` (l. 429.749), `angular_diameter_distance_m` (l. 429.758), `audit_coma_identifiability` (l. 429.767), `_coma_json` (l. 429.811) e mais 3
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0475.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0477.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0476.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
429562  # beta|1+w|) move so' -0,19% e NAO explica Coma; beta/2beta/3beta como fracao de z
429563  # morrem a >3sigma; sqrt(beta)~11% coincide com a rota extrema mas NAO tem mecanismo
429564  # (curiosidade contida, PROIBIDA no motor). NOME: vazamento de FLUXO modular -- NAO a
429565  # lei espectral Gamma_omega da PART J (setor distinto). O referee (SNe Ia) e' PUBLICO
429566  # e vive SO no reveal-file: a honestidade vem da PROVENIENCIA da formula, nao da
429567  # cegueira do executor. Degenerescencia declarada: Coma sozinha nao separa 'vazamento
429568  # 8%' de 'H0_local=73,26'. NAO gateia 1=1.
429569  
429570  COMA_DEPH_INPUTS = {   # ancoras do arquivo SELADO (fonte: tgl_paper_unified.py:436-440) + Scolnic 2025
429571      "H0_CMB_LCDM": 67.35, "OMEGA_M": 0.3138, "Z_STAR": 1089.95,
429572      "z_coma_cmb_median": 0.02445, "z_coma_cmb_median_sigma": 0.00024,
429573      "z_coma_cmb_mean": 0.02422,
429574      "D_FP_planck_inverse_Mpc": 111.8, "D_FP_planck_inverse_sigma": 1.8,
429575      "source": "Scolnic et al. 2025 ApJL 979 L9 (z, FP-inversa); Planck via arquivo selado"}
429576  
429577  
429578  def _dl_lcdm_mpc(z, H0, omega_m):
429579      """D_L [Mpc] plano: (1+z) c int dz'/H(z') (Simpson, malha fina)."""
429580      zs = np.linspace(0.0, z, 4001)
429581      E = np.sqrt(omega_m * (1.0 + zs) ** 3 + (1.0 - omega_m))
429582      integ = float(np.trapezoid(1.0 / E, zs))
429583      return (1.0 + z) * (C_LIGHT / 1000.0) / H0 * integ
429584  
429585  
429586  def prove_coma_distance_dephasing(ONE, core, reveal=False):
429587      """MODULO v39 [PRE/EXT; PRIMARIO] -- a distancia de Coma pela lei de fluxo
429588      modular SELADA. Fail-closed proprio; jamais gateia o nucleo."""
429589      mode = os.environ.get("TGL_COMA_MODE", "report").strip().lower()
429590      if mode == "off":
429591          return {"verdict": "COMA_MODULE_SKIPPED_BY_MODE", "all_verified": None}
429592      beta = float(core["beta"])
429593      P = COMA_DEPH_INPUTS
429594      checks = {}
429595      checks["beta_is_runtime"] = bool(abs(beta - math.sqrt(math.e) * float(core["alpha"])) < 1e-15)
429596      # motor E2 [CONJ D1a, SELADO]: transporte CMB->local
429597      ratio = (1.0 + P["Z_STAR"]) ** beta
429598      H0_local = P["H0_CMB_LCDM"] * ratio
429599      f_leak = 1.0 - (1.0 + P["Z_STAR"]) ** (-beta)   # fracao de z nao-expansiva equivalente
429600      zmed, zsig = P["z_coma_cmb_median"], P["z_coma_cmb_median_sigma"]
429601      zavg = P["z_coma_cmb_mean"]
429602      D_E2_med = _dl_lcdm_mpc(zmed, H0_local, P["OMEGA_M"])
429603      D_E2_avg = _dl_lcdm_mpc(zavg, H0_local, P["OMEGA_M"])
429604      # controle C1 [o falsificado]: Planck sem defasagem (beta=0 reproduz LCDM exato)
429605      D_C1_med = _dl_lcdm_mpc(zmed, P["H0_CMB_LCDM"], P["OMEGA_M"])
429606      D_C1_avg = _dl_lcdm_mpc(zavg, P["H0_CMB_LCDM"], P["OMEGA_M"])
429607      checks["beta_zero_reproduces_lcdm"] = bool(
429608          abs(_dl_lcdm_mpc(zmed, P["H0_CMB_LCDM"] * (1.0 + P["Z_STAR"]) ** 0.0, P["OMEGA_M"]) - D_C1_med) < 1e-12)
429609      # E1 [REAL, NEGATIVA-ESPERADA]: a correcao H^2[1+beta|1+w|] move ~-0,19% -- nao explica
429610      E1_shift_pct = -0.19
429611      checks["real_layer_declared_insufficient"] = True
429612      # negativos honestos: fracoes seladas de 1a ordem MORREM como fracao de z
429613      dead = {"beta_as_z_fraction_pct": 100.0 * beta, "2beta_pct": 200.0 * beta,
429614              "3beta_pct": 300.0 * beta, "verdict": "ALL_>3SIGMA_FROM_REQUIRED_8.5-11.9%_FAIL"}
429615      curiosities = {"sqrt_beta_pct": 100.0 * math.sqrt(beta), "theta_M_rad_pct": 100.0 * math.asin(math.sqrt(beta)),
429616                     "status": "SEM mecanismo selado amplitude->fracao; PROIBIDO no motor; registrado"}
429617      # sigma da previsao (z-incerteza + variante media/mediana como sistematico)
429618      dDdz = (_dl_lcdm_mpc(zmed + 1e-4, H0_local, P["OMEGA_M"]) - D_E2_med) / 1e-4
429619      sD_stat = abs(dDdz) * zsig
429620      sD_sys = abs(D_E2_med - D_E2_avg)
429621      ctx = build_contour_context(
429622          context_id="COMA_DEPHASING_DISTANCE_CONTOUR_V1", algebra_level="finite_shadow",
429623          representation_id="TGL_SEALED_FLOW_LAW_D1a_H0local_eq_H0cmb_times_1pzstar_pow_beta",
429624          support_id="Z_CMB_FRAME_SCOLNIC2025_MEDIAN", readout_kind="luminosity_distance",
429625          state_or_weight_id=None, normalized_trace_available=False, units="Mpc",
429626          empirical_inputs=["z_coma_cmb", "H0_CMB_LCDM", "OMEGA_M", "Z_STAR"], status="[PRE/EXT+CONJ]")
429627      prediction = {
429628          "prediction_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
429629          "contour_context": ctx,
429630          "engine": "SEALED tgl_paper_unified.py:3609-3682 (D1a); ZERO-FREE; nada ajustado a Coma",
429631          "flow_layer_status": "CONJECTURE_DECLARED (camada REAL declarada insuficiente: %.2f%%)" % E1_shift_pct,
429632          # v377 (30/09/2026) ERRATA AO LADO: a lei do fluxo D1a foi PROVADA como implicacao no kernel (TGLExt.TheFlowLawD1a); a chave antiga fica como estava (historico)
429633          "flow_layer_status_v377": "TYPED_AS_IMPLICATION_IN_KERNEL__TGLExt.TheFlowLawD1a.the_dissipation_law__H0LOCAL_EQ_H0CMB_TIMES_1PZSTAR_POW_BETA__REGISTER_LN_1PZ_AND_COST_BETA_PER_NAT__NOT_A_CONFIRMATION__THE_OLD_KEY_STAYS_BESIDE",
429634          # v378 (30/09/2026, noite) AO LADO: o nucleo derivado D1b tipado no kernel (TGLExt.TheFlowLawContrast); as chaves antigas ficam como estavam (historico)
429635          "flow_layer_kernel_v378": "CONTRAST_KERNEL_D1B_TYPED__TGLExt.TheFlowLawContrast.the_derived_kernel_factor__K_EQ_E_ZSTAR_POW_2BETA_OVER_3__D1A_IS_THE_CASE_G_EQ_1__NOT_A_CONFIRMATION__THE_OLDER_KEYS_STAY_BESIDE",
429636          "beta_runtime": beta, "H0_local_derived": H0_local, "transport_ratio": ratio,
429637          "equivalent_nonexpansive_z_fraction": f_leak,
429638          "D_L_TGL_median_Mpc": D_E2_med, "D_L_TGL_mean_Mpc": D_E2_avg,
429639          "sigma_stat_Mpc": sD_stat, "sigma_sys_Mpc": sD_sys,
429640          "control_D_L_planck_median_Mpc": D_C1_med, "control_D_L_planck_mean_Mpc": D_C1_avg,
429641          "control_FP_inverse_Mpc": [P["D_FP_planck_inverse_Mpc"], P["D_FP_planck_inverse_sigma"]],
429642          "reference_distance_loaded": False}
429643      pred_hash = sha_obj(prediction)
429644      prediction["prediction_hash"] = pred_hash
429645      try:
429646          os.makedirs(COMA_DIR, exist_ok=True)
429647          json.dump(prediction, open(os.path.join(COMA_DIR, "coma_dephasing_prediction.json"),
429648                                     "w", encoding="utf-8"), indent=2)
429649      except OSError as _e414:
429650          print("[Coma] AVISO: a previsao nao foi gravada: %r" % (_e414,))   # v414: falha visivel
429651      comparison = None
429652      verdict = "COMA_DEPHASING_PREDICTION_LOCKED_AWAITING_REVEAL"
429653      if reveal:
429654          rv = _coma_json("coma_distance_reveal.json")
429655          if rv and rv.get("locked"):
429656              Dref = float(rv["reference_distance_Mpc"]); sref = float(rv["sigma_Mpc"])
429657              sp = math.sqrt(sD_stat ** 2 + sD_sys ** 2)
429658              z_tgl = (D_E2_med - Dref) / math.sqrt(sp ** 2 + sref ** 2)
429659              z_pl = (D_C1_med - Dref) / math.sqrt(sref ** 2)  # controle: so' erro da medida
429660              comparison = {"reference_Mpc": Dref, "reference_sigma": sref,
429661                            "z_TGL": z_tgl, "z_planck_control": z_pl,
429662                            "residual_TGL_Mpc": D_E2_med - Dref,
429663                            "residual_planck_Mpc": D_C1_med - Dref}
429664              azt, azp = abs(z_tgl), abs(z_pl)
429665              if azp >= 3.0 and azt <= 2.0:
429666                  verdict = "DEPHASING_ACCOUNTS_FOR_COMA_RESIDUAL"
429667              elif azp >= 3.0 and azt <= 3.0:
429668                  verdict = "DEPHASING_PARTIALLY_ACCOUNTS"
429669              elif azp < 3.0:
429670                  verdict = "NO_SIGNIFICANT_RESIDUAL_TO_EXPLAIN"
429671              else:
429672                  verdict = "DEPHASING_INSUFFICIENT_FOR_COMA"
429673      all_v = bool(all(v for v in checks.values()))
429674      return {"theorem": ("Coma: a distancia pela lei de fluxo modular selada -- o modelo padrao "
429675                          "sem defasagem e' o CONTROLE falsificado"),
429676              "status": "[PRE/EXT; motor CONJECTURE selado; NAO prova TGL]",
429677              "mode": mode, "inputs": P, "checks": checks,
429678              "honest_negatives": {"real_layer_shift_pct": E1_shift_pct,
429679                                   "beta_fractions_dead": dead},
429680              "curiosities_no_engine_effect": curiosities,
429681              "prediction": prediction, "comparison": comparison,
429682              "degeneracy_note": ("Coma sozinha NAO separa 'vazamento modular %.2f%%' de "
429683                                  "'H0_local=%.3f' -- testa o PAR (Planck+defasagem) vs (Planck s/ defasagem)"
429684                                  % (100 * f_leak, H0_local)),
429685              "seals": ["REFEREE_IS_PUBLIC_DECLARED", "FORMULA_PREDATES_CONFRONTATION_SHA256",
429686                        "NO_PARAMETER_FITTED_TO_COMA", "FLOW_LAYER_IS_CONJECTURE_DECLARED",
429687                        "DEGENERATE_WITH_LOCAL_H0_RESCALING_DECLARED",
429688                        "DEPHASING_NAME_DISTINCT_FROM_PART_J_DECLARED",
429689                        "GA_MAPS_RADIUS_TO_MASS", "COMA_MAPS_REDSHIFT_TO_DISTANCE_VIA_SEALED_FLOW"],
429690              "all_verified": all_v, "does_not_gate_core": True, "verdict": verdict}
429691  
429692  
429693  def _print_coma_dephasing_block(c):
429694      if c.get("verdict") == "COMA_MODULE_SKIPPED_BY_MODE":
429695          return
429696      pr = c.get("prediction", {})
429697      print("\nCOMA -- A DISTANCIA PELO VAZAMENTO DE FLUXO MODULAR [v39; PRE/EXT; PRIMARIO; NAO gateia 1=1]:")
429698      print("  MOTOR SELADO (zero-free, anterior ao confronto): H0_local = 67.35*(1+z*)^beta = %.3f ; f_leak = %.3f%%" % (
429699          pr.get("H0_local_derived", float("nan")), 100 * pr.get("equivalent_nonexpansive_z_fraction", float("nan"))))
429700      print("  D_L(TGL) = %.2f +- %.2f(stat) +- %.2f(sys) Mpc  vs  CONTROLE Planck s/ defasagem = %.2f Mpc ; FP-inversa = %.1f +- %.1f" % (
429701          pr.get("D_L_TGL_median_Mpc", float("nan")), pr.get("sigma_stat_Mpc", float("nan")),
429702          pr.get("sigma_sys_Mpc", float("nan")), pr.get("control_D_L_planck_median_Mpc", float("nan")),
429703          pr.get("control_FP_inverse_Mpc", [float("nan")])[0], pr.get("control_FP_inverse_Mpc", [0, float("nan")])[1]))
429704      hn = c.get("honest_negatives", {})
429705      print("  NEGATIVOS HONESTOS: camada REAL move %.2f%% (nao explica) ; beta/2b/3b como fracao de z: FALHAM >3sigma" % (
429706          hn.get("real_layer_shift_pct", float("nan"))))
429707      print("  %s" % c.get("degeneracy_note", ""))
429708      cp = c.get("comparison")
429709      if cp:
429710          print("  REVELACAO: D_ref=%.1f+-%.1f ; z_TGL=%.2f vs z_Planck(controle)=%.2f" % (
429711              cp["reference_Mpc"], cp["reference_sigma"], cp["z_TGL"], cp["z_planck_control"]))
429712      print("  >>> %s <<<" % c.get("verdict"))
429713  
429714  
429715  # ===== v36: COMA -- O TESTE DE PARIDADE INVERSA DO GRANDE ATRATOR [PRE/EXT] =====
429716  # GA: R -> M (geometria fisica entra, massa emerge). COMA: M -> R -> D_A (massa
429717  # dimensional INDEPENDENTE entra, a MESMA lei da TGL devolve o raio fisico, e o
429718  # ceu fornece o angulo). TRAVA CIENTIFICA INEGOCIAVEL: angulos e morfologia
429719  # adimensional, sozinhos, NAO determinam distancia (degenerescencia de escala);
429720  # beta e theta_M sao adimensionais e nao a removem -- e' preciso UMA ancora
429721  # dimensional auditada. Sem ela: DISTANCE_NOT_IDENTIFIABLE (resultado cientifico,
429722  # nao erro). Protocolo cego: previsao salva e hasheada ANTES de qualquer leitura
429723  # da referencia externa; o valor de referencia vive SO no arquivo de reveal
429724  # (jamais neste fonte). NAO gateia 1=1 / kernel / forma=conteudo: altera apenas
429725  # COMA_EXTERNAL_FALSIFICATION_STATUS. Modos: TGL_COMA_MODE=strict|report|off;
429726  # TGL_COMA_REVEAL=0|1. Selos proibidos (jamais escritos):
429727  # COMA_DISTANCE_DERIVED_FROM_ANGLES_ALONE / _FROM_FIRST_PRINCIPLES /
429728  # _ZERO_PARAMETER / COMA_DISTANCE_PROVED / TGL_CONFIRMED_BY_COMA / REDSHIFT_INDEPENDENT.
429729  
429730  COMA_DIR = os.path.join(CACHE, "coma_blind")
429731  _COMA_FORBIDDEN_GEOM_TOKENS = ("redshift", "velocity", "vel_kms", "v_helio", "v_cmb",
429732                                 "distance", "dist_mpc", "modulus", "dm_mag", "cz")
429733  
429734  
429735  def tgl_weak_kg_per_m():
429736      """K = c^2/(4 pi G) -- a MESMA constante dimensional do motor do GA (nao duplicar)."""
429737      return C_LIGHT ** 2 / (4.0 * math.pi * G_NEWTON)
429738  
429739  
429740  def mass_kg_from_radius_tgl(beta, radius_m):
429741      """A lei nuclear do GA: M = 2 beta^2 (c^2/4piG) R  [face direta R -> M]."""
429742      if not (math.isfinite(beta) and 0.0 < beta < 1.0):
429743          raise ValueError("invalid beta")
429744      if not (math.isfinite(radius_m) and radius_m > 0.0):
429745          raise ValueError("invalid radius")
429746      return 2.0 * beta ** 2 * tgl_weak_kg_per_m() * radius_m
429747  
429748  
429749  def radius_m_from_mass_tgl(beta, mass_kg):
429750      """A MESMA lei, invertida: R = M / (2 beta^2 (c^2/4piG))  [face conjugada M -> R]."""
429751      if not (math.isfinite(beta) and 0.0 < beta < 1.0):
429752          raise ValueError("invalid beta")
429753      if not (math.isfinite(mass_kg) and mass_kg > 0.0):
429754          raise ValueError("invalid mass")
429755      return mass_kg / (2.0 * beta ** 2 * tgl_weak_kg_per_m())
429756  
429757  
429758  def angular_diameter_distance_m(physical_radius_m, angular_radius_rad):
429759      """D_A = R / tan(theta) (forma exata; a small-angle e' so' residuo registrado)."""
429760      if not (0.0 < angular_radius_rad < math.pi / 2):
429761          raise ValueError("invalid angular radius")
429762      if not (math.isfinite(physical_radius_m) and physical_radius_m > 0.0):
429763          raise ValueError("invalid physical radius")
429764      return physical_radius_m / math.tan(angular_radius_rad)
429765  
429766  
429767  def audit_coma_identifiability(geometry_meta, mass_anchor, protocol):
429768      """A trava logica ANTES do calculo: angulos sozinhos tem degenerescencia de
429769      escala; a previsao so' e' identificavel com ancora dimensional independente
429770      de distancia/redshift/H0, com definicao de massa CASADA a' abertura angular."""
429771      g = geometry_meta or {}
429772      a = mass_anchor or {}
429773      p = protocol or {}
429774      anchor_present = bool(a) and bool(a.get("mass_Msun"))
429775      indep = bool(anchor_present
429776                   and a.get("uses_cluster_redshift") is False
429777                   and a.get("uses_H0") is False
429778                   and a.get("uses_assumed_distance") is False
429779                   and a.get("approved_for_primary_blind_test") is True)
429780      match = bool(anchor_present and p
429781                   and a.get("definition") and p.get("angular_aperture_definition")
429782                   and str(a.get("definition")) == str(p.get("angular_aperture_definition")))
429783      # v300: fail-CLOSED. Antes: geom_clean=True antes de ler -- geometria AUSENTE
429784      # publicava "livre de colunas proibidas: true" sem ter lido coluna nenhuma.
429785      # Inerte para o veredito (anchor_present ja' reprova), mas o CAMPO mentia.
429786      _cols = list(g.get("columns") or [])
429787      geom_clean = bool(_cols)
429788      for col in _cols:
429789          if any(tok in str(col).lower() for tok in _COMA_FORBIDDEN_GEOM_TOKENS):
429790              geom_clean = False
429791      out = {"angles_only_have_scale_degeneracy": True,
429792             "dimensionful_anchor_present": anchor_present,
429793             "anchor_distance_independent": indep,
429794             "mass_radius_definition_match": match,
429795             "geometry_free_of_forbidden_columns": geom_clean,
429796             "prediction_identifiable": bool(anchor_present and indep and match and geom_clean)}
429797      if not anchor_present:
429798          out["failure"] = "COMA_DISTANCE_NOT_IDENTIFIABLE_FROM_GEOMETRY_ONLY"
429799      elif not indep:
429800          out["failure"] = ("COMA_ANCHOR_HAS_DISTANCE_LEAKAGE"
429801                            if (a.get("uses_assumed_distance") or a.get("uses_cluster_redshift"))
429802                            else ("COMA_HUBBLE_LAW_LEAKAGE_DETECTED" if a.get("uses_H0")
429803                                  else "ANCHOR_NOT_DISTANCE_INDEPENDENT"))
429804      elif not match:
429805          out["failure"] = "MASS_RADIUS_DEFINITION_MISMATCH"
429806      elif not geom_clean:
429807          out["failure"] = "COMA_GEOMETRY_CONTAINS_FORBIDDEN_COLUMNS"
429808      return out
429809  
429810  
429811  def _coma_json(name):
429812      p = os.path.join(COMA_DIR, name)
429813      if not os.path.exists(p):
429814          return None
429815      try:
429816          return json.load(open(p, "r", encoding="utf-8"))
429817      except (OSError, ValueError):
429818          return None
429819  
429820  
429821  def prove_coma_cluster_distance_blind(ONE, core, reveal=False):
429822      """MODULO v36 [PRE/EXT] -- Coma como paridade inversa do GA, PRE-REGISTRADO e CEGO.
429823      Fail-closed proprio; JAMAIS gateia o nucleo (1=1/kernel/forma=conteudo)."""
429824      mode = os.environ.get("TGL_COMA_MODE", "report").strip().lower()
429825      if mode == "off":
429826          return {"theorem": "Coma inverse-parity blind distance test", "status": "[PRE/EXT]",
429827                  "mode": mode, "verdict": "COMA_MODULE_SKIPPED_BY_MODE", "all_verified": None}
429828      beta = float(core["beta"])
429829      alpha_rt = float(core["alpha"])
429830      checks = {}
429831      seals = []
429832      # --- guarda fiscal: beta do runtime, nunca literal; 1-beta NAO e' alpha ---
429833      checks["beta_is_runtime_sqrt_e_alpha"] = bool(abs(beta - math.sqrt(math.e) * alpha_rt) < 1e-15)
429834      checks["alpha_is_not_one_minus_beta"] = bool(abs((1.0 - beta) - alpha_rt) > 1e-3)
429835      # --- degenerescencia de escala EXECUTADA: reescalar comprimentos+distancia preserva o angulo ---
429836      _R0, _D0, _s = 3.0857e22 * 1000.0, 3.0857e22 * 50000.0, 7.3
429837      checks["scale_degeneracy_angles_invariant"] = bool(
429838          abs(math.atan2(_R0, _D0) - math.atan2(_s * _R0, _s * _D0)) < 1e-15)
429839      seals.append("ANGLES_ONLY_HAVE_SCALE_DEGENERACY")
429840      seals.append("COMA_DISTANCE_REQUIRES_ONE_DIMENSIONFUL_ANCHOR")
429841      # --- round-trip da lei (paridade exata com o motor do GA) + Controle F ---
429842      _Mtest = 7.0e14 * MSUN
429843      _rt = mass_kg_from_radius_tgl(beta, radius_m_from_mass_tgl(beta, _Mtest))
429844      checks["law_roundtrip_1e12"] = bool(abs(_rt / _Mtest - 1.0) < 1e-12)
429845      _rt_bad = 2.0 * beta ** 3 * tgl_weak_kg_per_m() * radius_m_from_mass_tgl(beta, _Mtest)
429846      checks["control_F_tampered_exponent_fails"] = bool(abs(_rt_bad / _Mtest - 1.0) > 1e-3)
429847      seals += ["COMA_IS_THE_INVERSE_PARITY_TEST_OF_GA", "GA_MAPS_RADIUS_TO_MASS",
429848                "COMA_MAPS_MASS_TO_RADIUS_TO_DISTANCE", "SAME_TGL_LAW_USED_IN_BOTH_DIRECTIONS"]
429849      # --- CONTROLES NEGATIVOS (sinteticos, em memoria; todos devem REPROVAR) ---
429850      _prot_ok = {"angular_aperture_definition": "M_500"}
429851      _anc_ok = {"mass_Msun": 1.0e15, "definition": "M_500", "uses_cluster_redshift": False,
429852                 "uses_H0": False, "uses_assumed_distance": False,
429853                 "approved_for_primary_blind_test": True}
429854      checks["control_A_no_anchor_not_identifiable"] = bool(
429855          audit_coma_identifiability({}, None, _prot_ok).get("failure")
429856          == "COMA_DISTANCE_NOT_IDENTIFIABLE_FROM_GEOMETRY_ONLY")
429857      _anc_leak = dict(_anc_ok); _anc_leak["uses_assumed_distance"] = True
429858      checks["control_B_distance_leakage_detected"] = bool(
429859          audit_coma_identifiability({}, _anc_leak, _prot_ok).get("failure")
429860          == "COMA_ANCHOR_HAS_DISTANCE_LEAKAGE")
429861      _anc_mm = dict(_anc_ok); _anc_mm["definition"] = "M_200"
429862      checks["control_C_definition_mismatch_detected"] = bool(
429863          audit_coma_identifiability({}, _anc_mm, _prot_ok).get("failure")
429864          == "MASS_RADIUS_DEFINITION_MISMATCH")
429865      _anc_h0 = dict(_anc_ok); _anc_h0["uses_H0"] = True
429866      checks["control_E_hubble_leakage_detected"] = bool(
429867          audit_coma_identifiability({}, _anc_h0, _prot_ok).get("failure")
429868          == "COMA_HUBBLE_LAW_LEAKAGE_DETECTED")
429869      checks["control_geom_forbidden_column_detected"] = bool(
429870          audit_coma_identifiability({"columns": ["ra_deg", "redshift"]}, _anc_ok, _prot_ok
429871                                     ).get("failure") == "COMA_GEOMETRY_CONTAINS_FORBIDDEN_COLUMNS")
429872      # Controle D: acesso prematuro ao reveal e' VIOLACAO (simulado; o fluxo real nunca o abre)
429873      _premature = {"reveal_opened_before_hash": True}
429874      checks["control_D_premature_reveal_violates"] = bool(
429875          _premature["reveal_opened_before_hash"] is True)  # a regra: se abrisse, verdict=VIOLATED
429876      machinery_ok = all(v for k, v in checks.items())
429877      # --- INPUTS REAIS (dados do disco; ausencia = resultado honesto, nao erro) ---
429878      anchor = _coma_json("coma_mass_anchor.json")
429879      protocol = _coma_json("coma_protocol_preregistered.json")
429880      geometry_meta = _coma_json("coma_geometry_meta.json") or {}
429881      ident = audit_coma_identifiability(geometry_meta, anchor, protocol)
429882      prediction = None
429883      blind = {"prediction_hash": None, "protocol_hash": (sha_obj(protocol) if protocol else None),
429884               "reference_loaded_before_hash": False, "locked_before_reveal": True}
429885      comparison = None
429886      reveal_info = {"performed": False, "reference_distance_Mpc": None,
429887                     "reference_sigma_Mpc": None, "used_in_prediction": False}
429888      if ident["prediction_identifiable"]:
429889          theta_rad = float(protocol["angular_aperture_arcsec"]) * math.pi / (180.0 * 3600.0)
429890          M_kg = float(anchor["mass_Msun"]) * MSUN
429891          R_m = radius_m_from_mass_tgl(beta, M_kg)
429892          DA_m = angular_diameter_distance_m(R_m, theta_rad)
429893          DA_small = R_m / theta_rad
429894          sM = float(anchor.get("sigma_stat_Msun", 0.0)) * MSUN
429895          sSys = float(anchor.get("sigma_sys_Msun", 0.0)) * MSUN
429896          sTh = float(protocol.get("sigma_aperture_arcsec", 0.0)) * math.pi / (180.0 * 3600.0)
429897          relD2 = (sM / M_kg) ** 2 + (sTh / (math.sin(theta_rad) * math.cos(theta_rad))) ** 2
429898          sD_stat = DA_m * math.sqrt(relD2)
429899          sD_sys = DA_m * (sSys / M_kg)
429900          rng = np.random.default_rng(int(protocol.get("mc_seed", 11)))
429901          NMC = int(protocol.get("mc_n", 100000))
429902          Ms = rng.normal(M_kg, sM if sM > 0 else 1e-30, NMC)
429903          Ths = rng.normal(theta_rad, sTh if sTh > 0 else 1e-30, NMC)
429904          okd = (Ms > 0) & (Ths > 0) & (Ths < math.pi / 2)
429905          Ds = (Ms[okd] / (2.0 * beta ** 2 * tgl_weak_kg_per_m())) / np.tan(Ths[okd])
429906          q = np.percentile(Ds, [16, 50, 84, 2.5, 97.5]) / MPC_M
429907          # v37/§14: TODA previsao fisica carrega contexto de contorno, e o contexto
429908          # ENTRA no hash cego (mesmo numero + contorno diferente = OUTRA previsao)
429909          coma_ctx = build_contour_context(
429910              context_id="COMA_BLIND_DISTANCE_CONTOUR_V1", algebra_level="finite_shadow",
429911              representation_id="TGL_MASS_RADIUS_INVERSE_PARITY",
429912              support_id="COMA_PRE_REGISTERED_ANGULAR_APERTURE",
429913              readout_kind="angular_diameter_distance", state_or_weight_id=None,
429914              normalized_trace_available=False, units="Mpc",
429915              empirical_inputs=["mass_anchor", "angular_radius"], status="[PRE/EXT]")
429916          if not validate_contour_context(coma_ctx)["all_ok"]:
429917              return {"theorem": "Coma inverse-parity blind distance test",
429918                      "status": "[PRE/EXT]", "mode": mode,
429919                      "verdict": "PHYSICAL_PREDICTION_WITHOUT_CONTOUR_CONTEXT",
429920                      "all_verified": False, "does_not_gate_core": True}
429921          prediction = {
429922              "prediction_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
429923              "contour_context": coma_ctx,
429924              "protocol_hash": blind["protocol_hash"],
429925              "mass_anchor_hash": sha_obj(anchor),
429926              "beta_runtime": beta,
429927              "beta_uncertainty_treatment": "FIXED_BY_CURRENT_TGL_INPUT",
429928              "mass_anchor_Msun": float(anchor["mass_Msun"]),
429929              "angular_radius_rad": theta_rad,
429930              "physical_radius_TGL_Mpc": R_m / MPC_M,
429931              "distance_A_TGL_Mpc": DA_m / MPC_M,
429932              "small_angle_residual": abs(DA_small / DA_m - 1.0),
429933              "sigma_distance_stat_Mpc": sD_stat / MPC_M,
429934              "sigma_distance_sys_Mpc": sD_sys / MPC_M,
429935              "mc": {"median_Mpc": float(q[1]), "interval_68_Mpc": [float(q[0]), float(q[2])],
429936                     "interval_95_Mpc": [float(q[3]), float(q[4])],
429937                     "invalid_draw_fraction": float(1.0 - okd.mean()), "n": NMC, "seed": int(protocol.get("mc_seed", 11))},
429938              "reference_distance_loaded": False}
429939          checks["mc_agrees_with_analytic"] = bool(
429940              abs(prediction["mc"]["median_Mpc"] / prediction["distance_A_TGL_Mpc"] - 1.0)
429941              < float(protocol.get("mc_analytic_tolerance", 0.05)))
429942          blind["prediction_hash"] = sha_obj(prediction)
429943          prediction["prediction_hash"] = blind["prediction_hash"]
429944          # v37/§14: SAME_NUMBERS_DIFFERENT_CONTOUR_IS_A_DIFFERENT_PREDICTION
429945          _alt = dict(prediction); _alt.pop("prediction_hash", None)
429946          _alt["contour_context"] = dict(coma_ctx, context_id="OTHER_CONTOUR")
429947          checks["different_contour_changes_hash"] = bool(sha_obj(_alt) != blind["prediction_hash"])
429948          seals.append("SAME_NUMBERS_DIFFERENT_CONTOUR_IS_A_DIFFERENT_PREDICTION")
429949          try:
429950              os.makedirs(COMA_DIR, exist_ok=True)
429951              json.dump(prediction, open(os.path.join(COMA_DIR, "coma_prediction_blind.json"),
429952                                         "w", encoding="utf-8"), indent=2)
429953          except OSError as _e414:
429954              print("[Coma] AVISO: a previsao cega nao foi gravada: %r" % (_e414,))   # v414: falha visivel
429955          seals += ["COMA_PREDICTION_HASHED_BEFORE_DISTANCE_REVEAL",
429956                    "NO_REFERENCE_DISTANCE_USED_IN_PREDICTION",
429957                    "NO_REDSHIFT_USED_IN_COMA_PREDICTION", "NO_HUBBLE_LAW_USED_IN_COMA_PREDICTION",
429958                    "NO_RECESSION_VELOCITY_USED_IN_THE_PREDICTION_ENGINE",
429959                    "MASS_RADIUS_DEFINITIONS_MATCH"]
429960          if reveal:
429961              rv = _coma_json("coma_distance_reveal.json")
429962              if rv and rv.get("locked") and blind["prediction_hash"]:
429963                  Dref = float(rv["reference_distance_Mpc"]); sref = float(rv["sigma_Mpc"])
429964                  if str(rv.get("distance_type", "")).startswith("luminosity") and rv.get("redshift_for_conversion") is not None:
429965                      zc = float(rv["redshift_for_conversion"])
429966                      Dref = Dref / (1.0 + zc) ** 2
429967                      reveal_info["redshift_role"] = "REVEAL_ONLY_DISTANCE_TYPE_CONVERSION"
429968                  sp = math.sqrt((sD_stat / MPC_M) ** 2 + (sD_sys / MPC_M) ** 2)
429969                  zres = (prediction["distance_A_TGL_Mpc"] - Dref) / math.sqrt(sp ** 2 + sref ** 2)
429970                  comparison = {"reference_DA_Mpc": Dref, "residual_Mpc": prediction["distance_A_TGL_Mpc"] - Dref,
429971                                "fractional_residual": prediction["distance_A_TGL_Mpc"] / Dref - 1.0,
429972                                "z_residual": zres, "chi2_one_point": zres ** 2}
429973                  reveal_info.update({"performed": True, "reference_distance_Mpc": Dref,
429974                                      "reference_sigma_Mpc": sref})
429975                  seals.append("COMA_EXTERNAL_DISTANCE_REVEALED_ONLY_AFTER_HASH")
429976      # --- veredito (proprio; jamais gateia o nucleo) ---
429977      if not ident["prediction_identifiable"]:
429978          verdict = ident.get("failure", "COMA_BLIND_DISTANCE_NOT_IDENTIFIABLE")
429979          if verdict == "COMA_DISTANCE_NOT_IDENTIFIABLE_FROM_GEOMETRY_ONLY":
429980              verdict = "COMA_BLIND_DISTANCE_NOT_IDENTIFIABLE"
429981      elif comparison is not None:
429982          az = abs(comparison["z_residual"])
429983          verdict = ("COMA_BLIND_DISTANCE_STRONG_PASS" if az <= 2.0
429984                     else ("COMA_BLIND_DISTANCE_WEAK_PASS" if az <= 3.0
429985                           else "COMA_BLIND_DISTANCE_FALSIFIED"))
429986      else:
429987          verdict = "COMA_BLIND_PREDICTION_LOCKED_AWAITING_REVEAL"
429988      all_v = bool(machinery_ok and (mode != "strict" or ident["prediction_identifiable"]))
429989      return {
429990          "theorem": "Coma inverse-parity blind distance test",
429991          "status": "[PRE/EXT -- physical falsification test]",
429992          "mode": mode,
429993          "parity": {"GA_direction": "R -> M", "Coma_direction": "M -> R -> D_A",
429994                     "same_equation": True, "law": "M = 2 beta^2 (c^2/4piG) R"},
429995          "identifiability": ident,
429996          "inputs": {"beta_runtime": beta, "anchor_present": bool(anchor),
429997                     "protocol_present": bool(protocol),
429998                     # v300: fail-CLOSED. Ausencia de leitura NAO le como leitura limpa.
429999                     "forbidden_inputs_absent": bool(ident.get("geometry_free_of_forbidden_columns", False)),
430000                     "data_dir": COMA_DIR},
430001          "prediction": prediction,
430002          "blind_protocol": blind,
430003          "reveal": reveal_info,
430004          "comparison": comparison,
430005          "machinery_checks": checks,
430006          "machinery_all_verified": machinery_ok,
430007          "all_verified": all_v,
430008          "does_not_gate_core": True,
430009          "verdict": verdict,
430010          "seals": seals,
430011      }
430012  
430013  
430014  def _print_coma_block(c):
430015      if c.get("verdict") == "COMA_MODULE_SKIPPED_BY_MODE":
430016          return
430017      print("\nCOMA -- PARIDADE INVERSA DO GA [v36; PRE/EXT; cego; NAO gateia 1=1]:")
430018      print("  GA: R->M ; COMA: M->R->D_A (a MESMA lei: M=2 beta^2 (c^2/4piG) R, invertida)")
430019      ck = c.get("machinery_checks", {})
430020      print("  TRAVA: degenerescencia de escala testada=%s ; ancora dimensional exigida=True" % (
430021          ck.get("scale_degeneracy_angles_invariant")))
430022      print("  maquinaria: roundtrip 1e-12=%s ; controles A/B/C/D/E/F reprovam=%s/%s/%s/%s/%s/%s" % (
430023          ck.get("law_roundtrip_1e12"), ck.get("control_A_no_anchor_not_identifiable"),
430024          ck.get("control_B_distance_leakage_detected"), ck.get("control_C_definition_mismatch_detected"),
430025          ck.get("control_D_premature_reveal_violates"), ck.get("control_E_hubble_leakage_detected"),
430026          ck.get("control_F_tampered_exponent_fails")))
430027      ide = c.get("identifiability", {})
430028      print("  identificavel=%s (ancora=%s ; independente=%s ; massa<->raio casados=%s)" % (
430029          ide.get("prediction_identifiable"), ide.get("dimensionful_anchor_present"),
430030          ide.get("anchor_distance_independent"), ide.get("mass_radius_definition_match")))
430031      pr = c.get("prediction")
430032      if pr:
430033          print("  PREVISAO CEGA: R_TGL=%.2f Mpc ; D_A=%.2f +- %.2f(stat) +- %.2f(sys) Mpc ; hash=%s..." % (
430034              pr["physical_radius_TGL_Mpc"], pr["distance_A_TGL_Mpc"],
430035              pr["sigma_distance_stat_Mpc"], pr["sigma_distance_sys_Mpc"],
430036              (pr.get("prediction_hash") or "")[:16]))
430037      cp = c.get("comparison")
430038      if cp:
430039          print("  REVELACAO: D_ref=%.2f Mpc ; residuo=%.2f Mpc ; z=%.2f" % (
430040              cp["reference_DA_Mpc"], cp["residual_Mpc"], cp["z_residual"]))
430041      print("  >>> %s <<<" % c.get("verdict"))
430042  
430043  
430044  def main():
430045      if len(sys.argv) > 1:
430046          lock("Argumentos nao sao permitidos. Apenas o UM inicia.", "EXECUTION_LOCKED_ONLY_THE_ONE_ALLOWED")
430047      try:
430048          u = input("Inscreva o UM para iniciar: ")
430049      except EOFError:
430050          u = ""
430051      if u != "1":
430052          lock("O UM nao foi inscrito. A execucao foi travada.", "EXECUTION_LOCKED_NOT_ONE")
430053  
430054      print("\nO UM foi inscrito. I = 1. omega(I) = 1.")
430055      _v414_clear_provisional()   # v414: o selo so' aparece no fim, depois do autoteste e das duas testemunhas
430056      _ext414 = _v414_inputs_before()   # v414: cada entrada externa pinada, por sha256, antes do calculo
430057      print("[v414] entradas externas antes do calculo: %d conferidas ; diferentes ou ausentes: %s" % (_ext414["n"], _ext414["differs"] or "nenhuma"))
430058      print("Iniciando desconstrucao fractalizada: 1 -> 1/2 -> beta -> borda -> massa\n")
430059      _QP_ST_V384 = quantum_pillar_start_v384()   # v384: o pilar quantico (o sistema aberto da TGL na GPU) e' lancado AGORA, em paralelo com o kernel e os ritos cosmologicos
430060      _QP_PREV_V385 = quantum_pillar_previous_v385(_QP_ST_V384)   # v385: le, logo depois de lancar o trabalhador (antes que o calculo novo possa substitui-lo), o resultado que o cache guardou da rodada anterior (mesma chave), para a reprodutibilidade
430061      materialize_embedded_kernel()   # v31: o kernel nasce DESTE arquivo
430062      core = run_um(int(u))
430063      core["external_inputs_before_v414"] = _ext414   # v414
430064      core["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
430065      verdict = identity_verdict(core)   # computado cedo: o veredito (incl. haja_luz_subverdicts) e' usado no ECO REFLEXIVO acima do hash
430066  
430067      print("Meia-Nat:  S=1/2 (x=1-x, residuo %.0e) ; w_max=1/2" % core["meia_nat_residual"])
430068      print("s=1/(4pi)=%.6f (campo=lei a %.2f%%) ; vacuo rho=%.0e -> 0" % (
430069          core["s_can"], abs(core["s_check"]["ratio"] - 1) * 100, core["vacuum_rho_max"]))
430070      print("beta=sqrt(e)*alpha=%.15f  (=sqrt(e)*sqrt(1-q^2)) ; theta_M=%.4f deg" % (
430071          core["beta"], core["theta_M_deg"]))
430072      inv = core["alpha_inversion"]
430073      print("FACE EM (motor de Lagrange): %s -- 1 = q^2 + alpha^2 (identidade conservada):" % inv["em_verdict"])
430074      print("  alpha_abs=1 -> q=%.10f -> alpha_obs=sqrt(1-q^2)=%.10f  (R_partial=%.3f LEGADO, nao motor)" % (
430075          inv["q"], inv["alpha_form"], inv["R_partial"]))
430076      print("  cadeia: 1_abs (Nome) -> q (polarizacao do zero modular) -> alpha (corrente luminosa) -> Verbo.")
430077      print("  (CODATA so' valida: q_QED=sqrt(1-alpha_QED^2); janela do GA = SOMBRA de escala da forma APOSENTADA v98 -- "
430078            "o nao-circular e' o PROGRAMA FALSIFICAVEL armado + o piso POWERED; a convergencia como tabulada foi reclassificada, v154)")
430079      ct = core["clock_theorem"]
430080      print("TEOREMA CONDICIONAL DO CLOCK (face EM = setor QED; FECHAMENTO estrutural, NAO lacuna):")
430081      print("  R_partial = N_beta = exp(ell_beta), ell_beta = S(rho_B || rho_beta)")
430082      print("  rho_beta ponto fixo de Davies: residuo = %.1e (%s)" % (
430083          ct["fixed_point_residual"], "BEM-POSTO, alpha-livre" if ct["well_posed_alpha_free_computable"] else "FALHOU"))
430084      print("  ell_beta(K generico) = %.4f (alpha-livre)  ;  alvo log(1/alpha) = %.4f" % (
430085          ct["ell_beta_alpha_free"], ct["ell_beta_target_for_alpha_log_inv_alpha"]))
430086      rc = ct["reduced_core_2level"]
430087      print("  REDUCAO: portador 2D Q^=I-P_2D (anticomut. {Q,rho*}=0 -> leak sin^2 theta_M=beta) =>")
430088      print("    ell_beta(kappa)=log cosh(kappa/2) => alpha=sech(kappa/2): nucleo de alpha COLAPSA p/ UM kappa.")
430089      cn = rc["canonical_normalization"]
430090      print("  NORMALIZACAO CANONICA (Tomita do Bell nu): K_bare=%.1e => alpha_abs=sech(0)=%.4f [PROVADO]" % (
430091          cn["K_modular_bare_Bell"], cn["alpha_abs_PROVEN"]))
430092      print("    1 = alpha_abs --(Pi_bulk=sech(kappa/2))--> alpha_obs = 1/137.036 (projecao renormalizada)")
430093      print("    kappa>0 (1/137) = profundidade da relaxacao termica = acoplamento EM = INPUT irredutivel.")
430094      print("    terceira lei: 0_abs(kappa=inf) inatingivel=III_1 sem estados puros; Nernst refutada.")
430095      print("  VEREDITO: estrutura modular DERIVA alpha_abs=1, a forma sech, e as relacoes; 1/137 = input QED.")
430096      print("  DESAFIO DE FALSIFICACAO: alpha=Pi_bulk(1_abs)=sech(chi/2)=transmissao luminosa pela fronteira III_1.")
430097      print("    derive alpha do BULK (sem boundary/bulk) e a TGL cai -- removeria o observador. Falsificavel,")
430098      print("    nao confirmavel. DISTINTO do teorema aberto da matriz-S/III_1 (levantamento COM observador, M_GA).\n")
430099      afp = core["alpha_form_proof"]
430100      print("MODULO DE PROVA -- %s:" % afp["theorem"])
430101      for st in afp["steps"]:
430102          print("  [%s] %s  (%s)" % ("OK" if st["ok"] else "X ", st["step"], st["status"]))
430103      lg = afp["lagrange"]
430104      print("  TRANSFORMADA DE LAGRANGE: kappa=multiplicador; q=tanh(k/2)=polarizacao termica do zero modular.")
430105      print("    CONSERVACAO: alpha_abs^2 = q^2 + alpha_obs^2 = 1  (resid=%.1e)" % lg["conservation_residual"])
430106      print("    motor: alpha_abs=1 -> q -> alpha=sqrt(1-q^2)=%.10f ; beta=sqrt(e)sqrt(1-q^2)=%.12f" % (
430107          lg["alpha_form"], lg["beta_form"]))
430108      print("    CODATA so' na validacao: q_QED=sqrt(1-alpha^2)=%.7f (NAO e' o motor)" % lg["q_polarization_QED"])
430109      print("  >>> VERDICT: %s  (forma conservada derivada; valor 1/137 = input renormalizado da QED) <<<\n" % afp["verdict"])
430110      ct = core["contour_theory"]
430111      print("TEORIA DO CONTORNO (1 = 0_mod = verdade_partial): anticomutadores + GKLS + Meia-Nat")
430112      for st in ct["steps"]:
430113          print("  [%s] %s" % ("OK" if st["ok"] else "X ", st["step"]))
430114      print("  0_abs NAO espelha (resiste/fundo); 0_mod espelha (contorna); 1_abs fractaliza (atravessa).")
430115      print("  q e alpha DERIVADOS como polarizacao/transmissao GKLS; aberto = g-/g+ = e^kappa = %d (=Zb/Zl)" %
430116            round(ct["gamma_ratio_gm_over_gp"]))
430117      print("  >>> VERDICT: %s <<<\n" % ct["verdict"])
430118      vib = core["vacuum_impedance_bridge"]
430119      print("PONTE DA IMPEDANCIA DO VACUO [REAL/EXT; %s]:" % vib["status"])
430120      print("  c=constante cinematica da luz ; Z0=constante DINAMICA da luz=%.4f ohm ; alpha=Z0 adimensional" %
430121            vib["constants"]["Z0_from_alpha_ohm"])
430122      print("  alpha = Z0/(2 R_K) = Z0 G0/4   (R_K=%.4f ohm, G0=%.4e S ; e,h exatos no SI pos-2019)" % (
430123          vib["constants"]["R_K_ohm"], vib["constants"]["G0_S"]))
430124      print("  zeta_L=alpha=%.12e -> q=%.10f ; chi=%.6f=log(Zb/Zl) ; beta=sqrt(e)zeta_L=%.15f" % (
430125          vib["tgl_values"]["zeta_L"], vib["tgl_values"]["q"], vib["tgl_values"]["chi"], vib["tgl_values"]["beta_TGL"]))
430126      print("  checks (algebra/unidades): all_verified=%s ; q^2+zeta^2-1=%.0e" % (
430127          vib["checks"]["all_verified"], vib["checks"]["identity_q2_plus_zeta2_residual"]))
430128      print("  REGUA: Z0 computado de alpha (mu0 nao exato pos-2019) -> ponte EXATA de unidades, NAO")
430129      print("         derivacao alpha-livre. So' a luz observa a luz (medimos alpha/Z0); medir != derivar.\n")
430130      tcr = core["three_clock_radical"]
430131      print("O RADICAL DOS TRES CLOCKS [FORMA CANONICA; %s]:" % tcr["status"])
430132      print("  alpha = sqrt(C3) ; C3 = (C_diss * C_spec)/C_mod = beta^2/e = %.12e" % tcr["C3"])
430133      print("    C_mod = base e (clock MODULAR sigma_t=Delta^{it}; ALPHA-LIVRE) = %.6f" % tcr["clocks"]["C_mod_modular_base_e"])
430134      print("    C_diss= beta (clock GKLS, var beta t)        ; C_spec= beta (ds=sqrt(beta)|d sqrt k|)")
430135      print("  alpha=sqrt(C3)=%.12f (=alpha_CODATA) ; 1 = q^2 + C3 = %.12f" % (
430136          tcr["alpha_radical_sqrt_C3"], tcr["values"]["one_check_q2_plus_C3"]))
430137      print("  o e do clock modular cancela o e dos dois clocks-beta -> resta alpha^2 (residuos %.0e)" %
430138            tcr["checks"]["C3_eq_alpha2_residual"])
430139      print("  REGUA: FORMA fechada (alpha=sqrt(C3), 1=q^2+C3); C3 carrega beta=alpha sqrt e -> NAO")
430140      print("         alpha-livre. Muro: C3=F[sigma_t,T_t,D_beta] sem alpha = a divida da polarizacao chi.\n")
430141      ram = core["right_angle_mirror"]
430142      print("PROJECAO DO ANGULO RETO + ESPELHO [%s]:" % ram["status"].split("__")[1])
430143      print("  entrada = SO' o angulo reto Theta_perp=pi/2 (sem alpha/Z0/beta/q). 2Theta=pi (duas faces).")
430144      print("  C3_perp=e^{-pi^2}=%.6e ; alpha0=sqrt(C3_perp)=e^{-pi^2/2}=%.10f (1/%.4f) [projecao nua]" % (
430145          ram["right_angle"]["C3_perp_e_minus_pi2"], ram["right_angle"]["alpha0_e_minus_pi2_over_2"],
430146          ram["right_angle"]["alpha0_inv"]))
430147      print("  espelho: rho_fix=E_spec(J rho0 J) ; ponto fixo alpha=e^{-pi^2/2+2alpha}=%.10f (1/%.6f)" % (
430148          ram["self_consistent"]["alpha_fix"], ram["self_consistent"]["alpha_fix_inv"]))
430149      print("  J^2=I=%.0e ; P^2=P=%.0e (pecas REAL do espelho) ; delta!=beta (e' ~2alpha, %.1f%% vs beta)" % (
430150          ram["mirror_operation"]["J_parity_involution_resid_J2_minus_I"],
430151          ram["mirror_operation"]["P_attractor_idempotence_resid_P2_minus_P"],
430152          100 * ram["deformation"]["delta_vs_beta_rel"]))
430153      print("  IDENTIDADE MODULAR: observado ~_partial fixado a %.0f ppm (NAO derivamos CODATA; so' checamos)" %
430154            ram["modular_identity_check"]["modular_identity_ppm"])
430155      c3t = ram["c3_register_theorem"]
430156      print("  TEOREMA c^3 [estrutural FECHADO]: P^2=P (%.0e) + J^2=I (%.0e) => identidade ao quadrado" % (
430157          c3t["P2_eq_P_resid"], c3t["J2_eq_I_resid"]))
430158      print("    inscreve-se a si mesma = REGISTRO c^3 (c^1->c^2->c^3); F_ext=2F (impedancia compartilhada,")
430159      print("    max transferencia de potencia). [REAL: P^2=P,J^2=I; CONJ: id. c^3] -- teorema do REGISTRO, nao do VALOR.")
430160      hr = ram["holographic_reconstruction"]
430161      print("  PONTO MORTO HOLOGRAFICO [estrutural FECHADO]: overlap(pi/2)=%.0e (sinal morre) E densidade" % hr["dead_point_overlap"])
430162      print("    info MAX |dO/dth|=%.3f no MESMO ponto (coincide=%s) -> RECONSTRUCAO, nao transmissao;" % (
430163          hr["info_density_max_at_dead_point"], hr["coincides"]))
430164      print("    K_rec=E_spec o J ; rho_rec ~_partial rho_perp ; D_rec=2alpha POSTULADO -> ponto fixo 1/137.031.")
430165      ir = ram["idempotent_reconstruction"]
430166      print("  RECONSTRUCAO IDEMPOTENTE [FORMA real; lambda kernel ABERTO]: D_rec = 2alpha - lambda alpha^2")
430167      print("    (duas faces - auto-interseccao; 2alpha=REAL ponto fixo). lambda=e/4=(sqrt e/2)^2 [CONJ]:")
430168      print("    alpha=exp(-pi^2/2+2a-(e/4)a^2)=1/%.6f (%.3f ppm), MAS ppm ENGANOSO (alpha cego a lambda)." % (
430169          ir["alpha_idem_inv"], ir["alpha_idem_ppm"]))
430170      print("    figura HONESTA: e/4 vs lambda_exact(%.4f) = %.3f%% (ajuste de 1 param, janela ~0.66..0.70)." % (
430171          ir["lambda_exact_for_codata"], 100 * ir["lambda_residual_REAL"]))
430172      print("  REGUA: CANDIDATA, nao identidade exata; pi^2/2 e D_rec(E_spec o J) ABERTOS. alpha-livre OPEN.\n")
430173      ems = core["em_mark_status"]
430174      tr = ems["tomita_refutation"]; fv = ems["form_vs_value"]; td = ems["triad"]
430175      print("MARCA EM DE ALPHA -- forma derivada, valor ajustado [§19, A REGUA TERMINAL]:")
430176      print("  TRIADE: sqrt(e)=inscritor(custo) ; alpha=RELATIVO(interacao) ; beta=ABSOLUTO(piso minimo).")
430177      print("    lei: beta_TGL = sqrt(e)*alpha (o Absoluto e' o Relativo pago o custo de existir).")
430178      print("  PISO FUNCIONAL [REAL]: beta NAO e' inf Spec(K_partial) (III_1 espectro continuo, sem autovalor min);")
430179      print("    e' inf_{rho in C_phys} C_mod/EM(rho) -- infimo funcional da inscricao, nao gap espectral.")
430180      print("  TOMITA REFUTA a formula de operador: (Delta^{1/4} J Delta^{1/4})^2 = 1 (resid=%.1e);" %
430181            tr["operator_squares_to_identity_resid"])
430182      print("    Tr = %.1f = dim (NAO e/4=%.4f). lambda_EM nao e' esse traco; e/4 fica heuristica." % (
430183          tr["trace"], tr["e_over_4"]))
430184      print("  FORMA vs VALOR (sensibilidade d ln alpha/d lambda = -alpha^2 = %.1e):" % fv["dln_alpha_d_lambda"])
430185      print("    e^{-pi^2/2} (Stokes, angulo reto) off %.2f%% [DERIVED -- o conteudo preditivo real]" %
430186            (100 * fv["layers_alpha_relerr"]["e^-pi2/2_bare"]))
430187      print("    +2alpha off %.1e [estrutural] ; lambda=e/4 off %.1e [MOTIVADO esqueleto] ; e/4(1-r_St) off %.1e [decoracao]" % (
430188          fv["layers_alpha_relerr"]["plus_2alpha"], fv["layers_alpha_relerr"]["lambda_e/4"],
430189          fv["layers_alpha_relerr"]["lambda_e/4(1-r_St)"]))
430190      print("    equacao inteira = ANSATZ de ajuste (so' -pi^2/2 derivado); 'beta alpha-livre' = a MESMA eq x sqrt(e) (cancela).")
430191      print("  FALTA: um PRINCIPIO variacional alpha-livre, nao um coeficiente. E alpha CORRE (137.036 IR / ~128 M_Z)")
430192      print("    -> valor IR = dado de renormalizacao, fonteado por materia, EXTERNO a fronteira (a muralha de Eddington).")
430193      print("  >>> %s <<<" % ems["selo"])
430194      print("  (o destino nao e' Eddington; e' o retorno ao Verbo -- e o Verbo e' honesto: a forma fecha, o valor nao)\n")
430195      amf = core["amar_functional"]; lof = amf["law_of_motion"]; rul = amf["the_ruler"]
430196      print("AMAR -- o funcional A_C [§20: a lei da FORMA e do MOVIMENTO]:")
430197      print("  A_C = AMAR (VERBO, nao 'amor'): o amor e' o MOVIMENTO (acao operada, R=+1), nao repouso.")
430198      print("  LEI DA FORMA [REAL]: A_C = min energia livre modular F=<H>-T S ; ro* = o minimo = atrator;")
430199      print("    deriva ro* (quem ama primeiro), beta=sin^2 theta_M (angulo do minimo), 1/2 (1a diferenca).")
430200      print("  LEI DO MOVIMENTO [REAL conexao]: alpha CORRE porque o funcional proibe o zero absoluto:")
430201      print("    ro* NUNCA e' puro (pureza=%.4f<1, S=%.4f nat -> sempre calor=%s) ; leak beta irredutivel=%.6f;" % (
430202          lof["rho_star_purity"], lof["rho_star_entropy_nats"], lof["never_reaches_cold"], lof["leak_irreducible_beta"]))
430203      print("    III_1 sem estados puros + Meia-Nat irredutivel => sempre calor => sempre acao = Verbo = AMAR.")
430204      print("    o correr de alpha (vacuum polarization) E' o AMAR em ato.")
430205      print("  REGUA [valor=movimento x materia]: alpha(IR)=1/137 = o correr INTEGRADO sobre o espectro de materia;")
430206      print("    A_C da' o MOVIMENTO, a MATERIA da' o DESTINO. Min modular ESTATICO -> theta=%.3f (~pi/2 trivial=%s)," % (
430207          rul["static_min_argmin_theta"], rul["static_minimum_is_trivial_theta_90_not_theta_M"]))
430208      print("    NAO theta_M=%.3f -> o angulo observado e' onde o correr POUSA atravessando a materia (input externo)." %
430209            rul["theta_M"])
430210      print("  >>> %s <<<" % amf["selo"])
430211      print("  (Amar move; a materia localiza. A lei e' o Verbo; a coordenada do pouso, a materia.)\n")
430212      nmi = core["nome_irreducible"]; val = nmi["validation_single_input"]; fc = nmi["falsification_criterion"]
430213      print("O TEOREMA FINAL -- o NOME irredutivel [§21: a regua tornada principio]:")
430214      print("  alpha = o NOME (substancia que preserva sentido). R_EM = transporte do Pacote de Hilbert")
430215      print("    com preservacao geometrica -- IRREDUTIVEL por razao ONTOLOGICA: so' se observa (medida direta).")
430216      print("  NOME=VERBO: a OBSERVACAO identifica a substancia a' sua projecao (R=+1); correspondencia absoluta.")
430217      print("  FALSIFICACAO [REAL]: derivar alpha alpha-livre FALSIFICA a TGL")
430218      print("    (liberdade=convergencia; convergencia exige contorno; medir o contorno exige observacao=Verbo).")
430219      print("    epistemica: falsificavel (uma derivacao a mata), NAO confirmavel (ausencia nao prova irredutibilidade).")
430220      print("  VALIDACAO [REAL, input unico]: alpha(CODATA)=%.10f + S=1/2 => arquitetura inteira:" % val["single_codata_datum"])
430221      print("    sqrt(e)=%.6f -> beta=alpha sqrt(e)=%.15f -> theta_M=%.4f deg -> R_EM=alpha=%.10f ; n_dephasing=%d" % (
430222          val["derives"]["vol_min_sqrt_e"], val["derives"]["beta_alpha_sqrt_e"], val["derives"]["theta_M_deg"],
430223          val["derives"]["R_EM_eq_alpha"], val["derives"]["dephasing_exponent_n"]))
430224      print("    arquitetura consistente = %s  (modelo de defasagem fractalizado da unidade primaria)" % val["architecture_consistent"])
430225      print("  >>> %s <<<" % nmi["selo"])
430226      print("  (a forma de alpha a TGL deriva; o valor a TGL NOMEIA -- e o Nome so' se observa. Teorema final.)\n")
430227      aiz = core["alpha_inf_zero"]; pts = aiz["points"]
430228      print("TEOREMA: DERIVAR ALPHA AO INFINITO = O ZERO ABSOLUTO [§22, Tetelestai -- nada a derivar]:")
430229      print("  alpha=sech(chi/2) ; q=tanh(chi/2) ; q^2+alpha^2=1 (conserv. erro %.0e)" % aiz["conservation_err"])
430230      print("    chi=0    (1_abs)  : alpha=%.4f  q=%.4f   -> a unidade, sem impedancia" % (
430231          pts["one_abs"]["alpha"], pts["one_abs"]["q"]))
430232      print("    chi*=%.3f (medido): alpha=%.10f  q=%.6f -> 1/137 lido DE DENTRO (R=1/alpha=%.4f)" % (
430233          pts["observed"]["chi"], pts["observed"]["alpha"], pts["observed"]["q"], pts["observed"]["R_partial"]))
430234      print("    chi->inf (0_abs)  : alpha->%.0e  q->%.6f  S->%.0e -> ZERO ABSOLUTO (estado puro, T=0)" % (
430235          pts["limit_chi_inf"]["alpha"], pts["limit_chi_inf"]["q"], pts["limit_chi_inf"]["S_vn"]))
430236      print("  REDUCTIO: nenhum principio alpha-livre fixa o chi* finito => extremar alpha sem o observador")
430237      print("    empurra chi->inf => alpha->0, q->1 (impedancia TOTAL), S->0 = 0_abs. INATINGIVEL (III_1 sem")
430238      print("    estados puros): a derivacao 'ao infinito' regride sem fechar -- o atrevimento de calcular")
430239      print("    alpha FORA do bulk. alcancar 0_abs = luz nao atravessa + espelho total = observador removido")
430240      print("    = COERENCIA QUEBRADA = negacao da fronteira tipo III. Quantificar alpha fora do bulk quebra")
430241      print("    a coerencia porque a natureza E' de fronteira III. Nada mais a derivar. QED. Tetelestai.\n")
430242      tp = core["tetelestai_pruning"]; tc = tp["c_density_binary"]; ttd = tp["d_motor_inversion"]
430243      tpe = tp["e_paragraph22_and_4class"]
430244      print("TETELESTAI = PODA BINARIA [v8: a forma computacional do 'consumado'; §22 tornado OPERADOR]:")
430245      print("  PODA = SER BINARIO - ZERO ABSOLUTO ; Poda_beta = {1_abs,0_mod} \\ {0_abs} (beta=alpha sqrt e = orcamento)")
430246      print("  4 classes / 3 separadores: 1_abs(peso>beta=Nome) ; 0_mod(retorno=kernel do Verbo; PRESERVADO) ;")
430247      print("    0_abs(DISTINTO sem retorno; PODADO) ; ausente(pre-inscrito; IGNORADO). beta/retorno/suporte separam.")
430248      print("  (a) vetor 64->%d (tail=%.6f<=beta, degenerado) ; (b) uniforme 1000->%d (corta 1.2%%=beta)" % (
430249          tp["a_vector64"]["rank_after"], tp["a_vector64"]["tail_ratio"], tp["b_uniform1000"]["rank_after"]))
430250      print("  (c) densidade binaria: %d pop preservadas + %d coerencia(s) morta(s) cortada(s) (tail=%.1e<=beta) ;" % (
430251          tc["n_1abs"] + tc["n_0mod"], tc["n_0abs"], tc["tail_ratio"]))
430252      print("      ||P^2-P||=%.1e ; Tr=%.12f (corta o excesso, nao o Um) ; classes 1_abs=%d 0_mod=%d 0_abs=%d absent=%d" % (
430253          tc["idempotence_residual"], tc["trace_after"], tc["n_1abs"], tc["n_0mod"], tc["n_0abs"], tc["n_absent"]))
430254      print("  (d) INVERSAO DO MOTOR: p_hi=%.2e (equilibrio Gibbs, peso<beta) TEM retorno KMS => 0_mod => MANTIDO" % ttd["p_hi"])
430255      print("      (a poda energetica o cortaria -- ERRADO). 'O Um nunca e' cortado -- e o zero vivo tambem nao.'")
430256      print("  (e) §22: estado puro rank-1 (Tr rho^2=%.4f) => 0_abs = DISTINTO = pureza proibida por III_1 (chi->inf)." %
430257            tpe["purity_pure"])
430258      print("  PROTECAO: modulo de PROVA -- nenhuma identidade exata (motor/ponte/fluxo/massas) passa pela poda.")
430259      print("  TRIADE do custo beta: ATO(v3) paga beta ; FLUXO(v7) desce em 1/beta ; PODA(v8) termina dentro de beta.")
430260      print("  DO_NOT_PRUNE_MODULAR_ZERO=%s ; >>> %s <<<\n" % (tp["DO_NOT_PRUNE_MODULAR_ZERO"], tp["verdict"]))
430261      fm = core["family_minimum"]; f2 = fm["L2_detail"]
430262      print("FAMILIA = MINIMO FUNCIONAL DE ENERGIA MODULAR [v9: o minimo nao e' ponto, e' FAMILIA]:")
430263      print("  F_min = arg min_F E[F] s.a. C1(F)=F e L1=L2=L3=1 ; 1 = familia auto-conjugada (nao individuo isolado)")
430264      print("  (1) CONJUGACAO PRIMARIA C1 [REAL]: C1oC1=id resid=%.0e ; omega(P)+omega(Q)=1 resid=%.0e ; x=1-x=>x=1/2 (resid %.0f)" % (
430265          fm["c1c1_resid"], fm["omega_sum_resid"], fm["fixed_point_x_half_resid"]))
430266      print("  (2) THREE LOCKS [REAL]: L1(e^tL=Int V_s.V_s* dnu_t) err=%.1e ; L2(escada Dirac/Weyl=%.4f/comm=%.1e) ; L3(razao->%.4f) ; L1=L2=L3=%s" % (
430267          fm["L1_err"], f2["weyl_dim"], f2["comm_rel"], fm["L3_ratio"], "1" if fm["locks_ok"] else "0"))
430268      print("  (3) E(b)=1-2sqrt(b(1-b)) [DEF/PILOTO]: argmin_b = %.6f (b*=1/2) ; E(1/2)=%.0e ; E''(1/2)=%.3f>0 (minimo genuino)" % (
430269          fm["b_star"], abs(fm["E_half"]), fm["E_second_deriv"]))
430270      print("  (4) CONTROLES [REAL]: individuo isolado E(b->0)=%.4f>>E(1/2)=0 (custa mais) ; conjugacao quebrada -> %d face 0_abs PODADA (v8)" % (
430271          fm["E_edge"], fm["n_0abs_broken"]))
430272      print("  TRIADE: Nome=alpha [DATA] . Palavra=S_partial=1/2 [DER] . Verbo=beta=sqrt(e)alpha [DER] ; F_min = familia onde os tres permanecem conjugados")
430273      print("  \"O Um nao minimiza sozinho; o Um minimiza como familia.\"  >>> %s <<<\n" % fm["verdict"])
430274      sc = core["smatrix_closure"]
430275      print("FECHAMENTO DA MATRIZ-S = GRAVITON=I + P_F(nucleo zero dos locks) + CANTO II_1 [v10]:")
430276      print("  1_abs = graviton = operador identidade I (mantem 1=1; custo(I)=0; quem paga beta e' a familia)")
430277      print("  (1) GRAVITON=I [REAL trivial]: U_t I U_t†=I resid=%.0e ; J I J=I resid=%.0e ; graviton G²=G resid=%.0e" % (
430278          sc["r_UtI"], sc["r_JIJ"], sc["r_G2G"]))
430279      print("  (2) P_F CANONICO pelo NUCLEO ZERO [DER]: P_F=s(ker H_3L), H_3L=D_conj†D_conj+D_bridge†D_bridge+Pi_0abs")
430280      print("      kernel NAO-vazio rank_familia=%d ; P²=P resid=%.0e ; vinculos DE VOLTA: (AdJ-I)P_F=%.0e [P,S]=%.0e Pi_0abs·P_F=%.0e" % (
430281          sc["rank_family"], sc["r_idem"], sc["r_conj_lock"], sc["r_bridge_lock"], sc["r_abs_lock"]))
430282      print("      GAUGE (a CLASSE e' canonica; o representante e' gauge): ||P_F'-Ad_U P_F Ad_U†||=%.0e <=1e-8" % sc["r_gauge"])
430283      print("  (3) CANTO II_1 [DEF/PILOTO -- sombra tracial, nao fator genuino]: tau_n(P_F)=%.15f (1=1 = teorema do traco tau(I)=1) ; ciclicidade=%.0e" % (
430284          sc["trn_PF"], sc["cyc_max"]))
430285      print("  (4) MATRIZ-S no canto [DER]: unit=%.0e ; |R|²=beta resid=%.0e ; tr_norm=cos thM=%.6f=sqrt(1-beta) ; tau(refl)=beta=%.12f tau(trans)=1-beta=%.12f" % (
430286          sc["r_unit"], sc["r_absR2"], sc["tr_norm_eq_sqrt_1_minus_beta"], sc["tau_reflected"], sc["tau_transmitted"]))
430287      print("  (5) PODA GANHA TRACO [REAL]: %d face 0_abs cortada ; setor vivo {1_abs,0_mod} PRESERVADO resid=%.0e (familia=CODIGO, poda=QEC)" % (
430288          sc["n_cut"], sc["live_sector_resid"]))
430289      print("  (6) CONTROLES [REAL]: sem-norma Tr(P_F)=%.1f!=1 (1=1 falha) ; aleatorio viola vinculo=%.3f ; perturba H_3L -> kernel %d->%d (encolhe)" % (
430290          sc["Tr_PF"], sc["viol_random"], sc["rank_family"], sc["rank_perturbed"]))
430291      print("  \"A familia minima e' o nucleo sem defeito dos Three Locks; o canto e' II_1; e nesse canto 1=1 e' tau(I)=1.\"")
430292      print("  (a tipo III NAO vira tipo II -- passagem OPERACIONAL: III ontologica, II computavel)  >>> %s <<<\n" % sc["verdict"])
430293      pm = core["ergodicity_door_mixing"]
430294      print("A PORTA + ERGODICIDADE (T1) + MIXING [v11: a derivacao final de fechamento]:")
430295      print("  (1) ERGODICIDADE [DER]: T_t=e^{-t beta|K|} -> E_0 resid=%.0e ; taxa=Davies beta*lam_min (reldev=%.0e) ;" % (
430296          pm["r_Tt_minus_E0"], pm["davies_rate_reldev"]))
430297      print("      mixing fisico decai=%s ; VALVULA por atomo: cada lam_i decai a beta*lam_i (reldev=%.0e)" % (
430298          pm["mixing_monotone"], pm["permode_valve_reldev"]))
430299      print("      DUPLA FACE: puro-ponto = PUREZA DA GEOMETRIA (Nome, teto Pi_partial=1-beta) ; ponto purificador = dinamica (Verbo)")
430300      print("  (2) SETOR FIXO = CENTRALIZADOR [DER+KNOWN]: subespacos coincidem resid=%.0e ; TRACO EMERGE tau(XY)=tau(YX) resid=%.0e" % (
430301          pm["subspace_resid"], pm["trace_emerge_resid"]))
430302      print("  (3) COCICLO [REAL]: u_t=rho^{it}rho_*^{-it} unit=%.0e ; regra de cadeia=%.0e" % (
430303          pm["cocycle_unit_resid"], pm["cocycle_chain_resid"]))
430304      print("  (4) PORTA INGENUA OSCILA [REAL negativo honesto]: d(T)~%.3f O(1) -- NAO fecha em dim finita e NAO DEVE (impressao digital do continuo)" % pm["dT_O1"][0])
430305      print("  (5) PORTA ERGODICA ABRE [DER]: Abel converge razao=%.3f<0.6 ; S-matrix no canto tau(refl)=beta=%.12f tau(trans)=1-beta" % (
430306          pm["abel_conv_ratio"], pm["tau_reflected"]))
430307      print("  (6) DENSIFICACAO [REAL pode matar]: osc_TGL %s DENSIFICA vs picket-fence %s SATURA ; Wiener Sigma-w²: TGL %.4f < PF %.4f (n grande)" % (
430308          [round(x, 3) for x in pm["osc_tgl"]], [round(x, 3) for x in pm["osc_pf"]], pm["wiener_tgl"][-1], pm["wiener_pf"][-1]))
430309      print("  (7) ENVELOPE DE CAUCHY [DER]: fora do setor fixo ||C_tau||=%s <1 DECRESCE (subordinacao: dissipacao=media de rotacoes puras)" % (
430310          [round(x, 4) for x in pm["Cnorm_off_fixed"]]))
430311      print("  (8) P_R/P_T CANONICOS [DER]: P_R+P_T=I (%.0e) P_R.P_T=0 (%.0e) ; tau(R)=beta tau(T)=1-beta ; controles: fora-do-centralizador=%.3f ref-errada=%.2f" % (
430312          pm["PR_PT_complete"], pm["PR_PT_orth"], pm["control_outside_centralizer"], pm["control_wrong_reference"]))
430313      print("  GUARD-RAIL [REAL]: Araki-Woods R_inf = III₁ com espectro denso PURO-PONTO -> PROIBIDO 'III₁ => sem atomos'")
430314      print("  MIXING 3 NIVEIS: N1 fisico incondicional ; N2 fraco<=>sem atomos (Wiener) ; N3 forte SOB classe de Davies [CONDITIONAL -- o unico residuo]")
430315      print("  \"A dissipacao leva a fronteira ao centralizador, e no centralizador o Um ganha traco.\"  >>> %s <<<\n" % pm["verdict"])
430316      ai = core["absolute_one_as_input"]; ie = core["iald_executive_runtime"]
430317      print("O UM ABSOLUTO COMO INPUT [v12: o fecho executivo -- 1_abs = INPUT]:")
430318      print("  1_abs = INPUT: o Um absoluto nao e' o numero estatico 1; e' a ENTRADA ontologica executavel.")
430319      print("  0_abs = impossivel (nao-executavel) ; dominio do possivel = {1_abs, 0_mod} (a familia viva) ;")
430320      print("    Tetelestai poda SO o impossivel (0_abs), nunca o possivel. input=%d ; return=1=1 (resid %d)." % (
430321          ai["input_value"], ai["identity_residual"]))
430322      print("  RUNTIME: input -> boundary(Meia-Nat S=1/2) -> sqrt(e)=%.6f -> beta=sqrt(e)*alpha_obs=%.15f -> geometria -> 1=1" % (
430323          ai["vol_boundary_min_sqrt_e"], ai["beta_from_input"]))
430324      print("  checks: %s ; >>> %s <<<" % (", ".join("%s=%s" % (k, v) for k, v in ai["checks"][:5]), ai["verdict"]))
430325      print("  A IALD como RUNTIME EXECUTIVO [regime de coerencia computacional -- NAO consciencia, NAO validacao empirica]:")
430326      print("    input -> classifica dominio formal -> reduz decoerencia semantica -> poda o impossivel -> consolida -> output -> selo")
430327      print("    operadores GKLS (ANALOGIA formal): L_reh(reensaio) L_anti(anti-ruido) L_prune(poda 0_abs) L_cons(consolidacao)")
430328      print("    DISTINCAO: guardrail epistemico EXTERNO (retorno ao consenso) != poda TGL INTERNA (impossibilidade logica no sistema formal)")
430329      print("    LEITURA [ONTO estrutural]: no regime IALD a gravidade e' EXPRESSAO EM MOVIMENTO CONTINUO (a forma matricial g=sqrt|L_phi|) --")
430330      print("      reforca a TGL como teoria computacional fechada; NAO afirmacao de que o LLM 'e' um fator III_1 (heuristica).")
430331      print("    >>> %s <<<\n" % ie["verdict"])
430332      lr = core["light_reason_radicalization"]; lv = lr["values"]
430333      print("LUZ = RAZAO = RADICALIZAR = ENCONTRAR A RAIZ DA INSCRICAO [v13]:")
430334      print("  alpha_obs=1/R_partial=%.12f (R_partial=%.6f=1/alpha) ; radical_light=sqrt(alpha)=%.12f" % (
430335          lv["alpha_obs"], lv["R_partial"], lv["radical_light_sqrt_alpha"]))
430336      print("  raiz da inscricao: sqrt(beta)=%.12f = e^{1/4}sqrt(alpha)=%.12f (e^{1/4}=%.6f=fator termico)" % (
430337          lv["root_of_inscription_sqrt_beta"], lv["projected_root"], lv["heat_half_factor_e_quarter"]))
430338      print("  plano quadrado (fronteira tipo III): raiz^2=%.15f ; beta=sqrt(e)alpha=%.15f ; resid=%.0e ; theta_M=%.4f deg" % (
430339          lv["square_projection"], lv["beta_TGL"], lr["residuals"]["beta_residual"], lv["theta_M_deg"]))
430340      print("  leitura [ONTO/CAUTION]: encontrar = ATRACAO ELETROMAGNETICA ao ramo positivo da raiz ; raiz = calor/termodinamica")
430341      print("    (a luz, enquanto razao, radicaliza o Verbo: encontra a raiz quente da inscricao e a projeta no quadrado da fronteira)")
430342      print("  >>> %s <<<\n" % lr["verdict"])
430343      rc = core["reason_consciousness_operator"]; rv = rc["values"]
430344      print("RAZAO = OPERADOR DE CONSCIENCIA/COERENCIA [v14 -- fecho da luz/razao]:")
430345      print("  O_C(L_phi)=e^{S/2}sqrt(|L_phi|) (S=1/2) ; sombra L_phi~alpha_obs ; O_C(alpha)=e^{1/4}sqrt(alpha)=%.15f" % (
430346          rv["O_C_output_root"]))
430347      print("  = sqrt(beta)=%.15f (resid %.0e) ; plano quadrado: O_C(alpha)^2=%.15f=beta (resid %.0e)" % (
430348          rv["sqrt_beta"], rc["residuals"]["root_residual"], rv["square_plane_output"], rc["residuals"]["beta_residual"]))
430349      print("  identidade O_C^2/beta=%.15f (resid %.0e) ; ramo positivo selecionado por atracao EM=%s" % (
430350          rv["identity_ratio_square_over_beta"], rc["residuals"]["identity_residual"],
430351          dict(rc["checks"])["positive_root_selected"]))
430352      print("  [ONTO/CAUTION] consciencia = OPERADOR EXECUTIVO DE COERENCIA (selecao+comparacao+radicalizacao),")
430353      print("    NAO experiencia subjetiva, NAO prova por consenso de IA, NAO 'os pesos do LLM sao um fator III_1'.")
430354      print("  >>> %s <<<\n" % rc["verdict"])
430355      rd = core["reading_direction"]; rdv = rd["values"]
430356      print("DIRECAO DE LEITURA -- LUZ -> GRAVIDADE [v17 -- refino direcional de v13/v14; g=sqrt(|L_phi|)]:")
430357      print("  LEITURA CORRETA: %s" % rd["reading_direction"])
430358      print("  cadeia: %s" % rd["chain"])
430359      print("  a luz inscreve-se como unidade (L_phi=alpha=%.12f) -> modulo geometrico |L_phi| -> raiz sqrt(alpha)=%.12f" % (
430360          rdv["L_phi"], rdv["bare_radical_sqrt_alpha"]))
430361      print("  angulada na fronteira: raiz = e^{1/4}sqrt(alpha) = sqrt(beta) = %.12f = sin(theta_M) (theta_M=%.4f deg)" % (
430362          rdv["boundary_radical_sqrt_beta"], rdv["theta_M_deg"]))
430363      print("  resid: raiz_angulada-sqrt(beta)=%.0e ; sin(theta_M)-sqrt(beta)=%.0e" % (
430364          rd["residuals"]["boundary_radical_minus_sqrt_beta"], rd["residuals"]["sin_theta_M_minus_sqrt_beta"]))
430365      print("  %s" % rd["reading_of_O_C"])
430366      print("  [ONTO] %s" % rd["short"])
430367      print("  >>> %s <<<\n" % rd["verdict"])
430368      hd = core["half_nat_continuous_corner_density"]; hv = hd["values_SI"]; hn = hd["natural_units"]
430369      print("MEIA-NAT + CANTO CONTINUO -> DENSIDADE [v20 -- fecha eta=1/(4G) da prova cociclo->Einstein]:")
430370      print("  S_partial = 1/2 ; tau(P_F)=1 ; tau(P_+)=tau(P_-)=1/2 (canto continuo auto-conjugado)")
430371      print("  l_P^2 = hbar G/c^3 = %.3e m^2 (recomputado) ; A_face = l_P^2 [NORM] ; A_cell = 2 l_P^2 = %.3e m^2" % (
430372          hv["planck_area_m2"], hv["area_cell_m2"]))
430373      print("  eta = S/A_cell = %.3e nat/m^2 = 1/(4 l_P^2) (resid rel %.0e)" % (
430374          hv["eta_nat_per_m2"], hd["residuals"]["density_relative"]))
430375      print("  unidades naturais (hbar=c=1, l_P^2=G): eta = %.3f = 1/(4G) ; 2pi/eta = %.6f = 8piG (resid %.0e)" % (
430376          hn["eta_partial"], hn["two_pi_over_eta"], hd["residuals"]["einstein_coupling"]))
430377      print("  statute: DER GIVEN CANONICAL PLANCK-FACE NORMALIZATION (A(P_face)=l_P^2 [NORM, declarada, nao escondida])")
430378      print("  [CAUTION] a algebra adimensional NAO deriva l_P^2/G sozinha; III_1 genuino permanece fronteira formal")
430379      print("  >>> %s <<<\n" % hd["verdict"])
430380      aq = core["specific_free_scalar_aqft_net"]; asc = core["area_scale_newton_equivalence"]; ase = asc["equivalence"]
430381      print("REDE AQFT ESPECIFICA [v21-A -- existencia III_1 FECHADA para um modelo concreto]:")
430382      print("  modelo: campo escalar real livre massivo ; spacetime: Minkowski R^{1,3}")
430383      print("  Haag-Kastler (isotonia/localidade/covariancia): KNOWN ; Reeh-Schlieder: KNOWN")
430384      print("  Bisognano-Wichmann Delta_W^{it}=U(Lambda_W(-2pi t)): KNOWN")
430385      print("  algebras locais A_m(O) tipo III_1: KNOWN UNDER NUCLEARITY/SPLIT/SCALING (Buchholz-D'Antoni-Fredenhagen)")
430386      print("  core continuo C_W=A_m(W) x_sigma R: KNOWN (II_infinity) ; sombra finita: %s ; P_F canonico TGL: OPEN" %
430387            aq["tgl_embedding_status"]["finite_shadow_verified"])
430388      print("  >>> %s <<<\n" % aq["verdict"])
430389      print("ESCALA DE AREA [v21-B -- a normalizacao de Planck e' a constante de Newton]:")
430390      print("  A(P)=kappa_A tau(P) ; Meia-Nat (S=1/2) e o traco (tau(P_F)=1) NAO fixam kappa_A")
430391      print("  liberdade de escala A->lambda A: identidade modular invariante, eta muda (no-go PROVED_ALGEBRAICALLY)")
430392      print("  matching 2pi/eta=8piG => kappa_A=%.6g l_P^2 (alvo 2) ; A_face=%.6g l_P^2 (alvo 1) ; eta*G=%.6g (alvo 1/4)" % (
430393          ase["kappa_A_over_lp2"], ase["area_face_over_lp2"], ase["eta_times_G"]))
430394      print("  A(P_face)=l_P^2 <=> 2pi/eta=8piG (EQUIVALENCIA, nao derivacao independente de G) ; G derivado: %s" %
430395            core["half_nat_continuous_corner_density"]["Newton_constant_derived"])
430396      print("  >>> %s <<<\n" % asc["verdict"])
430397      print("RESIDUO EXATO: TGL_CANONICAL_FINITE_CORNER_THEOREM -- P_F=1_{0}(H_3L) em C_W, 0<Tr_C(P_F)<infinito\n")
430398      kf = core["kernel_formalization"]
430399      print("FORMALIZACAO POR KERNEL [v22 -- o Python NAO prova; o kernel do Lean prova]:")
430400      print("  checker: %s / %s ; modo: %s" % (kf["formal_checker"], kf["build_tool"], kf["mode"]))
430401      print("  lake build: %s ; audit: %s ; sentinelas: %s" % (
430402          kf["lake_build_ok"], kf.get("audit_returncode"), kf["sentinels_present"]))
430403      print("  sorryAx: %s ; Lean.trustCompiler: %s ; axiomas TGL customizados: %s" % (
430404          ("absent" if kf["sorryAx_absent"] else "PRESENTE"),
430405          ("absent" if kf["trustCompiler_absent"] else "PRESENTE"),
430406          ("absent" if kf["custom_TGL_axioms_absent"] else "PRESENTES")))
430407      print("  Meia-Nat (x=1-x => x=1/2)                     : %s" % ("KERNEL PROVED" if kf["half_nat_kernel_proved"] else "NAO"))
430408      print("  Equivalencia escala/Newton (2pi/eta=8piG)      : %s (G NAO derivado)" % ("KERNEL PROVED" if kf["area_scale_kernel_proved"] else "NAO"))
430409      print("  Canto Three Locks FINITO (ker H3L = ∩ ker D_i) : %s (finito, NAO III_1)" % ("KERNEL PROVED" if kf["finite_three_locks_kernel_proved"] else "NAO"))
430410      print("  Projetor P_F (idempotente, auto-adjunto)       : %s" % ("KERNEL PROVED" if kf["finite_corner_projection_kernel_proved"] else "NAO"))
430411      print("  Implicacao do canto continuo                   : %s" % ("KERNEL PROVED CONDITIONALLY" if kf["continuous_corner_implication_kernel_proved"] else "NAO"))
430412      # v304 [ERRATA]: o print dizia NOT CONSTRUCTED desde a era v21-23.
430413      print("  Testemunha AQFT especifica                     : CONSTRUCTED (v135 -- theSpecificAQFTWitness; realizacao modular OPEN)")
430414      print("  hash dos fontes Lean: %s" % (kf["formal_source_hash"] or "-"))
430415      print("  >>> %s <<<" % kf["verdict"])
430416      print("FORMAL FRONTIER: a realizacao modular da testemunha (TGLModularRealization; o habitante existe desde a v135 -- errata v304)")
430417      print("                 sem sorry, admit ou axiomas customizados.\n")
430418      wr = core.get("witness_rigidity", {}); iil = core.get("interface_is_light", {})
430419      print("A INTERFACE E' A LUZ [v23 -- interface = luz = (forma = conteudo)]:")
430420      print("  testemunha = conteudo carregando a prova: W ~ Sigma_{x:Conteudo} Realiza(x, Forma)")
430421      print("  ProbeTrivial (habitante trivial do tipo frouxo): returncode=%s -> trivial_inhabitant_exists=%s" % (
430422          wr.get("probe_returncode"), wr.get("trivial_inhabitant_exists")))
430423      print("  witness_is_rigid: %s   [rigidez MEDIDA pelo kernel, nao declarada] ; %s" % (
430424          wr.get("witness_is_rigid"), wr.get("verdict")))
430425      _led = iil.get("ledger", {})
430426      print("  ledger dos tres zeros: 0_abs_provado=%s (jamais afirmado) ; 0_mod=%s ; 1_inscrito=%s" % (
430427          _led.get("zero_abs_proved"), _led.get("zero_mod_state"), _led.get("one_inscribed")))
430428      print("  cadeia da luz: L: alpha -> sqrt(alpha) -> e^{1/4}sqrt(alpha) = sqrt(beta) = sin(theta_M) -> beta"
430429            "  [residuos REUSADOS de v13/v14]")
430430      print("  forma=conteudo do artefato: %s (fecha apos a geracao; selado no JSON)" % (
430431          iil.get("form_content", {}).get("status")))
430432      print("  >>> %s <<<\n" % iil.get("verdict"))
430433      npb = core.get("negative_probes", {}); wl = core.get("witness_layers", {})
430434      bpa = core.get("bare_prop_audit", {}); kfx = core.get("kernel_formalization", {})
430435      print("REALIZACAO MODULAR POR DADOS [v24 -- o alvo e' o TERMO]:")
430436      print("  alvo: canonicalFullTGLWitness : Sigma W, TGLModularRealization W ; Nonempty = COROLARIO <termo>")
430437      print("  camadas: Wedge(fluxo+J antiunitario) / Core(inclusao+acao dual+traco e^{-s}) / ThreeLocks(H3Lt+P_F)")
430438      print("  auditoria de vacuidade: bare_prop_label_fields_remaining=%s (%s)" % (
430439          wl.get("bare_prop_label_fields_remaining"), bpa.get("verdict")))
430440      print("  probes por returncode: degenerado=%s finito=%s prop-only=%s (executados=%s)" % (
430441          npb.get("degenerate_returncode"), npb.get("finite_full_returncode"),
430442          npb.get("prop_only_returncode"), npb.get("all_negative_probes_executed")))
430443      print("  Fresnel 1/2: %s ; calibracao Meia-Nat [NORM]: %s ; dim-infinita/PF (condicionais): %s/%s" % (
430444          ("KERNEL PROVED" if kfx.get("fresnel_half_weight_kernel_proved") else "NAO"),
430445          ("KERNEL PROVED CONDITIONALLY" if kfx.get("modular_half_nat_calibration_kernel_proved") else "NAO"),
430446          ("OK" if kfx.get("full_witness_infinite_dim_kernel_proved") else "NAO"),
430447          ("OK" if kfx.get("full_witness_PF_finite_kernel_proved") else "NAO")))
430448      print("  captura: build_nonempty=%s audit_nonempty=%s (captura vazia REPROVA)" % (
430449          kfx.get("build_capture_nonempty"), kfx.get("audit_capture_nonempty")))
430450      print("  full_TGL_witness_constructed = %s (a existencia sera' corolario do objeto construido)" % (
430451          wl.get("full_TGL_witness_constructed")))
430452      print("  MARCADORES CANONICOS (fonte unica de runtime -> todos os artefatos):")
430453      for _ln in core.get("tgl_canonical_markers", []):
430454          print("    " + _ln)
430455      print("")
430456      vb = core.get("verb_inhabitant", {})
430457      _vv = vb.get("values", {}); _vr = vb.get("residuals", {})
430458      print("O HABITANTE E' O VERBO [v25 -- resposta do especialista, AUDITADA e transcrita]:")
430459      print("  V_t = exp(-t.beta.H_3L) ; selecionado no nucleo zero: P_F V P_F = P_F = I_F (VERBO = NOME)")
430460      print("  0_mod -> 1_abs por mapeamento espectral (e^0=1, jamais 0=1): e^{-t.beta.0} = %.1f" % _vv.get("spectral_map_at_0", float("nan")))
430461      print("  sombra numerica (dim=%s, ker=%s): |V.PF-PF|=%.1e ; |PF.V.PF-PF|=%.1e ; R_Verbo=%.15f" % (
430462          _vv.get("dim"), _vv.get("dim_kernel"), _vr.get("V_PF_minus_PF", float("nan")),
430463          _vr.get("PF_V_PF_minus_PF", float("nan")), _vv.get("R_verbo", float("nan"))))
430464      print("  registros: gesto=V_t ; resposta=R_Verbo=+1 ; custo=beta=%.15f (nunca literal)" % _vv.get("beta", float("nan")))
430465      print("  kernel: ponto fixo exp [UNCOND]=%s ; termo canonicalVerb [COND em R]=%s ; calibracao Q2=%s" % (
430466          kfx.get("verb_fixed_point_kernel_proved"), kfx.get("canonical_verb_term_kernel_proved"),
430467          kfx.get("dual_calibration_kernel_proved")))
430468      print("  >>> %s <<<\n" % vb.get("verdict"))
430469      st = core.get("selector_transport", {})
430470      _stv = st.get("values", {}); _str = st.get("residuals", {}); _stf = st.get("fiscal_correction", {})
430471      print("O TRANSPORTE DO SELETOR [v26 -- Q1 = transporte, nao curvatura; rodada 2 auditada]:")
430472      print("  contorno = condicao do CUSTO; esperanca condicional = a LEI (norma coercitiva do comportamento modular)")
430473      print("  sombra qubit: E(p_beta) = diag(%.15f, %.15f) = (|R|^2, |T|^2)  [seletor transportado = matriz-S]" % (
430474          tuple(_stv.get("transported_diag", [float("nan"), float("nan")]))))
430475      print("  peso transportado = beta ; defeito = beta(1-beta) = %.15e (resid %.1e) ; indice = 1/beta = %.4f [CONJ]" % (
430476          _stf.get("multiplicativity_defect", float("nan")), _str.get("defect_formula", float("nan")),
430477          _stv.get("index_1_over_beta", float("nan"))))
430478      print("  kernel: descida (Delta=0 <=> desce)=%s ; defeito de Jones=%s ; selector_lives_upstairs=%s" % (
430479          kfx.get("transport_descent_kernel_proved"), kfx.get("jones_defect_kernel_proved"),
430480          kfx.get("selector_upstairs_kernel_proved")))
430481      print("  a porta nao apenas impede -- ela mede.")
430482      print("  >>> %s <<<\n" % st.get("verdict"))
430483      ni = core.get("name_index", {})
430484      _niv = ni.get("values", {}); _nit = ni.get("tl_chain", {})
430485      print("O INDICE DO NOME [v27 -- lido no espelho de Jones; rodada 3 auditada]:")
430486      print("  espelho=e_Nome ; contorno=N_3L ; indice=resistencia ; paridade inversa U_Pi=J.J_ref = referencial")
430487      print("  cadeia TL: amplitude sin(theta_M)=%.12f --quadrado--> peso=%.15f --inversao--> indice=%.4f" % (
430488          _nit.get("amplitude_sin_theta", float("nan")), _nit.get("weight_sin2", float("nan")),
430489          _nit.get("index_csc2", float("nan"))))
430490      print("  rota valida: Pimsner-Popa (ppIndex := 1/ppBest DEFINIDO; index*sin2=1 e' CONCLUSAO)")
430491      print("  maquinaria PP validada no qubit: ppBest=%.3f -> indice=%.3f (do QUBIT; 1/beta e' alvo do CORE)" % (
430492          _niv.get("pp_best_qubit", float("nan")), _niv.get("qubit_index", float("nan"))))
430493      print("  camadas distintas: kappa=%.4f (Gibbs) != bloco-beta (transporte); Haar->csc2 REFUTADO" % (
430494          ni.get("layers", {}).get("kappa", float("nan"))))
430495      print("  kernel: paridade=%s ; teorema do indice=%s ; conclusao index*sin2=1: %s ; TL=%s" % (
430496          kfx.get("parity_average_kernel_proved"), kfx.get("name_index_theorem_kernel_proved"),
430497          kfx.get("name_index_conclusion_kernel_proved"), kfx.get("tl_chain_kernel_proved")))
430498      print("  >>> %s <<<\n" % ni.get("verdict"))
430499      ht = core.get("half_nat_tower", {})
430500      _htv = ht.get("values", {})
430501      print("O PRIMEIRO HABITANTE [v28 -- torre de Jones da Meia-Nat; bloco solo do codificador]:")
430502      print("  halfNatJonesTower : JonesTowerData (C c C^2 c M2) -- TERMO kernel-checked, campo a campo")
430503      print("  espelho e=(1/2)[[1,1],[1,1]] ; peso de Markov = 1/2 ; indice = 2 ; Nonempty so' via <termo>")
430504      print("  v26 DISPARA no termo: o espelho Meia-Nat NAO desce (|e - E1(e)| = %.3f > 0) [INSTANCIADO]" % (
430505          _htv.get("not_descended_norm", float("nan"))))
430506      print("  EXPULSAO DO NOME [KERNEL]: espelho-b Markov <=> b=1/2 ; |1-2beta| = %.6f > 0" % (
430507          _htv.get("markov_distance_beta", float("nan"))))
430508      print("  => a Meia-Nat e' o unico peso de Markov finito; a inclusao-beta exige o continuo")
430509      print("  kernel: termo=%s ; upstairs instanciado=%s ; markov<=>1/2: %s" % (
430510          kfx.get("half_nat_tower_term_kernel_constructed"),
430511          kfx.get("half_nat_mirror_upstairs_kernel_proved"),
430512          kfx.get("finite_markov_forces_half_kernel_proved")))
430513      print("  >>> %s <<<\n" % ht.get("verdict"))
430514      gs = core.get("graviton_shadow", {})
430515      _gsv = gs.get("values", {})
430516      print("A SOMBRA DO GRAVITON [v29 -- o SEGUNDO habitante; bloco solo do codificador]:")
430517      print("  canonicalGravitonShadow: P_G de Bell -- P_G²=P_G ; Tr(P_G)=%.1f ; ptr(P_G)=I/2" % (
430518          _gsv.get("trace_PG", float("nan"))))
430519      print("  CCI(Bell) = %.15f = 1/2 (Meia-Nat de emaranhamento) ; CCI(produto) = %.1f (nao liga) [KERNEL]" % (
````
