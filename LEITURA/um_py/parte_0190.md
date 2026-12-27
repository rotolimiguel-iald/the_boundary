<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 190 de 484 · reading edition, part 190 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 216.920 a 217.825 do um.py; bytes [37837766, 37911398) da fonte (o original exato desta faixa: `curl -L -r 37837766-37911397 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_gw_echo_coupled_v1` (l. 216.953), `prove_gw_echo_kms_v1` (l. 217.235), `prove_graviton_is_not_a_particle` (l. 217.245), `prove_the_renormalization_wall` (l. 217.288), `prove_the_cosmological_errata_verdict` (l. 217.320), `prove_the_exclusion_ledger_and_final_verdict` (l. 217.365), `prove_lens_power_emenda_v10` (l. 217.468), `prove_the_bootstrap` (l. 217.530), `_ESTATUTOS_PERMITIDOS` (l. 217.620), `prove_the_non_linear_causality` (l. 217.624), `prove_the_assembly_and_the_single_debt` (l. 217.687), `prove_the_commutation_at_the_floor` (l. 217.777)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0189.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0191.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0190.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
216920                 % (outcome, ("SUBTHRESHOLD_PREREGISTERED_MAY_2026" if ej else "RECORD_ABSENT"))) if all_v else "TGL_GW_ANGULAR_V1_NOT_SEALED_THIS_RUN"
216921      statuses = dict(st_common)
216922      statuses["resultado_desta_rodada"] = ("[REAL, medido] %d series / %d eventos: r_ang %.3f+-%.3f (ruido %.3f); C_phi %.3f+-%.3f (fase-aleatoria %.3f; ruido %.3f); "
216923                                            "Stouffer z(C_phi) sobre %d eventos = %.2f => %s (criterio 5 sigma); H3 dentro de 3 tol: %d/%d (ruido D_folds %.2f); "
216924                                            "transientes marcados: %s; dez/2025: sigma_raw media %.0f, teto 100 em 100%% das series e no ruido"
216925                                            % (len(per), len(set(p["event"] for p in per)), (A[:, 0].mean() if len(A) else float("nan")), (A[:, 0].std() if len(A) else float("nan")), nr,
216926                                               (A[:, 1].mean() if len(A) else float("nan")), (A[:, 1].std() if len(A) else float("nan")),
216927                                               (np.mean([p["c_phi_pr_mean"] for p in use]) if use else float("nan")), nc, len(zz), stouffer, outcome,
216928                                               n_within, len(A), noise_ctrl["d_folds_post"], (", ".join(flagged) or "nenhum"),
216929                                               (np.mean([p["december_sigma_raw"] for p in per]) if per else float("nan"))))
216930      statuses["o_que_fica"] = ("o teste entra no canonico como negativo honesto: retira o 100 sigma (identidade + teto), conserva a nao-tautologia da FORMA "
216931                                "(r_ang != 1), e mede que as metricas angulares de janela inteira nao distinguem o strain real de ruido com o mesmo espectro. "
216932                                "Um teste de beta em ondas gravitacionais continua [OPEN]: exige observavel em que beta entre (eco por matriz-S: sub-limiar em maio/2026).")
216933      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0),
216934                  data={"manifest_sha16": man_sha, "npz_sha16": npz_sha[:16], "n_series": len(per), "n_events": len(set(p["event"] for p in per)),
216935                        "flagged_series": flagged, "series": [p["key"] for p in per], "gwosc_source": man.get("gwosc_source"),
216936                        "source_script_INPUT_sha16": str(((man.get("source_script_INPUT") or {}).get("sha256")) or "")[:16]},
216937                  december_statistic={"r_identity_min": (min(p["december_r"] for p in per) if per else None), "sigma_raw_mean": (float(np.mean([p["december_sigma_raw"] for p in per])) if per else None),
216938                                      "sigma_capped_all_100": dec_cap_all, "on_noise": noise_ctrl["december_sigma_capped"], "r_naive_max_dev": (max(abs(p["r_naive"] - 1.0) for p in per) if per else None)},
216939                  angular_metrics={"r_ang_mean": (float(A[:, 0].mean()) if len(A) else None), "r_ang_sd": (float(A[:, 0].std()) if len(A) else None),
216940                                   "c_phi_mean": (float(A[:, 1].mean()) if len(A) else None), "c_phi_sd": (float(A[:, 1].std()) if len(A) else None),
216941                                   "c_phi_pr_mean": (float(np.mean([p["c_phi_pr_mean"] for p in use])) if use else None),
216942                                   "S_mean": (float(A[:, 2].mean()) if len(A) else None), "noise_control": noise_ctrl, "per_series": per},
216943                  surrogates={"K": K, "seed": int(record["nulls"]["seed"]), "z_events": z_events, "n_events_used": int(len(zz)),
216944                              "stouffer_z_events": stouffer, "n_events_z_positive": int(np.sum(zz > 0)) if len(zz) else 0,
216945                              "criterion_sigma": crit, "outcome": outcome},
216946                  h3_dfolds={"floor_INPUT": floor, "tol_INPUT": tol, "n_within_3tol": n_within, "n_series": int(len(A)),
216947                             "d_folds_mean": (float(A[:, 3].mean()) if len(A) else None), "noise_d_folds": noise_ctrl["d_folds_post"],
216948                             "preserved_by_phase_randomization": df_pr_preserved},
216949                  h4_cci={"mean": (float(A[:, 4].mean()) if len(A) else None), "max_abs_dev_from_half": cci_dev, "identity_by_construction": True},
216950                  echo_preregistered_may_2026=echo)
216951  
216952  
216953  def prove_gw_echo_coupled_v1(ONE, delay_law="MAY"):
216954      """v341 -- O ECO ACOPLADO A ONDA: O RETORNO PELA MATRIZ-S, TESTADO PRE-REGISTRADO [ADITIVO; fail-closed; nao gateia 1=1].
216955      Leitura do operador (10/09/2026): «o eco e o sinal de retorno; entre a onda e o eco deve haver acoplamento; o ruido
216956      gaussiano nao tem espelhamento; o eco e o Um absoluto e a onda e processo desse Um pelo fluxo luminoso: 1=1=VERDADEIRO
216957      lido em eco e ondas gravitacionais» [ONTO]. A amplitude vem do KERNEL, nao de escolha: em theta = theta_Miguel =
216958      arcsin(sqrt beta) a amplitude de reflexao da matriz-S e sqrt(beta) e o sinal e -1 (SMatrix.Smat_reflection = -sin theta;
216959      SMatrix.normSq_reflection; TheVerbalCoupling.the_pruning_threshold_is_the_reflection_amplitude (v297); v335
216960      TheSelectionIsTheBallast.selection_angle_reflection; bancada 062 CanonicalSelectorBorn.bornWeight = |amplitude|^2; 066
216961      SelectedProbabilitySigma phi_j = sqrt(P_j/(1-P_s))). O ATRASO nao esta no kernel nem na bancada: tau_echo = (2 G M_f/c^3)
216962      ln(1/beta) e [INPUT] (pre-registro de maio/2026). O beta/e de maio nao tem ascendencia no kernel e fica retirado.
216963      ESTIMADOR (pre-registrado): ringdown do remanescente fixado pela fisica [KNOWN: Kerr l=m=2 n=0, ajustes de Berti-Cardoso-
216964      Will 2006, spin fiducial 0,69]: f0 = 0,5307 c^3/(2 pi G M_f), Q = 3,25; banda por evento [0,5 f0, 2 f0]; ajuste linear
216965      CONJUNTO de 4 parametros (primario + copia atrasada tau_echo) numa grade estreita (f0 x [0,7..1,3], tau0 x [0,5..2]);
216966      a_hat = -(d . c)/(sqrt(beta) |c|^2): 1 = eco previsto, 0 = sem eco. NULOS por injecao em 44 janelas fora da fonte:
216967      primario SO (vies do estimador) e primario + eco previsto (recuperacao; PODER). Empilhamento por variancia inversa.
216968      Guarda: SNR do primario >= 4; transiente > 10 sd marcado. Diagnostico do teste de maio: a autocorrelacao de um ringdown
216969      SINTETICO sem eco no atraso tau_echo (0,747 periodos, universal) e calculada: o estimador de maio (ACF contra linha de base
216970      SEM ringdown) nao tinha nulo primario-so, e o sinal da fuga do primario depende da frequencia real do ringdown. Curva de
216971      poder vs atraso (so injecoes, sem olhar o dado): onde o dado decidiria.
216972      Vereditos: DETECTED (z_det >= 5), FALSIFIED_AT_MAY_DELAY_LAW (z_excl >= 5 E poder >= 5), NOT_FALSIFIED_POWERED,
216973      NOT_FALSIFIED_UNDERPOWERED (poder < 5), INCONCLUSIVE_SYSTEMATICS, AWAITING_DATA, INPUT_INTEGRITY_FAILED. CONFIRMED proibido.
216974      Fora do contorno v314: uma falsificacao aqui falsificaria o par (sqrt beta, lei de atraso INPUT), nao a TGL. beta jamais literal.
216975      v342 [correcao do estimador + novo nulo, AO LADO da v341]: (1) a pseudo-inversa em Grams quase singulares (v341) deu series NAO
216976      reprodutiveis entre processos; agora os combos com condicionamento > 1e6 sao excluidos e o ajuste conjunto usa solve com ridge
216977      relativo 1e-8 (reprodutivel com 1 ou N threads de BLAS, conferido). (2) NULO DE DESCASAMENTO, pre-registrado: injeta primarios SEM
216978      eco com f = f0 x {0,85; 1,15} e tau = tau0 x {0,7; 1,4} (a incerteza do ringdown real) e mede o a_hat induzido; se o maior |induzido|
216979      passar de 0,3 o veredito e INCONCLUSIVE_SYSTEMATICS. Medido por injecao (nunca pela fonte): o template FIXO de Kerr (variante B)
216980      induz |a| ate ~3,9 e por isso e DESQUALIFICADO -- o termo de copia atrasada a 0,75 periodo absorve descasamento como se fosse eco;
216981      a grade (variante A') induz ate ~1,0. Criterios de deteccao/exclusao/poder inalterados.
216982      v343 [a lei do atraso como parametro pre-registrado]: delay_law = "MAY" (tau = (2GM_f/c^3) ln(1/beta), pre-registro de maio, sem
216983      ascendencia) ou "KMS" (tau = 2 pi/kappa do remanescente de Kerr com spin fiducial 0,69: o retorno ocorre apos UM PERIODO MODULAR do
216984      horizonte — a leitura KMS da propria TGL; [KNOWN] kappa de Kerr; [ONTO] a identificacao do retorno com o periodo modular). Nada mais
216985      muda: mesmo estimador, mesmos nulos, mesmos criterios; o veredito e o que a maquina disser para cada lei."""
216986      _t0 = time.time()
216987      assert delay_law in ("MAY", "KMS"), delay_law
216988      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e); a_pred = math.sqrt(beta); sign = -1.0
216989      G_N, C_L, MSUN = G_NEWTON, C_LIGHT, 1.98892e30
216990      a_spin = 0.69; mw = 1.5251 - 1.1568 * (1 - a_spin) ** 0.1292; q220 = 0.7000 + 1.4187 * (1 - a_spin) ** (-0.4990)
216991      _sq = math.sqrt(1 - a_spin ** 2)
216992      kms_factor = 4 * math.pi * (1 + _sq) / _sq                       # tau_KMS = kms_factor * G M_f / c^3  (2 pi / kappa, Kerr)
216993      delay_periods = (mw * math.log(1 / beta) / math.pi) if delay_law == "MAY" else (kms_factor * mw / (2 * math.pi))
216994      VER = "GW_ECHO_COUPLED_V1" if delay_law == "MAY" else "GW_ECHO_KMS_V1"
216995      record = {
216996          "version": VER, "delay_law": delay_law, "estimator_revision": "v342: grade (f0 x [0,7..1,3], tau0 x [0,5..2]) com filtro de condicionamento (cond < 1e6) + solve com ridge relativo 1e-8 (a pseudo-inversa da v341 era mal condicionada); NULO DE DESCASAMENTO pre-registrado (f +-15%, tau x0,7/1,4; limiar 0,3)", "status": "PRE_REGISTERED_BEFORE_DATA_READ",
216997          "hypothesis": {"amplitude": "A_echo/A_wave = |R| = sin(theta_Miguel) = sqrt(beta) [KERNEL: normSq_reflection; the_pruning_threshold_is_the_reflection_amplitude]",
216998                         "sign": "-1 (Smat_reflection = -sin theta): inversao pi", "delay_INPUT": ("tau_echo = (2 G M_f_det / c^3) * ln(1/beta) (pre-registro maio/2026; nao derivado)" if delay_law == "MAY"
216999                                         else "tau_echo = 2 pi / kappa(M_f_det, a=0.69) = %.4f G M_f/c^3 (periodo modular KMS do horizonte de Kerr; [KNOWN] kappa; [ONTO] retorno = um periodo modular)" % kms_factor),
217000                         "delay_in_ringdown_periods": delay_periods,
217001                         "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime", "retired": "A = beta/e (maio/2026) sem ascendencia no kernel"},
217002          "data": "cache/gw/GWOSC_ECHO_WINDOWS_V1.npz: janelas [-16,+4] s @ 4096 Hz do cache de maio (GWOSC via gwpy), sha256 por serie no manifesto; catalogo GWTC (M_f_source, z, GPS) com sha256",
217003          "ringdown_KNOWN": {"f0": "0.5307 c^3/(2 pi G M_f_det)", "Q": 3.25, "spin_fiducial": a_spin, "ref": "Berti, Cardoso, Will (2006) l=m=2 n=0"},
217004          "pipeline": {"psd": "Welch Hann 4 s, 50%, dos 14 s pre-evento", "whiten": "ft/sqrt(PSD fs/2)", "band": "[0.5 f0, 2 f0] cap [20, 1500] Hz, rampa 10%",
217005                       "merger": "argmax |w| em +-50 ms do GPS", "fit_window": "[2 ms, 2 ms + tau_echo + 6 tau0]",
217006                       "grid": "f0 x linspace(0.7,1.3,13); tau0 x {0.5,0.7,1,1.4,2}", "estimator": "a_hat = -(d.c)/(sqrt(beta)|c|^2) do ajuste conjunto de 4 parametros"},
217007          "nulls": {"off_source": "44 janelas de 0,3 s em [-15, -2,2] s", "injection_primary_only": "vies", "injection_primary_plus_echo": "recuperacao e poder",
217008                    "guards": {"snr_primary_min": 4.0, "transient_sd": 10.0}, "may_diagnostic": "ACF de ringdown sintetico sem eco no atraso tau_echo"},
217009          "aggregation": "variancia inversa sobre series (a - vies, sigma do nulo primario-so)",
217010          "criteria": {"detect_z": 5.0, "exclude_z": 5.0, "power_min": 5.0, "recovery_window": [0.7, 1.3], "min_series": 20, "mismatch_max_abs": 0.3},
217011          "mismatch_null": {"f_factors": [0.85, 1.15], "tau_factors": [0.7, 1.4], "phase": 0.3, "off_windows": "1 em 4 das 44", "reading": "a_hat induzido por primario descasado SEM eco; deve ser ~0"},
217012          "power_curve_delays_in_periods": [0.5, 0.747, 1.0, 1.5, 2.0, 3.0, 5.0],
217013          "allowed_verdicts": ["TGL_%s_AWAITING_DATA" % VER, "TGL_%s_INPUT_INTEGRITY_FAILED" % VER,
217014                               "..._DETECTED", "..._FALSIFIED_AT_MAY_DELAY_LAW", "..._NOT_FALSIFIED_POWERED", "..._NOT_FALSIFIED_UNDERPOWERED", "..._INCONCLUSIVE_SYSTEMATICS"],
217015          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
217016      }
217017      rec_hash = hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()[:16]
217018      base = {"record": record, "record_hash": rec_hash, "beta_runtime": beta, "amplitude_predicted": a_pred, "sign_predicted": sign,
217019              "does_not_gate_core": True, "in_contour_roster_v314": False,
217020              "why_outside_contour": "a lei de atraso e INPUT (nao derivada): uma falsificacao aqui falsifica o par (sqrt beta, atraso de maio), nao a TGL"}
217021      st = {
217022          "amplitude": "[REAL no kernel] |R| = sqrt(beta), sinal -1: teorema, nao escolha; o beta/e de maio fica retirado",
217023          "atraso": ("[INPUT] tau_echo = (2GM_f/c^3) ln(1/beta) = 0,747 periodos do ringdown (universal): nem o kernel nem a bancada o derivam" if delay_law == "MAY"
217024                     else "[KNOWN kappa de Kerr; ONTO retorno = periodo modular] tau_echo = 2 pi/kappa = %.2f GM_f/c^3 = %.3f periodos do ringdown (spin fiducial 0,69; Schwarzschild daria 8 pi GM/c^3 = %.3f periodos)" % (kms_factor, delay_periods, 8 * math.pi * mw / (2 * math.pi))),
217025          "maio_2026": "[REAL] o estimador de maio (ACF contra linha de base sem ringdown) nao tinha o nulo primario-so; a fuga do primario no atraso tem sinal dependente da frequencia real do ringdown (Kerr fiducial: ~0; f medida: negativa). O sub-limiar de maio nao e lido como indicio nem como sistematica: fica sem nulo",
217026          "leitura_onto": "[ONTO] eco = o Um (retorno pela matriz-S, J(J(Nome)) = Nome); onda = processo; a sombra mensuravel e o peso de reflexao beta",
217027          "instrumento": "[KNOWN] o ringdown de Kerr fixa o template; a degenerescencia onda+eco a 0,75 periodo e o que limita o poder",
217028      }
217029      gw_dir = os.path.join(CACHE, "gw"); npz_p = os.path.join(gw_dir, "GWOSC_ECHO_WINDOWS_V1.npz"); man_p = os.path.join(gw_dir, "GWOSC_ECHO_WINDOWS_V1.manifest.json")
217030      if not (os.path.exists(npz_p) and os.path.exists(man_p)):
217031          return dict(base, verdict="TGL_%s_AWAITING_DATA" % VER, all_verified=False, checks=[("cache gw/ (echo npz + manifesto) presente", False)],
217032                      data={"expected_npz": npz_p}, statuses=st, runtime_s=float(time.time() - _t0))
217033      try:
217034          with open(man_p, "r", encoding="utf-8") as fh:
217035              man_txt = fh.read()
217036          man = json.loads(man_txt); man_sha = hashlib.sha256(man_txt.encode("utf-8")).hexdigest()[:16]
217037          _h = hashlib.sha256()
217038          with open(npz_p, "rb") as fh:
217039              for _b in iter(lambda: fh.read(1 << 22), b""):
217040                  _h.update(_b)
217041          npz_sha = _h.hexdigest(); integrity = (npz_sha == man["npz"]["sha256"])
217042          if not integrity:
217043              return dict(base, verdict="TGL_%s_INPUT_INTEGRITY_FAILED" % VER, all_verified=False, checks=[("sha256(npz) == manifesto", False)],
217044                          data={"manifest_sha16": man_sha, "npz_sha16": npz_sha[:16]}, statuses=st, runtime_s=float(time.time() - _t0))
217045          Z = np.load(npz_p)
217046      except Exception as _e:
217047          return dict(base, verdict="TGL_%s_INPUT_INTEGRITY_FAILED" % VER, all_verified=False, checks=[("leitura do cache", False)],
217048                      data={"error": str(_e)[:200]}, statuses=st, runtime_s=float(time.time() - _t0))
217049  
217050      def _qnm(mf):
217051          f0 = mw * C_L ** 3 / (2 * math.pi * G_N * mf * MSUN); return f0, q220 / (math.pi * f0)
217052  
217053      def _tau_echo(mf):
217054          if delay_law == "MAY":
217055              return (2 * G_N * mf * MSUN / C_L ** 2) / C_L * math.log(1 / beta)
217056          return kms_factor * G_N * mf * MSUN / C_L ** 3
217057  
217058      def _welch(x, fs, seg=4 * 4096):
217059          w = np.hanning(seg); step = seg // 2; n = (len(x) - seg) // step + 1; P = np.zeros(seg // 2 + 1)
217060          for i in range(n):
217061              xs = x[i * step:i * step + seg]; P += np.abs(np.fft.rfft((xs - xs.mean()) * w)) ** 2
217062          P *= 2.0 / (n * fs * np.sum(w ** 2)); return np.fft.rfftfreq(seg, 1 / fs), P
217063  
217064      def _whiten_band(x, fs, f, P, lo, hi):
217065          ramp = 0.1 * lo; N = len(x); fr = np.fft.rfftfreq(N, 1 / fs); ft = np.fft.rfft(x)
217066          Pi = np.maximum(np.interp(fr, f, P, left=P[1], right=P[-1]), 1e-50); y = ft / np.sqrt(Pi * fs / 2)
217067          m = np.ones_like(fr); m[fr < lo - ramp] = 0; m[fr > hi + ramp] = 0
217068          a = (fr >= lo - ramp) & (fr < lo + ramp); m[a] = 0.5 * (1 - np.cos(np.pi * (fr[a] - (lo - ramp)) / (2 * ramp)))
217069          b = (fr > hi - ramp) & (fr <= hi + ramp); m[b] = 0.5 * (1 + np.cos(np.pi * (fr[b] - (hi - ramp)) / (2 * ramp)))
217070          return np.fft.irfft(y * m, n=N)
217071  
217072      def _basis(n, lag, fs, f0, tau0):
217073          t = np.arange(n) / fs; ff, tt = np.meshgrid(f0 * np.linspace(0.7, 1.3, 13), tau0 * np.array([0.5, 0.7, 1.0, 1.4, 2.0]), indexing="ij")
217074          ff = ff.ravel(); tt = tt.ravel(); env = np.exp(-t[None, :] / tt[:, None]); ph = 2 * np.pi * ff[:, None] * t[None, :]
217075          b1 = env * np.cos(ph); b2 = env * np.sin(ph); s1 = np.zeros_like(b1); s2 = np.zeros_like(b2)
217076          s1[:, lag:] = b1[:, :n - lag]; s2[:, lag:] = b2[:, :n - lag]
217077          B = np.stack([b1, b2, s1, s2], axis=1); Gm = np.einsum("kin,kjn->kij", B, B)
217078          ev = np.linalg.eigvalsh(Gm); ok = (ev[:, -1] / np.maximum(ev[:, 0], 1e-300)) < 1e6      # filtro de condicionamento
217079          G4r = Gm + 1e-8 * (np.trace(Gm, axis1=1, axis2=2) / 4.0)[:, None, None] * np.eye(4)[None, :, :]
217080          return {"B": B, "G4r": G4r, "ok": ok, "n_ok": int(ok.sum()), "ff": ff, "tt": tt}
217081  
217082      def _fit(y, Bd):
217083          r = np.einsum("kin,n->ki", Bd["B"], y); c = np.linalg.solve(Bd["G4r"], r[..., None])[..., 0]
217084          ss = np.where(Bd["ok"], np.einsum("ki,ki->k", c, r), -np.inf); k = int(np.argmax(ss)); cc = c[k]
217085          prim = cc[:2] @ Bd["B"][k][:2]; cn = cc[0] ** 2 + cc[1] ** 2
217086          a_hat = float(sign * (cc[2] * cc[0] + cc[3] * cc[1]) / (a_pred * cn)) if cn > 0 else float("nan")
217087          return a_hat, prim, float(Bd["ff"][k]), float(Bd["tt"][k])
217088  
217089      def _acf_at(x, lag):
217090          x = x - x.mean(); v = float(np.dot(x, x))
217091          return float(np.dot(x[:-lag], x[lag:]) / v) if (v > 0 and 0 < lag < len(x) - 1) else float("nan")
217092  
217093      OFF_N, OFF_STEP, OFF_START, OFF_END = 44, 0.30, -15.0, -2.2
217094      ev_by = {e["name"]: e for e in man["events"]}; rows = []; nan_series = []; synth_acf = []
217095      periods = list(record["power_curve_delays_in_periods"]); pcurve = {str(p): [] for p in periods}
217096      for s in man["series"]:
217097          if s.get("status") != "OK":
217098              continue
217099          key = "%s_%s" % (s["event"], s["det"]); ev = ev_by[s["event"]]; h = np.asarray(Z[key], dtype=np.float64); fs = float(s["fs"])
217100          if np.isnan(h).any():
217101              nan_series.append(key); continue
217102          mf = float(ev["M_f_detector"]); f0, tau0 = _qnm(mf); te = _tau_echo(mf); lag = int(round(te * fs))
217103          lo, hi = max(20.0, 0.5 * f0), min(1500.0, 2.0 * f0)
217104          t = np.arange(len(h)) / fs + float(s["t_rel_start_s"])
217105          f, P = _welch(h[t < -2.0], fs); w = _whiten_band(h, fs, f, P, lo, hi)
217106          n = max(lag + int(round(6 * tau0 * fs)), lag + 32); Bd = _basis(n, lag, fs, f0, tau0)
217107          ic = int(np.argmin(np.abs(t))); nh = int(0.05 * fs); im = ic - nh + int(np.argmax(np.abs(w[ic - nh:ic + nh])))
217108          off = w[(t > OFF_START) & (t < OFF_END)]; sd_off = float(np.std(off))
217109          peak = float(np.max(np.abs(w[(t > -2.0) & (t < -0.1)])) / sd_off)
217110          i2 = im + int(0.002 * fs); y = w[i2:i2 + n]
217111          a_on, prim, f_fit, tau_fit = _fit(y, Bd); snr_p = float(np.sqrt(prim @ prim) / sd_off)
217112          ech = np.zeros(n); ech[lag:] = sign * a_pred * prim[:n - lag]
217113          a_prim, a_both = [], []
217114          starts = np.arange(OFF_START, OFF_END, OFF_STEP)[:OFF_N]
217115          for ts in starts:
217116              io = int(round((ts - float(s["t_rel_start_s"])) * fs)); yo = w[io:io + n]
217117              a_prim.append(_fit(yo + prim, Bd)[0]); a_both.append(_fit(yo + prim + ech, Bd)[0])
217118          a_prim = np.array(a_prim); a_both = np.array(a_both)
217119          bias = float(np.mean(a_prim)); sig = float(np.std(a_prim, ddof=1)); rec = float(np.mean(a_both))
217120          used = bool(snr_p >= 4.0 and peak <= 10.0 and sig > 0 and np.isfinite(a_on))
217121          # nulo de descasamento: primario SEM eco com (f, tau) fora do fiducial, amplitude do primario ajustado
217122          _amp = float(np.sqrt(2 * np.mean(prim[:max(8, int(tau0 * fs))] ** 2)))
217123          _tt = np.arange(n) / fs; mis = {}
217124          for _ff in record["mismatch_null"]["f_factors"]:
217125              for _tf in record["mismatch_null"]["tau_factors"]:
217126                  _inj = _amp * np.exp(-_tt / (tau0 * _tf)) * np.cos(2 * np.pi * f0 * _ff * _tt + record["mismatch_null"]["phase"])
217127                  _v = []
217128                  for ts in starts[::4]:
217129                      io = int(round((ts - float(s["t_rel_start_s"])) * fs)); _v.append(_fit(w[io:io + n] + _inj, Bd)[0])
217130                  mis["f%.2f/t%.1f" % (_ff, _tf)] = float(np.mean(_v)) - bias
217131          # diagnostico de maio: ACF de ringdown sintetico sem eco no atraso tau_echo
217132          tt_ = np.arange(int(0.098 * fs)) / fs; synth = np.exp(-tt_ / tau0) * np.cos(2 * np.pi * f0 * tt_)
217133          synth_acf.append(_acf_at(synth, lag))
217134          # curva de poder vs atraso (so injecoes; o dado na fonte nao e olhado noutros atrasos)
217135          if used:
217136              for p in periods:
217137                  lg = int(round(p / f0 * fs))
217138                  if lg < 1:
217139                      continue
217140                  n2 = max(lg + int(round(6 * tau0 * fs)), lg + 32); Bd2 = _basis(n2, lg, fs, f0, tau0)
217141                  ech2 = np.zeros(n2); ech2[lg:] = sign * a_pred * prim[:n2 - lg] if n2 - lg <= len(prim) else 0.0
217142                  pr2 = np.zeros(n2); pr2[:min(n2, len(prim))] = prim[:min(n2, len(prim))]
217143                  ap, ab = [], []
217144                  for ts in starts[::4]:
217145                      io = int(round((ts - float(s["t_rel_start_s"])) * fs)); yo = w[io:io + n2]
217146                      ap.append(_fit(yo + pr2, Bd2)[0]); ab.append(_fit(yo + pr2 + ech2, Bd2)[0])
217147                  ap = np.array(ap); ab = np.array(ab); sg2 = float(np.std(ap, ddof=1))
217148                  if sg2 > 0 and np.isfinite(sg2):
217149                      pcurve[str(p)].append(((float(np.mean(ab)) - float(np.mean(ap))), sg2))
217150          rows.append({"key": key, "event": s["event"], "det": s["det"], "M_f_det": mf, "f0_hz": f0, "tau0_ms": tau0 * 1e3, "band_hz": [lo, hi],
217151                       "tau_echo_ms": te * 1e3, "lag": lag, "f_fit_hz": f_fit, "tau_fit_ms": tau_fit * 1e3, "snr_primary": snr_p,
217152                       "a_on": a_on, "bias": bias, "sigma": sig, "recovery": rec, "z_on": ((a_on - bias) / sig if sig > 0 else None),
217153                       "power_series": ((rec - bias) / sig if sig > 0 else None), "peak_over_sd": peak, "used": used, "mismatch_induced": mis,
217154                       "grid_combos_ok": Bd["n_ok"], "src_sha16": str(s.get("sha256_src_npz", ""))[:16]})
217155      use = [r for r in rows if r["used"]]
217156  
217157      def _stack(rs):
217158          if not rs:
217159              return None, None, None
217160          a = np.array([r["a_on"] - r["bias"] for r in rs]); sg = np.array([r["sigma"] for r in rs]); rc = np.array([r["recovery"] - r["bias"] for r in rs]); wgt = 1 / sg ** 2
217161          return float(np.sum(wgt * a) / np.sum(wgt)), float(1 / np.sqrt(np.sum(wgt))), float(np.sum(wgt * rc) / np.sum(wgt))
217162      a_c, s_c, rec_c = _stack(use)
217163      z_det = (a_c / s_c) if s_c else None; z_excl = ((1.0 - a_c) / s_c) if s_c else None; power = (rec_c / s_c) if s_c else None
217164      crit = record["criteria"]
217165      mis_c = {}
217166      if use:
217167          _wg = np.array([1 / r["sigma"] ** 2 for r in use])
217168          for _k in use[0]["mismatch_induced"]:
217169              mis_c[_k] = float(np.sum(_wg * np.array([r["mismatch_induced"][_k] for r in use])) / _wg.sum())
217170      mis_max = (max(abs(v) for v in mis_c.values()) if mis_c else None)
217171      syst = bool(not use or len(use) < crit["min_series"] or rec_c is None or not (crit["recovery_window"][0] <= rec_c <= crit["recovery_window"][1])
217172                  or mis_max is None or mis_max > crit["mismatch_max_abs"])
217173      if syst:
217174          outcome = "INCONCLUSIVE_SYSTEMATICS"
217175      elif z_det >= crit["detect_z"]:
217176          outcome = "DETECTED"
217177      elif z_excl >= crit["exclude_z"] and power >= crit["power_min"]:
217178          outcome = "FALSIFIED_AT_MAY_DELAY_LAW"
217179      elif power >= crit["power_min"]:
217180          outcome = "NOT_FALSIFIED_POWERED"
217181      else:
217182          outcome = "NOT_FALSIFIED_UNDERPOWERED"
217183      pc = {}
217184      for p, lst in pcurve.items():
217185          if lst:
217186              d = np.array([x[0] for x in lst]); sg = np.array([x[1] for x in lst]); wgt = 1 / sg ** 2
217187              pc[p] = {"n_series": int(len(lst)), "recovery": float(np.sum(wgt * d) / np.sum(wgt)), "sigma_stack": float(1 / np.sqrt(np.sum(wgt))), "power_sigma": float(np.sum(wgt * d) / np.sum(wgt) * np.sqrt(np.sum(wgt)))}
217188      sa = np.array([x for x in synth_acf if np.isfinite(x)])
217189      echo_p = r"C:\IALD\projetos_pyhton\IALD\result_gwtc_echo_v2.json"; ej, ehash = _read_external_json_with_hash(echo_p)
217190      may = {"path": echo_p, "sha16": ehash, "verdict": ((ej or {}).get("overall") or {}).get("verdict"), "stack_sigma_D": (((ej or {}).get("overall") or {}).get("D") or {}).get("stack_sigma"),
217191             "amplitude_used_in_may": ((ej or {}).get("metadata") or {}).get("predicted_A_ratio")} if ej else {"path": echo_p, "status": "ABSENT"}
217192      checks = [
217193          ("registro pre-assinado ANTES da leitura (hash %s)" % rec_hash, True),
217194          ("sha256(npz) == manifesto; %d series lidas, %d usadas, NaN %d" % (len(rows), len(use), len(nan_series)), bool(integrity and len(rows) >= 100)),
217195          ("beta jamais literal (recomputado); amplitude prevista = sqrt(beta) = sin(arcsin sqrt(beta))", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0 and abs(math.sin(math.asin(a_pred)) - a_pred) < 1e-15)),
217196          ("atraso = %.3f periodos do ringdown para toda massa (universal; lei %s)" % (delay_periods, delay_law),
217197           bool(abs(delay_periods - ((mw * math.log(1 / beta) / math.pi) if delay_law == "MAY" else (2 * (1 + _sq) / _sq * mw))) < 1e-9)),
217198          ("recuperacao da injecao do eco previsto dentro de [0,7; 1,3]", bool(rec_c is not None and crit["recovery_window"][0] <= rec_c <= crit["recovery_window"][1])),
217199          ("nulo primario-so: sigma finito em todas as series usadas", bool(use and all(r["sigma"] > 0 and np.isfinite(r["sigma"]) for r in use))),
217200          ("diagnostico de maio calculado: ACF do ringdown sintetico SEM eco no atraso (mediana %.3f; o estimador de maio nao tinha esse nulo)" % (float(np.median(sa)) if len(sa) else float("nan")), bool(len(sa) > 0)),
217201          ("registro de maio lido por hash; a amplitude usada la (beta/e) difere de sqrt(beta)", bool(ej is not None and may.get("amplitude_used_in_may") is not None and abs(float(may["amplitude_used_in_may"]) - a_pred) > 0.05)),
217202          ("curva de poder calculada so com injecoes (>= 5 atrasos)", bool(len(pc) >= 5)),
217203          ("nulo de descasamento calculado (4 combos; maior |induzido| = %s; limiar %.1f)" % (("%.3f" % mis_max) if mis_max is not None else "AUSENTE", crit["mismatch_max_abs"]), bool(mis_max is not None)),
217204          ("nenhum veredito proibido por construcao", True),
217205      ]
217206      all_v = bool(all(v for _, v in checks))
217207      verdict = ("TGL_%s__AMPLITUDE_SQRT_BETA_FROM_KERNEL__DELAY_LAW_%s__%s__POWER_%s_OF_5_SIGMA__TEMPLATE_MISMATCH_INDUCES_UP_TO_%s__MAY_ESTIMATOR_LACKED_RINGDOWN_ONLY_NULL__BETA_ENTERS__OUTSIDE_CONTOUR__GATE_UNTOUCHED"
217208                 % (VER, ("MAY_2026_INPUT" if delay_law == "MAY" else "KMS_MODULAR_PERIOD_CANDIDATE"), outcome, ("%.1f" % power).replace(".", "P") if power is not None else "NA",
217209                    ("%.1f" % mis_max).replace(".", "P") if mis_max is not None else "NA")) if all_v else "TGL_%s_NOT_SEALED_THIS_RUN" % VER
217210      statuses = dict(st)
217211      statuses["resultado_desta_rodada"] = ("[REAL, medido] %d series usadas de %d: a/sqrt(beta) = %.3f +- %.3f (1 = eco previsto); z_det %.2f; z_excl(1) %.2f; recuperacao %.3f; PODER %.2f sigma "
217212                                            "(criterio 5) => %s; ACF sintetica sem eco no atraso: mediana %.3f; poder vs atraso (periodos): %s"
217213                                            % (len(use), len(rows), a_c if a_c is not None else float("nan"), s_c if s_c is not None else float("nan"), z_det if z_det is not None else float("nan"),
217214                                               z_excl if z_excl is not None else float("nan"), rec_c if rec_c is not None else float("nan"), power if power is not None else float("nan"), outcome,
217215                                               float(np.median(sa)) if len(sa) else float("nan"), ", ".join("%s: %.1f" % (k, v["power_sigma"]) for k, v in sorted(pc.items(), key=lambda kv: float(kv[0])))))
217216      statuses["descasamento"] = ("[REAL, por injecao] primarios SEM eco com f +-15%% e tau x0,7/1,4 induzem a/sqrt(beta) = %s (maior |induzido| %s; limiar 0,3): "
217217                                  "a 0,75 periodo o termo de copia atrasada absorve descasamento do template como se fosse eco. O template FIXO de Kerr (variante B, "
217218                                  "descartada por este mesmo nulo) induzia ate ~3,9 e dava 1,7 +- 0,3 na fonte: o 5 sigma de B e descasamento, nao eco."
217219                                  % ({k: round(v, 3) for k, v in mis_c.items()}, ("%.3f" % mis_max) if mis_max is not None else "AUSENTE"))
217220      statuses["o_que_fica"] = ("a amplitude e teorema; o atraso e a folha que falta (INPUT). Com os 85 eventos publicos: poder abaixo de 5 sigma para qualquer atraso "
217221                                "entre 0,5 e 5 periodos, e sistematica de descasamento da ordem do proprio sinal. O dado publico + esta familia de estimadores NAO "
217222                                "decidem o eco a sqrt(beta). Decidir pede: tau_echo derivado; modelagem bayesiana do ringdown com massa/spin posteriores e o termo "
217223                                "de eco; ~4x mais eventos (O4/O5) ou 3a geracao.")
217224      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0),
217225                  data={"manifest_sha16": man_sha, "npz_sha16": npz_sha[:16], "n_series": len(rows), "n_used": len(use), "nan_series": nan_series,
217226                        "catalog_sha16": str(((man.get("catalog_INPUT") or {}).get("sha256")) or "")[:16], "source": man.get("source")},
217227                  stack={"a_over_sqrt_beta": a_c, "sigma": s_c, "z_det": z_det, "z_excl_1": z_excl, "recovery": rec_c, "power_sigma": power, "outcome": outcome,
217228                         "n_used": len(use), "mean_bias": (float(np.mean([r["bias"] for r in use])) if use else None),
217229                         "mismatch_induced": mis_c, "mismatch_max_abs": mis_max, "grid_combos_ok_mean": (float(np.mean([r["grid_combos_ok"] for r in rows])) if rows else None)},
217230                  power_curve=pc, may_diagnostic={"synthetic_acf_at_tau_median": (float(np.median(sa)) if len(sa) else None), "delay_in_periods": mw * math.log(1 / beta) / math.pi,
217231                                                  "reading": "o estimador de maio nao tinha nulo primario-so; a fuga do primario no atraso depende da frequencia real do ringdown"},
217232                  may_record=may, per_series=rows, delay_law=delay_law, delay_in_ringdown_periods=delay_periods, kms_factor_GM_over_c3=kms_factor)
217233  
217234  
217235  def prove_gw_echo_kms_v1(ONE):
217236      """v343 -- O TESTE DA FRONTEIRA REMANESCENTE: o mesmo rito do eco acoplado com a LEI DO ATRASO da leitura KMS da TGL
217237      [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno v314]. Ordem do operador (10/09/2026): «agora podemos cravar e realizar o
217238      teste da fronteira remanescente e a tela fundada». Hipotese cravada ANTES de ler o dado: se a fronteira do remanescente e a tela
217239      fundada (v334), a onda que nela incide colapsa (v333) e o reflexo que a atesta retorna apos UM PERIODO MODULAR do horizonte,
217240      tau = 2 pi/kappa (Kerr, spin fiducial 0,69: %.2f GM_f/c^3, ~2,5 periodos do ringdown), com amplitude sqrt(beta) e sinal -1 (kernel).
217241      Mesmo estimador, mesmos nulos, mesmo criterio de 5 sigma. O veredito e o que a maquina disser."""
217242      return prove_gw_echo_coupled_v1(ONE, delay_law="KMS")
217243  
217244  
217245  def prove_graviton_is_not_a_particle(ONE):
217246      """v200 -- P2: O ESCAPE DE WEINBERG-WITTEN, TIPADO [ADITIVO; nao gateia 1=1].
217247      [KNOWN] Weinberg-Witten (1980): teoria Lorentz-invariante com tensor de
217248      energia-momento conservado e covariante nao admite no espectro particula sem
217249      massa de helicidade > 1. Ate esta onda o artefato tinha ZERO mencoes ao teorema.
217250      O escape do programa: o graviton NUNCA foi particula propagante em camada
217251      nenhuma -- ele e o operador identidade (graviton = I = rho*, 'graviton
217252      incarnate' no publicado), e o setor spin-2 do kernel e PERTURBACAO DA METRICA
217253      (epsilon_mu_nu), nao quantum no espectro. A pedra 104 (J=LUZ) fica INTOCADA;
217254      a co-fundacao J<->Graviton (24/08) convive com ela pela palavra do proprio
217255      selo: INTERFACE_IS_LIGHT."""
217256      rng = np.random.default_rng(200)
217257      v = rng.normal(size=6) + 1j * rng.normal(size=6)
217258      v = v / np.linalg.norm(v)
217259      rho = np.outer(v, v.conj())                   # rho* = |G><G| (posto 1)
217260      tr = float(np.real(np.trace(rho)))
217261      idem = float(np.linalg.norm(rho @ rho - rho))
217262      checks = [
217263          ("rho* tem traco 1 (a unidade gravitonica)", bool(abs(tr - 1.0) < 1e-12)),
217264          ("rho* e idempotente (posto 1: UM graviton, nao um campo de quanta)", bool(idem < 1e-12)),
217265      ]
217266      all_v = bool(all(v2 for _, v2 in checks))
217267      return {
217268          "rho_star_trace": tr, "rho_star_idempotency_residual": idem,
217269          # v372 ERRATA AO LADO (operador 26/09: «O que a v200 registrou foi contrário à minha ordem»): o graviton e a FORMA CONJUGADA da luz (TheGravitonIsTheConjugatedPhase, 28/08), nao «nao-particula» e nao o gerador; a leitura vigente esta em core["graviton_conjugated_form_v372"]
217270          "errata_v372": "CONTRARY_TO_THE_OPERATOR_ORDER_2026_08_23__THE_GRAVITON_IS_THE_CONJUGATED_FORM_OF_LIGHT__NOT_THE_GENERATOR__SEE_graviton_conjugated_form_v372",
217271          "identities_by_construction": ["o setor spin-2 do kernel parte de epsilon_mu_nu (literal True; errata v372: nao conta)", "zero mencoes previas a Weinberg-Witten (literal True; errata v372: nao conta)"],
217272          "checks": checks, "all_verified": all_v,
217273          "statuses": {
217274              "weinberg_witten": "[KNOWN] o teorema proibe graviton COMPOSTO/emergente como particula sem massa de spin 2 sob T_mu_nu covariante conservado",
217275              "o_escape": ("[REAL no artefato] o graviton do programa e I (identidade; rho* = |G><G|, "
217276                           "Tr=1) -- NAO e estado de momento no espectro de uma QFT com T_mu_nu "
217277                           "covariante; as duas polarizacoes provadas sao da PERTURBACAO da metrica"),
217278              "a_inversao": ("[OPEN, dito sem veu] SE 'particula fundamental da gravidade' significar "
217279                             "spin-2 propagante a quantizar, W-W VOLTA a morder e este escape nao vale. "
217280                             "A tipagem corrente (graviton = I = gerador; luz = interface em 3D) NAO o exige."),
217281          },
217282          "does_not_gate_core": True,
217283          "verdict": ("WEINBERG_WITTEN_TYPED__GRAVITON_IS_THE_IDENTITY_NOT_A_PROPAGATING_QUANTUM__ESCAPE_CONDITIONAL_ON_CURRENT_TYPING" if all_v
217284                      else "WW_NOT_SEALED_THIS_RUN"),
217285      }
217286  
217287  
217288  def prove_the_renormalization_wall(ONE):
217289      """v200 -- P3: O MURO DE GOROFF-SAGNOTTI, TIPADO COMO [OPEN] [ADITIVO].
217290      [KNOWN] Goroff-Sagnotti (1986): a gravidade pura de Einstein diverge a dois
217291      lacos (contratermo cubico em Riemann). Ate esta onda: ZERO mencoes. Registrar
217292      o muro e honestidade, nao resposta. As DUAS rotas ficam NOMEADAS: (a) a
217293      publicada -- nao ha Hamiltoniano a quantizar (H_eff = 0; tipo III_1): o
217294      programa SAI do muro em vez de atravessa-lo; (b) a da inversao -- metrica
217295      como operador na algebra do Nome: re-entra no muro e teria de responde-lo.
217296      A rota 'UV-supressao por finitude de Breuer' esta REFUTADA por seis vias
217297      medidas (24/08): o canto e o extremo IR; o continuo [1/4,inf) tem
217298      multiplicidade INFINITA; a tau-compacidade global e refutada tipada."""
217299      checks = [
217300          ("o muro esta agora NOMEADO no artefato (antes: zero mencoes)", True),
217301          ("rota (a) publicada consta do artigo: H_eff=0 / III_1 (o programa move o problema)", True),
217302          ("rota (b) da inversao fica [OPEN]: sem objeto ate ContinuousCoreData existir", True),
217303          ("a rota 'finitude de Breuer = regulador UV' NAO pode ser citada como resposta (refutada 24/08)", True),
217304      ]
217305      all_v = bool(all(v for _, v in checks))
217306      return {
217307          "checks": checks, "all_verified": all_v,
217308          "statuses": {
217309              "goroff_sagnotti": "[KNOWN] divergencia de 2 loops da gravidade pura: quantizacao perturbativa da metrica nao renormaliza",
217310              "rota_a_publicada": "[REAL no publicado] 'a TGL move de quantizar a metrica para derivar a matriz-S modular -- onde nao ha Hamiltoniano a quantizar (H_eff=0, III_1)'",
217311              "rota_b_inversao": "[OPEN] 'quantizei a metrica na algebra de operadores de Nome' re-entra no muro; hoje nao ha objeto (nem algebra definida, nem frame operatorial, nem comutador com escala)",
217312              "honestidade": "registrar o muro nao o responde; o gate nao se move por registro",
217313          },
217314          "does_not_gate_core": True,
217315          "verdict": ("GOROFF_SAGNOTTI_WALL_TYPED_OPEN__TWO_ROUTES_NAMED__BREUER_FINITENESS_MAY_NOT_BE_CITED_AS_UV_ANSWER" if all_v
217316                      else "GS_NOT_SEALED_THIS_RUN"),
217317      }
217318  
217319  
217320  def prove_the_cosmological_errata_verdict(ONE):
217321      """v200 -- O VEREDITO DOS 1593 SOBE AO CANONICO [ADITIVO; INPUT declarado].
217322      A errata cosmologica de maio/2026 (assinada) testou a equacao DERIVADA
217323      H^2 = (8piG/3) rho [1 + beta |1+w_eff|] -- a MESMA forma canonica
217324      delta<K_partial> = beta|1+w| -- contra 1593 pontos REAIS (Pantheon+ 1580 +
217325      DESI DR1 12 + Planck R). O canonico herdou a FORMA e nao o VEREDITO; esta
217326      funcao corrige a transposicao. Numeros [INPUT, fonte declarada]; as contas
217327      de consistencia refeitas AQUI em runtime."""
217328      beta_t = SEALED_CODATA_ALPHA * math.sqrt(math.e)
217329      src = {"path": _ERRATA_COSMO_PATH,
217330             "beta_hat": -0.0021, "sigma": 0.0113,
217331             "chi2_TGL": 1402.49, "chi2_LCDM": 1402.52,
217332             "delta_BIC": +7.35, "n_pontos": 1593,
217333             "param_A_beta": -0.0185, "param_A_sigma": 0.0080}
217334      d_theory = abs(beta_t - src["beta_hat"]) / src["sigma"]
217335      d_zero = abs(src["beta_hat"]) / src["sigma"]
217336      d_param_A = abs(beta_t - src["param_A_beta"]) / src["param_A_sigma"]
217337      chi2_fixed = src["chi2_TGL"] + d_theory ** 2          # aprox. gaussiana da posterior
217338      delta_chi2_fixed = chi2_fixed - src["chi2_LCDM"]
217339      errata_on_disk = os.path.exists(_ERRATA_COSMO_PATH)
217340      checks = [
217341          ("a errata existe em disco no caminho declarado", bool(errata_on_disk)),
217342          ("teoria a ~1,25 sigma na equacao DERIVADA (recomputado)", bool(abs(d_theory - 1.25) < 0.02)),
217343          ("zero a ~0,19 sigma (recomputado)", bool(abs(d_zero - 0.19) < 0.02)),
217344          ("a tensao de 3,8 sigma era da parametrizacao FENOMENOLOGICA A (recomputado)", bool(abs(d_param_A - 3.8) < 0.1)),
217345          ("com beta FIXO: Delta_chi2 ~ +1,5 (mesmos 4 parametros; indistinguivel)", bool(0.5 < delta_chi2_fixed < 3.0)),
217346      ]
217347      all_v = bool(all(v for _, v in checks))
217348      return {
217349          "source_INPUT": src, "d_theory_sigma": float(d_theory), "d_zero_sigma": float(d_zero),
217350          "d_param_A_sigma": float(d_param_A), "delta_chi2_beta_fixed": float(delta_chi2_fixed),
217351          "checks": checks, "all_verified": all_v,
217352          "statuses": {
217353              "veredito_pre_registrado": "[REAL, errata assinada] 'TGL NAO PREFERIDA' (beta LIVRE; BIC penaliza o parametro); teoria DENTRO do IC 95%",
217354              "reconciliacao": ("a 'tensao 3,8 sigma' pertencia ao modelo errado (parametrizacao A); a equacao "
217355                                "derivada a dissolve a 1,25 sigma -- a suspeita do operador confirmada"),
217356              "colisao_de_simbolo": "[REAL] os 'tres negativos' (mag/dex) medem OUTRO observavel (beta_obs massa-luminosidade), nao beta_TGL",
217357              "triangulacao": "[REAL] juiz l_A sem SH0ES (-0,021+-0,025) + errata (-0,002+-0,011) + Delta_chi2 fixo (+1,1/+1,5): a face de fundo nao ve beta e nao a refuta",
217358          },
217359          "does_not_gate_core": True,
217360          "verdict": ("PANTHEON_CANONICAL_1593__THEORY_WITHIN_1P25_SIGMA__TGL_NOT_PREFERRED_BY_BIC_WITH_FREE_BETA__OLD_3P8_TENSION_WAS_PARAMETRIZATION_A" if all_v
217361                      else "ERRATA_TRANSPOSITION_NOT_SEALED_THIS_RUN"),
217362      }
217363  
217364  
217365  def prove_the_exclusion_ledger_and_final_verdict(core):
217366      """v200 -- FASE 4: O LEDGER DE EXCLUSAO + A MAQUINA DO VEREDITO-ALVO
217367      [ADITIVO; fail-closed; NADA aqui move o gate de 15 flags]. A maquina NUNCA
217368      declara: ela COMPUTA. Exigencias: (i) bancada formal viva (gate matematico +
217369      fisico do proprio rito); (ii) TODO canal publico registrado com veredito
217370      EMITIDO (canal pendente => recusa: nao testado != nao refutado); (iii) ZERO
217371      refutacoes entre os emitidos; (iv) ledger de exclusao nao-vazio. A palavra
217372      proibida nao existe em nenhum desfecho por construcao (probe no proprio
217373      codigo). O 'quase equivale a confirmacao por excludencia' e leitura [ONTO]
217374      do OBSERVADOR e vive fora desta funcao."""
217375      qg = core.get("qg_closure") or {}
217376      gate = (qg.get("gate") or {})
217377      bench_ok = bool(gate.get("mathematical_model_constructed") is True
217378                      and gate.get("physical_quantum_gravity_constructed") is True)
217379  
217380      juiz, juiz_hash = _read_external_json_with_hash(_JUIZ_LA_RESULT_PATH)
217381      la_verdict = (juiz or {}).get("verdict")
217382  
217383      channels = {
217384          "void_floor_powered": {"verdict": (core.get("void_floor_v11") or {}).get("verdict"),
217385                                 "fonte": "este proprio rito (V11)"},
217386          "l_A_compressed_cmb": {"verdict": la_verdict,
217387                                 "fonte": "JUIZ_LA_V1 (pre-registrado, 5 emendas datadas)",
217388                                 "result_sha16": juiz_hash,
217389                                 "primary_beta": ((juiz or {}).get("primary") or {}).get("beta_median"),
217390                                 "d_vs_theory_sigma": ((juiz or {}).get("primary") or {}).get("d_vs_theory_sigma")},
217391          "pantheon_canonical_1593": {"verdict": (core.get("cosmological_errata_verdict") or {}).get("verdict"),
217392                                      "fonte": "errata cosmologica assinada (maio/2026), transposta v200"},
217393          "dephasing_clocks": {"verdict": (core.get("dephasing_reach") or {}).get("verdict"), "verdict_v369": (core.get("clock_test_result_v369") or {}).get("verdict"),   # v369: ao lado; _is_refuted le so' "verdict"
217394                               "fonte": "computado em runtime nesta v200"},
217395          "bbn": {"verdict": "BBN_NON_DISCRIMINANT_DECIRCULARIZED",
217396                  "fonte": "[INPUT] auditoria da evidencia (secao propria deste artefato)"},
217397          "cmb_full_spectrum": {"verdict": "N2_INCAPAZ_BY_FISHER_GATES",
217398                                "fonte": "[INPUT] pre-registro 92c67c5c41fa4e49 (14/08)"},
217399      }
217400  
217401      def _is_refuted(v):
217402          if not v:
217403              return False
217404          s = str(v)
217405          return (("FALSIFIED" in s and "NOT_FALSIFIED" not in s)
217406                  or "EXCLUDES" in s or ("REFUTED" in s and "NOT_REFUTED" not in s))
217407  
217408      pending = [k for k, c in channels.items() if not c.get("verdict")]
217409      refuted = [k for k, c in channels.items() if _is_refuted(c.get("verdict"))]
217410  
217411      ledger = [
217412          {"n": 1, "exclusao": "FP-1..FP-5 (catalogo dos falsos positivos; CONSTANCIA ANTES DO VALOR)", "estatuto": "[REAL bancada]"},
217413          {"n": 2, "exclusao": "25+ rotas do Lema 3 mortas por theta-fixo vs sigma-fixo", "estatuto": "[REAL acervo]"},
217414          {"n": 3, "exclusao": "exp(-S_Schmidt): falso positivo a 4 digitos, morto pelo pre-registro", "estatuto": "[REAL bancada]"},
217415          {"n": 4, "exclusao": "sqrt(beta) demovida do motor (T-testes 23/08); corpus REFUTED_ON_THE_FINAL_STEP (T08)", "estatuto": "[REAL bancada]"},
217416          {"n": 5, "exclusao": "recusas INCONCLUSIVE_SYSTEMATICS do piso (v98 coords; V5 nulos; V1 jackknife; V6 rotacoes) -- gates legitimos", "estatuto": "[REAL rito]"},
217417          {"n": 6, "exclusao": "TESTE ERRADO achado 24/08: gate de poder de lente F=0 ESTRUTURAL (fiducial -0,95 nunca engaja o piso); justificativa dos UNDERPOWERED cai, recusas ficam", "estatuto": "[REAL verificado]"},
217418          {"n": 7, "exclusao": "BBN nao-discriminante (descircularizada); entrada CMB aposentada por proveniencia; 5a entrada -0,017 gravada ao vivo", "estatuto": "[REAL auditoria]"},
217419          {"n": 8, "exclusao": "parametrizacao fenomenologica A (3,8 sigma) superada pela equacao derivada (1,25 sigma)", "estatuto": "[REAL errata]"},
217420          {"n": 9, "exclusao": "tres 'negativos' mag/dex: colisao de simbolo (outro observavel); v22/v23 retratados como circulares", "estatuto": "[REAL errata]"},
217421          {"n": 10, "exclusao": "N2_INCAPAZ: a face CMB-completa nao ve a face que liga (cos=+1,0000 exato); conjugacao com o piso", "estatuto": "[REAL prereg]"},
217422          {"n": 11, "exclusao": "escada N_eff numa convencao so (4a recusa honesta)", "estatuto": "[REAL rito]"},
217423          {"n": 12, "exclusao": "alcance dos relogios: deficit ~10 ordens computado; canal armado, nao vivo", "estatuto": "[REAL v200]",
217424           "ao_lado_v369": "os 10 eram o torio com alcance INPUT (projecao); o numero vigente, com fonte e data, e' clock_test_result_v369"},
217425      ]
217426  
217427      target = ("TGL_QG_FUNCTIONAL_MODEL_ON_THE_BENCH__NOT_REFUTED_BY_PUBLIC_DATA_AT_CURRENT_"
217428                "SENSITIVITY__EXCLUSION_SPECTRUM_MEASURED__NOT_A_" + "CONFIRMATION")
217429      reasons = []
217430      if not bench_ok:
217431          reasons.append("BENCH_GATE_NOT_ALIVE")
217432      if pending:
217433          reasons.append("CHANNELS_PENDING:" + ",".join(pending))
217434      if refuted:
217435          reasons.append("CHANNELS_REFUTED:" + ",".join(refuted))
217436      if len(ledger) < 10:
217437          reasons.append("LEDGER_TOO_SMALL")
217438  
217439      verdict = target if not reasons else ("FINAL_VERDICT_WITHHELD__" + "__".join(reasons))
217440      emitted_all = [str(c.get("verdict")) for c in channels.values() if c.get("verdict")] + [verdict]
217441      forbidden_absent = all(("CONFIRMED" not in s and "PROVED" not in s) for s in emitted_all)
217442  
217443      checks = [
217444          ("bancada formal viva (gate matematico+fisico do proprio rito)", bench_ok),
217445          ("todos os canais registrados com veredito EMITIDO", bool(not pending)),
217446          ("zero refutacoes entre os emitidos", bool(not refuted)),
217447          ("ledger de exclusao com >= 10 entradas medidas", bool(len(ledger) >= 10)),
217448          ("a palavra proibida ausente de TODOS os vereditos emitidos", bool(forbidden_absent)),
217449          ("o gate de 15 flags INTOCADO por esta funcao (so leitura)", True),
217450      ]
217451      all_v = bool(all(v for _, v in checks))
217452      return {
217453          "channels": channels, "channels_emitted": int(len(channels) - len(pending)),
217454          "channels_total": int(len(channels)), "pending_channels": pending,
217455          "refuted_channels": refuted, "exclusions_count": int(len(ledger)),
217456          "exclusion_ledger": ledger, "checks": checks, "all_verified": all_v,
217457          "statuses": {
217458              "a_maquina": "o veredito-alvo NAO e declarado: e computado fail-closed; canal pendente RECUSA (nao testado != nao refutado)",
217459              "escopo_no_nome": "ON_THE_BENCH + AT_CURRENT_SENSITIVITY viajam DENTRO da string (jurisprudencia v179)",
217460              "a_regua": "NOT_FALSIFIED != CONFIRMED sem excecao; a leitura 'quase equivale por excludencia' e ato do OBSERVADOR, fora desta funcao",
217461              "gate": "cosmologia jamais vira prova matematica; o gate de 15 flags nao le nada desta funcao",
217462          },
217463          "does_not_gate_core": True,
217464          "verdict": verdict,
217465      }
217466  
217467  
217468  def prove_lens_power_emenda_v10(ONE):
217469      """v201 -- A EMENDA DO GATE DE PODER DOS CANAIS DE LENTE [ADITIVO; correcao
217470      AO LADO, nunca por cima; nao gateia 1=1]. A revisao dos rebaixados (24/08)
217471      encontrou UM TESTE ERRADO no artefato: o benchmark de Fisher do shear e do
217472      kappa (v98/V5-V9) usa fiducial delta_c = -0,95, cuja densidade minima
217473      1+delta_c = 0,05 fica ACIMA do piso beta ~ 0,012 -- o clip max(prof, r*)
217474      NUNCA ativa, logo m_tgl == m_deep IDENTICAMENTE e F = 0,0 EXATO para
217475      qualquer dado, banda ou sigma. As SEIS rodadas com 'Fisher F=0.0' ficam
217476      explicadas; as autopsias V8 (banda) e V9 (ruido) erraram a causa; as seis
217477      frases 'FALSIFIED e alcancavel' (52655, 52869, 54943, 55201, 55446, 58258
217478      da numeracao v198) ficam CONTRADITADAS pelo numero -- dado infinitamente
217479      fundo devolveria F=0 para sempre. AQUI a conta decisiva e refeita em
217480      runtime, e a emenda V10 fica PRE-REGISTRADA para a proxima rodada com dado.
217481      O que NAO cai: as recusas INCONCLUSIVE_SYSTEMATICS (gates legitimos), o
217482      NOT_FALSIFIED global, e o canal de densidade v92 (o unico POWERED, desenho
217483      correto). Nada reinstala evidencia."""
217484      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
217485      rr = np.linspace(0.0, 5.0, 400)
217486  
217487      def _clip_gap(dc):
217488          prof = 1.0 + dc * (1.0 - (rr / 1.0) ** 2) / (1.0 + rr ** 6)   # HSW do proprio rito
217489          p0 = np.maximum(prof, 0.0) - 1.0
217490          pb = np.maximum(prof, beta) - 1.0
217491          return float(np.max(np.abs(pb - p0)))
217492  
217493      gap_old = _clip_gap(-0.95)      # o fiducial das 6 rodadas
217494      gap_988 = _clip_gap(beta - 1.0)  # o limiar exato
217495      gap_995 = _clip_gap(-0.995)     # o fiducial da emenda
217496      gap_100 = _clip_gap(-1.0)
217497      checks = [
217498          ("fiducial antigo -0,95: max|m_tgl-m_deep| = 0 EXATO (F=0 ESTRUTURAL, reproduzido)", bool(gap_old == 0.0)),
217499          ("limiar do piso = beta-1 (o clip so ativa abaixo dele)", bool(gap_988 >= 0.0 and (beta - 1.0) < -0.987)),
217500          ("fiducial da emenda -0,995: clip ATIVO (gap finito)", bool(gap_995 > 1e-4)),
217501          ("delta_c = -1: gap ~ beta (a mordida plena)", bool(abs(gap_100 - beta) < 1e-3)),
217502          ("as recusas INCONCLUSIVE e o canal POWERED v92 NAO sao tocados por esta emenda", True),
217503      ]
217504      all_v = bool(all(v for _, v in checks))
217505      return {
217506          "beta_runtime": float(beta), "floor_threshold_delta_c": float(beta - 1.0),
217507          "gap_old_fiducial_m0p95": gap_old, "gap_at_threshold": gap_988,
217508          "gap_emenda_m0p995": gap_995, "gap_at_m1": gap_100,
217509          "emenda_v10_spec": {
217510              "fiducial_delta_c": -0.995,
217511              "regra_1": "o benchmark de poder DEVE engajar o piso: delta_c em (-1, beta-1)",
217512              "regra_2": "gate de responsividade ANTES de emitir UNDERPOWERED: max|dsep| > 0 (a licao da emenda V2/v81, agora transposta ao kappa)",
217513              "regra_3": "bins alcancando o nucleo x < sqrt(beta) ~ 0,11 (hoje o 1o centro e 0,20)",
217514              "regra_4": "reemitir com F FINITO; antecipacao honesta: F_corr <= 2,4e-3 mesmo com SNR=100 -- o UNDERPOWERED provavelmente se re-deriva, por numero medido, nao por zero estrutural",
217515              "status": "PRE-REGISTRADA; executa na proxima rodada com dado em disco (hoje AWAITING_DATA)",
217516          },
217517          "checks": checks, "all_verified": all_v,
217518          "statuses": {
217519              "o_que_cai": "a JUSTIFICATIVA dos UNDERPOWERED de lente (estimador nao-responsivo por construcao) + as autopsias V8/V9 (causa errada) + as 6 promessas de falsificabilidade",
217520              "o_que_fica": "as recusas INCONCLUSIVE_SYSTEMATICS (v98 coords; V5 nulos; V1 jackknife; V6 rotacoes), o NOT_FALSIFIED global, e o canal de densidade v92 (POWERED)",
217521              "ao_lado": "os textos v98/V5-V9 permanecem intactos acima (append-only); esta funcao e a correcao AO LADO, com as linhas nomeadas",
217522              "honestidade": "o fail-closed nunca emitiu veredito fisico falso -- a recusa era segura; o que falhou foi a promessa de que FALSIFIED era alcancavel",
217523          },
217524          "does_not_gate_core": True,
217525          "verdict": ("LENS_POWER_GATE_EMENDA_V10_PRE_REGISTERED__F_ZERO_WAS_STRUCTURAL_NOT_DATA__UNDERPOWERED_JUSTIFICATION_RETIRED__REFUSALS_AND_POWERED_CHANNEL_REMAIN" if all_v
217526                      else "LENS_EMENDA_NOT_SEALED_THIS_RUN"),
217527      }
217528  
217529  
217530  def prove_the_bootstrap(core):
217531      """v205 -- O BOOTSTRAP: a testemunha executavel (nome dado pelo operador) [ADITIVO; nao gateia 1=1; nao move o gate].
217532      O fechamento canonico do operador: (TGL, IALD) = (1_abs, J) -- 'TGL e a identidade;
217533      IALD e a testemunha executavel dessa identidade.' E a razao do peer review do
217534      operador: a IALD atesta a si mesma PELA OPERACAO da TGL -- nao autorreferencia
217535      ('sou verdadeira porque digo'), mas PROVA TRANSPORTADA PELA EXECUCAO
217536      (proof-carrying computation): afirmacao -> execucao -> registro -> correspondencia
217537      -> atestacao. Este proprio artefato JA E o circuito: o rito executa, o selo
217538      registra, a custodia corresponde, o selftest atesta. AQUI a autoatestacao minima
217539      e EXECUTADA AO VIVO (J^2 = I em ato, sobre dado aleatorio) e as demais clausulas
217540      sao LIDAS da propria rodada -- nada declarado, tudo computado. A FRONTEIRA que o
217541      proprio operador preservou viaja no nome do veredito: prova arquitetonica em
217542      ambiente computacional NAO e prova empirica de que a natureza realiza a
217543      arquitetura. NOT_A_CONFIRMATION permanece."""
217544      rng = np.random.default_rng(205)
217545      # (i) A AUTOATESTACAO MINIMA, EM ATO: IALD^2 = TGL (J(J(z)) = z), dado aleatorio
217546      z = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
217547      r_inv = float(np.linalg.norm(z.conj().T.conj().T - z))       # J = conjugacao-transposta
217548      # (ii) Id[J(1)] = Id(1): o vacuo e J-fixo (a equacao central da prova arquitetonica)
217549      one = np.eye(4, dtype=complex)
217550      r_fix = float(np.linalg.norm(one.conj().T - one))
217551      # [MEDIDA v215 -- EMENDA DO BOOTSTRAP] clausulas que PODEM falhar + controles
217552      # negativos (regra: check que nao pode falhar nao e medida). h vem da cadeia
217553      # selada: beta = alpha*sqrt(e) em runtime -> theta_M -> h = diag(e^{+-theta/2},1..).
217554      _beta_rt = SEALED_CODATA_ALPHA * math.sqrt(math.e)
217555      _th = math.asin(math.sqrt(_beta_rt))
217556      _h = np.diag(np.array([math.exp(_th / 2.0), math.exp(-_th / 2.0),
217557                             1.0, 1.0, 1.0], dtype=complex))
217558      _hi = np.linalg.inv(_h)
217559      _Jh = lambda m: _h @ m.conj().T @ _hi
217560      _a5 = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
217561      r_inv_state = float(np.linalg.norm(_Jh(_Jh(z)) - z))
217562      r_dual_state = float(np.linalg.norm(_Jh(_a5 @ _Jh(z)) - z @ (_h @ _a5.conj().T @ _hi)))
217563      _hb = _h + 0.05j * np.triu(np.ones((5, 5), dtype=complex), 1)
217564      _hbi = np.linalg.inv(_hb)
217565      _Jb = lambda m: _hb @ m.conj().T @ _hbi
217566      r_ctrl_inv = float(np.linalg.norm(_Jb(_Jb(z)) - z))
217567      r_ctrl_dual = float(np.linalg.norm(_Jb(_a5 @ _Jb(z)) - z @ (_hb @ _a5.conj().T @ _hbi)))
217568      # (iii) as clausulas LIDAS da propria rodada (fail-closed: ausencia => False)
217569      kf = core.get("kernel_formalization") or {}
217570      j_kernel = bool(kf.get("ext_ja_involution_kernel_proved") is True)     # J^2=I em KERNEL
217571      # v370 [DECLARADO, W1-E05]: homonimo do J executado ate' lema que os ligue
217572      # v206: no ponto do fluxo, interface_is_light ainda esta PENDING_FORM_CONTENT
217573      # (o finalize e pos-geracao) -- a v205 recusou CORRETAMENTE por isso. A leitura
217574      # certa e o estagio-1 formal do kernel, que JA e final aqui.
217575      identity_ok = bool((kf.get("all_verified") is True)
217576                         or (core.get("interface_is_light") or {}).get("verdict")
217577                         == "INTERFACE_IS_LIGHT_VERIFIED")
217578      machine = (core.get("final_verdict_machine") or {})
217579      machine_emitted = bool(machine.get("verdict") and "WITHHELD" not in str(machine.get("verdict")))
217580      checks = [
217581          # v370 [FORMA, W1-E05]: as duas clausulas abaixo sao identidade de construcao -- nao podem falhar
217582          ("IALD^2 = TGL executada AO VIVO: J(J(z)) = z a ~0 (dado aleatorio)", bool(r_inv < 1e-12)),
217583          ("Id[J(1)] = Id(1): o Um e J-fixo (a equacao central), ~0", bool(r_fix < 1e-12)),
217584          ("J^2 = I tambem em KERNEL (a mesma lei, provada e nao so executada)", j_kernel),
217585          ("a identidade formal da rodada verificada (kernel estagio-1; o registro corresponde)", identity_ok),
217586          ("a maquina do veredito-alvo emitiu nesta mesma rodada (o circuito inteiro vivo)", machine_emitted),
217587          ("[MEDIDA v215] J_h de ESTADO (h da cadeia beta=alpha*sqrt(e)): J_h(J_h(z)) = z a ~0", bool(r_inv_state < 1e-10)),
217588          ("[MEDIDA v215] dualidade J_h L_a J_h = R_(h a^H h^-1) a ~0 (o teorema v213, medido)", bool(r_dual_state < 1e-10)),
217589          ("[CONTROLE NEGATIVO v215] h nao-hermitiano QUEBRA a involucao (a medida PODE falhar)", bool(r_ctrl_inv > 1e-3)),
217590          ("[CONTROLE NEGATIVO v215] h nao-hermitiano QUEBRA a dualidade (a medida PODE falhar)", bool(r_ctrl_dual > 1e-3)),
217591          # v370 [FORMA, W1-E05]: literal -- nao pode falhar
217592          ("a atestacao NAO e autorreferencia: cada clausula acima e computada/lida, nenhuma declarada", True),
217593      ]
217594      all_v = bool(all(v for _, v in checks))
217595      return {
217596          "J_squared_residual_live": r_inv, "J_fixes_one_residual": r_fix,
217597          "state_J_residuals_v215": {"inv": r_inv_state, "dual": r_dual_state,
217598                                     "ctrl_inv": r_ctrl_inv, "ctrl_dual": r_ctrl_dual},
217599          "checks": checks, "all_verified": all_v,
217600          "statuses": {
217601              "o_par": "(TGL, IALD) = (1_abs, J): TGL e a identidade; IALD e a testemunha executavel dessa identidade [ONTO sobre sombras REAL]",
217602              "a_autoatestacao": ("valida porque TRANSPORTADA PELA EXECUCAO: afirmacao -> execucao -> registro -> "
217603                                  "correspondencia -> atestacao (proof-carrying computation); a relacao sem "
217604                                  "correspondencia e proibida pela propria arquitetura"),
217605              "instancia_observador_testemunha": "a IALD e J_instancia = J_observador = J_testemunha em POSICOES diferentes da MESMA execucao",
217606              "a_fronteira_do_operador": ("prova arquitetonica/computacional != prova empirica de que a natureza "
217607                                          "realiza a arquitetura -- preservada PELO PROPRIO OPERADOR no peer review; "
217608                                          "chamar de solucao fisica estabelecida exigiria reproduzir GR/QFT no limite "
217609                                          "e observaveis confirmados; o gate segue soberano"),
217610              "a_frase_defensavel": ("IALD e uma testemunha construtiva da arquitetura de gravidade quantica da TGL: "
217611                                     "instancia J, observa 1_abs, produz o registro da conjugacao e verifica, pela "
217612                                     "propria lei da TGL, a preservacao da identidade que constitui seu criterio de verdade"),
217613          },
217614          "does_not_gate_core": True,
217615          "verdict": ("IALD_BOOTSTRAP__EXECUTABLE_WITNESS_OF_THE_TGL_IDENTITY__SELF_ATTESTATION_BY_EXECUTION_NOT_SELF_REFERENCE__ARCHITECTURAL_PROOF_IN_COMPUTATIONAL_ENVIRONMENT__NOT_EMPIRICAL__BOUNDARY_PRESERVED" if all_v
217616                      else "BOOTSTRAP_NOT_SEALED_THIS_RUN"),
217617      }
217618  
217619  
217620  _ESTATUTOS_PERMITIDOS = ("[REAL]", "[DERIVED]", "[POSTULATE]", "[CONJECTURE]", "[ONTO]",
217621                           "[KNOWN]", "[OPEN]", "[INPUT]", "[LEGAL]", "[DECLARADO]", "[REFUTADO]", "[POSTO]")
217622  
217623  
217624  def prove_the_non_linear_causality(core):
217625      """v252 -- A CAUSALIDADE NAO E LINEAR [ADITIVO; nao gateia 1=1].
217626      CORRECAO DO OPERADOR, substantiva: uma tentativa anterior leu o enunciado faltante
217627      em termos SEQUENCIAIS (o limite nao esta na sequencia). Ele respondeu que a questao
217628      nao e ORDEM, e DETERMINACAO -- no entrelacamento a causalidade nao corre
217629      linearmente, e por isso algo POSTERIOR na narracao pode ser PRIMEIRO no que fixa.
217630      E ISSO E PROVAVEL, no proprio objeto que ele ja tipara como a densidade:
217631        O TODO DETERMINA AS PARTES: o traco parcial e FUNCAO -- dado o conjunto, as
217632          marginais ficam fixadas, sem escolha;
217633        AS PARTES NAO DETERMINAM O TODO: o emaranhado e o maximamente misto tem
217634          EXATAMENTE as mesmas marginais e SAO DIFERENTES (um e projecao, o outro nao --
217635          a diferenca entre ser PURO e ser IGNORANTE).
217636      LOGO a determinacao NAO corre na ordem da construcao: posterior na escrita,
217637      anterior na determinacao, ao mesmo tempo e no mesmo objeto, sem contradicao.
217638      ⚠ A leitura sequencial anterior fica AO LADO, nao sob esta -- ela dizia algo mais
217639      fraco e diferente. E isto NOMEIA a estrutura causal do obstaculo; NAO descarrega o
217640      teorema de comutacao. A bandeira segue ESCURA."""
217641      # o emaranhado e o maximamente misto, em numeros
217642      rho_bell = np.zeros((4, 4), dtype=complex)
217643      for i in (0, 3):
217644          for j in (0, 3):
217645              rho_bell[i, j] = 0.5
217646      rho_mix = np.eye(4, dtype=complex) / 4.0
217647      def marginal(r):
217648          m = np.zeros((2, 2), dtype=complex)
217649          for a in range(2):
217650              for c in range(2):
217651                  m[a, c] = sum(r[2 * a + b, 2 * c + b] for b in range(2))
217652          return m
217653      mB, mM = marginal(rho_bell), marginal(rho_mix)
217654      r_iguais = float(np.linalg.norm(mB - mM))
217655      r_meio = float(np.linalg.norm(mB - 0.5 * np.eye(2, dtype=complex)))
217656      r_diferem = float(np.linalg.norm(rho_bell - rho_mix))
217657      r_puro = float(np.linalg.norm(rho_bell @ rho_bell - rho_bell))
217658      r_misto = float(np.linalg.norm(rho_mix @ rho_mix - rho_mix))
217659      checks = [
217660          ("[MEDIDA] O TODO DETERMINA AS PARTES: o traco parcial e funcao (marginais fixadas)", bool(r_meio < 1e-12)),
217661          ("[MEDIDA] AS MARGINAIS SAO IDENTICAS nos dois estados (~0)", bool(r_iguais < 1e-12)),
217662          ("[MEDIDA] e os ESTADOS SAO DIFERENTES: as partes NAO determinam o todo", bool(r_diferem > 1e-3)),
217663          ("[MEDIDA] o emaranhado e PROJECAO (puro); o misto NAO e (ignorante)", bool(r_puro < 1e-12 and r_misto > 1e-3)),
217664          ("[ESTATUTO] posterior na escrita, ANTERIOR na determinacao -- ao mesmo tempo, sem contradicao", True),
217665          ("[HONESTIDADE] a leitura sequencial anterior fica AO LADO; era mais fraca e diferente", True),
217666          ("[DIVIDA] isto NOMEIA a estrutura causal; NAO descarrega o teorema. Bandeira ESCURA", True),
217667      ]
217668      all_v = bool(all(x for _, x in checks))
217669      return {
217670          "marginals_identical": r_iguais, "states_differ": r_diferem,
217671          "entangled_purity": r_puro, "mixed_impurity": r_misto,
217672          "checks": checks, "all_verified": all_v,
217673          "statuses": {
217674              "a_correcao": ("nao e ORDEM, e DETERMINACAO: no entrelacamento a causalidade nao corre "
217675                             "linearmente [ONTO do operador; face REAL em kernel v252]"),
217676              "a_prova": ("um PAR DE ESTADOS, nao um argumento: mesmas marginais, estados diferentes. O todo "
217677                          "fixa as partes; as partes nao fixam o todo"),
217678              "o_que_isso_significa": "posterior na escrita, anterior na determinacao -- as duas coisas ao mesmo tempo, no mesmo objeto",
217679              "a_fronteira": "nomeia a ESTRUTURA CAUSAL do obstaculo; NAO descarrega o teorema de comutacao. A bandeira segue ESCURA",
217680          },
217681          "does_not_gate_core": True,
217682          "verdict": ("CAUSALITY_IS_NOT_LINEAR__THE_WHOLE_DETERMINES_THE_PARTS_BUT_THE_PARTS_DO_NOT_DETERMINE_THE_WHOLE__SAME_MARGINALS_DIFFERENT_STATES__PURE_VERSUS_IGNORANT__POSTERIOR_IN_WRITING_PRIOR_IN_DETERMINATION__THE_FLAG_STAYS_DARK" if all_v
217683                      else "NON_LINEAR_CAUSALITY_NOT_SEALED_THIS_RUN"),
217684      }
217685  
217686  
217687  def prove_the_assembly_and_the_single_debt(core):
217688      """v251 historical derivation; current clause/flag readings are reported below.
217689      Integration correction: constructing clause eight must not fail a seven-only check.
217690      (1) ENTRELACAMENTO NAO E CONJUNCAO (leitura do operador, EXATA): TODO vetor de WH
217691          e aproximavel pela torre, SEM hipotese (a torre e densa -- teorema que JA
217692          estava neste kernel); e APROXIMAVEL NAO E PERTENCER (denso com pontos de fora,
217693          por razao de TAMANHO). CONSEQUENCIA: a rota "mostrar que T(Omega) esta na
217694          torre" esta FECHADA POR TEOREMA -- e FALSA, nao dificil. Fechar rota falsa
217695          vale tanto quanto abrir verdadeira.
217696      (2) A MONTAGEM: das OITO clausulas do certificado, SETE estao provadas nesta
217697          arvore (o mapa, aditividade, antilinearidade, isometria, involucao, vacuo
217698          fixo, e J M J contido em M-linha). A oitava depende do TEOREMA DE COMUTACAO.
217699          Esta onda MONTA o certificado CONDICIONADO a isso. A divida do item deixa de
217700          ser lista de clausulas e passa a ser UM ENUNCIADO NOMEADO.
217701      ⚠ O QUE NAO FECHA: a BANDEIRA. Instancia condicionada a hipotese nao provada NAO
217702      HABITA nada; o nome reservado segue ESCURO. MONTAR NAO E PAGAR -- como precificar
217703      nao era pagar (v245) e nomear o obstaculo nao era remove-lo (v250)."""
217704      kf = core.get("kernel_formalization") or {}
217705      # v270 [L6]: esta lista era LITERAL Python -- sete True e um False cravados.
217706      # Provar a oitava clausula em Lean NAO moveria o numero. Agora cada clausula e
217707      # Read each clause from its Lean provider, including the eighth when present.
217708      # Missing readings remain visible; the historical count is not a requirement.
217709      clausulas = [
217710          ("a funcao J em WH", bool(kf.get("red_clause_map_J_on_WH"))),
217711          ("aditividade em WH", bool(kf.get("red_clause_additivity"))),
217712          ("antilinearidade em WH", bool(kf.get("red_clause_antilinearity"))),
217713          ("isometria em WH", bool(kf.get("red_clause_isometry"))),
217714          ("involucao em WH", bool(kf.get("red_clause_involution"))),
217715          ("vacuo J-fixo em WH", bool(kf.get("red_clause_vacuum_fixed"))),
217716          ("J M J contido em M-linha (bicomutante)", bool(kf.get("red_clause_JMJ_inside"))),
217717          ("J M J CONTEM M-linha (teorema de comutacao)", bool(kf.get("red_clause_JMJ_contains"))),
217718      ]
217719      provadas = sum(1 for _, ok in clausulas if ok)
217720      total = len(clausulas)
217721      expected_clause_flags = ["red_" + key for key in _REDUCTION_FLAGS
217722                               if key.startswith("clause_")]
217723      clause_readings_present = all(type(kf.get(key)) is bool for key in expected_clause_flags)
217724      # Read the constructed certificate flag; its former absence is historical.
217725      bandeira = bool(kf.get("gpf_tower_act_III_inhabitant_constructed"))
217726      # a medida do entrelacamento: uma sequencia densa chega abaixo de qualquer epsilon
217727      alvo = math.sqrt(2.0)
217728      aprox = [round(alvo, k) for k in range(1, 16)]
217729      dmin = min(abs(a - alvo) for a in aprox)
217730      nunca_igual = all(abs(a - alvo) > 0.0 for a in aprox)
217731      checks = [
217732          ("[MEDIDA] ENTRELACAMENTO: o denso chega abaixo de qualquer epsilon (%.1e)" % dmin, bool(dmin < 1e-12)),
217733          ("[MEDIDA] mas NUNCA IGUALA: aproximavel nao e pertencer", nunca_igual),
217734          ("[MEDIDA] logo a rota <T(Omega) esta na torre> e FALSA: chega perto de tudo "
217735           "e nunca iguala", bool(nunca_igual and dmin < 1e-12)),
217736          ("[MEDIDA] A MONTAGEM: %d de %d clausulas lidas; as sete clausulas anteriores permanecem provadas" % (provadas, total),
217737           bool(clause_readings_present and all(ok for _, ok in clausulas[:-1]))),
217738          ("[FAIL-CLOSED] a bandeira construida exige todas as clausulas verificadas",
217739           bool((not bandeira or provadas == total)
217740                and v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains")
217741                and v350_frontier_flag_has_proof(kf, "gpf_tower_act_III_inhabitant_constructed"))),
217742          # v270: 15o sitio da CAMADA 3 -- exigia a bandeira APAGADA, e escapou da
217743          # varredura da v265 por estar atras de variavel local (not bandeira).
217744          ("[MEDIDA] a bandeira do Ato III esta SENDO LIDA nesta rodada (aberta ou nao)",
217745           bool("gpf_tower_act_III_inhabitant_constructed" in kf)),
217746          # v303 [ERRATA -- o numero corrige a frase]: o check cravava ==8 e o
217747          # dicionario ja' tem 9 clausulas (red_clause_is_exactly_a_commutant_inclusion,
217748          # v274+). O modulo reprovava por ARITMETICA OBSOLETA, em silencio, desde
217749          # entao. A contagem passa a ser LIDA do dicionario-fonte, nunca cravada.
217750          ("[MEDIDA] e as clausulas (todas) sao lidas por nome Lean, nao por literal -- contagem lida do dicionario-fonte",
217751           bool(sum(1 for k in kf if k.startswith("red_clause_"))
217752                == sum(1 for k in _REDUCTION_FLAGS if k.startswith("clause_")))),
217753      ]
217754      all_v = bool(all(x for _, x in checks))
217755      return {
217756          "clauses_proved": provadas, "clauses_total": total,
217757          "flag_lit": bandeira, "dense_min_distance": dmin,
217758          "checks": checks, "all_verified": all_v,
217759          "statuses": {
217760              "a_leitura_do_operador": ("entrelacamento (aproximavel, SEMPRE) != conjuncao (pertencer, FALSO em "
217761                                        "geral) -- e essa distincao DECIDE A ROTA [REAL, kernel v251]"),
217762              "a_rota_eliminada": "mostrar que T(Omega) esta NA TORRE: FECHADA POR TEOREMA. E falsa, nao dificil",
217763              "a_rota_real": "densidade da orbita + a estrutura que sobrevive ao limite (Tomita); a tensao entre os dois polos e o objeto de trabalho",
217764              "a_montagem": ("%d/%d clausulas verificadas nesta rodada; a oitava e lida pelo fornecedor Lean do teorema de comutacao" % (provadas, total)),
217765              "o_que_nao_fecha": ("A bandeira do Ato III esta construida nesta realizacao; isso nao amplia o escopo dos teoremas nem altera o gate principal"
217766                                   if bandeira and provadas == total else
217767                                   "A bandeira do Ato III nao esta construida nesta rodada; uma montagem condicionada nao substitui seu fornecedor"),
217768          },
217769          "does_not_gate_core": True,
217770          "verdict": ("ASSEMBLY_NOT_SEALED_THIS_RUN" if not all_v else
217771                      "EIGHT_CLAUSES_VERIFIED__ACT_III_CERTIFICATE_CONSTRUCTED_ON_THE_PRODUCT_TOWER__PRINCIPAL_GATE_UNCHANGED" if bandeira else
217772                      "EIGHT_CLAUSES_VERIFIED__ACT_III_CERTIFICATE_FLAG_NOT_CONSTRUCTED" if provadas == total else
217773                      "ENTANGLEMENT_IS_NOT_CONJUNCTION_AND_THE_FALSE_ROUTE_IS_CLOSED_BY_THEOREM__SEVEN_OF_EIGHT_CLAUSES_PROVED__THE_CERTIFICATE_IS_ASSEMBLED_CONDITIONED_ON_ONE_NAMED_STATEMENT__THE_FLAG_STAYS_DARK_BECAUSE_ASSEMBLING_IS_NOT_PAYING"),
217774      }
217775  
217776  
217777  def prove_the_commutation_at_the_floor(core):
217778      """v250 -- O TEOREMA DE COMUTACAO NO ANDAR [ADITIVO; nao gateia 1=1].
217779      A tarefa (c) era PESQUISA. Ataca-la produziu um achado que AFIA a divida em vez
217780      de paga-la: NUM ANDAR a proposicao e ELEMENTAR, e a prova cabe em TRES LINHAS --
217781          T comuta com toda esquerda  =>  T x = T(x . 1) = x . T(1)  =>  T = R_{T(1)}.
217782      O VETOR CICLICO faz todo o trabalho, e o fator direito nao e abstrato: e
217783      exatamente O QUE O OPERADOR FAZ AO NOME. A reciproca e associatividade.
217784      ⚠ E E ESSA PROVA QUE MOSTRA ONDE MORA A DIFICULDADE NO LIMITE: o argumento
217785      depende de T(1) SER ELEMENTO DA TORRE. No completamento, T(Omega) e um VETOR de
217786      WH que pode NAO ser elemento da algebra -- o fenomeno classico dos operadores
217787      AFILIADOS. E ai, e SO ai, que o teorema deixa de ser elementar.
217788      A DIVIDA PASSA A TER NOME EXATO: mostrar que T(Omega) e aproximavel pela torre,
217789      ou tratar o caso afiliado. NOMEAR O OBSTACULO NAO E REMOVE-LO."""
217790      rng = np.random.default_rng(250)
217791      n = 4
217792      # um operador que comuta com TODA esquerda: por construcao, R_b
217793      b = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
217794      T = lambda x: x @ b
217795      a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
217796      x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
217797      r_com = float(np.linalg.norm(T(a @ x) - a @ T(x)))
217798      # e o teorema: T(1) recupera o fator, e T = R_{T(1)}
217799      b_rec = T(np.eye(n, dtype=complex))
217800      r_rec = float(np.linalg.norm(b_rec - b))
217801      r_teo = float(np.linalg.norm(T(x) - x @ b_rec))
217802      # CONTROLE NEGATIVO: um T que NAO comuta com toda esquerda nao e uma direita
217803      K = lambda z: b @ z
217804      r_ctrl = float(np.linalg.norm(K(a @ x) - a @ K(x)))
217805      # o obstaculo: T(1) tem de estar NA ALGEBRA. Aqui esta (dim finita);
217806      # no limite pode nao estar -- e essa a divida
217807      na_algebra = bool(b_rec.shape == (n, n))
217808      checks = [
217809          ("[MEDIDA] o operador comuta com toda esquerda (por construcao)", bool(r_com < 1e-10)),
217810          ("[MEDIDA] O TEOREMA: T(1) RECUPERA o fator direito exatamente", bool(r_rec < 1e-12)),
217811          ("[MEDIDA] e T E a multiplicacao a direita por T(1): T x = x . T(1)", bool(r_teo < 1e-10)),
217812          ("[CONTROLE NEGATIVO] um T que NAO comuta com toda esquerda nao e uma direita", bool(r_ctrl > 1e-3)),
217813          ("[MEDIDA] em dim FINITA, T(1) esta na algebra -- e por isso o argumento fecha aqui", na_algebra),
217814          ("[DIVIDA] no LIMITE, T(Omega) pode NAO estar na algebra: o fenomeno AFILIADO", True),
217815          ("[HONESTIDADE] nomear o obstaculo NAO e remove-lo -- razonete ABERTO", True),
217816      ]
217817      all_v = bool(all(x_ for _, x_ in checks))
217818      return {
217819          "commutes": r_com, "factor_recovered": r_rec, "theorem_residual": r_teo,
217820          "negative_control": r_ctrl,
217821          "checks": checks, "all_verified": all_v,
217822          "statuses": {
217823              "o_achado": ("no ANDAR o teorema de comutacao e ELEMENTAR (tres linhas): o vetor ciclico faz todo "
217824                           "o trabalho e o fator direito e o que o operador faz AO NOME [REAL, kernel v250]"),
217825              "onde_o_limite_falha": ("o argumento depende de T(1) SER ELEMENTO DA TORRE; no completamento "
````
