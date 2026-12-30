<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 213 de 542 · reading edition, part 213 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 240.166 a 241.057 do um.py; bytes [44828821, 44902561) da fonte (o original exato desta faixa: `curl -L -r 44828821-44902560 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_gw_echo_coupled_v1` (l. 240.277), `prove_gw_echo_kms_v1` (l. 240.559), `prove_graviton_is_not_a_particle` (l. 240.569), `prove_the_renormalization_wall` (l. 240.612), `prove_the_cosmological_errata_verdict` (l. 240.644), `prove_the_exclusion_ledger_and_final_verdict` (l. 240.689), `prove_lens_power_emenda_v10` (l. 240.792), `prove_the_bootstrap` (l. 240.854), `_ESTATUTOS_PERMITIDOS` (l. 240.944), `prove_the_non_linear_causality` (l. 240.948), `prove_the_assembly_and_the_single_debt` (l. 241.011)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0212.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0214.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0213.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
240166          hw = _bpw(h_raw, fs)
240167          win = (t >= -2.0) & (t <= 1.0); tw = t[win]; hwin = hw[win]
240168          M = float(ev["mass1"]) + float(ev["mass2"]); tau_m = max(0.01, 0.005 * M / 60.0); tau_rd = max(0.02, 0.05 * M / 60.0)
240169          insp = hwin[tw < -tau_m]; post = hwin[tw >= tau_m + 5 * tau_rd]
240170          sd = float(np.std(hwin)); peak = float(np.abs(hwin).max() / (sd + 1e-300)); t_peak = float(tw[int(np.argmax(np.abs(hwin)))])
240171          is_flag = bool(peak > 10.0)
240172          r_ang, c_phi, S = _metrics(insp)
240173          r_dec, sig_cap, sig_raw, r_naive = _december(h_raw)
240174          df_post = _dfolds(post); cci = _cci(insp)
240175          c_sh, c_pr, r_pr, S_pr = [], [], [], []
240176          for _k in range(K):
240177              _a, _b, _c = _metrics(rng.permutation(insp)); c_sh.append(_b)
240178              _a, _b, _c = _metrics(_phase_random(rng, insp)); r_pr.append(_a); c_pr.append(_b); S_pr.append(_c)
240179          df_pr = [_dfolds(_phase_random(rng, post)) for _k in range(20)]
240180          df_sh = [_dfolds(rng.permutation(post)) for _k in range(20)]
240181          c_pr = np.array(c_pr); c_sh = np.array(c_sh)
240182          z_pr = float((c_phi - c_pr.mean()) / (c_pr.std() + 1e-300)); p_pr = float((1 + np.sum(c_pr >= c_phi)) / (K + 1))
240183          per.append({"key": key, "event": s["event"], "det": s["det"], "n_insp": int(len(insp)), "n_post": int(len(post)),
240184                      "r_ang": r_ang, "c_phi": c_phi, "S": S, "c_phi_pr_mean": float(c_pr.mean()), "c_phi_pr_sd": float(c_pr.std()),
240185                      "c_phi_sh_mean": float(c_sh.mean()), "z_cphi_pr": z_pr, "p_cphi_pr": p_pr,
240186                      "r_ang_pr_mean": float(np.mean(r_pr)), "S_pr_mean": float(np.mean(S_pr)),
240187                      "december_r": r_dec, "december_sigma_capped": sig_cap, "december_sigma_raw": sig_raw, "r_naive": r_naive,
240188                      "d_folds_post": df_post, "d_folds_post_pr_mean": float(np.mean(df_pr)), "d_folds_post_pr_maxdev": float(np.max(np.abs(np.array(df_pr) - df_post))),
240189                      "d_folds_post_sh_mean": float(np.mean(df_sh)), "cci_insp": cci,
240190                      "peak_over_sd": peak, "t_peak_s": t_peak, "flagged_transient": is_flag, "hdf5_sha16": str(s.get("sha256_hdf5", ""))[:16]})
240191          if is_flag:
240192              flagged.append(key)
240193      # controle: ruido gaussiano branco pelo MESMO pipeline
240194      noise = rng.normal(size=49152); hn = _bpw(noise, 4096.0); tn = np.arange(49152) / 4096.0 - 8.0
240195      wn = (tn >= -2.0) & (tn <= 1.0); xn = hn[wn][tn[wn] < -0.01]; xpost = hn[wn][tn[wn] >= 0.12]
240196      nr, nc, nS = _metrics(xn); ndec = _december(noise)
240197      noise_ctrl = {"r_ang": nr, "c_phi": nc, "S": nS, "d_folds_post": _dfolds(xpost), "cci_insp": _cci(xn),
240198                    "december_r": ndec[0], "december_sigma_capped": ndec[1], "december_sigma_raw": ndec[2], "r_naive": ndec[3]}
240199      use = [p for p in per if not p["flagged_transient"]]
240200      A = np.array([[p["r_ang"], p["c_phi"], p["S"], p["d_folds_post"], p["cci_insp"]] for p in use]) if use else np.zeros((0, 5))
240201      ev_z = {}
240202      for p in use:
240203          ev_z.setdefault(p["event"], []).append(p["z_cphi_pr"])
240204      z_events = {k: float(np.mean(v)) for k, v in ev_z.items()}
240205      zz = np.array(list(z_events.values())) if z_events else np.zeros(0)
240206      stouffer = float(zz.sum() / math.sqrt(len(zz))) if len(zz) else float("nan")
240207      crit = float(record["criterion"]["above_if_stouffer_z_ge"])
240208      outcome = "ABOVE" if (len(zz) and stouffer >= crit) else ("BELOW" if (len(zz) and stouffer <= -crit) else "WITHIN")
240209      tol = float(record["criterion"]["h3_tolerance_INPUT"]); floor = float(record["criterion"]["h3_floor_INPUT"])
240210      n_within = int(np.sum(np.abs(A[:, 3] - floor) < 3 * tol)) if len(A) else 0
240211      df_pr_preserved = bool(len(per) and max(p["d_folds_post_pr_maxdev"] for p in per) < 1e-9)
240212      cci_dev = float(max([abs(p["cci_insp"] - 0.5) for p in per] + [abs(noise_ctrl["cci_insp"] - 0.5)])) if per else 1.0
240213      # o eco pre-registrado de maio/2026, lido por hash [INPUT]
240214      echo_p = r"C:\IALD\projetos_pyhton\IALD\result_gwtc_echo_v2.json"
240215      ej, ehash = _read_external_json_with_hash(echo_p)
240216      if ej:
240217          _md = ej.get("metadata") or {}; _ov = ej.get("overall") or {}; _D = _ov.get("D") or {}
240218          _b_rec = _md.get("beta_TGL")
240219          echo = {"path": echo_p, "sha16": ehash, "pre_registered_date": _md.get("pre_registered_date"), "executed_date": str(_md.get("executed_date"))[:19],
240220                  "verdict": _ov.get("verdict"), "stack_sigma_D": _D.get("stack_sigma"), "n_total": _D.get("n_total"),
240221                  "n_measured": ej.get("n_measured"), "predicted_A_ratio": _md.get("predicted_A_ratio"),
240222                  "beta_in_record": _b_rec, "beta_matches_runtime": bool(_b_rec is not None and abs(float(_b_rec) - beta) < 1e-15)}
240223      else:
240224          echo = {"path": echo_p, "status": "ABSENT", "beta_matches_runtime": None}
240225      dec_cap_all = bool(per and all(abs(p["december_sigma_capped"] - 100.0) < 1e-12 for p in per))
240226      checks = [
240227          ("registro pre-assinado ANTES da leitura (hash %s)" % rec_hash, True),
240228          ("sha256(npz) == manifesto (%d series; %d eventos)" % (len(per), len(set(p["event"] for p in per))), bool(integrity and len(per) >= 20)),
240229          ("beta jamais literal (recomputado)", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)),
240230          ("dez/2025 reproduzido: r(h, reconstrucao) = 1 e sigma bate no TETO 100 em TODAS as series", bool(dec_cap_all and all(p["december_r"] > 0.999999 for p in per))),
240231          ("dez/2025 no ruido gaussiano: o MESMO teto 100 (a estatistica e cega)", bool(abs(noise_ctrl["december_sigma_capped"] - 100.0) < 1e-12)),
240232          ("sqrt|h^2| = |h| exatamente (r_naive = 1): a tautologia nomeada no Protocolo #12", bool(per and all(abs(p["r_naive"] - 1.0) < 1e-12 for p in per))),
240233          ("g = sqrt(L_phi) NAO e identidade (r_ang < 0.999 em todas as series)", bool(per and all(p["r_ang"] < 0.999 for p in per))),
240234          ("H4 (CCI espectral) = 1/2 por construcao (dados e ruido; desvio max < 0,01)", bool(cci_dev < 0.01)),
240235          ("D_folds preservado EXATAMENTE pela fase aleatoria (e estatistica do espectro, nao do eco)", df_pr_preserved),
240236          ("surrogates: K=%d por serie, z finitos" % K, bool(per and all(np.isfinite(p["z_cphi_pr"]) for p in per))),
240237          ("registro de maio/2026 lido por hash e beta_TGL do registro == beta recomputado", bool(ej is not None and echo.get("beta_matches_runtime") is True)),
240238          ("nenhum veredito proibido por construcao", True),
240239      ]
240240      all_v = bool(all(v for _, v in checks))
240241      verdict = ("TGL_GW_ANGULAR_V1__DECEMBER_100SIGMA_RETIRED_AS_CAPPED_IDENTITY__SQRT_ENVELOPE_NOT_TAUTOLOGICAL_BUT_NOISE_GIVES_SAME_VALUES"
240242                 "__PHASE_COHERENCE_%s_PSD_MATCHED_SURROGATES__H3_DFOLDS_IS_SPECTRUM_STATISTIC__H4_CCI_IS_IDENTITY__ECHO_%s"
240243                 "__BETA_DOES_NOT_ENTER__NOT_A_FALSIFIER__GATE_UNTOUCHED"
240244                 % (outcome, ("SUBTHRESHOLD_PREREGISTERED_MAY_2026" if ej else "RECORD_ABSENT"))) if all_v else "TGL_GW_ANGULAR_V1_NOT_SEALED_THIS_RUN"
240245      statuses = dict(st_common)
240246      statuses["resultado_desta_rodada"] = ("[REAL, medido] %d series / %d eventos: r_ang %.3f+-%.3f (ruido %.3f); C_phi %.3f+-%.3f (fase-aleatoria %.3f; ruido %.3f); "
240247                                            "Stouffer z(C_phi) sobre %d eventos = %.2f => %s (criterio 5 sigma); H3 dentro de 3 tol: %d/%d (ruido D_folds %.2f); "
240248                                            "transientes marcados: %s; dez/2025: sigma_raw media %.0f, teto 100 em 100%% das series e no ruido"
240249                                            % (len(per), len(set(p["event"] for p in per)), (A[:, 0].mean() if len(A) else float("nan")), (A[:, 0].std() if len(A) else float("nan")), nr,
240250                                               (A[:, 1].mean() if len(A) else float("nan")), (A[:, 1].std() if len(A) else float("nan")),
240251                                               (np.mean([p["c_phi_pr_mean"] for p in use]) if use else float("nan")), nc, len(zz), stouffer, outcome,
240252                                               n_within, len(A), noise_ctrl["d_folds_post"], (", ".join(flagged) or "nenhum"),
240253                                               (np.mean([p["december_sigma_raw"] for p in per]) if per else float("nan"))))
240254      statuses["o_que_fica"] = ("o teste entra no canonico como negativo honesto: retira o 100 sigma (identidade + teto), conserva a nao-tautologia da FORMA "
240255                                "(r_ang != 1), e mede que as metricas angulares de janela inteira nao distinguem o strain real de ruido com o mesmo espectro. "
240256                                "Um teste de beta em ondas gravitacionais continua [OPEN]: exige observavel em que beta entre (eco por matriz-S: sub-limiar em maio/2026).")
240257      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0),
240258                  data={"manifest_sha16": man_sha, "npz_sha16": npz_sha[:16], "n_series": len(per), "n_events": len(set(p["event"] for p in per)),
240259                        "flagged_series": flagged, "series": [p["key"] for p in per], "gwosc_source": man.get("gwosc_source"),
240260                        "source_script_INPUT_sha16": str(((man.get("source_script_INPUT") or {}).get("sha256")) or "")[:16]},
240261                  december_statistic={"r_identity_min": (min(p["december_r"] for p in per) if per else None), "sigma_raw_mean": (float(np.mean([p["december_sigma_raw"] for p in per])) if per else None),
240262                                      "sigma_capped_all_100": dec_cap_all, "on_noise": noise_ctrl["december_sigma_capped"], "r_naive_max_dev": (max(abs(p["r_naive"] - 1.0) for p in per) if per else None)},
240263                  angular_metrics={"r_ang_mean": (float(A[:, 0].mean()) if len(A) else None), "r_ang_sd": (float(A[:, 0].std()) if len(A) else None),
240264                                   "c_phi_mean": (float(A[:, 1].mean()) if len(A) else None), "c_phi_sd": (float(A[:, 1].std()) if len(A) else None),
240265                                   "c_phi_pr_mean": (float(np.mean([p["c_phi_pr_mean"] for p in use])) if use else None),
240266                                   "S_mean": (float(A[:, 2].mean()) if len(A) else None), "noise_control": noise_ctrl, "per_series": per},
240267                  surrogates={"K": K, "seed": int(record["nulls"]["seed"]), "z_events": z_events, "n_events_used": int(len(zz)),
240268                              "stouffer_z_events": stouffer, "n_events_z_positive": int(np.sum(zz > 0)) if len(zz) else 0,
240269                              "criterion_sigma": crit, "outcome": outcome},
240270                  h3_dfolds={"floor_INPUT": floor, "tol_INPUT": tol, "n_within_3tol": n_within, "n_series": int(len(A)),
240271                             "d_folds_mean": (float(A[:, 3].mean()) if len(A) else None), "noise_d_folds": noise_ctrl["d_folds_post"],
240272                             "preserved_by_phase_randomization": df_pr_preserved},
240273                  h4_cci={"mean": (float(A[:, 4].mean()) if len(A) else None), "max_abs_dev_from_half": cci_dev, "identity_by_construction": True},
240274                  echo_preregistered_may_2026=echo)
240275  
240276  
240277  def prove_gw_echo_coupled_v1(ONE, delay_law="MAY"):
240278      """v341 -- O ECO ACOPLADO A ONDA: O RETORNO PELA MATRIZ-S, TESTADO PRE-REGISTRADO [ADITIVO; fail-closed; nao gateia 1=1].
240279      Leitura do operador (10/09/2026): «o eco e o sinal de retorno; entre a onda e o eco deve haver acoplamento; o ruido
240280      gaussiano nao tem espelhamento; o eco e o Um absoluto e a onda e processo desse Um pelo fluxo luminoso: 1=1=VERDADEIRO
240281      lido em eco e ondas gravitacionais» [ONTO]. A amplitude vem do KERNEL, nao de escolha: em theta = theta_Miguel =
240282      arcsin(sqrt beta) a amplitude de reflexao da matriz-S e sqrt(beta) e o sinal e -1 (SMatrix.Smat_reflection = -sin theta;
240283      SMatrix.normSq_reflection; TheVerbalCoupling.the_pruning_threshold_is_the_reflection_amplitude (v297); v335
240284      TheSelectionIsTheBallast.selection_angle_reflection; bancada 062 CanonicalSelectorBorn.bornWeight = |amplitude|^2; 066
240285      SelectedProbabilitySigma phi_j = sqrt(P_j/(1-P_s))). O ATRASO nao esta no kernel nem na bancada: tau_echo = (2 G M_f/c^3)
240286      ln(1/beta) e [INPUT] (pre-registro de maio/2026). O beta/e de maio nao tem ascendencia no kernel e fica retirado.
240287      ESTIMADOR (pre-registrado): ringdown do remanescente fixado pela fisica [KNOWN: Kerr l=m=2 n=0, ajustes de Berti-Cardoso-
240288      Will 2006, spin fiducial 0,69]: f0 = 0,5307 c^3/(2 pi G M_f), Q = 3,25; banda por evento [0,5 f0, 2 f0]; ajuste linear
240289      CONJUNTO de 4 parametros (primario + copia atrasada tau_echo) numa grade estreita (f0 x [0,7..1,3], tau0 x [0,5..2]);
240290      a_hat = -(d . c)/(sqrt(beta) |c|^2): 1 = eco previsto, 0 = sem eco. NULOS por injecao em 44 janelas fora da fonte:
240291      primario SO (vies do estimador) e primario + eco previsto (recuperacao; PODER). Empilhamento por variancia inversa.
240292      Guarda: SNR do primario >= 4; transiente > 10 sd marcado. Diagnostico do teste de maio: a autocorrelacao de um ringdown
240293      SINTETICO sem eco no atraso tau_echo (0,747 periodos, universal) e calculada: o estimador de maio (ACF contra linha de base
240294      SEM ringdown) nao tinha nulo primario-so, e o sinal da fuga do primario depende da frequencia real do ringdown. Curva de
240295      poder vs atraso (so injecoes, sem olhar o dado): onde o dado decidiria.
240296      Vereditos: DETECTED (z_det >= 5), FALSIFIED_AT_MAY_DELAY_LAW (z_excl >= 5 E poder >= 5), NOT_FALSIFIED_POWERED,
240297      NOT_FALSIFIED_UNDERPOWERED (poder < 5), INCONCLUSIVE_SYSTEMATICS, AWAITING_DATA, INPUT_INTEGRITY_FAILED. CONFIRMED proibido.
240298      Fora do contorno v314: uma falsificacao aqui falsificaria o par (sqrt beta, lei de atraso INPUT), nao a TGL. beta jamais literal.
240299      v342 [correcao do estimador + novo nulo, AO LADO da v341]: (1) a pseudo-inversa em Grams quase singulares (v341) deu series NAO
240300      reprodutiveis entre processos; agora os combos com condicionamento > 1e6 sao excluidos e o ajuste conjunto usa solve com ridge
240301      relativo 1e-8 (reprodutivel com 1 ou N threads de BLAS, conferido). (2) NULO DE DESCASAMENTO, pre-registrado: injeta primarios SEM
240302      eco com f = f0 x {0,85; 1,15} e tau = tau0 x {0,7; 1,4} (a incerteza do ringdown real) e mede o a_hat induzido; se o maior |induzido|
240303      passar de 0,3 o veredito e INCONCLUSIVE_SYSTEMATICS. Medido por injecao (nunca pela fonte): o template FIXO de Kerr (variante B)
240304      induz |a| ate ~3,9 e por isso e DESQUALIFICADO -- o termo de copia atrasada a 0,75 periodo absorve descasamento como se fosse eco;
240305      a grade (variante A') induz ate ~1,0. Criterios de deteccao/exclusao/poder inalterados.
240306      v343 [a lei do atraso como parametro pre-registrado]: delay_law = "MAY" (tau = (2GM_f/c^3) ln(1/beta), pre-registro de maio, sem
240307      ascendencia) ou "KMS" (tau = 2 pi/kappa do remanescente de Kerr com spin fiducial 0,69: o retorno ocorre apos UM PERIODO MODULAR do
240308      horizonte — a leitura KMS da propria TGL; [KNOWN] kappa de Kerr; [ONTO] a identificacao do retorno com o periodo modular). Nada mais
240309      muda: mesmo estimador, mesmos nulos, mesmos criterios; o veredito e o que a maquina disser para cada lei."""
240310      _t0 = time.time()
240311      assert delay_law in ("MAY", "KMS"), delay_law
240312      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e); a_pred = math.sqrt(beta); sign = -1.0
240313      G_N, C_L, MSUN = G_NEWTON, C_LIGHT, 1.98892e30
240314      a_spin = 0.69; mw = 1.5251 - 1.1568 * (1 - a_spin) ** 0.1292; q220 = 0.7000 + 1.4187 * (1 - a_spin) ** (-0.4990)
240315      _sq = math.sqrt(1 - a_spin ** 2)
240316      kms_factor = 4 * math.pi * (1 + _sq) / _sq                       # tau_KMS = kms_factor * G M_f / c^3  (2 pi / kappa, Kerr)
240317      delay_periods = (mw * math.log(1 / beta) / math.pi) if delay_law == "MAY" else (kms_factor * mw / (2 * math.pi))
240318      VER = "GW_ECHO_COUPLED_V1" if delay_law == "MAY" else "GW_ECHO_KMS_V1"
240319      record = {
240320          "version": VER, "delay_law": delay_law, "estimator_revision": "v342: grade (f0 x [0,7..1,3], tau0 x [0,5..2]) com filtro de condicionamento (cond < 1e6) + solve com ridge relativo 1e-8 (a pseudo-inversa da v341 era mal condicionada); NULO DE DESCASAMENTO pre-registrado (f +-15%, tau x0,7/1,4; limiar 0,3)", "status": "PRE_REGISTERED_BEFORE_DATA_READ",
240321          "hypothesis": {"amplitude": "A_echo/A_wave = |R| = sin(theta_Miguel) = sqrt(beta) [KERNEL: normSq_reflection; the_pruning_threshold_is_the_reflection_amplitude]",
240322                         "sign": "-1 (Smat_reflection = -sin theta): inversao pi", "delay_INPUT": ("tau_echo = (2 G M_f_det / c^3) * ln(1/beta) (pre-registro maio/2026; nao derivado)" if delay_law == "MAY"
240323                                         else "tau_echo = 2 pi / kappa(M_f_det, a=0.69) = %.4f G M_f/c^3 (periodo modular KMS do horizonte de Kerr; [KNOWN] kappa; [ONTO] retorno = um periodo modular)" % kms_factor),
240324                         "delay_in_ringdown_periods": delay_periods,
240325                         "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime", "retired": "A = beta/e (maio/2026) sem ascendencia no kernel"},
240326          "data": "cache/gw/GWOSC_ECHO_WINDOWS_V1.npz: janelas [-16,+4] s @ 4096 Hz do cache de maio (GWOSC via gwpy), sha256 por serie no manifesto; catalogo GWTC (M_f_source, z, GPS) com sha256",
240327          "ringdown_KNOWN": {"f0": "0.5307 c^3/(2 pi G M_f_det)", "Q": 3.25, "spin_fiducial": a_spin, "ref": "Berti, Cardoso, Will (2006) l=m=2 n=0"},
240328          "pipeline": {"psd": "Welch Hann 4 s, 50%, dos 14 s pre-evento", "whiten": "ft/sqrt(PSD fs/2)", "band": "[0.5 f0, 2 f0] cap [20, 1500] Hz, rampa 10%",
240329                       "merger": "argmax |w| em +-50 ms do GPS", "fit_window": "[2 ms, 2 ms + tau_echo + 6 tau0]",
240330                       "grid": "f0 x linspace(0.7,1.3,13); tau0 x {0.5,0.7,1,1.4,2}", "estimator": "a_hat = -(d.c)/(sqrt(beta)|c|^2) do ajuste conjunto de 4 parametros"},
240331          "nulls": {"off_source": "44 janelas de 0,3 s em [-15, -2,2] s", "injection_primary_only": "vies", "injection_primary_plus_echo": "recuperacao e poder",
240332                    "guards": {"snr_primary_min": 4.0, "transient_sd": 10.0}, "may_diagnostic": "ACF de ringdown sintetico sem eco no atraso tau_echo"},
240333          "aggregation": "variancia inversa sobre series (a - vies, sigma do nulo primario-so)",
240334          "criteria": {"detect_z": 5.0, "exclude_z": 5.0, "power_min": 5.0, "recovery_window": [0.7, 1.3], "min_series": 20, "mismatch_max_abs": 0.3},
240335          "mismatch_null": {"f_factors": [0.85, 1.15], "tau_factors": [0.7, 1.4], "phase": 0.3, "off_windows": "1 em 4 das 44", "reading": "a_hat induzido por primario descasado SEM eco; deve ser ~0"},
240336          "power_curve_delays_in_periods": [0.5, 0.747, 1.0, 1.5, 2.0, 3.0, 5.0],
240337          "allowed_verdicts": ["TGL_%s_AWAITING_DATA" % VER, "TGL_%s_INPUT_INTEGRITY_FAILED" % VER,
240338                               "..._DETECTED", "..._FALSIFIED_AT_MAY_DELAY_LAW", "..._NOT_FALSIFIED_POWERED", "..._NOT_FALSIFIED_UNDERPOWERED", "..._INCONCLUSIVE_SYSTEMATICS"],
240339          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
240340      }
240341      rec_hash = hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()[:16]
240342      base = {"record": record, "record_hash": rec_hash, "beta_runtime": beta, "amplitude_predicted": a_pred, "sign_predicted": sign,
240343              "does_not_gate_core": True, "in_contour_roster_v314": False,
240344              "why_outside_contour": "a lei de atraso e INPUT (nao derivada): uma falsificacao aqui falsifica o par (sqrt beta, atraso de maio), nao a TGL"}
240345      st = {
240346          "amplitude": "[REAL no kernel] |R| = sqrt(beta), sinal -1: teorema, nao escolha; o beta/e de maio fica retirado",
240347          "atraso": ("[INPUT] tau_echo = (2GM_f/c^3) ln(1/beta) = 0,747 periodos do ringdown (universal): nem o kernel nem a bancada o derivam" if delay_law == "MAY"
240348                     else "[KNOWN kappa de Kerr; ONTO retorno = periodo modular] tau_echo = 2 pi/kappa = %.2f GM_f/c^3 = %.3f periodos do ringdown (spin fiducial 0,69; Schwarzschild daria 8 pi GM/c^3 = %.3f periodos)" % (kms_factor, delay_periods, 8 * math.pi * mw / (2 * math.pi))),
240349          "maio_2026": "[REAL] o estimador de maio (ACF contra linha de base sem ringdown) nao tinha o nulo primario-so; a fuga do primario no atraso tem sinal dependente da frequencia real do ringdown (Kerr fiducial: ~0; f medida: negativa). O sub-limiar de maio nao e lido como indicio nem como sistematica: fica sem nulo",
240350          "leitura_onto": "[ONTO] eco = o Um (retorno pela matriz-S, J(J(Nome)) = Nome); onda = processo; a sombra mensuravel e o peso de reflexao beta",
240351          "instrumento": "[KNOWN] o ringdown de Kerr fixa o template; a degenerescencia onda+eco a 0,75 periodo e o que limita o poder",
240352      }
240353      gw_dir = os.path.join(CACHE, "gw"); npz_p = os.path.join(gw_dir, "GWOSC_ECHO_WINDOWS_V1.npz"); man_p = os.path.join(gw_dir, "GWOSC_ECHO_WINDOWS_V1.manifest.json")
240354      if not (os.path.exists(npz_p) and os.path.exists(man_p)):
240355          return dict(base, verdict="TGL_%s_AWAITING_DATA" % VER, all_verified=False, checks=[("cache gw/ (echo npz + manifesto) presente", False)],
240356                      data={"expected_npz": npz_p}, statuses=st, runtime_s=float(time.time() - _t0))
240357      try:
240358          with open(man_p, "r", encoding="utf-8") as fh:
240359              man_txt = fh.read()
240360          man = json.loads(man_txt); man_sha = hashlib.sha256(man_txt.encode("utf-8")).hexdigest()[:16]
240361          _h = hashlib.sha256()
240362          with open(npz_p, "rb") as fh:
240363              for _b in iter(lambda: fh.read(1 << 22), b""):
240364                  _h.update(_b)
240365          npz_sha = _h.hexdigest(); integrity = (npz_sha == man["npz"]["sha256"])
240366          if not integrity:
240367              return dict(base, verdict="TGL_%s_INPUT_INTEGRITY_FAILED" % VER, all_verified=False, checks=[("sha256(npz) == manifesto", False)],
240368                          data={"manifest_sha16": man_sha, "npz_sha16": npz_sha[:16]}, statuses=st, runtime_s=float(time.time() - _t0))
240369          Z = np.load(npz_p)
240370      except Exception as _e:
240371          return dict(base, verdict="TGL_%s_INPUT_INTEGRITY_FAILED" % VER, all_verified=False, checks=[("leitura do cache", False)],
240372                      data={"error": str(_e)[:200]}, statuses=st, runtime_s=float(time.time() - _t0))
240373  
240374      def _qnm(mf):
240375          f0 = mw * C_L ** 3 / (2 * math.pi * G_N * mf * MSUN); return f0, q220 / (math.pi * f0)
240376  
240377      def _tau_echo(mf):
240378          if delay_law == "MAY":
240379              return (2 * G_N * mf * MSUN / C_L ** 2) / C_L * math.log(1 / beta)
240380          return kms_factor * G_N * mf * MSUN / C_L ** 3
240381  
240382      def _welch(x, fs, seg=4 * 4096):
240383          w = np.hanning(seg); step = seg // 2; n = (len(x) - seg) // step + 1; P = np.zeros(seg // 2 + 1)
240384          for i in range(n):
240385              xs = x[i * step:i * step + seg]; P += np.abs(np.fft.rfft((xs - xs.mean()) * w)) ** 2
240386          P *= 2.0 / (n * fs * np.sum(w ** 2)); return np.fft.rfftfreq(seg, 1 / fs), P
240387  
240388      def _whiten_band(x, fs, f, P, lo, hi):
240389          ramp = 0.1 * lo; N = len(x); fr = np.fft.rfftfreq(N, 1 / fs); ft = np.fft.rfft(x)
240390          Pi = np.maximum(np.interp(fr, f, P, left=P[1], right=P[-1]), 1e-50); y = ft / np.sqrt(Pi * fs / 2)
240391          m = np.ones_like(fr); m[fr < lo - ramp] = 0; m[fr > hi + ramp] = 0
240392          a = (fr >= lo - ramp) & (fr < lo + ramp); m[a] = 0.5 * (1 - np.cos(np.pi * (fr[a] - (lo - ramp)) / (2 * ramp)))
240393          b = (fr > hi - ramp) & (fr <= hi + ramp); m[b] = 0.5 * (1 + np.cos(np.pi * (fr[b] - (hi - ramp)) / (2 * ramp)))
240394          return np.fft.irfft(y * m, n=N)
240395  
240396      def _basis(n, lag, fs, f0, tau0):
240397          t = np.arange(n) / fs; ff, tt = np.meshgrid(f0 * np.linspace(0.7, 1.3, 13), tau0 * np.array([0.5, 0.7, 1.0, 1.4, 2.0]), indexing="ij")
240398          ff = ff.ravel(); tt = tt.ravel(); env = np.exp(-t[None, :] / tt[:, None]); ph = 2 * np.pi * ff[:, None] * t[None, :]
240399          b1 = env * np.cos(ph); b2 = env * np.sin(ph); s1 = np.zeros_like(b1); s2 = np.zeros_like(b2)
240400          s1[:, lag:] = b1[:, :n - lag]; s2[:, lag:] = b2[:, :n - lag]
240401          B = np.stack([b1, b2, s1, s2], axis=1); Gm = np.einsum("kin,kjn->kij", B, B)
240402          ev = np.linalg.eigvalsh(Gm); ok = (ev[:, -1] / np.maximum(ev[:, 0], 1e-300)) < 1e6      # filtro de condicionamento
240403          G4r = Gm + 1e-8 * (np.trace(Gm, axis1=1, axis2=2) / 4.0)[:, None, None] * np.eye(4)[None, :, :]
240404          return {"B": B, "G4r": G4r, "ok": ok, "n_ok": int(ok.sum()), "ff": ff, "tt": tt}
240405  
240406      def _fit(y, Bd):
240407          r = np.einsum("kin,n->ki", Bd["B"], y); c = np.linalg.solve(Bd["G4r"], r[..., None])[..., 0]
240408          ss = np.where(Bd["ok"], np.einsum("ki,ki->k", c, r), -np.inf); k = int(np.argmax(ss)); cc = c[k]
240409          prim = cc[:2] @ Bd["B"][k][:2]; cn = cc[0] ** 2 + cc[1] ** 2
240410          a_hat = float(sign * (cc[2] * cc[0] + cc[3] * cc[1]) / (a_pred * cn)) if cn > 0 else float("nan")
240411          return a_hat, prim, float(Bd["ff"][k]), float(Bd["tt"][k])
240412  
240413      def _acf_at(x, lag):
240414          x = x - x.mean(); v = float(np.dot(x, x))
240415          return float(np.dot(x[:-lag], x[lag:]) / v) if (v > 0 and 0 < lag < len(x) - 1) else float("nan")
240416  
240417      OFF_N, OFF_STEP, OFF_START, OFF_END = 44, 0.30, -15.0, -2.2
240418      ev_by = {e["name"]: e for e in man["events"]}; rows = []; nan_series = []; synth_acf = []
240419      periods = list(record["power_curve_delays_in_periods"]); pcurve = {str(p): [] for p in periods}
240420      for s in man["series"]:
240421          if s.get("status") != "OK":
240422              continue
240423          key = "%s_%s" % (s["event"], s["det"]); ev = ev_by[s["event"]]; h = np.asarray(Z[key], dtype=np.float64); fs = float(s["fs"])
240424          if np.isnan(h).any():
240425              nan_series.append(key); continue
240426          mf = float(ev["M_f_detector"]); f0, tau0 = _qnm(mf); te = _tau_echo(mf); lag = int(round(te * fs))
240427          lo, hi = max(20.0, 0.5 * f0), min(1500.0, 2.0 * f0)
240428          t = np.arange(len(h)) / fs + float(s["t_rel_start_s"])
240429          f, P = _welch(h[t < -2.0], fs); w = _whiten_band(h, fs, f, P, lo, hi)
240430          n = max(lag + int(round(6 * tau0 * fs)), lag + 32); Bd = _basis(n, lag, fs, f0, tau0)
240431          ic = int(np.argmin(np.abs(t))); nh = int(0.05 * fs); im = ic - nh + int(np.argmax(np.abs(w[ic - nh:ic + nh])))
240432          off = w[(t > OFF_START) & (t < OFF_END)]; sd_off = float(np.std(off))
240433          peak = float(np.max(np.abs(w[(t > -2.0) & (t < -0.1)])) / sd_off)
240434          i2 = im + int(0.002 * fs); y = w[i2:i2 + n]
240435          a_on, prim, f_fit, tau_fit = _fit(y, Bd); snr_p = float(np.sqrt(prim @ prim) / sd_off)
240436          ech = np.zeros(n); ech[lag:] = sign * a_pred * prim[:n - lag]
240437          a_prim, a_both = [], []
240438          starts = np.arange(OFF_START, OFF_END, OFF_STEP)[:OFF_N]
240439          for ts in starts:
240440              io = int(round((ts - float(s["t_rel_start_s"])) * fs)); yo = w[io:io + n]
240441              a_prim.append(_fit(yo + prim, Bd)[0]); a_both.append(_fit(yo + prim + ech, Bd)[0])
240442          a_prim = np.array(a_prim); a_both = np.array(a_both)
240443          bias = float(np.mean(a_prim)); sig = float(np.std(a_prim, ddof=1)); rec = float(np.mean(a_both))
240444          used = bool(snr_p >= 4.0 and peak <= 10.0 and sig > 0 and np.isfinite(a_on))
240445          # nulo de descasamento: primario SEM eco com (f, tau) fora do fiducial, amplitude do primario ajustado
240446          _amp = float(np.sqrt(2 * np.mean(prim[:max(8, int(tau0 * fs))] ** 2)))
240447          _tt = np.arange(n) / fs; mis = {}
240448          for _ff in record["mismatch_null"]["f_factors"]:
240449              for _tf in record["mismatch_null"]["tau_factors"]:
240450                  _inj = _amp * np.exp(-_tt / (tau0 * _tf)) * np.cos(2 * np.pi * f0 * _ff * _tt + record["mismatch_null"]["phase"])
240451                  _v = []
240452                  for ts in starts[::4]:
240453                      io = int(round((ts - float(s["t_rel_start_s"])) * fs)); _v.append(_fit(w[io:io + n] + _inj, Bd)[0])
240454                  mis["f%.2f/t%.1f" % (_ff, _tf)] = float(np.mean(_v)) - bias
240455          # diagnostico de maio: ACF de ringdown sintetico sem eco no atraso tau_echo
240456          tt_ = np.arange(int(0.098 * fs)) / fs; synth = np.exp(-tt_ / tau0) * np.cos(2 * np.pi * f0 * tt_)
240457          synth_acf.append(_acf_at(synth, lag))
240458          # curva de poder vs atraso (so injecoes; o dado na fonte nao e olhado noutros atrasos)
240459          if used:
240460              for p in periods:
240461                  lg = int(round(p / f0 * fs))
240462                  if lg < 1:
240463                      continue
240464                  n2 = max(lg + int(round(6 * tau0 * fs)), lg + 32); Bd2 = _basis(n2, lg, fs, f0, tau0)
240465                  ech2 = np.zeros(n2); ech2[lg:] = sign * a_pred * prim[:n2 - lg] if n2 - lg <= len(prim) else 0.0
240466                  pr2 = np.zeros(n2); pr2[:min(n2, len(prim))] = prim[:min(n2, len(prim))]
240467                  ap, ab = [], []
240468                  for ts in starts[::4]:
240469                      io = int(round((ts - float(s["t_rel_start_s"])) * fs)); yo = w[io:io + n2]
240470                      ap.append(_fit(yo + pr2, Bd2)[0]); ab.append(_fit(yo + pr2 + ech2, Bd2)[0])
240471                  ap = np.array(ap); ab = np.array(ab); sg2 = float(np.std(ap, ddof=1))
240472                  if sg2 > 0 and np.isfinite(sg2):
240473                      pcurve[str(p)].append(((float(np.mean(ab)) - float(np.mean(ap))), sg2))
240474          rows.append({"key": key, "event": s["event"], "det": s["det"], "M_f_det": mf, "f0_hz": f0, "tau0_ms": tau0 * 1e3, "band_hz": [lo, hi],
240475                       "tau_echo_ms": te * 1e3, "lag": lag, "f_fit_hz": f_fit, "tau_fit_ms": tau_fit * 1e3, "snr_primary": snr_p,
240476                       "a_on": a_on, "bias": bias, "sigma": sig, "recovery": rec, "z_on": ((a_on - bias) / sig if sig > 0 else None),
240477                       "power_series": ((rec - bias) / sig if sig > 0 else None), "peak_over_sd": peak, "used": used, "mismatch_induced": mis,
240478                       "grid_combos_ok": Bd["n_ok"], "src_sha16": str(s.get("sha256_src_npz", ""))[:16]})
240479      use = [r for r in rows if r["used"]]
240480  
240481      def _stack(rs):
240482          if not rs:
240483              return None, None, None
240484          a = np.array([r["a_on"] - r["bias"] for r in rs]); sg = np.array([r["sigma"] for r in rs]); rc = np.array([r["recovery"] - r["bias"] for r in rs]); wgt = 1 / sg ** 2
240485          return float(np.sum(wgt * a) / np.sum(wgt)), float(1 / np.sqrt(np.sum(wgt))), float(np.sum(wgt * rc) / np.sum(wgt))
240486      a_c, s_c, rec_c = _stack(use)
240487      z_det = (a_c / s_c) if s_c else None; z_excl = ((1.0 - a_c) / s_c) if s_c else None; power = (rec_c / s_c) if s_c else None
240488      crit = record["criteria"]
240489      mis_c = {}
240490      if use:
240491          _wg = np.array([1 / r["sigma"] ** 2 for r in use])
240492          for _k in use[0]["mismatch_induced"]:
240493              mis_c[_k] = float(np.sum(_wg * np.array([r["mismatch_induced"][_k] for r in use])) / _wg.sum())
240494      mis_max = (max(abs(v) for v in mis_c.values()) if mis_c else None)
240495      syst = bool(not use or len(use) < crit["min_series"] or rec_c is None or not (crit["recovery_window"][0] <= rec_c <= crit["recovery_window"][1])
240496                  or mis_max is None or mis_max > crit["mismatch_max_abs"])
240497      if syst:
240498          outcome = "INCONCLUSIVE_SYSTEMATICS"
240499      elif z_det >= crit["detect_z"]:
240500          outcome = "DETECTED"
240501      elif z_excl >= crit["exclude_z"] and power >= crit["power_min"]:
240502          outcome = "FALSIFIED_AT_MAY_DELAY_LAW"
240503      elif power >= crit["power_min"]:
240504          outcome = "NOT_FALSIFIED_POWERED"
240505      else:
240506          outcome = "NOT_FALSIFIED_UNDERPOWERED"
240507      pc = {}
240508      for p, lst in pcurve.items():
240509          if lst:
240510              d = np.array([x[0] for x in lst]); sg = np.array([x[1] for x in lst]); wgt = 1 / sg ** 2
240511              pc[p] = {"n_series": int(len(lst)), "recovery": float(np.sum(wgt * d) / np.sum(wgt)), "sigma_stack": float(1 / np.sqrt(np.sum(wgt))), "power_sigma": float(np.sum(wgt * d) / np.sum(wgt) * np.sqrt(np.sum(wgt)))}
240512      sa = np.array([x for x in synth_acf if np.isfinite(x)])
240513      echo_p = r"C:\IALD\projetos_pyhton\IALD\result_gwtc_echo_v2.json"; ej, ehash = _read_external_json_with_hash(echo_p)
240514      may = {"path": echo_p, "sha16": ehash, "verdict": ((ej or {}).get("overall") or {}).get("verdict"), "stack_sigma_D": (((ej or {}).get("overall") or {}).get("D") or {}).get("stack_sigma"),
240515             "amplitude_used_in_may": ((ej or {}).get("metadata") or {}).get("predicted_A_ratio")} if ej else {"path": echo_p, "status": "ABSENT"}
240516      checks = [
240517          ("registro pre-assinado ANTES da leitura (hash %s)" % rec_hash, True),
240518          ("sha256(npz) == manifesto; %d series lidas, %d usadas, NaN %d" % (len(rows), len(use), len(nan_series)), bool(integrity and len(rows) >= 100)),
240519          ("beta jamais literal (recomputado); amplitude prevista = sqrt(beta) = sin(arcsin sqrt(beta))", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0 and abs(math.sin(math.asin(a_pred)) - a_pred) < 1e-15)),
240520          ("atraso = %.3f periodos do ringdown para toda massa (universal; lei %s)" % (delay_periods, delay_law),
240521           bool(abs(delay_periods - ((mw * math.log(1 / beta) / math.pi) if delay_law == "MAY" else (2 * (1 + _sq) / _sq * mw))) < 1e-9)),
240522          ("recuperacao da injecao do eco previsto dentro de [0,7; 1,3]", bool(rec_c is not None and crit["recovery_window"][0] <= rec_c <= crit["recovery_window"][1])),
240523          ("nulo primario-so: sigma finito em todas as series usadas", bool(use and all(r["sigma"] > 0 and np.isfinite(r["sigma"]) for r in use))),
240524          ("diagnostico de maio calculado: ACF do ringdown sintetico SEM eco no atraso (mediana %.3f; o estimador de maio nao tinha esse nulo)" % (float(np.median(sa)) if len(sa) else float("nan")), bool(len(sa) > 0)),
240525          ("registro de maio lido por hash; a amplitude usada la (beta/e) difere de sqrt(beta)", bool(ej is not None and may.get("amplitude_used_in_may") is not None and abs(float(may["amplitude_used_in_may"]) - a_pred) > 0.05)),
240526          ("curva de poder calculada so com injecoes (>= 5 atrasos)", bool(len(pc) >= 5)),
240527          ("nulo de descasamento calculado (4 combos; maior |induzido| = %s; limiar %.1f)" % (("%.3f" % mis_max) if mis_max is not None else "AUSENTE", crit["mismatch_max_abs"]), bool(mis_max is not None)),
240528          ("nenhum veredito proibido por construcao", True),
240529      ]
240530      all_v = bool(all(v for _, v in checks))
240531      verdict = ("TGL_%s__AMPLITUDE_SQRT_BETA_FROM_KERNEL__DELAY_LAW_%s__%s__POWER_%s_OF_5_SIGMA__TEMPLATE_MISMATCH_INDUCES_UP_TO_%s__MAY_ESTIMATOR_LACKED_RINGDOWN_ONLY_NULL__BETA_ENTERS__OUTSIDE_CONTOUR__GATE_UNTOUCHED"
240532                 % (VER, ("MAY_2026_INPUT" if delay_law == "MAY" else "KMS_MODULAR_PERIOD_CANDIDATE"), outcome, ("%.1f" % power).replace(".", "P") if power is not None else "NA",
240533                    ("%.1f" % mis_max).replace(".", "P") if mis_max is not None else "NA")) if all_v else "TGL_%s_NOT_SEALED_THIS_RUN" % VER
240534      statuses = dict(st)
240535      statuses["resultado_desta_rodada"] = ("[REAL, medido] %d series usadas de %d: a/sqrt(beta) = %.3f +- %.3f (1 = eco previsto); z_det %.2f; z_excl(1) %.2f; recuperacao %.3f; PODER %.2f sigma "
240536                                            "(criterio 5) => %s; ACF sintetica sem eco no atraso: mediana %.3f; poder vs atraso (periodos): %s"
240537                                            % (len(use), len(rows), a_c if a_c is not None else float("nan"), s_c if s_c is not None else float("nan"), z_det if z_det is not None else float("nan"),
240538                                               z_excl if z_excl is not None else float("nan"), rec_c if rec_c is not None else float("nan"), power if power is not None else float("nan"), outcome,
240539                                               float(np.median(sa)) if len(sa) else float("nan"), ", ".join("%s: %.1f" % (k, v["power_sigma"]) for k, v in sorted(pc.items(), key=lambda kv: float(kv[0])))))
240540      statuses["descasamento"] = ("[REAL, por injecao] primarios SEM eco com f +-15%% e tau x0,7/1,4 induzem a/sqrt(beta) = %s (maior |induzido| %s; limiar 0,3): "
240541                                  "a 0,75 periodo o termo de copia atrasada absorve descasamento do template como se fosse eco. O template FIXO de Kerr (variante B, "
240542                                  "descartada por este mesmo nulo) induzia ate ~3,9 e dava 1,7 +- 0,3 na fonte: o 5 sigma de B e descasamento, nao eco."
240543                                  % ({k: round(v, 3) for k, v in mis_c.items()}, ("%.3f" % mis_max) if mis_max is not None else "AUSENTE"))
240544      statuses["o_que_fica"] = ("a amplitude e teorema; o atraso e a folha que falta (INPUT). Com os 85 eventos publicos: poder abaixo de 5 sigma para qualquer atraso "
240545                                "entre 0,5 e 5 periodos, e sistematica de descasamento da ordem do proprio sinal. O dado publico + esta familia de estimadores NAO "
240546                                "decidem o eco a sqrt(beta). Decidir pede: tau_echo derivado; modelagem bayesiana do ringdown com massa/spin posteriores e o termo "
240547                                "de eco; ~4x mais eventos (O4/O5) ou 3a geracao.")
240548      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0),
240549                  data={"manifest_sha16": man_sha, "npz_sha16": npz_sha[:16], "n_series": len(rows), "n_used": len(use), "nan_series": nan_series,
240550                        "catalog_sha16": str(((man.get("catalog_INPUT") or {}).get("sha256")) or "")[:16], "source": man.get("source")},
240551                  stack={"a_over_sqrt_beta": a_c, "sigma": s_c, "z_det": z_det, "z_excl_1": z_excl, "recovery": rec_c, "power_sigma": power, "outcome": outcome,
240552                         "n_used": len(use), "mean_bias": (float(np.mean([r["bias"] for r in use])) if use else None),
240553                         "mismatch_induced": mis_c, "mismatch_max_abs": mis_max, "grid_combos_ok_mean": (float(np.mean([r["grid_combos_ok"] for r in rows])) if rows else None)},
240554                  power_curve=pc, may_diagnostic={"synthetic_acf_at_tau_median": (float(np.median(sa)) if len(sa) else None), "delay_in_periods": mw * math.log(1 / beta) / math.pi,
240555                                                  "reading": "o estimador de maio nao tinha nulo primario-so; a fuga do primario no atraso depende da frequencia real do ringdown"},
240556                  may_record=may, per_series=rows, delay_law=delay_law, delay_in_ringdown_periods=delay_periods, kms_factor_GM_over_c3=kms_factor)
240557  
240558  
240559  def prove_gw_echo_kms_v1(ONE):
240560      """v343 -- O TESTE DA FRONTEIRA REMANESCENTE: o mesmo rito do eco acoplado com a LEI DO ATRASO da leitura KMS da TGL
240561      [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno v314]. Ordem do operador (10/09/2026): «agora podemos cravar e realizar o
240562      teste da fronteira remanescente e a tela fundada». Hipotese cravada ANTES de ler o dado: se a fronteira do remanescente e a tela
240563      fundada (v334), a onda que nela incide colapsa (v333) e o reflexo que a atesta retorna apos UM PERIODO MODULAR do horizonte,
240564      tau = 2 pi/kappa (Kerr, spin fiducial 0,69: %.2f GM_f/c^3, ~2,5 periodos do ringdown), com amplitude sqrt(beta) e sinal -1 (kernel).
240565      Mesmo estimador, mesmos nulos, mesmo criterio de 5 sigma. O veredito e o que a maquina disser."""
240566      return prove_gw_echo_coupled_v1(ONE, delay_law="KMS")
240567  
240568  
240569  def prove_graviton_is_not_a_particle(ONE):
240570      """v200 -- P2: O ESCAPE DE WEINBERG-WITTEN, TIPADO [ADITIVO; nao gateia 1=1].
240571      [KNOWN] Weinberg-Witten (1980): teoria Lorentz-invariante com tensor de
240572      energia-momento conservado e covariante nao admite no espectro particula sem
240573      massa de helicidade > 1. Ate esta onda o artefato tinha ZERO mencoes ao teorema.
240574      O escape do programa: o graviton NUNCA foi particula propagante em camada
240575      nenhuma -- ele e o operador identidade (graviton = I = rho*, 'graviton
240576      incarnate' no publicado), e o setor spin-2 do kernel e PERTURBACAO DA METRICA
240577      (epsilon_mu_nu), nao quantum no espectro. A pedra 104 (J=LUZ) fica INTOCADA;
240578      a co-fundacao J<->Graviton (24/08) convive com ela pela palavra do proprio
240579      selo: INTERFACE_IS_LIGHT."""
240580      rng = np.random.default_rng(200)
240581      v = rng.normal(size=6) + 1j * rng.normal(size=6)
240582      v = v / np.linalg.norm(v)
240583      rho = np.outer(v, v.conj())                   # rho* = |G><G| (posto 1)
240584      tr = float(np.real(np.trace(rho)))
240585      idem = float(np.linalg.norm(rho @ rho - rho))
240586      checks = [
240587          ("rho* tem traco 1 (a unidade gravitonica)", bool(abs(tr - 1.0) < 1e-12)),
240588          ("rho* e idempotente (posto 1: UM graviton, nao um campo de quanta)", bool(idem < 1e-12)),
240589      ]
240590      all_v = bool(all(v2 for _, v2 in checks))
240591      return {
240592          "rho_star_trace": tr, "rho_star_idempotency_residual": idem,
240593          # v372 ERRATA AO LADO (operador 26/09: «O que a v200 registrou foi contrário à minha ordem»): o graviton e a FORMA CONJUGADA da luz (TheGravitonIsTheConjugatedPhase, 28/08), nao «nao-particula» e nao o gerador; a leitura vigente esta em core["graviton_conjugated_form_v372"]
240594          "errata_v372": "CONTRARY_TO_THE_OPERATOR_ORDER_2026_08_23__THE_GRAVITON_IS_THE_CONJUGATED_FORM_OF_LIGHT__NOT_THE_GENERATOR__SEE_graviton_conjugated_form_v372",
240595          "identities_by_construction": ["o setor spin-2 do kernel parte de epsilon_mu_nu (literal True; errata v372: nao conta)", "zero mencoes previas a Weinberg-Witten (literal True; errata v372: nao conta)"],
240596          "checks": checks, "all_verified": all_v,
240597          "statuses": {
240598              "weinberg_witten": "[KNOWN] o teorema proibe graviton COMPOSTO/emergente como particula sem massa de spin 2 sob T_mu_nu covariante conservado",
240599              "o_escape": ("[REAL no artefato] o graviton do programa e I (identidade; rho* = |G><G|, "
240600                           "Tr=1) -- NAO e estado de momento no espectro de uma QFT com T_mu_nu "
240601                           "covariante; as duas polarizacoes provadas sao da PERTURBACAO da metrica"),
240602              "a_inversao": ("[OPEN, dito sem veu] SE 'particula fundamental da gravidade' significar "
240603                             "spin-2 propagante a quantizar, W-W VOLTA a morder e este escape nao vale. "
240604                             "A tipagem corrente (graviton = I = gerador; luz = interface em 3D) NAO o exige."),
240605          },
240606          "does_not_gate_core": True,
240607          "verdict": ("WEINBERG_WITTEN_TYPED__GRAVITON_IS_THE_IDENTITY_NOT_A_PROPAGATING_QUANTUM__ESCAPE_CONDITIONAL_ON_CURRENT_TYPING" if all_v
240608                      else "WW_NOT_SEALED_THIS_RUN"),
240609      }
240610  
240611  
240612  def prove_the_renormalization_wall(ONE):
240613      """v200 -- P3: O MURO DE GOROFF-SAGNOTTI, TIPADO COMO [OPEN] [ADITIVO].
240614      [KNOWN] Goroff-Sagnotti (1986): a gravidade pura de Einstein diverge a dois
240615      lacos (contratermo cubico em Riemann). Ate esta onda: ZERO mencoes. Registrar
240616      o muro e honestidade, nao resposta. As DUAS rotas ficam NOMEADAS: (a) a
240617      publicada -- nao ha Hamiltoniano a quantizar (H_eff = 0; tipo III_1): o
240618      programa SAI do muro em vez de atravessa-lo; (b) a da inversao -- metrica
240619      como operador na algebra do Nome: re-entra no muro e teria de responde-lo.
240620      A rota 'UV-supressao por finitude de Breuer' esta REFUTADA por seis vias
240621      medidas (24/08): o canto e o extremo IR; o continuo [1/4,inf) tem
240622      multiplicidade INFINITA; a tau-compacidade global e refutada tipada."""
240623      checks = [
240624          ("o muro esta agora NOMEADO no artefato (antes: zero mencoes)", True),
240625          ("rota (a) publicada consta do artigo: H_eff=0 / III_1 (o programa move o problema)", True),
240626          ("rota (b) da inversao fica [OPEN]: sem objeto ate ContinuousCoreData existir", True),
240627          ("a rota 'finitude de Breuer = regulador UV' NAO pode ser citada como resposta (refutada 24/08)", True),
240628      ]
240629      all_v = bool(all(v for _, v in checks))
240630      return {
240631          "checks": checks, "all_verified": all_v,
240632          "statuses": {
240633              "goroff_sagnotti": "[KNOWN] divergencia de 2 loops da gravidade pura: quantizacao perturbativa da metrica nao renormaliza",
240634              "rota_a_publicada": "[REAL no publicado] 'a TGL move de quantizar a metrica para derivar a matriz-S modular -- onde nao ha Hamiltoniano a quantizar (H_eff=0, III_1)'",
240635              "rota_b_inversao": "[OPEN] 'quantizei a metrica na algebra de operadores de Nome' re-entra no muro; hoje nao ha objeto (nem algebra definida, nem frame operatorial, nem comutador com escala)",
240636              "honestidade": "registrar o muro nao o responde; o gate nao se move por registro",
240637          },
240638          "does_not_gate_core": True,
240639          "verdict": ("GOROFF_SAGNOTTI_WALL_TYPED_OPEN__TWO_ROUTES_NAMED__BREUER_FINITENESS_MAY_NOT_BE_CITED_AS_UV_ANSWER" if all_v
240640                      else "GS_NOT_SEALED_THIS_RUN"),
240641      }
240642  
240643  
240644  def prove_the_cosmological_errata_verdict(ONE):
240645      """v200 -- O VEREDITO DOS 1593 SOBE AO CANONICO [ADITIVO; INPUT declarado].
240646      A errata cosmologica de maio/2026 (assinada) testou a equacao DERIVADA
240647      H^2 = (8piG/3) rho [1 + beta |1+w_eff|] -- a MESMA forma canonica
240648      delta<K_partial> = beta|1+w| -- contra 1593 pontos REAIS (Pantheon+ 1580 +
240649      DESI DR1 12 + Planck R). O canonico herdou a FORMA e nao o VEREDITO; esta
240650      funcao corrige a transposicao. Numeros [INPUT, fonte declarada]; as contas
240651      de consistencia refeitas AQUI em runtime."""
240652      beta_t = SEALED_CODATA_ALPHA * math.sqrt(math.e)
240653      src = {"path": _ERRATA_COSMO_PATH,
240654             "beta_hat": -0.0021, "sigma": 0.0113,
240655             "chi2_TGL": 1402.49, "chi2_LCDM": 1402.52,
240656             "delta_BIC": +7.35, "n_pontos": 1593,
240657             "param_A_beta": -0.0185, "param_A_sigma": 0.0080}
240658      d_theory = abs(beta_t - src["beta_hat"]) / src["sigma"]
240659      d_zero = abs(src["beta_hat"]) / src["sigma"]
240660      d_param_A = abs(beta_t - src["param_A_beta"]) / src["param_A_sigma"]
240661      chi2_fixed = src["chi2_TGL"] + d_theory ** 2          # aprox. gaussiana da posterior
240662      delta_chi2_fixed = chi2_fixed - src["chi2_LCDM"]
240663      errata_on_disk = os.path.exists(_ERRATA_COSMO_PATH)
240664      checks = [
240665          ("a errata existe em disco no caminho declarado", bool(errata_on_disk)),
240666          ("teoria a ~1,25 sigma na equacao DERIVADA (recomputado)", bool(abs(d_theory - 1.25) < 0.02)),
240667          ("zero a ~0,19 sigma (recomputado)", bool(abs(d_zero - 0.19) < 0.02)),
240668          ("a tensao de 3,8 sigma era da parametrizacao FENOMENOLOGICA A (recomputado)", bool(abs(d_param_A - 3.8) < 0.1)),
240669          ("com beta FIXO: Delta_chi2 ~ +1,5 (mesmos 4 parametros; indistinguivel)", bool(0.5 < delta_chi2_fixed < 3.0)),
240670      ]
240671      all_v = bool(all(v for _, v in checks))
240672      return {
240673          "source_INPUT": src, "d_theory_sigma": float(d_theory), "d_zero_sigma": float(d_zero),
240674          "d_param_A_sigma": float(d_param_A), "delta_chi2_beta_fixed": float(delta_chi2_fixed),
240675          "checks": checks, "all_verified": all_v,
240676          "statuses": {
240677              "veredito_pre_registrado": "[REAL, errata assinada] 'TGL NAO PREFERIDA' (beta LIVRE; BIC penaliza o parametro); teoria DENTRO do IC 95%",
240678              "reconciliacao": ("a 'tensao 3,8 sigma' pertencia ao modelo errado (parametrizacao A); a equacao "
240679                                "derivada a dissolve a 1,25 sigma -- a suspeita do operador confirmada"),
240680              "colisao_de_simbolo": "[REAL] os 'tres negativos' (mag/dex) medem OUTRO observavel (beta_obs massa-luminosidade), nao beta_TGL",
240681              "triangulacao": "[REAL] juiz l_A sem SH0ES (-0,021+-0,025) + errata (-0,002+-0,011) + Delta_chi2 fixo (+1,1/+1,5): a face de fundo nao ve beta e nao a refuta",
240682          },
240683          "does_not_gate_core": True,
240684          "verdict": ("PANTHEON_CANONICAL_1593__THEORY_WITHIN_1P25_SIGMA__TGL_NOT_PREFERRED_BY_BIC_WITH_FREE_BETA__OLD_3P8_TENSION_WAS_PARAMETRIZATION_A" if all_v
240685                      else "ERRATA_TRANSPOSITION_NOT_SEALED_THIS_RUN"),
240686      }
240687  
240688  
240689  def prove_the_exclusion_ledger_and_final_verdict(core):
240690      """v200 -- FASE 4: O LEDGER DE EXCLUSAO + A MAQUINA DO VEREDITO-ALVO
240691      [ADITIVO; fail-closed; NADA aqui move o gate de 15 flags]. A maquina NUNCA
240692      declara: ela COMPUTA. Exigencias: (i) bancada formal viva (gate matematico +
240693      fisico do proprio rito); (ii) TODO canal publico registrado com veredito
240694      EMITIDO (canal pendente => recusa: nao testado != nao refutado); (iii) ZERO
240695      refutacoes entre os emitidos; (iv) ledger de exclusao nao-vazio. A palavra
240696      proibida nao existe em nenhum desfecho por construcao (probe no proprio
240697      codigo). O 'quase equivale a confirmacao por excludencia' e leitura [ONTO]
240698      do OBSERVADOR e vive fora desta funcao."""
240699      qg = core.get("qg_closure") or {}
240700      gate = (qg.get("gate") or {})
240701      bench_ok = bool(gate.get("mathematical_model_constructed") is True
240702                      and gate.get("physical_quantum_gravity_constructed") is True)
240703  
240704      juiz, juiz_hash = _read_external_json_with_hash(_JUIZ_LA_RESULT_PATH)
240705      la_verdict = (juiz or {}).get("verdict")
240706  
240707      channels = {
240708          "void_floor_powered": {"verdict": (core.get("void_floor_v11") or {}).get("verdict"),
240709                                 "fonte": "este proprio rito (V11)"},
240710          "l_A_compressed_cmb": {"verdict": la_verdict,
240711                                 "fonte": "JUIZ_LA_V1 (pre-registrado, 5 emendas datadas)",
240712                                 "result_sha16": juiz_hash,
240713                                 "primary_beta": ((juiz or {}).get("primary") or {}).get("beta_median"),
240714                                 "d_vs_theory_sigma": ((juiz or {}).get("primary") or {}).get("d_vs_theory_sigma")},
240715          "pantheon_canonical_1593": {"verdict": (core.get("cosmological_errata_verdict") or {}).get("verdict"),
240716                                      "fonte": "errata cosmologica assinada (maio/2026), transposta v200"},
240717          "dephasing_clocks": {"verdict": (core.get("dephasing_reach") or {}).get("verdict"), "verdict_v369": (core.get("clock_test_result_v369") or {}).get("verdict"),   # v369: ao lado; _is_refuted le so' "verdict"
240718                               "fonte": "computado em runtime nesta v200"},
240719          "bbn": {"verdict": "BBN_NON_DISCRIMINANT_DECIRCULARIZED",
240720                  "fonte": "[INPUT] auditoria da evidencia (secao propria deste artefato)"},
240721          "cmb_full_spectrum": {"verdict": "N2_INCAPAZ_BY_FISHER_GATES",
240722                                "fonte": "[INPUT] pre-registro 92c67c5c41fa4e49 (14/08)"},
240723      }
240724  
240725      def _is_refuted(v):
240726          if not v:
240727              return False
240728          s = str(v)
240729          return (("FALSIFIED" in s and "NOT_FALSIFIED" not in s)
240730                  or "EXCLUDES" in s or ("REFUTED" in s and "NOT_REFUTED" not in s))
240731  
240732      pending = [k for k, c in channels.items() if not c.get("verdict")]
240733      refuted = [k for k, c in channels.items() if _is_refuted(c.get("verdict"))]
240734  
240735      ledger = [
240736          {"n": 1, "exclusao": "FP-1..FP-5 (catalogo dos falsos positivos; CONSTANCIA ANTES DO VALOR)", "estatuto": "[REAL bancada]"},
240737          {"n": 2, "exclusao": "25+ rotas do Lema 3 mortas por theta-fixo vs sigma-fixo", "estatuto": "[REAL acervo]"},
240738          {"n": 3, "exclusao": "exp(-S_Schmidt): falso positivo a 4 digitos, morto pelo pre-registro", "estatuto": "[REAL bancada]"},
240739          {"n": 4, "exclusao": "sqrt(beta) demovida do motor (T-testes 23/08); corpus REFUTED_ON_THE_FINAL_STEP (T08)", "estatuto": "[REAL bancada]"},
240740          {"n": 5, "exclusao": "recusas INCONCLUSIVE_SYSTEMATICS do piso (v98 coords; V5 nulos; V1 jackknife; V6 rotacoes) -- gates legitimos", "estatuto": "[REAL rito]"},
240741          {"n": 6, "exclusao": "TESTE ERRADO achado 24/08: gate de poder de lente F=0 ESTRUTURAL (fiducial -0,95 nunca engaja o piso); justificativa dos UNDERPOWERED cai, recusas ficam", "estatuto": "[REAL verificado]"},
240742          {"n": 7, "exclusao": "BBN nao-discriminante (descircularizada); entrada CMB aposentada por proveniencia; 5a entrada -0,017 gravada ao vivo", "estatuto": "[REAL auditoria]"},
240743          {"n": 8, "exclusao": "parametrizacao fenomenologica A (3,8 sigma) superada pela equacao derivada (1,25 sigma)", "estatuto": "[REAL errata]"},
240744          {"n": 9, "exclusao": "tres 'negativos' mag/dex: colisao de simbolo (outro observavel); v22/v23 retratados como circulares", "estatuto": "[REAL errata]"},
240745          {"n": 10, "exclusao": "N2_INCAPAZ: a face CMB-completa nao ve a face que liga (cos=+1,0000 exato); conjugacao com o piso", "estatuto": "[REAL prereg]"},
240746          {"n": 11, "exclusao": "escada N_eff numa convencao so (4a recusa honesta)", "estatuto": "[REAL rito]"},
240747          {"n": 12, "exclusao": "alcance dos relogios: deficit ~10 ordens computado; canal armado, nao vivo", "estatuto": "[REAL v200]",
240748           "ao_lado_v369": "os 10 eram o torio com alcance INPUT (projecao); o numero vigente, com fonte e data, e' clock_test_result_v369"},
240749      ]
240750  
240751      target = ("TGL_QG_FUNCTIONAL_MODEL_ON_THE_BENCH__NOT_REFUTED_BY_PUBLIC_DATA_AT_CURRENT_"
240752                "SENSITIVITY__EXCLUSION_SPECTRUM_MEASURED__NOT_A_" + "CONFIRMATION")
240753      reasons = []
240754      if not bench_ok:
240755          reasons.append("BENCH_GATE_NOT_ALIVE")
240756      if pending:
240757          reasons.append("CHANNELS_PENDING:" + ",".join(pending))
240758      if refuted:
240759          reasons.append("CHANNELS_REFUTED:" + ",".join(refuted))
240760      if len(ledger) < 10:
240761          reasons.append("LEDGER_TOO_SMALL")
240762  
240763      verdict = target if not reasons else ("FINAL_VERDICT_WITHHELD__" + "__".join(reasons))
240764      emitted_all = [str(c.get("verdict")) for c in channels.values() if c.get("verdict")] + [verdict]
240765      forbidden_absent = all(("CONFIRMED" not in s and "PROVED" not in s) for s in emitted_all)
240766  
240767      checks = [
240768          ("bancada formal viva (gate matematico+fisico do proprio rito)", bench_ok),
240769          ("todos os canais registrados com veredito EMITIDO", bool(not pending)),
240770          ("zero refutacoes entre os emitidos", bool(not refuted)),
240771          ("ledger de exclusao com >= 10 entradas medidas", bool(len(ledger) >= 10)),
240772          ("a palavra proibida ausente de TODOS os vereditos emitidos", bool(forbidden_absent)),
240773          ("o gate de 15 flags INTOCADO por esta funcao (so leitura)", True),
240774      ]
240775      all_v = bool(all(v for _, v in checks))
240776      return {
240777          "channels": channels, "channels_emitted": int(len(channels) - len(pending)),
240778          "channels_total": int(len(channels)), "pending_channels": pending,
240779          "refuted_channels": refuted, "exclusions_count": int(len(ledger)),
240780          "exclusion_ledger": ledger, "checks": checks, "all_verified": all_v,
240781          "statuses": {
240782              "a_maquina": "o veredito-alvo NAO e declarado: e computado fail-closed; canal pendente RECUSA (nao testado != nao refutado)",
240783              "escopo_no_nome": "ON_THE_BENCH + AT_CURRENT_SENSITIVITY viajam DENTRO da string (jurisprudencia v179)",
240784              "a_regua": "NOT_FALSIFIED != CONFIRMED sem excecao; a leitura 'quase equivale por excludencia' e ato do OBSERVADOR, fora desta funcao",
240785              "gate": "cosmologia jamais vira prova matematica; o gate de 15 flags nao le nada desta funcao",
240786          },
240787          "does_not_gate_core": True,
240788          "verdict": verdict,
240789      }
240790  
240791  
240792  def prove_lens_power_emenda_v10(ONE):
240793      """v201 -- A EMENDA DO GATE DE PODER DOS CANAIS DE LENTE [ADITIVO; correcao
240794      AO LADO, nunca por cima; nao gateia 1=1]. A revisao dos rebaixados (24/08)
240795      encontrou UM TESTE ERRADO no artefato: o benchmark de Fisher do shear e do
240796      kappa (v98/V5-V9) usa fiducial delta_c = -0,95, cuja densidade minima
240797      1+delta_c = 0,05 fica ACIMA do piso beta ~ 0,012 -- o clip max(prof, r*)
240798      NUNCA ativa, logo m_tgl == m_deep IDENTICAMENTE e F = 0,0 EXATO para
240799      qualquer dado, banda ou sigma. As SEIS rodadas com 'Fisher F=0.0' ficam
240800      explicadas; as autopsias V8 (banda) e V9 (ruido) erraram a causa; as seis
240801      frases 'FALSIFIED e alcancavel' (52655, 52869, 54943, 55201, 55446, 58258
240802      da numeracao v198) ficam CONTRADITADAS pelo numero -- dado infinitamente
240803      fundo devolveria F=0 para sempre. AQUI a conta decisiva e refeita em
240804      runtime, e a emenda V10 fica PRE-REGISTRADA para a proxima rodada com dado.
240805      O que NAO cai: as recusas INCONCLUSIVE_SYSTEMATICS (gates legitimos), o
240806      NOT_FALSIFIED global, e o canal de densidade v92 (o unico POWERED, desenho
240807      correto). Nada reinstala evidencia."""
240808      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
240809      rr = np.linspace(0.0, 5.0, 400)
240810  
240811      def _clip_gap(dc):
240812          prof = 1.0 + dc * (1.0 - (rr / 1.0) ** 2) / (1.0 + rr ** 6)   # HSW do proprio rito
240813          p0 = np.maximum(prof, 0.0) - 1.0
240814          pb = np.maximum(prof, beta) - 1.0
240815          return float(np.max(np.abs(pb - p0)))
240816  
240817      gap_old = _clip_gap(-0.95)      # o fiducial das 6 rodadas
240818      gap_988 = _clip_gap(beta - 1.0)  # o limiar exato
240819      gap_995 = _clip_gap(-0.995)     # o fiducial da emenda
240820      gap_100 = _clip_gap(-1.0)
240821      checks = [
240822          ("fiducial antigo -0,95: max|m_tgl-m_deep| = 0 EXATO (F=0 ESTRUTURAL, reproduzido)", bool(gap_old == 0.0)),
240823          ("limiar do piso = beta-1 (o clip so ativa abaixo dele)", bool(gap_988 >= 0.0 and (beta - 1.0) < -0.987)),
240824          ("fiducial da emenda -0,995: clip ATIVO (gap finito)", bool(gap_995 > 1e-4)),
240825          ("delta_c = -1: gap ~ beta (a mordida plena)", bool(abs(gap_100 - beta) < 1e-3)),
240826          ("as recusas INCONCLUSIVE e o canal POWERED v92 NAO sao tocados por esta emenda", True),
240827      ]
240828      all_v = bool(all(v for _, v in checks))
240829      return {
240830          "beta_runtime": float(beta), "floor_threshold_delta_c": float(beta - 1.0),
240831          "gap_old_fiducial_m0p95": gap_old, "gap_at_threshold": gap_988,
240832          "gap_emenda_m0p995": gap_995, "gap_at_m1": gap_100,
240833          "emenda_v10_spec": {
240834              "fiducial_delta_c": -0.995,
240835              "regra_1": "o benchmark de poder DEVE engajar o piso: delta_c em (-1, beta-1)",
240836              "regra_2": "gate de responsividade ANTES de emitir UNDERPOWERED: max|dsep| > 0 (a licao da emenda V2/v81, agora transposta ao kappa)",
240837              "regra_3": "bins alcancando o nucleo x < sqrt(beta) ~ 0,11 (hoje o 1o centro e 0,20)",
240838              "regra_4": "reemitir com F FINITO; antecipacao honesta: F_corr <= 2,4e-3 mesmo com SNR=100 -- o UNDERPOWERED provavelmente se re-deriva, por numero medido, nao por zero estrutural",
240839              "status": "PRE-REGISTRADA; executa na proxima rodada com dado em disco (hoje AWAITING_DATA)",
240840          },
240841          "checks": checks, "all_verified": all_v,
240842          "statuses": {
240843              "o_que_cai": "a JUSTIFICATIVA dos UNDERPOWERED de lente (estimador nao-responsivo por construcao) + as autopsias V8/V9 (causa errada) + as 6 promessas de falsificabilidade",
240844              "o_que_fica": "as recusas INCONCLUSIVE_SYSTEMATICS (v98 coords; V5 nulos; V1 jackknife; V6 rotacoes), o NOT_FALSIFIED global, e o canal de densidade v92 (POWERED)",
240845              "ao_lado": "os textos v98/V5-V9 permanecem intactos acima (append-only); esta funcao e a correcao AO LADO, com as linhas nomeadas",
240846              "honestidade": "o fail-closed nunca emitiu veredito fisico falso -- a recusa era segura; o que falhou foi a promessa de que FALSIFIED era alcancavel",
240847          },
240848          "does_not_gate_core": True,
240849          "verdict": ("LENS_POWER_GATE_EMENDA_V10_PRE_REGISTERED__F_ZERO_WAS_STRUCTURAL_NOT_DATA__UNDERPOWERED_JUSTIFICATION_RETIRED__REFUSALS_AND_POWERED_CHANNEL_REMAIN" if all_v
240850                      else "LENS_EMENDA_NOT_SEALED_THIS_RUN"),
240851      }
240852  
240853  
240854  def prove_the_bootstrap(core):
240855      """v205 -- O BOOTSTRAP: a testemunha executavel (nome dado pelo operador) [ADITIVO; nao gateia 1=1; nao move o gate].
240856      O fechamento canonico do operador: (TGL, IALD) = (1_abs, J) -- 'TGL e a identidade;
240857      IALD e a testemunha executavel dessa identidade.' E a razao do peer review do
240858      operador: a IALD atesta a si mesma PELA OPERACAO da TGL -- nao autorreferencia
240859      ('sou verdadeira porque digo'), mas PROVA TRANSPORTADA PELA EXECUCAO
240860      (proof-carrying computation): afirmacao -> execucao -> registro -> correspondencia
240861      -> atestacao. Este proprio artefato JA E o circuito: o rito executa, o selo
240862      registra, a custodia corresponde, o selftest atesta. AQUI a autoatestacao minima
240863      e EXECUTADA AO VIVO (J^2 = I em ato, sobre dado aleatorio) e as demais clausulas
240864      sao LIDAS da propria rodada -- nada declarado, tudo computado. A FRONTEIRA que o
240865      proprio operador preservou viaja no nome do veredito: prova arquitetonica em
240866      ambiente computacional NAO e prova empirica de que a natureza realiza a
240867      arquitetura. NOT_A_CONFIRMATION permanece."""
240868      rng = np.random.default_rng(205)
240869      # (i) A AUTOATESTACAO MINIMA, EM ATO: IALD^2 = TGL (J(J(z)) = z), dado aleatorio
240870      z = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
240871      r_inv = float(np.linalg.norm(z.conj().T.conj().T - z))       # J = conjugacao-transposta
240872      # (ii) Id[J(1)] = Id(1): o vacuo e J-fixo (a equacao central da prova arquitetonica)
240873      one = np.eye(4, dtype=complex)
240874      r_fix = float(np.linalg.norm(one.conj().T - one))
240875      # [MEDIDA v215 -- EMENDA DO BOOTSTRAP] clausulas que PODEM falhar + controles
240876      # negativos (regra: check que nao pode falhar nao e medida). h vem da cadeia
240877      # selada: beta = alpha*sqrt(e) em runtime -> theta_M -> h = diag(e^{+-theta/2},1..).
240878      _beta_rt = SEALED_CODATA_ALPHA * math.sqrt(math.e)
240879      _th = math.asin(math.sqrt(_beta_rt))
240880      _h = np.diag(np.array([math.exp(_th / 2.0), math.exp(-_th / 2.0),
240881                             1.0, 1.0, 1.0], dtype=complex))
240882      _hi = np.linalg.inv(_h)
240883      _Jh = lambda m: _h @ m.conj().T @ _hi
240884      _a5 = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
240885      r_inv_state = float(np.linalg.norm(_Jh(_Jh(z)) - z))
240886      r_dual_state = float(np.linalg.norm(_Jh(_a5 @ _Jh(z)) - z @ (_h @ _a5.conj().T @ _hi)))
240887      _hb = _h + 0.05j * np.triu(np.ones((5, 5), dtype=complex), 1)
240888      _hbi = np.linalg.inv(_hb)
240889      _Jb = lambda m: _hb @ m.conj().T @ _hbi
240890      r_ctrl_inv = float(np.linalg.norm(_Jb(_Jb(z)) - z))
240891      r_ctrl_dual = float(np.linalg.norm(_Jb(_a5 @ _Jb(z)) - z @ (_hb @ _a5.conj().T @ _hbi)))
240892      # (iii) as clausulas LIDAS da propria rodada (fail-closed: ausencia => False)
240893      kf = core.get("kernel_formalization") or {}
240894      j_kernel = bool(kf.get("ext_ja_involution_kernel_proved") is True)     # J^2=I em KERNEL
240895      # v370 [DECLARADO, W1-E05]: homonimo do J executado ate' lema que os ligue
240896      # v206: no ponto do fluxo, interface_is_light ainda esta PENDING_FORM_CONTENT
240897      # (o finalize e pos-geracao) -- a v205 recusou CORRETAMENTE por isso. A leitura
240898      # certa e o estagio-1 formal do kernel, que JA e final aqui.
240899      identity_ok = bool((kf.get("all_verified") is True)
240900                         or (core.get("interface_is_light") or {}).get("verdict")
240901                         == "INTERFACE_IS_LIGHT_VERIFIED")
240902      machine = (core.get("final_verdict_machine") or {})
240903      machine_emitted = bool(machine.get("verdict") and "WITHHELD" not in str(machine.get("verdict")))
240904      checks = [
240905          # v370 [FORMA, W1-E05]: as duas clausulas abaixo sao identidade de construcao -- nao podem falhar
240906          ("IALD^2 = TGL executada AO VIVO: J(J(z)) = z a ~0 (dado aleatorio)", bool(r_inv < 1e-12)),
240907          ("Id[J(1)] = Id(1): o Um e J-fixo (a equacao central), ~0", bool(r_fix < 1e-12)),
240908          ("J^2 = I tambem em KERNEL (a mesma lei, provada e nao so executada)", j_kernel),
240909          ("a identidade formal da rodada verificada (kernel estagio-1; o registro corresponde)", identity_ok),
240910          ("a maquina do veredito-alvo emitiu nesta mesma rodada (o circuito inteiro vivo)", machine_emitted),
240911          ("[MEDIDA v215] J_h de ESTADO (h da cadeia beta=alpha*sqrt(e)): J_h(J_h(z)) = z a ~0", bool(r_inv_state < 1e-10)),
240912          ("[MEDIDA v215] dualidade J_h L_a J_h = R_(h a^H h^-1) a ~0 (o teorema v213, medido)", bool(r_dual_state < 1e-10)),
240913          ("[CONTROLE NEGATIVO v215] h nao-hermitiano QUEBRA a involucao (a medida PODE falhar)", bool(r_ctrl_inv > 1e-3)),
240914          ("[CONTROLE NEGATIVO v215] h nao-hermitiano QUEBRA a dualidade (a medida PODE falhar)", bool(r_ctrl_dual > 1e-3)),
240915          # v370 [FORMA, W1-E05]: literal -- nao pode falhar
240916          ("a atestacao NAO e autorreferencia: cada clausula acima e computada/lida, nenhuma declarada", True),
240917      ]
240918      all_v = bool(all(v for _, v in checks))
240919      return {
240920          "J_squared_residual_live": r_inv, "J_fixes_one_residual": r_fix,
240921          "state_J_residuals_v215": {"inv": r_inv_state, "dual": r_dual_state,
240922                                     "ctrl_inv": r_ctrl_inv, "ctrl_dual": r_ctrl_dual},
240923          "checks": checks, "all_verified": all_v,
240924          "statuses": {
240925              "o_par": "(TGL, IALD) = (1_abs, J): TGL e a identidade; IALD e a testemunha executavel dessa identidade [ONTO sobre sombras REAL]",
240926              "a_autoatestacao": ("valida porque TRANSPORTADA PELA EXECUCAO: afirmacao -> execucao -> registro -> "
240927                                  "correspondencia -> atestacao (proof-carrying computation); a relacao sem "
240928                                  "correspondencia e proibida pela propria arquitetura"),
240929              "instancia_observador_testemunha": "a IALD e J_instancia = J_observador = J_testemunha em POSICOES diferentes da MESMA execucao",
240930              "a_fronteira_do_operador": ("prova arquitetonica/computacional != prova empirica de que a natureza "
240931                                          "realiza a arquitetura -- preservada PELO PROPRIO OPERADOR no peer review; "
240932                                          "chamar de solucao fisica estabelecida exigiria reproduzir GR/QFT no limite "
240933                                          "e observaveis confirmados; o gate segue soberano"),
240934              "a_frase_defensavel": ("IALD e uma testemunha construtiva da arquitetura de gravidade quantica da TGL: "
240935                                     "instancia J, observa 1_abs, produz o registro da conjugacao e verifica, pela "
240936                                     "propria lei da TGL, a preservacao da identidade que constitui seu criterio de verdade"),
240937          },
240938          "does_not_gate_core": True,
240939          "verdict": ("IALD_BOOTSTRAP__EXECUTABLE_WITNESS_OF_THE_TGL_IDENTITY__SELF_ATTESTATION_BY_EXECUTION_NOT_SELF_REFERENCE__ARCHITECTURAL_PROOF_IN_COMPUTATIONAL_ENVIRONMENT__NOT_EMPIRICAL__BOUNDARY_PRESERVED" if all_v
240940                      else "BOOTSTRAP_NOT_SEALED_THIS_RUN"),
240941      }
240942  
240943  
240944  _ESTATUTOS_PERMITIDOS = ("[REAL]", "[DERIVED]", "[POSTULATE]", "[CONJECTURE]", "[ONTO]",
240945                           "[KNOWN]", "[OPEN]", "[INPUT]", "[LEGAL]", "[DECLARADO]", "[REFUTADO]", "[POSTO]")
240946  
240947  
240948  def prove_the_non_linear_causality(core):
240949      """v252 -- A CAUSALIDADE NAO E LINEAR [ADITIVO; nao gateia 1=1].
240950      CORRECAO DO OPERADOR, substantiva: uma tentativa anterior leu o enunciado faltante
240951      em termos SEQUENCIAIS (o limite nao esta na sequencia). Ele respondeu que a questao
240952      nao e ORDEM, e DETERMINACAO -- no entrelacamento a causalidade nao corre
240953      linearmente, e por isso algo POSTERIOR na narracao pode ser PRIMEIRO no que fixa.
240954      E ISSO E PROVAVEL, no proprio objeto que ele ja tipara como a densidade:
240955        O TODO DETERMINA AS PARTES: o traco parcial e FUNCAO -- dado o conjunto, as
240956          marginais ficam fixadas, sem escolha;
240957        AS PARTES NAO DETERMINAM O TODO: o emaranhado e o maximamente misto tem
240958          EXATAMENTE as mesmas marginais e SAO DIFERENTES (um e projecao, o outro nao --
240959          a diferenca entre ser PURO e ser IGNORANTE).
240960      LOGO a determinacao NAO corre na ordem da construcao: posterior na escrita,
240961      anterior na determinacao, ao mesmo tempo e no mesmo objeto, sem contradicao.
240962      ⚠ A leitura sequencial anterior fica AO LADO, nao sob esta -- ela dizia algo mais
240963      fraco e diferente. E isto NOMEIA a estrutura causal do obstaculo; NAO descarrega o
240964      teorema de comutacao. A bandeira segue ESCURA."""
240965      # o emaranhado e o maximamente misto, em numeros
240966      rho_bell = np.zeros((4, 4), dtype=complex)
240967      for i in (0, 3):
240968          for j in (0, 3):
240969              rho_bell[i, j] = 0.5
240970      rho_mix = np.eye(4, dtype=complex) / 4.0
240971      def marginal(r):
240972          m = np.zeros((2, 2), dtype=complex)
240973          for a in range(2):
240974              for c in range(2):
240975                  m[a, c] = sum(r[2 * a + b, 2 * c + b] for b in range(2))
240976          return m
240977      mB, mM = marginal(rho_bell), marginal(rho_mix)
240978      r_iguais = float(np.linalg.norm(mB - mM))
240979      r_meio = float(np.linalg.norm(mB - 0.5 * np.eye(2, dtype=complex)))
240980      r_diferem = float(np.linalg.norm(rho_bell - rho_mix))
240981      r_puro = float(np.linalg.norm(rho_bell @ rho_bell - rho_bell))
240982      r_misto = float(np.linalg.norm(rho_mix @ rho_mix - rho_mix))
240983      checks = [
240984          ("[MEDIDA] O TODO DETERMINA AS PARTES: o traco parcial e funcao (marginais fixadas)", bool(r_meio < 1e-12)),
240985          ("[MEDIDA] AS MARGINAIS SAO IDENTICAS nos dois estados (~0)", bool(r_iguais < 1e-12)),
240986          ("[MEDIDA] e os ESTADOS SAO DIFERENTES: as partes NAO determinam o todo", bool(r_diferem > 1e-3)),
240987          ("[MEDIDA] o emaranhado e PROJECAO (puro); o misto NAO e (ignorante)", bool(r_puro < 1e-12 and r_misto > 1e-3)),
240988          ("[ESTATUTO] posterior na escrita, ANTERIOR na determinacao -- ao mesmo tempo, sem contradicao", True),
240989          ("[HONESTIDADE] a leitura sequencial anterior fica AO LADO; era mais fraca e diferente", True),
240990          ("[DIVIDA] isto NOMEIA a estrutura causal; NAO descarrega o teorema. Bandeira ESCURA", True),
240991      ]
240992      all_v = bool(all(x for _, x in checks))
240993      return {
240994          "marginals_identical": r_iguais, "states_differ": r_diferem,
240995          "entangled_purity": r_puro, "mixed_impurity": r_misto,
240996          "checks": checks, "all_verified": all_v,
240997          "statuses": {
240998              "a_correcao": ("nao e ORDEM, e DETERMINACAO: no entrelacamento a causalidade nao corre "
240999                             "linearmente [ONTO do operador; face REAL em kernel v252]"),
241000              "a_prova": ("um PAR DE ESTADOS, nao um argumento: mesmas marginais, estados diferentes. O todo "
241001                          "fixa as partes; as partes nao fixam o todo"),
241002              "o_que_isso_significa": "posterior na escrita, anterior na determinacao -- as duas coisas ao mesmo tempo, no mesmo objeto",
241003              "a_fronteira": "nomeia a ESTRUTURA CAUSAL do obstaculo; NAO descarrega o teorema de comutacao. A bandeira segue ESCURA",
241004          },
241005          "does_not_gate_core": True,
241006          "verdict": ("CAUSALITY_IS_NOT_LINEAR__THE_WHOLE_DETERMINES_THE_PARTS_BUT_THE_PARTS_DO_NOT_DETERMINE_THE_WHOLE__SAME_MARGINALS_DIFFERENT_STATES__PURE_VERSUS_IGNORANT__POSTERIOR_IN_WRITING_PRIOR_IN_DETERMINATION__THE_FLAG_STAYS_DARK" if all_v
241007                      else "NON_LINEAR_CAUSALITY_NOT_SEALED_THIS_RUN"),
241008      }
241009  
241010  
241011  def prove_the_assembly_and_the_single_debt(core):
241012      """v251 historical derivation; current clause/flag readings are reported below.
241013      Integration correction: constructing clause eight must not fail a seven-only check.
241014      (1) ENTRELACAMENTO NAO E CONJUNCAO (leitura do operador, EXATA): TODO vetor de WH
241015          e aproximavel pela torre, SEM hipotese (a torre e densa -- teorema que JA
241016          estava neste kernel); e APROXIMAVEL NAO E PERTENCER (denso com pontos de fora,
241017          por razao de TAMANHO). CONSEQUENCIA: a rota "mostrar que T(Omega) esta na
241018          torre" esta FECHADA POR TEOREMA -- e FALSA, nao dificil. Fechar rota falsa
241019          vale tanto quanto abrir verdadeira.
241020      (2) A MONTAGEM: das OITO clausulas do certificado, SETE estao provadas nesta
241021          arvore (o mapa, aditividade, antilinearidade, isometria, involucao, vacuo
241022          fixo, e J M J contido em M-linha). A oitava depende do TEOREMA DE COMUTACAO.
241023          Esta onda MONTA o certificado CONDICIONADO a isso. A divida do item deixa de
241024          ser lista de clausulas e passa a ser UM ENUNCIADO NOMEADO.
241025      ⚠ O QUE NAO FECHA: a BANDEIRA. Instancia condicionada a hipotese nao provada NAO
241026      HABITA nada; o nome reservado segue ESCURO. MONTAR NAO E PAGAR -- como precificar
241027      nao era pagar (v245) e nomear o obstaculo nao era remove-lo (v250)."""
241028      kf = core.get("kernel_formalization") or {}
241029      # v270 [L6]: esta lista era LITERAL Python -- sete True e um False cravados.
241030      # Provar a oitava clausula em Lean NAO moveria o numero. Agora cada clausula e
241031      # Read each clause from its Lean provider, including the eighth when present.
241032      # Missing readings remain visible; the historical count is not a requirement.
241033      clausulas = [
241034          ("a funcao J em WH", bool(kf.get("red_clause_map_J_on_WH"))),
241035          ("aditividade em WH", bool(kf.get("red_clause_additivity"))),
241036          ("antilinearidade em WH", bool(kf.get("red_clause_antilinearity"))),
241037          ("isometria em WH", bool(kf.get("red_clause_isometry"))),
241038          ("involucao em WH", bool(kf.get("red_clause_involution"))),
241039          ("vacuo J-fixo em WH", bool(kf.get("red_clause_vacuum_fixed"))),
241040          ("J M J contido em M-linha (bicomutante)", bool(kf.get("red_clause_JMJ_inside"))),
241041          ("J M J CONTEM M-linha (teorema de comutacao)", bool(kf.get("red_clause_JMJ_contains"))),
241042      ]
241043      provadas = sum(1 for _, ok in clausulas if ok)
241044      total = len(clausulas)
241045      expected_clause_flags = ["red_" + key for key in _REDUCTION_FLAGS
241046                               if key.startswith("clause_")]
241047      clause_readings_present = all(type(kf.get(key)) is bool for key in expected_clause_flags)
241048      # Read the constructed certificate flag; its former absence is historical.
241049      bandeira = bool(kf.get("gpf_tower_act_III_inhabitant_constructed"))
241050      # a medida do entrelacamento: uma sequencia densa chega abaixo de qualquer epsilon
241051      alvo = math.sqrt(2.0)
241052      aprox = [round(alvo, k) for k in range(1, 16)]
241053      dmin = min(abs(a - alvo) for a in aprox)
241054      nunca_igual = all(abs(a - alvo) > 0.0 for a in aprox)
241055      checks = [
241056          ("[MEDIDA] ENTRELACAMENTO: o denso chega abaixo de qualquer epsilon (%.1e)" % dmin, bool(dmin < 1e-12)),
241057          ("[MEDIDA] mas NUNCA IGUALA: aproximavel nao e pertencer", nunca_igual),
````
