<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 541 de 542 · reading edition, part 541 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 488.856 a 489.431 do um.py; bytes [83986366, 84062255) da fonte (o original exato desta faixa: `curl -L -r 83986366-84062254 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_ringdown_dephasing_result` (l. 488.859), `prove_ringdown_dephasing_amendment_v2` (l. 488.910), `prove_ringdown_dephasing_result_v2` (l. 488.960), `prove_echo_pe_protocol` (l. 489.009), `prove_echo_pe_result` (l. 489.048), `prove_echo_pe_amendment_v2` (l. 489.096), `prove_echo_pe_result_v2` (l. 489.151), `prove_echo_search_protocol` (l. 489.213), `prove_echo_search_result` (l. 489.248), `prove_d1_camb_protocol` (l. 489.294), `prove_d1_camb_result` (l. 489.327), `prove_d1_camb_amendment_v2` (l. 489.378) e mais 1
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0540.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0542.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0541.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
488856              "verdict": ("TGL_RINGDOWN_DEPHASING_V1__PROTOCOL_PRE_REGISTERED_%s__BRANCH_A_INVISIBLE_BY_CONSTRUCTION__BRANCH_B_TO_BE_MEASURED__GATE_UNTOUCHED" % ph) if all_v else "TGL_RINGDOWN_PROTOCOL_NOT_SEALED_THIS_RUN"}
488857  
488858  
488859  def prove_ringdown_dephasing_result(ONE, protocol_record=None):
488860      """v346 -- o resultado do ringdown (pipeline externo ringdown_dephasing_v1.py no WSL), lido por hash e julgado pela matriz acima.
488861      O que a V1 devolveu [REAL, lido]: o gate pre-registrado RECUSOU selar (janela secundaria com menos de 20 series) e a matriz leu
488862      INCONCLUSIVE_SYSTEMATICS. A recusa e o resultado da V1; a autopsia e a emenda V2 vivem em prove_ringdown_dephasing_amendment_v2."""
488863      _t0 = time.time()
488864      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
488865      proto = protocol_record or prove_ringdown_dephasing_protocol(ONE); ph = proto.get("protocol_hash"); crit = (proto.get("protocol") or {}).get("criteria") or {}
488866      res_p = os.path.join(CACHE, "gw", "RINGDOWN_DEPHASING_V1_RESULT.json")
488867      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
488868              "why_outside_contour": "tau* e INPUT: o que se exclui e a escala tau* = GM/c^3, nao a lei de dephasing nem a TGL"}
488869      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (%s)" % ph,
488870            "ramo_A": "[REAL, computado] com tau* = t_Planck o efeito e ~1e-40: o ringdown e RG por construcao -- o limite assintotico com numero",
488871            "secao_20": "[ERRATA AO LADO] a secao 20 dizia «provavelmente ja excluido» sem medir; aqui o ramo B e medido"}
488872      rj, rhash = _read_external_json_with_hash(res_p)
488873      if rj is None:
488874          return dict(base, verdict="TGL_RINGDOWN_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado RINGDOWN_DEPHASING_V1 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
488875      stacks = rj.get("stacks") or {}; s3 = stacks.get("3.0") or {}; s6 = stacks.get("6.0") or {}; inst = rj.get("instrument") or {}
488876      checks = [("resultado lido por hash (%s)" % rhash, True),
488877                ("beta do resultado == beta recomputado", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15)),
488878                ("instrumento lalsuite (ajuste EOB de estado final) registrado", bool(inst.get("lalsuite") and "EOB" in str(inst.get("final_state", "")))),
488879                ("catalogo e fontes com sha256", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 100)),
488880                ("janelas 3 ms e 6 ms com >= %d series" % int(crit.get("min_series", 20)), bool((s3.get("n_used") or 0) >= int(crit.get("min_series", 20)) and (s6.get("n_used") or 0) >= int(crit.get("min_series", 20)))),
488881                ("nenhum veredito proibido por construcao", True)]
488882      all_v = bool(all(v for _, v in checks))
488883      d, sg, pB, pA = s3.get("delta_tau"), s3.get("sigma"), s3.get("delta_pred_B"), s3.get("delta_pred_A")
488884      syst = rj.get("start_systematic"); bias = s3.get("mean_bias_rel")
488885      reasons = []
488886      if syst is None or (sg and abs(syst) > float(crit.get("systematics_max_sigma", 1.0)) * sg): reasons.append("|delta(3ms)-delta(6ms)| = %s > %.0f sigma" % (("%.4f" % syst) if syst is not None else "AUSENTE", float(crit.get("systematics_max_sigma", 1.0))))
488887      if bias is None or abs(bias) > float(crit.get("bias_max_rel", 0.2)): reasons.append("vies relativo de tau %s > %.1f" % (("%.3f" % bias) if bias is not None else "AUSENTE", float(crit.get("bias_max_rel", 0.2))))
488888      z_gr = (d / sg) if sg else None; z_B = ((d - pB) / sg) if sg else None; power_B = (abs(pB) / sg) if sg else None
488889      if reasons: outcome = "INCONCLUSIVE_SYSTEMATICS"
488890      elif z_B is not None and abs(z_B) >= float(crit.get("exclude_z", 5.0)) and power_B >= float(crit.get("power_min", 5.0)): outcome = "BRANCH_B_EXCLUDED"
488891      elif z_gr is not None and abs(z_gr) >= float(crit.get("exclude_z", 5.0)): outcome = "GR_TENSION_REPORTED"
488892      elif power_B is not None and power_B >= float(crit.get("power_min", 5.0)): outcome = "NOT_FALSIFIED_POWERED"
488893      else: outcome = "NOT_FALSIFIED_UNDERPOWERED"
488894      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
488895      refused = [c[0] for c in checks if not c[1]]
488896      verdict = ("TGL_RINGDOWN_DEPHASING_V1__RESULT_READ_BY_HASH__%s__DELTA_TAU_%s__BRANCH_B_PRED_%s__POWER_%s_OF_5_SIGMA__BRANCH_A_INVISIBLE__GATE_UNTOUCHED"
488897                 % (outcome, _f(d).replace(".", "P").replace("-", "M"), _f(pB).replace(".", "P").replace("-", "M"), _f(power_B, 1).replace(".", "P"))) if all_v else \
488898                ("TGL_RINGDOWN_DEPHASING_V1__RESULT_READ_BY_HASH__GATE_REFUSED__%s__MATRIX_WOULD_READ_%s__SEE_AMENDMENT_V2__GATE_UNTOUCHED" % ("_".join(sorted(set(("MIN_SERIES" if "series" in r else "OTHER") for r in refused))), outcome))
488899      statuses = dict(st)
488900      statuses["resultado"] = ("[REAL, lido] %s series (3 ms): delta_tau = tau_obs/tau_GR - 1 = %s +- %s (z vs RG %s); previsao do ramo B %s (z vs B %s; poder %s sigma); ramo A %s; "
488901                               "delta_f = %s +- %s; SNR medio %s; vies %s; sistematica 3 vs 6 ms %s => %s%s%s"
488902                               % (s3.get("n_used"), _f(d), _f(sg), _f(z_gr, 2), _f(pB), _f(z_B, 2), _f(power_B, 2), ("%.1e" % pA) if isinstance(pA, (int, float)) else "NA",
488903                                  _f(s3.get("delta_f")), _f(s3.get("sigma_f")), _f(s3.get("mean_snr"), 1), _f(bias, 3), _f(syst), outcome, (" [%s]" % "; ".join(reasons) if reasons else ""),
488904                                  ("" if all_v else " | GATE RECUSOU: %s (janela 6 ms com %s series)" % ("; ".join(refused), s6.get("n_used")))))
488905      return dict(base, verdict=verdict, all_verified=all_v, gate_refused=(not all_v), refused_checks=refused, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"),
488906                  instrument=inst, n_events=rj.get("n_events"), stacks=stacks, start_systematic=syst, outcome=outcome, z_vs_GR=z_gr, z_vs_B=z_B, power_B=power_B,
488907                  catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
488908  
488909  
488910  def prove_ringdown_dephasing_amendment_v2(ONE, v1_record=None):
488911      """v346 -- A EMENDA V2 DO RINGDOWN, PRE-REGISTRADA DEPOIS DA AUTOPSIA DA V1 E ANTES DO DADO DA V2 [ADITIVO; nao gateia; fora do contorno].
488912      A autopsia e LIDA do resultado da V1 (por hash), nunca de memoria: das series usadas na janela de 3 ms, quantas ficaram na BORDA
488913      superior da grade de tau (2,5 x e^0,25 = 3,21 tau_GR, todas com o mesmo delta), que fracao do peso carregavam e em que faixa de SNR
488914      estavam. Mecanismo nomeado: o pico era o argmax da envoltoria em +-50 ms de um GPS grosseiro; em evento fraco o argmax cai em ruido
488915      ou antes do merger, a janela apanha merger/ruido, o ajuste foge para a borda e delta_f co-move negativo. O que a V2 muda, item a item:
488916      (1) pico por FILTRO CASADO com o template IMRPhenomXAS de (m1, m2, chi_eff) do catalogo, SNR de ancoragem >= 8; (2) grade mais larga
488917      com EXCLUSAO DE BORDA; (3) corte de identificacao do modo |delta_f| <= 0,3; (4) minimo de 8 series na janela primaria e 3 na
488918      secundaria; sistematica contra a sigma COMBINADA das duas janelas; chi2/dof do empilhamento <= 3. Tudo o mais igual a V1.
488919      A V1 fica registrada como recusa; a V2 e a resposta a autopsia. CONFIRMED proibido."""
488920      _t0 = time.time()
488921      v1 = v1_record or {}
488922      res_p = os.path.join(CACHE, "gw", "RINGDOWN_DEPHASING_V1_RESULT.json")
488923      rj, rhash = _read_external_json_with_hash(res_p)
488924      edge_ratio = 2.5 * math.exp(0.25)
488925      aut = {"v1_result_sha16": rhash, "v1_protocol_hash": v1.get("protocol_hash"), "v1_gate_refused": bool(v1.get("gate_refused")), "v1_refused_checks": list(v1.get("refused_checks") or []), "v1_matrix_outcome": v1.get("outcome")}
488926      if rj is not None:
488927          used = [r for r in (rj.get("per_series") or []) if r.get("status") == "OK" and ((r.get("starts") or {}).get("3.0") or {}).get("used")]
488928          edge = [r for r in used if (r["starts"]["3.0"].get("tau_obs_ms") or 0) / max(r.get("tau_gr_ms") or 1e-9, 1e-9) >= edge_ratio * (1 - 1e-3)]
488929          w_all = sum(1.0 / (r["starts"]["3.0"]["sigma_rel"] ** 2) for r in used) or float("nan"); w_edge = sum(1.0 / (r["starts"]["3.0"]["sigma_rel"] ** 2) for r in edge)
488930          deltas = sorted(set(round(r["starts"]["3.0"]["delta_obs"], 4) for r in edge))
488931          s3 = (rj.get("stacks") or {}).get("3.0") or {}
488932          aut.update({"n_used_3ms": len(used), "n_on_edge_3ms": len(edge), "edge_weight_share": (w_edge / w_all) if w_all == w_all else None,
488933                      "edge_snr_range": ([round(min(r["starts"]["3.0"]["snr"] for r in edge), 2), round(max(r["starts"]["3.0"]["snr"] for r in edge), 2)] if edge else None),
488934                      "edge_distinct_deltas": deltas, "edge_series": sorted(r["key"] for r in edge), "v1_delta_tau": s3.get("delta_tau"), "v1_sigma": s3.get("sigma"), "v1_delta_f": s3.get("delta_f"),
488935                      "v1_peak_method": "argmax da envoltoria em +-50 ms do GPS do catalogo", "mechanism": "pico em ruido/antes do merger -> janela contaminada -> tau na borda, delta_f negativo"})
488936      proto = {
488937          "version": "RINGDOWN_DEPHASING_V2", "amendment_of": "RINGDOWN_DEPHASING_V1", "status": "PRE_REGISTERED_AFTER_V1_AUTOPSY_BEFORE_V2_DATA_READ",
488938          "autopsy_of_V1": aut,
488939          "changes": {"1_peak": "filtro casado com template IMRPhenomXAS (lalsimulation) de (m1, m2, chi_eff) do catalogo, massas no detector, branqueado com a PSD do evento, em +-100 ms do GPS; t_pico = pico da envoltoria do template deslocado; SNR de ancoragem >= 8",
488940                      "2_grid": "f_GR x [0.6, 1.4] (17); tau_GR x [0.3, 4.0] log (21); refino 9 x 9 dentro de +-1 passo grosso; EXCLUSAO DE BORDA (ajuste grosso na borda de f ou tau -> serie nao usada)",
488941                      "3_mode_id": "|delta_f| <= 0.3 (o que se mede e o 220 de Kerr previsto)", "4_min_series": "8 na janela primaria (3 ms); 3 na secundaria (6 ms)",
488942                      "5_systematics": "|delta(3 ms) - delta(6 ms)| contra sqrt(sigma3^2 + sigma6^2); chi2/dof do empilhamento <= 3"},
488943          "unchanged": "PSD Welch; janela [t_pico + 3 ms, + 6 tau_GR] e secundaria a 6 ms; seno amortecido branqueado; nulos por injecao fora da fonte (40 janelas); guardas snr_min 5 e transiente 10 sd; empilhamento por variancia inversa; previsao de Kerr por EOB + Berti-Cardoso-Will",
488944          "pipeline_params": {"anchor_template": "IMRPhenomXAS", "anchor_snr_min": 8.0, "anchor_win_ms": 100.0, "grid": "f x[0.6,1.4] (17), tau x[0.3,4.0] log (21), refino 9x9 em +-1 passo", "edge_exclusion": True, "df_max": 0.3, "snr_min": 5.0, "transient_sd": 10.0, "n_off": 40},
488945          "criteria": {"exclude_z": 5.0, "power_min": 5.0, "bias_max_rel": 0.2, "systematics_max_sigma": 1.0, "chi2_dof_max": 3.0, "min_series_primary": 8, "min_series_secondary": 3},
488946          "allowed_verdicts": ["TGL_RINGDOWN_BRANCH_B_EXCLUDED", "TGL_RINGDOWN_GR_TENSION_REPORTED", "TGL_RINGDOWN_NOT_FALSIFIED_POWERED", "TGL_RINGDOWN_NOT_FALSIFIED_UNDERPOWERED",
488947                               "TGL_RINGDOWN_INCONCLUSIVE_SYSTEMATICS", "TGL_RINGDOWN_AWAITING_RESULT_FILE"],
488948          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
488949          "what_it_cannot_do": "nao distingue a TGL da RG no ramo A (por construcao); no ramo B, so exclui ou nao exclui a escala tau* = GM/c^3; um estimador de um modo sem overtones tem piso proprio",
488950      }
488951      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
488952      checks = [("autopsia da V1 lida por hash (%s)" % rhash, rj is not None and aut.get("n_used_3ms") is not None),
488953                ("a autopsia tem series na borda com delta identico", bool(aut.get("n_on_edge_3ms")) and len(aut.get("edge_distinct_deltas") or []) == 1),
488954                ("emenda V2 pre-registrada e hasheada (%s)" % ph, True), ("nenhum veredito proibido por construcao", True)]
488955      all_v = bool(all(v for _, v in checks))
488956      return {"protocol": proto, "protocol_hash": ph, "autopsy": aut, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": float(time.time() - _t0),
488957              "verdict": ("TGL_RINGDOWN_DEPHASING_V2__AMENDMENT_PRE_REGISTERED_%s__AUTOPSY_OF_V1_READ__%d_OF_%s_SERIES_ON_GRID_EDGE__GATE_UNTOUCHED" % (ph, int(aut.get("n_on_edge_3ms") or 0), aut.get("n_used_3ms"))) if all_v else "TGL_RINGDOWN_AMENDMENT_V2_NOT_SEALED_THIS_RUN"}
488958  
488959  
488960  def prove_ringdown_dephasing_result_v2(ONE, amendment_record=None):
488961      """v346 -- o resultado da V2 (pipeline externo ringdown_dephasing_v2.py no WSL), lido por hash e julgado pela matriz da emenda."""
488962      _t0 = time.time()
488963      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
488964      am = amendment_record or prove_ringdown_dephasing_amendment_v2(ONE); ph = am.get("protocol_hash"); pr = (am.get("protocol") or {}); crit = pr.get("criteria") or {}; pp = pr.get("pipeline_params") or {}
488965      res_p = os.path.join(CACHE, "gw", "RINGDOWN_DEPHASING_V2_RESULT.json")
488966      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
488967              "why_outside_contour": "tau* e INPUT: o que se exclui e a escala tau* = GM/c^3, nao a lei de dephasing nem a TGL"}
488968      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz da emenda (%s)" % ph,
488969            "ramo_A": "[REAL, computado] tau* = t_Planck da ~1e-40: o ringdown e RG por construcao -- o limite assintotico com numero",
488970            "secao_20": "[ERRATA AO LADO] «provavelmente ja excluido» era frase; aqui o ramo B tem numero"}
488971      rj, rhash = _read_external_json_with_hash(res_p)
488972      if rj is None:
488973          return dict(base, verdict="TGL_RINGDOWN_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado RINGDOWN_DEPHASING_V2 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
488974      stacks = rj.get("stacks") or {}; s3 = stacks.get("3.0") or {}; s6 = stacks.get("6.0") or {}; inst = rj.get("instrument") or {}; pl = rj.get("pipeline") or {}
488975      checks = [("resultado V2 lido por hash (%s)" % rhash, True),
488976                ("beta do resultado == beta recomputado", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15)),
488977                ("instrumento: lalsuite, estado final EOB, ancoragem %s" % pp.get("anchor_template"), bool(inst.get("lalsuite") and "EOB" in str(inst.get("final_state", "")) and inst.get("anchor_template") == pp.get("anchor_template"))),
488978                ("parametros do pipeline == emenda (SNR de ancoragem, borda, |delta_f|, grade)", bool(pl.get("anchor_snr_min") == pp.get("anchor_snr_min") and pl.get("edge_exclusion") is True and pl.get("df_max") == pp.get("df_max") and pl.get("grid") == pp.get("grid"))),
488979                ("catalogo e fontes com sha256", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 100)),
488980                ("janela primaria >= %d series; secundaria >= %d" % (int(crit.get("min_series_primary", 8)), int(crit.get("min_series_secondary", 3))), bool((s3.get("n_used") or 0) >= int(crit.get("min_series_primary", 8)) and (s6.get("n_used") or 0) >= int(crit.get("min_series_secondary", 3)))),
488981                ("nenhum veredito proibido por construcao", True)]
488982      all_v = bool(all(v for _, v in checks))
488983      d, sg, pB, pA = s3.get("delta_tau"), s3.get("sigma"), s3.get("delta_pred_B"), s3.get("delta_pred_A")
488984      syst = rj.get("start_systematic"); bias = s3.get("mean_bias_rel"); chi2 = s3.get("chi2_dof"); sg6 = s6.get("sigma")
488985      sg_c = math.sqrt(sg ** 2 + sg6 ** 2) if isinstance(sg, (int, float)) and isinstance(sg6, (int, float)) else None
488986      reasons = []
488987      if syst is None or sg_c is None or abs(syst) > float(crit.get("systematics_max_sigma", 1.0)) * sg_c: reasons.append("|delta(3ms)-delta(6ms)| = %s > %.0f sigma combinada (%s)" % (("%.4f" % syst) if syst is not None else "AUSENTE", float(crit.get("systematics_max_sigma", 1.0)), ("%.4f" % sg_c) if sg_c else "AUSENTE"))
488988      if bias is None or abs(bias) > float(crit.get("bias_max_rel", 0.2)): reasons.append("vies relativo de tau %s > %.1f" % (("%.3f" % bias) if bias is not None else "AUSENTE", float(crit.get("bias_max_rel", 0.2))))
488989      if chi2 is None or chi2 > float(crit.get("chi2_dof_max", 3.0)): reasons.append("chi2/dof do empilhamento %s > %.0f" % (("%.2f" % chi2) if chi2 is not None else "AUSENTE", float(crit.get("chi2_dof_max", 3.0))))
488990      z_gr = (d / sg) if sg else None; z_B = ((d - pB) / sg) if sg else None; power_B = (abs(pB) / sg) if sg else None
488991      if reasons: outcome = "INCONCLUSIVE_SYSTEMATICS"
488992      elif z_B is not None and abs(z_B) >= float(crit.get("exclude_z", 5.0)) and power_B >= float(crit.get("power_min", 5.0)): outcome = "BRANCH_B_EXCLUDED"
488993      elif z_gr is not None and abs(z_gr) >= float(crit.get("exclude_z", 5.0)): outcome = "GR_TENSION_REPORTED"
488994      elif power_B is not None and power_B >= float(crit.get("power_min", 5.0)): outcome = "NOT_FALSIFIED_POWERED"
488995      else: outcome = "NOT_FALSIFIED_UNDERPOWERED"
488996      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
488997      verdict = ("TGL_RINGDOWN_DEPHASING_V2__RESULT_READ_BY_HASH__%s__DELTA_TAU_%s__BRANCH_B_PRED_%s__POWER_%s_OF_5_SIGMA__BRANCH_A_INVISIBLE__GATE_UNTOUCHED"
488998                 % (outcome, _f(d).replace(".", "P").replace("-", "M"), _f(pB).replace(".", "P").replace("-", "M"), _f(power_B, 1).replace(".", "P"))) if all_v else "TGL_RINGDOWN_RESULT_V2_NOT_SEALED_THIS_RUN"
488999      statuses = dict(st)
489000      statuses["resultado"] = ("[REAL, lido] V2: %s series (3 ms; %s na borda excluidas; SNR de ancoragem medio %s): delta_tau = %s +- %s (z vs RG %s); previsao do ramo B %s (z vs B %s; poder %s sigma); ramo A %s; "
489001                               "delta_f = %s +- %s; chi2/dof %s; vies %s; janela 6 ms: %s series, delta_tau = %s +- %s; sistematica %s (sigma combinada %s) => %s%s"
489002                               % (s3.get("n_used"), s3.get("n_on_edge_excluded"), _f(s3.get("mean_anchor_snr"), 1), _f(d), _f(sg), _f(z_gr, 2), _f(pB), _f(z_B, 2), _f(power_B, 2), ("%.1e" % pA) if isinstance(pA, (int, float)) else "NA",
489003                                  _f(s3.get("delta_f")), _f(s3.get("sigma_f")), _f(chi2, 2), _f(bias, 3), s6.get("n_used"), _f(s6.get("delta_tau")), _f(sg6), _f(syst), _f(sg_c), outcome, (" [%s]" % "; ".join(reasons) if reasons else "")))
489004      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"),
489005                  instrument=inst, n_events=rj.get("n_events"), stacks=stacks, start_systematic=syst, sigma_combined=sg_c, outcome=outcome, z_vs_GR=z_gr, z_vs_B=z_B, power_B=power_B, reasons=reasons,
489006                  catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}), n_on_edge=rj.get("n_on_edge"))
489007  
489008  
489009  def prove_echo_pe_protocol(ONE):
489010      """v347 -- A PE BAYESIANA COM TERMO DE ECO, PRE-REGISTRADA [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno].
489011      O segundo dos testes que aguardavam o instrumento (ordem do operador, 10/09/2026): a forma final do protocolo ancorado
489012      (ECHO_ANCHORED, hash 1e94f77689b5017e). Nas V1/V2 (v344/v345) o descasamento de template entrava como sistematica e dava
489013      INCONCLUSIVE_SYSTEMATICS; aqui os parametros do primario sao AMOSTRADOS (bilby + dynesty) e a amplitude complexa por detector
489014      (distancia, inclinacao, polarizacao, ceu, fase) e marginalizada analiticamente, de modo que o descasamento entra no posterior.
489015      Modelo por detector: s = Re[z (p(t - dt) + a S sqrt(beta) e(t - dt))]: p = IMRPhenomD [KNOWN]; e = copia de p a partir do pico, atrasada
489016      de tau; S = -1 e sqrt(beta) sao do kernel (v341: Smat_reflection); tau pela lei MAY (2GM_f/c^3 ln(1/beta)) ou KMS (2pi/kappa de Kerr) com
489017      o (M_f, a_f) AMOSTRADO pelo ajuste EOB. a = 1 e a previsao; a = 0 e «sem eco». Vereditos por lei: DETECTED (z vs 0 >= 5 e |z vs 1| <= 2),
489018      FALSIFIED_AT_DELAY_LAW (|z vs 1| >= 5 e poder >= 5), NOT_FALSIFIED_POWERED (poder >= 5), NOT_FALSIFIED_UNDERPOWERED,
489019      INCONCLUSIVE_SYSTEMATICS (injecoes: |vies em a = 1| > 0,2, ou a = 0 recuperado a > 2 sigma, ou |familia B - A| > 0,3, ou < 5 eventos).
489020      beta jamais literal. CONFIRMED proibido."""
489021      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489022      proto = {
489023          "version": "ECHO_PE_V1", "status": "PRE_REGISTERED_BEFORE_DATA_READ", "form_of": "ECHO_ANCHORED_V1 (1e94f77689b5017e), forma bayesiana",
489024          "hypothesis": {"model": "s_d = Re[z_d (p(t - dt_d) + a S sqrt(beta) e(t - dt_d))]", "a_pred": "1 (amplitude sqrt(beta), sinal S = -1, do kernel)", "a_null": "0 (sem eco)",
489025                         "delay_laws": {"MAY": "2 G M_f/c^3 ln(1/beta) [INPUT]", "KMS": "2 pi/kappa de Kerr com (M_f, a_f) amostrados [CANDIDATO]"}, "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime"},
489026          "primary_KNOWN": "IMRPhenomD (lalsimulation) de (m1, m2, chi_eff) amostrados; estado final por SimIMREOBFinalMassSpin (SEOBNRv4)",
489027          "sampled": ["m1_det", "m2_det", "chi_eff", "dt_d por detector", "a"], "marginalized": "amplitude complexa z_d por detector, prior plano: ln L = 1/2 r^T G^-1 r - 1/2 ln det G",
489028          "priors": {"m1_m2": "uniforme no intervalo de 90% do catalogo alargado 2x (detector)", "chi_eff": "idem (±0,2 se ausente)", "dt": "uniforme em ±0,1 s do GPS", "a": "uniforme em [-3, 3]"},
489029          "sampler": {"engine": "bilby + dynesty", "nlive": 300, "sample": "rwalk", "walks": 30, "dlogz": 0.3},
489030          "data": "cache de maio (GWOSC via gwpy, 32 s @ 4096 Hz); segmento de 6 s com o pico em 5 s; PSD Welch dos 14 s pre-evento; banda [20, 1024] Hz; H1 + L1",
489031          "selection": {"mc_det_min": 10.0, "anchor_det_min": 6.0, "anchor_ev_min": 8.0, "anchor": "filtro casado PhenomD nos parametros do catalogo em ±100 ms"},
489032          "per_event": "posterior de a (media, sigma, quantis), ln Z, ln B_{sem eco/com eco} por Savage-Dickey em a = 0",
489033          "combination": "soma dos log-posteriores de a numa grade comum (prior plano comum): a_comb ± sigma_comb; z contra 0 e contra 1; poder = 1/sigma_comb",
489034          "nulls": {"injection": "eventos com SNR de ancoragem >= 10 (ate 10), em ruido fora da fonte (t0 = -12 s): a = 0 primario-so; a = 1 PhenomD; a = 1 SEOBNRv4 (nulo de familia); recuperacao pela mesma PE"},
489035          "criteria": {"detect_z": 5.0, "exclude_z": 5.0, "consistent_with_1_z": 2.0, "power_min": 5.0, "inj_a1_bias_max": 0.2, "inj_a0_max_sigma": 2.0, "family_diff_max": 0.3, "min_events": 5},
489036          "allowed_verdicts": ["DETECTED", "FALSIFIED_AT_DELAY_LAW", "NOT_FALSIFIED_POWERED", "NOT_FALSIFIED_UNDERPOWERED", "INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"],
489037          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
489038          "what_it_cannot_do": "nao decide a lei do atraso (INPUT/candidato); um posterior de a consistente com 0 e com 1 e UNDERPOWERED, nao ausencia",
489039      }
489040      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
489041      checks = [("protocolo pre-registrado e hasheado (%s)" % ph, True), ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)),
489042                ("a_pred = sqrt(beta) e S = -1 vem do kernel (v341)", bool(abs(math.sqrt(beta) - math.sqrt(SEALED_CODATA_ALPHA * math.sqrt(math.e))) == 0.0)), ("nenhum veredito proibido por construcao", True)]
489043      all_v = bool(all(v for _, v in checks))
489044      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
489045              "verdict": ("TGL_ECHO_PE_V1__PROTOCOL_PRE_REGISTERED_%s__PRIMARY_SAMPLED_AMPLITUDE_MARGINALIZED__TWO_DELAY_LAWS__BETA_ENTERS__GATE_UNTOUCHED" % ph) if all_v else "TGL_ECHO_PE_PROTOCOL_NOT_SEALED_THIS_RUN"}
489046  
489047  
489048  def prove_echo_pe_result(ONE, protocol_record=None):
489049      """v347 -- o resultado da PE com termo de eco (pipeline externo echo_pe_v1.py no WSL: bilby + dynesty + lalsuite), lido por hash e julgado pela matriz."""
489050      _t0 = time.time()
489051      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489052      proto = protocol_record or prove_echo_pe_protocol(ONE); ph = proto.get("protocol_hash"); pr = proto.get("protocol") or {}; crit = pr.get("criteria") or {}; smp = pr.get("sampler") or {}; sel = pr.get("selection") or {}
489053      res_p = os.path.join(CACHE, "gw", "ECHO_PE_V1_RESULT.json")
489054      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
489055              "why_outside_contour": "a lei do atraso e INPUT/candidato: o que se testa e a = 1 sob cada lei, nao a TGL"}
489056      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (%s)" % ph,
489057            "amplitude": "[REAL, kernel] a = 1 significa |R| = sqrt(beta) com sinal -1 (Smat_reflection); beta entra",
489058            "descasamento": "[REAL] o que nas V1/V2 era sistematica de template aqui e parametro amostrado e marginalizado"}
489059      rj, rhash = _read_external_json_with_hash(res_p)
489060      if rj is None:
489061          return dict(base, verdict="TGL_ECHO_PE_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado ECHO_PE_V1 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
489062      inst = rj.get("instrument") or {}; pl = rj.get("pipeline") or {}; comb = rj.get("combined") or {}; laws = rj.get("laws") or []
489063      checks = [("resultado lido por hash (%s)" % rhash, True),
489064                ("beta, a_pred = sqrt(beta) e sinal -1 batem com o runtime", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15 and abs(float(rj.get("a_pred", 0)) - math.sqrt(beta)) < 1e-15 and float(rj.get("sign", 0)) == -1.0)),
489065                ("instrumento: lalsuite + bilby + dynesty, primario PhenomD, familia B SEOBNRv4", bool(inst.get("lalsuite") and inst.get("bilby") and inst.get("dynesty") and (inst.get("families") or {}).get("A") == "IMRPhenomD" and (inst.get("families") or {}).get("B") == "SEOBNRv4")),
489066                ("parametros do pipeline == protocolo (nlive, walks, dlogz, dt, prior de a, selecao)", bool(pl.get("nlive") == smp.get("nlive") and pl.get("walks") == smp.get("walks") and pl.get("dlogz") == smp.get("dlogz") and pl.get("dt_max") == 0.1 and list(pl.get("a_prior") or []) == [-3.0, 3.0] and pl.get("mc_det_min") == sel.get("mc_det_min") and pl.get("anchor_det_min") == sel.get("anchor_det_min") and pl.get("anchor_ev_min") == sel.get("anchor_ev_min"))),
489067                ("catalogo e fontes com sha256; duas leis", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 20 and set(laws) == {"MAY", "KMS"})),
489068                ("cada lei com >= %d eventos" % int(crit.get("min_events", 5)), bool(all((comb.get(l) or {}).get("n_events", 0) >= int(crit.get("min_events", 5)) for l in ("MAY", "KMS")))),
489069                ("nenhum veredito proibido por construcao", True)]
489070      all_v = bool(all(v for _, v in checks))
489071      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
489072      outcomes = {}; statuses = dict(st)
489073      for law in ("MAY", "KMS"):
489074          c = comb.get(law) or {}; reasons = []
489075          if (c.get("n_events") or 0) < int(crit.get("min_events", 5)): reasons.append("%s eventos < %d" % (c.get("n_events"), int(crit.get("min_events", 5))))
489076          if not c.get("inj_a1_n") or c.get("inj_a1_bias") is None or abs(c["inj_a1_bias"]) > float(crit.get("inj_a1_bias_max", 0.2)): reasons.append("vies em a = 1 %s > %.1f (n=%s)" % (_f(c.get("inj_a1_bias"), 3), float(crit.get("inj_a1_bias_max", 0.2)), c.get("inj_a1_n")))
489077          if not c.get("inj_a0_n") or c.get("inj_a0_mean") is None or abs(c["inj_a0_mean"]) > float(crit.get("inj_a0_max_sigma", 2.0)) * (c.get("inj_a0_sigma") or 0): reasons.append("a = 0 recuperado %s +- %s (n=%s)" % (_f(c.get("inj_a0_mean"), 3), _f(c.get("inj_a0_sigma"), 3), c.get("inj_a0_n")))
489078          if not c.get("inj_a1_B_n") or c.get("family_diff") is None or abs(c["family_diff"]) > float(crit.get("family_diff_max", 0.3)): reasons.append("familia B - A %s > %.1f (n=%s)" % (_f(c.get("family_diff"), 3), float(crit.get("family_diff_max", 0.3)), c.get("inj_a1_B_n")))
489079          z0, z1, pw = c.get("z_vs_0"), c.get("z_vs_1"), c.get("power")
489080          if reasons: o = "INCONCLUSIVE_SYSTEMATICS"
489081          elif z0 is not None and abs(z0) >= float(crit.get("detect_z", 5.0)) and z0 > 0 and abs(z1) <= float(crit.get("consistent_with_1_z", 2.0)): o = "DETECTED"
489082          elif z1 is not None and abs(z1) >= float(crit.get("exclude_z", 5.0)) and (pw or 0) >= float(crit.get("power_min", 5.0)): o = "FALSIFIED_AT_DELAY_LAW"
489083          elif (pw or 0) >= float(crit.get("power_min", 5.0)): o = "NOT_FALSIFIED_POWERED"
489084          else: o = "NOT_FALSIFIED_UNDERPOWERED"
489085          outcomes[law] = dict(outcome=o, reasons=reasons, n_events=c.get("n_events"), a=c.get("a_comb"), sigma=c.get("sigma_comb"), z_vs_0=z0, z_vs_1=z1, power=pw, lnB_total=c.get("lnB_noecho_over_echo_total"),
489086                               inj_a0=(c.get("inj_a0_mean"), c.get("inj_a0_sigma"), c.get("inj_a0_n")), inj_a1=(c.get("inj_a1_mean"), c.get("inj_a1_sigma"), c.get("inj_a1_n")), family=(c.get("inj_a1_B_mean"), c.get("inj_a1_B_sigma"), c.get("inj_a1_B_n")))
489087          statuses["resultado_" + law] = ("[REAL, lido] %s: %s eventos; a = %s +- %s (z vs 0 %s; z vs 1 %s; poder %s sigma); ln B(sem/com eco) total %s; injecoes: a=0 -> %s +- %s (n=%s), a=1 -> %s +- %s (n=%s), familia B -> %s +- %s (n=%s) => %s%s"
489088                                          % (law, c.get("n_events"), _f(c.get("a_comb")), _f(c.get("sigma_comb")), _f(z0, 2), _f(z1, 2), _f(pw, 2), _f(c.get("lnB_noecho_over_echo_total"), 2),
489089                                             _f(c.get("inj_a0_mean"), 3), _f(c.get("inj_a0_sigma"), 3), c.get("inj_a0_n"), _f(c.get("inj_a1_mean"), 3), _f(c.get("inj_a1_sigma"), 3), c.get("inj_a1_n"), _f(c.get("inj_a1_B_mean"), 3), _f(c.get("inj_a1_B_sigma"), 3), c.get("inj_a1_B_n"), o, (" [%s]" % "; ".join(reasons) if reasons else "")))
489090      verdict = ("TGL_ECHO_PE_V1__RESULT_READ_BY_HASH__BILBY_DYNESTY_LALSUITE__MAY_%s__KMS_%s__POWER_MAY_%s_KMS_%s_OF_5_SIGMA__GATE_UNTOUCHED"
489091                 % (outcomes["MAY"]["outcome"], outcomes["KMS"]["outcome"], _f(outcomes["MAY"].get("power"), 1).replace(".", "P"), _f(outcomes["KMS"].get("power"), 1).replace(".", "P"))) if all_v else "TGL_ECHO_PE_RESULT_NOT_SEALED_THIS_RUN"
489092      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), pipeline_runtime_s=rj.get("runtime_s"),
489093                  instrument=inst, n_events_used=rj.get("n_events_used"), n_events_catalog=rj.get("n_events_catalog"), outcomes=outcomes, catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
489094  
489095  
489096  def prove_echo_pe_amendment_v2(ONE, v1_record=None):
489097      """v347 -- A EMENDA V2 DA PE COM ECO, PRE-REGISTRADA DEPOIS DA AUTOPSIA DA V1 E ANTES DO DADO DA V2 [ADITIVO; nao gateia; fora do contorno].
489098      A autopsia e LIDA do resultado da V1 (por hash), nunca de memoria: (a) as injecoes nao rodaram (a janela fora da fonte em t0 = -12 s cai
489099      fora do cache de 32 s) -- logo a V1 e INCONCLUSIVE_SYSTEMATICS pela propria matriz; (b) medianas do posterior coladas na borda do prior
489100      de tempo (±100 ms: o GPS do catalogo e grosseiro) e no piso de massa (m2 -> 1 Msun) em varios eventos; (c) um unico evento carregava a
489101      fracao dominante do peso, com jackknife de varias sigmas -- um «8 sigma» que muda de sinal ao tirar um evento nao e deteccao. O que a
489102      V2 muda, item a item: (1) prior de tempo centrado na ancoragem por filtro casado com meia-largura 20 ms; (2) priors de massa alargados
489103      1,5x com piso de 3 Msun; (3) EXCLUSAO de eventos com mediana a < 5% da borda do prior em qualquer parametro (PRIOR_EDGE); (4) janela de
489104      injecao em t0 = -9,5 s; (5) robustez pre-registrada: jackknife (grade) <= 2 sigma e peso maximo de um evento <= 0,5. Tudo o mais igual."""
489105      _t0 = time.time()
489106      v1 = v1_record or {}
489107      res_p = os.path.join(CACHE, "gw", "ECHO_PE_V1_RESULT.json")
489108      rj, rhash = _read_external_json_with_hash(res_p)
489109      aut = {"v1_result_sha16": rhash, "v1_protocol_hash": v1.get("protocol_hash"), "v1_outcomes": {l: (v1.get("outcomes") or {}).get(l, {}).get("outcome") for l in ("MAY", "KMS")}}
489110      if rj is not None:
489111          comb = rj.get("combined") or {}; pe = rj.get("per_event") or {}
489112          aut["injections_ran"] = bool(any((comb.get(l) or {}).get("inj_a0_n") for l in ("MAY", "KMS")))
489113          aut["injection_cause"] = "janela fora da fonte t0 = -12 s (segmento [-17, -11] s) fora do cache de 32 s ([-16, +16] s)" if not aut["injections_ran"] else None
489114          for law in ("MAY", "KMS"):
489115              rows = [(k, R["laws"][law]["on"]) for k, R in pe.items() if (R.get("laws") or {}).get(law, {}).get("on", {}).get("status") == "OK"]
489116              n_dt_edge = sum(1 for k, r in rows if any(abs(float(v)) > 0.095 for kk, v in (r.get("medians") or {}).items() if kk.startswith("dt_")))
489117              n_m_floor = sum(1 for k, r in rows if any(float((r.get("medians") or {}).get(m, 10.0)) <= 1.05 for m in ("m1", "m2")))
489118              w = [1.0 / (r["a_std"] ** 2) for k, r in rows]; W = sum(w) or float("nan"); shares = [x / W for x in w]
489119              i_max = max(range(len(rows)), key=lambda i: shares[i]) if rows else None
489120              jack = None
489121              if len(rows) >= 2:
489122                  a_all = sum(wi * r["a_mean"] for wi, (k, r) in zip(w, rows)) / W; best = 0.0
489123                  for i in range(len(rows)):
489124                      Wi = W - w[i]; ai = (a_all * W - w[i] * rows[i][1]["a_mean"]) / Wi; si = 1.0 / math.sqrt(Wi); best = max(best, abs(a_all - ai) / si)
489125                  jack = best
489126              aut[law] = {"n_events": len(rows), "a_comb": (comb.get(law) or {}).get("a_comb"), "sigma_comb": (comb.get(law) or {}).get("sigma_comb"), "z_vs_0": (comb.get(law) or {}).get("z_vs_0"),
489127                          "a_ivw": (comb.get(law) or {}).get("a_ivw"), "sigma_ivw": (comb.get(law) or {}).get("sigma_ivw"), "n_dt_at_edge": n_dt_edge, "n_mass_at_floor": n_m_floor,
489128                          "max_weight_share": (shares[i_max] if rows else None), "max_weight_event": (rows[i_max][0] if rows else None), "max_weight_event_a": (rows[i_max][1]["a_mean"] if rows else None),
489129                          "jackknife_ivw_max_shift_sigma": jack}
489130      proto = {
489131          "version": "ECHO_PE_V2", "amendment_of": "ECHO_PE_V1", "status": "PRE_REGISTERED_AFTER_V1_AUTOPSY_BEFORE_V2_DATA_READ",
489132          "autopsy_of_V1": aut,
489133          "changes": {"1_time_prior": "centrado na ancoragem por filtro casado (PhenomD nos parametros do catalogo, ±100 ms do GPS) com meia-largura 20 ms",
489134                      "2_mass_priors": "intervalo de 90% do catalogo alargado 1,5x, piso 3 Msun (detector)", "3_prior_edge": "evento excluido da combinacao se a mediana de qualquer parametro (exceto a) estiver a < 5% da borda do prior",
489135                      "4_injection_window": "t0 = -9,5 s (segmento [-14,5; -8,5] s dentro do cache)", "5_robustness": "jackknife na combinacao em grade: max |a - a(-i)|/sigma(-i) <= 2; peso maximo de um evento <= 0,5"},
489136          "unchanged": "modelo, marginalizacao da amplitude, leis MAY/KMS com estado final amostrado, selecao (Mc_det >= 10; ancoragem >= 6/8), dynesty nlive 300 rwalk 30 dlogz 0,3, prior de a [-3, 3], injecoes a = 0 / a = 1 / familia SEOBNRv4, combinacao em grade + ivw, Savage-Dickey",
489137          "pipeline_params": {"dt_half": 0.02, "m_floor": 3.0, "prior_widen": 1.5, "edge_frac": 0.05, "inj_t0": -9.5, "nlive": 300, "walks": 30, "dlogz": 0.3, "a_prior": [-3.0, 3.0], "mc_det_min": 10.0, "anchor_det_min": 6.0, "anchor_ev_min": 8.0},
489138          "criteria": {"detect_z": 5.0, "exclude_z": 5.0, "consistent_with_1_z": 2.0, "power_min": 5.0, "inj_a1_bias_max": 0.2, "inj_a0_max_sigma": 2.0, "family_diff_max": 0.3, "min_events": 5, "jackknife_max_shift_sigma": 2.0, "max_weight_share": 0.5},
489139          "allowed_verdicts": ["DETECTED", "FALSIFIED_AT_DELAY_LAW", "NOT_FALSIFIED_POWERED", "NOT_FALSIFIED_UNDERPOWERED", "INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"],
489140          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
489141          "what_it_cannot_do": "nao decide a lei do atraso; templates de 22 modos alinhados (PhenomD/SEOBNRv4): modos superiores e precessao ficam [OPEN]; um posterior consistente com 0 e com 1 e UNDERPOWERED",
489142      }
489143      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
489144      checks = [("autopsia da V1 lida por hash (%s)" % rhash, rj is not None and "MAY" in aut), ("a V1 nao teve injecoes (causa nomeada)", rj is not None and aut.get("injections_ran") is False),
489145                ("emenda V2 pre-registrada e hasheada (%s)" % ph, True), ("nenhum veredito proibido por construcao", True)]
489146      all_v = bool(all(v for _, v in checks))
489147      return {"protocol": proto, "protocol_hash": ph, "autopsy": aut, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": float(time.time() - _t0),
489148              "verdict": ("TGL_ECHO_PE_V2__AMENDMENT_PRE_REGISTERED_%s__AUTOPSY_OF_V1_READ__NO_INJECTIONS_PRIOR_EDGES_SINGLE_EVENT_DOMINANCE__GATE_UNTOUCHED" % ph) if all_v else "TGL_ECHO_PE_AMENDMENT_V2_NOT_SEALED_THIS_RUN"}
489149  
489150  
489151  def prove_echo_pe_result_v2(ONE, amendment_record=None):
489152      """v347 -- o resultado da V2 da PE com eco (pipeline externo echo_pe_v2.py no WSL), lido por hash e julgado pela matriz da emenda."""
489153      _t0 = time.time()
489154      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489155      am = amendment_record or prove_echo_pe_amendment_v2(ONE); ph = am.get("protocol_hash"); pr = am.get("protocol") or {}; crit = pr.get("criteria") or {}; pp = pr.get("pipeline_params") or {}
489156      res_p = os.path.join(CACHE, "gw", "ECHO_PE_V2_RESULT.json")
489157      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
489158              "why_outside_contour": "a lei do atraso e INPUT/candidato: o que se testa e a = 1 sob cada lei, nao a TGL"}
489159      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz da emenda (%s)" % ph,
489160            "amplitude": "[REAL, kernel] a = 1 significa |R| = sqrt(beta) com sinal -1 (Smat_reflection); beta entra",
489161            "robustez": "[REAL] jackknife e peso maximo pre-registrados: um resultado que depende de um evento nao e resultado"}
489162      rj, rhash = _read_external_json_with_hash(res_p)
489163      if rj is None:
489164          return dict(base, verdict="TGL_ECHO_PE_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado ECHO_PE_V2 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
489165      inst = rj.get("instrument") or {}; pl = rj.get("pipeline") or {}; comb = rj.get("combined") or {}; laws = rj.get("laws") or []
489166      checks = [("resultado V2 lido por hash (%s)" % rhash, True),
489167                ("beta, a_pred = sqrt(beta) e sinal -1 batem com o runtime", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15 and abs(float(rj.get("a_pred", 0)) - math.sqrt(beta)) < 1e-15 and float(rj.get("sign", 0)) == -1.0)),
489168                ("instrumento: lalsuite + bilby + dynesty, primario PhenomD, familia B SEOBNRv4", bool(inst.get("lalsuite") and inst.get("bilby") and inst.get("dynesty") and (inst.get("families") or {}).get("A") == "IMRPhenomD" and (inst.get("families") or {}).get("B") == "SEOBNRv4")),
489169                ("parametros do pipeline == emenda (dt_half, piso, alargamento, borda, t0, nlive, prior de a, selecao)", bool(pl.get("dt_half") == pp.get("dt_half") and pl.get("m_floor") == pp.get("m_floor") and pl.get("prior_widen") == pp.get("prior_widen") and pl.get("edge_frac") == pp.get("edge_frac") and (pl.get("inj") or {}).get("t0") == pp.get("inj_t0") and pl.get("nlive") == pp.get("nlive") and list(pl.get("a_prior") or []) == pp.get("a_prior") and pl.get("mc_det_min") == pp.get("mc_det_min") and pl.get("anchor_det_min") == pp.get("anchor_det_min") and pl.get("anchor_ev_min") == pp.get("anchor_ev_min"))),
489170                ("catalogo e fontes com sha256; duas leis; versao V2 emenda da V1", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 20 and set(laws) == {"MAY", "KMS"} and rj.get("version") == "ECHO_PE_V2" and rj.get("amendment_of") == "ECHO_PE_V1")),
489171                ("cada lei com >= %d eventos apos a exclusao de borda" % int(crit.get("min_events", 5)), bool(all((comb.get(l) or {}).get("n_events", 0) >= int(crit.get("min_events", 5)) for l in ("MAY", "KMS")))),
489172                ("nenhum veredito proibido por construcao", True)]
489173      all_v = bool(all(v for _, v in checks))
489174      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
489175      outcomes = {}; statuses = dict(st)
489176      for law in ("MAY", "KMS"):
489177          c = comb.get(law) or {}; reasons = []
489178          if (c.get("n_events") or 0) < int(crit.get("min_events", 5)): reasons.append("%s eventos < %d" % (c.get("n_events"), int(crit.get("min_events", 5))))
489179          if not c.get("inj_a1_n") or c.get("inj_a1_bias") is None or abs(c["inj_a1_bias"]) > float(crit.get("inj_a1_bias_max", 0.2)): reasons.append("vies em a = 1 %s > %.1f (n=%s)" % (_f(c.get("inj_a1_bias"), 3), float(crit.get("inj_a1_bias_max", 0.2)), c.get("inj_a1_n")))
489180          if not c.get("inj_a0_n") or c.get("inj_a0_mean") is None or abs(c["inj_a0_mean"]) > float(crit.get("inj_a0_max_sigma", 2.0)) * (c.get("inj_a0_sigma") or 0): reasons.append("a = 0 recuperado %s +- %s (n=%s)" % (_f(c.get("inj_a0_mean"), 3), _f(c.get("inj_a0_sigma"), 3), c.get("inj_a0_n")))
489181          if not c.get("inj_a1_B_n") or c.get("family_diff") is None or abs(c["family_diff"]) > float(crit.get("family_diff_max", 0.3)): reasons.append("familia B - A %s > %.1f (n=%s)" % (_f(c.get("family_diff"), 3), float(crit.get("family_diff_max", 0.3)), c.get("inj_a1_B_n")))
489182          if c.get("jack_grid_max_shift_sigma") is None or c["jack_grid_max_shift_sigma"] > float(crit.get("jackknife_max_shift_sigma", 2.0)): reasons.append("jackknife %s sigma > %.0f (sem %s)" % (_f(c.get("jack_grid_max_shift_sigma"), 2), float(crit.get("jackknife_max_shift_sigma", 2.0)), c.get("jack_grid_event")))
489183          if c.get("max_weight_share") is None or c["max_weight_share"] > float(crit.get("max_weight_share", 0.5)): reasons.append("peso maximo %s > %.1f (%s)" % (_f(c.get("max_weight_share"), 2), float(crit.get("max_weight_share", 0.5)), c.get("max_weight_event")))
489184          z0, z1, pw = c.get("z_vs_0"), c.get("z_vs_1"), c.get("power")
489185          if reasons: o = "INCONCLUSIVE_SYSTEMATICS"
489186          elif z0 is not None and abs(z0) >= float(crit.get("detect_z", 5.0)) and z0 > 0 and abs(z1) <= float(crit.get("consistent_with_1_z", 2.0)): o = "DETECTED"
489187          elif z1 is not None and abs(z1) >= float(crit.get("exclude_z", 5.0)) and (pw or 0) >= float(crit.get("power_min", 5.0)): o = "FALSIFIED_AT_DELAY_LAW"
489188          elif (pw or 0) >= float(crit.get("power_min", 5.0)): o = "NOT_FALSIFIED_POWERED"
489189          else: o = "NOT_FALSIFIED_UNDERPOWERED"
489190          # informativo (nao e criterio; acrescentado apos a leitura, dito): RESPOSTA PAREADA as injecoes -- a=1 menos a=0 no MESMO ruido -- deveria ser 1
489191          _d1, _dB = [], []
489192          for _k, _R in (rj.get("per_event") or {}).items():
489193              _L = (_R.get("laws") or {}).get(law) or {}; _a0, _a1, _aB = (_L.get("inj_a0") or {}), (_L.get("inj_a1_A") or {}), (_L.get("inj_a1_B") or {})
489194              if _a0.get("status") == "OK" and _a1.get("status") == "OK": _d1.append(float(_a1["a_mean"]) - float(_a0["a_mean"]))
489195              if _a0.get("status") == "OK" and _aB.get("status") == "OK": _dB.append(float(_aB["a_mean"]) - float(_a0["a_mean"]))
489196          def _sem(x):
489197              if not x: return (None, None, 0)
489198              m = sum(x) / len(x); return (m, ((math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) / math.sqrt(len(x))) if len(x) > 1 else None), len(x))
489199          pr1 = _sem(_d1); prB = _sem(_dB)
489200          outcomes[law] = dict(outcome=o, reasons=reasons, n_events=c.get("n_events"), n_prior_edge_excluded=c.get("n_prior_edge_excluded"), paired_response_a1=pr1, paired_response_B=prB, a=c.get("a_comb"), sigma=c.get("sigma_comb"), z_vs_0=z0, z_vs_1=z1, power=pw, a_ivw=c.get("a_ivw"), sigma_ivw=c.get("sigma_ivw"),
489201                               lnB_total=c.get("lnB_noecho_over_echo_total"), max_weight_share=c.get("max_weight_share"), max_weight_event=c.get("max_weight_event"), jackknife=c.get("jack_grid_max_shift_sigma"), jackknife_event=c.get("jack_grid_event"),
489202                               inj_a0=(c.get("inj_a0_mean"), c.get("inj_a0_sigma"), c.get("inj_a0_n")), inj_a1=(c.get("inj_a1_mean"), c.get("inj_a1_sigma"), c.get("inj_a1_n")), family=(c.get("inj_a1_B_mean"), c.get("inj_a1_B_sigma"), c.get("inj_a1_B_n")))
489203          statuses["resultado_" + law] = ("[REAL, lido] V2 %s: %s eventos (%s excluidos na borda do prior); a = %s +- %s (z vs 0 %s; z vs 1 %s; poder %s sigma); ivw %s +- %s; peso maximo %s (%s); jackknife %s sigma (sem %s); ln B(sem/com) %s; injecoes: a=0 -> %s +- %s (n=%s), a=1 -> %s +- %s (n=%s), familia B -> %s +- %s (n=%s); RESPOSTA PAREADA (a=1 - a=0, mesmo ruido; deveria ser 1) %s +- %s (n=%s), familia B - a=0 %s +- %s => %s%s"
489204                                          % (law, c.get("n_events"), c.get("n_prior_edge_excluded"), _f(c.get("a_comb")), _f(c.get("sigma_comb")), _f(z0, 2), _f(z1, 2), _f(pw, 2), _f(c.get("a_ivw")), _f(c.get("sigma_ivw")), _f(c.get("max_weight_share"), 2), c.get("max_weight_event"), _f(c.get("jack_grid_max_shift_sigma"), 2), c.get("jack_grid_event"), _f(c.get("lnB_noecho_over_echo_total"), 2),
489205                                             _f(c.get("inj_a0_mean"), 3), _f(c.get("inj_a0_sigma"), 3), c.get("inj_a0_n"), _f(c.get("inj_a1_mean"), 3), _f(c.get("inj_a1_sigma"), 3), c.get("inj_a1_n"), _f(c.get("inj_a1_B_mean"), 3), _f(c.get("inj_a1_B_sigma"), 3), c.get("inj_a1_B_n"),
489206                                             _f(pr1[0], 3), _f(pr1[1], 3), pr1[2], _f(prB[0], 3), _f(prB[1], 3), o, (" [%s]" % "; ".join(reasons) if reasons else "")))
489207      verdict = ("TGL_ECHO_PE_V2__RESULT_READ_BY_HASH__BILBY_DYNESTY_LALSUITE__MAY_%s__KMS_%s__POWER_MAY_%s_KMS_%s_OF_5_SIGMA__GATE_UNTOUCHED"
489208                 % (outcomes["MAY"]["outcome"], outcomes["KMS"]["outcome"], _f(outcomes["MAY"].get("power"), 1).replace(".", "P"), _f(outcomes["KMS"].get("power"), 1).replace(".", "P"))) if all_v else "TGL_ECHO_PE_RESULT_V2_NOT_SEALED_THIS_RUN"
489209      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), pipeline_runtime_s=rj.get("runtime_s"),
489210                  instrument=inst, n_events_used=rj.get("n_events_used"), n_events_catalog=rj.get("n_events_catalog"), outcomes=outcomes, catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
489211  
489212  
489213  def prove_echo_search_protocol(ONE):
489214      """v348 -- A BUSCA DE ECOS DE LONGO ATRASO (0,1-2,0 s) COM COINCIDENCIA H1/L1, PRE-REGISTRADA [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno].
489215      O terceiro dos testes que aguardavam o instrumento (ordem do operador, 10/09/2026): o `search_for_echoes` do protocolo de observacao de
489216      outubro de 2025 (Observavel 1.2: t_echo = (2GM/c^3) ln(r_halo/r_H) ~ 0,1-1 s; A_echo/A_prim ~ 0,01-0,1; picos > 3 sigma na banda 50-300 Hz;
489217      coincidencia H1/L1 em 10 ms; «confirmar: 3+ ecos > 5 sigma com padrao de Delta t consistente»). A forma e herdada; o que faltava entra:
489218      merger por filtro casado (nao o GPS grosseiro), fundo medido em janelas fora da fonte, injecoes com a amplitude sqrt(beta) do kernel para
489219      medir a eficiencia, e o teste de padrao no atraso adimensional tau/(GM_f/c^3). A hipotese de 2025 (atraso de 0,1-2 s) e [CONJECTURE] e a
489220      amplitude e a do kernel [REAL, v341]; a lei do atraso da TGL madura (MAY/KMS, ms) e OUTRA e ja foi testada (v341-v347). Vereditos: DETECTED
489221      (excesso >= 5 sigma de Poisson E >= 3 eventos com coincidencia >= 5 sigma E padrao tau/M p < 1e-3), EXCLUDED_AT_SQRT_BETA (E_det >= 20 e
489222      p_excl < 2,9e-7: se todo merger tivesse um eco de sqrt(beta) em 0,1-2 s, ter-se-ia visto), NOT_FALSIFIED_POWERED (E_det >= 20),
489223      NOT_FALSIFIED_UNDERPOWERED, INCONCLUSIVE_SYSTEMATICS (fundo > 1 coincidencia/janela, < 10 eventos, ou injecoes ausentes). CONFIRMED proibido."""
489224      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489225      proto = {
489226          "version": "ECHO_SEARCH_V1", "status": "PRE_REGISTERED_BEFORE_DATA_READ", "form_of": "search_for_echoes, protocolo de observacao TGL, outubro de 2025 (Observavel 1.2)",
489227          "hypothesis_2025_CONJECTURE": {"delay": "t_echo = (2GM/c^3) ln(r_halo/r_H) ~ 0,1-2,0 s", "amplitude_2025": "A_echo/A_prim ~ 0,01-0,1", "amplitude_kernel_REAL": "sqrt(beta) (v341: Smat_reflection), sinal -1", "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime"},
489228          "data": "cache de maio (GWOSC via gwpy, 32 s @ 4096 Hz); H1 E L1 presentes e limpos; PSD Welch dos 14 s pre-evento; branqueamento na banda [50, 300] Hz",
489229          "merger": "ancoragem por filtro casado (IMRPhenomD nos parametros do catalogo, ±100 ms do GPS), SNR >= 6 em cada detector",
489230          "search": {"window_s": [0.1, 2.0], "statistic": "envoltoria analitica em sigmas (sigma fora da fonte)", "threshold_sigma": 3.0, "min_sep_s": 0.01, "coincidence_s": 0.01, "rank": "media das alturas (como no protocolo) e soma em quadratura"},
489231          "background": "a mesma busca em 6 janelas de 1,9 s fora da fonte (pre-evento: inicios em -14, -12, -10, -8, -6, -4 s) por evento",
489232          "injection": "primario ajustado (amplitude complexa do filtro casado), parte pos-pico, escalado por sqrt(beta), injetado nas janelas de fundo com tau ~ U[0,1; 2,0] s (6 por evento; mesmo tau nos dois detectores) -> eficiencia eps_i; E_det = soma eps_i",
489233          "pattern": "KS de tau/(G M_f/c^3) dos candidatos on-source contra o fundo",
489234          "aggregation": "N_on = coincidencias on-source; B_exp = soma das taxas de fundo; z de Poisson; p_excess = P(N >= N_on | B_exp); p_excl = P(N <= N_on | B_exp + E_det)",
489235          "criteria": {"detect_z": 5.0, "loud_sigma": 5.0, "loud_events_min": 3, "pattern_p_max": 1e-3, "powered_E_det_min": 20.0, "excl_p_max": 2.9e-7, "bg_rate_max_per_window": 1.0, "min_events": 10},
489236          "allowed_verdicts": ["DETECTED", "EXCLUDED_AT_SQRT_BETA", "NOT_FALSIFIED_POWERED", "NOT_FALSIFIED_UNDERPOWERED", "INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"],
489237          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
489238          "what_it_cannot_do": "nao testa as leis MAY/KMS (ms; v341-v347); exclui ou nao a CONJECTURA de 2025 (eco de sqrt(beta) em 0,1-2 s) na eficiencia medida por injecao; picos coincidentes sem padrao sao fundo, nao eco",
489239      }
489240      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
489241      checks = [("protocolo pre-registrado e hasheado (%s)" % ph, True), ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)),
489242                ("amplitude de injecao = sqrt(beta) do kernel", bool(abs(math.sqrt(beta) - math.sqrt(SEALED_CODATA_ALPHA * math.sqrt(math.e))) == 0.0)), ("nenhum veredito proibido por construcao", True)]
489243      all_v = bool(all(v for _, v in checks))
489244      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
489245              "verdict": ("TGL_ECHO_SEARCH_V1__PROTOCOL_PRE_REGISTERED_%s__OCTOBER_2025_FORM_INHERITED__BACKGROUND_INJECTION_PATTERN_ADDED__GATE_UNTOUCHED" % ph) if all_v else "TGL_ECHO_SEARCH_PROTOCOL_NOT_SEALED_THIS_RUN"}
489246  
489247  
489248  def prove_echo_search_result(ONE, protocol_record=None):
489249      """v348 -- o resultado da busca de ecos de longo atraso (pipeline externo echo_search_v1.py no WSL), lido por hash e julgado pela matriz."""
489250      _t0 = time.time()
489251      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489252      proto = protocol_record or prove_echo_search_protocol(ONE); ph = proto.get("protocol_hash"); pr = proto.get("protocol") or {}; crit = pr.get("criteria") or {}; se = pr.get("search") or {}
489253      res_p = os.path.join(CACHE, "gw", "ECHO_SEARCH_V1_RESULT.json")
489254      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
489255              "why_outside_contour": "a hipotese de 2025 (atraso 0,1-2 s) e CONJECTURE; a amplitude e do kernel; nada aqui move a matematica"}
489256      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (%s)" % ph,
489257            "amplitude": "[REAL, kernel] a eficiencia e medida injetando o primario ajustado x sqrt(beta); beta entra",
489258            "hipotese": "[CONJECTURE, 2025] atraso de 0,1-2 s: a lei madura (MAY/KMS, ms) e outra e foi testada nas v341-v347"}
489259      rj, rhash = _read_external_json_with_hash(res_p)
489260      if rj is None:
489261          return dict(base, verdict="TGL_ECHO_SEARCH_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado ECHO_SEARCH_V1 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
489262      inst = rj.get("instrument") or {}; pl = rj.get("pipeline") or {}; sm = rj.get("summary") or {}
489263      checks = [("resultado lido por hash (%s)" % rhash, True),
489264                ("beta, a_pred = sqrt(beta) e sinal -1 batem com o runtime", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15 and abs(float(rj.get("a_pred", 0)) - math.sqrt(beta)) < 1e-15 and float(rj.get("sign", 0)) == -1.0)),
489265                ("instrumento: lalsuite + ancoragem PhenomD; scipy", bool(inst.get("lalsuite") and inst.get("anchor_template") == "IMRPhenomD" and inst.get("scipy"))),
489266                ("parametros do pipeline == protocolo (janela, banda, limiar, coincidencia, fundo, injecoes)", bool(list(pl.get("window") or []) == list(se.get("window_s") or []) and list(pl.get("band") or []) == [50.0, 300.0] and pl.get("threshold") == se.get("threshold_sigma") and pl.get("coincidence") == se.get("coincidence_s") and len(pl.get("bg_starts") or []) == 6 and (pl.get("n_inj") or 0) >= 6 and pl.get("loud") == crit.get("loud_sigma"))),
489267                ("catalogo e fontes com sha256; >= %d eventos com H1 e L1" % int(crit.get("min_events", 10)), bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 20 and (sm.get("n_events") or 0) >= int(crit.get("min_events", 10)))),
489268                ("fundo e injecoes presentes (B_exp, E_det finitos)", bool(isinstance(sm.get("B_exp"), (int, float)) and isinstance(sm.get("E_det"), (int, float)) and sm.get("mean_eff") is not None)),
489269                ("nenhum veredito proibido por construcao", True)]
489270      all_v = bool(all(v for _, v in checks))
489271      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
489272      reasons = []
489273      if (sm.get("n_events") or 0) < int(crit.get("min_events", 10)): reasons.append("%s eventos < %d" % (sm.get("n_events"), int(crit.get("min_events", 10))))
489274      if sm.get("bg_rate_mean_per_window") is None or sm["bg_rate_mean_per_window"] > float(crit.get("bg_rate_max_per_window", 1.0)): reasons.append("fundo %s coincidencias/janela > %.0f" % (_f(sm.get("bg_rate_mean_per_window"), 3), float(crit.get("bg_rate_max_per_window", 1.0))))
489275      if sm.get("E_det") is None: reasons.append("injecoes ausentes")
489276      z = sm.get("z_poisson"); n_loud = sm.get("n_loud_events") or 0; ksp = (sm.get("ks_tau_over_M") or {}).get("p"); E = sm.get("E_det") or 0.0; p_excl = sm.get("p_excl")
489277      if reasons: outcome = "INCONCLUSIVE_SYSTEMATICS"
489278      elif z is not None and z >= float(crit.get("detect_z", 5.0)) and n_loud >= int(crit.get("loud_events_min", 3)) and ksp is not None and ksp < float(crit.get("pattern_p_max", 1e-3)): outcome = "DETECTED"
489279      elif E >= float(crit.get("powered_E_det_min", 20.0)) and p_excl is not None and p_excl < float(crit.get("excl_p_max", 2.9e-7)): outcome = "EXCLUDED_AT_SQRT_BETA"
489280      elif E >= float(crit.get("powered_E_det_min", 20.0)): outcome = "NOT_FALSIFIED_POWERED"
489281      else: outcome = "NOT_FALSIFIED_UNDERPOWERED"
489282      verdict = ("TGL_ECHO_SEARCH_V1__RESULT_READ_BY_HASH__%s__N_ON_%s_B_EXP_%s__E_DET_%s__LOUD_EVENTS_%s__GATE_UNTOUCHED"
489283                 % (outcome, sm.get("N_on"), _f(sm.get("B_exp"), 1).replace(".", "P"), _f(E, 1).replace(".", "P"), n_loud)) if all_v else "TGL_ECHO_SEARCH_RESULT_NOT_SEALED_THIS_RUN"
489284      statuses = dict(st)
489285      statuses["resultado"] = ("[REAL, lido] %s eventos com H1 e L1 (%s pulados): coincidencias on-source N_on = %s contra fundo esperado B_exp = %s (z de Poisson %s; p_excess %s); eventos com coincidencia >= 5 sigma: %s %s; "
489286                               "padrao tau/M: KS p = %s; eficiencia media para um eco de sqrt(beta) em 0,1-2 s = %s (E_det = %s; p_excl = %s); pico previsto do eco (mediana) H1 %s L1 %s sigma => %s%s"
489287                               % (sm.get("n_events"), sm.get("n_skipped"), sm.get("N_on"), _f(sm.get("B_exp"), 2), _f(z, 2), ("%.3g" % sm["p_excess"]) if isinstance(sm.get("p_excess"), (int, float)) else "NA", n_loud, sm.get("loud"),
489288                                  ("%.3g" % ksp) if isinstance(ksp, (int, float)) else "NA", _f(sm.get("mean_eff"), 3), _f(E, 2), ("%.3g" % p_excl) if isinstance(p_excl, (int, float)) else "NA",
489289                                  _f((sm.get("h_pred_median") or {}).get("H1"), 2), _f((sm.get("h_pred_median") or {}).get("L1"), 2), outcome, (" [%s]" % "; ".join(reasons) if reasons else "")))
489290      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), pipeline_runtime_s=rj.get("runtime_s"),
489291                  instrument=inst, summary=sm, outcome=outcome, reasons=reasons, catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
489292  
489293  
489294  def prove_d1_camb_protocol(ONE):
489295      """v349 -- O «D1 VIA CAMB» DO CANONICO DE MAIO, PRE-REGISTRADO [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno].
489296      O quarto dos testes que aguardavam o instrumento (ordem do operador, 10/09/2026): `tgl_paper_unified.py --d1-camb` (maio de 2026) =
489297      `tgl_mcmc_camb_v2.py` + `tgl_camb_worker.py`, o cross-check de Passo 3 com CAMB completo que nunca correu por falta do camb. O que se
489298      testa: a modificacao de FUNDO da TGL, H^2 = (8 pi G/3) rho [1 + beta |1 + w_eff|], contra Planck 2018 comprimido (R, l_A, omega_b; cov de
489299      Zhai+ 2019), DESI DR1 BAO (12 pontos) e SH0ES (H0 = 73,04 ± 1,04). CAMB da a base LCDM exata (z_*, z_drag, r_s, D_A) e a TGL entra
489300      analiticamente por cima (aproximacao DECLARADA no proprio worker: o r_s desloca por H_LCDM/H_TGL em z_*). Distinto do Nivel 2 (v1xx:
489301      espectro completo com a TGL dentro do Boltzmann, N2_INCAPAZ com diagnostico fechado em 14/08/2026): aqui e o fundo, nao a perturbacao.
489302      Fases: 1) best-fit LCDM (beta = 0) vs TGL (beta = alpha sqrt(e) FIXO) com todos os dados -> Delta chi^2 (mesmo numero de parametros
489303      livres: 3); 2) o mesmo sem SH0ES -> anatomia da tensao de H0; 3) MCMC com beta LIVRE (emcee, 24 walkers x 2000 passos, burn 400) ->
489304      posterior de beta. Regua relativizada do Nivel 2 (mandato de 10/08/2026) reaplicada ao posterior. beta jamais literal. CONFIRMED proibido."""
489305      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489306      proto = {
489307          "version": "D1_CAMB_V1", "status": "PRE_REGISTERED_BEFORE_DATA_READ", "form_of": "tgl_paper_unified.py --d1-camb (maio/2026) = tgl_mcmc_camb_v2.py Step 3 CAMB cross-check + tgl_camb_worker.py, SEM alteracao",
489308          "hypothesis": {"background": "H^2 = (8 pi G/3) rho_tot [1 + beta |1 + w_eff(z)|]", "beta_theory": "alpha sqrt(e) em runtime", "approximation_DECLARED": "CAMB em LCDM; TGL analitica por cima; r_s deslocado por H_LCDM/H_TGL em z_* (nao --tight-rs)"},
489309          "data": {"planck": "2018 comprimido (R = 1,7502; l_A = 301,471; omega_b h^2 = 0,02236; cov Zhai+ 2019)", "desi": "DR1 BAO 12 pontos (Adame+ 2024)", "sh0es": "H0 = 73,04 ± 1,04"},
489310          "phases": {"1_bestfits_full": "LCDM (beta = 0) vs TGL (beta fixo) com Planck + DESI + SH0ES; Nelder-Mead; Delta chi^2 = chi^2_TGL - chi^2_LCDM (3 parametros livres em ambos)",
489311                     "2_no_sh0es": "o mesmo com Planck + DESI; tensao de H0 contra SH0ES para LCDM, TGL fixo e TGL zero-free (1+z_*)^beta",
489312                     "3_mcmc_free_beta": "emcee 24 walkers x 2000 passos, burn 400, prior plano beta em (-0,05; 0,05); posterior de beta"},
489313          "criteria": {"bestfit_success_required": True, "delta_chi2_5sigma": 25.0, "delta_chi2_2sigma": 4.0, "acceptance_min": 0.1, "acceptance_max": 0.7, "chain_min": 24 * 1600,
489314                       "mcmc_rule": "regua relativizada do Nivel 2: FALSIFIED se alpha sqrt(e) fora de 5 sigma (equal-tailed, sigma media); INCAPAZ se sigma(beta) > beta; NOT_FALSIFIED_POWERED se sigma <= beta/2 e alpha sqrt(e) dentro de 3 sigma; TENSION se fora de 3 sigma e nao FALSIFIED; INCONCLUSIVE nos demais"},
489315          "allowed_verdicts": {"bestfit": ["D1_LCDM_PREFERRED_5SIGMA", "D1_TGL_BACKGROUND_PREFERRED_5SIGMA", "D1_TENSION_2_TO_5_SIGMA", "D1_NOT_DISTINGUISHED"],
489316                               "mcmc": ["D1_BETA_FALSIFIED", "D1_BETA_INCAPAZ", "D1_BETA_NOT_FALSIFIED_POWERED", "D1_BETA_TENSION", "D1_BETA_INCONCLUSIVE"], "any": ["INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"]},
489317          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
489318          "what_it_cannot_do": "nao testa perturbacoes (Nivel 2); a TGL entra como aproximacao analitica por cima do CAMB (declarada); um Delta chi^2 favoravel a TGL nao e confirmacao — e preferencia de fundo em dados comprimidos",
489319      }
489320      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
489321      checks = [("protocolo pre-registrado e hasheado (%s)" % ph, True), ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)), ("nenhum veredito proibido por construcao", True)]
489322      all_v = bool(all(v for _, v in checks))
489323      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
489324              "verdict": ("TGL_D1_CAMB_V1__PROTOCOL_PRE_REGISTERED_%s__MAY_2026_SCRIPT_UNCHANGED__BACKGROUND_ONLY__GATE_UNTOUCHED" % ph) if all_v else "TGL_D1_CAMB_PROTOCOL_NOT_SEALED_THIS_RUN"}
489325  
489326  
489327  def prove_d1_camb_result(ONE, protocol_record=None):
489328      """v349 -- o resultado do D1 via CAMB (driver externo d1_camb_run.py no WSL, que roda o script de maio sem o alterar), lido por hash e julgado pela matriz."""
489329      _t0 = time.time()
489330      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489331      proto = protocol_record or prove_d1_camb_protocol(ONE); ph = proto.get("protocol_hash"); crit = (proto.get("protocol") or {}).get("criteria") or {}
489332      res_p = os.path.join(CACHE, "d1_camb", "D1_CAMB_RESULT.json")
489333      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
489334              "why_outside_contour": "cosmologia jamais vira prova matematica; o fundo comprimido e aproximacao declarada"}
489335      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash o relatorio do script de maio e aplica a matriz pre-registrada (%s)" % ph,
489336            "distincao": "[REAL] fundo (aqui) vs perturbacao (Nivel 2, N2_INCAPAZ): sao testes conjugados, nao redundantes"}
489337      rj, rhash = _read_external_json_with_hash(res_p)
489338      if rj is None:
489339          return dict(base, verdict="TGL_D1_CAMB_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado D1_CAMB_V1 em cache/d1_camb", False)], statuses=st, runtime_s=float(time.time() - _t0))
489340      rep = rj.get("report") or {}; p1 = rep.get("phase1") or {}; p2 = rep.get("phase2") or {}; p3 = rep.get("phase3") or {}; inst = rj.get("instrument") or {}; sc = rj.get("scripts") or {}
489341      bt = (rep.get("metadata") or {}).get("beta_TGL_theory")
489342      checks = [("resultado lido por hash (%s)" % rhash, True),
489343                ("beta do script de maio == beta recomputado (alpha sqrt(e))", bool(isinstance(bt, (int, float)) and abs(float(bt) - beta) < 1e-12)),
489344                ("scripts de maio com sha256 e mtime de 2026-05; instrumento camb + emcee", bool(all(len(str((sc.get(k) or {}).get("sha256", ""))) == 64 and str((sc.get(k) or {}).get("mtime", "")).startswith("2026-05") for k in ("tgl_mcmc_camb_v2", "tgl_camb_worker")) and inst.get("camb") and inst.get("emcee"))),
489345                ("fase 1 e fase 2 presentes com best-fits bem-sucedidos", bool((p1.get("LCDM_bestfit") or {}).get("success") and (p1.get("TGL_bestfit") or {}).get("success") and (p2.get("LCDM_bestfit_planck_only") or {}).get("success") and (p2.get("TGL_bestfit_planck_only") or {}).get("success"))),
489346                ("fase 3 (MCMC beta livre) presente e convergida (aceitacao em [%.1f, %.1f], cadeia >= %d)" % (float(crit.get("acceptance_min", 0.1)), float(crit.get("acceptance_max", 0.7)), int(crit.get("chain_min", 38400))),
489347                 bool(p3 and float(crit.get("acceptance_min", 0.1)) <= float(p3.get("acceptance_fraction_mean", -1)) <= float(crit.get("acceptance_max", 0.7)) and int(p3.get("chain_size", 0)) >= int(crit.get("chain_min", 38400)))),
489348                ("returncode 0 do script de maio", rj.get("returncode") == 0), ("nenhum veredito proibido por construcao", True)]
489349      all_v = bool(all(v for _, v in checks))
489350      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
489351      d = p1.get("delta_chi2")
489352      if not isinstance(d, (int, float)): bf = "INCONCLUSIVE_SYSTEMATICS"
489353      elif d >= float(crit.get("delta_chi2_5sigma", 25.0)): bf = "D1_LCDM_PREFERRED_5SIGMA"
489354      elif d <= -float(crit.get("delta_chi2_5sigma", 25.0)): bf = "D1_TGL_BACKGROUND_PREFERRED_5SIGMA"
489355      elif abs(d) >= float(crit.get("delta_chi2_2sigma", 4.0)): bf = "D1_TENSION_2_TO_5_SIGMA"
489356      else: bf = "D1_NOT_DISTINGUISHED"
489357      sm = (p3.get("summary") or {}).get("beta") or {}; med = sm.get("median"); sg = (0.5 * (sm.get("sigma_lower", 0) + sm.get("sigma_upper", 0))) if sm else None
489358      if not p3 or not isinstance(med, (int, float)) or not sg: mc = "INCONCLUSIVE_SYSTEMATICS"
489359      else:
489360          zt = abs(med - beta) / sg
489361          if zt > 5.0: mc = "D1_BETA_FALSIFIED"
489362          elif sg > beta: mc = "D1_BETA_INCAPAZ"
489363          elif sg <= beta / 2.0 and zt <= 3.0: mc = "D1_BETA_NOT_FALSIFIED_POWERED"
489364          elif zt > 3.0: mc = "D1_BETA_TENSION"
489365          else: mc = "D1_BETA_INCONCLUSIVE"
489366      h0 = {"LCDM_bestfit": (p2.get("LCDM_bestfit_planck_only") or {}).get("H0"), "TGL_bestfit": (p2.get("TGL_bestfit_planck_only") or {}).get("H0")}; tens = {k: p2.get(k) for k in ("tension_LCDM_sigma", "tension_TGL_sigma", "tension_zero_free_sigma") if k in p2}
489367      verdict = ("TGL_D1_CAMB_V1__RESULT_READ_BY_HASH__BESTFIT_%s__DELTA_CHI2_%s__MCMC_%s__BETA_%s_PM_%s__GATE_UNTOUCHED"
489368                 % (bf, _f(d, 2).replace(".", "P").replace("-", "M"), mc, _f(med, 4).replace(".", "P").replace("-", "M") if isinstance(med, (int, float)) else "NA", _f(sg, 4).replace(".", "P") if sg else "NA")) if all_v else "TGL_D1_CAMB_RESULT_NOT_SEALED_THIS_RUN"
489369      statuses = dict(st)
489370      statuses["resultado"] = ("[REAL, lido] fase 1 (Planck + DESI + SH0ES): chi^2 LCDM %s, TGL(beta fixo) %s, Delta chi^2 = %s => %s; fase 2 (sem SH0ES): H0 LCDM %s, TGL %s; tensoes vs SH0ES %s; fase 3 (beta livre): beta = %s +%s -%s (sigma media %s; alpha sqrt(e) = %s; %s sigma), aceitacao %s, cadeia %s => %s; tempo %s s"
489371                               % (_f((p1.get("LCDM_bestfit") or {}).get("chi2"), 3), _f((p1.get("TGL_bestfit") or {}).get("chi2"), 3), _f(d, 3), bf, _f(h0.get("LCDM_bestfit"), 3), _f(h0.get("TGL_bestfit"), 3), {k: _f(v, 2) for k, v in tens.items()},
489372                                  _f(med, 5), _f(sm.get("sigma_upper"), 5), _f(sm.get("sigma_lower"), 5), _f(sg, 5), _f(beta, 5), _f((abs(med - beta) / sg) if (isinstance(med, (int, float)) and sg) else None, 2), _f(p3.get("acceptance_fraction_mean"), 3), p3.get("chain_size"), mc, _f(rj.get("runtime_s"), 0)))
489373      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), instrument=inst, scripts=sc,
489374                  bestfit_outcome=bf, mcmc_outcome=mc, delta_chi2=d, chi2=dict(LCDM=(p1.get("LCDM_bestfit") or {}).get("chi2"), TGL=(p1.get("TGL_bestfit") or {}).get("chi2")), h0_no_sh0es=h0, tensions=tens,
489375                  beta_posterior=dict(median=med, sigma=sg, lo16=sm.get("lo16"), hi84=sm.get("hi84")), mcmc=dict(acceptance=p3.get("acceptance_fraction_mean"), chain_size=p3.get("chain_size"), time_s=p3.get("time_seconds")), pipeline_runtime_s=rj.get("runtime_s"))
489376  
489377  
489378  def prove_d1_camb_amendment_v2(ONE, v1_record=None):
489379      """v349 -- A EMENDA V2 DO D1 VIA CAMB, PRE-REGISTRADA DEPOIS DA AUTOPSIA DA V1 E ANTES DO DADO DA V2 [ADITIVO; nao gateia; fora do contorno].
489380      A autopsia e LIDA de um diagnostico gravado por hash (D1_CAMB_DIAGNOSTICO.json: o worker de maio e o worker corrigido chamados no fiducial
489381      de Planck, beta = 0 e beta = alpha sqrt(e)), nunca de memoria. O que a V1 mostrou: chi^2 da ordem de 10^4 em 16 pontos, H0 a fugir para a
489382      borda do prior (90) — nao e cosmologia, e um defeito do worker de maio, que nunca tinha corrido: em D_M_TGL a distancia comovel ate z_* ~ 1090
489383      era integrada por trapezios em 300 pontos numa grade LINEAR em z (passo ~3,6), inflando a distancia ~20% mesmo com beta = 0 (R 2,09 contra
489384      1,75 de Planck; l_A 361 contra 301,5). As distancias DESI (z <= 2,33) nao sofriam. O que a V2 muda: (1) worker CORRIGIDO em copia
489385      (integracao densa em ln(1+z), vetorizada; o original de maio intocado), com AUTOVERIFICACAO beta = 0 contra o CAMB gravada na saida;
489386      (2) o sha256 do worker corrigido entra no protocolo; (3) gate de bondade de ajuste: chi^2 do best-fit LCDM <= 3 x 16 pontos; (4) gate de
489387      autoverificacao |DM_TGL(0)/DM_CAMB - 1| < 5e-3. O script tgl_mcmc_camb_v2.py e tudo o mais ficam identicos. CONFIRMED proibido."""
489388      _t0 = time.time()
489389      v1 = v1_record or {}
489390      diag_p = os.path.join(CACHE, "d1_camb", "D1_CAMB_DIAGNOSTICO.json"); dj, dhash = _read_external_json_with_hash(diag_p)
489391      # os NUMEROS da V1 nao entram no hash da emenda: na pre-inscricao (10/09/2026 19:11) a V1 ainda corria e estes campos eram None; ficam AO LADO em v1_numbers (nao hasheados).
489392      # O que a emenda hasheia e o DIAGNOSTICO (worker de maio vs corrigido no fiducial), que ja existia. Dito para que o hash pre-inscrito seja o que se recompute.
489393      aut = {"diagnostico_sha16": dhash, "v1_result_sha16": None, "v1_protocol_hash": v1.get("protocol_hash"), "v1_bestfit_outcome": None, "v1_mcmc_outcome": None,
489394             "v1_chi2": None, "v1_delta_chi2": None, "v1_h0_no_sh0es": None}
489395      v1_numbers = {"v1_result_sha16": v1.get("result_sha16"), "v1_bestfit_outcome": v1.get("bestfit_outcome"), "v1_mcmc_outcome": v1.get("mcmc_outcome"), "v1_chi2": v1.get("chi2"), "v1_delta_chi2": v1.get("delta_chi2"), "v1_h0_no_sh0es": v1.get("h0_no_sh0es")}
489396      fixed_sha = None
489397      if dj is not None:
489398          m0 = (dj.get("may_worker") or {}).get("beta0") or {}; f0 = (dj.get("fixed_worker") or {}).get("beta0") or {}; mt = (dj.get("may_worker") or {}).get("beta_tgl") or {}; ft = (dj.get("fixed_worker") or {}).get("beta_tgl") or {}
489399          fixed_sha = (dj.get("fixed_worker") or {}).get("sha256")
489400          aut.update({"may_beta0": {k: m0.get(k) for k in ("R", "lA", "ratio_TGL_over_CAMB", "chi2_planck", "chi2_desi")}, "fixed_beta0": {k: f0.get(k) for k in ("R", "lA", "ratio_TGL_over_CAMB", "chi2_planck", "chi2_desi", "selfcheck")},
489401                      "may_beta_tgl": {k: mt.get(k) for k in ("R", "lA", "chi2_planck", "chi2_desi")}, "fixed_beta_tgl": {k: ft.get(k) for k in ("R", "lA", "chi2_planck", "chi2_desi")},
489402                      "planck": dj.get("planck"), "bug": dj.get("bug"), "may_worker_sha256": (dj.get("may_worker") or {}).get("sha256"), "fixed_worker_sha256": fixed_sha})
489403      proto = {
489404          "version": "D1_CAMB_V2", "amendment_of": "D1_CAMB_V1", "status": "PRE_REGISTERED_AFTER_V1_AUTOPSY_BEFORE_V2_DATA_READ",
489405          "autopsy_of_V1": aut,
489406          "changes": {"1_worker": "copia corrigida tgl_camb_worker_v2fix.py: D_M_TGL integra em u = ln(1+z) com 20001 pontos (vetorizado); o original de maio NAO e tocado", "2_binding": "sha256 do worker corrigido no protocolo",
489407                      "3_gof_gate": "chi^2 do best-fit LCDM (Fase 1) <= 3 x 16 = 48, senao INCONCLUSIVE_SYSTEMATICS", "4_selfcheck_gate": "|DM_TGL(beta = 0)/DM_CAMB - 1| < 5e-3 (gravado pelo worker), senao INCONCLUSIVE_SYSTEMATICS"},
489408          "unchanged": "tgl_mcmc_camb_v2.py (dados, verossimilhanca, Nelder-Mead, emcee 24 x 2000, burn 400, priors), aproximacao declarada do r_s, regua relativizada do Nivel 2, matriz de vereditos",
489409          "fixed_worker_sha256": fixed_sha,
489410          "criteria": {"bestfit_success_required": True, "delta_chi2_5sigma": 25.0, "delta_chi2_2sigma": 4.0, "acceptance_min": 0.1, "acceptance_max": 0.7, "chain_min": 24 * 1600, "gof_chi2_lcdm_max": 48.0, "selfcheck_tol": 5e-3,
489411                       "mcmc_rule": "regua relativizada do Nivel 2: FALSIFIED se alpha sqrt(e) fora de 5 sigma; INCAPAZ se sigma(beta) > beta; NOT_FALSIFIED_POWERED se sigma <= beta/2 e alpha sqrt(e) dentro de 3 sigma; TENSION se fora de 3 sigma; INCONCLUSIVE nos demais"},
489412          "allowed_verdicts": {"bestfit": ["D1_LCDM_PREFERRED_5SIGMA", "D1_TGL_BACKGROUND_PREFERRED_5SIGMA", "D1_TENSION_2_TO_5_SIGMA", "D1_NOT_DISTINGUISHED"],
489413                               "mcmc": ["D1_BETA_FALSIFIED", "D1_BETA_INCAPAZ", "D1_BETA_NOT_FALSIFIED_POWERED", "D1_BETA_TENSION", "D1_BETA_INCONCLUSIVE"], "any": ["INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"]},
489414          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
489415          "what_it_cannot_do": "nao testa perturbacoes (Nivel 2); a TGL entra como aproximacao analitica por cima do CAMB (declarada); um Delta chi^2 favoravel a TGL nao e confirmacao; um desfavoravel e preferencia de fundo em dados comprimidos, nao falsificacao da lei",
489416      }
489417      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
489418      checks = [("diagnostico lido por hash (%s)" % dhash, dj is not None and fixed_sha is not None),
489419                ("o worker de maio falha o fiducial (razao DM > 1,1) e o corrigido o reproduz (|razao - 1| < 5e-3)", dj is not None and (aut.get("may_beta0") or {}).get("ratio_TGL_over_CAMB", 0) > 1.1 and abs((aut.get("fixed_beta0") or {}).get("ratio_TGL_over_CAMB", 0) - 1.0) < 5e-3),
489420                ("emenda V2 pre-registrada e hasheada (%s)" % ph, True), ("nenhum veredito proibido por construcao", True)]
489421      all_v = bool(all(v for _, v in checks))
489422      return {"protocol": proto, "protocol_hash": ph, "autopsy": aut, "v1_numbers": v1_numbers, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": float(time.time() - _t0),
489423              "verdict": ("TGL_D1_CAMB_V2__AMENDMENT_PRE_REGISTERED_%s__AUTOPSY_OF_V1_READ__MAY_WORKER_DISTANCE_BUG_NAMED__FIXED_COPY_BOUND_BY_SHA256__GATE_UNTOUCHED" % ph) if all_v else "TGL_D1_CAMB_AMENDMENT_V2_NOT_SEALED_THIS_RUN"}
489424  
489425  
489426  def prove_d1_camb_result_v2(ONE, amendment_record=None):
489427      """v349 -- o resultado da V2 do D1 via CAMB (driver externo com o worker corrigido, no WSL), lido por hash e julgado pela matriz da emenda."""
489428      _t0 = time.time()
489429      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489430      am = amendment_record or prove_d1_camb_amendment_v2(ONE); ph = am.get("protocol_hash"); pr = am.get("protocol") or {}; crit = pr.get("criteria") or {}
489431      res_p = os.path.join(CACHE, "d1_camb", "D1_CAMB_V2_RESULT.json")
````
