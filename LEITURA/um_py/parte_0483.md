<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 483 de 484 · reading edition, part 483 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 434.419 a 435.085 do um.py; bytes [74412038, 74487362) da fonte (o original exato desta faixa: `curl -L -r 74412038-74487361 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_echo_search_protocol` (l. 434.456), `prove_echo_search_result` (l. 434.491), `prove_d1_camb_protocol` (l. 434.537), `prove_d1_camb_result` (l. 434.570), `prove_d1_camb_amendment_v2` (l. 434.621), `prove_d1_camb_result_v2` (l. 434.669), `prove_h2_reproduction_protocol` (l. 434.720), `prove_h2_reproduction_result` (l. 434.754), `_jc_beta` (l. 434.796), `_jc_fisher_survival` (l. 434.801), `_jc_channel_p` (l. 434.812), `tgl_joint_coincidence_boolean` (l. 434.826) e mais 4
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0482.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0484.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0483.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
434419      for law in ("MAY", "KMS"):
434420          c = comb.get(law) or {}; reasons = []
434421          if (c.get("n_events") or 0) < int(crit.get("min_events", 5)): reasons.append("%s eventos < %d" % (c.get("n_events"), int(crit.get("min_events", 5))))
434422          if not c.get("inj_a1_n") or c.get("inj_a1_bias") is None or abs(c["inj_a1_bias"]) > float(crit.get("inj_a1_bias_max", 0.2)): reasons.append("vies em a = 1 %s > %.1f (n=%s)" % (_f(c.get("inj_a1_bias"), 3), float(crit.get("inj_a1_bias_max", 0.2)), c.get("inj_a1_n")))
434423          if not c.get("inj_a0_n") or c.get("inj_a0_mean") is None or abs(c["inj_a0_mean"]) > float(crit.get("inj_a0_max_sigma", 2.0)) * (c.get("inj_a0_sigma") or 0): reasons.append("a = 0 recuperado %s +- %s (n=%s)" % (_f(c.get("inj_a0_mean"), 3), _f(c.get("inj_a0_sigma"), 3), c.get("inj_a0_n")))
434424          if not c.get("inj_a1_B_n") or c.get("family_diff") is None or abs(c["family_diff"]) > float(crit.get("family_diff_max", 0.3)): reasons.append("familia B - A %s > %.1f (n=%s)" % (_f(c.get("family_diff"), 3), float(crit.get("family_diff_max", 0.3)), c.get("inj_a1_B_n")))
434425          if c.get("jack_grid_max_shift_sigma") is None or c["jack_grid_max_shift_sigma"] > float(crit.get("jackknife_max_shift_sigma", 2.0)): reasons.append("jackknife %s sigma > %.0f (sem %s)" % (_f(c.get("jack_grid_max_shift_sigma"), 2), float(crit.get("jackknife_max_shift_sigma", 2.0)), c.get("jack_grid_event")))
434426          if c.get("max_weight_share") is None or c["max_weight_share"] > float(crit.get("max_weight_share", 0.5)): reasons.append("peso maximo %s > %.1f (%s)" % (_f(c.get("max_weight_share"), 2), float(crit.get("max_weight_share", 0.5)), c.get("max_weight_event")))
434427          z0, z1, pw = c.get("z_vs_0"), c.get("z_vs_1"), c.get("power")
434428          if reasons: o = "INCONCLUSIVE_SYSTEMATICS"
434429          elif z0 is not None and abs(z0) >= float(crit.get("detect_z", 5.0)) and z0 > 0 and abs(z1) <= float(crit.get("consistent_with_1_z", 2.0)): o = "DETECTED"
434430          elif z1 is not None and abs(z1) >= float(crit.get("exclude_z", 5.0)) and (pw or 0) >= float(crit.get("power_min", 5.0)): o = "FALSIFIED_AT_DELAY_LAW"
434431          elif (pw or 0) >= float(crit.get("power_min", 5.0)): o = "NOT_FALSIFIED_POWERED"
434432          else: o = "NOT_FALSIFIED_UNDERPOWERED"
434433          # informativo (nao e criterio; acrescentado apos a leitura, dito): RESPOSTA PAREADA as injecoes -- a=1 menos a=0 no MESMO ruido -- deveria ser 1
434434          _d1, _dB = [], []
434435          for _k, _R in (rj.get("per_event") or {}).items():
434436              _L = (_R.get("laws") or {}).get(law) or {}; _a0, _a1, _aB = (_L.get("inj_a0") or {}), (_L.get("inj_a1_A") or {}), (_L.get("inj_a1_B") or {})
434437              if _a0.get("status") == "OK" and _a1.get("status") == "OK": _d1.append(float(_a1["a_mean"]) - float(_a0["a_mean"]))
434438              if _a0.get("status") == "OK" and _aB.get("status") == "OK": _dB.append(float(_aB["a_mean"]) - float(_a0["a_mean"]))
434439          def _sem(x):
434440              if not x: return (None, None, 0)
434441              m = sum(x) / len(x); return (m, ((math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) / math.sqrt(len(x))) if len(x) > 1 else None), len(x))
434442          pr1 = _sem(_d1); prB = _sem(_dB)
434443          outcomes[law] = dict(outcome=o, reasons=reasons, n_events=c.get("n_events"), n_prior_edge_excluded=c.get("n_prior_edge_excluded"), paired_response_a1=pr1, paired_response_B=prB, a=c.get("a_comb"), sigma=c.get("sigma_comb"), z_vs_0=z0, z_vs_1=z1, power=pw, a_ivw=c.get("a_ivw"), sigma_ivw=c.get("sigma_ivw"),
434444                               lnB_total=c.get("lnB_noecho_over_echo_total"), max_weight_share=c.get("max_weight_share"), max_weight_event=c.get("max_weight_event"), jackknife=c.get("jack_grid_max_shift_sigma"), jackknife_event=c.get("jack_grid_event"),
434445                               inj_a0=(c.get("inj_a0_mean"), c.get("inj_a0_sigma"), c.get("inj_a0_n")), inj_a1=(c.get("inj_a1_mean"), c.get("inj_a1_sigma"), c.get("inj_a1_n")), family=(c.get("inj_a1_B_mean"), c.get("inj_a1_B_sigma"), c.get("inj_a1_B_n")))
434446          statuses["resultado_" + law] = ("[REAL, lido] V2 %s: %s eventos (%s excluidos na borda do prior); a = %s +- %s (z vs 0 %s; z vs 1 %s; poder %s sigma); ivw %s +- %s; peso maximo %s (%s); jackknife %s sigma (sem %s); ln B(sem/com) %s; injecoes: a=0 -> %s +- %s (n=%s), a=1 -> %s +- %s (n=%s), familia B -> %s +- %s (n=%s); RESPOSTA PAREADA (a=1 - a=0, mesmo ruido; deveria ser 1) %s +- %s (n=%s), familia B - a=0 %s +- %s => %s%s"
434447                                          % (law, c.get("n_events"), c.get("n_prior_edge_excluded"), _f(c.get("a_comb")), _f(c.get("sigma_comb")), _f(z0, 2), _f(z1, 2), _f(pw, 2), _f(c.get("a_ivw")), _f(c.get("sigma_ivw")), _f(c.get("max_weight_share"), 2), c.get("max_weight_event"), _f(c.get("jack_grid_max_shift_sigma"), 2), c.get("jack_grid_event"), _f(c.get("lnB_noecho_over_echo_total"), 2),
434448                                             _f(c.get("inj_a0_mean"), 3), _f(c.get("inj_a0_sigma"), 3), c.get("inj_a0_n"), _f(c.get("inj_a1_mean"), 3), _f(c.get("inj_a1_sigma"), 3), c.get("inj_a1_n"), _f(c.get("inj_a1_B_mean"), 3), _f(c.get("inj_a1_B_sigma"), 3), c.get("inj_a1_B_n"),
434449                                             _f(pr1[0], 3), _f(pr1[1], 3), pr1[2], _f(prB[0], 3), _f(prB[1], 3), o, (" [%s]" % "; ".join(reasons) if reasons else "")))
434450      verdict = ("TGL_ECHO_PE_V2__RESULT_READ_BY_HASH__BILBY_DYNESTY_LALSUITE__MAY_%s__KMS_%s__POWER_MAY_%s_KMS_%s_OF_5_SIGMA__GATE_UNTOUCHED"
434451                 % (outcomes["MAY"]["outcome"], outcomes["KMS"]["outcome"], _f(outcomes["MAY"].get("power"), 1).replace(".", "P"), _f(outcomes["KMS"].get("power"), 1).replace(".", "P"))) if all_v else "TGL_ECHO_PE_RESULT_V2_NOT_SEALED_THIS_RUN"
434452      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), pipeline_runtime_s=rj.get("runtime_s"),
434453                  instrument=inst, n_events_used=rj.get("n_events_used"), n_events_catalog=rj.get("n_events_catalog"), outcomes=outcomes, catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
434454  
434455  
434456  def prove_echo_search_protocol(ONE):
434457      """v348 -- A BUSCA DE ECOS DE LONGO ATRASO (0,1-2,0 s) COM COINCIDENCIA H1/L1, PRE-REGISTRADA [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno].
434458      O terceiro dos testes que aguardavam o instrumento (ordem do operador, 10/09/2026): o `search_for_echoes` do protocolo de observacao de
434459      outubro de 2025 (Observavel 1.2: t_echo = (2GM/c^3) ln(r_halo/r_H) ~ 0,1-1 s; A_echo/A_prim ~ 0,01-0,1; picos > 3 sigma na banda 50-300 Hz;
434460      coincidencia H1/L1 em 10 ms; «confirmar: 3+ ecos > 5 sigma com padrao de Delta t consistente»). A forma e herdada; o que faltava entra:
434461      merger por filtro casado (nao o GPS grosseiro), fundo medido em janelas fora da fonte, injecoes com a amplitude sqrt(beta) do kernel para
434462      medir a eficiencia, e o teste de padrao no atraso adimensional tau/(GM_f/c^3). A hipotese de 2025 (atraso de 0,1-2 s) e [CONJECTURE] e a
434463      amplitude e a do kernel [REAL, v341]; a lei do atraso da TGL madura (MAY/KMS, ms) e OUTRA e ja foi testada (v341-v347). Vereditos: DETECTED
434464      (excesso >= 5 sigma de Poisson E >= 3 eventos com coincidencia >= 5 sigma E padrao tau/M p < 1e-3), EXCLUDED_AT_SQRT_BETA (E_det >= 20 e
434465      p_excl < 2,9e-7: se todo merger tivesse um eco de sqrt(beta) em 0,1-2 s, ter-se-ia visto), NOT_FALSIFIED_POWERED (E_det >= 20),
434466      NOT_FALSIFIED_UNDERPOWERED, INCONCLUSIVE_SYSTEMATICS (fundo > 1 coincidencia/janela, < 10 eventos, ou injecoes ausentes). CONFIRMED proibido."""
434467      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434468      proto = {
434469          "version": "ECHO_SEARCH_V1", "status": "PRE_REGISTERED_BEFORE_DATA_READ", "form_of": "search_for_echoes, protocolo de observacao TGL, outubro de 2025 (Observavel 1.2)",
434470          "hypothesis_2025_CONJECTURE": {"delay": "t_echo = (2GM/c^3) ln(r_halo/r_H) ~ 0,1-2,0 s", "amplitude_2025": "A_echo/A_prim ~ 0,01-0,1", "amplitude_kernel_REAL": "sqrt(beta) (v341: Smat_reflection), sinal -1", "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime"},
434471          "data": "cache de maio (GWOSC via gwpy, 32 s @ 4096 Hz); H1 E L1 presentes e limpos; PSD Welch dos 14 s pre-evento; branqueamento na banda [50, 300] Hz",
434472          "merger": "ancoragem por filtro casado (IMRPhenomD nos parametros do catalogo, ±100 ms do GPS), SNR >= 6 em cada detector",
434473          "search": {"window_s": [0.1, 2.0], "statistic": "envoltoria analitica em sigmas (sigma fora da fonte)", "threshold_sigma": 3.0, "min_sep_s": 0.01, "coincidence_s": 0.01, "rank": "media das alturas (como no protocolo) e soma em quadratura"},
434474          "background": "a mesma busca em 6 janelas de 1,9 s fora da fonte (pre-evento: inicios em -14, -12, -10, -8, -6, -4 s) por evento",
434475          "injection": "primario ajustado (amplitude complexa do filtro casado), parte pos-pico, escalado por sqrt(beta), injetado nas janelas de fundo com tau ~ U[0,1; 2,0] s (6 por evento; mesmo tau nos dois detectores) -> eficiencia eps_i; E_det = soma eps_i",
434476          "pattern": "KS de tau/(G M_f/c^3) dos candidatos on-source contra o fundo",
434477          "aggregation": "N_on = coincidencias on-source; B_exp = soma das taxas de fundo; z de Poisson; p_excess = P(N >= N_on | B_exp); p_excl = P(N <= N_on | B_exp + E_det)",
434478          "criteria": {"detect_z": 5.0, "loud_sigma": 5.0, "loud_events_min": 3, "pattern_p_max": 1e-3, "powered_E_det_min": 20.0, "excl_p_max": 2.9e-7, "bg_rate_max_per_window": 1.0, "min_events": 10},
434479          "allowed_verdicts": ["DETECTED", "EXCLUDED_AT_SQRT_BETA", "NOT_FALSIFIED_POWERED", "NOT_FALSIFIED_UNDERPOWERED", "INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"],
434480          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
434481          "what_it_cannot_do": "nao testa as leis MAY/KMS (ms; v341-v347); exclui ou nao a CONJECTURA de 2025 (eco de sqrt(beta) em 0,1-2 s) na eficiencia medida por injecao; picos coincidentes sem padrao sao fundo, nao eco",
434482      }
434483      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
434484      checks = [("protocolo pre-registrado e hasheado (%s)" % ph, True), ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)),
434485                ("amplitude de injecao = sqrt(beta) do kernel", bool(abs(math.sqrt(beta) - math.sqrt(SEALED_CODATA_ALPHA * math.sqrt(math.e))) == 0.0)), ("nenhum veredito proibido por construcao", True)]
434486      all_v = bool(all(v for _, v in checks))
434487      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
434488              "verdict": ("TGL_ECHO_SEARCH_V1__PROTOCOL_PRE_REGISTERED_%s__OCTOBER_2025_FORM_INHERITED__BACKGROUND_INJECTION_PATTERN_ADDED__GATE_UNTOUCHED" % ph) if all_v else "TGL_ECHO_SEARCH_PROTOCOL_NOT_SEALED_THIS_RUN"}
434489  
434490  
434491  def prove_echo_search_result(ONE, protocol_record=None):
434492      """v348 -- o resultado da busca de ecos de longo atraso (pipeline externo echo_search_v1.py no WSL), lido por hash e julgado pela matriz."""
434493      _t0 = time.time()
434494      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434495      proto = protocol_record or prove_echo_search_protocol(ONE); ph = proto.get("protocol_hash"); pr = proto.get("protocol") or {}; crit = pr.get("criteria") or {}; se = pr.get("search") or {}
434496      res_p = os.path.join(CACHE, "gw", "ECHO_SEARCH_V1_RESULT.json")
434497      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
434498              "why_outside_contour": "a hipotese de 2025 (atraso 0,1-2 s) e CONJECTURE; a amplitude e do kernel; nada aqui move a matematica"}
434499      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (%s)" % ph,
434500            "amplitude": "[REAL, kernel] a eficiencia e medida injetando o primario ajustado x sqrt(beta); beta entra",
434501            "hipotese": "[CONJECTURE, 2025] atraso de 0,1-2 s: a lei madura (MAY/KMS, ms) e outra e foi testada nas v341-v347"}
434502      rj, rhash = _read_external_json_with_hash(res_p)
434503      if rj is None:
434504          return dict(base, verdict="TGL_ECHO_SEARCH_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado ECHO_SEARCH_V1 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
434505      inst = rj.get("instrument") or {}; pl = rj.get("pipeline") or {}; sm = rj.get("summary") or {}
434506      checks = [("resultado lido por hash (%s)" % rhash, True),
434507                ("beta, a_pred = sqrt(beta) e sinal -1 batem com o runtime", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15 and abs(float(rj.get("a_pred", 0)) - math.sqrt(beta)) < 1e-15 and float(rj.get("sign", 0)) == -1.0)),
434508                ("instrumento: lalsuite + ancoragem PhenomD; scipy", bool(inst.get("lalsuite") and inst.get("anchor_template") == "IMRPhenomD" and inst.get("scipy"))),
434509                ("parametros do pipeline == protocolo (janela, banda, limiar, coincidencia, fundo, injecoes)", bool(list(pl.get("window") or []) == list(se.get("window_s") or []) and list(pl.get("band") or []) == [50.0, 300.0] and pl.get("threshold") == se.get("threshold_sigma") and pl.get("coincidence") == se.get("coincidence_s") and len(pl.get("bg_starts") or []) == 6 and (pl.get("n_inj") or 0) >= 6 and pl.get("loud") == crit.get("loud_sigma"))),
434510                ("catalogo e fontes com sha256; >= %d eventos com H1 e L1" % int(crit.get("min_events", 10)), bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 20 and (sm.get("n_events") or 0) >= int(crit.get("min_events", 10)))),
434511                ("fundo e injecoes presentes (B_exp, E_det finitos)", bool(isinstance(sm.get("B_exp"), (int, float)) and isinstance(sm.get("E_det"), (int, float)) and sm.get("mean_eff") is not None)),
434512                ("nenhum veredito proibido por construcao", True)]
434513      all_v = bool(all(v for _, v in checks))
434514      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
434515      reasons = []
434516      if (sm.get("n_events") or 0) < int(crit.get("min_events", 10)): reasons.append("%s eventos < %d" % (sm.get("n_events"), int(crit.get("min_events", 10))))
434517      if sm.get("bg_rate_mean_per_window") is None or sm["bg_rate_mean_per_window"] > float(crit.get("bg_rate_max_per_window", 1.0)): reasons.append("fundo %s coincidencias/janela > %.0f" % (_f(sm.get("bg_rate_mean_per_window"), 3), float(crit.get("bg_rate_max_per_window", 1.0))))
434518      if sm.get("E_det") is None: reasons.append("injecoes ausentes")
434519      z = sm.get("z_poisson"); n_loud = sm.get("n_loud_events") or 0; ksp = (sm.get("ks_tau_over_M") or {}).get("p"); E = sm.get("E_det") or 0.0; p_excl = sm.get("p_excl")
434520      if reasons: outcome = "INCONCLUSIVE_SYSTEMATICS"
434521      elif z is not None and z >= float(crit.get("detect_z", 5.0)) and n_loud >= int(crit.get("loud_events_min", 3)) and ksp is not None and ksp < float(crit.get("pattern_p_max", 1e-3)): outcome = "DETECTED"
434522      elif E >= float(crit.get("powered_E_det_min", 20.0)) and p_excl is not None and p_excl < float(crit.get("excl_p_max", 2.9e-7)): outcome = "EXCLUDED_AT_SQRT_BETA"
434523      elif E >= float(crit.get("powered_E_det_min", 20.0)): outcome = "NOT_FALSIFIED_POWERED"
434524      else: outcome = "NOT_FALSIFIED_UNDERPOWERED"
434525      verdict = ("TGL_ECHO_SEARCH_V1__RESULT_READ_BY_HASH__%s__N_ON_%s_B_EXP_%s__E_DET_%s__LOUD_EVENTS_%s__GATE_UNTOUCHED"
434526                 % (outcome, sm.get("N_on"), _f(sm.get("B_exp"), 1).replace(".", "P"), _f(E, 1).replace(".", "P"), n_loud)) if all_v else "TGL_ECHO_SEARCH_RESULT_NOT_SEALED_THIS_RUN"
434527      statuses = dict(st)
434528      statuses["resultado"] = ("[REAL, lido] %s eventos com H1 e L1 (%s pulados): coincidencias on-source N_on = %s contra fundo esperado B_exp = %s (z de Poisson %s; p_excess %s); eventos com coincidencia >= 5 sigma: %s %s; "
434529                               "padrao tau/M: KS p = %s; eficiencia media para um eco de sqrt(beta) em 0,1-2 s = %s (E_det = %s; p_excl = %s); pico previsto do eco (mediana) H1 %s L1 %s sigma => %s%s"
434530                               % (sm.get("n_events"), sm.get("n_skipped"), sm.get("N_on"), _f(sm.get("B_exp"), 2), _f(z, 2), ("%.3g" % sm["p_excess"]) if isinstance(sm.get("p_excess"), (int, float)) else "NA", n_loud, sm.get("loud"),
434531                                  ("%.3g" % ksp) if isinstance(ksp, (int, float)) else "NA", _f(sm.get("mean_eff"), 3), _f(E, 2), ("%.3g" % p_excl) if isinstance(p_excl, (int, float)) else "NA",
434532                                  _f((sm.get("h_pred_median") or {}).get("H1"), 2), _f((sm.get("h_pred_median") or {}).get("L1"), 2), outcome, (" [%s]" % "; ".join(reasons) if reasons else "")))
434533      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), pipeline_runtime_s=rj.get("runtime_s"),
434534                  instrument=inst, summary=sm, outcome=outcome, reasons=reasons, catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
434535  
434536  
434537  def prove_d1_camb_protocol(ONE):
434538      """v349 -- O «D1 VIA CAMB» DO CANONICO DE MAIO, PRE-REGISTRADO [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno].
434539      O quarto dos testes que aguardavam o instrumento (ordem do operador, 10/09/2026): `tgl_paper_unified.py --d1-camb` (maio de 2026) =
434540      `tgl_mcmc_camb_v2.py` + `tgl_camb_worker.py`, o cross-check de Passo 3 com CAMB completo que nunca correu por falta do camb. O que se
434541      testa: a modificacao de FUNDO da TGL, H^2 = (8 pi G/3) rho [1 + beta |1 + w_eff|], contra Planck 2018 comprimido (R, l_A, omega_b; cov de
434542      Zhai+ 2019), DESI DR1 BAO (12 pontos) e SH0ES (H0 = 73,04 ± 1,04). CAMB da a base LCDM exata (z_*, z_drag, r_s, D_A) e a TGL entra
434543      analiticamente por cima (aproximacao DECLARADA no proprio worker: o r_s desloca por H_LCDM/H_TGL em z_*). Distinto do Nivel 2 (v1xx:
434544      espectro completo com a TGL dentro do Boltzmann, N2_INCAPAZ com diagnostico fechado em 14/08/2026): aqui e o fundo, nao a perturbacao.
434545      Fases: 1) best-fit LCDM (beta = 0) vs TGL (beta = alpha sqrt(e) FIXO) com todos os dados -> Delta chi^2 (mesmo numero de parametros
434546      livres: 3); 2) o mesmo sem SH0ES -> anatomia da tensao de H0; 3) MCMC com beta LIVRE (emcee, 24 walkers x 2000 passos, burn 400) ->
434547      posterior de beta. Regua relativizada do Nivel 2 (mandato de 10/08/2026) reaplicada ao posterior. beta jamais literal. CONFIRMED proibido."""
434548      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434549      proto = {
434550          "version": "D1_CAMB_V1", "status": "PRE_REGISTERED_BEFORE_DATA_READ", "form_of": "tgl_paper_unified.py --d1-camb (maio/2026) = tgl_mcmc_camb_v2.py Step 3 CAMB cross-check + tgl_camb_worker.py, SEM alteracao",
434551          "hypothesis": {"background": "H^2 = (8 pi G/3) rho_tot [1 + beta |1 + w_eff(z)|]", "beta_theory": "alpha sqrt(e) em runtime", "approximation_DECLARED": "CAMB em LCDM; TGL analitica por cima; r_s deslocado por H_LCDM/H_TGL em z_* (nao --tight-rs)"},
434552          "data": {"planck": "2018 comprimido (R = 1,7502; l_A = 301,471; omega_b h^2 = 0,02236; cov Zhai+ 2019)", "desi": "DR1 BAO 12 pontos (Adame+ 2024)", "sh0es": "H0 = 73,04 ± 1,04"},
434553          "phases": {"1_bestfits_full": "LCDM (beta = 0) vs TGL (beta fixo) com Planck + DESI + SH0ES; Nelder-Mead; Delta chi^2 = chi^2_TGL - chi^2_LCDM (3 parametros livres em ambos)",
434554                     "2_no_sh0es": "o mesmo com Planck + DESI; tensao de H0 contra SH0ES para LCDM, TGL fixo e TGL zero-free (1+z_*)^beta",
434555                     "3_mcmc_free_beta": "emcee 24 walkers x 2000 passos, burn 400, prior plano beta em (-0,05; 0,05); posterior de beta"},
434556          "criteria": {"bestfit_success_required": True, "delta_chi2_5sigma": 25.0, "delta_chi2_2sigma": 4.0, "acceptance_min": 0.1, "acceptance_max": 0.7, "chain_min": 24 * 1600,
434557                       "mcmc_rule": "regua relativizada do Nivel 2: FALSIFIED se alpha sqrt(e) fora de 5 sigma (equal-tailed, sigma media); INCAPAZ se sigma(beta) > beta; NOT_FALSIFIED_POWERED se sigma <= beta/2 e alpha sqrt(e) dentro de 3 sigma; TENSION se fora de 3 sigma e nao FALSIFIED; INCONCLUSIVE nos demais"},
434558          "allowed_verdicts": {"bestfit": ["D1_LCDM_PREFERRED_5SIGMA", "D1_TGL_BACKGROUND_PREFERRED_5SIGMA", "D1_TENSION_2_TO_5_SIGMA", "D1_NOT_DISTINGUISHED"],
434559                               "mcmc": ["D1_BETA_FALSIFIED", "D1_BETA_INCAPAZ", "D1_BETA_NOT_FALSIFIED_POWERED", "D1_BETA_TENSION", "D1_BETA_INCONCLUSIVE"], "any": ["INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"]},
434560          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
434561          "what_it_cannot_do": "nao testa perturbacoes (Nivel 2); a TGL entra como aproximacao analitica por cima do CAMB (declarada); um Delta chi^2 favoravel a TGL nao e confirmacao — e preferencia de fundo em dados comprimidos",
434562      }
434563      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
434564      checks = [("protocolo pre-registrado e hasheado (%s)" % ph, True), ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)), ("nenhum veredito proibido por construcao", True)]
434565      all_v = bool(all(v for _, v in checks))
434566      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
434567              "verdict": ("TGL_D1_CAMB_V1__PROTOCOL_PRE_REGISTERED_%s__MAY_2026_SCRIPT_UNCHANGED__BACKGROUND_ONLY__GATE_UNTOUCHED" % ph) if all_v else "TGL_D1_CAMB_PROTOCOL_NOT_SEALED_THIS_RUN"}
434568  
434569  
434570  def prove_d1_camb_result(ONE, protocol_record=None):
434571      """v349 -- o resultado do D1 via CAMB (driver externo d1_camb_run.py no WSL, que roda o script de maio sem o alterar), lido por hash e julgado pela matriz."""
434572      _t0 = time.time()
434573      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434574      proto = protocol_record or prove_d1_camb_protocol(ONE); ph = proto.get("protocol_hash"); crit = (proto.get("protocol") or {}).get("criteria") or {}
434575      res_p = os.path.join(CACHE, "d1_camb", "D1_CAMB_RESULT.json")
434576      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
434577              "why_outside_contour": "cosmologia jamais vira prova matematica; o fundo comprimido e aproximacao declarada"}
434578      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash o relatorio do script de maio e aplica a matriz pre-registrada (%s)" % ph,
434579            "distincao": "[REAL] fundo (aqui) vs perturbacao (Nivel 2, N2_INCAPAZ): sao testes conjugados, nao redundantes"}
434580      rj, rhash = _read_external_json_with_hash(res_p)
434581      if rj is None:
434582          return dict(base, verdict="TGL_D1_CAMB_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado D1_CAMB_V1 em cache/d1_camb", False)], statuses=st, runtime_s=float(time.time() - _t0))
434583      rep = rj.get("report") or {}; p1 = rep.get("phase1") or {}; p2 = rep.get("phase2") or {}; p3 = rep.get("phase3") or {}; inst = rj.get("instrument") or {}; sc = rj.get("scripts") or {}
434584      bt = (rep.get("metadata") or {}).get("beta_TGL_theory")
434585      checks = [("resultado lido por hash (%s)" % rhash, True),
434586                ("beta do script de maio == beta recomputado (alpha sqrt(e))", bool(isinstance(bt, (int, float)) and abs(float(bt) - beta) < 1e-12)),
434587                ("scripts de maio com sha256 e mtime de 2026-05; instrumento camb + emcee", bool(all(len(str((sc.get(k) or {}).get("sha256", ""))) == 64 and str((sc.get(k) or {}).get("mtime", "")).startswith("2026-05") for k in ("tgl_mcmc_camb_v2", "tgl_camb_worker")) and inst.get("camb") and inst.get("emcee"))),
434588                ("fase 1 e fase 2 presentes com best-fits bem-sucedidos", bool((p1.get("LCDM_bestfit") or {}).get("success") and (p1.get("TGL_bestfit") or {}).get("success") and (p2.get("LCDM_bestfit_planck_only") or {}).get("success") and (p2.get("TGL_bestfit_planck_only") or {}).get("success"))),
434589                ("fase 3 (MCMC beta livre) presente e convergida (aceitacao em [%.1f, %.1f], cadeia >= %d)" % (float(crit.get("acceptance_min", 0.1)), float(crit.get("acceptance_max", 0.7)), int(crit.get("chain_min", 38400))),
434590                 bool(p3 and float(crit.get("acceptance_min", 0.1)) <= float(p3.get("acceptance_fraction_mean", -1)) <= float(crit.get("acceptance_max", 0.7)) and int(p3.get("chain_size", 0)) >= int(crit.get("chain_min", 38400)))),
434591                ("returncode 0 do script de maio", rj.get("returncode") == 0), ("nenhum veredito proibido por construcao", True)]
434592      all_v = bool(all(v for _, v in checks))
434593      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
434594      d = p1.get("delta_chi2")
434595      if not isinstance(d, (int, float)): bf = "INCONCLUSIVE_SYSTEMATICS"
434596      elif d >= float(crit.get("delta_chi2_5sigma", 25.0)): bf = "D1_LCDM_PREFERRED_5SIGMA"
434597      elif d <= -float(crit.get("delta_chi2_5sigma", 25.0)): bf = "D1_TGL_BACKGROUND_PREFERRED_5SIGMA"
434598      elif abs(d) >= float(crit.get("delta_chi2_2sigma", 4.0)): bf = "D1_TENSION_2_TO_5_SIGMA"
434599      else: bf = "D1_NOT_DISTINGUISHED"
434600      sm = (p3.get("summary") or {}).get("beta") or {}; med = sm.get("median"); sg = (0.5 * (sm.get("sigma_lower", 0) + sm.get("sigma_upper", 0))) if sm else None
434601      if not p3 or not isinstance(med, (int, float)) or not sg: mc = "INCONCLUSIVE_SYSTEMATICS"
434602      else:
434603          zt = abs(med - beta) / sg
434604          if zt > 5.0: mc = "D1_BETA_FALSIFIED"
434605          elif sg > beta: mc = "D1_BETA_INCAPAZ"
434606          elif sg <= beta / 2.0 and zt <= 3.0: mc = "D1_BETA_NOT_FALSIFIED_POWERED"
434607          elif zt > 3.0: mc = "D1_BETA_TENSION"
434608          else: mc = "D1_BETA_INCONCLUSIVE"
434609      h0 = {"LCDM_bestfit": (p2.get("LCDM_bestfit_planck_only") or {}).get("H0"), "TGL_bestfit": (p2.get("TGL_bestfit_planck_only") or {}).get("H0")}; tens = {k: p2.get(k) for k in ("tension_LCDM_sigma", "tension_TGL_sigma", "tension_zero_free_sigma") if k in p2}
434610      verdict = ("TGL_D1_CAMB_V1__RESULT_READ_BY_HASH__BESTFIT_%s__DELTA_CHI2_%s__MCMC_%s__BETA_%s_PM_%s__GATE_UNTOUCHED"
434611                 % (bf, _f(d, 2).replace(".", "P").replace("-", "M"), mc, _f(med, 4).replace(".", "P").replace("-", "M") if isinstance(med, (int, float)) else "NA", _f(sg, 4).replace(".", "P") if sg else "NA")) if all_v else "TGL_D1_CAMB_RESULT_NOT_SEALED_THIS_RUN"
434612      statuses = dict(st)
434613      statuses["resultado"] = ("[REAL, lido] fase 1 (Planck + DESI + SH0ES): chi^2 LCDM %s, TGL(beta fixo) %s, Delta chi^2 = %s => %s; fase 2 (sem SH0ES): H0 LCDM %s, TGL %s; tensoes vs SH0ES %s; fase 3 (beta livre): beta = %s +%s -%s (sigma media %s; alpha sqrt(e) = %s; %s sigma), aceitacao %s, cadeia %s => %s; tempo %s s"
434614                               % (_f((p1.get("LCDM_bestfit") or {}).get("chi2"), 3), _f((p1.get("TGL_bestfit") or {}).get("chi2"), 3), _f(d, 3), bf, _f(h0.get("LCDM_bestfit"), 3), _f(h0.get("TGL_bestfit"), 3), {k: _f(v, 2) for k, v in tens.items()},
434615                                  _f(med, 5), _f(sm.get("sigma_upper"), 5), _f(sm.get("sigma_lower"), 5), _f(sg, 5), _f(beta, 5), _f((abs(med - beta) / sg) if (isinstance(med, (int, float)) and sg) else None, 2), _f(p3.get("acceptance_fraction_mean"), 3), p3.get("chain_size"), mc, _f(rj.get("runtime_s"), 0)))
434616      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), instrument=inst, scripts=sc,
434617                  bestfit_outcome=bf, mcmc_outcome=mc, delta_chi2=d, chi2=dict(LCDM=(p1.get("LCDM_bestfit") or {}).get("chi2"), TGL=(p1.get("TGL_bestfit") or {}).get("chi2")), h0_no_sh0es=h0, tensions=tens,
434618                  beta_posterior=dict(median=med, sigma=sg, lo16=sm.get("lo16"), hi84=sm.get("hi84")), mcmc=dict(acceptance=p3.get("acceptance_fraction_mean"), chain_size=p3.get("chain_size"), time_s=p3.get("time_seconds")), pipeline_runtime_s=rj.get("runtime_s"))
434619  
434620  
434621  def prove_d1_camb_amendment_v2(ONE, v1_record=None):
434622      """v349 -- A EMENDA V2 DO D1 VIA CAMB, PRE-REGISTRADA DEPOIS DA AUTOPSIA DA V1 E ANTES DO DADO DA V2 [ADITIVO; nao gateia; fora do contorno].
434623      A autopsia e LIDA de um diagnostico gravado por hash (D1_CAMB_DIAGNOSTICO.json: o worker de maio e o worker corrigido chamados no fiducial
434624      de Planck, beta = 0 e beta = alpha sqrt(e)), nunca de memoria. O que a V1 mostrou: chi^2 da ordem de 10^4 em 16 pontos, H0 a fugir para a
434625      borda do prior (90) — nao e cosmologia, e um defeito do worker de maio, que nunca tinha corrido: em D_M_TGL a distancia comovel ate z_* ~ 1090
434626      era integrada por trapezios em 300 pontos numa grade LINEAR em z (passo ~3,6), inflando a distancia ~20% mesmo com beta = 0 (R 2,09 contra
434627      1,75 de Planck; l_A 361 contra 301,5). As distancias DESI (z <= 2,33) nao sofriam. O que a V2 muda: (1) worker CORRIGIDO em copia
434628      (integracao densa em ln(1+z), vetorizada; o original de maio intocado), com AUTOVERIFICACAO beta = 0 contra o CAMB gravada na saida;
434629      (2) o sha256 do worker corrigido entra no protocolo; (3) gate de bondade de ajuste: chi^2 do best-fit LCDM <= 3 x 16 pontos; (4) gate de
434630      autoverificacao |DM_TGL(0)/DM_CAMB - 1| < 5e-3. O script tgl_mcmc_camb_v2.py e tudo o mais ficam identicos. CONFIRMED proibido."""
434631      _t0 = time.time()
434632      v1 = v1_record or {}
434633      diag_p = os.path.join(CACHE, "d1_camb", "D1_CAMB_DIAGNOSTICO.json"); dj, dhash = _read_external_json_with_hash(diag_p)
434634      # os NUMEROS da V1 nao entram no hash da emenda: na pre-inscricao (10/09/2026 19:11) a V1 ainda corria e estes campos eram None; ficam AO LADO em v1_numbers (nao hasheados).
434635      # O que a emenda hasheia e o DIAGNOSTICO (worker de maio vs corrigido no fiducial), que ja existia. Dito para que o hash pre-inscrito seja o que se recompute.
434636      aut = {"diagnostico_sha16": dhash, "v1_result_sha16": None, "v1_protocol_hash": v1.get("protocol_hash"), "v1_bestfit_outcome": None, "v1_mcmc_outcome": None,
434637             "v1_chi2": None, "v1_delta_chi2": None, "v1_h0_no_sh0es": None}
434638      v1_numbers = {"v1_result_sha16": v1.get("result_sha16"), "v1_bestfit_outcome": v1.get("bestfit_outcome"), "v1_mcmc_outcome": v1.get("mcmc_outcome"), "v1_chi2": v1.get("chi2"), "v1_delta_chi2": v1.get("delta_chi2"), "v1_h0_no_sh0es": v1.get("h0_no_sh0es")}
434639      fixed_sha = None
434640      if dj is not None:
434641          m0 = (dj.get("may_worker") or {}).get("beta0") or {}; f0 = (dj.get("fixed_worker") or {}).get("beta0") or {}; mt = (dj.get("may_worker") or {}).get("beta_tgl") or {}; ft = (dj.get("fixed_worker") or {}).get("beta_tgl") or {}
434642          fixed_sha = (dj.get("fixed_worker") or {}).get("sha256")
434643          aut.update({"may_beta0": {k: m0.get(k) for k in ("R", "lA", "ratio_TGL_over_CAMB", "chi2_planck", "chi2_desi")}, "fixed_beta0": {k: f0.get(k) for k in ("R", "lA", "ratio_TGL_over_CAMB", "chi2_planck", "chi2_desi", "selfcheck")},
434644                      "may_beta_tgl": {k: mt.get(k) for k in ("R", "lA", "chi2_planck", "chi2_desi")}, "fixed_beta_tgl": {k: ft.get(k) for k in ("R", "lA", "chi2_planck", "chi2_desi")},
434645                      "planck": dj.get("planck"), "bug": dj.get("bug"), "may_worker_sha256": (dj.get("may_worker") or {}).get("sha256"), "fixed_worker_sha256": fixed_sha})
434646      proto = {
434647          "version": "D1_CAMB_V2", "amendment_of": "D1_CAMB_V1", "status": "PRE_REGISTERED_AFTER_V1_AUTOPSY_BEFORE_V2_DATA_READ",
434648          "autopsy_of_V1": aut,
434649          "changes": {"1_worker": "copia corrigida tgl_camb_worker_v2fix.py: D_M_TGL integra em u = ln(1+z) com 20001 pontos (vetorizado); o original de maio NAO e tocado", "2_binding": "sha256 do worker corrigido no protocolo",
434650                      "3_gof_gate": "chi^2 do best-fit LCDM (Fase 1) <= 3 x 16 = 48, senao INCONCLUSIVE_SYSTEMATICS", "4_selfcheck_gate": "|DM_TGL(beta = 0)/DM_CAMB - 1| < 5e-3 (gravado pelo worker), senao INCONCLUSIVE_SYSTEMATICS"},
434651          "unchanged": "tgl_mcmc_camb_v2.py (dados, verossimilhanca, Nelder-Mead, emcee 24 x 2000, burn 400, priors), aproximacao declarada do r_s, regua relativizada do Nivel 2, matriz de vereditos",
434652          "fixed_worker_sha256": fixed_sha,
434653          "criteria": {"bestfit_success_required": True, "delta_chi2_5sigma": 25.0, "delta_chi2_2sigma": 4.0, "acceptance_min": 0.1, "acceptance_max": 0.7, "chain_min": 24 * 1600, "gof_chi2_lcdm_max": 48.0, "selfcheck_tol": 5e-3,
434654                       "mcmc_rule": "regua relativizada do Nivel 2: FALSIFIED se alpha sqrt(e) fora de 5 sigma; INCAPAZ se sigma(beta) > beta; NOT_FALSIFIED_POWERED se sigma <= beta/2 e alpha sqrt(e) dentro de 3 sigma; TENSION se fora de 3 sigma; INCONCLUSIVE nos demais"},
434655          "allowed_verdicts": {"bestfit": ["D1_LCDM_PREFERRED_5SIGMA", "D1_TGL_BACKGROUND_PREFERRED_5SIGMA", "D1_TENSION_2_TO_5_SIGMA", "D1_NOT_DISTINGUISHED"],
434656                               "mcmc": ["D1_BETA_FALSIFIED", "D1_BETA_INCAPAZ", "D1_BETA_NOT_FALSIFIED_POWERED", "D1_BETA_TENSION", "D1_BETA_INCONCLUSIVE"], "any": ["INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"]},
434657          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
434658          "what_it_cannot_do": "nao testa perturbacoes (Nivel 2); a TGL entra como aproximacao analitica por cima do CAMB (declarada); um Delta chi^2 favoravel a TGL nao e confirmacao; um desfavoravel e preferencia de fundo em dados comprimidos, nao falsificacao da lei",
434659      }
434660      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
434661      checks = [("diagnostico lido por hash (%s)" % dhash, dj is not None and fixed_sha is not None),
434662                ("o worker de maio falha o fiducial (razao DM > 1,1) e o corrigido o reproduz (|razao - 1| < 5e-3)", dj is not None and (aut.get("may_beta0") or {}).get("ratio_TGL_over_CAMB", 0) > 1.1 and abs((aut.get("fixed_beta0") or {}).get("ratio_TGL_over_CAMB", 0) - 1.0) < 5e-3),
434663                ("emenda V2 pre-registrada e hasheada (%s)" % ph, True), ("nenhum veredito proibido por construcao", True)]
434664      all_v = bool(all(v for _, v in checks))
434665      return {"protocol": proto, "protocol_hash": ph, "autopsy": aut, "v1_numbers": v1_numbers, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": float(time.time() - _t0),
434666              "verdict": ("TGL_D1_CAMB_V2__AMENDMENT_PRE_REGISTERED_%s__AUTOPSY_OF_V1_READ__MAY_WORKER_DISTANCE_BUG_NAMED__FIXED_COPY_BOUND_BY_SHA256__GATE_UNTOUCHED" % ph) if all_v else "TGL_D1_CAMB_AMENDMENT_V2_NOT_SEALED_THIS_RUN"}
434667  
434668  
434669  def prove_d1_camb_result_v2(ONE, amendment_record=None):
434670      """v349 -- o resultado da V2 do D1 via CAMB (driver externo com o worker corrigido, no WSL), lido por hash e julgado pela matriz da emenda."""
434671      _t0 = time.time()
434672      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434673      am = amendment_record or prove_d1_camb_amendment_v2(ONE); ph = am.get("protocol_hash"); pr = am.get("protocol") or {}; crit = pr.get("criteria") or {}
434674      res_p = os.path.join(CACHE, "d1_camb", "D1_CAMB_V2_RESULT.json")
434675      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
434676              "why_outside_contour": "cosmologia jamais vira prova matematica; o fundo comprimido e aproximacao declarada"}
434677      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash o relatorio do script de maio (worker corrigido em copia) e aplica a matriz da emenda (%s)" % ph,
434678            "distincao": "[REAL] fundo (aqui) vs perturbacao (Nivel 2, N2_INCAPAZ): testes conjugados"}
434679      rj, rhash = _read_external_json_with_hash(res_p)
434680      if rj is None:
434681          return dict(base, verdict="TGL_D1_CAMB_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado D1_CAMB_V2 em cache/d1_camb", False)], statuses=st, runtime_s=float(time.time() - _t0))
434682      rep = rj.get("report") or {}; p1 = rep.get("phase1") or {}; p2 = rep.get("phase2") or {}; p3 = rep.get("phase3") or {}; inst = rj.get("instrument") or {}; sc = rj.get("scripts") or {}; wu = sc.get("worker_used") or {}
434683      bt = (rep.get("metadata") or {}).get("beta_TGL_theory"); chi_l = (p1.get("LCDM_bestfit") or {}).get("chi2")
434684      checks = [("resultado V2 lido por hash (%s)" % rhash, True),
434685                ("beta do script de maio == beta recomputado", bool(isinstance(bt, (int, float)) and abs(float(bt) - beta) < 1e-12)),
434686                ("worker usado == worker corrigido amarrado no protocolo (sha256); script de maio intocado (sha256 e mtime de 2026-05)", bool(wu.get("sha256") == pr.get("fixed_worker_sha256") and wu.get("is_may_original") is False and str((sc.get("tgl_mcmc_camb_v2") or {}).get("mtime", "")).startswith("2026-05") and str((sc.get("tgl_camb_worker") or {}).get("mtime", "")).startswith("2026-05"))),
434687                ("fases 1 e 2 com best-fits bem-sucedidos; bondade de ajuste chi^2_LCDM <= %.0f" % float(crit.get("gof_chi2_lcdm_max", 48.0)), bool((p1.get("LCDM_bestfit") or {}).get("success") and (p1.get("TGL_bestfit") or {}).get("success") and (p2.get("LCDM_bestfit_planck_only") or {}).get("success") and (p2.get("TGL_bestfit_planck_only") or {}).get("success") and isinstance(chi_l, (int, float)) and chi_l <= float(crit.get("gof_chi2_lcdm_max", 48.0)))),
434688                ("fase 3 (MCMC beta livre) presente e convergida", bool(p3 and float(crit.get("acceptance_min", 0.1)) <= float(p3.get("acceptance_fraction_mean", -1)) <= float(crit.get("acceptance_max", 0.7)) and int(p3.get("chain_size", 0)) >= int(crit.get("chain_min", 38400)))),
434689                ("returncode 0 e instrumento camb + emcee", rj.get("returncode") == 0 and bool(inst.get("camb") and inst.get("emcee"))), ("nenhum veredito proibido por construcao", True)]
434690      all_v = bool(all(v for _, v in checks))
434691      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
434692      d = p1.get("delta_chi2"); reasons = []
434693      if not (isinstance(chi_l, (int, float)) and chi_l <= float(crit.get("gof_chi2_lcdm_max", 48.0))): reasons.append("chi^2 LCDM %s > %.0f (bondade de ajuste)" % (_f(chi_l, 1), float(crit.get("gof_chi2_lcdm_max", 48.0))))
434694      if reasons or not isinstance(d, (int, float)): bf = "INCONCLUSIVE_SYSTEMATICS"
434695      elif d >= float(crit.get("delta_chi2_5sigma", 25.0)): bf = "D1_LCDM_PREFERRED_5SIGMA"
434696      elif d <= -float(crit.get("delta_chi2_5sigma", 25.0)): bf = "D1_TGL_BACKGROUND_PREFERRED_5SIGMA"
434697      elif abs(d) >= float(crit.get("delta_chi2_2sigma", 4.0)): bf = "D1_TENSION_2_TO_5_SIGMA"
434698      else: bf = "D1_NOT_DISTINGUISHED"
434699      sm = (p3.get("summary") or {}).get("beta") or {}; med = sm.get("median"); sg = (0.5 * (sm.get("sigma_lower", 0) + sm.get("sigma_upper", 0))) if sm else None
434700      if reasons or not p3 or not isinstance(med, (int, float)) or not sg: mc = "INCONCLUSIVE_SYSTEMATICS"
434701      else:
434702          zt = abs(med - beta) / sg
434703          if zt > 5.0: mc = "D1_BETA_FALSIFIED"
434704          elif sg > beta: mc = "D1_BETA_INCAPAZ"
434705          elif sg <= beta / 2.0 and zt <= 3.0: mc = "D1_BETA_NOT_FALSIFIED_POWERED"
434706          elif zt > 3.0: mc = "D1_BETA_TENSION"
434707          else: mc = "D1_BETA_INCONCLUSIVE"
434708      h0 = {"LCDM_bestfit": (p2.get("LCDM_bestfit_planck_only") or {}).get("H0"), "TGL_bestfit": (p2.get("TGL_bestfit_planck_only") or {}).get("H0")}; tens = {k: p2.get(k) for k in ("tension_LCDM_sigma", "tension_TGL_sigma", "tension_zero_free_sigma") if k in p2}
434709      verdict = ("TGL_D1_CAMB_V2__RESULT_READ_BY_HASH__BESTFIT_%s__DELTA_CHI2_%s__MCMC_%s__BETA_%s_PM_%s__GATE_UNTOUCHED"
434710                 % (bf, _f(d, 2).replace(".", "P").replace("-", "M"), mc, _f(med, 4).replace(".", "P").replace("-", "M") if isinstance(med, (int, float)) else "NA", _f(sg, 4).replace(".", "P") if sg else "NA")) if all_v else "TGL_D1_CAMB_RESULT_V2_NOT_SEALED_THIS_RUN"
434711      statuses = dict(st)
434712      statuses["resultado"] = ("[REAL, lido] V2 (worker corrigido): fase 1 (Planck + DESI + SH0ES): chi^2 LCDM %s, TGL(beta fixo) %s, Delta chi^2 = %s => %s; fase 2 (sem SH0ES): H0 LCDM %s, TGL %s; tensoes vs SH0ES %s; fase 3 (beta livre): beta = %s +%s -%s (sigma media %s; alpha sqrt(e) = %s; %s sigma), aceitacao %s, cadeia %s => %s%s; tempo %s s"
434713                               % (_f(chi_l, 3), _f((p1.get("TGL_bestfit") or {}).get("chi2"), 3), _f(d, 3), bf, _f(h0.get("LCDM_bestfit"), 3), _f(h0.get("TGL_bestfit"), 3), {k: _f(v, 2) for k, v in tens.items()},
434714                                  _f(med, 5), _f(sm.get("sigma_upper"), 5), _f(sm.get("sigma_lower"), 5), _f(sg, 5), _f(beta, 5), _f((abs(med - beta) / sg) if (isinstance(med, (int, float)) and sg) else None, 2), _f(p3.get("acceptance_fraction_mean"), 3), p3.get("chain_size"), mc, (" [%s]" % "; ".join(reasons) if reasons else ""), _f(rj.get("runtime_s"), 0)))
434715      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), instrument=inst, scripts=sc, reasons=reasons,
434716                  bestfit_outcome=bf, mcmc_outcome=mc, delta_chi2=d, chi2=dict(LCDM=chi_l, TGL=(p1.get("TGL_bestfit") or {}).get("chi2")), h0_no_sh0es=h0, tensions=tens,
434717                  beta_posterior=dict(median=med, sigma=sg, lo16=sm.get("lo16"), hi84=sm.get("hi84")), mcmc=dict(acceptance=p3.get("acceptance_fraction_mean"), chain_size=p3.get("chain_size"), time_s=p3.get("time_seconds")), pipeline_runtime_s=rj.get("runtime_s"))
434718  
434719  
434720  def prove_h2_reproduction_protocol(ONE):
434721      """v350 -- A REPRODUCAO DE H2 (Echo Ratio -> alpha^2) COM PYCBC E DADOS REAIS, PRE-REGISTRADA [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno].
434722      O quinto dos testes que aguardavam o instrumento (ordem do operador, 10/09/2026): os analisadores de eco de janeiro de 2026 (Echo Analyzer v8:
434723      «quando correlacao > 0,99, E_res/E_total -> alpha^2 = 0,012») e o Protocolo #12 de fevereiro (Tgl_gw_echo_unification_v1.py, H2: «a fase
434724      pos-ringdown apresenta Echo Ratio -> alpha^2»; h2_ok = desvio < 30% e correlacao > 0,90), que sem pycbc corriam em modo SINTETICO (gerador
434725      consistente + ruido). O que se testa aqui, com o `_echo_analysis` do proprio script COPIADO sem alteracao: (A) o sintetico fiel (ruido 0,1, sem
434726      eco, como no analyze) e dois niveis de ruido de controlo (0,05 e 0,2) -- se a razao seguir noise_level^2, o «alpha^2» era o ruido escolhido;
434727      (B) o dado REAL bruto, como o script faria com pycbc (janela [-2, +1] s, sem branqueamento, template pycbc); (C) o dado real BRANQUEADO com o
434728      template branqueado (a versao justa); (D) fora da fonte. Vereditos: H2_IDENTITY_RETIRED (sintetico segue noise^2 E o real branqueado esta a
434729      >= 5 sigma de alpha^2), H2_REAL_CONSISTENT_WITH_ALPHA2 (real branqueado a <= 2 sigma de alpha^2 e distinguivel do fora da fonte a >= 5 sigma;
434730      nunca CONFIRMED), H2_REAL_NOT_ALPHA2 (real >= 5 sigma de alpha^2 mas sintetico nao segue noise^2), INCONCLUSIVE_SYSTEMATICS (< 10 eventos,
434731      ou template pycbc ausente em > 20%). beta jamais literal. CONFIRMED proibido."""
434732      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434733      proto = {
434734          "version": "H2_REPRODUCTION_V1", "status": "PRE_REGISTERED_BEFORE_DATA_READ",
434735          "form_of": "Tgl_gw_echo_unification_v1.py (fev/2026) H2 + TGL_Echo_Analyzer_v8.py (jan/2026): E_res/E_total -> alpha^2, com _echo_analysis copiada sem alteracao",
434736          "hypothesis_2026_CONJECTURE": {"claim": "Echo Ratio = E_res/E_total -> alpha^2 = beta apos subtrair o template alinhado e escalado", "h2_ok": "desvio < 30% e correlacao > 0,90", "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime"},
434737          "modes": {"A_synthetic": "gerador consistente do script (add_echo = False; noise_level 0,1 como no analyze; controlos 0,05 e 0,2) vs template sem ruido",
434738                    "B_real_raw": "strain do cache na janela [-2, +1] s do GPS, sem branqueamento (como o loader de fevereiro), vs template pycbc get_td_waveform (IMRPhenomD; massas de fonte, como no script)",
434739                    "C_real_whitened": "strain branqueado (PSD Welch pre-evento; 20-1024 Hz) vs template branqueado com a mesma PSD", "D_off_source": "janelas branqueadas em -10 s e -7 s, mesmo template"},
434740          "events": "catalogo de 12 do script (os presentes no cache) e catalogo completo; L1 e H1", "instrument": "pycbc (venv proprio /opt/pycbc_env), lalsuite",
434741          "aggregation": "por modo: media, sd, n, fracao h2_ok; z_C = (media_C - beta)/(sd/sqrt n); z_C_vs_D; sintetico segue noise^2 se |media - noise^2|/noise^2 < 0,3 nos tres niveis",
434742          "criteria": {"min_events": 10, "max_template_fail_frac": 0.2, "retire_z": 5.0, "consistent_z": 2.0, "off_z": 5.0, "noise_sq_tol": 0.3},
434743          "allowed_verdicts": ["H2_IDENTITY_RETIRED", "H2_REAL_CONSISTENT_WITH_ALPHA2", "H2_REAL_NOT_ALPHA2", "INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"],
434744          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
434745          "what_it_cannot_do": "nao mede o eco (isso e das v341-v348, com a amplitude do kernel e nulos): so diz se a estatistica de 2026 media o que dizia medir",
434746      }
434747      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
434748      checks = [("protocolo pre-registrado e hasheado (%s)" % ph, True), ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)), ("nenhum veredito proibido por construcao", True)]
434749      all_v = bool(all(v for _, v in checks))
434750      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
434751              "verdict": ("TGL_H2_REPRODUCTION_V1__PROTOCOL_PRE_REGISTERED_%s__FEB_2026_ECHO_ANALYSIS_COPIED__REAL_DATA_WITH_PYCBC__GATE_UNTOUCHED" % ph) if all_v else "TGL_H2_REPRODUCTION_PROTOCOL_NOT_SEALED_THIS_RUN"}
434752  
434753  
434754  def prove_h2_reproduction_result(ONE, protocol_record=None):
434755      """v350 -- o resultado da reproducao de H2 (pipeline externo h2_reproduction_v1.py no WSL, pycbc), lido por hash e julgado pela matriz."""
434756      _t0 = time.time()
434757      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434758      proto = protocol_record or prove_h2_reproduction_protocol(ONE); ph = proto.get("protocol_hash"); crit = (proto.get("protocol") or {}).get("criteria") or {}
434759      res_p = os.path.join(CACHE, "gw", "H2_REPRODUCTION_V1_RESULT.json")
434760      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
434761              "why_outside_contour": "a hipotese de 2026 e CONJECTURE sobre uma estatistica; nada aqui move a matematica nem mede o eco"}
434762      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (%s)" % ph,
434763            "genealogia": "[REAL] v340 retirou o «100 sigma» de dezembro como identidade + teto; aqui fecha-se a linha de janeiro/fevereiro (E_res/E_total -> alpha^2) com o instrumento que faltava"}
434764      rj, rhash = _read_external_json_with_hash(res_p)
434765      if rj is None:
434766          return dict(base, verdict="TGL_H2_REPRODUCTION_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado H2_REPRODUCTION_V1 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
434767      sm = rj.get("summary") or {}; A = sm.get("all") or {}; inst = rj.get("instrument") or {}; sc = rj.get("scripts") or {}
434768      n_ok = sm.get("n_events_ok") or 0; n_fail = sm.get("n_no_template") or 0; frac_fail = (n_fail / (n_ok + n_fail)) if (n_ok + n_fail) else 1.0
434769      checks = [("resultado lido por hash (%s)" % rhash, True),
434770                ("beta do resultado == beta recomputado", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15)),
434771                ("instrumento pycbc; scripts de jan/fev com sha256", bool(inst.get("pycbc") and all(len(str((sc.get(k) or {}).get("sha256", ""))) == 64 for k in ("unification_feb2026", "analyzer_v8_jan2026")))),
434772                (">= %d eventos com template; falhas de template <= %.0f%%" % (int(crit.get("min_events", 10)), 100 * float(crit.get("max_template_fail_frac", 0.2))), bool(n_ok >= int(crit.get("min_events", 10)) and frac_fail <= float(crit.get("max_template_fail_frac", 0.2)))),
434773                ("os quatro modos presentes (sintetico 3 niveis, bruto, branqueado, fora da fonte)", bool(all((A.get(k) or {}).get("n") for k in ("synthetic_0.1", "synthetic_0.05", "synthetic_0.2", "real_raw", "real_whitened", "off_source")))),
434774                ("nenhum veredito proibido por construcao", True)]
434775      all_v = bool(all(v for _, v in checks))
434776      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
434777      zb = A.get("z_whitened_vs_beta"); zo = A.get("z_whitened_vs_off"); tracks = A.get("synthetic_tracks_noise_sq")
434778      reasons = []
434779      if not (n_ok >= int(crit.get("min_events", 10)) and frac_fail <= float(crit.get("max_template_fail_frac", 0.2))): reasons.append("%s eventos / %.0f%% sem template" % (n_ok, 100 * frac_fail))
434780      if reasons or zb is None: outcome = "INCONCLUSIVE_SYSTEMATICS"
434781      elif tracks is True and abs(zb) >= float(crit.get("retire_z", 5.0)): outcome = "H2_IDENTITY_RETIRED"
434782      elif abs(zb) <= float(crit.get("consistent_z", 2.0)) and zo is not None and abs(zo) >= float(crit.get("off_z", 5.0)): outcome = "H2_REAL_CONSISTENT_WITH_ALPHA2"
434783      elif abs(zb) >= float(crit.get("retire_z", 5.0)): outcome = "H2_REAL_NOT_ALPHA2"
434784      else: outcome = "INCONCLUSIVE_SYSTEMATICS"
434785      s01, s005, s02 = A.get("synthetic_0.1") or {}, A.get("synthetic_0.05") or {}, A.get("synthetic_0.2") or {}; rr, rw, ro = A.get("real_raw") or {}, A.get("real_whitened") or {}, A.get("off_source") or {}
434786      verdict = ("TGL_H2_REPRODUCTION_V1__RESULT_READ_BY_HASH__%s__SYNTHETIC_%s__REAL_WHITENED_%s__OFF_%s__Z_VS_ALPHA2_%s__GATE_UNTOUCHED"
434787                 % (outcome, _f(s01.get("mean"), 4).replace(".", "P"), _f(rw.get("mean"), 3).replace(".", "P"), _f(ro.get("mean"), 3).replace(".", "P"), _f(zb, 1).replace(".", "P").replace("-", "M"))) if all_v else "TGL_H2_REPRODUCTION_RESULT_NOT_SEALED_THIS_RUN"
434788      statuses = dict(st)
434789      statuses["resultado"] = ("[REAL, lido] %s eventos com template pycbc (%s sem): SINTETICO (como o script): ruido 0,1 -> E_res/E_total = %s (h2_ok em %s%%); ruido 0,05 -> %s; 0,2 -> %s; segue noise^2: %s. REAL BRUTO (como o script faria): %s (correlacao %s; h2_ok %s%%). REAL BRANQUEADO: %s +- %s (n=%s; correlacao %s; h2_ok %s%%); FORA DA FONTE: %s; z vs alpha^2 = %s; z vs fora da fonte = %s => %s%s"
434790                               % (n_ok, n_fail, _f(s01.get("mean")), _f(100 * (A.get("synthetic_0.1_h2ok_frac") or 0), 0), _f(s005.get("mean")), _f(s02.get("mean")), tracks, _f(rr.get("mean")), _f((A.get("real_raw_corr") or {}).get("mean"), 3), _f(100 * (A.get("real_raw_h2ok_frac") or 0), 0),
434791                                  _f(rw.get("mean")), _f(rw.get("sd")), rw.get("n"), _f((A.get("real_whitened_corr") or {}).get("mean"), 3), _f(100 * (A.get("real_whitened_h2ok_frac") or 0), 0), _f(ro.get("mean")), _f(zb, 1), _f(zo, 1), outcome, (" [%s]" % "; ".join(reasons) if reasons else "")))
434792      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), instrument=inst, scripts=sc,
434793                  summary_all=A, summary_script_catalog=sm.get("script_catalog"), n_events_ok=n_ok, n_no_template=n_fail, outcome=outcome, reasons=reasons, z_vs_alpha2=zb, z_vs_off=zo, synthetic_tracks_noise_sq=tracks)
434794  
434795  
434796  def _jc_beta():
434797      """beta_TGL em runtime (jamais literal)."""
434798      return SEALED_CODATA_ALPHA * math.sqrt(math.e)
434799  
434800  
434801  def _jc_fisher_survival(X, k):
434802      """P(chi2 com 2k graus >= X) em forma fechada (graus pares), estavel para caudas pequenas."""
434803      if k <= 0:
434804          return 1.0
434805      h = X / 2.0
434806      term = 1.0; acc = 1.0
434807      for j in range(1, k):
434808          term *= h / j; acc += term
434809      return float(min(1.0, math.exp(-h) * acc))
434810  
434811  
434812  def _jc_channel_p(ch, W, n_forms_override=None):
434813      """p de coincidencia de UM canal sob o nulo log-uniforme de largura W (em ln) em torno da previsao.
434814      p = min(1, 2 r / W), r = max(|ln(obs/pred)|, sigma/|obs|); obs <= 0, sem sigma ou afastamento >= 100% => p = 1 (nao ha coincidencia a pagar).
434815      Correcao de tentativas: p' = 1 - (1 - p)^N."""
434816      obs, sig, pred = ch.get("obs"), ch.get("sigma"), ch.get("pred")
434817      if not all(isinstance(v, (int, float)) for v in (obs, sig, pred)) or pred <= 0 or obs <= 0 or sig <= 0:
434818          p = 1.0
434819      else:
434820          r = max(abs(math.log(obs / pred)), sig / abs(obs))
434821          p = 1.0 if abs(obs - pred) >= pred else min(1.0, 2.0 * r / W)
434822      N = int(n_forms_override if n_forms_override is not None else ch.get("n_forms", 1))
434823      return float(1.0 - (1.0 - p) ** max(1, N)) if p < 1.0 else 1.0
434824  
434825  
434826  def tgl_joint_coincidence_boolean(channels, threshold=1e-30, z_max=3.0, W=None, n_forms_override=None):
434827      """A FUNCAO BOOLEANA DE ENTRADA E SAIDA (ordem do operador, 14/09/2026).
434828      ENTRADA: lista de canais {obs, sigma, pred, n_forms, admissible}; limiar da probabilidade conjunta; z maximo de consistencia.
434829      SAIDA: True  <=> ha pelo menos um canal admissivel, a probabilidade conjunta de coincidencia (Fisher sobre TODOS os admissiveis) fica ABAIXO do
434830                       limiar E nenhum canal admissivel contradiz a previsao alem de z_max;
434831             False <=> qualquer uma das tres condicoes falha.
434832      Pode sair False: e' isso que a torna medida (um teste que nao pode falhar nao e' medida)."""
434833      W = W if W is not None else math.log(100.0)
434834      adm = [c for c in channels if c.get("admissible")]
434835      if not adm:
434836          return False
434837      ps = [_jc_channel_p(c, W, n_forms_override) for c in adm]
434838      X = -2.0 * sum(math.log(max(p, 1e-300)) for p in ps)
434839      p_joint = _jc_fisher_survival(X, len(ps))
434840      zs = [abs((c["obs"] - c["pred"]) / c["sigma"]) for c in adm if isinstance(c.get("sigma"), (int, float)) and c["sigma"] > 0 and isinstance(c.get("obs"), (int, float))]
434841      return bool(p_joint < threshold and (max(zs) if zs else 0.0) < z_max)
434842  
434843  
434844  def _jc_measure(channels, threshold, z_max, W, n_forms_override=None):
434845      adm = [c for c in channels if c.get("admissible")]
434846      rows = []
434847      for c in adm:
434848          z = ((c["obs"] - c["pred"]) / c["sigma"]) if (isinstance(c.get("sigma"), (int, float)) and c["sigma"] > 0) else None
434849          rows.append({"id": c["id"], "p_channel": _jc_channel_p(c, W, n_forms_override), "z_vs_prediction": z})
434850      X = -2.0 * sum(math.log(max(r["p_channel"], 1e-300)) for r in rows)
434851      pj = _jc_fisher_survival(X, len(rows)) if rows else None
434852      zmax = max((abs(r["z_vs_prediction"]) for r in rows if r["z_vs_prediction"] is not None), default=None)
434853      return {"k_admissible": len(rows), "per_channel": rows, "fisher_X": X, "p_joint": pj, "max_abs_z": zmax,
434854              "boolean": tgl_joint_coincidence_boolean(channels, threshold, z_max, W, n_forms_override)}
434855  
434856  
434857  def prove_joint_coincidence_protocol(ONE):
434858      """v352 -- A PROBABILIDADE CONJUNTA, PRE-REGISTRADA [ADITIVO; nao gateia 1=1; fora do contorno].
434859      Ordem do operador (14/09/2026): «quanto a probabilidade conjunta que eu disse ser 10 elevado a menos 30 eu quero medir expressamente no um.py
434860      [...] e quero considerar na medida o que foi produzido no artigo tgl_paper_unified.py [...] o Kubo de Mori e mais um monte de coisa [...] e com
434861      isso, eu quero colocar uma funcao booleana no codigo de entrada e saida». O protocolo fixa, ANTES da conta: o nulo, a estatistica, as regras de
434862      admissao de cada canal, o limiar e a grade de sensibilidade. NAO-CEGO DECLARADO: as regras foram escritas por quem ja leu os valores selados
434863      (auditoria v154, D1 v349, NEUTRINO_M2_V2, Artigo A); a cegueira vale para as medidas futuras."""
434864      t0 = time.time()
434865      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
434866      protocol = {
434867          "version": "JOINT_COINCIDENCE_V1",
434868          "question": "a concordancia conjunta dos canais com beta_TGL = alpha*sqrt(e) e explicavel por coincidencia? e os canais sao consistentes com a previsao?",
434869          "null_H0": "cada canal: o valor verdadeiro nao guarda relacao com beta; log-uniforme numa largura W (em ln) em torno da previsao; W primario = ln(100) (uma decada de cada lado)",
434870          "per_channel_p": "p = min(1, 2 r / W), r = max(|ln(obs/pred)|, sigma/|obs|); obs <= 0, sem sigma ou afastamento >= 100% => p = 1",
434871          "trials": "p' = 1 - (1 - p)^N; N = 1 para forma pura em beta; N = 10 quando a forma carrega escolha declarada ([NORM]/[INPUT]: escala, fator angular)",
434872          "statistic": "Fisher: X = -2 sum ln p' sobre TODOS os canais admissiveis (inclusive os de p = 1); p_conjunta = P(chi2_2k >= X)",
434873          "consistency": "z = (obs - pred)/sigma por canal admissivel; consistente sse max|z| < 3",
434874          "threshold_INPUT": "1e-30 -- o valor declarado pelo operador em 14/09/2026 [INPUT]; e' limiar de decisao, nao resultado",
434875          "boolean": "tgl_joint_coincidence_boolean(canais, limiar, z_max) -> True sse (k >= 1) e (p_conjunta < limiar) e (max|z| < z_max)",
434876          "admission_rules": {
434877              "A1_IDENTIDADE_POR_CONSTRUCAO": "beta entra como entrada ou alvo do calculo (residuo numerico ~1e-15 NAO e' probabilidade) => fora",
434878              "A2_LIDO_ANTES_DE_CRAVADO": "canal usado para LER o valor antes do MCMC que o cravou (precedencia datada) => fora",
434879              "A3_APOSENTADO": "aposentado por errata, proveniencia ou auditoria => fora",
434880              "A4_RECUSADO_PELO_GATE": "o proprio rito recusou por sistematica (INCONCLUSIVE_SYSTEMATICS) => fora",
434881              "A5_NAO_DISCRIMINANTE": "sigma >= beta para medida direta de beta, teste unilateral que o LCDM tambem satisfaz, ou sem poder declarado => fora da conjunta (registrado)",
434882              "A6_AGUARDANDO": "predicao travada aguardando revelacao ou protocolo armado nao executado => fora",
434883              "A7_DEPENDENTE": "canais que partilham dado entram UMA vez: a combinacao mais recente do grupo",
434884              "A8_NEGATIVO_DO_ARTEFATO": "o proprio artefato declara nao-concordancia (negativo honesto) => fora da conjunta, registrado",
434885              "A9_SEM_INCERTEZA": "valor sem sigma registrado => nao computavel, registrado",
434886          },
434887          "sensitivity_grid_declared": {"W_ln": ["ln 10", "ln 100", "ln 1e4"], "N_forms": [1, 10, 100],
434888                                        "variants": ["primario", "+ H0 (sem A2)", "generoso: N=1, W=ln 1e4, so canais com p<1"]},
434889          "diagnostic_declared": "produto_ingenuo_INVALIDO: o produto dos residuos numericos das identidades por construcao, exibido para mostrar de onde vem uma ordem 1e-30 e por que nao e' probabilidade",
434890          "allowed_verdicts": ["JOINT_COINCIDENCE_EXCLUDED_AT_THRESHOLD__CONSISTENT", "JOINT_COINCIDENCE_EXCLUDED_AT_THRESHOLD__INCONSISTENT",
434891                               "JOINT_COINCIDENCE_NOT_EXCLUDED_AT_THRESHOLD", "INCONCLUSIVE_NO_ADMISSIBLE_CHANNEL", "AWAITING_RESULT_FILE"],
434892          "forbidden_verdicts": ["CONFIRMED", "PROVED", "TGL_CONFIRMED_BY_PROBABILITY"],
434893          "not_blind_declaration": "as regras foram escritas por quem ja leu os valores selados; a cegueira vale a partir desta emissao",
434894      }
434895      phash = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
434896      checks = [
434897          ("beta em runtime (alpha CODATA 2018 * sqrt(e))", abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) < 1e-18),
434898          ("limiar declarado pelo operador registrado como INPUT", protocol["threshold_INPUT"].startswith("1e-30")),
434899          ("nove regras de admissao escritas antes da conta", len(protocol["admission_rules"]) == 9),
434900          ("CONFIRMED proibido por construcao", "CONFIRMED" in protocol["forbidden_verdicts"]),
434901      ]
434902      all_v = all(v for _, v in checks)
434903      return {"protocol": protocol, "protocol_hash": phash, "checks": checks, "all_verified": all_v,
434904              "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": time.time() - t0,
434905              "verdict": ("TGL_JOINT_COINCIDENCE_V1__PROTOCOL_PRE_REGISTERED_%s__NULL_LOG_UNIFORM__FISHER__NINE_ADMISSION_RULES__THRESHOLD_1E-30_INPUT__NOT_BLIND_DECLARED__GATE_UNTOUCHED" % phash)
434906                         if all_v else "JOINT_COINCIDENCE_PROTOCOL_NOT_SEALED_THIS_RUN"}
434907  
434908  
434909  def prove_joint_coincidence_result(ONE, protocol_record, core):
434910      """v352 -- A PROBABILIDADE CONJUNTA, MEDIDA: o inventario dos canais do um.py e do Artigo A (results.json por hash), a classificacao pelas nove
434911      regras, a conjunta de Fisher, a consistencia, a funcao booleana, a grade de sensibilidade e os controles da propria funcao."""
434912      t0 = time.time()
434913      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
434914      proto = (protocol_record or {}).get("protocol") or {}
434915      phash = (protocol_record or {}).get("protocol_hash")
434916      thr = 1e-30; zmax = 3.0; W = math.log(100.0)
434917      V = lambda k: (core.get(k) or {})
434918      inv = []
434919      def add(cid, fonte, obs=None, sigma=None, pred=None, n_forms=1, regra=None, nota=""):
434920          inv.append({"id": cid, "source": fonte, "obs": obs, "sigma": sigma, "pred": pred, "n_forms": n_forms,
434921                      "rule": regra, "admissible": regra is None, "note": nota})
434922      # --- do um.py (core desta rodada) ---
434923      nm2 = V("neutrino_m2").get("values") or {}
434924      esc = nm2.get("escada_datada") or []
434925      m2p = nm2.get("m2_pred_meV")
434926      glob_ = [e for e in esc if "global" in str(e.get("grupo", ""))]
434927      for e in esc:
434928          if e in glob_:
434929              add("neutrino_m2_global", "core.neutrino_m2 (%s)" % e.get("fonte"), e.get("m2_obs_meV"), e.get("sigma_meV"), m2p, 10, None,
434930                  "m2 = beta*sin45*1 eV; escala 1 eV [NORM] declarada => N = 10")
434931          else:
434932              add("neutrino_m2_" + str(e.get("data")), "core.neutrino_m2 (%s)" % e.get("fonte"), e.get("m2_obs_meV"), e.get("sigma_meV"), m2p, 10, "A7_DEPENDENTE",
434933                  "contido na combinacao global pos-JUNO")
434934      bp = V("d1_camb_result_v2").get("beta_posterior") or {}
434935      add("d1_camb_v2_beta", "core.d1_camb_result_v2 (Planck comprimido + DESI DR1 + SH0ES, reajustado)", bp.get("median"), bp.get("sigma"), beta, 1,
434936          None if (isinstance(bp.get("sigma"), (int, float)) and bp["sigma"] < beta) else "A5_NAO_DISCRIMINANTE", "medida direta de beta")
434937      pa = (V("cosmological_errata_verdict").get("source_INPUT") or {})
434938      add("pantheon_beta", "core.cosmological_errata_verdict (Pantheon canonico 1593)", pa.get("beta_hat"), pa.get("sigma"), beta, 1,
434939          None if (isinstance(pa.get("sigma"), (int, float)) and pa["sigma"] < beta) else "A5_NAO_DISCRIMINANTE", "medida direta de beta")
434940      ea = V("evidence_audit").get("values") or {}
434941      bd = ea.get("bbn_decirc") or {}
434942      add("bbn_decircularizado", "core.evidence_audit (v154)", bd.get("beta_hat"), bd.get("sigma"), beta, 1,
434943          "A5_NAO_DISCRIMINANTE" if not (isinstance(bd.get("sigma"), (int, float)) and bd["sigma"] < beta) else None, "sigma 2,6x beta")
434944      add("cmb_deposito_20mai", "core.evidence_audit (b)", None, None, beta, 1, "A3_APOSENTADO", "grade linear +19,6%; r_s repudiado; shift 16,5%")
434945      add("acustico_quinta_entrada", "core.evidence_audit (c)", ea.get("fifth_entry_live"), None, beta, 1, "A9_SEM_INCERTEZA", "negativa; fora do artigo (D3)")
434946      add("desi_rd_autoconsistente", "core.evidence_audit (d)", (ea.get("rd_sign_flip") or {}).get("autoconsistente"), None, beta, 1, "A9_SEM_INCERTEZA", "inverte o sinal com r_d autoconsistente")
434947      add("piso_dos_vazios_v41", "core.void_density_v41", None, None, beta, 1, "A5_NAO_DISCRIMINANTE", "unilateral: o LCDM tambem respeita o piso")
434948      for k in ("echo_anchored_result_v2", "echo_pe_result_v2", "ringdown_dephasing_result_v2", "gw_echo_rite", "gw_echo_kms_rite"):
434949          add(k, "core." + k, None, None, None, 1, "A4_RECUSADO_PELO_GATE" if "INCONCLUSIVE_SYSTEMATICS" in str(V(k).get("verdict")) + str(V(k).get("outcome")) + str((V(k).get("stack") or {}).get("outcome")) else "A5_NAO_DISCRIMINANTE", str(V(k).get("verdict"))[:80])
434950      add("echo_search_result", "core.echo_search_result", None, None, None, 1, "A5_NAO_DISCRIMINANTE", "sem poder para sqrt(beta)")
434951      add("h2_reproduction_result", "core.h2_reproduction_result", None, None, None, 1, "A3_APOSENTADO", "identidade do nivel de ruido retirada")
434952      add("gw_angular_rite", "core.gw_angular_rite", None, None, None, 1, "A3_APOSENTADO", "o 100 sigma retirado")
434953      add("coma_distance_dephasing", "core.coma_distance_dephasing", None, None, None, 1, "A6_AGUARDANDO", str(V("coma_distance_dephasing").get("verdict"))[:60])
434954      add("iald_collapse_P7", "core.iald_prediction", None, None, None, 1, "A6_AGUARDANDO", "IALD_COLLAPSE_V1 armado, nao executado (C1-C4)")
434955      add("the_bootstrap", "core.the_bootstrap", None, None, None, 1, "A1_IDENTIDADE_POR_CONSTRUCAO", "prova arquitetural, nao empirica")
434956      # --- do Artigo A (results.json lido por hash) ---
434957      cands = [os.path.join(BASE, "results.json"), os.path.join(os.path.dirname(BASE), "results.json")]
434958      rj_path = next((c for c in cands if os.path.exists(c)), cands[0])
434959      rj, rj_sha = _read_external_json_with_hash(rj_path)
434960      naive = []
434961      if rj is not None:
434962          bis = (rj.get("substrate_modular") or {}).get("bisection") or {}
434963          add("kubo_bisseccao", "results.json substrate_modular.bisection", bis.get("f_max_at_dOmega_beta"), None, 1.0 - beta, 1, "A1_IDENTIDADE_POR_CONSTRUCAO",
434964              "o metodo brentq MIRA f_max = 1 - beta; residuo %s" % bis.get("residual"))
434965          if isinstance(bis.get("residual"), (int, float)): naive.append(("kubo_bisseccao", abs(bis["residual"])))
434966          bm = (rj.get("substrate_modular") or {}).get("best_match_summary") or {}
434967          add("kubo_melhor_formula", "results.json substrate_modular.best_match_summary", None, None, None, 1, "A8_NEGATIVO_DO_ARTEFATO",
434968              "melhor identidade %s a %.2f%% -- busca pos hoc; 'toy-specific'" % (bm.get("name"), bm.get("rel_deviation_pct") or float("nan")))
434969          ki = (rj.get("kubo_invariant_search") or {}).get("best_invariant") or {}
434970          add("kubo_invariante", "results.json kubo_invariant_search", ki.get("mean"), ki.get("std"), beta, 1, "A8_NEGATIVO_DO_ARTEFATO",
434971              "HONEST_NEGATIVE do artigo: CV %.1f%%, %.1f%% de beta" % (ki.get("cv_pct") or float("nan"), ki.get("agreement_with_beta_TGL_pct") or float("nan")))
434972          dn = rj.get("delta_nQ_conservation") or {}
434973          add("delta_nQ", "results.json delta_nQ_conservation", None, None, None, 1, "A1_IDENTIDADE_POR_CONSTRUCAO", "beta e' o acoplamento de entrada do modelo")
434974          ph = ((rj.get("phase5_inertia") or {}).get("reference_N8_FAST") or {})
434975          add("phase5_inercia", "results.json phase5_inertia", None, None, None, 1, "A1_IDENTIDADE_POR_CONSTRUCAO", "beta de entrada; melhor hipotese a 5,4%")
434976          ch = rj.get("chandrasekhar_sqrt2_stress") or {}
434977          add("chandrasekhar_sqrt2", "results.json chandrasekhar_sqrt2_stress", None, None, None, 1, "A8_NEGATIVO_DO_ARTEFATO",
434978              "1/sqrt2 de Fresnel e mu_e = 2 (fisica conhecida); desvio %.2f%%" % (ch.get("deviation_first_principles_pct") or float("nan")))
434979          # v392 AO LADO (13/10/2026, gerencia c1, em nome proprio) [registro sn_ia_v388_viability_v392; auditoria A_SN c1, RECALCULO_A_SN.json sha16
434980          # 0b708128e04b886b, lido]: o residuo de ~0,35 por cento (Chandrasekhar sqrt2, classe A8) NAO se explica por Coulomb: a correcao de Coulomb (Chamel, eq.
434981          # 38) vale -2,24 por cento (C, Z=6) e -2,71 por cento (O, Z=8), de sinal OPOSTO ao +0,354 por cento necessario e 6,3 a 7,7 vezes maior; e, com a massa
434982          # atomica m_u (CODATA 2018) no lugar da massa do proton, o desvio de raiz de 2 vira +1,12 por cento [REAL, recalculo da auditoria; formula de Coulomb
434983          # [KNOWN]]. A classe A8 e o -0,35 por cento ficam como estavam; nada entra na conjunta.
434984          hn = (rj.get("halfnat_closure") or {}).get("mirror_channel") or {}
434985          add("meia_nat_espelho", "results.json halfnat_closure.mirror_channel", None, None, None, 1, "A1_IDENTIDADE_POR_CONSTRUCAO", "identidades do canal (residuos ~1e-16)")
434986          if isinstance(hn.get("fixed_point_err"), (int, float)) and hn["fixed_point_err"] > 0: naive.append(("meia_nat_fixed_point", hn["fixed_point_err"]))
434987          mp = rj.get("multiprobe_D1_D9") or {}
434988          d1 = mp.get("D1") or {}
434989          _h0c = d1.get("H0_CMB_input")
434990          _okh = all(isinstance(d1.get(k), (int, float)) for k in ("H0_local_observed", "sigma_local", "H0_CMB_input"))
434991          add("h0_escada_1pz_beta", "results.json multiprobe_D1_D9.D1", (d1["H0_local_observed"] / _h0c) if _okh else None,
434992              (d1["sigma_local"] / _h0c) if _okh else None, d1.get("ratio_predicted"), 1, "A2_LIDO_ANTES_DE_CRAVADO",
434993              "o v22 (23/12/2025) leu alpha2 = 0,012039 da propria tensao antes do MCMC da Cruz (19/01/2026); lei D1a = CONJECTURA")
434994          cl = (mp.get("beta_cross_lock") or {}).get("entries") or []
434995          for e in cl:
434996              dom = str(e.get("domain"))
434997              regra = ("A1_IDENTIDADE_POR_CONSTRUCAO" if "BBN" in dom else "A3_APOSENTADO" if ("CMB" in dom or "DESI" in dom) else
434998                       "A2_LIDO_ANTES_DE_CRAVADO" if "H0" in dom else "A5_NAO_DISCRIMINANTE")
434999              add("crosslock_" + dom.split(" ")[0].lower(), "results.json beta_cross_lock", e.get("beta"), e.get("sigma"), beta, 1, regra,
435000                  {"A1_IDENTIDADE_POR_CONSTRUCAO": "chi2(beta_TGL) = 0 por identidade algebrica (auditoria v154 a)",
435001                   "A3_APOSENTADO": "CMB aposentado por proveniencia; DESI com r_d congelado inverte de sinal (auditoria v154 b, d)",
435002                   "A2_LIDO_ANTES_DE_CRAVADO": "ver h0_escada", "A5_NAO_DISCRIMINANTE": "sigma >> beta"}[regra])
435003          er = rj.get("errata_refutations") or {}
435004          add("errata_formas_ABC", "results.json errata_refutations", None, None, None, 1, "A3_APOSENTADO",
435005              "; ".join("%s %s" % (k, str((er.get(k) or {}).get("verdict"))[:20]) for k in ("form_A_mu_z", "form_B_E2_z", "form_C_Fresnel")))
435006      adm = [c for c in inv if c["admissible"]]
435007      primary = _jc_measure(inv, thr, zmax, W)
435008      inv_h0 = [dict(c, admissible=(c["admissible"] or c["id"] == "h0_escada_1pz_beta")) for c in inv]
435009      grid = {}
435010      for wn, wv in (("ln10", math.log(10.0)), ("ln100", math.log(100.0)), ("ln1e4", math.log(1e4))):
435011          for nf in (1, 10, 100):
435012              m = _jc_measure(inv, thr, zmax, wv, nf)
435013              grid["W=%s,N=%d" % (wn, nf)] = {"p_joint": m["p_joint"], "boolean": m["boolean"]}
435014      with_h0 = _jc_measure(inv_h0, thr, zmax, W)
435015      generous_ch = [dict(c, admissible=((c["admissible"] or c["id"] == "h0_escada_1pz_beta") and _jc_channel_p(c, math.log(1e4), 1) < 1.0)) for c in inv]
435016      generous = _jc_measure(generous_ch, thr, zmax, math.log(1e4), 1)
435017      naive_prod = None
435018      if naive:
435019          naive_prod = 1.0
435020          for _, r in naive: naive_prod *= r
435021      # controles da propria funcao booleana (vivos)
435022      pr = 1.0
435023      syn_ok = [{"id": "s%d" % i, "obs": 1.0 + 1e-9, "sigma": 1e-9, "pred": 1.0, "n_forms": 1, "admissible": True} for i in range(6)]
435024      syn_bad = syn_ok[:5] + [{"id": "s_bad", "obs": 1.0 + 5e-9, "sigma": 1e-9, "pred": 1.0, "n_forms": 1, "admissible": True}]
435025      stuffed = inv + [{"id": "id%d" % i, "obs": None, "sigma": None, "pred": None, "n_forms": 1, "admissible": False, "rule": "A1_IDENTIDADE_POR_CONSTRUCAO"} for i in range(100)]
435026      ctrl = {
435027          "C1_canais_sinteticos_precisos_e_consistentes_saem_True": tgl_joint_coincidence_boolean(syn_ok, thr, zmax, W) is True,
435028          "C2_um_canal_a_5_sigma_derruba_para_False": tgl_joint_coincidence_boolean(syn_bad, thr, zmax, W) is False,
435029          "C3_cem_identidades_por_construcao_nao_mudam_a_saida": tgl_joint_coincidence_boolean(stuffed, thr, zmax, W) == primary["boolean"],
435030          "C4_sem_canal_admissivel_sai_False": tgl_joint_coincidence_boolean([], thr, zmax, W) is False,
435031      }
435032      pj = primary["p_joint"]; zm = primary["max_abs_z"]
435033      if rj is None:
435034          outcome = "AWAITING_RESULT_FILE"
435035      elif not adm:
435036          outcome = "INCONCLUSIVE_NO_ADMISSIBLE_CHANNEL"
435037      elif pj < thr:
435038          outcome = "JOINT_COINCIDENCE_EXCLUDED_AT_THRESHOLD__" + ("CONSISTENT" if (zm is None or zm < zmax) else "INCONSISTENT")
435039      else:
435040          outcome = "JOINT_COINCIDENCE_NOT_EXCLUDED_AT_THRESHOLD"
435041      checks = [
435042          ("protocolo pre-registrado presente e hasheado", bool(phash) and proto.get("version") == "JOINT_COINCIDENCE_V1"),
435043          ("results.json do Artigo A lido por hash", rj_sha is not None),
435044          ("beta em runtime", abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) < 1e-18),
435045          ("todo canal do inventario classificado por uma das nove regras ou admitido", all(c["admissible"] or str(c["rule"]) in (proto.get("admission_rules") or {}) for c in inv)),
435046          ("os quatro controles da funcao booleana passam", all(ctrl.values())),
435047          ("veredito permitido e nunca CONFIRMED", outcome in proto.get("allowed_verdicts", []) and "CONFIRMED" not in outcome),
435048      ]
435049      all_v = all(v for _, v in checks)
435050      fmt = lambda x: ("%.3g" % x) if isinstance(x, (int, float)) else "n/d"
435051      return {
435052          "protocol_hash": phash, "results_json_path": rj_path, "results_json_sha16": rj_sha, "beta_runtime": beta,
435053          "threshold": thr, "z_max": zmax, "W_primary_ln": W,
435054          "inventory": inv, "n_inventory": len(inv), "n_admissible": len(adm),
435055          "rule_counts": {r: sum(1 for c in inv if c["rule"] == r) for r in sorted(set(str(c["rule"]) for c in inv if c["rule"]))},
435056          "primary": primary, "with_H0_ladder": with_h0, "generous": generous, "sensitivity_grid": grid,
435057          "naive_product_INVALID": {"value": naive_prod, "factors": naive,
435058                                    "why_invalid": "residuo numerico de identidade por construcao nao e' probabilidade de coincidencia: sob qualquer hipotese ele sai ~1e-15"},
435059          "boolean_io": {"entrada": "%d canais admissiveis; limiar %s; z_max %s" % (len(adm), thr, zmax), "saida": primary["boolean"]},
435060          "controls_of_the_boolean": ctrl,
435061          "outcome": outcome, "checks": checks, "all_verified": all_v,
435062          "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": time.time() - t0,
435063          "verdict": ("TGL_JOINT_COINCIDENCE_V1__RESULT__%s__P_JOINT_%s__MAX_Z_%s__BOOLEAN_%s__ADMISSIBLE_%d_OF_%d__NAIVE_PRODUCT_INVALID__GATE_UNTOUCHED"
435064                      % (outcome, fmt(pj).replace(".", "P").replace("-", "M"), fmt(zm).replace(".", "P"), primary["boolean"], len(adm), len(inv)))
435065                     if all_v else "JOINT_COINCIDENCE_RESULT_NOT_SEALED_THIS_RUN",
435066      }
435067  
435068  def _unified_main():
435069      main()
435070      _st = selftest_fail_closed()   # v31: o antigo run_v22.ps1 vive AQUI dentro
435071      # v142: o veredito do autoteste ENTRA no selo (antes: so impresso) e um
435072      # FAIL reprova o PROCESSO (fail-closed ate o fim do rito)
435073      try:
435074          _sp = _v414_seal_tmp()
435075          if _st is not None and os.path.exists(_sp):
435076              with open(_sp, "r", encoding="utf-8") as _fh:
435077                  _seal = json.load(_fh)
435078              _seal["fail_closed_selftest"] = _st
435079              if _st == _V417_INHERITED:
435080                  _seal["selftest_inheritance_v417"] = dict(_V417_SELFTEST_INHERITANCE)
435081              with open(_sp, "w", encoding="utf-8") as _fh:
435082                  json.dump(_seal, _fh, indent=2)
435083              print("[selo] fail_closed_selftest registrado no selo: %s" % _st)
435084      except Exception as _e:
435085          print("[selo] AVISO: nao consegui registrar o selftest no selo: %r" % _e)
````
