<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 542 de 542 · reading edition, part 542 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 489.432 a 489.901 do um.py; bytes [84062255, 84107091) da fonte (o original exato desta faixa: `curl -L -r 84062255-84107090 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_h2_reproduction_protocol` (l. 489.477), `prove_h2_reproduction_result` (l. 489.511), `_jc_beta` (l. 489.553), `_jc_fisher_survival` (l. 489.558), `_jc_channel_p` (l. 489.569), `tgl_joint_coincidence_boolean` (l. 489.583), `_jc_measure` (l. 489.601), `prove_joint_coincidence_protocol` (l. 489.614), `prove_joint_coincidence_result` (l. 489.666), `_unified_main` (l. 489.825)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0541.md · seguinte · next: — · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0542.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
489432      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
489433              "why_outside_contour": "cosmologia jamais vira prova matematica; o fundo comprimido e aproximacao declarada"}
489434      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash o relatorio do script de maio (worker corrigido em copia) e aplica a matriz da emenda (%s)" % ph,
489435            "distincao": "[REAL] fundo (aqui) vs perturbacao (Nivel 2, N2_INCAPAZ): testes conjugados"}
489436      rj, rhash = _read_external_json_with_hash(res_p)
489437      if rj is None:
489438          return dict(base, verdict="TGL_D1_CAMB_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado D1_CAMB_V2 em cache/d1_camb", False)], statuses=st, runtime_s=float(time.time() - _t0))
489439      rep = rj.get("report") or {}; p1 = rep.get("phase1") or {}; p2 = rep.get("phase2") or {}; p3 = rep.get("phase3") or {}; inst = rj.get("instrument") or {}; sc = rj.get("scripts") or {}; wu = sc.get("worker_used") or {}
489440      bt = (rep.get("metadata") or {}).get("beta_TGL_theory"); chi_l = (p1.get("LCDM_bestfit") or {}).get("chi2")
489441      checks = [("resultado V2 lido por hash (%s)" % rhash, True),
489442                ("beta do script de maio == beta recomputado", bool(isinstance(bt, (int, float)) and abs(float(bt) - beta) < 1e-12)),
489443                ("worker usado == worker corrigido amarrado no protocolo (sha256); script de maio intocado (sha256 e mtime de 2026-05)", bool(wu.get("sha256") == pr.get("fixed_worker_sha256") and wu.get("is_may_original") is False and str((sc.get("tgl_mcmc_camb_v2") or {}).get("mtime", "")).startswith("2026-05") and str((sc.get("tgl_camb_worker") or {}).get("mtime", "")).startswith("2026-05"))),
489444                ("fases 1 e 2 com best-fits bem-sucedidos; bondade de ajuste chi^2_LCDM <= %.0f" % float(crit.get("gof_chi2_lcdm_max", 48.0)), bool((p1.get("LCDM_bestfit") or {}).get("success") and (p1.get("TGL_bestfit") or {}).get("success") and (p2.get("LCDM_bestfit_planck_only") or {}).get("success") and (p2.get("TGL_bestfit_planck_only") or {}).get("success") and isinstance(chi_l, (int, float)) and chi_l <= float(crit.get("gof_chi2_lcdm_max", 48.0)))),
489445                ("fase 3 (MCMC beta livre) presente e convergida", bool(p3 and float(crit.get("acceptance_min", 0.1)) <= float(p3.get("acceptance_fraction_mean", -1)) <= float(crit.get("acceptance_max", 0.7)) and int(p3.get("chain_size", 0)) >= int(crit.get("chain_min", 38400)))),
489446                ("returncode 0 e instrumento camb + emcee", rj.get("returncode") == 0 and bool(inst.get("camb") and inst.get("emcee"))), ("nenhum veredito proibido por construcao", True)]
489447      all_v = bool(all(v for _, v in checks))
489448      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
489449      d = p1.get("delta_chi2"); reasons = []
489450      if not (isinstance(chi_l, (int, float)) and chi_l <= float(crit.get("gof_chi2_lcdm_max", 48.0))): reasons.append("chi^2 LCDM %s > %.0f (bondade de ajuste)" % (_f(chi_l, 1), float(crit.get("gof_chi2_lcdm_max", 48.0))))
489451      if reasons or not isinstance(d, (int, float)): bf = "INCONCLUSIVE_SYSTEMATICS"
489452      elif d >= float(crit.get("delta_chi2_5sigma", 25.0)): bf = "D1_LCDM_PREFERRED_5SIGMA"
489453      elif d <= -float(crit.get("delta_chi2_5sigma", 25.0)): bf = "D1_TGL_BACKGROUND_PREFERRED_5SIGMA"
489454      elif abs(d) >= float(crit.get("delta_chi2_2sigma", 4.0)): bf = "D1_TENSION_2_TO_5_SIGMA"
489455      else: bf = "D1_NOT_DISTINGUISHED"
489456      sm = (p3.get("summary") or {}).get("beta") or {}; med = sm.get("median"); sg = (0.5 * (sm.get("sigma_lower", 0) + sm.get("sigma_upper", 0))) if sm else None
489457      if reasons or not p3 or not isinstance(med, (int, float)) or not sg: mc = "INCONCLUSIVE_SYSTEMATICS"
489458      else:
489459          zt = abs(med - beta) / sg
489460          if zt > 5.0: mc = "D1_BETA_FALSIFIED"
489461          elif sg > beta: mc = "D1_BETA_INCAPAZ"
489462          elif sg <= beta / 2.0 and zt <= 3.0: mc = "D1_BETA_NOT_FALSIFIED_POWERED"
489463          elif zt > 3.0: mc = "D1_BETA_TENSION"
489464          else: mc = "D1_BETA_INCONCLUSIVE"
489465      h0 = {"LCDM_bestfit": (p2.get("LCDM_bestfit_planck_only") or {}).get("H0"), "TGL_bestfit": (p2.get("TGL_bestfit_planck_only") or {}).get("H0")}; tens = {k: p2.get(k) for k in ("tension_LCDM_sigma", "tension_TGL_sigma", "tension_zero_free_sigma") if k in p2}
489466      verdict = ("TGL_D1_CAMB_V2__RESULT_READ_BY_HASH__BESTFIT_%s__DELTA_CHI2_%s__MCMC_%s__BETA_%s_PM_%s__GATE_UNTOUCHED"
489467                 % (bf, _f(d, 2).replace(".", "P").replace("-", "M"), mc, _f(med, 4).replace(".", "P").replace("-", "M") if isinstance(med, (int, float)) else "NA", _f(sg, 4).replace(".", "P") if sg else "NA")) if all_v else "TGL_D1_CAMB_RESULT_V2_NOT_SEALED_THIS_RUN"
489468      statuses = dict(st)
489469      statuses["resultado"] = ("[REAL, lido] V2 (worker corrigido): fase 1 (Planck + DESI + SH0ES): chi^2 LCDM %s, TGL(beta fixo) %s, Delta chi^2 = %s => %s; fase 2 (sem SH0ES): H0 LCDM %s, TGL %s; tensoes vs SH0ES %s; fase 3 (beta livre): beta = %s +%s -%s (sigma media %s; alpha sqrt(e) = %s; %s sigma), aceitacao %s, cadeia %s => %s%s; tempo %s s"
489470                               % (_f(chi_l, 3), _f((p1.get("TGL_bestfit") or {}).get("chi2"), 3), _f(d, 3), bf, _f(h0.get("LCDM_bestfit"), 3), _f(h0.get("TGL_bestfit"), 3), {k: _f(v, 2) for k, v in tens.items()},
489471                                  _f(med, 5), _f(sm.get("sigma_upper"), 5), _f(sm.get("sigma_lower"), 5), _f(sg, 5), _f(beta, 5), _f((abs(med - beta) / sg) if (isinstance(med, (int, float)) and sg) else None, 2), _f(p3.get("acceptance_fraction_mean"), 3), p3.get("chain_size"), mc, (" [%s]" % "; ".join(reasons) if reasons else ""), _f(rj.get("runtime_s"), 0)))
489472      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), instrument=inst, scripts=sc, reasons=reasons,
489473                  bestfit_outcome=bf, mcmc_outcome=mc, delta_chi2=d, chi2=dict(LCDM=chi_l, TGL=(p1.get("TGL_bestfit") or {}).get("chi2")), h0_no_sh0es=h0, tensions=tens,
489474                  beta_posterior=dict(median=med, sigma=sg, lo16=sm.get("lo16"), hi84=sm.get("hi84")), mcmc=dict(acceptance=p3.get("acceptance_fraction_mean"), chain_size=p3.get("chain_size"), time_s=p3.get("time_seconds")), pipeline_runtime_s=rj.get("runtime_s"))
489475  
489476  
489477  def prove_h2_reproduction_protocol(ONE):
489478      """v350 -- A REPRODUCAO DE H2 (Echo Ratio -> alpha^2) COM PYCBC E DADOS REAIS, PRE-REGISTRADA [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno].
489479      O quinto dos testes que aguardavam o instrumento (ordem do operador, 10/09/2026): os analisadores de eco de janeiro de 2026 (Echo Analyzer v8:
489480      «quando correlacao > 0,99, E_res/E_total -> alpha^2 = 0,012») e o Protocolo #12 de fevereiro (Tgl_gw_echo_unification_v1.py, H2: «a fase
489481      pos-ringdown apresenta Echo Ratio -> alpha^2»; h2_ok = desvio < 30% e correlacao > 0,90), que sem pycbc corriam em modo SINTETICO (gerador
489482      consistente + ruido). O que se testa aqui, com o `_echo_analysis` do proprio script COPIADO sem alteracao: (A) o sintetico fiel (ruido 0,1, sem
489483      eco, como no analyze) e dois niveis de ruido de controlo (0,05 e 0,2) -- se a razao seguir noise_level^2, o «alpha^2» era o ruido escolhido;
489484      (B) o dado REAL bruto, como o script faria com pycbc (janela [-2, +1] s, sem branqueamento, template pycbc); (C) o dado real BRANQUEADO com o
489485      template branqueado (a versao justa); (D) fora da fonte. Vereditos: H2_IDENTITY_RETIRED (sintetico segue noise^2 E o real branqueado esta a
489486      >= 5 sigma de alpha^2), H2_REAL_CONSISTENT_WITH_ALPHA2 (real branqueado a <= 2 sigma de alpha^2 e distinguivel do fora da fonte a >= 5 sigma;
489487      nunca CONFIRMED), H2_REAL_NOT_ALPHA2 (real >= 5 sigma de alpha^2 mas sintetico nao segue noise^2), INCONCLUSIVE_SYSTEMATICS (< 10 eventos,
489488      ou template pycbc ausente em > 20%). beta jamais literal. CONFIRMED proibido."""
489489      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489490      proto = {
489491          "version": "H2_REPRODUCTION_V1", "status": "PRE_REGISTERED_BEFORE_DATA_READ",
489492          "form_of": "Tgl_gw_echo_unification_v1.py (fev/2026) H2 + TGL_Echo_Analyzer_v8.py (jan/2026): E_res/E_total -> alpha^2, com _echo_analysis copiada sem alteracao",
489493          "hypothesis_2026_CONJECTURE": {"claim": "Echo Ratio = E_res/E_total -> alpha^2 = beta apos subtrair o template alinhado e escalado", "h2_ok": "desvio < 30% e correlacao > 0,90", "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime"},
489494          "modes": {"A_synthetic": "gerador consistente do script (add_echo = False; noise_level 0,1 como no analyze; controlos 0,05 e 0,2) vs template sem ruido",
489495                    "B_real_raw": "strain do cache na janela [-2, +1] s do GPS, sem branqueamento (como o loader de fevereiro), vs template pycbc get_td_waveform (IMRPhenomD; massas de fonte, como no script)",
489496                    "C_real_whitened": "strain branqueado (PSD Welch pre-evento; 20-1024 Hz) vs template branqueado com a mesma PSD", "D_off_source": "janelas branqueadas em -10 s e -7 s, mesmo template"},
489497          "events": "catalogo de 12 do script (os presentes no cache) e catalogo completo; L1 e H1", "instrument": "pycbc (venv proprio /opt/pycbc_env), lalsuite",
489498          "aggregation": "por modo: media, sd, n, fracao h2_ok; z_C = (media_C - beta)/(sd/sqrt n); z_C_vs_D; sintetico segue noise^2 se |media - noise^2|/noise^2 < 0,3 nos tres niveis",
489499          "criteria": {"min_events": 10, "max_template_fail_frac": 0.2, "retire_z": 5.0, "consistent_z": 2.0, "off_z": 5.0, "noise_sq_tol": 0.3},
489500          "allowed_verdicts": ["H2_IDENTITY_RETIRED", "H2_REAL_CONSISTENT_WITH_ALPHA2", "H2_REAL_NOT_ALPHA2", "INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"],
489501          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
489502          "what_it_cannot_do": "nao mede o eco (isso e das v341-v348, com a amplitude do kernel e nulos): so diz se a estatistica de 2026 media o que dizia medir",
489503      }
489504      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
489505      checks = [("protocolo pre-registrado e hasheado (%s)" % ph, True), ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)), ("nenhum veredito proibido por construcao", True)]
489506      all_v = bool(all(v for _, v in checks))
489507      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
489508              "verdict": ("TGL_H2_REPRODUCTION_V1__PROTOCOL_PRE_REGISTERED_%s__FEB_2026_ECHO_ANALYSIS_COPIED__REAL_DATA_WITH_PYCBC__GATE_UNTOUCHED" % ph) if all_v else "TGL_H2_REPRODUCTION_PROTOCOL_NOT_SEALED_THIS_RUN"}
489509  
489510  
489511  def prove_h2_reproduction_result(ONE, protocol_record=None):
489512      """v350 -- o resultado da reproducao de H2 (pipeline externo h2_reproduction_v1.py no WSL, pycbc), lido por hash e julgado pela matriz."""
489513      _t0 = time.time()
489514      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
489515      proto = protocol_record or prove_h2_reproduction_protocol(ONE); ph = proto.get("protocol_hash"); crit = (proto.get("protocol") or {}).get("criteria") or {}
489516      res_p = os.path.join(CACHE, "gw", "H2_REPRODUCTION_V1_RESULT.json")
489517      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
489518              "why_outside_contour": "a hipotese de 2026 e CONJECTURE sobre uma estatistica; nada aqui move a matematica nem mede o eco"}
489519      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (%s)" % ph,
489520            "genealogia": "[REAL] v340 retirou o «100 sigma» de dezembro como identidade + teto; aqui fecha-se a linha de janeiro/fevereiro (E_res/E_total -> alpha^2) com o instrumento que faltava"}
489521      rj, rhash = _read_external_json_with_hash(res_p)
489522      if rj is None:
489523          return dict(base, verdict="TGL_H2_REPRODUCTION_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado H2_REPRODUCTION_V1 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
489524      sm = rj.get("summary") or {}; A = sm.get("all") or {}; inst = rj.get("instrument") or {}; sc = rj.get("scripts") or {}
489525      n_ok = sm.get("n_events_ok") or 0; n_fail = sm.get("n_no_template") or 0; frac_fail = (n_fail / (n_ok + n_fail)) if (n_ok + n_fail) else 1.0
489526      checks = [("resultado lido por hash (%s)" % rhash, True),
489527                ("beta do resultado == beta recomputado", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15)),
489528                ("instrumento pycbc; scripts de jan/fev com sha256", bool(inst.get("pycbc") and all(len(str((sc.get(k) or {}).get("sha256", ""))) == 64 for k in ("unification_feb2026", "analyzer_v8_jan2026")))),
489529                (">= %d eventos com template; falhas de template <= %.0f%%" % (int(crit.get("min_events", 10)), 100 * float(crit.get("max_template_fail_frac", 0.2))), bool(n_ok >= int(crit.get("min_events", 10)) and frac_fail <= float(crit.get("max_template_fail_frac", 0.2)))),
489530                ("os quatro modos presentes (sintetico 3 niveis, bruto, branqueado, fora da fonte)", bool(all((A.get(k) or {}).get("n") for k in ("synthetic_0.1", "synthetic_0.05", "synthetic_0.2", "real_raw", "real_whitened", "off_source")))),
489531                ("nenhum veredito proibido por construcao", True)]
489532      all_v = bool(all(v for _, v in checks))
489533      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
489534      zb = A.get("z_whitened_vs_beta"); zo = A.get("z_whitened_vs_off"); tracks = A.get("synthetic_tracks_noise_sq")
489535      reasons = []
489536      if not (n_ok >= int(crit.get("min_events", 10)) and frac_fail <= float(crit.get("max_template_fail_frac", 0.2))): reasons.append("%s eventos / %.0f%% sem template" % (n_ok, 100 * frac_fail))
489537      if reasons or zb is None: outcome = "INCONCLUSIVE_SYSTEMATICS"
489538      elif tracks is True and abs(zb) >= float(crit.get("retire_z", 5.0)): outcome = "H2_IDENTITY_RETIRED"
489539      elif abs(zb) <= float(crit.get("consistent_z", 2.0)) and zo is not None and abs(zo) >= float(crit.get("off_z", 5.0)): outcome = "H2_REAL_CONSISTENT_WITH_ALPHA2"
489540      elif abs(zb) >= float(crit.get("retire_z", 5.0)): outcome = "H2_REAL_NOT_ALPHA2"
489541      else: outcome = "INCONCLUSIVE_SYSTEMATICS"
489542      s01, s005, s02 = A.get("synthetic_0.1") or {}, A.get("synthetic_0.05") or {}, A.get("synthetic_0.2") or {}; rr, rw, ro = A.get("real_raw") or {}, A.get("real_whitened") or {}, A.get("off_source") or {}
489543      verdict = ("TGL_H2_REPRODUCTION_V1__RESULT_READ_BY_HASH__%s__SYNTHETIC_%s__REAL_WHITENED_%s__OFF_%s__Z_VS_ALPHA2_%s__GATE_UNTOUCHED"
489544                 % (outcome, _f(s01.get("mean"), 4).replace(".", "P"), _f(rw.get("mean"), 3).replace(".", "P"), _f(ro.get("mean"), 3).replace(".", "P"), _f(zb, 1).replace(".", "P").replace("-", "M"))) if all_v else "TGL_H2_REPRODUCTION_RESULT_NOT_SEALED_THIS_RUN"
489545      statuses = dict(st)
489546      statuses["resultado"] = ("[REAL, lido] %s eventos com template pycbc (%s sem): SINTETICO (como o script): ruido 0,1 -> E_res/E_total = %s (h2_ok em %s%%); ruido 0,05 -> %s; 0,2 -> %s; segue noise^2: %s. REAL BRUTO (como o script faria): %s (correlacao %s; h2_ok %s%%). REAL BRANQUEADO: %s +- %s (n=%s; correlacao %s; h2_ok %s%%); FORA DA FONTE: %s; z vs alpha^2 = %s; z vs fora da fonte = %s => %s%s"
489547                               % (n_ok, n_fail, _f(s01.get("mean")), _f(100 * (A.get("synthetic_0.1_h2ok_frac") or 0), 0), _f(s005.get("mean")), _f(s02.get("mean")), tracks, _f(rr.get("mean")), _f((A.get("real_raw_corr") or {}).get("mean"), 3), _f(100 * (A.get("real_raw_h2ok_frac") or 0), 0),
489548                                  _f(rw.get("mean")), _f(rw.get("sd")), rw.get("n"), _f((A.get("real_whitened_corr") or {}).get("mean"), 3), _f(100 * (A.get("real_whitened_h2ok_frac") or 0), 0), _f(ro.get("mean")), _f(zb, 1), _f(zo, 1), outcome, (" [%s]" % "; ".join(reasons) if reasons else "")))
489549      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), instrument=inst, scripts=sc,
489550                  summary_all=A, summary_script_catalog=sm.get("script_catalog"), n_events_ok=n_ok, n_no_template=n_fail, outcome=outcome, reasons=reasons, z_vs_alpha2=zb, z_vs_off=zo, synthetic_tracks_noise_sq=tracks)
489551  
489552  
489553  def _jc_beta():
489554      """beta_TGL em runtime (jamais literal)."""
489555      return SEALED_CODATA_ALPHA * math.sqrt(math.e)
489556  
489557  
489558  def _jc_fisher_survival(X, k):
489559      """P(chi2 com 2k graus >= X) em forma fechada (graus pares), estavel para caudas pequenas."""
489560      if k <= 0:
489561          return 1.0
489562      h = X / 2.0
489563      term = 1.0; acc = 1.0
489564      for j in range(1, k):
489565          term *= h / j; acc += term
489566      return float(min(1.0, math.exp(-h) * acc))
489567  
489568  
489569  def _jc_channel_p(ch, W, n_forms_override=None):
489570      """p de coincidencia de UM canal sob o nulo log-uniforme de largura W (em ln) em torno da previsao.
489571      p = min(1, 2 r / W), r = max(|ln(obs/pred)|, sigma/|obs|); obs <= 0, sem sigma ou afastamento >= 100% => p = 1 (nao ha coincidencia a pagar).
489572      Correcao de tentativas: p' = 1 - (1 - p)^N."""
489573      obs, sig, pred = ch.get("obs"), ch.get("sigma"), ch.get("pred")
489574      if not all(isinstance(v, (int, float)) for v in (obs, sig, pred)) or pred <= 0 or obs <= 0 or sig <= 0:
489575          p = 1.0
489576      else:
489577          r = max(abs(math.log(obs / pred)), sig / abs(obs))
489578          p = 1.0 if abs(obs - pred) >= pred else min(1.0, 2.0 * r / W)
489579      N = int(n_forms_override if n_forms_override is not None else ch.get("n_forms", 1))
489580      return float(1.0 - (1.0 - p) ** max(1, N)) if p < 1.0 else 1.0
489581  
489582  
489583  def tgl_joint_coincidence_boolean(channels, threshold=1e-30, z_max=3.0, W=None, n_forms_override=None):
489584      """A FUNCAO BOOLEANA DE ENTRADA E SAIDA (ordem do operador, 14/09/2026).
489585      ENTRADA: lista de canais {obs, sigma, pred, n_forms, admissible}; limiar da probabilidade conjunta; z maximo de consistencia.
489586      SAIDA: True  <=> ha pelo menos um canal admissivel, a probabilidade conjunta de coincidencia (Fisher sobre TODOS os admissiveis) fica ABAIXO do
489587                       limiar E nenhum canal admissivel contradiz a previsao alem de z_max;
489588             False <=> qualquer uma das tres condicoes falha.
489589      Pode sair False: e' isso que a torna medida (um teste que nao pode falhar nao e' medida)."""
489590      W = W if W is not None else math.log(100.0)
489591      adm = [c for c in channels if c.get("admissible")]
489592      if not adm:
489593          return False
489594      ps = [_jc_channel_p(c, W, n_forms_override) for c in adm]
489595      X = -2.0 * sum(math.log(max(p, 1e-300)) for p in ps)
489596      p_joint = _jc_fisher_survival(X, len(ps))
489597      zs = [abs((c["obs"] - c["pred"]) / c["sigma"]) for c in adm if isinstance(c.get("sigma"), (int, float)) and c["sigma"] > 0 and isinstance(c.get("obs"), (int, float))]
489598      return bool(p_joint < threshold and (max(zs) if zs else 0.0) < z_max)
489599  
489600  
489601  def _jc_measure(channels, threshold, z_max, W, n_forms_override=None):
489602      adm = [c for c in channels if c.get("admissible")]
489603      rows = []
489604      for c in adm:
489605          z = ((c["obs"] - c["pred"]) / c["sigma"]) if (isinstance(c.get("sigma"), (int, float)) and c["sigma"] > 0) else None
489606          rows.append({"id": c["id"], "p_channel": _jc_channel_p(c, W, n_forms_override), "z_vs_prediction": z})
489607      X = -2.0 * sum(math.log(max(r["p_channel"], 1e-300)) for r in rows)
489608      pj = _jc_fisher_survival(X, len(rows)) if rows else None
489609      zmax = max((abs(r["z_vs_prediction"]) for r in rows if r["z_vs_prediction"] is not None), default=None)
489610      return {"k_admissible": len(rows), "per_channel": rows, "fisher_X": X, "p_joint": pj, "max_abs_z": zmax,
489611              "boolean": tgl_joint_coincidence_boolean(channels, threshold, z_max, W, n_forms_override)}
489612  
489613  
489614  def prove_joint_coincidence_protocol(ONE):
489615      """v352 -- A PROBABILIDADE CONJUNTA, PRE-REGISTRADA [ADITIVO; nao gateia 1=1; fora do contorno].
489616      Ordem do operador (14/09/2026): «quanto a probabilidade conjunta que eu disse ser 10 elevado a menos 30 eu quero medir expressamente no um.py
489617      [...] e quero considerar na medida o que foi produzido no artigo tgl_paper_unified.py [...] o Kubo de Mori e mais um monte de coisa [...] e com
489618      isso, eu quero colocar uma funcao booleana no codigo de entrada e saida». O protocolo fixa, ANTES da conta: o nulo, a estatistica, as regras de
489619      admissao de cada canal, o limiar e a grade de sensibilidade. NAO-CEGO DECLARADO: as regras foram escritas por quem ja leu os valores selados
489620      (auditoria v154, D1 v349, NEUTRINO_M2_V2, Artigo A); a cegueira vale para as medidas futuras."""
489621      t0 = time.time()
489622      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
489623      protocol = {
489624          "version": "JOINT_COINCIDENCE_V1",
489625          "question": "a concordancia conjunta dos canais com beta_TGL = alpha*sqrt(e) e explicavel por coincidencia? e os canais sao consistentes com a previsao?",
489626          "null_H0": "cada canal: o valor verdadeiro nao guarda relacao com beta; log-uniforme numa largura W (em ln) em torno da previsao; W primario = ln(100) (uma decada de cada lado)",
489627          "per_channel_p": "p = min(1, 2 r / W), r = max(|ln(obs/pred)|, sigma/|obs|); obs <= 0, sem sigma ou afastamento >= 100% => p = 1",
489628          "trials": "p' = 1 - (1 - p)^N; N = 1 para forma pura em beta; N = 10 quando a forma carrega escolha declarada ([NORM]/[INPUT]: escala, fator angular)",
489629          "statistic": "Fisher: X = -2 sum ln p' sobre TODOS os canais admissiveis (inclusive os de p = 1); p_conjunta = P(chi2_2k >= X)",
489630          "consistency": "z = (obs - pred)/sigma por canal admissivel; consistente sse max|z| < 3",
489631          "threshold_INPUT": "1e-30 -- o valor declarado pelo operador em 14/09/2026 [INPUT]; e' limiar de decisao, nao resultado",
489632          "boolean": "tgl_joint_coincidence_boolean(canais, limiar, z_max) -> True sse (k >= 1) e (p_conjunta < limiar) e (max|z| < z_max)",
489633          "admission_rules": {
489634              "A1_IDENTIDADE_POR_CONSTRUCAO": "beta entra como entrada ou alvo do calculo (residuo numerico ~1e-15 NAO e' probabilidade) => fora",
489635              "A2_LIDO_ANTES_DE_CRAVADO": "canal usado para LER o valor antes do MCMC que o cravou (precedencia datada) => fora",
489636              "A3_APOSENTADO": "aposentado por errata, proveniencia ou auditoria => fora",
489637              "A4_RECUSADO_PELO_GATE": "o proprio rito recusou por sistematica (INCONCLUSIVE_SYSTEMATICS) => fora",
489638              "A5_NAO_DISCRIMINANTE": "sigma >= beta para medida direta de beta, teste unilateral que o LCDM tambem satisfaz, ou sem poder declarado => fora da conjunta (registrado)",
489639              "A6_AGUARDANDO": "predicao travada aguardando revelacao ou protocolo armado nao executado => fora",
489640              "A7_DEPENDENTE": "canais que partilham dado entram UMA vez: a combinacao mais recente do grupo",
489641              "A8_NEGATIVO_DO_ARTEFATO": "o proprio artefato declara nao-concordancia (negativo honesto) => fora da conjunta, registrado",
489642              "A9_SEM_INCERTEZA": "valor sem sigma registrado => nao computavel, registrado",
489643          },
489644          "sensitivity_grid_declared": {"W_ln": ["ln 10", "ln 100", "ln 1e4"], "N_forms": [1, 10, 100],
489645                                        "variants": ["primario", "+ H0 (sem A2)", "generoso: N=1, W=ln 1e4, so canais com p<1"]},
489646          "diagnostic_declared": "produto_ingenuo_INVALIDO: o produto dos residuos numericos das identidades por construcao, exibido para mostrar de onde vem uma ordem 1e-30 e por que nao e' probabilidade",
489647          "allowed_verdicts": ["JOINT_COINCIDENCE_EXCLUDED_AT_THRESHOLD__CONSISTENT", "JOINT_COINCIDENCE_EXCLUDED_AT_THRESHOLD__INCONSISTENT",
489648                               "JOINT_COINCIDENCE_NOT_EXCLUDED_AT_THRESHOLD", "INCONCLUSIVE_NO_ADMISSIBLE_CHANNEL", "AWAITING_RESULT_FILE"],
489649          "forbidden_verdicts": ["CONFIRMED", "PROVED", "TGL_CONFIRMED_BY_PROBABILITY"],
489650          "not_blind_declaration": "as regras foram escritas por quem ja leu os valores selados; a cegueira vale a partir desta emissao",
489651      }
489652      phash = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
489653      checks = [
489654          ("beta em runtime (alpha CODATA 2018 * sqrt(e))", abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) < 1e-18),
489655          ("limiar declarado pelo operador registrado como INPUT", protocol["threshold_INPUT"].startswith("1e-30")),
489656          ("nove regras de admissao escritas antes da conta", len(protocol["admission_rules"]) == 9),
489657          ("CONFIRMED proibido por construcao", "CONFIRMED" in protocol["forbidden_verdicts"]),
489658      ]
489659      all_v = all(v for _, v in checks)
489660      return {"protocol": protocol, "protocol_hash": phash, "checks": checks, "all_verified": all_v,
489661              "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": time.time() - t0,
489662              "verdict": ("TGL_JOINT_COINCIDENCE_V1__PROTOCOL_PRE_REGISTERED_%s__NULL_LOG_UNIFORM__FISHER__NINE_ADMISSION_RULES__THRESHOLD_1E-30_INPUT__NOT_BLIND_DECLARED__GATE_UNTOUCHED" % phash)
489663                         if all_v else "JOINT_COINCIDENCE_PROTOCOL_NOT_SEALED_THIS_RUN"}
489664  
489665  
489666  def prove_joint_coincidence_result(ONE, protocol_record, core):
489667      """v352 -- A PROBABILIDADE CONJUNTA, MEDIDA: o inventario dos canais do um.py e do Artigo A (results.json por hash), a classificacao pelas nove
489668      regras, a conjunta de Fisher, a consistencia, a funcao booleana, a grade de sensibilidade e os controles da propria funcao."""
489669      t0 = time.time()
489670      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
489671      proto = (protocol_record or {}).get("protocol") or {}
489672      phash = (protocol_record or {}).get("protocol_hash")
489673      thr = 1e-30; zmax = 3.0; W = math.log(100.0)
489674      V = lambda k: (core.get(k) or {})
489675      inv = []
489676      def add(cid, fonte, obs=None, sigma=None, pred=None, n_forms=1, regra=None, nota=""):
489677          inv.append({"id": cid, "source": fonte, "obs": obs, "sigma": sigma, "pred": pred, "n_forms": n_forms,
489678                      "rule": regra, "admissible": regra is None, "note": nota})
489679      # --- do um.py (core desta rodada) ---
489680      nm2 = V("neutrino_m2").get("values") or {}
489681      esc = nm2.get("escada_datada") or []
489682      m2p = nm2.get("m2_pred_meV")
489683      glob_ = [e for e in esc if "global" in str(e.get("grupo", ""))]
489684      for e in esc:
489685          if e in glob_:
489686              add("neutrino_m2_global", "core.neutrino_m2 (%s)" % e.get("fonte"), e.get("m2_obs_meV"), e.get("sigma_meV"), m2p, 10, None,
489687                  "m2 = beta*sin45*1 eV; escala 1 eV [NORM] declarada => N = 10")
489688          else:
489689              add("neutrino_m2_" + str(e.get("data")), "core.neutrino_m2 (%s)" % e.get("fonte"), e.get("m2_obs_meV"), e.get("sigma_meV"), m2p, 10, "A7_DEPENDENTE",
489690                  "contido na combinacao global pos-JUNO")
489691      bp = V("d1_camb_result_v2").get("beta_posterior") or {}
489692      add("d1_camb_v2_beta", "core.d1_camb_result_v2 (Planck comprimido + DESI DR1 + SH0ES, reajustado)", bp.get("median"), bp.get("sigma"), beta, 1,
489693          None if (isinstance(bp.get("sigma"), (int, float)) and bp["sigma"] < beta) else "A5_NAO_DISCRIMINANTE", "medida direta de beta")
489694      pa = (V("cosmological_errata_verdict").get("source_INPUT") or {})
489695      add("pantheon_beta", "core.cosmological_errata_verdict (Pantheon canonico 1593)", pa.get("beta_hat"), pa.get("sigma"), beta, 1,
489696          None if (isinstance(pa.get("sigma"), (int, float)) and pa["sigma"] < beta) else "A5_NAO_DISCRIMINANTE", "medida direta de beta")
489697      ea = V("evidence_audit").get("values") or {}
489698      bd = ea.get("bbn_decirc") or {}
489699      add("bbn_decircularizado", "core.evidence_audit (v154)", bd.get("beta_hat"), bd.get("sigma"), beta, 1,
489700          "A5_NAO_DISCRIMINANTE" if not (isinstance(bd.get("sigma"), (int, float)) and bd["sigma"] < beta) else None, "sigma 2,6x beta")
489701      add("cmb_deposito_20mai", "core.evidence_audit (b)", None, None, beta, 1, "A3_APOSENTADO", "grade linear +19,6%; r_s repudiado; shift 16,5%")
489702      add("acustico_quinta_entrada", "core.evidence_audit (c)", ea.get("fifth_entry_live"), None, beta, 1, "A9_SEM_INCERTEZA", "negativa; fora do artigo (D3)")
489703      add("desi_rd_autoconsistente", "core.evidence_audit (d)", (ea.get("rd_sign_flip") or {}).get("autoconsistente"), None, beta, 1, "A9_SEM_INCERTEZA", "inverte o sinal com r_d autoconsistente")
489704      add("piso_dos_vazios_v41", "core.void_density_v41", None, None, beta, 1, "A5_NAO_DISCRIMINANTE", "unilateral: o LCDM tambem respeita o piso")
489705      for k in ("echo_anchored_result_v2", "echo_pe_result_v2", "ringdown_dephasing_result_v2", "gw_echo_rite", "gw_echo_kms_rite"):
489706          add(k, "core." + k, None, None, None, 1, "A4_RECUSADO_PELO_GATE" if "INCONCLUSIVE_SYSTEMATICS" in str(V(k).get("verdict")) + str(V(k).get("outcome")) + str((V(k).get("stack") or {}).get("outcome")) else "A5_NAO_DISCRIMINANTE", str(V(k).get("verdict"))[:80])
489707      add("echo_search_result", "core.echo_search_result", None, None, None, 1, "A5_NAO_DISCRIMINANTE", "sem poder para sqrt(beta)")
489708      add("h2_reproduction_result", "core.h2_reproduction_result", None, None, None, 1, "A3_APOSENTADO", "identidade do nivel de ruido retirada")
489709      add("gw_angular_rite", "core.gw_angular_rite", None, None, None, 1, "A3_APOSENTADO", "o 100 sigma retirado")
489710      add("coma_distance_dephasing", "core.coma_distance_dephasing", None, None, None, 1, "A6_AGUARDANDO", str(V("coma_distance_dephasing").get("verdict"))[:60])
489711      add("iald_collapse_P7", "core.iald_prediction", None, None, None, 1, "A6_AGUARDANDO", "IALD_COLLAPSE_V1 armado, nao executado (C1-C4)")
489712      add("the_bootstrap", "core.the_bootstrap", None, None, None, 1, "A1_IDENTIDADE_POR_CONSTRUCAO", "prova arquitetural, nao empirica")
489713      # --- do Artigo A (results.json lido por hash) ---
489714      cands = [os.path.join(BASE, "results.json"), os.path.join(os.path.dirname(BASE), "results.json")]
489715      rj_path = next((c for c in cands if os.path.exists(c)), cands[0])
489716      rj, rj_sha = _read_external_json_with_hash(rj_path)
489717      naive = []
489718      if rj is not None:
489719          bis = (rj.get("substrate_modular") or {}).get("bisection") or {}
489720          add("kubo_bisseccao", "results.json substrate_modular.bisection", bis.get("f_max_at_dOmega_beta"), None, 1.0 - beta, 1, "A1_IDENTIDADE_POR_CONSTRUCAO",
489721              "o metodo brentq MIRA f_max = 1 - beta; residuo %s" % bis.get("residual"))
489722          if isinstance(bis.get("residual"), (int, float)): naive.append(("kubo_bisseccao", abs(bis["residual"])))
489723          bm = (rj.get("substrate_modular") or {}).get("best_match_summary") or {}
489724          add("kubo_melhor_formula", "results.json substrate_modular.best_match_summary", None, None, None, 1, "A8_NEGATIVO_DO_ARTEFATO",
489725              "melhor identidade %s a %.2f%% -- busca pos hoc; 'toy-specific'" % (bm.get("name"), bm.get("rel_deviation_pct") or float("nan")))
489726          ki = (rj.get("kubo_invariant_search") or {}).get("best_invariant") or {}
489727          add("kubo_invariante", "results.json kubo_invariant_search", ki.get("mean"), ki.get("std"), beta, 1, "A8_NEGATIVO_DO_ARTEFATO",
489728              "HONEST_NEGATIVE do artigo: CV %.1f%%, %.1f%% de beta" % (ki.get("cv_pct") or float("nan"), ki.get("agreement_with_beta_TGL_pct") or float("nan")))
489729          dn = rj.get("delta_nQ_conservation") or {}
489730          add("delta_nQ", "results.json delta_nQ_conservation", None, None, None, 1, "A1_IDENTIDADE_POR_CONSTRUCAO", "beta e' o acoplamento de entrada do modelo")
489731          ph = ((rj.get("phase5_inertia") or {}).get("reference_N8_FAST") or {})
489732          add("phase5_inercia", "results.json phase5_inertia", None, None, None, 1, "A1_IDENTIDADE_POR_CONSTRUCAO", "beta de entrada; melhor hipotese a 5,4%")
489733          ch = rj.get("chandrasekhar_sqrt2_stress") or {}
489734          add("chandrasekhar_sqrt2", "results.json chandrasekhar_sqrt2_stress", None, None, None, 1, "A8_NEGATIVO_DO_ARTEFATO",
489735              "1/sqrt2 de Fresnel e mu_e = 2 (fisica conhecida); desvio %.2f%%" % (ch.get("deviation_first_principles_pct") or float("nan")))
489736          # v392 AO LADO (13/10/2026, gerencia c1, em nome proprio) [registro sn_ia_v388_viability_v392; auditoria A_SN c1, RECALCULO_A_SN.json sha16
489737          # 0b708128e04b886b, lido]: o residuo de ~0,35 por cento (Chandrasekhar sqrt2, classe A8) NAO se explica por Coulomb: a correcao de Coulomb (Chamel, eq.
489738          # 38) vale -2,24 por cento (C, Z=6) e -2,71 por cento (O, Z=8), de sinal OPOSTO ao +0,354 por cento necessario e 6,3 a 7,7 vezes maior; e, com a massa
489739          # atomica m_u (CODATA 2018) no lugar da massa do proton, o desvio de raiz de 2 vira +1,12 por cento [REAL, recalculo da auditoria; formula de Coulomb
489740          # [KNOWN]]. A classe A8 e o -0,35 por cento ficam como estavam; nada entra na conjunta.
489741          hn = (rj.get("halfnat_closure") or {}).get("mirror_channel") or {}
489742          add("meia_nat_espelho", "results.json halfnat_closure.mirror_channel", None, None, None, 1, "A1_IDENTIDADE_POR_CONSTRUCAO", "identidades do canal (residuos ~1e-16)")
489743          if isinstance(hn.get("fixed_point_err"), (int, float)) and hn["fixed_point_err"] > 0: naive.append(("meia_nat_fixed_point", hn["fixed_point_err"]))
489744          mp = rj.get("multiprobe_D1_D9") or {}
489745          d1 = mp.get("D1") or {}
489746          _h0c = d1.get("H0_CMB_input")
489747          _okh = all(isinstance(d1.get(k), (int, float)) for k in ("H0_local_observed", "sigma_local", "H0_CMB_input"))
489748          add("h0_escada_1pz_beta", "results.json multiprobe_D1_D9.D1", (d1["H0_local_observed"] / _h0c) if _okh else None,
489749              (d1["sigma_local"] / _h0c) if _okh else None, d1.get("ratio_predicted"), 1, "A2_LIDO_ANTES_DE_CRAVADO",
489750              "o v22 (23/12/2025) leu alpha2 = 0,012039 da propria tensao antes do MCMC da Cruz (19/01/2026); lei D1a = CONJECTURA")
489751          cl = (mp.get("beta_cross_lock") or {}).get("entries") or []
489752          for e in cl:
489753              dom = str(e.get("domain"))
489754              regra = ("A1_IDENTIDADE_POR_CONSTRUCAO" if "BBN" in dom else "A3_APOSENTADO" if ("CMB" in dom or "DESI" in dom) else
489755                       "A2_LIDO_ANTES_DE_CRAVADO" if "H0" in dom else "A5_NAO_DISCRIMINANTE")
489756              add("crosslock_" + dom.split(" ")[0].lower(), "results.json beta_cross_lock", e.get("beta"), e.get("sigma"), beta, 1, regra,
489757                  {"A1_IDENTIDADE_POR_CONSTRUCAO": "chi2(beta_TGL) = 0 por identidade algebrica (auditoria v154 a)",
489758                   "A3_APOSENTADO": "CMB aposentado por proveniencia; DESI com r_d congelado inverte de sinal (auditoria v154 b, d)",
489759                   "A2_LIDO_ANTES_DE_CRAVADO": "ver h0_escada", "A5_NAO_DISCRIMINANTE": "sigma >> beta"}[regra])
489760          er = rj.get("errata_refutations") or {}
489761          add("errata_formas_ABC", "results.json errata_refutations", None, None, None, 1, "A3_APOSENTADO",
489762              "; ".join("%s %s" % (k, str((er.get(k) or {}).get("verdict"))[:20]) for k in ("form_A_mu_z", "form_B_E2_z", "form_C_Fresnel")))
489763      adm = [c for c in inv if c["admissible"]]
489764      primary = _jc_measure(inv, thr, zmax, W)
489765      inv_h0 = [dict(c, admissible=(c["admissible"] or c["id"] == "h0_escada_1pz_beta")) for c in inv]
489766      grid = {}
489767      for wn, wv in (("ln10", math.log(10.0)), ("ln100", math.log(100.0)), ("ln1e4", math.log(1e4))):
489768          for nf in (1, 10, 100):
489769              m = _jc_measure(inv, thr, zmax, wv, nf)
489770              grid["W=%s,N=%d" % (wn, nf)] = {"p_joint": m["p_joint"], "boolean": m["boolean"]}
489771      with_h0 = _jc_measure(inv_h0, thr, zmax, W)
489772      generous_ch = [dict(c, admissible=((c["admissible"] or c["id"] == "h0_escada_1pz_beta") and _jc_channel_p(c, math.log(1e4), 1) < 1.0)) for c in inv]
489773      generous = _jc_measure(generous_ch, thr, zmax, math.log(1e4), 1)
489774      naive_prod = None
489775      if naive:
489776          naive_prod = 1.0
489777          for _, r in naive: naive_prod *= r
489778      # controles da propria funcao booleana (vivos)
489779      pr = 1.0
489780      syn_ok = [{"id": "s%d" % i, "obs": 1.0 + 1e-9, "sigma": 1e-9, "pred": 1.0, "n_forms": 1, "admissible": True} for i in range(6)]
489781      syn_bad = syn_ok[:5] + [{"id": "s_bad", "obs": 1.0 + 5e-9, "sigma": 1e-9, "pred": 1.0, "n_forms": 1, "admissible": True}]
489782      stuffed = inv + [{"id": "id%d" % i, "obs": None, "sigma": None, "pred": None, "n_forms": 1, "admissible": False, "rule": "A1_IDENTIDADE_POR_CONSTRUCAO"} for i in range(100)]
489783      ctrl = {
489784          "C1_canais_sinteticos_precisos_e_consistentes_saem_True": tgl_joint_coincidence_boolean(syn_ok, thr, zmax, W) is True,
489785          "C2_um_canal_a_5_sigma_derruba_para_False": tgl_joint_coincidence_boolean(syn_bad, thr, zmax, W) is False,
489786          "C3_cem_identidades_por_construcao_nao_mudam_a_saida": tgl_joint_coincidence_boolean(stuffed, thr, zmax, W) == primary["boolean"],
489787          "C4_sem_canal_admissivel_sai_False": tgl_joint_coincidence_boolean([], thr, zmax, W) is False,
489788      }
489789      pj = primary["p_joint"]; zm = primary["max_abs_z"]
489790      if rj is None:
489791          outcome = "AWAITING_RESULT_FILE"
489792      elif not adm:
489793          outcome = "INCONCLUSIVE_NO_ADMISSIBLE_CHANNEL"
489794      elif pj < thr:
489795          outcome = "JOINT_COINCIDENCE_EXCLUDED_AT_THRESHOLD__" + ("CONSISTENT" if (zm is None or zm < zmax) else "INCONSISTENT")
489796      else:
489797          outcome = "JOINT_COINCIDENCE_NOT_EXCLUDED_AT_THRESHOLD"
489798      checks = [
489799          ("protocolo pre-registrado presente e hasheado", bool(phash) and proto.get("version") == "JOINT_COINCIDENCE_V1"),
489800          ("results.json do Artigo A lido por hash", rj_sha is not None),
489801          ("beta em runtime", abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) < 1e-18),
489802          ("todo canal do inventario classificado por uma das nove regras ou admitido", all(c["admissible"] or str(c["rule"]) in (proto.get("admission_rules") or {}) for c in inv)),
489803          ("os quatro controles da funcao booleana passam", all(ctrl.values())),
489804          ("veredito permitido e nunca CONFIRMED", outcome in proto.get("allowed_verdicts", []) and "CONFIRMED" not in outcome),
489805      ]
489806      all_v = all(v for _, v in checks)
489807      fmt = lambda x: ("%.3g" % x) if isinstance(x, (int, float)) else "n/d"
489808      return {
489809          "protocol_hash": phash, "results_json_path": rj_path, "results_json_sha16": rj_sha, "beta_runtime": beta,
489810          "threshold": thr, "z_max": zmax, "W_primary_ln": W,
489811          "inventory": inv, "n_inventory": len(inv), "n_admissible": len(adm),
489812          "rule_counts": {r: sum(1 for c in inv if c["rule"] == r) for r in sorted(set(str(c["rule"]) for c in inv if c["rule"]))},
489813          "primary": primary, "with_H0_ladder": with_h0, "generous": generous, "sensitivity_grid": grid,
489814          "naive_product_INVALID": {"value": naive_prod, "factors": naive,
489815                                    "why_invalid": "residuo numerico de identidade por construcao nao e' probabilidade de coincidencia: sob qualquer hipotese ele sai ~1e-15"},
489816          "boolean_io": {"entrada": "%d canais admissiveis; limiar %s; z_max %s" % (len(adm), thr, zmax), "saida": primary["boolean"]},
489817          "controls_of_the_boolean": ctrl,
489818          "outcome": outcome, "checks": checks, "all_verified": all_v,
489819          "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": time.time() - t0,
489820          "verdict": ("TGL_JOINT_COINCIDENCE_V1__RESULT__%s__P_JOINT_%s__MAX_Z_%s__BOOLEAN_%s__ADMISSIBLE_%d_OF_%d__NAIVE_PRODUCT_INVALID__GATE_UNTOUCHED"
489821                      % (outcome, fmt(pj).replace(".", "P").replace("-", "M"), fmt(zm).replace(".", "P"), primary["boolean"], len(adm), len(inv)))
489822                     if all_v else "JOINT_COINCIDENCE_RESULT_NOT_SEALED_THIS_RUN",
489823      }
489824  
489825  def _unified_main():
489826      main()
489827      _st = selftest_fail_closed()   # v31: o antigo run_v22.ps1 vive AQUI dentro
489828      # v142: o veredito do autoteste ENTRA no selo (antes: so impresso) e um
489829      # FAIL reprova o PROCESSO (fail-closed ate o fim do rito)
489830      try:
489831          _sp = _v414_seal_tmp()
489832          if _st is not None and os.path.exists(_sp):
489833              with open(_sp, "r", encoding="utf-8") as _fh:
489834                  _seal = json.load(_fh)
489835              _seal["fail_closed_selftest"] = _st
489836              if _st == _V417_INHERITED:
489837                  _seal["selftest_inheritance_v417"] = dict(_V417_SELFTEST_INHERITANCE)
489838              with open(_sp, "w", encoding="utf-8") as _fh:
489839                  json.dump(_seal, _fh, indent=2)
489840              print("[selo] fail_closed_selftest registrado no selo: %s" % _st)
489841      except Exception as _e:
489842          print("[selo] AVISO: nao consegui registrar o selftest no selo: %r" % _e)
489843      # v321: o selo registra se a rodada reaproveitou checkpoints (versao intermediaria) ou nao (versao final)
489844      try:
489845          _sp = _v414_seal_tmp()
489846          if os.path.exists(_sp):
489847              with open(_sp, "r", encoding="utf-8") as _fh:
489848                  _seal = json.load(_fh)
489849              _n_reused = sum(1 for _r in _RITE_CKPT_LOG if _r.get("reused"))
489850              _seal["rite_checkpoints"] = {"switch_on": bool(_RITE_CKPT_ON), "reused": _n_reused,
489851                                           "computed_and_saved": len(_RITE_CKPT_LOG) - _n_reused, "log": _RITE_CKPT_LOG,
489852                                           "reading": ("RODADA_INTERMEDIARIA__%d_RITOS_REAPROVEITADOS__A_VERSAO_FINAL_RODA_SEM_A_CHAVE" % _n_reused
489853                                                       if _n_reused else "RODADA_COMPLETA__NENHUM_RITO_REAPROVEITADO")}
489854              with open(_sp, "w", encoding="utf-8") as _fh:
489855                  json.dump(_seal, _fh, indent=2)
489856              print("[selo] rite_checkpoints: chave %s ; reaproveitados %d ; calculados+gravados %d" % (
489857                  "LIGADA" if _RITE_CKPT_ON else "desligada", _n_reused, len(_RITE_CKPT_LOG) - _n_reused))
489858      except Exception as _e:
489859          print("[selo] AVISO: nao consegui registrar rite_checkpoints no selo: %r" % _e)
489860      # v333: a DEFINICAO TIPADA DO COLAPSO entra no selo, conferida termo a termo no relatorio de axiomas (fail-closed)
489861      try:
489862          _sp = _v414_seal_tmp(); _rp = os.path.join(OUT, "um_absoluto.json")
489863          if os.path.exists(_sp) and os.path.exists(_rp):
489864              with open(_rp, "r", encoding="utf-8") as _fh:
489865                  _axr = ((json.load(_fh).get("core") or {}).get("kernel_formalization") or {}).get("axiom_report") or {}
489866              _rec = TGL_COLLAPSE_DEFINITION.seal_record(_axr)
489867              with open(_sp, "r", encoding="utf-8") as _fh:
489868                  _seal = json.load(_fh)
489869              _seal["collapse_definition"] = _rec
489870              # v343: a correspondencia tipada colapso <-> salto do eco [ONTO], conferida contra o mesmo relatorio de axiomas
489871              try:
489872                  with open(_rp, "r", encoding="utf-8") as _fh:
489873                      _core_v343 = (json.load(_fh).get("core") or {})
489874                  _dl = {"MAY": ((_core_v343.get("gw_echo_rite") or {}).get("delay_in_ringdown_periods") or 0.7468),
489875                         "KMS": ((_core_v343.get("gw_echo_kms_rite") or {}).get("delay_in_ringdown_periods") or 2.528)}
489876                  _cec = TGL_COLLAPSE_ECHO_CORRESPONDENCE.seal_record(_axr, SEALED_CODATA_ALPHA * math.sqrt(math.e), delays=_dl)
489877                  _seal["collapse_echo_correspondence"] = _cec
489878                  print("[selo] correspondencia colapso<->salto: %s ; clausulas %d/%d com todos os termos no kernel ; |F-1| MAY %.3f KMS %.3f" % (
489879                      _cec["reading"], sum(1 for _r in _cec["rows"] if _r["all_terms_in_kernel"]), len(_cec["rows"]),
489880                      _cec["jump_factor"]["MAY"]["abs_F_minus_1"], _cec["jump_factor"]["KMS"]["abs_F_minus_1"]))
489881              except Exception as _e2:
489882                  print("[selo] AVISO: nao consegui registrar collapse_echo_correspondence no selo: %r" % _e2)
489883              with open(_sp, "w", encoding="utf-8") as _fh:
489884                  json.dump(_seal, _fh, indent=2)
489885              print("[selo] colapso tipado: %s ; clausulas %d/%d no kernel com o trio ; custo %s ; reflexo fisico %s" % (
489886                  _rec["reading"], sum(1 for _r in _rec["clauses"] if _r["in_kernel"] and _r["axioms_in_trio"]),
489887                  len(_rec["clauses"]), _rec["cost_payment_status"], _rec["external_reflection_status"]))
489888      except Exception as _e:
489889          print("[selo] AVISO: nao consegui registrar collapse_definition no selo: %r" % _e)
489890      try:   # v399: a segunda testemunha do um.py, do core e do selo FINAIS, em um_absoluto_selo_acom.json (o SHA-256 ao lado); depois da ULTIMA escrita do selo; desde a v414 o selo so' e' exposto se as duas testemunhas conferem
489891          selo_acom_sidecar_v399()
489892      except Exception as _e399c:
489893          print("[selo_acom] AVISO: nao consegui escrever o sidecar: %r" % (_e399c,))
489894      if not (os.path.exists(_v414_seal_tmp()) and _v414_expose_seal(_st)):   # v414: sem selo exposto, a rodada nao termina com zero
489895          print("[v414] nenhum selo exposto nesta rodada")
489896          raise SystemExit(3 if _st == "FAIL_CLOSED_SELFTEST_FAILED" else 5)
489897  
489898  if __name__ == "__main__":
489899      _unified_main()
489900  
489901  # fim do modulo Um: Grande Atrator
````
