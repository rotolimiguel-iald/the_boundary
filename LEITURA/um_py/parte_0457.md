<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 457 de 484 · reading edition, part 457 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 414.803 a 415.399 do um.py; bytes [72461233, 72537002) da fonte (o original exato desta faixa: `curl -L -r 72461233-72537001 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_v383_get` (l. 414.811), `_v383_final_step_name_from_source` (l. 414.827), `_v383_read_prereg` (l. 414.836), `_v383_derive_outcome` (l. 414.850), `prove_the_ledger_of_charges_v383` (l. 414.873), `_V381_OPERATOR_VERBATIM` (l. 415.141), `_TMR_FLAGS_V381` (l. 415.153), `_V381_STONES` (l. 415.161), `_V381_GUARDA` (l. 415.162), `_V381_CHAIN` (l. 415.163), `_V381_HAVENDO_DITOS` (l. 415.164), `_V381_ELO_ABERTO` (l. 415.166) e mais 10
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0456.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0458.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0457.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
414803                   "(zeros iguais, operadores distintos); a viscosidade beta.g e um nome [ONTO/DEFINITION] sobre um HasDerivAt; a identificacao de beta.g com Gamma_omega = (1/2) beta tau* omega^2 e leitura [ONTO] sem "
414804                   "termo; a ligacao de Spec S(theta) a HminMic e a chave do operador [INPUT/ONTO] sem termo; o livro concreto e dado lido do core (por token, por numero com a regra dita, ou declarado) e do "
414805                   "pre-registro V1.4 por hash [REAL]; F2 e inconclusivo pela sistematica da MEDIDA, nao pelo poder; F1 tem regra UNILATERAL (lei D1b; poder previo dito nas duas reguas); F4 segue a regra de "
414806                   "morte CONGELADA; R4 nao tem FALSIFIED no conjunto congelado e a MESMA fonte alimenta o degrau experimental do gate; os nove pares do eco como copia atrasada NAO sao cobrancas da "
414807                   "teoria (decisao do operador): sao ROTAS examinadas fora do livro, com o estado lido do rotulo da Fase 6, os numeros e o motivo (o veredito diz quantas o dado exclui e quantas "
414808                   "sao inconclusivas); a cobranca AO LADO (R6) nao e da regra canonica e conta em separado; a base e a v381 custodiada e a v382 foi selada so no Nos (nao custodiada); nenhum desfecho move beta; o gate NAO muda (o nome proposto "
414809                   "fica AO LADO; renomear e ato do operador); nada confirma: PROVADA != CONFIRMADA; NOT_FALSIFIED nunca e CONFIRMADO")
414810  
414811  def _v383_get(core, path):
414812      """le um valor do core por caminho (chaves de dict e indices de lista); ausencia => None, nunca levanta."""
414813      o = core
414814      try:
414815          for p in path:
414816              if isinstance(o, dict):
414817                  o = o.get(p)
414818              elif isinstance(o, list) and isinstance(p, int) and p < len(o):
414819                  o = o[p]
414820              else:
414821                  return None
414822          return o
414823      except Exception:
414824          return None
414825  
414826  
414827  def _v383_final_step_name_from_source(src):
414828      """le a string de finalStepNameProposed do fonte Lean embutido (sem executar nada); falha de leitura => ''."""
414829      try:
414830          m = re.search(r'def finalStepNameProposed : String :=\s*"([^"]+)"', src)
414831          return m.group(1) if m else ""
414832      except Exception:
414833          return ""
414834  
414835  
414836  def _v383_read_prereg():
414837      """le o pre-registro V1.4 (JSON + MD) por bytes e devolve (dados, sha256 lidos, erro); nunca levanta."""
414838      out = {"json": None, "md": None, "sha256": {}, "erro": None}
414839      try:
414840          for k in ("json", "md"):
414841              p = _V383_PREREG[k]["path"]
414842              b = open(p, "rb").read()
414843              out["sha256"][k] = hashlib.sha256(b).hexdigest()
414844              out[k] = json.loads(b.decode("utf-8")) if k == "json" else b.decode("utf-8")
414845      except Exception as e:
414846          out["erro"] = repr(e)
414847      return out
414848  
414849  
414850  def _v383_derive_outcome(core, spec):
414851      """deriva o desfecho de uma cobranca NUMBER_READ pelo valor lido do core e pela regra dita; devolve (desfecho, valor, controle). Regras: abs_z_lt_5
414852      (|z| < 5 -> NOT_FALSIFIED); z_gain_ge_plus5_falsifies (UNILATERAL: z_ganho >= +5 -> FALSIFIED); control_then_abs_z_lt_5 (controle != control_ok ->
414853      INCONCLUSIVE; senao |z| < 5); kill_rule_flag (a regra de morte congelada: o booleano lido -> FALSIFIED sse True). Valor ausente -> AWAITING."""
414854      v = _v383_get(core, spec["path"]); ctrl = _v383_get(core, spec["control"]) if spec.get("control") else None
414855      rule = spec["rule"]
414856      if rule == "kill_rule_flag":
414857          if not isinstance(v, bool):
414858              return "AWAITING", v, ctrl
414859          return ("FALSIFIED" if v else "NOT_FALSIFIED"), v, ctrl
414860      if isinstance(v, bool) or not isinstance(v, (int, float)):
414861          return "AWAITING", v, ctrl
414862      if rule == "abs_z_lt_5":
414863          return ("NOT_FALSIFIED" if abs(float(v)) < 5.0 else "FALSIFIED"), v, ctrl
414864      if rule == "z_gain_ge_plus5_falsifies":
414865          return ("FALSIFIED" if float(v) >= 5.0 else "NOT_FALSIFIED"), v, ctrl
414866      if rule == "control_then_abs_z_lt_5":
414867          if ctrl != spec.get("control_ok"):
414868              return "INCONCLUSIVE", v, ctrl
414869          return ("NOT_FALSIFIED" if abs(float(v)) < 5.0 else "FALSIFIED"), v, ctrl
414870      return "AWAITING", v, ctrl
414871  
414872  
414873  def prove_the_ledger_of_charges_v383(ONE, core):
414874      """v383 -- O LIVRO DE COBRANCAS (ONZE cobrancas; os nove pares do eco FORA do livro, como rotas examinadas, pela decisao do operador) + o psion com a viscosidade
414875      + o pre-registro dos dois lados (V1.4) por hash [ADITIVO; nao move o gate].
414876      A chave e a ratificacao sao do operador (02/10/2026, tarde); a correcao «a TGL e otica» retirou a visao exclusiva de lados da gerencia. As pedras
414877      TGLExt.TheLedgerOfCharges (19) e TGLExt.ThePsionAndTheViscosity (13) estao embutidas; a prova esta nas 32 bandeiras ext_loc_/ext_psv_ (o build do rito);
414878      os checks sobre o fonte sao presenca no texto embutido + bandeira. RUNTIME: o livro concreto (ONZE cobrancas, UMA por lei de leitura), cada desfecho
414879      LIDO do core pelo modo dito (token no veredito do modulo ou no aninhado / numero com regra / declarado) e conferido contra o pre-registro V1.4 lido por
414880      hash; contagens por desfecho, modo, «na regra / ao lado» e lado; R2 com o poder em numero; os numeros da otica como IDENTIDADES DE SANIDADE (e as duas leis
414881      homonimas, angulo e fluxo, ditas distintas); o nome do degrau final lido do fonte = o proposto; o gate INALTERADO. PROVADA != CONFIRMADA."""
414882      fl = _v372_flags(core, _V383_FLAGS)
414883      src_loc = _v372_embedded("TGLExt/TheLedgerOfCharges.lean") or ""
414884      src_psv = _v372_embedded("TGLExt/ThePsionAndTheViscosity.lean") or ""
414885      beta = float(core.get("beta") or 0.0); alpha = float(core.get("alpha") or 0.0)
414886      law = alpha * math.sqrt(math.exp(1.0)) if alpha > 0 else 0.0
414887      theta_m = math.asin(math.sqrt(beta)) if 0.0 < beta < 1.0 else float("nan")
414888      face_w = math.cos(theta_m) ** 2 if beta > 0 else float("nan"); refl_w = math.sin(theta_m) ** 2 if beta > 0 else float("nan")
414889      transmitted_1 = math.exp(-beta) if beta > 0 else float("nan"); charged_1 = 1.0 - transmitted_1 if beta > 0 else float("nan")
414890      viscosity_g1 = beta * 1.0
414891      angle_vs_flow = transmitted_1 - face_w if beta > 0 else float("nan")
414892      # R2, o poder em numero: Gamma_omega = (1/2) beta tau* omega^2 com tau* = t_Planck = sqrt(hbar G / c^5) (constantes do programa), a 100 Hz; acumulado sobre 1 Gpc
414893      t_planck = math.sqrt(HBAR_EXACT * G_NEWTON / C_LIGHT ** 5)
414894      gamma_100hz = 0.5 * beta * t_planck * (2.0 * math.pi * 100.0) ** 2 if beta > 0 else float("nan")
414895      gpc_s = 3.0856775814913673e25 / C_LIGHT
414896      gamma_acc_1gpc = gamma_100hz * gpc_s if beta > 0 else float("nan")
414897      vb = _V383_OPERATOR_VERBATIM
414898      Vd = lambda k: str((core.get(k) or {}).get("verdict") or "")
414899      # ---- o livro concreto, lido do core (token / numero / declarado) e conferido contra o pre-registro V1.4 (por hash)
414900      pr = _v383_read_prereg()
414901      pr_ok = pr["erro"] is None and pr["sha256"].get("json") == _V383_PREREG["json"]["sha256"] and pr["sha256"].get("md") == _V383_PREREG["md"]["sha256"]
414902      pr_cob = {c.get("id"): c for c in ((pr["json"] or {}).get("cobrancas") or [])} if pr["json"] else {}
414903      ledger = []
414904      for cid, lado, crit, registro, lei, chave, token, desfecho, how, spec, in_rule, extras in _V383_LEDGER_INPUT:
414905          vpath = (spec or {}).get("verdict_path") if how == "TOKEN_CONTAINS" else None
414906          verd = (str(_v383_get(core, vpath) or "") if vpath else Vd(chave)) if chave else ""
414907          token_in_core = (token in verd) if chave else None
414908          val = ctrl = None; derived = None
414909          if how == "TOKEN_CONTAINS":
414910              outcome_ok = bool(token_in_core) and (desfecho in token) and (desfecho != "FALSIFIED" or "NOT_FALSIFIED" not in token)
414911          elif how == "NUMBER_READ":
414912              derived, val, ctrl = _v383_derive_outcome(core, spec)
414913              outcome_ok = bool(token_in_core) and derived == desfecho
414914          else:
414915              outcome_ok = (token_in_core is None) or bool(token_in_core)
414916          pc = pr_cob.get(cid) or {}
414917          pre_ok = (bool(pc) and pc.get("lado") == lado and pc.get("desfecho_lido") == desfecho and pc.get("chave_core") == chave and (pc.get("token") or None) == token
414918                    and pc.get("como") == how and pc.get("na_regra") == in_rule and (pc.get("caminho_veredito") or None) == (vpath or None)
414919                    and (how != "NUMBER_READ" or (((pc.get("numero") or {}).get("regra_id") == spec.get("rule")) and ((pc.get("numero") or {}).get("caminho") == spec.get("path"))
414920                                                  and ((pc.get("numero") or {}).get("controle") == spec.get("control")) and ((pc.get("numero") or {}).get("controle_ok") == spec.get("control_ok")))))
414921          nums = {k: _v383_get(core, p) for k, p in (extras or {}).items()}
414922          if cid == "R4" and isinstance(nums.get("L5"), (int, float)) and beta > 0:
414923              nums["L5_over_beta"] = float(nums["L5"]) / beta
414924          ledger.append({"id": cid, "side": lado, "side_criterion": crit, "register": registro, "law": lei, "core_key": chave, "token": token, "verdict_path": vpath, "outcome": desfecho, "how": how,
414925                         "number_rule": (spec or {}).get("rule") if how == "NUMBER_READ" else None, "number_read": val, "control_read": ctrl, "outcome_derived": derived, "in_rule": in_rule,
414926                         "token_in_core_verdict": token_in_core, "outcome_ok": outcome_ok, "matches_preregistration": pre_ok, "extinguished": desfecho in ("FALSIFIED", "EXCLUDED_IN_READING"), "numbers_read": nums})
414927      # ---- as NOVE ROTAS fora do livro (o eco como copia atrasada): o estado lido do rotulo da Fase 6 no veredito do core, conferido contra o V1.4 (por hash)
414928      pr_rot = {r.get("id"): r for r in ((pr["json"] or {}).get("rotas_examinadas_fora_do_livro") or [])} if pr["json"] else {}
414929      routes = []
414930      for rid, rid13, par, chave, token, vpath, state, nums_p in _V383_ECHO_ROUTES:
414931          verd = str(_v383_get(core, vpath) or "") if vpath else Vd(chave)
414932          tin = token in verd
414933          derived = "EXCLUDED_BY_DATA" if ("FALSIFIED" in token and "NOT_FALSIFIED" not in token) else ("INCONCLUSIVE" if "INCONCLUSIVE" in token else "UNREAD")
414934          pc = pr_rot.get(rid) or {}
414935          pre_ok = (bool(pc) and pc.get("id_no_v1_3") == rid13 and pc.get("estado") == state and pc.get("chave_core") == chave and pc.get("token") == token
414936                    and (pc.get("caminho_veredito") or None) == (vpath or None) and pc.get("nao_e_cobranca") is True)
414937          lab6 = str(_v383_get(core, _V383_ROUTE_PHASE6_LABEL.get(rid) or []) or "")
414938          st6 = "EXCLUDED_BY_DATA" if "FALSIFIED_AT_DELAY_LAW" in lab6 else ("INCONCLUSIVE" if "INCONCLUSIVE" in lab6 else "UNREAD")
414939          qual = {k: _v383_get(core, p) for k, p in (_V383_ROUTE_QUALIFIERS.get(rid) or {}).items()}
414940          if rid == "ECO_e":
414941              qual_ok = "INCONCLUSIVE" in str(qual.get("v3_same_pair_verdict") or "") and str(qual.get("v4_blindness") or "").startswith("NÃO cega")
414942          elif rid == "ECO_g":
414943              qual_ok = qual.get("v5_clause_applied") is False and qual.get("v5_clause_in_prereg") is True and isinstance(qual.get("power_R3"), (int, float)) and float(qual["power_R3"]) < 5.0
414944          else:
414945              qual_ok = True
414946          law_txt = str((pc.get("lei_de_atraso") or {}).get("texto_e_estatuto") or "")
414947          law_ok = ("[INPUT, maio/2026]" in law_txt) if "MAY" in par else bool(law_txt)
414948          routes.append({"id": rid, "id_in_v1_3": rid13, "pair": par, "core_key": chave, "phase6_label_cited": token, "verdict_path": vpath, "state": state, "state_derived": derived,
414949                         "phase6_own_label": lab6, "state_from_phase6_own_label": st6, "qualifiers_read": qual, "qualifiers_ok": qual_ok, "delay_law_statute_ok": law_ok,
414950                         "qualifier_from_preregistration": str(pc.get("qualificador") or ""),
414951                         "label_in_core_verdict": tin, "state_ok": bool(tin and derived == state and st6 == state and qual_ok and law_ok), "matches_preregistration": pre_ok,
414952                         "numbers_read": {k: _v383_get(core, p) for k, p in nums_p.items()}, "reasons_from_preregistration": list(pc.get("motivo") or []),
414953                         "delay_law_from_preregistration": dict(pc.get("lei_de_atraso") or {}), "amplitude_from_preregistration": dict(pc.get("amplitude") or {}), "not_a_charge": True})
414954      n_rt = len(routes); rt_exc = sum(1 for r in routes if r["state"] == "EXCLUDED_BY_DATA"); rt_inc = sum(1 for r in routes if r["state"] == "INCONCLUSIVE")
414955      routes_ok = (all(r["state_ok"] and r["matches_preregistration"] for r in routes) and len(pr_rot) == n_rt == len(_V383_ECHO_ROUTES)
414956                   and not ({r["id"] for r in routes} & {c["id"] for c in ledger}) and not ({r["id_in_v1_3"] for r in routes} & {c["id"] for c in ledger}))
414957      # as FONTES do motivo, presentes no core (cruzamento): a errata GWECO-05 da lei KMS e a consequencia ratificada da v381 (o eco como copia atrasada fora da cadeia)
414958      gweco = str(_v383_get(core, [_V383_B, "errata_beside_v380", "gw_echo_kms_law__period_in_imaginary_time"]) or "")
414959      fora = str(_v383_get(core, ["the_matrix_rule_v381", "consequences_ratified_20261002", "delayed_echo"]) or "")
414960      sources_ok = (bool(gweco) and "GWECO-05" in gweco and bool(fora) and "fora da cadeia" in fora and "DELAYED_ECHO_OUTSIDE_THE_CHAIN" in Vd("the_matrix_rule_v381")
414961                    and all(any(fora in str(m) for m in r["reasons_from_preregistration"]) for r in routes)
414962                    and all(r["delay_law_from_preregistration"].get("errata_gweco05") == gweco for r in routes if "KMS" in r["pair"]))
414963      up = ((pr["json"] or {}).get("um_py") or {}); v382l = up.get("v382_so_local") or {}
414964      base_ok = up.get("base_versao") == "v381" and len(str(v382l.get("sha256") or "")) == 64
414965      # B-1: o alpha e o beta que o V1.4 registrou sao os do core (a proveniencia do V1.4 e o um.py do Nos no dia, a v382; o valor e o mesmo)
414966      _rg = (((pr["json"] or {}).get("estimando") or {}).get("regra") or {})
414967      # o alpha do V1.4 e o literal CODATA 2018 lido do um.py do dia (por bancada.fontes) e o beta do V1.4 e esse alpha vezes raiz de e; o alpha do core e CALCULADO
414968      # (o motor da identidade) e concorda com o do V1.4 a 1e-9 relativo, a mesma tolerancia da regra
414969      alpha_pr_ok = bool(isinstance(_rg.get("alpha"), (int, float)) and isinstance(_rg.get("beta_tgl"), (int, float)) and alpha > 0 and float(_rg["alpha"]) > 0
414970                         and abs(float(_rg["beta_tgl"]) / (float(_rg["alpha"]) * math.sqrt(math.e)) - 1.0) < 1e-15
414971                         and abs(float(_rg["alpha"]) / alpha - 1.0) < 1e-9 and float(_rg["alpha"]) == float(globals().get("SEALED_CODATA_ALPHA") or -1.0))
414972      counts = {o: sum(1 for c in ledger if c["outcome"] == o) for o in _V383_OUTCOMES}
414973      by_how = {h: sum(1 for c in ledger if c["how"] == h) for h in _V383_HOW}
414974      by_side = {s: {o: sum(1 for c in ledger if c["side"] == s and c["outcome"] == o) for o in _V383_OUTCOMES} for s in ("reflexo", "face")}
414975      n_in_rule = sum(1 for c in ledger if c["in_rule"]); n_beside = len(ledger) - n_in_rule
414976      counts_in_rule = {o: sum(1 for c in ledger if c["in_rule"] and c["outcome"] == o) for o in _V383_OUTCOMES}
414977      n_with_key = sum(1 for c in ledger if c["core_key"]); n_token_ok = sum(1 for c in ledger if c["core_key"] and c["token_in_core_verdict"])
414978      all_outcomes_ok = all(c["outcome_ok"] for c in ledger); all_pre_ok = all(c["matches_preregistration"] for c in ledger) and len(pr_cob) == len(ledger)
414979      r4 = next((c for c in ledger if c["id"] == "R4"), {}); r4set = (r4.get("numbers_read") or {}).get("conjunto_congelado") or []
414980      # a MESMA fonte do degrau experimental do gate (4a verificacao, nota opcional): o gate le as bandeiras independent_v3_* do experiment_feed do V11
414981      # (prove_qg_closure_gate(..., independent_rite=void_floor_v11)); aqui se confere, no core, que cada bandeira do alimentador esta no degrau com o mesmo valor
414982      qce = (core.get("qg_closure") or {}).get("experiment_flags") or {}; vff = (core.get("void_floor_v11") or {}).get("experiment_feed") or {}
414983      r4_feeds_gate = bool(vff) and all(k in qce and qce.get(k) == (v is True) for k, v in vff.items())
414984      r3 = next((c for c in ledger if c["id"] == "R3"), {}); r3n = r3.get("numbers_read") or {}
414985      f2 = next((c for c in ledger if c["id"] == "F2"), {}); f2n = f2.get("numbers_read") or {}
414986      f4 = next((c for c in ledger if c["id"] == "F4"), {}); f4n = f4.get("numbers_read") or {}
414987      f3a = next((c for c in ledger if c["id"] == "F3a"), {}); f3an = f3a.get("numbers_read") or {}
414988      fsn_src = _v383_final_step_name_from_source(src_loc)
414989      gate_now = str(((core.get("qg_closure") or {}).get("verdict")) or "")
414990      gate_unchanged = "CURRENT_STATE_TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE" in gate_now
414991      tmr = core.get("the_matrix_rule_v381") or {}
414992      all_strings = ([s for row in _V383_LEDGER_INPUT for s in row if isinstance(s, str)] + [s for row in _V383_ECHO_ROUTES for s in row if isinstance(s, str)]
414993                     + list(_V383_READINGS_RATIFIED.values()) + list(_V383_CORRECTIONS_BESIDE.values()) + [_V383_STATUTE, _V383_FINAL_STEP_NAME, _V383_OPTION_CHOSEN]
414994                     + [str(v) for v in _V383_PREREG.values() if isinstance(v, str)])
414995      num = [
414996          ("RUNTIME (teste): a REGRA -- beta do core (%.12f) = alpha.sqrt(e) (%.12f) a 1e-9 relativo; nenhuma cobranca a altera (a lista do livro nao entra no calculo)" % (beta, law),
414997           beta > 0 and alpha > 0 and abs(law / beta - 1.0) < 1e-9),
414998          ("RUNTIME (identidade de sanidade, nao teste): a OTICA em theta_M = %.9f rad -- cos^2 = %.12f = 1 - beta (a face: o pagamento); sin^2 = %.12f = beta (o reflexo: o custo); soma = 1" % (theta_m, face_w, refl_w),
414999           beta > 0 and abs(face_w - (1.0 - beta)) < 1e-12 and abs(refl_w - beta) < 1e-12 and abs(face_w + refl_w - 1.0) < 1e-12),
415000          ("RUNTIME (identidade de sanidade, nao teste): a cobranca continua em t = 1, g = 1 -- transmitido e^{-beta} = %.9f; cobrado 1 - e^{-beta} = %.9f; soma = 1; viscosidade beta.g = %.12f" % (transmitted_1, charged_1, viscosity_g1),
415001           beta > 0 and 0.0 < transmitted_1 < 1.0 and 0.0 < charged_1 < 1.0 and abs(transmitted_1 + charged_1 - 1.0) < 1e-12 and abs(viscosity_g1 - beta) < 1e-15),
415002          ("RUNTIME (identidade de sanidade, dita): as DUAS leis homonimas sao distintas -- no angulo cos^2 theta_M = 1 - beta (TheDeathOfTheSignal.transmitted em n = 1); no fluxo e^{-beta}; diferem por %.3e ~ beta^2/2 = %.3e" % (angle_vs_flow, beta * beta / 2.0),
415003           beta > 0 and abs(angle_vs_flow - beta * beta / 2.0) < 1e-6),
415004          ("RUNTIME (R2, o poder em numero, dito): tau* = t_Planck = %.4e s (de hbar, G, c do programa); Gamma(100 Hz) = (1/2) beta tau* omega^2 = %.3e s^-1; acumulado sobre 1 Gpc = %.3e -- sem poder: o desfecho honesto e AWAITING (a ordem ~1e-40 s^-1 dita na correcao do R6 e conferida aqui)" % (t_planck, gamma_100hz, gamma_acc_1gpc),
415005           beta > 0 and 1e-45 < t_planck < 1e-43 and 1e-41 < gamma_100hz < 1e-39 and 0.0 < gamma_acc_1gpc < 1e-10),
415006          ("RUNTIME (cruzamento real): o PRE-REGISTRO DOS DOIS LADOS V1.4 lido por bytes -- JSON sha256 %s e MD sha256 %s = os lidos pelo gerador do candidato; identificador %s; %d cobrancas" % (
415007              (pr["sha256"].get("json") or "AUSENTE")[:16], (pr["sha256"].get("md") or "AUSENTE")[:16], str((pr["json"] or {}).get("identificador")), len(pr_cob)),
415008           pr_ok and (pr["json"] or {}).get("identificador") == _V383_PREREG["identificador"] and len(pr_cob) == len(_V383_LEDGER_INPUT) and len(_V383_LEDGER_INPUT) == 11),
415009          ("RUNTIME (cruzamento real): as %d cobrancas -- %d com chave e token no veredito do core, do modulo ou aninhado (%d/%d); desfechos LIDOS: %d por token, %d por numero com a regra dita, %d declarados (sem numero); todos iguais ao pre-registro V1.4 (%d/%d); contagens %s; na regra %d (%s) / ao lado %d" % (
415010              len(ledger), n_with_key, n_token_ok, n_with_key, by_how["TOKEN_CONTAINS"], by_how["NUMBER_READ"], by_how["DECLARED"], sum(1 for c in ledger if c["matches_preregistration"]), len(ledger), json.dumps(counts),
415011              n_in_rule, json.dumps({k: v for k, v in counts_in_rule.items() if v}), n_beside),
415012           all_outcomes_ok and all_pre_ok and n_token_ok == n_with_key == 10 and counts["FALSIFIED"] == 0 and counts["AWAITING"] >= 1 and counts["EXCLUDED_IN_READING"] >= 1),
415013          ("RUNTIME (cruzamento real): F2 e inconclusivo pela sistematica da MEDIDA (o motivo lido do core: %s; vies relativo %s; delta_tau = %s +- %s), nao pelo poder; no ramo canonico delta_A = %s; o power_B (%s) e do ramo B, encerrado" % (
415014              json.dumps(f2n.get("reasons"), ensure_ascii=False), f2n.get("mean_bias_rel"), f2n.get("delta_tau"), f2n.get("sigma"), f2n.get("delta_pred_A"), f2n.get("power_B_ramo_encerrado")),
415015           isinstance(f2n.get("reasons"), list) and any("vies relativo" in str(r) for r in (f2n.get("reasons") or [])) and isinstance(f2n.get("mean_bias_rel"), (int, float)) and float(f2n["mean_bias_rel"]) > 0.2
415016           and isinstance(f2n.get("delta_pred_A"), (int, float)) and abs(float(f2n["delta_pred_A"])) < 1e-30),
415017          ("RUNTIME (cruzamento real): F4 segue a regra de morte CONGELADA (%s) -- kill_rule_satisfeita = %s; o indice 1 da escada datada e o JUNO (%s), z = %s; F3a le o campo nomeado P1.clock_5sigma_deficit_orders = %s" % (
415018              str(f4n.get("kill_rule")), f4.get("number_read"), str(f4n.get("fonte_juno")), f4n.get("z_juno"), f3an.get("deficit_ordens_5sigma")),
415019           "DUAS" in str(f4n.get("kill_rule")) and isinstance(f4.get("number_read"), bool) and str(f4n.get("fonte_juno") or "").startswith("JUNO") and isinstance(f3an.get("deficit_ordens_5sigma"), (int, float))),
415020          ("RUNTIME (cruzamento real): o R4 le um conjunto congelado SEM FALSIFIED (%s), a mesma fonte do degrau experimental do gate: as %d bandeiras do experiment_feed do V11 (%s) estao no degrau experimental do gate com o mesmo valor (%s)" % (
415021              ", ".join(str(x) for x in r4set), len(vff), ", ".join(sorted(vff)), r4_feeds_gate),
415022           bool(r4set) and not any(("FALSIFIED" in str(x) and "NOT_FALSIFIED" not in str(x)) for x in r4set) and r4_feeds_gate),
415023          ("RUNTIME (cruzamento real): as %d ROTAS examinadas FORA DO LIVRO (o eco como copia atrasada; NAO sao cobrancas da teoria, decisao do operador) -- o rotulo da Fase 6 de cada uma lido no veredito do core e CITADO; estado igual ao V1.4 (%d/%d): %d excluidas pelos dados, %d inconclusivas; nenhuma no livro; as fontes do motivo no core (a errata GWECO-05 da lei KMS; a consequencia ratificada da v381, o eco fora da cadeia)" % (
415024              n_rt, sum(1 for r in routes if r["state_ok"] and r["matches_preregistration"]), n_rt, rt_exc, rt_inc),
415025           routes_ok and sources_ok and rt_exc + rt_inc == n_rt == 9),
415026          ("RUNTIME (cruzamento real): a base declarada no V1.4 e a v381 custodiada; a v382 (sha16 %s) foi selada so no Nos e NAO e custodiada (o V1.4 o diz); o beta do V1.4 = o alpha do V1.4 vezes raiz de e (1e-15); o alpha do V1.4 = SEALED_CODATA_ALPHA do programa, o literal CODATA 2018 (exato), e concorda com o alpha do core a 1e-9 relativo (%s)" % (str(v382l.get("sha256") or "AUSENTE")[:16], alpha_pr_ok),
415027           base_ok and alpha_pr_ok),
415028          ("RUNTIME (cruzamento real): o ROTULO PROPRIO da Fase 6 de cada rota (fase6 / emenda V4 / emenda V5, no core) da o mesmo estado (%d/%d); ECO_e: a exclusao vem da emenda V4, NAO cega, e o veredito V3 do mesmo par e %s; ECO_g: a clausula V5 esta no pre-registro (%s) e NAO foi aplicada pelo pipeline (aplicada = %s), poder de R3 = %s < 5; as leis de maio levam [INPUT, maio/2026] no V1.4" % (
415029              sum(1 for r in routes if r["state_from_phase6_own_label"] == r["state"]), n_rt,
415030              str(((next((r for r in routes if r["id"] == "ECO_e"), {}) or {}).get("qualifiers_read") or {}).get("v3_same_pair_verdict")),
415031              ((next((r for r in routes if r["id"] == "ECO_g"), {}) or {}).get("qualifiers_read") or {}).get("v5_clause_in_prereg"),
415032              ((next((r for r in routes if r["id"] == "ECO_g"), {}) or {}).get("qualifiers_read") or {}).get("v5_clause_applied"),
415033              ((next((r for r in routes if r["id"] == "ECO_g"), {}) or {}).get("qualifiers_read") or {}).get("power_R3")),
415034           all(r["state_from_phase6_own_label"] == r["state"] and r["qualifiers_ok"] and r["delay_law_statute_ok"] for r in routes) and n_rt == 9),
415035          ("RUNTIME (cruzamento real): R3 le a referencia de Coma do core (nao digitada) -- %s +- %s Mpc (%s); D_L TGL mediana %s Mpc; z lido = %s" % (
415036              r3n.get("reference_Mpc"), r3n.get("reference_sigma_Mpc"), str(r3n.get("source") or "")[:60], r3n.get("D_L_TGL_median_Mpc"), r3.get("number_read")),
415037           isinstance(r3n.get("reference_Mpc"), (int, float)) and isinstance(r3n.get("reference_sigma_Mpc"), (int, float)) and float(r3n["reference_sigma_Mpc"]) > 0
415038           and isinstance(r3n.get("D_L_TGL_median_Mpc"), (int, float)) and isinstance(r3.get("number_read"), (int, float))),
415039          ("RUNTIME (cruzamento real): o nome do degrau final lido do fonte Lean embutido = o proposto neste modulo; o gate do core segue INALTERADO (o nome fica AO LADO)",
415040           fsn_src == _V383_FINAL_STEP_NAME and gate_unchanged),
415041      ]
415042      checks = [
415043          ("AS DUAS PEDRAS estao embutidas (texto + bandeiras): o livro importa a regra matriz (v381); o psion importa o lock UV (HminMic), o leitor, o vazamento e o todo-e-um",
415044           bool(src_loc) and bool(src_psv) and "import TGLExt.TheMatrixRule" in src_loc
415045           and all(t in src_psv for t in ("import TGLExt.QGReaderUVLock", "import TGLExt.TheKeyIsTheReader", "import TGLExt.NoFullWitness", "import TGLExt.TheWholeIsOne"))),
415046          ("A CHAVE e a CORRECAO ditas na pedra do livro (verbatim); o que e trivial por construcao esta DITO como tal; a disciplina «um canal por lei de leitura» e do runtime, dita (aferidores da v382 acolhidos)",
415047           all(t in src_loc for t in ("O último elo incide no hamiltoniano oculto", "a TGL não é semi ela é ótica", "isso mesmo, prossiga", "TRIVIAIS POR CONSTRUÇÃO", "Trivial por construção; dito", "aferidor da v382",
415048                                      "DISCIPLINA do", "NÃO imposta pelo tipo `List Charge`", "HOMÔNIMOS, ditos (3ª passada)", "FALSIFIED onde a lei o admite"))),
415049          ("O LIVRO (texto + bandeira): as CINCO palavras (five_outcomes por rfl); Charge com outcome_admitted IMPOSTO PELO TIPO; Ledger; extinguished = FALSIFIED ou EXCLUDED_IN_READING",
415050           all(t in src_loc for t in ("def outcomes", '["NOT_FALSIFIED", "FALSIFIED", "INCONCLUSIVE", "AWAITING", "EXCLUDED_IN_READING"]', "structure Charge", "outcome_admitted : outcome ∈ outcomes", "abbrev Ledger",
415051                                      "def extinguished", 'c.outcome = "FALSIFIED" ∨ c.outcome = "EXCLUDED_IN_READING"', "theorem five_outcomes : outcomes.length = 5 := rfl"))),
415052          ("A REGRA NAO LE O LIVRO (texto + bandeira): rule = (couplingOfAlpha alpha).beta; ruleGiven ignora L; the_rule_is_constant_in_the_ledger por rfl; com c extinta a regra segue alpha.sqrt(e) e a hipotese NAO ENTRA NA PROVA (dito)",
415053           all(t in src_loc for t in ("def rule", "def ruleGiven", "theorem the_rule_is_constant_in_the_ledger", "ruleGiven L α h0 h1 = ruleGiven L' α h0 h1 := rfl",
415054                                      "theorem falsified_extinguishes_the_charge_not_the_rule", "couplingOfAlpha_beta α h0 h1", "NÃO ENTRA NA PROVA"))),
415055          ("O TERMO P = P (texto + bandeira): the_gate_ignores_the_ledger por rfl, trivial e dito; a propriedade do gate e dos probes negativos do runtime, dito",
415056           all(t in src_loc for t in ("theorem the_gate_ignores_the_ledger", "o termo é `P = P`", "probes negativos do runtime"))),
415057          ("A OTICA (texto + bandeira): faceWeight = |T|^2, reflectionWeight = |R|^2, both_sides_are_read (normSq_reflection_add_transmission), os dois complementos, the_tgl_is_optics_not_semi com o NOME [ONTO] e o conteudo sin^2 + cos^2 = 1, dito",
415058           all(t in src_loc for t in ("def faceWeight", "def reflectionWeight", "theorem both_sides_are_read", "normSq_reflection_add_transmission θ", "theorem the_face_reads_the_cost_as_complement",
415059                                      "theorem the_reflection_reads_the_payment_as_complement", "theorem the_tgl_is_optics_not_semi", "o NOME é [ONTO]", "escrita três vezes", "não provado aqui"))),
415060          ("O NOME DO DEGRAU FINAL pelo pagamento, AO LADO (texto + bandeira): finalStepNameProposed diz PAGAMENTO na face e CUSTO lido no reflexo; final_step_named_by_the_payment por rfl; a pedra NAO renomeia o gate (dito)",
415061           all(t in src_loc for t in ("def finalStepNameProposed", _V383_FINAL_STEP_NAME, "theorem final_step_named_by_the_payment", "esta pedra não renomeia o gate"))),
415062          ("TUDO NUM SO TERMO no livro (the_ledger_of_charges: conjuncao, dito)", "theorem the_ledger_of_charges" in src_loc and "uma CONJUNÇÃO" in src_loc),
415063          ("O PSION (texto + bandeira): psion = Omega; ||psi|| = 1 (Omega_norm); <psi,psi> = 1 PROVADO pelo termo reader_reads_the_identity_one (a prova usa o termo); HminMic psi = 0 (TRIVIAL POR CONSTRUCAO); DOIS OPERADORES, UM ZERO (HminMic e o lock minimo sobre K = -log Delta), dito; a ligacao de Spec S(theta) a HminMic SEM termo, dita",
415064           all(t in src_psv for t in ("def psion", "theorem psion_norm_one", "C.Ω_norm", "theorem inner_psion_psion", "have h := reader_reads_the_identity_one C", "a prova USA o termo", "theorem psion_is_the_zero_of_the_hidden_hamiltonian", "TRIVIAL POR CONSTRUÇÃO",
415065                                      "DOIS OPERADORES, UM ZERO", "LOCK MÍNIMO", "NÃO um `def` para K", "hmin_zero_iff_modular_fixed C (psion C)", "light_modular_fixed_iff_vacuum C (psion C)", "theorem psion_is_fixed_by_the_light", "SEM termo que ligue"))),
415066          ("A VISCOSIDADE (texto + bandeira): transmitted = e^{-t.beta.g} (HOMONIMO de TheDeathOfTheSignal.transmitted, outra lei, dito); charged = 1 - transmitted; os dois lados no tempo (TRIVIAL POR DEFINICAO, dito); HasDerivAt com coeficiente -(beta.g); 0 < cobrado < 1; apelido; viscosity_of_the_rule",
415067           all(t in src_psv for t in ("def transmitted", "HOMÔNIMO, dito", "TheDeathOfTheSignal.transmitted", "def charged", "theorem the_charge_is_continuous_both_sides", "TRIVIAL POR DEFINIÇÃO", "theorem viscosity_is_the_constant_friction",
415068                                      "HasDerivAt (transmitted β g) (-(β * g) * transmitted β g t) t", "theorem the_charge_never_completes", "leakage_strictly_loses ht hβ hg", "theorem no_full_static_witness_for_the_charge",
415069                                      "beta_forbids_full_static_witness hβ hg", "theorem viscosity_of_the_rule"))),
415070          ("TUDO NUM SO TERMO no psion (the_psion_and_the_viscosity: conjuncao, dito); o que NAO e, dito (Gamma_omega e leitura [ONTO]; os dois regimes)",
415071           all(t in src_psv for t in ("theorem the_psion_and_the_viscosity", "uma CONJUNÇÃO", "O QUE NÃO É", "leitura [ONTO]", "OS DOIS REGIMES", "PROVADA ≠ CONFIRMADA"))),
415072          ("O operador, verbatim: a chave, a correcao «a TGL e otica», a ordem «isso mesmo, prossiga» e a palavra de 15/09 sobre lambda",
415073           all(vb.get(k) for k in ("key_20261002", "optics_20261002", "proceed_20261002", "lambda_20260915")) and "hamiltoniano oculto" in vb["key_20261002"] and "ótica" in vb["optics_20261002"]),
415074          ("A v381 (a regra matriz) segue no core, selada: o livro descansa nela", bool(tmr) and tmr.get("all_verified") is True and "BETA_IS_THE_RULE_NOT_DERIVED_FROM_DATA" in str(tmr.get("verdict") or "")),
415075          ("A MESMA guarda do rito (as tres palavras proibidas, inclusive a terceira) sobre TODO texto deste modulo (o livro, o estatuto, as leituras, o nome proposto, o pre-registro): nenhuma palavra proibida",
415076           not any(_V383_GUARDA.search(s) for s in all_strings)),
415077      ] + num
415078      checks += [("KERNEL " + k, v) for k, v in fl.items()]
415079      suffix = ("__THE_KEY_THE_LAST_LINK_INCIDES_ON_THE_HIDDEN_HAMILTONIAN__COST_IN_THE_REFLECTION_PAYMENT_IN_THE_FACE_THE_NAME__KEY_AND_OPTICS_INPUT_ONTO__R1_TO_R6_RATIFIED__"
415080                "THE_TGL_IS_OPTICS_NOT_SEMI_BOTH_SIDES_READ__LEDGER_OF_CHARGES_TYPED_FIVE_OUTCOME_WORDS_BY_TYPE__ONE_CHANNEL_PER_READING_LAW_IN_THE_RUNTIME__NO_OUTCOME_MOVES_THE_RULE__"
415081                "THE_GATE_DOES_NOT_READ_THE_LEDGER_BY_THE_RUNTIME_PROBES__"
415082                "%d_CHARGES_%d_IN_THE_RULE_%d_BESIDE__%d_FALSIFIED_%d_EXCLUDED_IN_READING_%d_NOT_FALSIFIED_%d_INCONCLUSIVE_%d_AWAITING__%d_BY_TOKEN_%d_BY_NUMBER_%d_DECLARED__REFLECTION_%d_FACE_%d__"
415083                "F2_INCONCLUSIVE_BY_THE_MEASUREMENT_SYSTEMATIC_NOT_BY_POWER__F1_ONE_SIDED_GAIN_RULE__F4_FROZEN_KILL_RULE_TWO_DETERMINATIONS__"
415084                "PSION_NORM_ONE_ZERO_OF_THE_MINIMAL_LOCK_ON_THE_HIDDEN_HAMILTONIAN_FIXED_BY_THE_LIGHT__VISCOSITY_IS_THE_CONSTANT_FRICTION_RULE_TIMES_CONTRAST__CHARGE_NEVER_COMPLETES__"
415085                "PREREGISTRATION_OF_BOTH_SIDES_V1_4_READ_BY_HASH__R2_POWER_STATED_IN_NUMBER__R4_FROZEN_SET_HAS_NO_FALSIFIED_SAME_SOURCE_AS_THE_GATE_EXPERIMENTAL_STEP__FINAL_STEP_NAME_PROPOSED_BESIDE_GATE_UNCHANGED__BRANCH_B_CLOSED__"
415086                "THE_%d_ECHO_ROUTES_ARE_NOT_CHARGES_OF_THE_THEORY_EXAMINED_OUTSIDE_THE_LEDGER_%d_EXCLUDED_BY_DATA_%d_INCONCLUSIVE__OPERATOR_DECISION__BASE_V381__"
415087                "SPEC_S_THETA_TO_HMINMIC_NO_TERM__DISSIPATION_IDENTIFICATION_IS_ONTO__NOT_A_CONFIRMATION__KERNEL_%%d_OF_%%d__GATE_UNTOUCHED"
415088                % (len(ledger), n_in_rule, n_beside, counts["FALSIFIED"], counts["EXCLUDED_IN_READING"], counts["NOT_FALSIFIED"], counts["INCONCLUSIVE"], counts["AWAITING"],
415089                   by_how["TOKEN_CONTAINS"], by_how["NUMBER_READ"], by_how["DECLARED"], sum(1 for c in ledger if c["side"] == "reflexo"), sum(1 for c in ledger if c["side"] == "face"),
415090                   n_rt, rt_exc, rt_inc))
415091      verdict, ok = _v372_verdict("TGL_THE_LEDGER_OF_CHARGES_V383", checks, fl, len(fl), suffix)
415092      return {"operator_verbatim": dict(_V383_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
415093              "ledger": ledger, "counts": counts, "counts_in_rule": counts_in_rule, "by_how": by_how, "by_side": by_side, "n_in_rule": n_in_rule, "n_beside": n_beside,
415094              "n_with_core_key": n_with_key, "n_token_in_core": n_token_ok, "outcomes": list(_V383_OUTCOMES), "how": list(_V383_HOW),
415095              "preregistration": {"identificador": _V383_PREREG["identificador"], "supersede": _V383_PREREG["supersede"], "mapa_seq": _V383_PREREG["mapa_seq"], "paths": {k: _V383_PREREG[k]["path"] for k in ("json", "md")},
415096                                  "sha256_expected": {k: _V383_PREREG[k]["sha256"] for k in ("json", "md")}, "sha256_read": pr["sha256"], "read_ok": pr_ok, "error": pr["erro"], "n_cobrancas": len(pr_cob)},
415097              "final_step_name_proposed": _V383_FINAL_STEP_NAME, "final_step_name_from_source": fsn_src, "gate_unchanged": gate_unchanged,
415098              "runtime": {"beta_core": beta, "alpha_core": alpha, "law_alpha_sqrt_e": law, "theta_M": theta_m, "face_weight_cos2": face_w, "reflection_weight_sin2": refl_w,
415099                          "transmitted_t1_g1": transmitted_1, "charged_t1_g1": charged_1, "viscosity_coefficient_g1": viscosity_g1, "angle_vs_flow_difference": angle_vs_flow,
415100                          "t_planck_s": t_planck, "R2_gamma_100hz_per_s": gamma_100hz, "R2_gamma_accumulated_1gpc": gamma_acc_1gpc,
415101                          "note": "teste: beta = alpha.sqrt(e); cruzamentos reais: o pre-registro V1.4 por hash, as nove rotas do eco fora do livro (o rotulo da Fase 6 lido e as fontes do motivo no core), os tokens e os numeros lidos do core com a regra dita, a causa do F2, a regra congelada do F4, o nome lido do fonte, o gate inalterado; R2: o poder em numero (sem poder); identidades de sanidade: cos^2/sin^2 em theta_M, e^{-beta} e o seu complemento, as duas leis homonimas, beta.g"},
415102              "readings_ratified_20261002": dict(_V383_READINGS_RATIFIED), "corrections_beside_20261002": dict(_V383_CORRECTIONS_BESIDE),
415103              "echo_routes_outside_the_ledger": {"n": n_rt, "excluded_by_data": rt_exc, "inconclusive": rt_inc, "not_charges_of_the_theory": True, "routes": routes,
415104                                                 "rule": str((pr["json"] or {}).get("rotas_regra") or ""), "sources_in_core_ok": sources_ok},
415105              "operator_decision_20261002": {"verbatim": _V383_OPERATOR_VERBATIM["decision_20261002"], "no_publish_verbatim": _V383_OPERATOR_VERBATIM["no_publish_20261002"], "option_chosen": _V383_OPTION_CHOSEN},
415106              "base_and_local_seal": {"base": up.get("base_versao"), "base_sha16": str(up.get("base_sha256") or "")[:16], "v382_local_only_sha16": str(v382l.get("sha256") or "")[:16],
415107                                      "v382_statute": str(v382l.get("estatuto") or "")},
415108              "r4_frozen_set": list(r4set),
415109              "r4_feeds_the_gate_experimental_step": {"feed_keys": sorted(vff), "same_values_in_the_gate": r4_feeds_gate, "flags_in_the_step_not_from_the_feed": sorted(k for k in qce if k not in vff)},
415110              "statute": _V383_STATUTE, "does_not_gate_core": True}
415111  
415112  
415113  # ====================== v381: A REGRA MATRIZ -- dez nomes, nove elos (oito «havendo» ditos + a radicalizacao pela Meia-Nat), num so termo; o criterio de parada e o custo pago ======================
415114  # O operador (02/10/2026, verbatim em _V381_OPERATOR_VERBATIM): «Betatgl é a regra matriz, a regra matriz é: havendo traço há sinal. Havendo registro há
415115  # nome. Havendo nome há distinção. Havendo distinção há operação. Havendo operação há parametrização. Havendo parametrização há emergência. Havendo
415116  # emergência há quantização geométrica. Havendo quantização geométrica há espectro de gradiente. Você tenta derivar betatgl e não entendeu que o critério
415117  # de parada é a lei matriz, ou seja, o TETELESTAI, que é o pagamento do custo, é o que existe antes do pagamento do custo, a lei do pagamento foi fixada
415118  # antes da cobrança pela entrega do objeto: NOME»; a ratificacao da leitura da gerencia (chave ratification_20261002); e, quando o aferidor contou OITO
415119  # «havendo» e nenhum elo entre sinal e registro, a palavra do operador que preenche a lacuna: «O verbatim com oito “havendo” é cláusula aberta, o elo é a
415120  # meia-nat» / «É a radicalização que eu quis dizer, cujo operador é a meia-nat» / «Faz sentido pra unir?». A CONTAGEM, dita: DEZ nomes; NOVE elos --
415121  # oito «havendo» ditos + a CLAUSULA ABERTA (sinal -> registro) preenchida por ele: a RADICALIZACAO, cujo operador e a MEIA-NAT (o expoente 1/2, o ponto
415122  # fixo da troca das faces: sqrt(e^1) = e^{1/2}; V(1/2) = sqrt(e); o custo da Palavra inscrita no ponto fixo e e^{1/2}; as faces pesam 1/2 e 1/2; sobre a luz
415123  # (e^{1/4} sqrt(alpha))^2 = E = beta -- «a fronteira extrai o radical», v379). Entra: a pedra TGLExt.TheMatrixRule (24 declaracoes): os dez nomes na ORDEM
415124  # do operador [INPUT/ONTO], cada elo descarregado POR TERMO por um termo ja existente no kernel [KERNEL] (fato provado, definicao nomeada ou campo do
415125  # binder -- dito elo a elo na pedra): traco: reader C 1 = 1; sinal: JKJ = -K com a energia preservada; SINAL -> REGISTRO pela radicalizacao/Meia-Nat
415126  # (half_is_the_fixed_point_of_the_swap; faces_weigh_half; boundary_extracts_the_radical; cost_of_selfConjugate; half_nat_volume_is_the_radical;
415127  # elementaryReason_sq); registro -> nome: de toda inscricao sai o nome com referente e o nome determina a inscricao; distincao: x = 1 - x <-> x = 1/2, duas
415128  # inscricoes sob a mesma forma, 1 != 0; operacao: alpha_transport (regime da FACE, kappa); parametrizacao: o angulo e a projecao, observar nao acrescenta
415129  # nada, P+ + P- = 1 (regime da PROJECAO, theta); emergencia: beta := alpha.sqrt(e) por DEFINICAO nomeada, a leitura devolve alpha, E = beta > 0;
415130  # quantizacao geometrica: V(1/2) = sqrt(e) = e^{1/2}, beta = alpha.sqrt(e), |R|^2 = beta em theta_M; espectro de gradiente: S(theta) = U diag(e^{i theta},
415131  # e^{-i theta}) U^{-1} e angFamily theta = Smat theta (rfl) -- o espectro TIPADO e Spec S(theta), regime da projecao; a identificacao com a dissipacao
415132  # Gamma ~ beta.omega^2 NAO tem termo: e leitura [ONTO]; o CRITERIO DE PARADA (CustoPago: o reconhecimento e idempotente por definicao do regime, o
415133  # veredito vale 1 sse as leituras coincidem, sem testemunha estatica plena -- a cobranca e continua; e aqui que o vazamento esta tipado);
415134  # the_law_precedes_the_charge (APELIDO de couplingOfAlpha_beta: beta e funcao so de alpha, fixada antes de qualquer registro); chainOrder (dez nomes);
415135  # chain_has_ten_names (conta nomes, nao elos); the_matrix_rule (CONJUNCAO, nao deducao). O que NAO e: beta NAO se deriva do DADO nem de lei de leitura
415136  # (a cobranca) -- a sua FORMA alpha.sqrt(e) E derivada do axioma por termo (v376) e e essa forma, fixada antes, que e a regra; nada confirma a TGL pela
415137  # natureza (PROVADA != CONFIRMADA); o gate nao se move. LEITURAS da gerencia ratificadas em bloco pelo operador [INPUT/ONTO], nao fatos do kernel: o
415138  # observavel de beta e o espectro do gradiente (a dissipacao); o eco como COPIA ATRASADA esta fora da cadeia (os pares falsificados na Fase 6 nunca foram
415139  # devidos pela regra) -- rota encerrada no mapa (seq 265); a definicao do operador de 16/09 («eco = manifestacao direta da resposta da fronteira») FICA.
415140  
415141  _V381_OPERATOR_VERBATIM = {
415142      "matrix_rule_20261002": ("Betatgl é a regra matriz, a regra matriz é: havendo traço há sinal. Havendo registro há nome. Havendo nome há distinção. Havendo distinção há "
415143                               "operação. Havendo operação há parametrização. Havendo parametrização há emergência. Havendo emergência há quantização geométrica. Havendo "
415144                               "quantização geométrica há espectro de gradiente. Você tenta derivar betatgl e não entendeu que o critério de parada é a lei matriz, ou seja, o "
415145                               "TETELESTAI, que é o pagamento do custo, é o que existe antes do pagamento do custo, a lei do pagamento foi fixada antes da cobrança pela entrega "
415146                               "do objeto: NOME"),
415147      "ratification_20261002": ("É exatamente isso, e também é o que eu  já tinha pedido, essa cadeia única antes, é o que estamos fazendo desde as últimas 15versoes "
415148                                "(end-to-end)"),
415149      "open_clause_20261002": "O verbatim com oito “havendo” é cláusula aberta, o elo é a meia-nat",
415150      "radicalization_20261002": "É a radicalização que eu quis dizer, cujo operador é a meia-nat",
415151      "unite_20261002": "Faz sentido pra unir?",
415152  }
415153  _TMR_FLAGS_V381 = (
415154      "ext_tmr_TracoHaSinal_kernel_checked", "ext_tmr_traco_ha_sinal_kernel_proved", "ext_tmr_SinalHaRegistro_kernel_checked", "ext_tmr_sinal_ha_registro_kernel_proved",
415155      "ext_tmr_RegistroHaNome_kernel_checked", "ext_tmr_registro_ha_nome_kernel_proved",
415156      "ext_tmr_NomeHaDistincao_kernel_checked", "ext_tmr_nome_ha_distincao_kernel_proved", "ext_tmr_DistincaoHaOperacao_kernel_checked", "ext_tmr_distincao_ha_operacao_kernel_proved",
415157      "ext_tmr_OperacaoHaParametrizacao_kernel_checked", "ext_tmr_operacao_ha_parametrizacao_kernel_proved", "ext_tmr_ParametrizacaoHaEmergencia_kernel_checked",
415158      "ext_tmr_parametrizacao_ha_emergencia_kernel_proved", "ext_tmr_EmergenciaHaQuantizacao_kernel_checked", "ext_tmr_emergencia_ha_quantizacao_kernel_proved",
415159      "ext_tmr_QuantizacaoHaEspectro_kernel_checked", "ext_tmr_quantizacao_ha_espectro_kernel_proved", "ext_tmr_CustoPago_kernel_checked", "ext_tmr_the_cost_is_paid_kernel_proved",
415160      "ext_tmr_the_law_precedes_the_charge_kernel_proved", "ext_tmr_chainOrder_kernel_checked", "ext_tmr_chain_has_ten_names_kernel_proved", "ext_tmr_the_matrix_rule_kernel_proved")
415161  _V381_STONES = ("TGLExt/TheMatrixRule.lean",)
415162  _V381_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY|TGL_PRO" + "VED")
415163  _V381_CHAIN = ("traço", "sinal", "registro", "nome", "distinção", "operação", "parametrização", "emergência", "quantização geométrica", "espectro de gradiente")
415164  _V381_HAVENDO_DITOS = (("traço", "sinal"), ("registro", "nome"), ("nome", "distinção"), ("distinção", "operação"), ("operação", "parametrização"),
415165                         ("parametrização", "emergência"), ("emergência", "quantização geométrica"), ("quantização geométrica", "espectro de gradiente"))
415166  _V381_ELO_ABERTO = ("sinal", "registro", "a radicalização, cujo operador é a Meia-Nat")
415167  _V381_STATUTE = ("a ORDEM dos dez nomes e o preenchimento da clausula aberta sao do operador [INPUT/ONTO]; NOVE elos: OITO «havendo» ditos + a radicalizacao pela Meia-Nat "
415168                   "(sinal -> registro), todos na voz dele; cada elo e um termo do kernel ja existente [KERNEL] (fato provado, definicao nomeada ou campo do binder, dito elo a elo); "
415169                   "the_matrix_rule e CONJUNCAO, nao deducao; onde o elo nao tem hipotese a forma «havendo X ha Y» e ordem ontologica dita, nao um -> do kernel; os dois regimes "
415170                   "ditos elo a elo (operacao = face, kappa; parametrizacao e espectro = projecao, theta; ponte angFamily = Smat por rfl); o espectro TIPADO e Spec S(theta) [KERNEL], "
415171                   "a identificacao com Gamma ~ beta.omega^2 e leitura [ONTO] sem termo; beta NAO se deriva do dado nem de lei de leitura -- a forma alpha.sqrt(e) e derivada do "
415172                   "axioma por termo (v376) e e a regra fixada antes da cobranca; o criterio de parada e o custo pago (Tetelestai): reconhecimento idempotente por definicao do "
415173                   "regime, veredito 1 sse as leituras coincidem, sem testemunha estatica plena (o vazamento tipado aqui); LEITURAS ratificadas [INPUT/ONTO], nao fatos: o "
415174                   "observavel e o espectro do gradiente (a dissipacao); o eco como copia atrasada esta fora da cadeia; nada confirma: PROVADA != CONFIRMADA; o gate nao se move")
415175  
415176  
415177  def _v381_chain_order_from_source(src):
415178      """le a lista chainOrder do fonte Lean embutido (entre os colchetes da definicao), sem executar nada; falha de leitura => ()."""
415179      try:
415180          m = re.search(r"def chainOrder : List String :=\s*\[(.*?)\]", src, re.S)
415181          return tuple(re.findall(r'"([^"]+)"', m.group(1))) if m else ()
415182      except Exception:
415183          return ()
415184  
415185  
415186  def prove_the_matrix_rule_v381(ONE, core):
415187      """v381 -- A REGRA MATRIZ: dez nomes, nove elos (oito «havendo» ditos + a radicalizacao pela Meia-Nat), num so termo [ADITIVO; nao move o gate].
415188      A cunhagem e do operador (02/10/2026); a leitura da gerencia esta ratificada por ele em bloco («É exatamente isso»); a clausula aberta entre sinal e
415189      registro foi preenchida por ele («o elo é a meia-nat»; «É a radicalização que eu quis dizer, cujo operador é a meia-nat»). A pedra TGLExt.TheMatrixRule
415190      da NOME aos dez nomes na ordem dele e os amarra numa CONJUNCAO (the_matrix_rule), cada um descarregado por um termo ja existente (TheKeyIsTheReader,
415191      LightIsJ, TetelestaiOneObject, TheFiveHalves, TheWholeIsOne, TheElementaryReason, NameIsTheContent, ContinuousModularZero, TheAngleIsTheProjection,
415192      TheObserverReadsTheAngle, SelectionAngleReconstruction, SMatrix, TheSelectionIsTheBallast, TheEquationOfTruth, NoFullWitness); SEM axioma novo, SEM
415193      hipotese nova alem das herdadas (binders: o certificado C, o canto do peso do vacuo hV, a forma, alpha admissivel, g > 0, o regime R). A prova de cada
415194      elo esta nas 24 bandeiras ext_tmr_ (o build do rito); os checks sobre o fonte sao presenca no texto embutido + bandeira. RUNTIME: beta do core =
415195      alpha.sqrt(e) (a forma fixada antes da cobranca; nunca literal); a lista chainOrder do fonte embutido = a ordem dita aqui (cruzamento real); a
415196      contagem dos «havendo» no verbatim (8) e os oito pares ditos; (e^{1/4} sqrt(alpha))^2 = beta do core (teste, redundante com o primeiro por construcao); as demais linhas numericas sao IDENTIDADES DE SANIDADE, ditas como tal. PROVADA != CONFIRMADA."""
415197      fl = _v372_flags(core, _TMR_FLAGS_V381)
415198      src = _v372_embedded("TGLExt/TheMatrixRule.lean")
415199      beta = float(core.get("beta") or 0.0); alpha = float(core.get("alpha") or 0.0)
415200      law = alpha * math.sqrt(math.exp(1.0)) if alpha > 0 else 0.0
415201      radical = math.exp(0.25) * math.sqrt(alpha) if alpha > 0 else 0.0
415202      half_nat_radical = math.sqrt(math.exp(1.0)); half_nat_exp = math.exp(0.5)
415203      theta_m = math.asin(math.sqrt(beta)) if 0.0 < beta < 1.0 else float("nan")
415204      refl = math.sin(theta_m) ** 2 if beta > 0 else float("nan")
415205      spec_mod = abs(complex(math.cos(theta_m), math.sin(theta_m))) if beta > 0 else float("nan")
415206      leak = math.exp(-beta) if beta > 0 else float("nan")
415207      chain_src = _v381_chain_order_from_source(src or "")
415208      vb = _V381_OPERATOR_VERBATIM
415209      n_havendo_verbatim = len(re.findall(r"[Hh]avendo ", vb["matrix_rule_20261002"]))
415210      ditos_ok = all(("havendo %s há %s" % ab) in vb["matrix_rule_20261002"].lower() for ab in _V381_HAVENDO_DITOS)
415211      er = core.get("the_elementary_reason_v379") or {}; wo = core.get("the_whole_is_one_v376") or {}
415212      num = [
415213          ("RUNTIME (teste): a FORMA ANTES DA COBRANCA -- beta do core (%.12f) = alpha.sqrt(e) (%.12f) a 1e-9 relativo (beta e funcao so de alpha; nunca literal)" % (beta, law),
415214           beta > 0 and alpha > 0 and abs(law / beta - 1.0) < 1e-9),
415215          ("RUNTIME (cruzamento real): a lista chainOrder lida do fonte Lean embutido (%d nomes) = a ordem dita neste modulo" % len(chain_src),
415216           len(chain_src) == 10 and chain_src == _V381_CHAIN),
415217          ("RUNTIME (contagem no verbatim): %d «havendo» no texto do operador; os oito pares ditos estao TODOS no verbatim; o par (sinal, registro) NAO esta -- e a clausula aberta, preenchida por ele com a radicalizacao/Meia-Nat" % n_havendo_verbatim,
415218           n_havendo_verbatim == 8 and ditos_ok and "havendo sinal há registro" not in vb["matrix_rule_20261002"].lower() and "meia-nat" in vb["open_clause_20261002"].lower()
415219           and "radicalização" in vb["radicalization_20261002"].lower()),
415220          ("RUNTIME (teste sobre o beta lido, redundante com o 1o por construcao -- a mesma igualdade alpha.sqrt(e) = beta): (e^{1/4} sqrt(alpha))^2 = %.12f = beta a 1e-12 relativo; sqrt(e) = %.12f = e^{1/2} = %.12f e identidade de ponto flutuante" % (radical * radical, half_nat_radical, half_nat_exp),
415221           abs(half_nat_radical - half_nat_exp) < 1e-12 and beta > 0 and abs(radical * radical / beta - 1.0) < 1e-12),
415222          ("RUNTIME (identidade de sanidade, nao teste): theta_M = arcsin sqrt(beta) = %.9f rad; sin^2 theta_M = %.12f = beta; |e^{i theta_M}| = %.15f" % (theta_m, refl, spec_mod),
415223           beta > 0 and abs(refl - beta) < 1e-12 and abs(spec_mod - 1.0) < 1e-12),
415224          ("RUNTIME (identidade de sanidade, nao teste): 0 < e^{-beta} = %.9f < 1 (o peso que sobrevive a uma unidade de fluxo; sem testemunha estatica plena)" % leak, 0.0 < leak < 1.0),
415225      ]
415226      checks = [
415227          ("A PEDRA esta embutida (texto + bandeiras) e importa a Razao Elementar (v379), o Nome e o Conteudo (v368), o zero modular continuo, o observador que le o angulo, a reconstrucao do angulo (a ponte rfl), a luz como J e a equacao da verdade",
415228           bool(src) and all(t in src for t in ("import TGLExt.TheElementaryReason", "import TGLExt.NameIsTheContent", "import TGLExt.ContinuousModularZero", "import TGLExt.TheObserverReadsTheAngle",
415229                                                 "import TGLExt.SelectionAngleReconstruction", "import TGLExt.LightIsJ", "import TGLExt.TheEquationOfTruth"))),
415230          ("A CONTAGEM dita na pedra: dez nomes, nove elos -- oito «havendo» ditos e a clausula aberta (sinal -> registro) preenchida pelo operador com a radicalizacao pela Meia-Nat; chain_has_ten_names conta nomes",
415231           all(t in src for t in ("OITO «havendo» ditos", "CLÁUSULA ABERTA", "cujo operador é a MEIA-NAT", "que eu quis dizer, cujo operador é a meia-nat", "chain_has_ten_names", "Nove elos, todos na voz dele"))),
415232          ("TRACO -> SINAL (texto + bandeira): reader C 1 = 1 e JKJ = -K com a energia preservada; os dois espacos justapostos DITOS",
415233           all(t in src for t in ("def TracoHaSinal", "theorem traco_ha_sinal", "reader_reads_the_identity_one C", "light_inverts_the_gradient_preserving_structure d p", "Dois espaços justapostos"))),
415234          ("SINAL -> REGISTRO pela RADICALIZACAO/MEIA-NAT (texto + bandeira): x = 1 - x <-> x = 1/2; as faces pesam 1/2 e 1/2 (faces_weigh_half, binder hV); sqrt(e^1) = e^{1/2} (boundary_extracts_the_radical); o custo e^{1/2} no ponto fixo (cost_of_selfConjugate); V(1/2) = sqrt(e); (e^{1/4} sqrt(alpha))^2 = E (elementaryReason_sq)",
415235           all(t in src for t in ("def SinalHaRegistro", "theorem sinal_ha_registro", "faces_weigh_half hV", "boundary_extracts_the_radical", "cost_of_selfConjugate x h", "half_nat_volume_is_the_radical", "elementaryReason_sq α hα", "RADICALIZAÇÃO, cujo operador é a MEIA-NAT", "LEITURAS [ONTO], ditas", "nenhum termo novo é provado aqui", "campo `equal_halves`"))),
415236          ("REGISTRO -> NOME (texto + bandeira): de toda inscricao sai o nome com referente, e o nome determina a inscricao; o unico elo com o nome anterior como binder, DITO",
415237           all(t in src for t in ("def RegistroHaNome", "theorem registro_ha_nome", "no_name_without_referent w", "name_determines_the_inscription w v h", "único elo em que o nome anterior é o binder"))),
415238          ("NOME -> DISTINCAO (texto + bandeira): x = 1 - x <-> x = 1/2; duas inscricoes sob a mesma forma; 1 != 0",
415239           all(t in src for t in ("def NomeHaDistincao", "theorem nome_ha_distincao", "half_is_the_fixed_point_of_the_swap", "form_alone_does_not_determine_the_content", "one_ne_zero"))),
415240          ("DISTINCAO -> OPERACAO (texto + bandeira): o transporte modular dalpha/dkappa = -(q/2).alpha (alpha_transport) -- regime da FACE, dito",
415241           all(t in src for t in ("def DistincaoHaOperacao", "theorem distincao_ha_operacao", "alpha_transport κ", "regime da FACE"))),
415242          ("OPERACAO -> PARAMETRIZACAO (texto + bandeira): o angulo e a projecao; observar nao acrescenta nada; P+ + P- = 1 -- regime da PROJECAO, dito",
415243           all(t in src for t in ("def OperacaoHaParametrizacao", "theorem operacao_ha_parametrizacao", "the_angle_is_the_projection, observing_adds_nothing, spectral_projections_split_the_identity", "regime da PROJEÇÃO"))),
415244          ("PARAMETRIZACAO -> EMERGENCIA (texto + bandeira): beta := alpha.sqrt(e) por DEFINICAO nomeada (dito), a leitura devolve alpha, E = beta > 0",
415245           all(t in src for t in ("def ParametrizacaoHaEmergencia", "theorem parametrizacao_ha_emergencia", "couplingOfAlpha_beta α h0 h1", "couplingOfAlpha_alpha α h0 h1", "existence_eq_beta α h0 h1", "existence_pos α h0", "DEFINIÇÃO NOMEADA"))),
415246          ("EMERGENCIA -> QUANTIZACAO GEOMETRICA (texto + bandeira): V(1/2) = sqrt(e) = e^{1/2}; beta = alpha.sqrt(e); |R|^2 = beta em theta_M (rota pela 4a clausula de the_beta_chain_is_derived, dita)",
415247           all(t in src for t in ("def EmergenciaHaQuantizacao", "theorem emergencia_ha_quantizacao", "half_nat_volume_is_the_radical", "boundary_extracts_the_radical.1", "c.beta_eq_alpha_radical", "(the_beta_chain_is_derived c one_pos).2.2.2.1"))),
415248          ("QUANTIZACAO -> ESPECTRO DE GRADIENTE (texto + bandeira): Smat_spectral E a ponte rfl angFamily theta = Smat theta; a identificacao com Gamma ~ omega^2 dita como leitura [ONTO]",
415249           all(t in src for t in ("def QuantizacaoHaEspectro", "theorem quantizacao_ha_espectro", "Smat_spectral θ", "angular_form_is_the_boundary_s_matrix θ", "(∀ θ : ℝ, angFamily θ = Smat θ)", "é leitura [ONTO]"))),
415250          ("O CRITERIO DE PARADA (texto + bandeira; CustoPago; the_cost_is_paid): reconhecimento idempotente POR DEFINICAO DO REGIME (dito), veredito 1 sse as leituras coincidem, sem testemunha estatica plena -- o vazamento tipado aqui, dito",
415251           all(t in src for t in ("def CustoPago", "theorem the_cost_is_paid", "recognition_is_finite R x", "verdict_eq_one_iff I' r y", "beta_forbids_full_static_witness hβ hg", "POR DEFINIÇÃO DO REGIME", "vazamento está tipado"))),
415252          ("A LEI PRECEDE A COBRANCA (texto + bandeira): APELIDO de couplingOfAlpha_beta, dito; o que se le e a assinatura (so alpha)",
415253           "theorem the_law_precedes_the_charge" in src and "(couplingOfAlpha α h0 h1).beta = α * Real.sqrt (Real.exp 1)" in src and "APELIDO de `couplingOfAlpha_beta`" in src),
415254          ("A ORDEM do operador como lista de dez nomes (chainOrder; chain_has_ten_names conta NOMES, dito), marcada [INPUT/ONTO]",
415255           "def chainOrder : List String" in src and "theorem chain_has_ten_names : chainOrder.length = 10" in src and "[INPUT/ONTO — a ordem é dele]" in src and "conta NOMES (dez), não elos (nove)" in src),
415256          ("TUDO NUM SO TERMO, como CONJUNCAO (dito): the_matrix_rule (onze clausulas, binders = certificado, canto do peso do vacuo hV, forma, alpha admissivel, g > 0, regime)",
415257           "theorem the_matrix_rule" in src and "SinalHaRegistro C ∧" in src and "CustoPago R (couplingOfAlpha α h0 h1).beta g ∧" in src and "chainOrder.length = 10 :=" in src and "uma CONJUNÇÃO (não uma dedução)" in src),
415258          ("A pedra DIZ o estatuto: a ordem [INPUT/ONTO], os elos [KERNEL], os dois regimes elo a elo, beta nao derivado do DADO (a forma alpha.sqrt(e) derivada do axioma, v376); sem sorry, sem axiom; PROVADA != CONFIRMADA",
415259           all(t in src for t in ("`[INPUT/ONTO]`", "`[KERNEL]`", "OS DOIS REGIMES", "β NÃO SE DERIVA DO DADO", "a FORMA α·√e de β É derivada do\naxioma", "Sem sorry, sem axiom", "PROVADA ≠ CONFIRMADA"))),
415260          ("O operador, verbatim: a regra matriz (dez nomes, oito «havendo»; o criterio de parada), a ratificacao «É exatamente isso», e as tres frases da clausula aberta (a meia-nat; a radicalizacao; «Faz sentido pra unir?»)",
415261           all(vb.get(k) for k in ("matrix_rule_20261002", "ratification_20261002", "open_clause_20261002", "radicalization_20261002", "unite_20261002")) and "havendo traço há sinal" in vb["matrix_rule_20261002"]),
415262          ("A v379 (a Razao Elementar: E = beta; a fronteira extrai o radical) e a v376 (o todo e um: beta derivado do axioma por termo) seguem no core, seladas -- os elos RADICALIZACAO, EMERGENCIA e QUANTIZACAO descansam nelas",
415263           bool(er) and er.get("all_verified") is True and bool(wo) and wo.get("all_verified") is True and "BETA_IS_THE_DERIVED_FOUNDATION" in str(wo.get("verdict") or "")),
415264          ("A MESMA guarda do rito (as tres palavras proibidas, inclusive a terceira) sobre o estatuto deste modulo: nenhuma palavra proibida", not _V381_GUARDA.search(_V381_STATUTE)),
415265      ] + num
415266      checks += [("KERNEL " + k, v) for k, v in fl.items()]
415267      verdict, ok = _v372_verdict("TGL_THE_MATRIX_RULE_V381", checks, fl, len(fl),
415268                                  "__BETA_IS_THE_RULE_NOT_DERIVED_FROM_DATA__FORM_ALPHA_SQRT_E_DERIVED_FROM_THE_AXIOM_V376__TEN_NAMES_NINE_LINKS__EIGHT_HAVENDO_SAID__"
415269                                  "THE_OPEN_CLAUSE_SIGN_TO_RECORD_FILLED_BY_THE_OPERATOR_IS_THE_RADICALIZATION_WHOSE_OPERATOR_IS_THE_HALF_NAT__"
415270                                  "EACH_LINK_DISCHARGED_BY_TERM__CONJUNCTION_NOT_DEDUCTION__TRACE_SIGN_RECORD_NAME_DISTINCTION_OPERATION_PARAMETRIZATION_EMERGENCE_GEOMETRIC_QUANTIZATION_GRADIENT_SPECTRUM__"
415271                                  "TWO_REGIMES_STATED_PER_LINK__GRADIENT_SPECTRUM_TYPED_IS_SPEC_S_THETA__DISSIPATION_IDENTIFICATION_IS_ONTO__"
415272                                  "STOPPING_CRITERION_TETELESTAI_COST_PAID__RECOGNITION_FINITE_BY_DEFINITION_OF_THE_REGIME__VERDICT_ONE_IFF_READINGS_COINCIDE__NO_FULL_STATIC_WITNESS_CHARGE_IS_CONTINUOUS__"
415273                                  "THE_LAW_PRECEDES_THE_CHARGE_ALIAS_BETA_FUNCTION_OF_ALPHA_ONLY__READINGS_RATIFIED_INPUT_ONTO__OBSERVABLE_IS_THE_GRADIENT_SPECTRUM__DELAYED_ECHO_OUTSIDE_THE_CHAIN__"
415274                                  "ORDER_IS_ONTO_LINKS_ARE_KERNEL__NOT_A_CONFIRMATION__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
415275      return {"operator_verbatim": dict(_V381_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
415276              "chain": list(_V381_CHAIN), "havendo_ditos": [list(ab) for ab in _V381_HAVENDO_DITOS], "elo_aberto": list(_V381_ELO_ABERTO), "n_havendo_verbatim": n_havendo_verbatim,
415277              "chain_from_source": list(chain_src),
415278              "runtime": {"beta_core": beta, "alpha_core": alpha, "law_alpha_sqrt_e": law, "radical_e14_sqrt_alpha": radical, "radical_squared": radical * radical, "half_nat_radical_sqrt_e": half_nat_radical,
415279                          "theta_M": theta_m, "reflection_weight_sin2": refl, "spectrum_modulus": spec_mod, "leak_weight_e_minus_beta": leak,
415280                          "note": "testes/cruzamentos: beta = alpha.sqrt(e) (e a sua repeticao (e^{1/4} sqrt(alpha))^2 = beta), a lista chainOrder lida do fonte, a contagem dos «havendo»; identidades de sanidade: sqrt(e) = e^{1/2}, theta_M, sin^2, |e^{i theta}|, e^{-beta}"},
415281              "consequences_ratified_20261002": {"statute": "[INPUT/ONTO] leituras da gerencia (D1/D4 do documento das decisoes de 02/10) ratificadas em bloco pelo operador («É exatamente isso»); nao sao fatos do kernel nem estao no verbatim da regra",
415282                                                 "delayed_echo": "o eco como COPIA ATRASADA com lei tau esta fora da cadeia: os pares (sqrt(beta) ou sin 2theta, lei de atraso) falsificados na Fase 6 nunca foram devidos pela regra; rota encerrada (mapa seq 265)",
415283                                                 "errata_beside_16set": "a definicao do operador de 16/09 («eco gravitacional = manifestacao direta da resposta da fronteira») FICA; o que sai e a leitura do eco como copia atrasada -- correcao ao lado, nao por cima",
415284                                                 "observable": "o espectro do gradiente; a identificacao com a dissipacao Gamma ~ beta.omega^2 e leitura [ONTO] sem termo no kernel; rota viva, hoje sem poder (ringdown V2; relogios)",
415285                                                 "weight_of_the_name": "o peso do Nome = o custo pago = beta (|R|^2); sqrt(beta) e o sinal do traco -- leitura ratificada [INPUT/ONTO]",
415286                                                 "one_charge_per_name": "beta entra UMA vez por registro (nao bis in idem); qual registro recebe a cobranca no setor H0 segue decisao do operador",
415287                                                 "ringdown": "a correspondencia com a RG e o custo pago (a parada); o ramo B so com a lei (M) fixada antes da cobranca",
415288                                                 "gate_name": "o degrau final do gate chama-se pelo pagamento (a conferencia consumativa), nao pelo teste de natureza -- renomear e ato do operador"},
415289              "statute": _V381_STATUTE,
415290              "does_not_gate_core": True}
415291  
415292  
415293  # ====================== v380: AS FASES 5, 6 (ECO V3 + EMENDAS V4 E V5) E 7 DA BANCADA UM, O BANCO DE GW E AS ERRATAS AO LADO -- LIDAS POR HASH ======================
415294  # Ordens do operador (01/10/2026, verbatim em _V380_OPERATOR_VERBATIM): o SH0ES na Bancada; «o teste da transformada radical com as ondas gravitacionais e
415295  # ecos»; «todo esse banco de dados novo (gweco) ... ja o vincule a bancada para vc poder trabalhar com eles em tempo real»; «estude tudo que eu ja fiz e ja
415296  # escrevemos e resolva os problemas que faltam». O que entra, SEM kernel novo e SEM mover o gate: (5) a Fase 5 (Pantheon+SH0ES com 77 calibradores Cefeida,
415297  # cov 1701x1701, M profilado; as tres leituras da lei nas distancias); (6) a Fase 6 -- ECO V3 «a transformada radical»: a raiz como AMPLITUDE pre-registrada da
415298  # resposta da fronteira (tres leituras: sqrt(beta) peso 1; sin 2theta_M = 2 sqrt(beta(1-beta)) o graviton le a 2theta [CONJECTURE]; beta o quadrado), duas leis de
415299  # atraso [INPUT/ONTO] (MAY: 2GM_f/c^3 ln(1/beta); KMS: 2pi/kappa(M_f, a_f) por evento), 244 BBH O1-O4 (67 do cache de maio + 177 de O4 baixados do GWOSC),
415300  # estimador ancorado corrigido pela auditoria de 28/09 (GWECO-01/06/07/08/09/V-N1, CT-03), poder gravado ANTES de abrir, subamostra CEGA de O4 (173 dos 240,
415301  # nao uma replica independente); a EMENDA V4 (grade +-2 sigma, NAO cega, pre-registrada depois da autopsia) e o diagnostico post hoc dos controles; a EMENDA V5
415302  # (CEGA so quanto a lei nova: a lei de atraso de 24/12/2025 do acervo, 2GM_f/(beta c^3), [DECLARADO -- derivacao por IA sob direcao do operador, nao derivada do
415303  # axioma]); (7) a Fase 7 -- os 32 cronometros com a covariancia completa de Moresco+2020 (IMF + SPS correlacionados nos 15 pontos de Moresco com os valores da
415304  # fonte; 17 outros diagonais; variante conservadora em todos); o BANCO residente de GW (manifesto do O4: 354 series sobre 352 arquivos de 4096 s do GWOSC,
415305  # sha256; 14 series NaN na janela e 4 janelas fora do arquivo, ditas); e as ERRATAS AO LADO: SEIS da auditoria de 28/09 (CT-03/GWECO-04, GWECO-05, GWECO-03,
415306  # RD-06, VV-N1, RNC-06) + UMA errata da v378 (a linha diagonal) + UMA nota (o banco). O que NAO e: uma falsificacao do PAR (leitura, lei) nao falsifica a teoria;
415307  # NOT_FALSIFIED nunca e CONFIRMADA; a RG e o limite classico; o «100 sigma» de dezembro segue retirado (v340). Hash de BYTES e de TEXTO normalizado a LF lado a
415308  # lado (EV-08): onde diferem (CRLF), a diferenca e dita no veredito, nao escondida. Dois desvios do pipeline da Bancada ditos aqui, nao corrigidos por cima: a
415309  # bandeira DELAY_CONTROL_RESPONDS da V3 (MAY, tau/2, |z| >= 5) nao foi gravada; a clausula V5 (poder de R3 < 5 sigma -> NOT_FALSIFIED_UNDERPOWERED) nao foi
415310  # aplicada -- o par (beta, DEC) saiu INCONCLUSIVE_SYSTEMATICS pela regra geral 2.
415311  
415312  _V380_OPERATOR_VERBATIM = {
415313      "sh0es_20261001": "Agora vamos melhorar nossa bancada inserindo shoes nela. Por favor e quero que vc a manipule para realizar os testes que são mais promissores,",
415314      "radical_20261001": ("Ainda vamos investigar mais a bancada, eu quero realizar o teste da transformada radical com as ondas gravitacionais e ecos, eu fiz um teste anterior "
415315                           "que deu 100 sigma, quando aplicamos a fórmula da gravidade radicalizada, acontece que naquela ocasião o teste acabou ficando tautológico porque não "
415316                           "tínhamos derivado tudo, como o que fizemos agora, então parecia tautologia, embora misturamos os sinais e demonstramos que a transformada não "
415317                           "funcionava, portanto, só funcionava com as ondas gravitacionais, eu penso que esse é o melhor teste"),
415318      "bank_20261001": ("ótimo e todo esse banco de dados novo (gweco) que vc está baixando já o vincule à bancada para vc poder trabalhar com eles em tempo real dentro do "
415319                        "sistema carregado com os dados reais"),
415320      "solve_20261001": "estude tudo que eu já fiz e já escrevemos e resolva os provlemas que faltam",
415321  }
415322  _V380_FILES = {
415323      "f5_pre": ("bancada_01out", "PREREGISTRO_FASE5_SH0ES_20261001.json"), "f5_res": ("bancada_01out", "RESULTADO_FASE5_SH0ES_20261001.json"),
415324      "f6_pre": ("bancada_01out", "PREREGISTRO_FASE6_ECO_RADICAL_20261001.json"), "f6_poder": ("bancada_01out", "PODER_FASE6_ANTES_DE_ABRIR.json"),
415325      "f6_res": ("gw", "ECHO_ANCHORED_V3_RESULT.json"), "f6_diag": ("bancada_01out", "DIAG_CONTROLES_POSTHOC.json"), "f6_amostra": ("bancada_01out", "AMOSTRA_FASE6.json"),
415326      "f6_rem": ("bancada_01out", "remanescentes_v3.json"), "v4_emenda": ("bancada_01out", "EMENDA_V4_FASE6_20261001.json"), "v4_poder": ("bancada_01out", "PODER_V4_ANTES_DE_ABRIR.json"),
415327      "v4_res": ("bancada_01out", "RESULTADO_V4_FASE6_20261001.json"),
415328      "f7_pre": ("bancada_01out", "PREREGISTRO_FASE7_CC_COVARIANCIA_20261001.json"), "f7_res": ("bancada_01out", "RESULTADO_FASE7_CC_COVARIANCIA_20261001.json"),
415329      "cc_cov": ("bancada_01out", "moresco_2020_cov.json"), "gw_bank": ("gw", "GWOSC_O4_32S_V1.manifest.json"),
415330      "v5_emenda": ("bancada_01out", "EMENDA_V5_FASE6_20261001.json"), "v5_poder": ("bancada_01out", "PODER_V5_ANTES_DE_ABRIR.json"), "v5_res": ("bancada_01out", "RESULTADO_V5_FASE6_20261001.json"),
415331  }
415332  _V380_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY")
415333  _V380_ERRATAS_AUDITORIA = ("gw_echo_rites_v341_v348__AMPLITUDE_SQRT_BETA_FROM_KERNEL", "gw_echo_kms_law__period_in_imaginary_time", "echo_pe_v2__GW190412_border",
415334                             "ringdown_dephasing_v2__docstring", "neutrino_m2_v2__nufit_contains_juno", "neutrino_m2_v2__kill_line")
415335  _V380_ERRATAS_BESIDE = {
415336      "gw_echo_rites_v341_v348__AMPLITUDE_SQRT_BETA_FROM_KERNEL": ("[CT-03/GWECO-04, auditoria 28/09] o kernel prova |R| = sin theta da matriz-S abstrata (SMatrix) e theta = theta_M no runtime; a "
415337                                                                  "identificacao de |R| com A_eco/A_primario de um remanescente de Kerr e [ONTO]; o peso 1 (a luz) e [INPUT]; a Fase 6 pre-registrou "
415338                                                                  "tres leituras (sqrt(beta), sin 2theta_M, beta). O rotulo le-se S_MATRIX_REFLECTION_IDENTIFIED_ONTO_AT_WEIGHT_1; os vereditos antigos ficam"),
415339      "gw_echo_kms_law__period_in_imaginary_time": ("[GWECO-05, auditoria 28/09] 2pi/kappa e a largura da faixa KMS em tempo IMAGINARIO (kmsStrip; unruh_is_kms: beta.kappa = 2pi); usa-la como atraso real e [ONTO]. "
415340                                                    "A Fase 6 falsificou o PAR (sqrt(beta) ou sin 2theta, 2pi/kappa): o que cai e essa leitura do atraso, nao a periodicidade KMS do kernel"),
415341      "echo_pe_v2__GW190412_border": "[GWECO-03, auditoria 28/09] na PE V2 o GW190412 ficou na borda do prior com 98,7% do peso IVW; os vereditos da PE V2 (INCONCLUSIVE_SYSTEMATICS) ficam, lidos com esta errata",
415342      "ringdown_dephasing_v2__docstring": "[RD-06, auditoria 28/09] a docstring do pipeline V2 diz '6 series, ~52% do peso'; a autopsia medida diz 5 de 23 (48,1%): vale o numero medido; o pipeline fica intocado",
415343      "neutrino_m2_v2__nufit_contains_juno": ("[VV-N1, auditoria 28/09] a entrada 'NuFIT global pos-JUNO (2025-12)' esta marcada 'independente: True' no frozen; ela CONTEM o JUNO e nao e autonoma -- as "
415344                                              "determinacoes autonomas da kill_rule sao o JUNO (59 d; [DECLARADO: 7,50 +- 0,12 x 1e-5 eV^2, arXiv:2511.14593, numero lido na fonte em 01/10, nao por hash]) e o "
415345                                              "KamLAND+solar. E a tensao de 2,95 sigma depende de qual ajuste global pos-JUNO se usa: NuFIT 6.1 (arXiv:2601.09791, eq. 11) da 2,95 sigma; o ajuste de "
415346                                              "Capozzi et al. (arXiv:2511.21650) da 2,44 sigma -- a escolha vale ~0,5 sigma e fica dita, nao herdada em silencio"),
415347      "neutrino_m2_v2__kill_line": "[RNC-06, auditoria 28/09] 'linha de morte dentro da meta do JUNO' exagera: a kill_rule exige DUAS determinacoes autonomas >= 5 sigma; a segunda nao esta nomeada",
415348      "bancada_fase4_v378__cc_diagonal": ("[errata da v378, nao da auditoria] a frase 'a covariancia sistematica de Moresco+ 2020 nao entrou' (prove_bancada_fase4_v378, verbatim) ganha a Fase 7: "
415349                                          "medida com a covariancia completa (abaixo)"),
415350      "bancada_gw_bank": ("[nota, nao errata] o banco residente de GW (244 BBH, 484 series pre-registradas, 14 delas NaN na janela -- um detector por evento) vive na Bancada Um (/api/gw, "
415351                          "ferramentas MCP gw_*; recarga sem reiniciar); os moldes (lalsimulation) e o ajuste rodam no WSL e entram por arquivo -- o um.py le o resultado por hash, nunca recalcula"),
415352  }
415353  
415354  
415355  def _v380_has_str(obj, s):
415356      """True se a string s ocorre em qualquer chave ou valor (recursivo) de obj -- sem serializar."""
415357      if isinstance(obj, dict):
415358          return any(_v380_has_str(k, s) or _v380_has_str(v, s) for k, v in obj.items())
415359      if isinstance(obj, (list, tuple)):
415360          return any(_v380_has_str(x, s) for x in obj)
415361      return s in str(obj)
415362  
415363  
415364  def prove_bancada_fases_5_6_7_v380(ONE, core):
415365      """v380 -- AS FASES 5, 6 E 7 DA BANCADA UM, O BANCO DE GW E AS ERRATAS AO LADO, LIDOS POR HASH [ADITIVO; nao move o gate; sem kernel novo].
415366      Le do cache do rito (bancada_01out e gw) os pre-registros, os poderes gravados antes de abrir (V3, V4 e V5), os resultados, as emendas, o diagnostico, a
415367      covariancia e o manifesto do banco (18 artefatos); confere beta (alpha.sqrt(e) do core, nunca literal), os hashes que cada RESULTADO declara do seu
415368      pre-registro e do seu poder, a ausencia de palavra proibida em todo veredito (a MESMA guarda do rito), e os fatos que o veredito desta leitura carrega:
415369      (5) SH0ES na Bancada (H0 da escada por SNe+calibradores contra um alvo [DECLARADO]; delta da escada na leitura «sombra»); (6) o par (sqrt(beta) ou
415370      sin 2theta_M, 2pi/kappa) FALSIFIED_AT_DELAY_LAW em 240 BBH e na subamostra CEGA de O4 (173 dos 240), com poder >= 5 sigma e sistematica relativa <= 0,3
415371      gravados ANTES de abrir; a lei MAY INCONCLUSIVE_SYSTEMATICS -- e o controle tau/2 de MAY acima da bandeira pre-registrada sem a bandeira gravada pelo
415372      pipeline (dito); a emenda V4 NAO cega (sin 2theta x MAY falsificado com os controles abaixo da bandeira por pouco -- dito; sqrt(beta) x MAY inconclusivo e
415373      o limite deste estimador); a emenda V5 cega so quanto a lei DEC (24/12/2025, [DECLARADO]): o par (sqrt(beta) ou sin 2theta, DEC) falsificado; o par do
415374      proprio documento (beta, DEC) INCONCLUSIVE_SYSTEMATICS pela regra geral, com poder < 5 sigma -- a clausula V5 (UNDERPOWERED) nao aplicada pelo pipeline,
415375      dito; (7) os cronometros com a covariancia completa (o z do ganho da lei acumulada e o ln B sombra/acumulada sob Moresco+2020 contra a diagonal). Seis
415376      erratas da auditoria + uma da v378 + uma nota ficam registradas no proprio core. Falsificar o PAR nao falsifica a teoria; NOT_FALSIFIED nao e CONFIRMADA;
415377      a RG e o limite classico; o «100 sigma» de dezembro segue retirado (v340)."""
415378      beta = float(core.get("beta") or 0.0)
415379      lidos, hashes = {}, {}
415380      for k, (sub, fn) in _V380_FILES.items():
415381          p = os.path.join(CACHE, sub, fn)
415382          obj, ht, hb = _read_external_json_with_hashes(p)
415383          try:
415384              with open(p, "rb") as fh:
415385                  raw = fh.read()
415386              full = hashlib.sha256(raw).hexdigest()
415387              n_crlf = raw.count(b"\r\n")
415388              ht_lf = hashlib.sha256(raw.decode("utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest()[:16]
415389          except Exception:
415390              full, n_crlf, ht_lf = None, None, None
415391          lidos[k] = obj; hashes[k] = {"file": fn, "dir": sub, "sha16_text": ht, "sha16_bytes": hb, "sha16_text_lf": ht_lf, "crlf": n_crlf, "sha256_bytes": full}
415392      crlf_differs = sorted(k for k, h in hashes.items() if h.get("sha16_text_lf") and h.get("sha16_bytes") and h["sha16_text_lf"] != h["sha16_bytes"])
415393      G = lambda k: (lidos.get(k) or {})
415394      f5p, f5r, f6p, f6po, f6r, f6d, f6a, v4e, v4po, v4r, f7p, f7r, cov, bank, v5e, v5po, v5r = [G(k) for k in ("f5_pre", "f5_res", "f6_pre", "f6_poder", "f6_res", "f6_diag", "f6_amostra", "v4_emenda", "v4_poder", "v4_res", "f7_pre", "f7_res", "cc_cov", "gw_bank", "v5_emenda", "v5_poder", "v5_res")]
415395      # ---- (5) SH0ES
415396      val = f5r.get("validacao") or {}; P5 = ((((f5r.get("familias") or {}).get("P_dr2_sh0es") or {}).get("leituras") or {}).get("sombra") or {}); S5 = f5r.get("resumo") or {}
415397      alvo_H0 = str(((f5p.get("validacao_alvo") or {}).get("H0")) or "")
415398      # ---- (6) ECO V3
415399      R6 = f6r.get("resultados") or {}; T6 = R6.get("todos") or {}; O6 = R6.get("o4") or {}
````
