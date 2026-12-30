<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 436 de 542 · reading edition, part 436 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 409.991 a 410.487 do um.py; bytes [75815864, 75892268) da fonte (o original exato desta faixa: `curl -L -r 75815864-75892267 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V410_H0DN_RECUSA` (l. 410.101), `h0dn_bg1_v410` (l. 410.104), `_v410_hms13_numeros` (l. 410.143), `_v410_hms13_mechanics` (l. 410.161), `_V410_HMS13_RECUSA` (l. 410.254), `h0dn_fontes_hms13_v410` (l. 410.257), `_v410_aescala_bell` (l. 410.297), `_v410_aescala_ciclo` (l. 410.310), `_v410_aescala_mechanics` (l. 410.357)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0435.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0437.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0436.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
409991      freeze_ = _j410.loads(raw_["FREEZE_R2.json"].decode("utf-8")); bg1_ = _j410.loads(raw_["BG1.json"].decode("utf-8")); entrega_ = _j410.loads(raw_["ENTREGA_H0DN_BG1.json"].decode("utf-8"))
409992      plano_ = _j410.loads(raw_["analysis_plan.json"].decode("utf-8"))
409993      npz_ = _np410.load(_io.BytesIO(raw_["estimator_frozen.npz"]), allow_pickle=False)
409994      # ---- c1 os pinos do FREEZE_R2: os embutidos (sha256 dos bytes decodificados) e os so' em disco (se presentes); o FREEZE_R2 e a ENTREGA pinados pelo contrato
409995      fz_ = {_os410.path.basename(f_["path"]) if not f_["path"].replace("\\", "/").endswith(("network/network.npz", "network/MANIFEST.json", "background/BG1.json", "background/build_bg1.py")) else "/".join(f_["path"].replace("\\", "/").split("/")[-2:]): f_ for f_ in freeze_["files"]}
409996      pinos_ = {}
409997      for nome_, pino_ in c_["insumos"].items():
409998          rel_ = pino_["rel"]; sha_emb_ = _h410.sha256(raw_[nome_]).hexdigest()
409999          if rel_ in fz_:
410000              pinos_[rel_] = {"embutido": True, "sha256_ok": sha_emb_ == fz_[rel_]["sha256"] == pino_["sha256"], "bytes_ok": len(raw_[nome_]) == fz_[rel_]["bytes"] == pino_["bytes"]}
410001          else:
410002              pinos_[rel_] = {"embutido": True, "sha256_ok": sha_emb_ == pino_["sha256"], "bytes_ok": len(raw_[nome_]) == pino_["bytes"], "fora_do_freeze": True}
410003      for rel_ in c_["pinos_freeze_r2_so_no_disco"]:
410004          f_ = fz_.get(rel_); p_ = f_["path"] if f_ else None
410005          if f_ and p_ and _os410.path.exists(p_):
410006              b_ = open(p_, "rb").read()
410007              pinos_[rel_] = {"embutido": False, "no_disco": True, "sha256_ok": _h410.sha256(b_).hexdigest() == f_["sha256"], "bytes_ok": len(b_) == f_["bytes"]}
410008          else:
410009              pinos_[rel_] = {"embutido": False, "no_disco": False, "sha256_ok": bool(f_), "bytes_ok": bool(f_)}
410010      c1_ok_ = len(freeze_["files"]) == c_["n_pinos_freeze"] and len(pinos_) == c_["n_pinos_freeze"] + 2 and all(v_["sha256_ok"] and v_["bytes_ok"] for v_ in pinos_.values()) and len(raw_) == len(c_["insumos"])
410011      # ---- c2 K e log10 K recomputados de beta (runtime); z* e K conferidos contra a Fase 9 V1 transcrita no proprio um.py (hubble_ratio_v387, lida por hash)
410012      lei_ = bg1_["law"]; Om_ = float(lei_["frozen_Omega_m"]); Or_ = float(lei_["frozen_Omega_r"]); zs_ = float(lei_["z_star"])
410013      E_ = _m410.sqrt(1.0 + Om_ * ((1.0 + zs_) ** 3 - 1.0) + Or_ * ((1.0 + zs_) ** 4 - 1.0))
410014      K_ = E_ ** (2.0 * beta_ / 3.0); logK_ = _m410.log10(K_)
410015      v387_ = core_.get("hubble_ratio_v387") or {}; tr_ = v387_.get("transcribed") or {}
410016      zs_um_ = tr_.get("z_star"); K_um_ = tr_.get("K_no_fundo_nu")
410017      c2_ok_ = (abs(K_ - float(bg1_["K"])) < tol_["K"] and abs(logK_ - float(bg1_["logK"])) < tol_["K"] and abs(logK_ - float(npz_["logK"])) < tol_["K"]
410018                and isinstance(zs_um_, (int, float)) and float(zs_um_) == zs_ and isinstance(K_um_, (int, float)) and abs(K_ - float(K_um_)) < tol_["K"] and v387_.get("all_verified") is True
410019                and lei_["form"] == c_["lei"]["form"] and 0.0 < beta_ < 1.0)
410020      # ---- c3 sd_null e sd_tgl reproduzidos de weights, C_joint, gradient_h/k (a independencia condicional local/fundo: o bloco cruzado do C_joint e' zero)
410021      W_ = _np410.asarray(npz_["weights"], float); Cj_ = _np410.asarray(npz_["C_joint"], float); gh_ = _np410.asarray(npz_["gradient_h"], float); gk_ = _np410.asarray(npz_["gradient_k"], float)
410022      n_ = W_.shape[1]; Cl_ = Cj_[:n_, :n_]; Cb_ = Cj_[n_:, n_:]; cruz_ = float(_np410.max(_np410.abs(Cj_[:n_, n_:]))) if Cj_.shape[0] > n_ else None
410023      modelos_ = [str(x_) for x_ in npz_["model_names"]]
410024      sd_ = []
410025      for m_ in range(W_.shape[0]):
410026          w_ = W_[m_]; vh_ = float(w_ @ Cl_ @ w_); vb_ = float(gh_ @ Cb_ @ gh_); vbk_ = float((gh_ + gk_) @ Cb_ @ (gh_ + gk_))
410027          sdn_ = _m410.sqrt(vh_ + vb_); sdt_ = _m410.sqrt(vh_ + vbk_)
410028          sd_.append({"modelo": modelos_[m_], "sd_null": sdn_, "sd_null_npz": float(npz_["sd_null"][m_]), "sd_tgl": sdt_, "sd_tgl_npz": float(npz_["sd_tgl"][m_]), "var_h_local": vh_, "var_bg_h": vb_, "var_bg_h_mais_k": vbk_})
410029      c3_ok_ = (modelos_ == list(c_["modelos"]) and len(sd_) == 2 and cruz_ is not None and cruz_ == 0.0 and Cj_.shape == (n_ + len(gh_), n_ + len(gh_))
410030                and all(abs(x_["sd_null"] - x_["sd_null_npz"]) <= tol_["sd_rel"] * x_["sd_null_npz"] and abs(x_["sd_tgl"] - x_["sd_tgl_npz"]) <= tol_["sd_rel"] * x_["sd_tgl_npz"] for x_ in sd_))
410031      # ---- c4 D esperado = log10 K / sd_null, contra a ENTREGA; c5 o poder analitico, a cauda nula e o poder MC da ENTREGA dentro do IC95 dela
410032      ent_mod_ = {m_["name"]: m_ for m_ in entrega_["models"]}
410033      D_ = []; c4_ok_ = len(ent_mod_) == 2; c5_ok_ = abs(Phi_(-c_["ramos"]["limiar"]) - float(freeze_["null_alpha"])) < tol_["poder"]
410034      for x_ in sd_:
410035          em_ = ent_mod_.get(x_["modelo"]) or {}
410036          d_ = logK_ / x_["sd_null"]; pw_ = Phi_(d_ - c_["ramos"]["limiar"])
410037          mc_ = em_.get("power_MC_frozen_threshold") or {}; ic_ = mc_.get("ci95") or [None, None]
410038          D_.append({"modelo": x_["modelo"], "D": d_, "D_entrega": em_.get("D_expected"), "poder_analitico": pw_, "poder_analitico_entrega": em_.get("power_analytic_gaussian"), "poder_mc_entrega": mc_.get("estimate"), "ic95_mc_entrega": ic_})
410039          c4_ok_ = c4_ok_ and isinstance(em_.get("D_expected"), float) and abs(d_ - em_["D_expected"]) < tol_["D"]
410040          c5_ok_ = c5_ok_ and isinstance(em_.get("power_analytic_gaussian"), float) and abs(pw_ - em_["power_analytic_gaussian"]) < tol_["poder"] and isinstance(mc_.get("estimate"), float) and isinstance(ic_[0], float) and isinstance(ic_[1], float) and ic_[0] <= mc_["estimate"] <= ic_[1] and abs(mc_["estimate"] - pw_) <= (ic_[1] - ic_[0])
410041      D_por_ = {x_["modelo"]: x_["D"] for x_ in D_}
410042      # ---- c6 a funcao de veredito CONGELADA: os vetores deterministicos do contrato (os 6 ramos), o sha256 do texto-fonte, as cabecas
410043      fonte_ = _insp.getsource(veredito_h0dn); fonte_sha_ = _h410.sha256(fonte_.encode("utf-8")).hexdigest()
410044      ramos_ = c_["ramos"]; vet_ = []; ramos_vistos_ = set()
410045      for v_ in c_["vetores_c6"]:
410046          Dv_ = D_por_[v_["D_de"]] if isinstance(v_.get("D_de"), str) else float(v_["D"])
410047          zn_ = D_por_[v_["z_null_de"]] * float(v_.get("z_null_fator", 1.0)) + float(v_.get("z_null_mais", 0.0)) if isinstance(v_.get("z_null_de"), str) else float(v_["z_null"])
410048          zt_ = D_por_[v_["z_tgl_de"]] * float(v_.get("z_tgl_fator", 1.0)) + float(v_.get("z_tgl_mais", 0.0)) if isinstance(v_.get("z_tgl_de"), str) else float(v_["z_tgl"])
410049          cab_, outc_, ramo_ = veredito_h0dn(zn_, zt_, Dv_, bool(v_["fechada"]), bool(v_["suporte"]), ramos_)
410050          ok_v_ = (ramo_ == int(v_["ramo"]) and outc_ == v_["outcome"] and cab_.endswith("__GATE_UNMOVED") and "NOT_FALSIFIED" not in cab_ and not any(tk_ in cab_ for tk_ in toks_)
410051                   and (("PRO" + "VED_IS_VALIDITY_NOT_CREDITATION") in cab_ if ramo_ == 4 else True))
410052          ramos_vistos_.add(ramo_); vet_.append({"nome": v_["nome"], "z_null": zn_, "z_tgl": zt_, "D": Dv_, "fechada": bool(v_["fechada"]), "suporte": bool(v_["suporte"]), "cabeca": cab_, "outcome": outc_, "ramo": ramo_, "ramo_esperado": int(v_["ramo"]), "ok": bool(ok_v_)})
410053      c6_ok_ = bool(vet_) and all(x_["ok"] for x_ in vet_) and ramos_vistos_ == {1, 2, 3, 4, 5, 6} and len(fonte_sha_) == 64 and ramos_["compat_95"] == c_["ramos"]["compat_95"]
410054      # ---- c7 nenhum vetor observado (MEDIDO): a bandeira do contrato, nenhuma chave de dado observado no npz, e os caminhos TOCADOS durante esta mecanica (open/exists/listdir/scandir/stat instrumentados) nao caem sob a pasta vedada
410055      #      (a entrega do Kimi, work\h0dn_bg1_v410_09nov\kimi\) nem levam nome vedado (y_obs, ...); a v410 pre-registra e NAO abre
410056      chaves_npz_ = list(npz_.files)
410057      _nrm = lambda p_: _os410.path.normcase(_os410.path.normpath(str(p_)))
410058      vedada_ = _nrm(c_["pasta_vedada"]); toc_ = sorted({_nrm(p_) for p_ in (tocados_ or [])})
410059      sob_vedada_ = [p_ for p_ in toc_ if p_.startswith(vedada_ + _os410.sep) or p_ == vedada_]
410060      vedados_ = ["".join(p_) for p_ in c_["nomes_vedados_partes"]]   # (montados aqui: o contrato os traz em partes)
410061      nomes_vedados_ = [p_ for p_ in toc_ if any(n_.lower() in _os410.path.basename(p_).lower() for n_ in vedados_)]
410062      c7_ok_ = (c_["observed_vector_read"] is False and not c_["observed_paths"] and not any(k_ in chaves_npz_ for k_ in c_["chaves_observadas_proibidas"]) and plano_.get("not_a_nature_verdict") is True
410063                and tocados_ is not None and not sob_vedada_ and not nomes_vedados_)
410064      # ---- c8 a guarda do texto: tokens proibidos ausentes do texto e das cabecas; a aritmetica do agregado publico fora do texto; as frases que dao o teste por feito ausentes
410065      txt_json_ = _j410.dumps(t_, ensure_ascii=False)
410066      frases_ = list(_v410_guarda_frases(txt_json_))
410067      c8_ok_ = (not any(tk_ in txt_json_ for tk_ in toks_) and not any(a_ in txt_json_ for a_ in agreg_) and not [f_ for f_ in frases_ if f_[0].startswith(("F53", "F54", "F55"))]
410068                and not any(tk_ in c_["veredito_ok"] for tk_ in toks_) and all(_v410_h0dn_cabeca(c_["ramos"]["vereditos"]["leitura_partes"]).find(tk_) < 0 for tk_ in toks_) and len(toks_) == 3)
410069      # ---- c9 o gate congelado; c10 a rota Kimi espectro x fotometria como NOT_TESTABLE (nao e' o teste); c11 a regra conjunta congelada na funcao; c12 P18 e a guarda das frases sobre o texto inteiro
410070      gate_ = ((core_.get("qg_closure") or {}).get("gate") or {}).get("verdict")
410071      c9_ok_ = isinstance(gate_, str) and gate_ == c_["baseline"]["gate_verdict"]
410072      rk_ = c_["rota_kimi"]
410073      c10_ok_ = rk_.get("estado") == "NOT_TESTABLE" and rk_.get("eta") == 1 and isinstance(rk_.get("mapa_seq"), int) and ("não é o teste" in txt_json_ or "nao e' o teste" in txt_json_)
410074      D0_ = D_por_[c_["modelos"][0]]
410075      r11a_ = veredito_h0dn(6.0, 2.5, D0_, True, True, ramos_)[2]; r11b_ = veredito_h0dn(6.0, 1.9, D0_, True, True, ramos_)[2]; r11c_ = veredito_h0dn(4.9, 0.0, D0_, True, True, ramos_)[2]; r11d_ = veredito_h0dn(6.0, -1.9, D0_, True, True, ramos_)[2]
410076      c11_ok_ = (r11a_, r11b_, r11c_, r11d_) == (5, 4, 6, 4) and c_["ramos"]["compat_95"] == 1.959963984540054 and c_["ramos"]["limiar"] == 5.0 and D0_ >= 5.0
410077      p18_ = list(_v392_guarda_texto(txt_json_))
410078      c12_ok_ = not p18_ and not frases_
410079      checks_ = [
410080          {"id": "c1", "descricao": "os %d pinos do FREEZE_R2 batem: os embutidos (base64 -> sha256 e bytes == o pino do contrato == o do FREEZE_R2) e os so' em disco, se presentes; o FREEZE_R2 e a ENTREGA pinados pelo contrato" % c_["n_pinos_freeze"], "ok": bool(c1_ok_)},
410081          {"id": "c2", "descricao": "K = E(z*)^(2 beta/3) e log10 K recomputados de beta (alfa CODATA 2018 x sqrt(e), runtime) com Omega_m/Omega_r e z* da lei congelada do BG1, |Delta| < %s contra o BG1 e o npz; z* e K iguais aos que a Fase 9 V1 transcreveu por hash no proprio um.py (hubble_ratio_v387)" % tol_["K"], "ok": bool(c2_ok_)},
410082          {"id": "c3", "descricao": "sd_null e sd_tgl dos dois modelos reproduzidos de weights, C_joint, gradient_h e gradient_k do npz (bloco cruzado local/fundo zero: independencia condicional ASSUMIDA, nao medida), |Delta| rel < %s" % tol_["sd_rel"], "ok": bool(c3_ok_)},
410083          {"id": "c4", "descricao": "D esperado = log10 K / sd_null dos dois modelos, |Delta| < %s contra a ENTREGA" % tol_["D"], "ok": bool(c4_ok_)},
410084          {"id": "c5", "descricao": "o poder analitico Phi(D - 5) e a cauda nula Phi(-5) (|Delta| < %s contra a ENTREGA e o FREEZE_R2), e o poder MC da ENTREGA dentro do IC95 dela (conferencia, nao recalculo)" % tol_["poder"], "ok": bool(c5_ok_)},
410085          {"id": "c6", "descricao": "a FUNCAO DE VEREDITO CONGELADA veredito_h0dn (E30 + D76) em %d vetores DETERMINISTICOS sem semente cobre os 6 ramos com os outcomes esperados; nenhuma cabeca traz a palavra do livro de cobrancas; a do ramo da leitura traz a validade na mesma string; sha256 do texto-fonte no registro" % len(c_["vetores_c6"]), "ok": bool(c6_ok_)},
410086          {"id": "c7", "descricao": "observed_vector_read = False, MEDIDO: nenhum vetor observado embutido (o npz nao tem chave de dado observado); os %d caminhos tocados durante esta mecanica (open/exists/listdir/scandir/stat instrumentados) nao caem sob a pasta vedada (a entrega do Kimi) nem levam nome vedado (%d nomes, montados do contrato); o plano diz not_a_nature_verdict" % (len(toc_), len(vedados_)), "ok": bool(c7_ok_)},
410087          {"id": "c8", "descricao": "a guarda: os tokens proibidos do H0DN ausentes do texto, do veredito e das cabecas; a aritmetica do agregado publico fora do texto; nenhuma frase que de o teste por feito (F53/F54/F55 limpas)", "ok": bool(c8_ok_)},
410088          {"id": "c9", "descricao": "o veredito do gate deste rito e' IDENTICO ao da v409 selada (congelado no contrato): o gate nao se move", "ok": bool(c9_ok_)},
410089          {"id": "c10", "descricao": "a rota Kimi “coerencia espectro x fotometria” consta como NOT_TESTABLE (eta = 1; Mapa seq %s): nao e' o teste" % rk_.get("mapa_seq"), "ok": bool(c10_ok_)},
410090          {"id": "c11", "descricao": "a regra conjunta (z_null >= 5 e |z_tgl| <= 1,959963984540054), exploratoria no Kimi, esta' CONGELADA na funcao de veredito: (6, 2,5) -> tensao; (6, 1,9) e (6, -1,9) -> a leitura; (4,9, 0) -> nao discriminado", "ok": bool(c11_ok_)},
410091          {"id": "c12", "descricao": "o texto do registro passa a guarda P18 (v392) e a guarda das frases (v405 -> v410)", "ok": bool(c12_ok_)},
410092      ]
410093      values_ = {"beta": beta_, "K": K_, "log10K": logK_, "E_zstar": E_, "z_star": zs_, "Omega_m": Om_, "Omega_r": Or_, "z_star_fase9_v1_no_um_py": zs_um_, "K_fase9_v1_no_um_py": K_um_, "H0_bg": float(bg1_["H0"]), "sigma_H0_bg": float(bg1_["sigma_H0"]),
410094                 "modelos": sd_, "D_esperado": D_, "cauda_nula_analitica": Phi_(-c_["ramos"]["limiar"]), "cauda_nula_freeze": float(freeze_["null_alpha"]), "pinos": pinos_, "n_pinos": len(pinos_), "n_pinos_freeze": c_["n_pinos_freeze"], "n_embutidos": len(c_["insumos"]), "chaves_npz": chaves_npz_, "bloco_cruzado_max": cruz_,
410095                 "veredito_h0dn_source_sha256": fonte_sha_, "vetores_c6": vet_, "ramos_vistos": sorted(ramos_vistos_), "regra_conjunta": {"6_e_2_5": r11a_, "6_e_1_9": r11b_, "4_9_e_0": r11c_, "6_e_menos_1_9": r11d_},
410096                 "observed_vector_read": False, "gate_verdict": gate_, "p18_violacoes": p18_[:5], "frases_violacoes": frases_[:5], "plano_status": plano_.get("status"), "entrega_status": entrega_.get("status"),
410097                 "caminhos_tocados": toc_, "n_caminhos_tocados": len(toc_), "sob_pasta_vedada": sob_vedada_, "com_nome_vedado": nomes_vedados_, "pasta_vedada": c_["pasta_vedada"]}
410098      return {"passed": all(x_["ok"] for x_ in checks_), "n_checks": len(checks_), "checks": checks_, "values": values_}
410099  
410100  
410101  _V410_H0DN_RECUSA = "TGL_H0DN_BG1_V410__REFUSED_%s__GATE_UNMOVED"
410102  
410103  
410104  def h0dn_bg1_v410(core):
410105      """v410 -- H0DN x BG1 (D72; a fala do operador de 09/11: «quanto ao teste da v410 concordo com tudo que vc falou, pode dar a ordem ao kimi k3pro»): o teste PRE-REGISTRADO da razao de Hubble local/fundo, lido no PONTO REAL do main,
410106      LOGO DEPOIS de iald2_v410. Pré-registrado; nenhum dado observado lido: os insumos embutidos e pinados por sha256, K recomputado de beta em runtime, sd/D/poder reproduzidos, a funcao de veredito congelada (E30 + D76) testada em
410107      vetores deterministicos, a guarda. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. O poder e' prospectivo e sintetico; a abertura e' de versao futura, com a covariancia fisica fechada (G3/G4)."""
410108      c_ = _V410_H0DN_CONTRACT; t_ = _V410_H0DN_TEXT; i_ = _V410_H0DN_INSUMOS
410109      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
410110      out_ = {"all_verified": False, "runtime_executed": False, "does_not_gate_core": True, "observed_vector_read": False, "estatuto": t_["estatuto"], "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"],
410111              "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "lei": dict(c_["lei"]), "modelos": list(c_["modelos"]), "ramos_da_funcao_de_veredito": {k_: v_ for k_, v_ in c_["ramos"]["vereditos"].items() if k_ != "leitura_partes"},
410112              "outcomes_do_livro_de_cobrancas": list(c_["ramos"]["outcomes"]), "n_checks_esperadas": c_["n_checks"], "insumos_pinados": {k_: {"sha256": v_["sha256"], "bytes": v_["bytes"], "rel": v_["rel"]} for k_, v_ in c_["insumos"].items()},
410113              "pinos_so_no_disco": list(c_["pinos_freeze_r2_so_no_disco"]), "ordem_kimi": dict(c_["ordem_kimi"]), "leitura_dossie": dict(c_["leitura_dossie"]), "rota_kimi": dict(c_["rota_kimi"]), "o_que_falta": list(t_["o_que_falta"]), "ressalvas": list(t_["ressalvas"])}
410114      out_.update(t_["extras"])
410115      if not beta_ok_:
410116          out_["verdict"] = _V410_H0DN_RECUSA % "BETA_IS_NOT_ALPHA_SQRT_E"
410117      else:
410118          try:
410119              tocados_, restaura_ = _v410_h0dn_vigia_arquivos()   # (AVISO 09/11) todo caminho tocado pela mecanica e' registrado; a c7 recusa se tocar a entrega do Kimi ou um nome de dado observado
410120              try:
410121                  mec_ = _v410_h0dn_mechanics(beta_rt_, core, c_, t_, i_, tocados_)
410122              finally:
410123                  restaura_()
410124              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], all_verified=bool(mec_["passed"] and mec_["n_checks"] == c_["n_checks"]))
410125              out_["veredito_h0dn_source_sha256"] = mec_["values"]["veredito_h0dn_source_sha256"]
410126              out_["verdict"] = (c_["veredito_ok"] if out_["all_verified"] else _V410_H0DN_RECUSA % "MECHANICS_CHECK_FAILED")
410127          except Exception as e_:   # noqa: BLE001
410128              out_.update(runtime_executed=True, error=repr(e_)[:300])
410129              out_["verdict"] = _V410_H0DN_RECUSA % "RUNTIME_ERROR"
410130      core["h0dn_bg1_v410"] = out_
410131      return out_
410132  
410133  
410134  # -*- coding: utf-8 -*-
410135  # [AUTORAL v410, 09/11/2026, claude-construtor-v410, a servico da gerencia c1] o TERCEIRO registro com FUNCAO da v410 (D80 do DESENHO_v410): o recibo documental HMS/13 do Kimi, ADITIVO e POSTERIOR ao FREEZE_R2.
410136  # ---- v410 (D80): H0DN FONTES HMS/13 -- A COBERTURA DOCUMENTAL DAS 18 FONTES PRIMARIAS DOS 13 CALIBRADORES: cobertura documental de fontes, não covariância física fechada; nada aberto. A ordem do operador (09/11/2026), ratificada por sha256
410137  # (a frase final da fala; a cunhagem que a antecede nao entra por este registro: e' a pedra da D82, parte 2), incorporou a ORDEM do Kimi K3 Pro ao um.py como registro novo, aditivo e posterior ao FREEZE_R2 (os 9 pinos do congelamento e os 11 do registro h0dn_bg1_v410 nao mudam). O BUILD leu os quatro artefatos
410138  # documentais (mapa, manifesto, validacao, levantamento) por bytes e sha256 e os embutiu; em RITO nenhum arquivo da pasta do Kimi e' aberto: este registro confere so' o conteudo embutido (os pinos, os 13 IDs, as 18 fontes, os dez campos obrigatorios, a guarda numerica,
410139  # o gate, a posterioridade ao FREEZE_R2, a ratificacao por sha256, a funcao de veredito do H0DN intocada). H0DN x BG1: pré-registrado; nenhum dado observado lido. Fonte autoral deste bloco: runtime_hms13_v410.py (cadeia_de_selo/v410); o contrato (_V410_HMS13_CONTRACT),
410140  # o texto (_V410_HMS13_TEXT) e os insumos (_V410_HMS13_INSUMOS) sao DERIVADOS dos arquivos pinados, nunca digitados.
410141  
410142  
410143  def _v410_hms13_numeros(obj_, permitidos_, proibidos_len_, caminho_=""):
410144      """v410 (D80 §5) -- percorre um JSON embutido: devolve (permitidos, proibidos, listas_numericas). Todo numero (fora bool) e' permitido so' se a chave traz um dos radicais permitidos (bytes, contagem, linha, caracteres de texto, componente de erro);
410145      toda lista numerica e' proibida, e as de comprimento 255 ou 64 (o vetor observado; os valores publicados) sao marcadas a parte."""
410146      perm_, proib_, arrays_ = [], [], []
410147      if isinstance(obj_, dict):
410148          for k_, v_ in obj_.items():
410149              p_, q_, a_ = _v410_hms13_numeros(v_, permitidos_, proibidos_len_, caminho_ + "/" + str(k_)); perm_ += p_; proib_ += q_; arrays_ += a_
410150      elif isinstance(obj_, list):
410151          if obj_ and all(isinstance(x_, (int, float)) and not isinstance(x_, bool) for x_ in obj_):
410152              arrays_.append((caminho_, len(obj_), len(obj_) in proibidos_len_))
410153          for i_, v_ in enumerate(obj_):
410154              p_, q_, a_ = _v410_hms13_numeros(v_, permitidos_, proibidos_len_, caminho_ + "[%d]" % i_); perm_ += p_; proib_ += q_; arrays_ += a_
410155      elif isinstance(obj_, (int, float)) and not isinstance(obj_, bool):
410156          chave_ = caminho_.rsplit("/", 1)[-1].lower()
410157          (perm_ if any(r_ in chave_ for r_ in permitidos_) else proib_).append((caminho_, obj_))
410158      return perm_, proib_, arrays_
410159  
410160  
410161  def _v410_hms13_mechanics(core_, c_, t_, insumos_, tocados_=None):
410162      """v410 -- as 12 checagens do registro documental HMS/13 (D80), so' sobre o conteudo EMBUTIDO (nada e' lido da pasta do Kimi em rito):
410163      c1 os quatro artefatos embutidos batem por sha256 e bytes com os pinos do contrato (que o build conferiu contra o HANDOFF e a ORDEM); os seis pinos do build (os quatro + ORDEM + HANDOFF) sao sha256 de 64 hex;
410164      c2 os 13 IDs exatos: os mesmos no mapa, na validacao (object_checks e coverage_checks, todos verdadeiros) e no manifesto (coverage); c3 as 18 fontes: source_count == len(sources) == 18 == archive_checks (todos verdadeiros); as fontes de cada objeto no mapa == a cobertura do manifesto e todas estao no manifesto;
410165      c4 os dez campos obrigatorios da ORDEM exatamente, e as bandeiras de fechamento falsas nos tres artefatos (mapa.admission, validacao, manifesto); c5 os estatutos: REAL_DOCUMENTAL__PHYSICS_OPEN no contrato; SOURCES_VALIDATED__COVARIANCE_PHYSICS_OPEN na validacao; os status do mapa e do manifesto == os pinados; o levantamento traz o seu estado;
410166      c6 a guarda numerica (D80 §5): nos tres JSON nenhum numero fora das chaves permitidas e nenhuma lista numerica; no levantamento nenhuma linha com um vetor de numeros; c7 nenhum dado observado: as bandeiras observed_* falsas no mapa e na validacao; nenhum caminho sob a pasta vedada tocado durante esta mecanica (instrumentado); le_em_rito False;
410167      c8 a guarda do texto: P18 e a guarda das frases limpas; os tokens proibidos do H0DN ausentes; a frase obrigatoria do HMS/13 e a do H0DN presentes; os nomes vedados de dado observado ausentes do texto e do contrato; c9 o gate identico ao da v409 selada;
410168      c10 ADITIVO e POSTERIOR ao FREEZE_R2: o registro h0dn_bg1_v410 deste rito selou com o veredito pre-registrado, com os 11 pinos e os 9 do congelamento, e nenhum artefato daqui repete um arquivo do congelamento; c11 a ratificacao do operador: o sha256 do trecho citado == o pinado, o trecho esta' no texto entre « », e o sha256 do arquivo inteiro == o do DESENHO (D80);
410169      c12 a funcao de veredito do H0DN intocada: o sha256 do texto-fonte de veredito_h0dn neste rito == o que o registro h0dn_bg1_v410 gravou; o HANDOFF em estado HANDOFF_READY__ADDITIVE_DOCUMENTARY_ONLY e a ORDEM com os limites como contrato."""
410170      import hashlib as _h410, inspect as _insp, json as _j410, os as _os410, re as _re410
410171      toks_ = ["".join(p_) for p_ in c_["tokens_proibidos_partes"]]; vedados_ = ["".join(p_) for p_ in c_["nomes_vedados_partes"]]
410172      raw_ = _v410_h0dn_decode(c_, insumos_)   # (o mesmo decodificador do H0DN: base64 -> sha256 e bytes == pino, fail-closed)
410173      mapa_ = _j410.loads(raw_["MAPA_FONTES_E_COVARIANCIA_13.json"].decode("utf-8")); manif_ = _j410.loads(raw_["MANIFEST_FONTES_PRIMARIAS.json"].decode("utf-8")); valid_ = _j410.loads(raw_["VALIDACAO_FONTES_13.json"].decode("utf-8")); lev_ = raw_["LEVANTAMENTO_FONTES_PRIMARIAS_13.md"].decode("utf-8")
410174      # ---- c1 os pinos
410175      pb_ = c_["pinos_build"]
410176      c1_ok_ = (len(raw_) == len(c_["insumos"]) == 4 and all(_h410.sha256(raw_[k_]).hexdigest() == c_["insumos"][k_]["sha256"] == pb_[k_]["sha256"] and len(raw_[k_]) == c_["insumos"][k_]["bytes"] == pb_[k_]["bytes"] for k_ in c_["insumos"])
410177                and len(pb_) == 6 and all(isinstance(v_["sha256"], str) and len(v_["sha256"]) == 64 and int(v_["bytes"]) > 0 for v_ in pb_.values()) and c_["handoff"]["sha256"] == pb_["HANDOFF_CLAUDE_UMPY_HMS_13.json"]["sha256"] and c_["ordem"]["sha256"] == pb_["ORDEM_CLAUDE_UMPY_HMS_13.md"]["sha256"] and c_["ordem"]["sha256"][:16] == c_["ordem"]["sha16_do_desenho"]
410178                and valid_["hashes"]["MAPA_FONTES_E_COVARIANCIA_13.json"] == c_["insumos"]["MAPA_FONTES_E_COVARIANCIA_13.json"]["sha256"] and valid_["hashes"]["fontes_primarias/MANIFEST_FONTES_PRIMARIAS.json"] == c_["insumos"]["MANIFEST_FONTES_PRIMARIAS.json"]["sha256"] and valid_["hashes"]["LEVANTAMENTO_FONTES_PRIMARIAS_13.md"] == c_["insumos"]["LEVANTAMENTO_FONTES_PRIMARIAS_13.md"]["sha256"])
410179      # ---- c2 os 13 IDs; c3 as 18 fontes
410180      ids_ = [o_.get("CID") for o_ in mapa_.get("objects") or []]
410181      c2_ok_ = (len(ids_) == 13 == len(set(ids_)) == c_["campos"]["calibradores"] and sorted(ids_) == sorted(c_["ids_calibradores"]) and set(valid_.get("object_checks") or {}) == set(ids_) and all(valid_["object_checks"].values())
410182                and set(valid_.get("coverage_checks") or {}) == set(ids_) and all(valid_["coverage_checks"].values()) and set(manif_.get("coverage") or {}) == set(ids_) and valid_["checks"].get("exact_13_ids") is True)
410183      fontes_ = [s_.get("key") for s_ in manif_.get("sources") or []]
410184      cob_ok_ = all(set(o_.get("primary_sources") or []) <= set(manif_["coverage"].get(o_.get("CID")) or []) <= set(fontes_) for o_ in mapa_["objects"])   # (mapa ⊆ cobertura do manifesto ⊆ fontes)
410185      cob_extra_ = {o_.get("CID"): sorted(set(manif_["coverage"].get(o_.get("CID")) or []) - set(o_.get("primary_sources") or [])) for o_ in mapa_["objects"] if set(manif_["coverage"].get(o_.get("CID")) or []) - set(o_.get("primary_sources") or [])}   # (a assimetria MEDIDA no build e' a mesma deste rito)
410186      statuses_ = sorted({str(s_.get("archive_status")) for s_ in manif_.get("sources") or []})
410187      c3_ok_ = (manif_.get("source_count") == len(fontes_) == 18 == len(set(fontes_)) == c_["campos"]["fontes_primarias"] and sorted(fontes_) == sorted(c_["fontes_primarias"]) and set(valid_.get("archive_checks") or {}) == set(fontes_) and all(valid_["archive_checks"].values()) and cob_ok_
410188                and cob_extra_ == {k_: list(v_) for k_, v_ in c_["cobertura_extra_no_manifesto"].items()} and statuses_ == list(c_["archive_statuses"]) and valid_["checks"].get("all_object_source_lists_match_manifest") is True
410189                and all(isinstance(s_.get("sha256"), str) and len(s_["sha256"]) == 64 and isinstance(s_.get("text_sha256"), str) and len(s_["text_sha256"]) == 64 and s_.get("archive_status") in statuses_ for s_ in manif_["sources"]) and valid_["checks"].get("source_count_18") is True)
410190      # ---- c4 os dez campos e as bandeiras falsas nos tres; c5 os estatutos
410191      camp_ = c_["campos"]; adm_ = mapa_.get("admission") or {}
410192      c4_ok_ = (camp_ == {"estatuto": "REAL_DOCUMENTAL__PHYSICS_OPEN", "fontes_primarias": 18, "calibradores": 13, "partial_components_only": True, "full_13x13_covariance_available": False, "within_SN_full_decomposition_available": False, "physical_covariance_closed": False, "independent_physical_review_complete": False, "full_HMS_admitted": False, "opening_allowed": False}
410193                and adm_.get("opening_allowed") is False and adm_.get("physical_covariance_closed") is False and adm_.get("full_13x13_covariance_available") is False and adm_.get("within_SN_full_decomposition_available") is False and adm_.get("independent_physical_review_complete") is False and adm_.get("partial_factor_map_available") is True and adm_.get("primary_source_archive_complete") is True
410194                and mapa_.get("opening_allowed") is False and mapa_.get("full_HMS_admitted") is False and valid_.get("opening_allowed") is False and valid_.get("full_HMS_admitted") is False and valid_.get("physical_covariance_closed") is False and valid_.get("full_13x13_covariance_available") is False and valid_.get("source_archive_complete") is True and valid_.get("all_13_have_primary_sources") is True
410195                and manif_.get("opening_allowed") is False and manif_.get("physical_covariance_closed") is False and valid_["checks"].get("physical_closure_flags_false") is True and valid_["checks"].get("all_full_covariances_remain_open") is True)
410196      se_ = c_["status_esperados"]
410197      c5_ok_ = (camp_["estatuto"] == "REAL_DOCUMENTAL__PHYSICS_OPEN" and valid_.get("status") == se_["validacao"] == "SOURCES_VALIDATED__COVARIANCE_PHYSICS_OPEN" and mapa_.get("status") == se_["mapa"] and manif_.get("status") == se_["manifest"] and se_["levantamento"] in lev_ and lev_.lstrip().startswith("# Levantamento")
410198                and all(o_.get("covariance_status") == c_["estados_cobertura"].get(o_.get("CID")) and "OPEN_NO_TRANSPLANT" in str(o_.get("covariance_status")) for o_ in mapa_["objects"]) and list(mapa_.get("prohibitions") or []) == list(c_["proibicoes_do_mapa"]))
410199      # ---- c6 a guarda numerica
410200      perm_n_ = 0; proib_ = []; arrays_ = []
410201      for nm_, ob_ in (("MAPA", mapa_), ("MANIFEST", manif_), ("VALIDACAO", valid_)):
410202          p_, q_, a_ = _v410_hms13_numeros(ob_, tuple(c_["numeros_permitidos"]), tuple(c_["comprimentos_proibidos"])); perm_n_ += len(p_); proib_ += [(nm_,) + x_ for x_ in q_]; arrays_ += [(nm_,) + x_ for x_ in a_]
410203      vet_md_ = [l_[:80] for l_ in lev_.splitlines() if len(_re410.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", l_)) >= 20]
410204      c6_ok_ = perm_n_ == int(c_["guarda_numerica_no_build"]["permitidos"]) and not proib_ and not arrays_ and not vet_md_ and c_["guarda_numerica_no_build"]["ok"] is True
410205      # ---- c7 nenhum dado observado; nada da pasta vedada tocado em rito
410206      _nrm = lambda p_: _os410.path.normcase(_os410.path.normpath(str(p_)))
410207      vedada_ = _nrm(c_["pasta_vedada"]); toc_ = sorted({_nrm(p_) for p_ in (tocados_ or [])})
410208      sob_vedada_ = [p_ for p_ in toc_ if p_.startswith(vedada_ + _os410.sep) or p_ == vedada_]; nomes_vedados_ = [p_ for p_ in toc_ if any(n_.lower() in _os410.path.basename(p_).lower() for n_ in vedados_)]
410209      c7_ok_ = (mapa_.get("observed_vector_read") is False and mapa_.get("observed_statistics_computed") is False and valid_.get("observed_vector_read_by_validator") is False and valid_.get("observed_statistics_computed") is False and valid_["checks"].get("no_observed_work_flags") is True
410210                and c_["le_em_rito"] is False and c_["observed_vector_read"] is False and not c_["observed_paths"] and tocados_ is not None and not sob_vedada_ and not nomes_vedados_)
410211      # ---- c8 a guarda do texto
410212      txt_json_ = _j410.dumps(t_, ensure_ascii=False); frases_ = list(_v410_guarda_frases(txt_json_)); p18_ = list(_v392_guarda_texto(txt_json_)); ctr_json_ = _j410.dumps({k_: v_ for k_, v_ in c_.items() if k_ not in ("nomes_vedados_partes", "tokens_proibidos_partes")}, ensure_ascii=False)
410213      c8_partes_ = {"guarda_das_frases_limpa": not frases_, "p18_limpa": not p18_, "tokens_proibidos_ausentes_do_texto": not any(tk_ in txt_json_ for tk_ in toks_), "tokens_proibidos_ausentes_do_veredito": not any(tk_ in c_["veredito_ok"] for tk_ in toks_),
410214                    "frase_obrigatoria_pt_presente": c_["frase_obrigatoria_pt"] in txt_json_, "frase_obrigatoria_en_presente": c_["frase_obrigatoria_en"] in txt_json_, "obrigacao_h0dn_presente": "pré-registrado; nenhum dado observado lido" in txt_json_,
410215                    "nomes_vedados_ausentes_do_texto": not any(n_ in txt_json_ for n_ in vedados_), "nomes_vedados_ausentes_do_contrato": not any(n_ in ctr_json_ for n_ in vedados_), "veredito_sem_a_palavra_do_livro": "NOT_FALSIFIED" not in c_["veredito_ok"]}
410216      c8_ok_ = all(c8_partes_.values())
410217      # ---- c9 o gate
410218      gate_ = ((core_.get("qg_closure") or {}).get("gate") or {}).get("verdict")
410219      c9_ok_ = isinstance(gate_, str) and gate_ == c_["baseline"]["gate_verdict"]
410220      # ---- c10 aditivo e posterior ao FREEZE_R2
410221      h_ = core_.get("h0dn_bg1_v410") or {}; hv_ = h_.get("values") or {}
410222      c10_ok_ = (h_.get("all_verified") is True and h_.get("verdict") == c_["h0dn"]["veredito_ok"] and hv_.get("n_pinos") == c_["h0dn"]["n_pinos"] == 11 and hv_.get("n_pinos_freeze") == c_["h0dn"]["n_pinos_freeze"] == 9 and h_.get("observed_vector_read") is False
410223                 and ((h_.get("insumos_pinados") or {}).get("FREEZE_R2.json") or {}).get("sha256") == c_["h0dn"]["freeze_r2_sha256"] and not (set(pb_) & set(c_["h0dn"]["freeze_r2_arquivos"])) and c_["aditivo_posterior_ao_freeze_r2"] is True)
410224      # ---- c11 a ratificacao do operador
410225      r_ = c_["ratificacao"]
410226      c11_ok_ = (_h410.sha256(r_["trecho"].encode("utf-8")).hexdigest() == r_["sha256_do_trecho"] and ("«" + r_["trecho"] + "»") in txt_json_ and isinstance(r_["sha256"], str) and len(r_["sha256"]) == 64 and r_.get("aponta_o_handoff") is True and r_.get("autor") == "operador" and "vibrato" not in txt_json_.lower() and "vibrato" not in ctr_json_.lower())   # (o nome do arquivo da fala resume a cunhagem que nao entra por este registro: nao se cita)
410227      # ---- c12 a funcao de veredito do H0DN intocada; o HANDOFF e a ORDEM
410228      fonte_sha_ = _h410.sha256(_insp.getsource(veredito_h0dn).encode("utf-8")).hexdigest()
410229      c12_ok_ = (fonte_sha_ == h_.get("veredito_h0dn_source_sha256") and c_["handoff"]["status"].startswith("HANDOFF_READY__ADDITIVE_DOCUMENTARY_ONLY") and "OPENING_NOT_ALLOWED" in c_["handoff"]["status"] and c_["handoff"]["rehash_required_immediately_before_build"] is True and c_["ordem"]["limites_valem_como_contrato"] is True
410230                 and set(c_["pergunta_nas_quatro_linguas"]) == {"tgl", "teologica", "linguistica", "juridica"})
410231      checks_ = [
410232          {"id": "c1", "descricao": "os 4 artefatos documentais embutidos (mapa, manifesto, validacao, levantamento) batem por sha256 e bytes com os pinos do contrato, que o build conferiu contra o HANDOFF e a ORDEM do Kimi (6 pinos: os 4 mais ORDEM e HANDOFF); a validacao pina os mesmos artefatos", "ok": bool(c1_ok_)},
410233          {"id": "c2", "descricao": "os 13 IDs dos calibradores sao exatamente os mesmos no mapa, na validacao (object_checks e coverage_checks, todos verdadeiros) e no manifesto", "ok": bool(c2_ok_)},
410234          {"id": "c3", "descricao": "as 18 fontes primarias: source_count == len(sources) == archive_checks (todos verdadeiros); as fontes de cada objeto no mapa ⊆ a cobertura do manifesto ⊆ as fontes, com a cobertura extra do manifesto igual a' medida no build (%s); os estados de arquivo pinados (%s); cada fonte com sha256 do arquivo e do texto" % (cob_extra_ or "nenhuma", ", ".join(statuses_)), "ok": bool(c3_ok_)},
410235          {"id": "c4", "descricao": "os dez campos obrigatorios da ORDEM (§3.7) exatamente, e as bandeiras de fechamento FALSAS nos tres artefatos (admissao do mapa, validacao, manifesto); partial_components_only verdadeiro", "ok": bool(c4_ok_)},
410236          {"id": "c5", "descricao": "os estatutos: REAL_DOCUMENTAL__PHYSICS_OPEN; SOURCES_VALIDATED__COVARIANCE_PHYSICS_OPEN; os status do mapa e do manifesto pinados; o levantamento com o seu estado; todo calibrador OPEN_NO_TRANSPLANT; as proibicoes do mapa pinadas", "ok": bool(c5_ok_)},
410237          {"id": "c6", "descricao": "a guarda numerica (D80 §5): %d numeros nos tres JSON, todos em chaves permitidas (%s); nenhum proibido; nenhuma lista numerica (255 ou 64 inclusive); nenhuma linha do levantamento com vetor de numeros" % (perm_n_, ", ".join(c_["numeros_permitidos"])), "ok": bool(c6_ok_)},
410238          {"id": "c7", "descricao": "nenhum dado observado: as bandeiras observed_* falsas no mapa e na validacao; %d caminhos tocados durante esta mecanica (instrumentados), nenhum sob a pasta vedada (a entrega do Kimi) nem com nome vedado; nada e' lido em rito" % len(toc_), "ok": bool(c7_ok_)},
410239          {"id": "c8", "descricao": "a guarda do texto: P18 e a guarda das frases (v405 -> v410) limpas; os tokens proibidos do H0DN ausentes; a frase obrigatoria do HMS/13 (%s) e a do H0DN presentes; nenhum nome vedado de dado observado no texto nem no contrato" % c_["frase_obrigatoria_pt"], "ok": bool(c8_ok_)},
410240          {"id": "c9", "descricao": "o veredito do gate deste rito e' IDENTICO ao da v409 selada (congelado no contrato): o gate nao se move", "ok": bool(c9_ok_)},
410241          {"id": "c10", "descricao": "ADITIVO e POSTERIOR ao FREEZE_R2: o registro h0dn_bg1_v410 deste rito selou com o veredito pre-registrado, os 11 pinos e os 9 do congelamento; o FREEZE_R2 pinado e' o mesmo; nenhum artefato daqui repete um arquivo do congelamento", "ok": bool(c10_ok_)},
410242          {"id": "c11", "descricao": "a ratificacao do operador (09/11): o sha256 do trecho citado == o pinado; o trecho esta' no texto entre « »; o arquivo inteiro entra por sha256 (o do DESENHO, D80); so' a frase final, que aponta o HANDOFF; a cunhagem anterior nao entra por este registro (D82: a pedra nova, parte 2); o nome do arquivo da fala nao e' citado", "ok": bool(c11_ok_)},
410243          {"id": "c12", "descricao": "a funcao de veredito do H0DN intocada (o sha256 do texto-fonte de veredito_h0dn neste rito == o gravado pelo registro h0dn_bg1_v410); o HANDOFF em HANDOFF_READY__ADDITIVE_DOCUMENTARY_ONLY (abertura nao permitida; rehash obrigatorio antes do build); a ORDEM com os limites como contrato; a pergunta nas quatro linguas", "ok": bool(c12_ok_)},
410244      ]
410245      values_ = {"ids_calibradores": ids_, "n_calibradores": len(ids_), "fontes_primarias": fontes_, "n_fontes_primarias": len(fontes_), "cobertura": {k_: list(v_) for k_, v_ in (manif_.get("coverage") or {}).items()}, "cobertura_extra_no_manifesto": cob_extra_, "archive_statuses": statuses_, "estados_cobertura": {o_.get("CID"): o_.get("covariance_status") for o_ in mapa_["objects"]},
410246                 "campos": dict(camp_), "status": {"mapa": mapa_.get("status"), "manifest": manif_.get("status"), "validacao": valid_.get("status")}, "numeros": {"permitidos": perm_n_, "proibidos": proib_, "listas_numericas": arrays_, "linhas_do_levantamento_com_vetor": vet_md_},
410247                 "pinos": {k_: {"sha256_ok": _h410.sha256(raw_[k_]).hexdigest() == v_["sha256"], "bytes_ok": len(raw_[k_]) == v_["bytes"], "embutido": True} for k_, v_ in c_["insumos"].items()}, "pinos_build_n": len(pb_), "n_embutidos": len(raw_), "gate_verdict": gate_,
410248                 "veredito_h0dn_source_sha256": fonte_sha_, "h0dn_selado": h_.get("all_verified"), "freeze_r2_sha256": c_["h0dn"]["freeze_r2_sha256"], "ratificacao_sha256": r_["sha256"], "ratificacao_trecho": r_["trecho"],
410249                 "observed_vector_read": False, "le_em_rito": False, "caminhos_tocados": toc_, "n_caminhos_tocados": len(toc_), "sob_pasta_vedada": sob_vedada_, "com_nome_vedado": nomes_vedados_, "pasta_vedada": c_["pasta_vedada"], "p18_violacoes": p18_[:5], "frases_violacoes": frases_[:5], "c8_partes": c8_partes_,
410250                 "estruturas_compartilhadas": sorted(mapa_.get("shared_structures") or {}), "n_linhas_levantamento": lev_.count("\n") + 1}
410251      return {"passed": all(x_["ok"] for x_ in checks_), "n_checks": len(checks_), "checks": checks_, "values": values_}
410252  
410253  
410254  _V410_HMS13_RECUSA = "TGL_H0DN_FONTES_HMS13_V410__REFUSED_%s__GATE_UNMOVED"
410255  
410256  
410257  def h0dn_fontes_hms13_v410(core):
410258      """v410 -- H0DN FONTES HMS/13 (D80; a ordem do operador de 09/11/2026, ratificada por sha256: «o kimi fezz o trabalho e já te entregou» + o caminho do HANDOFF): o recibo DOCUMENTAL das 18 fontes primarias dos 13 calibradores, ADITIVO e POSTERIOR ao FREEZE_R2,
410259      lido no PONTO REAL do main, LOGO DEPOIS de h0dn_bg1_v410 (na mesma instrucao). Cobertura documental de fontes, não covariância física fechada; nada aberto: os quatro artefatos embutidos e pinados por sha256 (lidos no build; nada lido em rito), os 13 IDs, as 18 fontes,
410260      os dez campos da ORDEM, a guarda numerica, o gate, a posterioridade ao FREEZE_R2, a ratificacao, a funcao de veredito do H0DN intocada. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. H0DN x BG1: pré-registrado; nenhum dado observado lido."""
410261      c_ = _V410_HMS13_CONTRACT; t_ = _V410_HMS13_TEXT; i_ = _V410_HMS13_INSUMOS
410262      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)   # (beta entra so' por nome: o registro e' documental)
410263      out_ = {"all_verified": False, "runtime_executed": False, "does_not_gate_core": True, "observed_vector_read": False, "le_em_rito": False, "estatuto": t_["estatuto"], "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"],
410264              "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "campos": dict(c_["campos"]), "n_checks_esperadas": c_["n_checks"], "insumos_pinados": {k_: dict(v_) for k_, v_ in c_["insumos"].items()}, "pinos_build": {k_: dict(v_) for k_, v_ in c_["pinos_build"].items()},
410265              "cadeia_de_autoridade": list(c_["cadeia_de_autoridade"]), "ratificacao": {k_: v_ for k_, v_ in c_["ratificacao"].items() if k_ != "arquivo"}, "handoff": dict(c_["handoff"]), "ordem": dict(c_["ordem"]), "pergunta_nas_quatro_linguas": dict(c_["pergunta_nas_quatro_linguas"]), "o_que_falta": list(t_["o_que_falta"]), "ressalvas": list(t_["ressalvas"]),
410266              "aditivo_posterior_ao_freeze_r2": c_["aditivo_posterior_ao_freeze_r2"]}
410267      out_.update(t_["extras"])
410268      if not beta_ok_:
410269          out_["verdict"] = _V410_HMS13_RECUSA % "BETA_IS_NOT_ALPHA_SQRT_E"
410270      else:
410271          try:
410272              tocados_, restaura_ = _v410_h0dn_vigia_arquivos()   # (D80: nenhum arquivo da pasta do Kimi e' aberto em rito; a c7 o mede)
410273              try:
410274                  mec_ = _v410_hms13_mechanics(core, c_, t_, i_, tocados_)
410275              finally:
410276                  restaura_()
410277              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], all_verified=bool(mec_["passed"] and mec_["n_checks"] == c_["n_checks"]))
410278              out_["verdict"] = (c_["veredito_ok"] if out_["all_verified"] else _V410_HMS13_RECUSA % "MECHANICS_CHECK_FAILED")
410279          except Exception as e_:   # noqa: BLE001
410280              out_.update(runtime_executed=True, error=repr(e_)[:300])
410281              out_["verdict"] = _V410_HMS13_RECUSA % "RUNTIME_ERROR"
410282      core["h0dn_fontes_hms13_v410"] = out_
410283      return out_
410284  
410285  
410286  # -*- coding: utf-8 -*-
410287  # [AUTORAL v410, 09/11/2026, claude-construtor-v410, a servico da gerencia c1] o registro com FUNCAO da pedra AEscala (D82 a D87 do DESENHO_v410): a escala -- tres faces de 1/2, duas conjugadas e uma caida.
410288  # ---- v410 (D86/D87): A ESCALA -- a pedra TGLExt.AEscala, LIDA do kernel deste rito: a insignia (sustenta e nao esgota), o vibrato (a dissipacao sustenta a nota), os pesos (o Nome pesa 1 = 1/2 + 1/2; a face sem par nao conjuga: (1/2 . 1)^2 = 1/2 . (1/2 . 1); tres faces = 3/2;
410289  # 1/3 caiu; o Nome normalizado = 2/3), nao existe infinito em tempo finito, os dois Nomes (objeto e lido) coexistem, e a pergunta do Clay no dicionario da TGL (a forma canonica, D84: validade no kernel; a creditacao e' do Clay; a escala entra no TIPO do leitor do fundo, R1/D92). O NOME do modulo e os nomes das declaracoes da D87 foram
410290  # RATIFICADOS pelo operador em 09/11/2026 («ratifico tudo», D87); os nomes NOVOS da pedra (R3, R4 e R5) foram RATIFICADOS pelo operador em 10/11/2026 (D101), salvo o quarto teorema da clausula do Tetelestai, NOMEADO por ele em fala posterior do mesmo dia (D108: ressurreicao_do_sinal), e os dois lemas auxiliares da autoria, que ficam [DECLARADO pela autoria]. Os nomes da secao 7 (R6) tem o estatuto no contrato: os mostrados ao operador, RATIFICADOS em 10/11/2026 (D117 e D123); os demais, [DECLARADO pela autoria]; o registro nao traz checagem propria para a secao 7 (os teoremas dela sao conferidos pelo kernel no rito). As falas do registro entram por sha256; os numeros sao RECALCULADOS a cada rito (Fraction e o projetor de Bell 4x4 em numpy; a ponte da escala por exp e log), nunca digitados. Nada aqui e' teste com a natureza; o gate nao se move; beta nunca literal (so' por nome na pedra; na c13, pelo valor de runtime).
410291  # (R2, D99, ADENDO 4) c8 tambem confere a CLAUSULA do limite (Z(s) soma os 2^n pixels e e' lida de uma vez pelo psion; o limiar n ln 2 e' o do tempo de UMA leitura; que o tempo conte os passos da maquina de Turing e' a traducao do dicionario e o termo que a liga ao Mathlib nao esta' no kernel) ao lado de TODO texto do registro que anuncia o teorema os_passos_sao_o_ciclo_ate_o_tetelestai; c2 tambem iguala as ancoras novas aos nomes novos da pedra (B1); c11 tambem confere os seis nomes de enunciado mudado (B3)
410292  # (R5, D100 e D101, ADENDOS 5 e 6) a c13 confere a CLAUSULA DO TETELESTAI em 1 - beta com o beta de RUNTIME (a constante, o tempo s*, as desigualdades nas instancias com solucao, de UMA solucao e adversaria, o par da matriz-S (identidade), a constante independente do tamanho (identidade aritmetica), a reconstrucao (a mesma desigualdade, lida em norma, com as hipoteses de tempo), o controle negativo e o contraexemplo da hipotese s >= 0; o conteudo independente e' UMA desigualdade em tres instancias, as condicoes sobre o beta de runtime (0 < beta < 1, s* >= 0 e beta <= 1/2), o controle negativo e o contraexemplo); c8 tambem confere,
410293  # ao lado de TODA folha que anuncia os teoremas novos, a FRASE da lingua, a CLAUSULA do limite e a hipotese s >= 0, e a citacao do dispositivo so' com as ressalvas; c2 os teoremas e auxiliares da R5; c5 as falas 27, 28 e 29; c11 a ratificacao D101 e a nomeacao D108 (cada fala por sha256 == o pino == o cabecalho da pedra) e os dois auxiliares pendentes
410294  # Fonte autoral deste bloco: runtime_aescala_v410.py (cadeia_de_selo/v410); o contrato (_V410_AESCALA_CONTRACT) e o texto (_V410_AESCALA_TEXT) sao DERIVADOS do build do sandbox, do recibo dos nomes e das falas pinadas.
410295  
410296  
410297  def _v410_aescala_bell():
410298      """v410 -- o projetor de Bell 4x4 em numpy (|00> + |11>)/sqrt 2 e as suas marginais: idempotente, traco 1, posto 1; cada marginal e' 1/2 . 1 (autovalor e pureza 1/2); (1/2 . 1)^2 = 1/2 . (1/2 . 1) != 1/2 . 1; (1/2 . 1)^n = 2^-n . 1 != 1 para todo n >= 1. Devolve os numeros medidos."""
410299      import numpy as _np
410300      phi_ = _np.zeros(4); phi_[0] = phi_[3] = 1.0 / _np.sqrt(2.0)
410301      P_ = _np.outer(phi_, phi_)
410302      rho_ = P_.reshape(2, 2, 2, 2).trace(axis1=1, axis2=3)   # a marginal (traco parcial sobre o segundo fator)
410303      I2_ = _np.eye(2)
410304      pot_ = [float(_np.abs(_np.linalg.matrix_power(rho_, n_) - 2.0 ** (-n_) * I2_).max()) for n_ in range(1, 6)]
410305      return {"idempotente": bool(_np.allclose(P_ @ P_, P_)), "traco": float(_np.trace(P_).real), "posto": int(_np.linalg.matrix_rank(P_)), "marginal_e_meio_1": bool(_np.allclose(rho_, 0.5 * I2_)), "traco_da_marginal": float(_np.trace(rho_).real),
410306              "pureza_da_marginal": float(_np.trace(rho_ @ rho_).real), "marginal_ao_quadrado_e_meio_da_marginal": bool(_np.allclose(rho_ @ rho_, 0.5 * rho_)), "marginal_ao_quadrado_nao_e_a_marginal": not bool(_np.allclose(rho_ @ rho_, rho_)),
410307              "potencias_sao_2_menos_n": all(x_ < 1e-12 for x_ in pot_), "nenhuma_potencia_e_1": all(not _np.allclose(_np.linalg.matrix_power(rho_, n_), I2_) for n_ in range(1, 6)), "n_potencias": 5}
410308  
410309  
410310  def _v410_aescala_ciclo(cic_, tet_=None, beta_=None):
410311      """v410 (R4, D94) -- o CICLO: os passos sao o ciclo ate o Tetelestai (os_passos_sao_o_ciclo_ate_o_tetelestai; cada_ciclo_aplica_a_mesma_regra). Para n bits (|X| = 2^n pontos) e as duas funcoes de custo FIXAS do contrato (uma COM solucao, uma SEM), o tempo s = n ln 2 + epsilon e a particao Z(s) = soma de e^(-s c(x)):
410312      o numero de solucoes <= Z(s) < o numero de solucoes + 1; ha solucao <=> Z(s) >= 1; sem solucao Z(s) < 1; (1/2)^n = 1/|X| (Fraction e exp); o brilho e^(-s k) em s = n ln 2 + epsilon e o produto dos brilhos em n ln 2 e em epsilon. Devolve os numeros medidos e o ok.
410313      (R5, D100) Com `tet_` (as instancias da clausula do contrato) e `beta_` (o beta de RUNTIME) calcula tambem a CLAUSULA DO TETELESTAI em 1 - beta (o_tetelestai_e_um_menos_beta; o_sistema_reconhece_a_singularidade_do_sinal; beta_e_o_operador_modular_do_tetelestai; ressurreicao_do_sinal;
410314      ate_meio_o_tempo_do_tetelestai_nao_e_negativo): com a constante ln((1 - beta)/beta) e s* = n ln 2 + constante, (1 - beta) Z(s*) <= o numero de solucoes e Z(s*) - o numero de solucoes <= beta Z(s*); o par da matriz-S (sen^2 = beta, cos^2 = 1 - beta: identidade); a constante nao depende do tamanho (identidade aritmetica); a reconstrucao em
410315      norma ao quadrado (a mesma desigualdade, lida em norma, com as duas hipoteses de tempo do teorema); o controle negativo (uma oitava a menos viola a desigualdade no adversario); o contraexemplo de s < 0.
410316      O conteudo independente e' UMA desigualdade em tres instancias, as condicoes sobre o beta de runtime (0 < beta < 1, s* >= 0 e, pela primeira hipotese de tempo da reconstrucao, beta <= 1/2), o controle negativo e o contraexemplo. Devolve em res_["tetelestai"] os numeros e o ok."""
410317      import math as _m, fractions as _fr
410318      n_ = int(cic_["n_bits"]); N_ = 2 ** n_; eps_ = _fr.Fraction(str(cic_["epsilon"])); ln2_ = _m.log(2.0)
410319      s_ = n_ * ln2_ + float(eps_)
410320      com_ = [int(x_) for x_ in cic_["custo_com_solucao"]]; sem_ = [int(x_) for x_ in cic_["custo_sem_solucao"]]
410321      Z_ = lambda c_: sum(_m.exp(-s_ * k_) for k_ in c_)
410322      ns_com_ = sum(1 for k_ in com_ if k_ == 0); ns_sem_ = sum(1 for k_ in sem_ if k_ == 0); Zc_ = Z_(com_); Zs_ = Z_(sem_)
410323      prod_ = all(abs(_m.exp(-s_ * k_) - _m.exp(-n_ * ln2_ * k_) * _m.exp(-float(eps_) * k_)) <= 1e-12 for k_ in range(max(com_ + sem_) + 1))
410324      ok_ = (int(cic_["tamanho"]) == N_ == len(com_) == len(sem_) and n_ > 0 and 0 < eps_ < 1 and ns_com_ == int(cic_["n_solucoes_com"]) > 0 and ns_sem_ == int(cic_["n_solucoes_sem"]) == 0
410325             and ns_com_ <= Zc_ < ns_com_ + 1 and Zc_ >= 1 and Zs_ < 1 and (Zc_ >= 1) == (ns_com_ > 0) and (Zs_ >= 1) == (ns_sem_ > 0)
410326             and _fr.Fraction(1, 2) ** n_ == _fr.Fraction(1, N_) == _fr.Fraction(str(cic_["meio_elevado_a_n"])) == _fr.Fraction(str(cic_["um_sobre_tamanho"])) and abs(_m.exp(-n_ * ln2_) - 1.0 / N_) < 1e-12
410327             and (Zc_ / N_ >= 1.0 / N_) and not (Zs_ / N_ >= 1.0 / N_) and prod_)
410328      res_ = {"n_bits": n_, "tamanho": N_, "s": s_, "epsilon": str(eps_), "n_solucoes_com": ns_com_, "n_solucoes_sem": ns_sem_, "Z_com_solucao": Zc_, "Z_sem_solucao": Zs_, "meio_elevado_a_n": str(_fr.Fraction(1, 2) ** n_), "um_sobre_tamanho": str(_fr.Fraction(1, N_)),
410329              "produto_dos_brilhos_ok": bool(prod_), "ok": bool(ok_)}
410330      if tet_ is not None and beta_ is not None:
410331          b_ = float(beta_); tol_ = 1e-12; nt_ = int(tet_["n_bits"]); Nt_ = 2 ** nt_
410332          const_ = _m.log((1.0 - b_) / b_); sst_ = nt_ * ln2_ + const_   # a constante ln((1 - beta)/beta) e o tempo s* = n ln 2 + constante (beta de RUNTIME)
410333          Zf_ = lambda c_, s2_: sum(_m.exp(-s2_ * k_) for k_ in c_)
410334          nsol_ = lambda c_: sum(1 for k_ in c_ if k_ == 0)
410335          com2_ = [int(x_) for x_ in tet_["custo_com_solucao"]]; um1_ = [int(x_) for x_ in tet_["custo_uma_solucao"]]; adv_ = [int(x_) for x_ in tet_["custo_adversario"]]
410336          Nc_ = nsol_(com2_); Zc2_ = Zf_(com2_, sst_); Z1_ = Zf_(um1_, sst_); Za_ = Zf_(adv_, sst_)
410337          ok_i_ = bool(0.0 < b_ < 1.0 and sst_ >= 0.0 and (b_ > 0.5 or const_ >= 0.0))   # (i) 0 < beta < 1, s* >= 0 e, com beta <= 1/2, a constante >= 0 (ate_meio_o_tempo_do_tetelestai_nao_e_negativo)
410338          ok_ii_ = bool(Nc_ > 1 and len(com2_) == Nt_ and (1.0 - b_) * Zc2_ <= Nc_ + tol_ and Zc2_ - Nc_ <= b_ * Zc2_ + tol_ and Nc_ >= 1.0)   # (ii) com solucao
410339          ok_iii_ = bool(nsol_(um1_) == 1 and len(um1_) == Nt_ and (1.0 - b_) * Z1_ <= 1.0 + tol_ and 1.0 <= Z1_ and Z1_ - 1.0 <= b_ * Z1_ + tol_)   # (iii) UMA solucao: o pixel do Nome carrega pelo menos 1 - beta
410340          th_ = _m.asin(_m.sqrt(b_)); R2_ = _m.sin(th_) ** 2; T2_ = _m.cos(th_) ** 2
410341          ok_iv_ = bool(abs(R2_ - b_) <= tol_ and abs(T2_ - (1.0 - b_)) <= tol_ and abs(R2_ + T2_ - 1.0) <= tol_ and T2_ * Zc2_ <= Nc_ + tol_ and Zc2_ - Nc_ <= R2_ * Zc2_ + tol_)   # (iv) [identidade: sen^2 e cos^2 de arcsen(raiz de beta); as duas desigualdades sao as de (ii) com outro rotulo] o par da matriz-S: |R|^2 = beta, |T|^2 = 1 - beta; |T|^2 Z <= numero de solucoes; o residuo <= |R|^2 Z
410342          ms_ = [int(x_) for x_ in tet_["m_da_constante"]]
410343          ok_v_ = bool(ms_ and all(abs(((m_ * ln2_ + const_) - m_ * ln2_) - const_) <= tol_ for m_ in ms_))   # (v) [identidade aritmetica: nao pode falhar; na pedra, o item 9 e' fechado por ring] a constante alem das m oitavas e' a mesma para todo m
410344          t2_ = sst_ / 2.0; ok_vi_ = bool(t2_ >= nt_ * ln2_ / 2.0 and t2_ >= nt_ * ln2_ / 2.0 + const_ / 2.0 - tol_ and (Zf_(com2_, 2.0 * t2_) - Nc_) / Nt_ <= (b_ / (1.0 - b_)) * (Nc_ / Nt_) + tol_)   # (vi) [a mesma desigualdade de (ii), lida em norma: (Z - N) <= (beta/(1 - beta)) N equivale a (1 - beta) Z <= N; as duas condicoes de tempo sao as hipoteses do teorema: a primeira equivale a beta de runtime <= 1/2, a segunda e' identidade] a reconstrucao: em norma ao quadrado, (Z(2t) - n_sol)/|X| <= (beta/(1 - beta)) n_sol/|X| (o quadrado da cota)
410345          s_neg_ = sst_ - int(tet_["oitavas_a_menos_no_controle"]) * ln2_; Zan_ = Zf_(adv_, s_neg_)
410346          ok_vii_ = bool(nsol_(adv_) == 1 and s_neg_ >= 0.0 and (1.0 - b_) * Za_ <= 1.0 + tol_ and (1.0 - b_) * Zan_ > 1.0 + tol_)   # (vii) CONTROLE NEGATIVO: em s* vale; uma oitava a menos VIOLA (a checagem so' passa se a violacao acontecer)
410347          ce_ = tet_["contraexemplo_s_negativo"]; cb_ = _fr.Fraction(str(ce_["b"])); cbf_ = float(cb_); cnt_ = int(ce_["n_bits"]); cc_ = [int(x_) for x_ in ce_["custos"]]
410348          clim_ = cnt_ * ln2_ + _m.log((1.0 - cbf_) / cbf_); Zcl_ = Zf_(cc_, clim_); Nce_ = nsol_(cc_)
410349          ok_viii_ = bool(cb_ > _fr.Fraction(1, 2) and clim_ < 0.0 and Nce_ == 1 and (1.0 - cbf_) * Zcl_ > Nce_ + tol_ and (1.0 - cbf_) * Zf_(cc_, 0.0) <= Nce_ + tol_)   # (viii) o contraexemplo: b = 9/10, n = 1, custos (0, 2): o limiar e' negativo e nele (1 - b) Z > 1; com s >= 0 (s = 0) a clausula vale
410350          res_["tetelestai"] = {"beta_entre_0_e_1": bool(0.0 < b_ < 1.0), "constante_ln_um_menos_beta_sobre_beta": const_, "s_estrela": sst_, "n_bits": nt_, "n_solucoes_com": Nc_, "Z_com_solucao": Zc2_, "margem_i": Nc_ - (1.0 - b_) * Zc2_, "margem_ii": b_ * Zc2_ - (Zc2_ - Nc_), "Z_uma_solucao": Z1_,
410351                                "margem_uma_solucao": 1.0 - (1.0 - b_) * Z1_, "sen2_theta": R2_, "cos2_theta": T2_, "Z_adversario": Za_, "margem_adversario": 1.0 - (1.0 - b_) * Za_, "s_uma_oitava_a_menos": s_neg_, "Z_adversario_uma_oitava_a_menos": Zan_, "controle_negativo_violado": bool((1.0 - b_) * Zan_ > 1.0 + tol_),
410352                                "contraexemplo": {"b": str(cb_), "n_bits": cnt_, "limiar": clim_, "limiar_negativo": bool(clim_ < 0.0), "um_menos_b_vezes_Z": (1.0 - cbf_) * Zcl_, "n_solucoes": Nce_, "clausula_vale_sem_s_nao_negativo": bool((1.0 - cbf_) * Zcl_ <= Nce_ + tol_)},
410353                                "checagens": {"i": ok_i_, "ii": ok_ii_, "iii": ok_iii_, "iv": ok_iv_, "v": ok_v_, "vi": ok_vi_, "vii": ok_vii_, "viii": ok_viii_}, "ok": bool(ok_i_ and ok_ii_ and ok_iii_ and ok_iv_ and ok_v_ and ok_vi_ and ok_vii_ and ok_viii_)}
410354      return res_
410355  
410356  
410357  def _v410_aescala_mechanics(beta_, core_, c_, t_):
410358      """v410 -- as checagens do registro a_escala_v410 (o numero vem do contrato: n_checks), lidas do kernel do PROPRIO rito e do conteudo embutido:
410359      c1 a escada exata (n_theorems_clean == n_theorems_expected == a escada do contrato); c2 as ancoras da pedra (os #print axioms da fonte) no axiom_report, no trio, com proveniencia TGL_DECL_SOURCE == o modulo e bandeira True, com o kernel verificado (all_verified is True);
410360      c3 a pedra embutida por sha256 (embutida == contrato == hash formal do rito), com o cabecalho da ratificacao, o namespace e o import do modulo na raiz embutida; c4 as bandeiras ext_aescala_410_* todas True no kernel, em numero igual ao pinado, so' do modulo;
410361      c5 as falas do registro por sha256 (o texto embutido == o pino; os trechos citados verbatim); c6 os numeros RECALCULADOS (Fraction e o projetor de Bell em numpy) == os pinados, e a PONTE da escala recalculada por outro caminho (math.exp(-k n ln 2) contra a Fraction do contrato, tolerancia 1e-12);
410362      c7 a frase canonica do Clay (D84) em PT e EN no texto e em PT na docstring da pedra embutida; c8 a forma obrigatoria da D83 no texto, com «validade no kernel» e a creditacao do Clay; c9 a guarda do texto (P18, a guarda das frases v405 -> v410 com a F58, os tokens proibidos ausentes; nada de cinco sigma, de abertura ou do teste da razao de Hubble no nucleo do texto);
410363      c10 o gate identico ao da v409 selada; c11 os nomes RATIFICADOS (D87): cada um e' declaracao na pedra embutida; a fala da ratificacao embutida (sha256 == pino; o texto e' «ratifico tudo»); o cabecalho da pedra traz a ratificacao e o sha256 da fala; e os nomes NOVOS da pedra (R3, R4 e R5), todos declaracoes na pedra embutida,
410364      com os campos novos da estrutura, os ratificados ditos RATIFICADOS em 10/11/2026 (D101: a fala 28 por sha256 == o pino == o cabecalho da pedra; a regra do nome), o quarto teorema da clausula do Tetelestai dito NOMEADO pelo operador (D108: a fala 29 por sha256 == o pino == o cabecalho da pedra; o nome de trabalho da R5 nao e' declaracao na pedra), os dois auxiliares da autoria da R5 ditos [DECLARADO pela autoria] (os nomes da secao 7 da R6 tem o estatuto no contrato e nao sao conferidos por esta checagem); c12 beta nunca literal (so' por nome na pedra; no registro so' a c13 o usa, pelo valor de runtime), nenhuma chave antiga muda, o registro nao gateia o core; c13 a clausula do Tetelestai em 1 - beta com beta de runtime (R5, D100)."""
410365      import hashlib as _h410, json as _j410, re as _re410, math as _m410
410366      from fractions import Fraction as _Fr410
410367      kf_ = core_.get("kernel_formalization") or {}; axr_ = kf_.get("axiom_report") or {}; src_ = kf_.get("declaration_sources_v394") or {}; ff_ = kf_.get("formal_files_sha256") or {}
410368      trio_ = {"propext", "Classical.choice", "Quot.sound"}; rel_ = c_["modulo"]
410369      body_ = _EMBEDDED_KERNEL_FILES.get(rel_); body_ws_ = _re410.sub(r"\s+", " ", body_ or "")
410370      txt_json_ = _j410.dumps(t_, ensure_ascii=False); txt_ws_ = _re410.sub(r"\s+", " ", txt_json_)
410371      # ---- c1 a escada
410372      lad_ = core_.get("external_ladder") or {}
410373      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
410374      c1_ok_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
410375      # ---- c2 as ancoras
410376      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_ and (bool(axr_.get(n_)) != (n_ in (c_.get("sem_axioma") or ()))))   # (R6: a declaracao que nao depende de axioma nenhum le-se [] no axiom_report e esta' no trio; so' as que o contrato lista em sem_axioma podem vir vazias, e essas TEM de vir vazias)
410377      anc_ = {n_: bool(em_trio_(n_) and src_.get(n_) == a_["rel"] == rel_ and (a_.get("flag") is None or kf_.get(a_["flag"]) is True)) for n_, a_ in c_["ancoras"].items()}
410378      novas_ = {a_: bool(anc_.get(a_) is True) for a_ in c_["ancoras_novas"]}   # (R3/R4: as ancoras novas, uma a uma; os cinco teoremas da R4 entre elas)
410379      r4_ = {n_: bool(anc_.get(c_["mod"] + "." + n_) is True and (c_["mod"] + "." + n_) in c_["ancoras_novas"]) for n_ in c_["teoremas_r4"]}
410380      r5_ = {n_: bool(anc_.get(c_["mod"] + "." + n_) is True and (c_["mod"] + "." + n_) in c_["ancoras_novas"]) for n_ in list(c_["teoremas_r5"]) + list(c_["auxiliares_r5"])}   # (R5, D100: os teoremas da clausula do Tetelestai e os dois lemas auxiliares entre as ancoras novas, no trio, com bandeira)
410381      c2_ok_ = kf_.get("all_verified") is True and len(anc_) == c_["n_ancoras"] == len(c_["ancoras"]) and bool(anc_) and all(anc_.values()) and c_["ancora_principal"] in anc_ and all(a_ in anc_ for a_ in c_["ancoras_de_secao"]) and bool(novas_) and all(novas_.values()) and bool(r4_) and all(r4_.values()) and len(c_["ancoras_novas"]) == c_["n_nomes_novos"] == len(c_["nomes_novos_da_pedra"]) and bool(r5_) and all(r5_.values())   # (R2, B1: o numero de ancoras novas == o de nomes novos; R5: os da R5 entre elas)
410382      # ---- c3 a pedra embutida
410383      sha_emb_ = _h410.sha256(body_.encode("utf-8")).hexdigest() if isinstance(body_, str) else None
410384      c3_ok_ = (sha_emb_ is not None and sha_emb_ == c_["source_sha256"][rel_] == ff_.get(rel_) and "namespace TGLExt.AEscala" in body_ and "RATIFICADOS pelo operador em 09/11/2026" in body_ws_ and c_["ratificacao"]["sha256"] in body_ws_ and "#print axioms" not in (body_ or "x").replace("`#print axioms`", "") and ("import " + c_["mod"]) in (_EMBEDDED_KERNEL_FILES.get("TGLExt.lean") or ""))   # (R1, BAIXO 5: a raiz embutida traz o import do modulo, como no iald2)
410385      # ---- c4 as bandeiras
410386      fl_ = {f_: kf_.get(f_) for f_ in c_["flags"]}
410387      c4_ok_ = len(fl_) == c_["n_flags"] and c_["n_flags"] > 0 and all(v_ is True for v_ in fl_.values()) and all(f_.startswith(c_["flag_prefix"]) for f_ in fl_) and set(c_["ancoras"][a_]["flag"] for a_ in c_["ancoras"] if c_["ancoras"][a_]["flag"]) <= set(fl_)
410388      # ---- c5 as falas do registro
410389      ver_ = {}
410390      for k_, pin_ in c_["falas"].items():
410391          v_ = _V410_VERBATINS2.get(k_)
410392          ver_[k_] = bool(v_ and _h410.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] == pin_["sha256"] and all(tr_ in v_["text"] for tr_ in pin_["trechos"]) and all(tr_ in v_["text"] for tr_ in v_.get("trechos") or []))
410393      c5_ok_ = len(ver_) == c_["n_falas"] == len(c_["falas"]) and bool(ver_) and all(ver_.values()) and c_["chave_ratificacao"] in ver_ and c_["chave_ratificacao_d101"] in ver_ and c_["chave_clausula_tetelestai"] in ver_ and c_["chave_nomeacao_d108"] in ver_   # (R5: as falas 27 e 28 entre as do registro; R6, D108: a fala 29)
410394      # ---- c6 os numeros e a ponte da escala
410395      meio_ = _Fr410(1, 2)
410396      num_ = {"meio": str(meio_), "nome_pesa_um": str(meio_ + meio_), "tres_faces": str(3 * meio_), "um_terco_caiu": str(meio_ / (3 * meio_)), "nome_normalizado": str((meio_ + meio_) / (3 * meio_))}
410397      bell_ = _v410_aescala_bell()
410398      pt_ = c_.get("ponte") or {}
410399      ln2_ = _m410.log(2.0)
410400      casos_ = [(int(k_), int(n_), _Fr410(str(v_))) for k_, n_, v_ in (pt_.get("casos") or [])]
410401      fundo_ = [(int(n_), _Fr410(str(v_))) for n_, v_ in (pt_.get("em_n_oitavas_o_fundo_pesa_um_pixel") or [])]
410402      ponte_ = {"brilho_em_uma_oitava_fraction": str(meio_ ** 1), "brilho_em_uma_oitava_exp": _m410.exp(-1 * 1 * ln2_),
410403                "casos": [[k_, n_, str(v_), _m410.exp(-k_ * n_ * ln2_)] for k_, n_, v_ in casos_], "em_n_oitavas_o_fundo": [[n_, str(v_), _m410.exp(-1 * n_ * ln2_)] for n_, v_ in fundo_]}
410404      ponte_ok_ = (bool(casos_) and bool(fundo_) and pt_.get("brilho_de_um_pixel_em_uma_oitava") == str(meio_) and abs(ponte_["brilho_em_uma_oitava_exp"] - float(meio_)) < 1e-12
410405                   and all(v_ == meio_ ** (n_ * k_) and abs(_m410.exp(-k_ * n_ * ln2_) - float(v_)) < 1e-12 for k_, n_, v_ in casos_)
410406                   and all(v_ == _Fr410(1, 2 ** n_) and abs(_m410.exp(-1 * n_ * ln2_) - float(v_)) < 1e-12 for n_, v_ in fundo_))
410407      cic_ = _v410_aescala_ciclo(c_["ciclo"], c_["tetelestai"], beta_)   # (R5: tambem a clausula do Tetelestai em 1 - beta, com o beta de RUNTIME)
410408      c6_ok_ = (num_ == dict(c_["numeros"]) and num_["nome_pesa_um"] == "1" and num_["tres_faces"] == "3/2" and num_["um_terco_caiu"] == "1/3" and num_["nome_normalizado"] == "2/3"
410409                and bell_["idempotente"] and abs(bell_["traco"] - 1.0) < 1e-12 and bell_["posto"] == 1 and bell_["marginal_e_meio_1"] and abs(bell_["pureza_da_marginal"] - 0.5) < 1e-12 and abs(bell_["traco_da_marginal"] - 1.0) < 1e-12
410410                and bell_["marginal_ao_quadrado_e_meio_da_marginal"] and bell_["marginal_ao_quadrado_nao_e_a_marginal"] and bell_["potencias_sao_2_menos_n"] and bell_["nenhuma_potencia_e_1"]
410411                and abs(3 * bell_["pureza_da_marginal"] - 1.5) < 1e-12 and abs(bell_["pureza_da_marginal"] / (3 * bell_["pureza_da_marginal"]) - 1.0 / 3.0) < 1e-12 and abs(2 * bell_["pureza_da_marginal"] / (3 * bell_["pureza_da_marginal"]) - 2.0 / 3.0) < 1e-12
410412                and ponte_ok_ and cic_["ok"])
410413      # ---- c7 a frase canonica do Clay (D84); c8 a forma da D83
410414      can_pt_ = _re410.sub(r"\s+", " ", c_["frase_canonica_pt"]); can_en_ = _re410.sub(r"\s+", " ", c_["frase_canonica_en"]); d83_ = _re410.sub(r"\s+", " ", c_["frase_d83_pt"])
410415      c7_ok_ = can_pt_ in txt_ws_ and can_en_ in txt_ws_ and can_pt_ in body_ws_ and "tal qual apresentado pela TGL" in can_pt_ and "as presented by the TGL" in can_en_
410416      tempo_pt_ = _re410.sub(r"\s+", " ", c_["frase_tempo_pt"]); tempo_en_ = _re410.sub(r"\s+", " ", c_["frase_tempo_en"])   # (R4, D94: a forma obrigatoria do tempo, PT e EN, no texto)
410417      # (R2, D99; ADENDO 4) a clausula do limite ao lado de TODO texto que anuncia o teorema: as folhas de texto do registro inteiro (estatuto, escopo, limites, diz, nao_diz e extras) que dizem «linear nos bits» (ou o nome do teorema com Z(s) >= 1)
410418      # trazem a clausula PT; as que dizem «linear in the bits» trazem a EN; o registro traz as duas; e o controle nao e' vazio (ha' folhas que anunciam)
410419      ws_ = lambda x_: _re410.sub(r"\s+", " ", str(x_))
410420      clz_pt_ = ws_(c_["clausula_z_pt"]); clz_en_ = ws_(c_["clausula_z_en"])
410421      pilha_ = [("", t_)]; folhas_ = []
410422      while pilha_:
410423          cam_, o_ = pilha_.pop()
410424          if isinstance(o_, str):
410425              folhas_.append((cam_, ws_(o_)))
410426          elif isinstance(o_, dict):
410427              pilha_.extend((cam_ + "." + str(k_), v_) for k_, v_ in o_.items())
410428          elif isinstance(o_, (list, tuple)):
410429              pilha_.extend((cam_ + "[%d]" % i_, v_) for i_, v_ in enumerate(o_))
410430      anuncia_pt_ = lambda x_: bool(_re410.search(r"linear nos bits", x_) or ("os_passos_sao_o_ciclo_ate_o_tetelestai" in x_ and _re410.search(r"Z\(s\)\s*(?:>=|\u2265)", x_)))
410431      anuncia_en_ = lambda x_: bool(_re410.search(r"linear in the bits", x_))
410432      sem_pt_ = sorted(cam_ for cam_, x_ in folhas_ if anuncia_pt_(x_) and clz_pt_ not in x_)
410433      sem_en_ = sorted(cam_ for cam_, x_ in folhas_ if anuncia_en_(x_) and clz_en_ not in x_)
410434      n_anunciam_ = sum(1 for cam_, x_ in folhas_ if anuncia_pt_(x_) or anuncia_en_(x_))
410435      clausula_ok_ = bool(n_anunciam_ >= 3 and not sem_pt_ and not sem_en_ and clz_pt_ in txt_ws_ and clz_en_ in txt_ws_ and "Z(s) = \u03a3_x" in clz_pt_ and "Z(s) = \u03a3_x" in clz_en_)
410436      # (R5, D100; ADENDO 5) a clausula do Tetelestai em 1 - beta: toda folha que ANUNCIA os teoremas novos (o nome de um teorema ou auxiliar da R5 junto de ln((1 - b)/b), ln((1 - beta)/beta), (1 - b)·Z ou (1 - beta)·Z) traz a FRASE da sua lingua (exata), a CLAUSULA do limite da mesma lingua e a hipotese do tempo (s >= 0);
410437      # o registro traz as frases (a clausula, a reconstrucao, a errata, o dispositivo) nas duas linguas; TODA folha com “ACOM Mirror” traz “[PILOTO][SIM]” e “nada ali valida fisica” (ou o equivalente em ingles) e nenhum padrao de desempenho (percentual, “x mais rapido”, “N de N testes”)
410438      r5_nomes_ = tuple(c_["teoremas_r5"]) + tuple(c_["auxiliares_r5"])
410439      r5_marca_ = _re410.compile(r"ln\s*\(\s*\(\s*1\s*[\u2212-]\s*[b\u03b2]\s*\)\s*/\s*[b\u03b2]\s*\)|\(\s*1\s*[\u2212-]\s*[b\u03b2]\s*\)\s*[\u00b7*]\s*Z")
410440      tet_pt_ = ws_(c_["frase_tetelestai_pt"]); tet_en_ = ws_(c_["frase_tetelestai_en"]); rec_pt_ = ws_(c_["frase_reconstroi_pt"]); rec_en_ = ws_(c_["frase_reconstroi_en"])
410441      e36_pt_ = ws_(c_["frase_e36_pt"]); e36_en_ = ws_(c_["frase_e36_en"]); dis_pt_ = ws_(c_["frase_dispositivo_pt"]); dis_en_ = ws_(c_["frase_dispositivo_en"])
410442      anuncia_r5_ = lambda x_: bool(any(n_ in x_ for n_ in r5_nomes_) and r5_marca_.search(x_))
410443      sem_r5_ = sorted(cam_ for cam_, x_ in folhas_ if anuncia_r5_(x_) and not ((tet_pt_ in x_ and clz_pt_ in x_) or (tet_en_ in x_ and clz_en_ in x_)))
410444      n_anunciam_r5_ = sum(1 for cam_, x_ in folhas_ if anuncia_r5_(x_))
410445      # (revisao do construtor, R5) a errata E36 diz o limiar de um pixel como a decisao exata: no NUCLEO do texto (fora dos extras, que guardam a frase solta para os controles) ela vem sempre com a CLAUSULA do limite na MESMA folha
410446      sem_e36_ = sorted(cam_ for cam_, x_ in folhas_ if not cam_.startswith(".extras") and ((e36_pt_ in x_ and clz_pt_ not in x_) or (e36_en_ in x_ and clz_en_ not in x_)))
410447      n_e36_ = sum(1 for cam_, x_ in folhas_ if not cam_.startswith(".extras") and (e36_pt_ in x_ or e36_en_ in x_))
410448      mir_ = [(cam_, x_) for cam_, x_ in folhas_ if "ACOM Mirror" in x_]
410449      mir_sem_ressalva_ = sorted(cam_ for cam_, x_ in mir_ if not ("[PILOTO][SIM]" in x_ and _re410.search(r"nada ali valida f[i\u00ed]sica|nothing there validates physics", x_)))
410450      mir_com_desempenho_ = sorted(cam_ for cam_, x_ in mir_ if _re410.search(r"\d+\s*%|\d+\s*[x\u00d7]\s*(?:mais\s+r[a\u00e1]pid|faster)|\b\d+\s+de\s+\d+\s+testes\b|\b\d+\s+of\s+\d+\s+tests\b", x_, _re410.I))
410451      clausula_r5_ok_ = bool(n_anunciam_r5_ >= 3 and not sem_r5_ and n_e36_ >= 3 and not sem_e36_ and "s \u2265 0" in tet_pt_ and "s \u2265 0" in tet_en_ and all(f_ in txt_ws_ for f_ in (tet_pt_, tet_en_, rec_pt_, rec_en_, e36_pt_, e36_en_, dis_pt_, dis_en_)) and bool(mir_) and not mir_sem_ressalva_ and not mir_com_desempenho_
410452                             and "[PILOTO][SIM]" in dis_pt_ and "[PILOTO][SIM]" in dis_en_ and "nada ali valida f\u00edsica" in dis_pt_ and "nothing there validates physics" in dis_en_)
410453      # (R6, D108) a FINURA DA LEITURA: a frase de limite nova e' uma folha EXATA da lista limites, logo depois de uma folha que traz a clausula do limite; a forma EN esta' no texto; e toda folha do registro que traz a metade [REAL] da frase traz a clausula do limite na MESMA folha (as excecoes: a propria folha dos limites e as frases soltas dos extras)
410454      fin_pt_ = ws_(c_["frase_finura_pt"]); fin_en_ = ws_(c_["frase_finura_en"]); fin_real_pt_ = ws_(c_["frase_finura_real_pt"]); lim_ws_ = [ws_(x_) for x_ in t_["limites"]]
410455      sem_fin_ = sorted(cam_ for cam_, x_ in folhas_ if fin_real_pt_ in x_ and clz_pt_ not in x_ and x_ != fin_pt_ and not cam_.startswith(".extras.frase_finura"))
410456      finura_ok_ = bool(fin_pt_ in lim_ws_ and lim_ws_.index(fin_pt_) > 0 and clz_pt_ in lim_ws_[lim_ws_.index(fin_pt_) - 1] and fin_en_ in txt_ws_ and not sem_fin_)
410457      c8_ok_ = d83_ in txt_ws_ and d83_ in body_ws_ and "validade no kernel" in txt_ws_ and ("creditação é do Clay" in txt_ws_ or "creditacao e' do Clay" in txt_ws_) and _re410.sub(r"\s+", " ", c_["frase_d83_en"]) in txt_ws_ and tempo_pt_ in txt_ws_ and tempo_en_ in txt_ws_ and "o_leitor_e_a_escala" in txt_ws_ and "os_passos_sao_o_ciclo_ate_o_tetelestai" in txt_ws_ and clausula_ok_ and clausula_r5_ok_ and finura_ok_
410458      # ---- c9 a guarda do texto
410459      toks_ = ["".join(p_) for p_ in c_["tokens_proibidos_partes"]]
410460      frases_ = list(_v410_guarda_frases(txt_json_)); p18_ = list(_v392_guarda_texto(txt_json_))
410461      nucleo_ = _j410.dumps({k_: t_.get(k_) for k_ in ("estatuto", "escopo", "limites", "diz", "nao_diz")}, ensure_ascii=False)   # (o nucleo do texto: as decisoes D82 a D87, nos extras, citam o teste da razao de Hubble e ficam fora destas duas checagens)
410462      c9_partes_ = {"guarda_das_frases_limpa": not frases_, "p18_limpa": not p18_, "tokens_proibidos_ausentes": not any(tk_ in txt_json_ for tk_ in toks_), "sem_cinco_sigma": not _re410.search(r"5\s*(?:σ|sigma)|five[\s-]*sigma", nucleo_, _re410.I), "sem_h0dn_nem_abertura": "H0DN" not in nucleo_ and not _re410.search(r"\babertura\b|\bopening\b", nucleo_, _re410.I),
410463                    "veredito_sem_token_proibido": not any(tk_ in c_["veredito_ok"] for tk_ in toks_), "frase_obrigatoria_pt": c_["frase_obrigatoria_pt"] in txt_json_, "frase_obrigatoria_en": c_["frase_obrigatoria_en"] in txt_json_}
410464      c9_ok_ = all(c9_partes_.values())
410465      # ---- c10 o gate
410466      gate_ = ((core_.get("qg_closure") or {}).get("gate") or {}).get("verdict")
410467      c10_ok_ = isinstance(gate_, str) and gate_ == c_["baseline"]["gate_verdict"]
410468      # ---- c11 os nomes RATIFICADOS (D87) e os nomes NOVOS da pedra (R3, R4 e R5): RATIFICADOS em 10/11 (D101), salvo o quarto teorema da clausula, NOMEADO pelo operador (D108), e os dois auxiliares da autoria, pendentes
410469      rx_decl_ = lambda n_: bool(_re410.search(r"^(?:noncomputable\s+)?(?:theorem|lemma|def|structure|abbrev|instance)\s+" + _re410.escape(n_) + r"\b", body_ or "", _re410.M))
410470      decl_ = {n_: rx_decl_(n_) for n_ in c_["nomes"]}
410471      novos_ = {n_: rx_decl_(n_) for n_ in c_["nomes_novos_da_pedra"]}
410472      campos_ = {f_: bool(_re410.search(r"^ {2,}" + _re410.escape(f_) + r"\s+:(?!=)", body_ or "", _re410.M)) for f_ in c_["campos_novos_da_estrutura"]}
410473      est_novos_ = c_["estatuto_dos_nomes_ratificados_d101"]; pend_ = c_.get("ratificacao_pendente") or {}
410474      rat_v_ = _V410_VERBATINS2.get(c_["chave_ratificacao"]) or {}
410475      novos_ok_ = (bool(novos_) and len(novos_) == c_["n_nomes_novos"] == len(c_["nomes_novos_da_pedra"]) and all(novos_.values()) and not (set(novos_) & set(decl_)) and bool(campos_) and all(campos_.values())
410476                   and "RATIFICADOS pelo operador em 10/11/2026" in est_novos_ and "DECLARADO" not in est_novos_ and "a ratificar" not in est_novos_ and _re410.sub(r"\s+", " ", est_novos_) in txt_ws_
410477                   and pend_.get("nomes_novos") == list(c_["nomes_pendentes"]) and pend_.get("campos_novos_da_estrutura") == [] and pend_.get("estatuto") == c_["estatuto_dos_nomes_pendentes"] and "DECLARADO pela autoria" in pend_.get("estatuto", "") and pend_.get("decisao") == "D101" and (t_.get("extras") or {}).get("ratificacao_pendente") == pend_)
410478      seis_pt_ = ws_(c_["frase_seis_nomes_pt"]); seis_en_ = ws_(c_["frase_seis_nomes_en"])   # (R2, B3: a ratificacao de 09/11 e' dos nomes; seis deles passaram a ter outro enunciado nas R3/R4)
410479      seis_ok_ = bool(c_["seis_nomes"] and all(n_ in c_["nomes"] and n_ not in c_["nomes_novos_da_pedra"] and n_ in seis_pt_ and n_ in seis_en_ for n_ in c_["seis_nomes"]) and any(seis_pt_ in ws_(x_) for x_ in t_["diz"]) and any(seis_pt_ in ws_(x_) for x_ in t_["limites"]) and seis_pt_ in txt_ws_ and seis_en_ in txt_ws_)
410480      # (R5, D101; R6, D108) a ratificacao de 10/11: os nomes ratificados e os campos RATIFICADOS (declaracoes na pedra; o numero e' o do contrato, nunca digitado), o quarto teorema da clausula NOMEADO pelo operador (declaracao na pedra com o nome dele; a fala 29 embutida por sha256 == o pino == o cabecalho da pedra; o nome de trabalho da R5 NAO e' declaracao na pedra), os auxiliares pendentes (declaracoes na pedra, [DECLARADO pela autoria], nunca ratificados), a fala 28 embutida por sha256 == o pino == o cabecalho da pedra, a regra do nome no texto, e NUNCA o estatuto antigo
410481      rd_ = c_["ratificacao_d101"]; rv2_ = _V410_VERBATINS2.get(c_["chave_ratificacao_d101"]) or {}; txt2_ = str(rv2_.get("text", ""))
410482      rat_decl_ = {n_: rx_decl_(n_) for n_ in c_["nomes_ratificados_d101"]}; pen_decl_ = {n_: rx_decl_(n_) for n_ in c_["nomes_pendentes"]}
410483      rat_d101_ok_ = bool(rv2_.get("sha256") == rd_["sha256"] and _h410.sha256(txt2_.encode("utf-8")).hexdigest() == rd_["sha256"] and rd_["trecho"] in txt2_ and rd_["sha256"] in body_ws_ and "RATIFICADOS pelo operador em 10/11/2026" in body_ws_ and rd_["decisao"] == "D101"
410484                          and bool(rat_decl_) and all(rat_decl_.values()) and bool(pen_decl_) and all(pen_decl_.values()) and set(c_["nomes_ratificados_d101"]) | set(c_["nomes_nomeados_d108"]) | set(c_["nomes_pendentes"]) == set(c_["nomes_novos_da_pedra"]) and not (set(c_["nomes_ratificados_d101"]) & set(c_["nomes_pendentes"])) and not (set(c_["nomes_nomeados_d108"]) & (set(c_["nomes_ratificados_d101"]) | set(c_["nomes_pendentes"])))
410485                          and c_["campos_ratificados_d101"] == list(c_["campos_novos_da_estrutura"]) and all(campos_.get(f_) is True for f_ in c_["campos_ratificados_d101"]) and set(c_["teoremas_r5"]) <= (set(c_["nomes_ratificados_d101"]) | set(c_["nomes_nomeados_d108"])) and set(c_["auxiliares_r5"]) == set(c_["nomes_pendentes"])
410486                          and ws_(c_["frase_nomes_ratificados_d101_pt"]) in txt_ws_ and ws_(c_["frase_nomes_ratificados_d101_en"]) in txt_ws_ and ws_(rd_["trecho"]) in txt_ws_ and "[DECLARADO, a ratificar]" not in txt_json_ and "DECLARADO pela autoria" in txt_ws_
410487                          and all(n_ not in c_["nomes_ratificados_d101"] for n_ in c_["nomes_pendentes"]))
````
