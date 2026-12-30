<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 433 de 542 · reading edition, part 433 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 407.795 a 408.542 do um.py; bytes [74927971, 75002592) da fonte (o original exato desta faixa: `curl -L -r 74927971-75002591 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V411_H0DN_RECUSA` (l. 408.019), `h0dn_bg1_v411` (l. 408.022), `_V411_H0DN_CONTRACT` (l. 408.060), `_V411_H0DN_TEXT` (l. 408.417)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0432.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0434.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0433.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
407795      import datetime as _dt411, hashlib as _h411, io as _io411, json as _j411, math as _m411, re as _re
407796      t_ = t_ if t_ is not None else _V411_H0DN_TEXT
407797      insumos_ = insumos_ if insumos_ is not None else _V411_H0DN_INSUMOS
407798      insumos_v410_ = insumos_v410_ if insumos_v410_ is not None else globals().get("_V410_H0DN_INSUMOS")
407799      v410_ = v410_ if v410_ is not None else {"veredito_h0dn": globals().get("veredito_h0dn"), "contrato": globals().get("_V410_H0DN_CONTRACT")}
407800      tol_ = float(c_["tolerancias"]["recalculo"]); tolK_ = float(c_["tolerancias"]["K"])
407801      sha_ = lambda b_: _h411.sha256(b_).hexdigest()
407802      raw_ = _v411_h0dn_decode(c_, insumos_, insumos_v410_)
407803      N_ = c_["nomes"]
407804      pinos_ = _j411.loads(raw_[N_["pinos"]].decode("utf-8"))
407805      emb_ = _j411.loads(raw_[N_["resultado"]].decode("utf-8")); er_ = emb_["resultado"]
407806      prereg_ = raw_[N_["pre_registro"]].decode("utf-8").replace("\r\n", "\n")
407807      mods_ = _v411_h0dn_carregar_codigo(raw_, c_)
407808      ab_ = mods_["abertura_v411"]; ve_ = mods_["veredito_v411"]; np_ = ab_.np
407809      # ---- c1 os pinos: cada insumo embutido == o pino de producao correspondente; o executor so' como texto; o sha256 dos proprios pinos == o do contrato; nada lido do disco sob a pasta vedada
407810      pmap_ = c_["pinos_por_campo"]
407811      p1_ = {campo_: {"nome": nome_, "sha256_ok": sha_(raw_[nome_]) == pinos_[campo_]["sha256"]} for campo_, nome_ in pmap_.items()}
407812      for arq_ in c_["ordem_dos_modulos"]:
407813          p1_["codigo:" + arq_] = {"nome": arq_, "sha256_ok": sha_(raw_[arq_]) == pinos_["codigo"][arq_]}
407814      exe_ = c_["executor"]
407815      p1_["codigo:" + exe_["nome"]] = {"nome": exe_["nome"], "so_como_texto": True, "sha256_ok": pinos_["codigo"].get(exe_["nome"]) == exe_["sha256"]}
407816      _nrm = lambda p__: str(p__).replace("/", "\\").lower().rstrip("\\")
407817      vedada_ = _nrm(c_["pasta_vedada"])
407818      sob_vedada_ = sorted({p__ for p__ in (tocados_ or []) if _nrm(p__).startswith(vedada_)})
407819      c1_ok_ = (all(v_["sha256_ok"] for v_ in p1_.values()) and len(p1_) == len(pmap_) + len(c_["ordem_dos_modulos"]) + 1 and sha_(raw_[N_["pinos"]]) == c_["insumos"][N_["pinos"]]["sha256"]
407820                and tocados_ is not None and not sob_vedada_)
407821      # ---- c2 o pre-registro: o sha256 do pino; o estado TEXTO_FINAL_PARA_SELAR__NADA_ABERTO; cita o sha256 do literal dos vereditos
407822      c2_ok_ = (sha_(raw_[N_["pre_registro"]]) == pinos_["pre_registro"]["sha256"] and ("`" + c_["estado_do_pre_registro"] + "`") in prereg_.split("\n## 1.")[0]
407823                and sha_(raw_[N_["ramos"]]) in prereg_ and sha_(raw_[N_["ramos"]]) == pinos_["ramos"]["sha256"])
407824      # ---- c3 a ordem dos atos, lida dos recibos embutidos
407825      pub_ = _j411.loads(raw_[N_["recibo_publicacao"]].decode("utf-8")); pubr_ = _j411.loads(raw_[N_["recibo_publicacao_resultado"]].decode("utf-8"))
407826      pv_ = _j411.loads(raw_[N_["pre_voo"]].decode("utf-8")); rab_ = _j411.loads(raw_[N_["recibo_abertura"]].decode("utf-8"))
407827      _ts = lambda s_: _dt411.datetime.fromisoformat(str(s_).replace("Z", "+00:00"))
407828      _push = lambda r_: [p__ for p__ in ((r_.get("github") or {}).get("push") or []) if p__.get("after") == r_.get("commit") and p__.get("ref") == "refs/heads/main"]
407829      pp_, pr_ = _push(pub_), _push(pubr_)
407830      atos_ = {"commit_do_pre_registro": pub_.get("commit"), "push_do_pre_registro_utc": pp_[0]["timestamp"] if pp_ else None, "inicio_da_abertura_utc": rab_.get("inicio_utc"), "fim_da_abertura_utc": rab_.get("fim_utc"),
407831               "commit_do_resultado": pubr_.get("commit"), "push_do_resultado_utc": pr_[0]["timestamp"] if pr_ else None, "commit_do_pre_voo": pv_.get("commit"), "repositorio": pub_.get("repositorio")}
407832      n_conf_ = sum(1 for v_ in (pv_.get("arquivos_pinados_publicos") or {}).values() if v_.get("confere") is True)
407833      n_falha_ = sum(1 for v_ in (pv_.get("arquivos_pinados_publicos") or {}).values() if v_.get("confere") is False)
407834      try:
407835          ordem_ok_ = bool(pp_ and pr_ and _ts(atos_["push_do_pre_registro_utc"]) < _ts(atos_["inicio_da_abertura_utc"]) < _ts(atos_["push_do_resultado_utc"]))
407836      except Exception:   # noqa: BLE001
407837          ordem_ok_ = False
407838      c3_ok_ = (ordem_ok_ and pv_.get("commit") == pub_.get("commit") and pv_.get("commit") == rab_.get("commit_publico") and n_conf_ == int(c_["n_pinados_do_pre_voo"]) and n_falha_ == 0
407839                and rab_.get("rc") == 0 and (rab_.get("saida") or {}).get("sha256") == sha_(raw_[N_["resultado"]]) and rab_.get("saida_confere_com_o_sha256_ao_lado") is True
407840                and (rab_.get("pre_voo") or {}).get("sha256") == sha_(raw_[N_["pre_voo"]]) and (rab_.get("ordem_do_operador") or {}).get("sha256") == c_["fala_da_ordem_de_abrir"]["sha256"]
407841                and (pubr_.get("resultado") or {}).get("sha256_raw") == sha_(raw_[N_["resultado"]]) and pubr_.get("commit_anterior") == pub_.get("commit")
407842                and (pv_.get("chaves_do_manifesto") or {}).get("pinos_de_producao") == sha_(raw_[N_["pinos"]]) and (pv_.get("chaves_do_manifesto") or {}).get("texto_final") == sha_(raw_[N_["pre_registro"]]))
407843      # ---- c4 a integridade de desenho (o modulo pinado, sobre os insumos embutidos)
407844      rede_ = ab_.carregar_rede(raw_[N_["rede"]]); cong_ = ab_.carregar_congelado(raw_[N_["congelado"]]); s0_ = ab_.carregar_s0(raw_[N_["s0"]]); bg_ = ab_.carregar_bg(raw_[N_["bg"]])
407845      ramos_ = _j411.loads(raw_[N_["ramos"]].decode("utf-8"))
407846      try:
407847          integ_ = ab_.conferir_integridade(rede_, cong_, s0_, bg_, ramos_); c4_ok_ = isinstance(integ_, dict) and integ_.get("model_names") == list(c_["modelos"])
407848      except ValueError as e_:
407849          integ_ = {"erro": str(e_)[:200]}; c4_ok_ = False
407850      # ---- c5 o portao 1 recalculado (alvos lidos do README embutido pelo proprio modulo; a impressao digital do pino)
407851      alvos_ = ab_.ler_alvos_readme(raw_[N_["readme"]], pinos_["readme"]["sha256"]); alvos_["fp"] = float(pinos_["alvo_fp"])
407852      y_ = np_.load(_io411.BytesIO(raw_[N_["vetor"]]), allow_pickle=False)[pinos_["vetor"]["chave"]]
407853      res_ = _v411_h0dn_json(ab_.abrir(y_, rede_, cong_, s0_, bg_, alvos_, ramos_, emenda=pinos_["emenda"]))
407854      p1r_ = res_.get("portao_1") or {}
407855      c5_ok_ = (res_.get("portao_1_ok") is True and (p1r_.get("1b") or {}).get("reproduz") is True and (p1r_.get("1d") or {}).get("ok") is True and (p1r_.get("1c") or {}).get("ok") is True
407856                and all(emb_["alvos"].get(k_) == alvos_.get(k_) for k_ in ("H0", "sig", "chi2", "ndof", "fp", "sha256")) and pinos_["vetor"].get("convencao") == c_["convencao_do_vetor"])
407857      # ---- c6 o recalculo e' o resultado da abertura (t, z_null, z_tgl dos dois modelos, a norma do suporte e D_s0 a 1e-9; ramo, desfecho e cabeca identicos nas duas linhas)
407858      est_r_, est_e_ = res_.get("estatistica") or {}, er_.get("estatistica") or {}
407859      c6_num_ = {k_: _v411_h0dn_compara(est_r_.get(k_), est_e_.get(k_), tol_) for k_ in ("t", "z_null", "z_tgl", "support_l2", "D_s0")}
407860      lin_ = lambda r_, k_: {x_: (r_.get(k_) or {}).get(x_) for x_ in ("ramo", "outcome", "cabeca", "modelo")}
407861      c6_ok_ = (all(v_[0] for v_ in c6_num_.values()) and len(est_r_.get("z_null") or []) == 2 and lin_(res_, "veredito") == lin_(er_, "veredito")
407862                and lin_(res_, "linha_ao_lado_cefeidas_livres") == lin_(er_, "linha_ao_lado_cefeidas_livres"))
407863      zn_, zt_, D_ = list(est_r_.get("z_null") or [None, None]), list(est_r_.get("z_tgl") or [None, None]), list(est_r_.get("D_s0") or [None, None])
407864      # ---- c12 a guarda de finitude (antes de ler o veredito): os Z do recalculo sao finitos; controles negativos com NaN e infinito sao RECUSADOS; a funcao pinada com NaN cairia calada num ramo (a razao da guarda)
407865      def _recusa_(a_, b_):
407866          try:
407867              _v411_h0dn_guarda_finitude(a_, b_); return False
407868          except ValueError:
407869              return True
407870      try:
407871          finito_ = _v411_h0dn_guarda_finitude(zn_, zt_)
407872      except ValueError:
407873          finito_ = False
407874      ctl12_ = {"nan_no_z_null": _recusa_(float("nan"), 0.0), "inf_no_z_tgl": _recusa_(1.0, float("inf")), "menos_inf_no_z_null": _recusa_(float("-inf"), 0.0), "nan_na_lista": _recusa_([1.0, float("nan")], [0.0, 0.0]),
407875                "texto_no_lugar_do_numero": _recusa_("6.1", 0.0)}
407876      nan_calado_ = ve_.veredito_h0dn_v411(float("nan"), 0.0, float(D_[0] if D_[0] is not None else 6.0), True, ramos_)
407877      c12_ok_ = bool(finito_ is True and all(ctl12_.values()) and nan_calado_[2] != 1 and sha_(raw_["veredito_v411.py"]) == pinos_["codigo"]["veredito_v411.py"])
407878      # ---- c7 o primario: o ramo e a cabeca (montada aqui das PARTES do literal, com n = parte inteira de Z contra o nulo, por conta propria)
407879      V_ = ramos_["vereditos"]
407880      n_ = int(_m411.floor(float(zn_[0]))) if finito_ else None
407881      cab_montada_ = ("".join(V_["leitura_partes"]) % n_) if n_ is not None else None
407882      v0_ = res_.get("veredito") or {}; v1_ = res_.get("linha_ao_lado_cefeidas_livres") or {}
407883      c7_ok_ = (finito_ is True and v0_.get("ramo") == c_["esperado_do_resultado"]["ramo_primario"] == (er_.get("veredito") or {}).get("ramo") and v0_.get("cabeca") == cab_montada_
407884                and v0_.get("cabeca") == (er_.get("veredito") or {}).get("cabeca") and v0_.get("modelo") == c_["modelos"][0] and v0_.get("outcome") == "NOT_FALSIFIED"
407885                and float(zn_[0]) >= float(ramos_["limiar"]) and abs(float(zt_[0])) <= float(ramos_["compat_95"]))
407886      # ---- c9 os estresses e a coerencia recalculados == os do resultado (a 1e-9): (i) tau e os dois Z; (ii) as tres ancoras; (iii) B = 0,02 e 0,05; os oito pares de coerencia
407887      c9_est_ = _v411_h0dn_compara(res_.get("estresse"), er_.get("estresse"), tol_)
407888      c9_coe_ = _v411_h0dn_compara(res_.get("coerencia"), er_.get("coerencia"), tol_)
407889      c9_dec_ = _v411_h0dn_compara(res_.get("decomposicao"), er_.get("decomposicao"), tol_)
407890      est_ = res_.get("estresse") or {}
407891      c9_ok_ = (c9_est_[0] and c9_coe_[0] and c9_dec_[0] and len(res_.get("coerencia") or {}) == int(c_["n_pares_de_coerencia"])
407892                and set(((est_.get("ii_ancora_unica") or {}).get("ancoras") or {})) == set(c_["ancoras"]) and all(("b_%g" % b_) in (est_.get("iii_vies_por_hospedeira") or {}) for b_ in c_["grade_B"])
407893                and isinstance((est_.get("i_tau_por_linha") or {}).get("tau_hat"), float))
407894      # ---- c10 a lei: K e log10 K de beta em runtime, com Omega_m, Omega_r e z* do BG1 embutido; iguais ao logK do estimador S0 e ao K do registro da v410 deste rito
407895      lei_ = bg_["law"]; Om_ = float(lei_["frozen_Omega_m"]); Or_ = float(lei_["frozen_Omega_r"]); zs_ = float(lei_["z_star"])
407896      E_ = _m411.sqrt(1.0 + Om_ * ((1.0 + zs_) ** 3 - 1.0) + Or_ * ((1.0 + zs_) ** 4 - 1.0)); K_ = E_ ** (2.0 * beta_ / 3.0); logK_ = _m411.log10(K_)
407897      v410v_ = ((core_.get("h0dn_bg1_v410") or {}).get("values") or {})
407898      c10_ok_ = (0.0 < beta_ < 1.0 and abs(logK_ - float(s0_["logK"])) < tolK_ and abs(logK_ - float(bg_["logK"])) < tolK_ and abs(K_ - float(bg_["K"])) < tolK_
407899                 and isinstance(v410v_.get("K"), (int, float)) and abs(K_ - float(v410v_["K"])) < tolK_ and isinstance(v410v_.get("log10K"), (int, float)) and abs(logK_ - float(v410v_["log10K"])) < tolK_ and lei_["form"] == c_["lei"]["form"])
407900      km_ = {"H0_fundo": float(bg_["H0"]), "previsao_de_K_para_o_local": float(bg_["H0"]) * K_, "lido_primario": float(bg_["H0"]) * 10 ** float((est_r_.get("t") or [0, 0])[0]),
407901             "lido_cefeidas_livres": float(bg_["H0"]) * 10 ** float((est_r_.get("t") or [0, 0])[1]), "publicado_pela_colaboracao": float(alvos_["H0"]), "desvio_publicado": float(alvos_["sig"])}
407902      # ---- c11 a emenda as claras: (a) a funcao CONGELADA da v410 (a do um.py) com os Z observados e o vetor fora do suporte devolve o ramo 1 antigo; (b) o literal da v411 so' difere do da v410 pelas insercoes da marca;
407903      #      (c) nos vetores deterministicos da v410, com o portao 1 passando, a funcao da v411 devolve os mesmos ramos 2 a 6 que a da v410
407904      f410_, c410_ = v410_.get("veredito_h0dn"), v410_.get("contrato") or {}
407905      r410_ = c410_.get("ramos") or {}
407906      c11_ = {}
407907      try:
407908          a1_ = f410_(zn_[0], zt_[0], D_[0], False, False, r410_); a2_ = f410_(zn_[0], zt_[0], D_[0], True, False, r410_); a3_ = f410_(zn_[0], zt_[0], D_[0], False, True, r410_)
407909          c11_["a"] = {"as_duas_clausulas": list(a1_), "so_fora_do_suporte": list(a2_), "so_covariancia_aberta": list(a3_), "ok": a1_[2] == a2_[2] == a3_[2] == 1}
407910          marcas_ = list(c_["marcas_da_emenda"])
407911          def _sem_marca_(s_):
407912              for mk_ in marcas_:
407913                  s_ = s_.replace(mk_, "")
407914              return s_
407915          def _folhas_(x_, cam_=""):
407916              if isinstance(x_, dict):
407917                  return [f__ for k_ in sorted(x_) for f__ in _folhas_(x_[k_], cam_ + "/" + k_)]
407918              if isinstance(x_, (list, tuple)):   # (o contrato da v410 traz tuplas; o literal da v411, listas: a forma e' a mesma)
407919                  return [f__ for i_, y__ in enumerate(x_) for f__ in _folhas_(y__, cam_ + "[%d]" % i_)]
407920              return [(cam_, x_)]
407921          f11_, f10_ = _folhas_(ramos_), _folhas_(r410_)
407922          mud_ = [c__ for (c__, x_), (c2__, y__) in zip(f11_, f10_) if x_ != y__]
407923          ok_b_ = ([c__ for c__, _ in f11_] == [c__ for c__, _ in f10_] and all((x_ == y__) if not isinstance(x_, str) else (_sem_marca_(x_) == y__) for (_, x_), (_, y__) in zip(f11_, f10_))
407924                   and len(mud_) >= 1 and all(isinstance(dict(f11_)[c__], str) for c__ in mud_))
407925          c11_["b"] = {"folhas": len(f11_), "folhas_que_mudam": mud_, "ok": bool(ok_b_)}
407926          Dp_ = {m_: float(cong_["logK"]) / float(cong_["sd_null"][i_]) for i_, m_ in enumerate(cong_["model_names"])}
407927          vt_ = []
407928          for v_ in c410_.get("vetores_c6") or []:
407929              if not (v_.get("fechada") and v_.get("suporte")):
407930                  continue
407931              Dv_ = Dp_[v_["D_de"]] if isinstance(v_.get("D_de"), str) else float(v_["D"])
407932              zn_v_ = Dp_[v_["z_null_de"]] * float(v_.get("z_null_fator", 1.0)) + float(v_.get("z_null_mais", 0.0)) if isinstance(v_.get("z_null_de"), str) else float(v_["z_null"])
407933              zt_v_ = Dp_[v_["z_tgl_de"]] * float(v_.get("z_tgl_fator", 1.0)) + float(v_.get("z_tgl_mais", 0.0)) if isinstance(v_.get("z_tgl_de"), str) else float(v_["z_tgl"])
407934              o_ = f410_(zn_v_, zt_v_, Dv_, True, True, r410_); n__ = ve_.veredito_h0dn_v411(zn_v_, zt_v_, Dv_, True, ramos_)
407935              vt_.append({"nome": v_["nome"], "ramo_v410": o_[2], "ramo_v411": n__[2], "outcome_v410": o_[1], "outcome_v411": n__[1], "ok": o_[2] == n__[2] and o_[1] == n__[1] and _sem_marca_(n__[0]) == o_[0]})
407936          c11_["c"] = {"vetores": vt_, "ramos": sorted({x_["ramo_v411"] for x_ in vt_}), "ok": bool(vt_) and all(x_["ok"] for x_ in vt_) and sorted({x_["ramo_v411"] for x_ in vt_}) == [2, 3, 4, 5, 6]}
407937          c11_ok_ = c11_["a"]["ok"] and c11_["b"]["ok"] and c11_["c"]["ok"]
407938      except Exception as e_:   # noqa: BLE001
407939          c11_["erro"] = repr(e_)[:200]; c11_ok_ = False
407940      # ---- c8 a linha ao lado: as Cefeidas livres no ramo do resultado; as duas linhas nos values; e no veredito de maquina (os trechos PRIMARY_ e BESIDE_FREE_CEPHEIDS_)
407941      faixa_ = V_["faixas"][0] if abs(float(zt_[0])) <= 1.0 else (V_["faixas"][1] if abs(float(zt_[0])) <= 3.0 else V_["faixas"][2]) if finito_ else None
407942      meio_ = c_["veredito_meio_molde"]
407943      if finito_:
407944          meio_ = (meio_.replace("<n>", str(n_)).replace(c_["marcador_da_faixa"], c_["prefixo_da_faixa"] + faixa_).replace(   # (decisao (a) da gerencia, 12/11: K_LAW_ + a faixa LIDA do literal)
407945  "BRANCH_4", "BRANCH_%d" % int(v0_.get("ramo") or 0)).replace("BRANCH_6", "BRANCH_%d" % int(v1_.get("ramo") or 0))
407946                   .replace("BESIDE_FREE_CEPHEIDS_BELOW_5SIGMA", "BESIDE_FREE_CEPHEIDS_" + ("BELOW_5SIGMA" if float(zn_[1]) < float(ramos_["limiar"]) else "AT_OR_ABOVE_5SIGMA"))
407947                   .replace("OUTCOME_NOT_FALSIFIED", "OUTCOME_" + str(v0_.get("outcome"))))
407948      veredito_ = c_["veredito_ok_prefixo"] + meio_ + c_["veredito_sufixo"]
407949      c8_ok_ = (v1_.get("ramo") == c_["esperado_do_resultado"]["ramo_cefeidas_livres"] == (er_.get("linha_ao_lado_cefeidas_livres") or {}).get("ramo") and v1_.get("modelo") == c_["modelos"][1]
407950                and float(zn_[1]) < float(ramos_["limiar"]) and "PRIMARY_" in veredito_ and "BESIDE_FREE_CEPHEIDS_" in veredito_ and "<" not in veredito_ and (finito_ is True and (c_["prefixo_da_faixa"] + faixa_) in veredito_) and v1_.get("rotulo") == "LINHA AO LADO, NAO E VEREDITO")
407951      # ---- c13 o esperado pelos agregados: o arquivo embutido tem o sha256 do contrato; o registro RELATA, linha a linha, o esperado e o observado (relato, nao portao)
407952      esp_ = _j411.loads(raw_[N_["esperado"]].decode("utf-8"))
407953      anc_ = (est_.get("ii_ancora_unica") or {}).get("ancoras") or {}
407954      obs_ = {"primario_publicado_13_fora": (zn_[0], zt_[0]), "cefeidas_livres_13_fora": (zn_[1], zt_[1])}
407955      for a_ in c_["ancoras"]:
407956          obs_["ancora_unica_%s_publicado" % a_] = ((anc_.get(a_) or {}).get("z_null") or [None])[0], ((anc_.get(a_) or {}).get("z_tgl") or [None])[0]
407957      relato_ = [{"linha": k_, "z_nulo_esperado": v_.get("z_nulo_esperado"), "z_nulo_observado": obs_.get(k_, (None, None))[0], "z_K_esperado": v_.get("z_K_esperado"), "z_K_observado": obs_.get(k_, (None, None))[1],
407958                  "prob_z_nulo_ge_5_dado_o_publicado": v_.get("prob_z_nulo_ge_5_dado_o_publicado")} for k_, v_ in (esp_.get("linhas") or {}).items()]
407959      c13_ok_ = (sha_(raw_[N_["esperado"]]) == c_["insumos"][N_["esperado"]]["sha256"] and len(relato_) == len(c_["ancoras"]) + 2
407960                 and all(isinstance(r__["z_nulo_observado"], float) and isinstance(r__["z_nulo_esperado"], float) for r__ in relato_))
407961      # ---- c14 o gate; c15 a escada
407962      gate_ = ((core_.get("qg_closure") or {}).get("gate") or {}).get("verdict")
407963      c14_ok_ = isinstance(gate_, str) and gate_ == c_["baseline"]["gate_verdict"]
407964      # (aditivo da gerencia c1, 12/11; achado da custodia) DENTRO da c14, sem mudar o numero de checagens: o rotulo SELADO da v387 (o trecho do veredito de three_stress_tests_v387 LIDO do core, nunca digitado)
407965      # traz P2_NOT_DETERMINED e fica como registro; a leitura nova do P2 vai AO LADO, no campo novo p2_ao_lado_da_v387; montar o campo nao altera o veredito selado
407966      p2c_ = c_.get("p2_ao_lado") or {}
407967      v387_antes_ = str((core_.get(p2c_.get("registro") or "") or {}).get("verdict") or "")
407968      seg387_ = [s__ for s__ in v387_antes_.split("__") if p2c_.get("token_selado") and p2c_["token_selado"] in s__]
407969      rot2_ = str(p2c_.get("rotulo") or "")
407970      if "<n>" in rot2_:
407971          rot2_ = rot2_.replace("<n>", str(n_)) if n_ is not None else ""
407972      p2_ = {"rotulo": rot2_ or None, "rotulo_e_proposta": bool(p2c_.get("rotulo_e_proposta")), "rotulo_de": p2c_.get("rotulo_de"), "rotulo_selado_da_v387": seg387_[0] if len(seg387_) == 1 else None,
407973             "registro_selado": p2c_.get("registro"), "canal": p2c_.get("canal"), "nota": p2c_.get("nota")}
407974      v387_depois_ = str((core_.get(p2c_.get("registro") or "") or {}).get("verdict") or "")
407975      c14_p2_ = {"token_no_rotulo_selado": bool(len(seg387_) == 1), "veredito_selado_igual_depois": v387_depois_ == v387_antes_ and bool(v387_antes_), "rotulo_novo_sem_o_token": bool(rot2_) and p2c_.get("token_selado", "") not in rot2_}
407976      c14_p2_["ok"] = bool(p2c_) and all(c14_p2_.values())
407977      c14_ok_ = c14_ok_ and c14_p2_["ok"]
407978      lad_ = core_.get("external_ladder") or {}
407979      c15_ok_ = (int(lad_.get("n_theorems_expected") or -1) == int(c_["baseline"]["escada"]) and int(lad_.get("n_theorems_clean") or -1) == int(c_["baseline"]["escada"]))
407980      # ---- c16 as duas guardas de texto (P18 e frases) sobre o texto do registro e o veredito de maquina
407981      txt_json_ = _j411.dumps(t_, ensure_ascii=False)
407982      p18_ = list(_v392_guarda_texto(txt_json_)) + list(_v392_guarda_texto(veredito_))
407983      fr_ = list(_v411_guarda_frases(txt_json_)) + [v__ for v__ in _v411_guarda_frases(veredito_) if not v__[0].startswith("F67_")]
407984      toks_ = [t__ for t__ in ("".join(p__) for p__ in c_["tokens_proibidos_partes"]) if t__ in veredito_ or t__ in txt_json_]   # (montados aqui: o contrato os traz em partes)
407985      exc16_ = {}
407986      if n_ is not None:   # (decisao (c)) a excecao ESTREITA da P18 para a cabeca: a exata e' retirada; com um caractere trocado NAO e' retirada e a P18 recusa
407987          _cab16_ = "".join(V_["leitura_partes"]) % n_; _troc16_ = _cab16_[:-1] + ("X" if _cab16_[-1] != "X" else "Y")
407988          exc16_ = {"exata_retirada": not _v411_p18_sem_cabeca("a cabeca do teste: " + _cab16_, ramos_, n_), "trocada_recusada": bool(_v411_p18_sem_cabeca("a cabeca do teste: " + _troc16_, ramos_, n_)),
407989                    "crua_recusada": bool(_v392_guarda_texto("a cabeca do teste: " + _cab16_))}
407990      c16_ok_ = not p18_ and not fr_ and not toks_ and bool(exc16_) and all(exc16_.values())
407991      # ---- as ressalvas (secao 8) e o que o teste nao decide (secao 6), LIDOS do pre-registro embutido
407992      s8_ = _v411_h0dn_secao(prereg_, 8)
407993      ressalvas_ = [" ".join(x_.split()) for x_ in _re.findall(r"^\d\. (.+?)(?=\n\d\. |\n\n|\Z)", s8_, _re.M | _re.S)]
407994      s6_ = _v411_h0dn_secao(prereg_, 6)
407995      m6_ = _re.search(r"\*\*O que o teste n[ãa]o decide\.\*\*\n\n(.*?)(?=\n\n|\Z)", s6_, _re.S)
407996      nao_decide_itens_ = [x_.strip() for x_ in _re.findall(r"^- (.+)$", m6_.group(1) if m6_ else "", _re.M)]
407997      checks_ = [
407998          ("c1", c1_ok_), ("c2", c2_ok_), ("c3", c3_ok_), ("c4", c4_ok_), ("c5", c5_ok_), ("c6", c6_ok_), ("c7", c7_ok_), ("c8", c8_ok_), ("c9", c9_ok_), ("c10", c10_ok_), ("c11", c11_ok_), ("c12", c12_ok_),
407999          ("c13", c13_ok_), ("c14", c14_ok_), ("c15", c15_ok_), ("c16", c16_ok_)]
408000      checks_ = [{"id": k_, "descricao": c_["checagens"][k_], "ok": bool(v_)} for k_, v_ in checks_]
408001      values_ = {"beta": beta_, "K": K_, "log10K": logK_, "E_zstar": E_, "z_star": zs_, "Omega_m": Om_, "Omega_r": Or_, "lei_em_km_s_Mpc": km_,
408002                 "primario": {"modelo": c_["modelos"][0], "rotulo": "o primario, sob o modelo de erros publicado", "t": (est_r_.get("t") or [None])[0], "z_null": zn_[0], "z_tgl": zt_[0], "D": D_[0],
408003                              "p_unilateral": (0.5 * _m411.erfc(float(zn_[0]) / _m411.sqrt(2.0))) if finito_ else None, "ramo": v0_.get("ramo"), "outcome": v0_.get("outcome"), "cabeca_do_teste": v0_.get("cabeca")},
408004                 "cefeidas_livres": {"modelo": c_["modelos"][1], "rotulo": "LINHA AO LADO, NAO E VEREDITO (no mesmo item)", "t": (est_r_.get("t") or [None, None])[1], "z_null": zn_[1], "z_tgl": zt_[1], "D": D_[1],
408005                                     "ramo": v1_.get("ramo"), "outcome": v1_.get("outcome"), "cabeca": v1_.get("cabeca")},
408006                 "support_l2": est_r_.get("support_l2"), "support_max_abs": est_r_.get("support_max_abs"), "portao_1": p1r_, "estresse": res_.get("estresse"), "coerencia": res_.get("coerencia"),
408007                 "decomposicao_conferencias": (res_.get("decomposicao") or {}).get("conferencias"), "esperado_pelos_agregados": relato_, "atos": atos_, "n_pinados_do_pre_voo_conferidos": n_conf_,
408008                 "pinos": p1_, "c6_max_dif": {k_: v_[1] for k_, v_ in c6_num_.items()}, "c9_max_dif": {"estresse": c9_est_[1], "coerencia": c9_coe_[1], "decomposicao": c9_dec_[1]},
408009                 "c6_divergencias": {k_: v_[2][:3] for k_, v_ in c6_num_.items() if v_[2]}, "c9_divergencias": (c9_est_[2] + c9_coe_[2] + c9_dec_[2])[:6],
408010                 "a_emenda_as_claras": c11_, "guarda_de_finitude": {"z_finitos": finito_ is True, "controles_negativos_recusados": ctl12_, "a_funcao_pinada_com_nan_cairia_no_ramo": nan_calado_[2]},
408011                 "ressalvas_secao8": ressalvas_, "n_ressalvas": len(ressalvas_), "nao_decide_secao6_n_itens": len(nao_decide_itens_), "nao_decide_secao6_sha256": sha_(s6_.encode("utf-8")),
408012                 "excecao_p18_da_cabeca": exc16_, "gate_verdict": gate_, "escada": lad_.get("n_theorems_expected"), "p18_violacoes": p18_[:5], "frases_violacoes": fr_[:5], "tokens_no_texto": toks_,
408013                 "caminhos_tocados": sorted({str(p__) for p__ in (tocados_ or [])})[:40], "n_caminhos_tocados": len(set(tocados_ or [])), "sob_pasta_vedada": sob_vedada_,
408014                 "veredito_montado": veredito_, "integridade_modelos": integ_.get("model_names") if isinstance(integ_, dict) else None, "pre_registro_estado": c_["estado_do_pre_registro"],
408015                 "p2_ao_lado_da_v387": p2_, "c14_inclui_o_p2_da_v387": c14_p2_}
408016      return {"passed": all(x_["ok"] for x_ in checks_) and len(ressalvas_) == 7, "n_checks": len(checks_), "checks": checks_, "values": values_, "veredito": veredito_}
408017  
408018  
408019  _V411_H0DN_RECUSA = "TGL_H0DN_BG1_V411__REFUSED_%s__GATE_UNMOVED"
408020  
408021  
408022  def h0dn_bg1_v411(core):
408023      """v411 -- H0DN x BG1 ABERTO (D169; a ordem do operador de 12/11/2026, citada por data e sha16 48612e7f3c9004f2, nao transcrita): o resultado da abertura, RECALCULADO neste rito a
408024      partir dos bytes embutidos, lido no PONTO REAL do main, LOGO DEPOIS do bloco da v410. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. Retrodicao sem ajuste, com emenda posterior a guarda;
408025      teste nao cego; provado e' validade, nao creditacao; o primario nunca aparece sem a linha das Cefeidas livres."""
408026      c_ = _V411_H0DN_CONTRACT; t_ = _V411_H0DN_TEXT
408027      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
408028      out_ = {"all_verified": False, "runtime_executed": False, "does_not_gate_core": True, "observed_vector_read": True, "opened_once": True, "estatuto": t_["estatuto"], "scope": t_["escopo"], "limites": t_["limites"],
408029              "diz": t_["diz"], "nao_diz": t_["nao_diz"], "o_que_o_teste_nao_decide": t_["nao_decide"], "ressalvas_da_gerencia": t_["ressalvas"], "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_,
408030              "lei": dict(c_["lei"]), "modelos": list(c_["modelos"]), "n_checks_esperadas": c_["n_checks"], "insumos_pinados": {k_: {"sha256": v_["sha256"], "bytes": v_["bytes"], "rel": v_["rel"]} for k_, v_ in c_["insumos"].items()},
408031              "citados_nao_embutidos": list(c_["citados"]), "contratos_de_registro_fora_da_escada": list(c_["contratos_de_registro_fora_da_escada"]), "p2_ao_lado_da_v387": None}
408032      out_.update(t_["extras"])
408033      if not beta_ok_:
408034          out_["verdict"] = _V411_H0DN_RECUSA % "BETA_IS_NOT_ALPHA_SQRT_E"
408035      else:
408036          try:
408037              tocados_, restaura_ = _v410_h0dn_vigia_arquivos()   # (o veto herdado, MEDIDO) todo caminho tocado pela mecanica e' registrado; a c1 recusa se tocar a pasta do Kimi
408038              try:
408039                  mec_ = v411_h0dn_mechanics(beta_rt_, core, c_, t_, None, None, tocados_)
408040              finally:
408041                  restaura_()
408042              v_ = mec_["values"]
408043              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=v_, all_verified=bool(mec_["passed"] and mec_["n_checks"] == c_["n_checks"]))
408044              out_["cabeca_do_teste"] = v_["primario"]["cabeca_do_teste"]
408045              out_["outcome"] = v_["primario"]["outcome"]
408046              out_["linha_ao_lado_cefeidas_livres"] = dict(v_["cefeidas_livres"])
408047              out_["ressalvas_secao8"] = list(v_["ressalvas_secao8"])
408048              out_["verdict"] = (mec_["veredito"] if out_["all_verified"] else _V411_H0DN_RECUSA % "MECHANICS_CHECK_FAILED")
408049              _r2_ = v_["primario"].get("ramo")   # (o P2 ao lado so' quando o registro passa e o ramo primario recalculado e' o do molde do veredito: o BRANCH_ do primario, lido do contrato)
408050              if out_["all_verified"] and _r2_ == c_["esperado_do_resultado"]["ramo_primario"] and ("BRANCH_%s__" % _r2_) in c_["veredito_meio_molde"].split("BESIDE_")[0]:
408051                  out_["p2_ao_lado_da_v387"] = dict(v_["p2_ao_lado_da_v387"])
408052          except Exception as e_:   # noqa: BLE001
408053              out_.update(runtime_executed=True, error=repr(e_)[:300])
408054              out_["verdict"] = _V411_H0DN_RECUSA % "RUNTIME_ERROR"
408055      core["h0dn_bg1_v411"] = out_
408056      return out_
408057  
408058  
408059  # ---- v411: o contrato, o texto e os insumos do registro (derivados dos arquivos pinados e do core da v410 selada), as fontes, as falas e os specs
408060  _V411_H0DN_CONTRACT = {'registro': 'h0dn_bg1_v411',
408061   'tag': 'TGL_H0DN_BG1_V411',
408062   'n_checks': 16,
408063   'checagens': {'c1': 'os pinos: cada insumo embutido tem o sha256 do pino correspondente de `PINOS_DE_PRODUCAO.json` (os 8 insumos e os 3 módulos de '
408064                       'código embutidos; o do executor só como texto), e o sha256 dos próprios pinos é o do contrato',
408065                 'c2': 'o pré-registro embutido tem o sha256 do pino, traz o estado `TEXTO_FINAL_PARA_SELAR__NADA_ABERTO` e cita o sha256 do literal '
408066                       'dos vereditos',
408067                 'c3': 'a ordem dos atos, lida dos recibos embutidos: push do pré-registro < início da abertura < push do resultado; o commit do '
408068                       'pré-voo é o do recibo da custódia; os 13 arquivos pinados do pré-voo conferem; a abertura teve código 0 e o sha256 da saída no '
408069                       'recibo é o do resultado embutido',
408070                 'c4': 'a integridade de desenho: `conferir_integridade` do módulo pinado passa sobre os insumos embutidos',
408071                 'c5': 'o portão 1 recalculado: reproduz o número local publicado pela colaboração (alvos lidos do README embutido pelo próprio '
408072                       'módulo) e a impressão digital',
408073                 'c6': 'o recálculo é o resultado da abertura: `t`, `z_null`, `z_tgl` dos dois modelos, a norma do suporte e `D_s0` a 1e-9; ramo, '
408074                       'desfecho e cabeça idênticos, nas duas linhas',
408075                 'c7': 'o primário: ramo 4, e a cabeça é a que o literal `RAMOS_V411.json` monta com n = parte inteira de Z contra o nulo (a checagem '
408076                       'monta a cabeça das partes do literal, por conta própria, e compara)',
408077                 'c8': 'a linha ao lado: Cefeidas livres no ramo 6; as duas linhas estão nos `values` e no veredito de máquina (os dois trechos '
408078                       '`PRIMARY_` e `BESIDE_FREE_CEPHEIDS_` presentes)',
408079                 'c9': 'os estresses e a coerência recalculados são os do resultado (a 1e-9): (i) τ estimado e os dois Z; (ii) as três âncoras; (iii) '
408080                       'B = 0,02 e 0,05; os oito pares de coerência',
408081                 'c10': 'a lei: K e log10 K recomputados de β em runtime, com os parâmetros do fundo lidos do BG1 embutido, iguais ao `logK` do '
408082                        'estimador S0 e ao K do registro da v410 (mesma tolerância da v410)',
408083                 'c11': 'a emenda às claras: (a) com os Z observados, a função CONGELADA da v410 (a do `um.py`), chamada com o vetor fora do suporte, '
408084                        'devolve o ramo 1 antigo: fica dito o desfecho que a regra antiga daria; (b) o literal da v411 só difere do da v410 pelas '
408085                        'inserções da marca (comparação de texto, por script); (c) nos vetores determinísticos da v410, com o portão 1 passando, a '
408086                        'função da v411 devolve os mesmos ramos 2 a 6 que a da v410',
408087                 'c12': 'a guarda de finitude: o invólucro do registro RECUSA Z não finito (controles negativos com NaN e infinito), sem tocar a '
408088                        'função pinada',
408089                 'c13': 'o esperado pelos agregados: o arquivo embutido tem o sha256 do contrato e o registro RELATA, linha a linha, o esperado e o '
408090                        'observado; é relato, não portão novo',
408091                 'c14': 'o veredito do gate IDÊNTICO ao da v410 (frozen)',
408092                 'c15': 'a escada exata, a da v410 (`external_ladder.n_theorems_expected` lido do core da base)',
408093                 'c16': 'as duas guardas de texto (P18 e frases) limpas sobre o texto do registro, com as regras novas da seção 4'},
408094   'mecanica': 'v411_h0dn_mechanics',
408095   'veredito_ok_prefixo': 'TGL_H0DN_BG1_V411__OPENED_ONCE_AFTER_PUBLIC_PREREGISTRATION__RECOMPUTED_IN_THE_RITE_FROM_PINNED_BYTES__',
408096   'veredito_meio_molde': 'PRIMARY_UNDER_THE_PUBLISHED_MODEL_<n>SIGMA_AGAINST_THE_NULL__<faixa de |Z contra K| lida do '
408097                          'literal>__BRANCH_4__BESIDE_FREE_CEPHEIDS_BELOW_5SIGMA__BRANCH_6__POST_GUARD_AMENDMENT__RETRODICTION_NOT_BLIND__ZERO_FREE_PARAMETERS__OUTCOME_NOT_FALSIFIED__PROVED_IS_VALIDITY_NOT_CREDITATION',
408098   'veredito_sufixo': '__GATE_UNMOVED',
408099   'veredito_recusa': 'TGL_H0DN_BG1_V411__REFUSED_%s__GATE_UNMOVED',
408100   'marcador_da_faixa': '<faixa de |Z contra K| lida do literal>',
408101   'prefixo_da_faixa': 'K_LAW_',
408102   'insumos': {'network.npz': {'sha256': '3dd073c3a74abf34ef3d80368456a2698e8405a52417057149a35a8a5a5a6832',
408103                               'bytes': 242793,
408104                               'rel': 'astra_bell_fock_tt_05nov\\h0dn_bg1_06nov\\network\\network.npz',
408105                               'papel': 'rede',
408106                               'reuso_v410': False},
408107               'estimator_frozen.npz': {'sha256': '059ef7b6f2c671406058fdb6e647c011851e5761da91784b4ce213e9abbe07b8',
408108                                        'bytes': 84677,
408109                                        'rel': 'astra_bell_fock_tt_05nov\\h0dn_bg1_06nov\\estimator_frozen.npz',
408110                                        'papel': 'congelado (reuso v410)',
408111                                        'reuso_v410': True},
408112               'estimador_s0_v411.npz': {'sha256': '6cc9a23c4aa7b9ffe4d925273d044ac007d3646506bc5d3d80160e1ee839a617',
408113                                         'bytes': 97563,
408114                                         'rel': 'h0dn_bg1_v411_emenda_11nov\\artefatos\\estimador_s0_v411.npz',
408115                                         'papel': 's0',
408116                                         'reuso_v410': False},
408117               'BG1.json': {'sha256': '87b475a05700ddc2074217761502e239d6f33b1ad74ff5a763e1b577b724f6ca',
408118                            'bytes': 13463,
408119                            'rel': 'astra_bell_fock_tt_05nov\\h0dn_bg1_06nov\\background\\BG1.json',
408120                            'papel': 'bg (reuso v410)',
408121                            'reuso_v410': True},
408122               'README.md': {'sha256': '42430070c8fcc86ec1cbaaa13724c57aa9c6c9e79ce235451d91ff08e439b899',
408123                             'bytes': 5896,
408124                             'rel': 'astra_bell_fock_tt_05nov\\h0dn_bg1_06nov\\network\\upstream\\h0_constrainer\\README.md',
408125                             'papel': 'readme da colaboração (alvos)',
408126                             'reuso_v410': False},
408127               'RAMOS_V411.json': {'sha256': '47624a41242869708b61ccbd4fc55d6af186846da1eec81661ccf12013cf4c43',
408128                                   'bytes': 1212,
408129                                   'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\RAMOS_V411.json',
408130                                   'papel': 'literal dos vereditos',
408131                                   'reuso_v410': False},
408132               'EMENDA_E_PRE_REGISTRO_V411.md': {'sha256': '06af740a8812a622a6bc0c7fbd252f4d824c1428c7b0c62e313ccd3ae75199c8',
408133                                                 'bytes': 35322,
408134                                                 'rel': 'h0dn_bg1_v411_emenda_11nov\\EMENDA_E_PRE_REGISTRO_V411.md',
408135                                                 'papel': 'pré-registro (texto final)',
408136                                                 'reuso_v410': False},
408137               'vetor_y255.npz': {'sha256': '536b07e222e57732dc1075880038d73845e61b0c53eadf9880041576141ff131',
408138                                  'bytes': 2318,
408139                                  'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\vetor_y255.npz',
408140                                  'papel': 'vetor',
408141                                  'reuso_v410': False},
408142               'estimator_v411.py': {'sha256': 'af3908441a4f0a8d38a77b1ac836bc6ee47ac07f3b6f77cb9ef8305f64682333',
408143                                     'bytes': 5493,
408144                                     'rel': 'h0dn_bg1_v411_emenda_11nov\\codigo\\estimator_v411.py',
408145                                     'papel': 'código: estimador',
408146                                     'reuso_v410': False},
408147               'veredito_v411.py': {'sha256': '4a33389a01067e80f2675e19529a0e2017b37e1c52064cfb2e4277b097a730e1',
408148                                    'bytes': 2818,
408149                                    'rel': 'h0dn_bg1_v411_emenda_11nov\\codigo\\veredito_v411.py',
408150                                    'papel': 'código: veredito',
408151                                    'reuso_v410': False},
408152               'abertura_v411.py': {'sha256': '287c61b08793ac633042ccf76fa3a53e06d25bb75bdbfa8b0ae1666436dbc693',
408153                                    'bytes': 33363,
408154                                    'rel': 'h0dn_bg1_v411_emenda_11nov\\codigo\\abertura_v411.py',
408155                                    'papel': 'código: abertura',
408156                                    'reuso_v410': False},
408157               'PINOS_DE_PRODUCAO.json': {'sha256': '95adfeea37e1c8f6100876082c1f3e021b3eb2f67f44fecaf403302ab66d9c9d',
408158                                          'bytes': 3162,
408159                                          'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\PINOS_DE_PRODUCAO.json',
408160                                          'papel': 'pinos de produção',
408161                                          'reuso_v410': False},
408162               'RESULTADO_DA_ABERTURA_V411.json': {'sha256': '573fbf87db2ccfe836e7672a3fd6b3bfc98d9fcb4d2ebce1d7cdb30d42abfbed',
408163                                                   'bytes': 51049,
408164                                                   'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\RESULTADO_DA_ABERTURA_V411.json',
408165                                                   'papel': 'resultado da abertura',
408166                                                   'reuso_v410': False},
408167               'PRE_VOO_DA_ABERTURA_V411.json': {'sha256': '3764f934cb1b0189516913a38b9cd7bb4d0d7c37a8c974f2b13d5661b1ac5087',
408168                                                 'bytes': 4515,
408169                                                 'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\PRE_VOO_DA_ABERTURA_V411.json',
408170                                                 'papel': 'pré-voo da abertura',
408171                                                 'reuso_v410': False},
408172               'RECIBO_DA_ABERTURA_V411.json': {'sha256': '57cc9a76ea83c40a52b2df1a8f4cc7c56eb226b2993441f17fe8ece9ec8ed2b9',
408173                                                'bytes': 1696,
408174                                                'rel': 'h0dn_bg1_v411_emenda_11nov\\producao\\RECIBO_DA_ABERTURA_V411.json',
408175                                                'papel': 'recibo da abertura',
408176                                                'reuso_v410': False},
408177               'ESPERADO_PELOS_AGREGADOS.json': {'sha256': '47302eec3c17752dc3e54dca1f5a28c26abe1d7eb250c6fd33cd167fbc62b872',
408178                                                 'bytes': 2840,
408179                                                 'rel': 'h0dn_bg1_v411_emenda_11nov\\artefatos\\ESPERADO_PELOS_AGREGADOS.json',
408180                                                 'papel': 'esperado pelos agregados',
408181                                                 'reuso_v410': False},
408182               'RECIBO_PUBLICACAO_20261112_074508.json': {'sha256': '78c0612a57f8c3c91cc53e13a6c8020eb5915a1dbfba5ab71d016c171930e938',
408183                                                          'bytes': 5541,
408184                                                          'rel': 'pre_registro_h0dn_publicacao_12nov\\RECIBO_PUBLICACAO_20261112_074508.json',
408185                                                          'papel': 'recibo da publicação do pré-registro (custódia)',
408186                                                          'reuso_v410': False},
408187               'RECIBO_PUBLICACAO_RESULTADO_20261112_075315.json': {'sha256': 'cc83f866896a32a956d87133ab4c2111ce56c4b4c0923990f082c64b84c60eb7',
408188                                                                    'bytes': 5685,
408189                                                                    'rel': 'pre_registro_h0dn_publicacao_12nov\\RECIBO_PUBLICACAO_RESULTADO_20261112_075315.json',
408190                                                                    'papel': 'recibo da publicação do resultado (custódia)',
408191                                                                    'reuso_v410': False}},
408192   'nomes': {'pinos': 'PINOS_DE_PRODUCAO.json',
408193             'resultado': 'RESULTADO_DA_ABERTURA_V411.json',
408194             'pre_registro': 'EMENDA_E_PRE_REGISTRO_V411.md',
408195             'rede': 'network.npz',
408196             'congelado': 'estimator_frozen.npz',
408197             's0': 'estimador_s0_v411.npz',
408198             'bg': 'BG1.json',
408199             'readme': 'README.md',
408200             'ramos': 'RAMOS_V411.json',
408201             'vetor': 'vetor_y255.npz',
408202             'recibo_publicacao': 'RECIBO_PUBLICACAO_20261112_074508.json',
408203             'recibo_publicacao_resultado': 'RECIBO_PUBLICACAO_RESULTADO_20261112_075315.json',
408204             'pre_voo': 'PRE_VOO_DA_ABERTURA_V411.json',
408205             'recibo_abertura': 'RECIBO_DA_ABERTURA_V411.json',
408206             'esperado': 'ESPERADO_PELOS_AGREGADOS.json'},
408207   'pinos_por_campo': {'rede': 'network.npz',
408208                       'congelado': 'estimator_frozen.npz',
408209                       's0': 'estimador_s0_v411.npz',
408210                       'bg': 'BG1.json',
408211                       'readme': 'README.md',
408212                       'ramos': 'RAMOS_V411.json',
408213                       'pre_registro': 'EMENDA_E_PRE_REGISTRO_V411.md',
408214                       'vetor': 'vetor_y255.npz'},
408215   'ordem_dos_modulos': ['estimator_v411.py', 'veredito_v411.py', 'abertura_v411.py'],
408216   'executor': {'nome': 'executar_abertura_v411.py',
408217                'sha256': '2e5837a7a3794dadefdc6ea812d6da0232e1f18cbc3c8e5a0d890ea48edc8655',
408218                'bytes': 9575,
408219                'so_como_texto': True},
408220   'citados': [{'rel': 'codigo\\executar_abertura_v411.py',
408221                'nome': 'executar_abertura_v411.py',
408222                'sha256': '2e5837a7a3794dadefdc6ea812d6da0232e1f18cbc3c8e5a0d890ea48edc8655',
408223                'bytes': 9575},
408224               {'rel': 'artefatos\\DIFF_veredito_v410_para_v411.txt',
408225                'nome': 'DIFF_veredito_v410_para_v411.txt',
408226                'sha256': 'a3025a1d3e6071d30850baa4304060ef439c9e90a4323568bfd00e9b8ce74580',
408227                'bytes': 1962},
408228               {'rel': 'artefatos\\PINOS.json',
408229                'nome': 'PINOS.json',
408230                'sha256': '793fd06b196e69447a9afe9b2e8c54e9f61ca7cb0def6905acb62f8284ca8cd9',
408231                'bytes': 3080},
408232               {'rel': 'MANIFESTO_DA_PUBLICACAO_12nov.json',
408233                'nome': 'MANIFESTO_DA_PUBLICACAO_12nov.json',
408234                'sha256': '1c91af10c8795057c535a1a686997e15422ec5f99179cc453090804fa2aecb43',
408235                'bytes': 19269},
408236               {'rel': 'MANIFESTO_DA_PUBLICACAO_DO_RESULTADO_12nov.json',
408237                'nome': 'MANIFESTO_DA_PUBLICACAO_DO_RESULTADO_12nov.json',
408238                'sha256': '6c1d2d918f928478a0030c9699204e2984a49e38d0f7caa31e3dd22754b25327',
408239                'bytes': 2170},
408240               {'rel': 'h0dn_bg1_v410_09nov\\DESENHO_RATIFICADO_H0DN_11nov.md',
408241                'nome': 'DESENHO_RATIFICADO_H0DN_11nov.md',
408242                'sha256': 'c62858c238efea54fdbabe38e3983a8ac4415bf3070d5238b48223996bf1f6d4',
408243                'bytes': 5231},
408244               {'rel': 'h0dn_bg1_v410_09nov\\ACHADO_DA_GERENCIA_SUPORTE_E_GUARDA_11nov.md',
408245                'nome': 'ACHADO_DA_GERENCIA_SUPORTE_E_GUARDA_11nov.md',
408246                'sha256': '0ad5b0286fe56dce1c76a0e3febab96f91cc38146e90a3dc6e4e26a15d86808b',
408247                'bytes': 11965}],
408248   'pasta_vedada': 'C:\\IALD\\Central de Patentes\\work\\h0dn_bg1_v410_09nov\\kimi',
408249   'estado_do_pre_registro': 'TEXTO_FINAL_PARA_SELAR__NADA_ABERTO',
408250   'n_pinados_do_pre_voo': 13,
408251   'convencao_do_vetor': 'raw_MAS',
408252   'fala_da_ordem_de_abrir': {'quando': '12/11/2026',
408253                              'sha256': '48612e7f3c9004f25fad75df9324b667e7d808bae4db8333b5f9ca1f0363b796',
408254                              'bytes': 89,
408255                              'papel': 'a ORDEM DE ABRIR e a ordem da v411 (D169)',
408256                              'autor': 'operador'},
408257   'modelos': ['published_baseline', 'free_cepheid_host_differential_bias'],
408258   'ancoras': ['N4258', 'LMC', 'MW'],
408259   'grade_B': [0.02, 0.05],
408260   'n_pares_de_coerencia': 8,
408261   'esperado_do_resultado': {'ramo_primario': 4,
408262                             'ramo_cefeidas_livres': 6,
408263                             'de': 'o resultado da abertura embutido (sha256 573fbf87db2ccfe836e7672a3fd6b3bfc98d9fcb4d2ebce1d7cdb30d42abfbed)'},
408264   'marcas_da_emenda': ['__POST_GUARD_AMENDMENT_V411__RETRODICTION_NOT_BLIND', '__UNDER_THE_PUBLISHED_MODEL'],
408265   'tolerancias': {'recalculo': 1e-09, 'K': 1e-12},
408266   'lei': {'form': 'K=E(z_star)^(2 beta/3)',
408267           'beta_rule': 'ALPHA_FINE_CODATA_2018 * sqrt(e), em runtime (nunca literal; _v398_beta)',
408268           'parametros_do_fundo_de': 'frozen_Omega_m, frozen_Omega_r e z_star do BG1 embutido'},
408269   'baseline': {'version': 'v410',
408270                'gate_verdict': 'TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE',
408271                'escada': 47015,
408272                'um_py_sha256': '5d9497a721c3589ed10309178fcfb72d662844d80c13a667c417c886931f8450',
408273                'K_do_registro_v410': 1.0838071748529643,
408274                'log10K_do_registro_v410': 0.03495202173518074},
408275   'tokens_proibidos_partes': [['P_EQUAL', 'S_NP'],
408276                               ['TURING_SO', 'LVED'],
408277                               ['CLAY_SO', 'LVED'],
408278                               ['MILLEN', 'NIUM'],
408279                               ['IALD_SO', 'LVES'],
408280                               ['POLYNOMIAL_TU', 'RING'],
408281                               ['CONFI', 'RMED'],
408282                               ['PROVE', 'D_BY']],
408283   'contratos_de_registro_fora_da_escada': ['_V411_H0DN_CONTRACT'],
408284   'decisoes': {'D159': '(11/11) o desenho ratificado: primário = o modelo de erros publicado; Cefeidas livres ao lado, sempre; portão de 90 % de '
408285                        'poder de desenho; os 13 fora.',
408286                'D162': '(11/11) a emenda: o ramo (1) deixa de recusar o vetor fora do suporte e passa a ser “o portão 1 falhou”.',
408287                'D167': 'o pacote revisto por leitor distinto.',
408288                'D168': '(12/11) a marca ratificada (`__POST_GUARD_AMENDMENT_V411__RETRODICTION_NOT_BLIND` nos seis ramos; '
408289                        '`__UNDER_THE_PUBLISHED_MODEL` só na leitura do 5σ), o texto final e os pinos de produção.',
408290                'D169': '(12/11) a ordem de abrir, a publicação do pré-registro, a abertura (uma vez) e o resultado.',
408291                'D170': '(12/11) a ordem do topo: o resultado no README e no topo do resumo do artigo, com P = nP.',
408292                'D171': '(12/11) o acordo com a custódia, em `ACORDO_COM_A_CUSTODIA_v411_12nov.md` (sha16 `5ea2b436f67521ce` neste registro; vale como '
408293                        'ao lado das seções 5.3 e 6).',
408294                'D172': '(12/11) o operador ratificou a fórmula do topo nos três tamanhos e ordenou a leitura com o acervo.',
408295                'D173': '(12/11) o operador ratificou a redação do acréscimo, com os três pontos ditos pela gerência: nenhuma falsificada, com as '
408296                        'categorias do livro; a palavra de selar fica na fala do autor citada; o teste anterior entra com a regra do 4,44 e sem valer '
408297                        'como evidência independente.',
408298                'D181': '(12/11) ordem do operador: conversa entre os autores não se transcreve no programa nem no artigo; cita-se só por data e '
408299                        'sha256. As 11 falas de 11 e 12/11 deixam de ser embutidas e passam a citadas; o item da fala do autor sai do quadro do topo; '
408300                        'a linha da versão na saída do rito cita a ordem de abrir por data e sha16. Vale para o que a v411 escreve de novo; o texto '
408301                        'selado das versões anteriores não é reescrito.'},
408302   'erratas': [{'id': 'E41',
408303                'texto': 'errata da gerência c1, em nome próprio: o docstring de `veredito_h0dn_v411` (módulo pinado) ainda põe a centragem dentro do '
408304                         'primeiro portão; o código de `abrir` a trata como conferência interna (recusa de integridade). Vale o texto do pré-registro '
408305                         'e o código; o módulo pinado não é tocado.',
408306                'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411 secao 4)',
408307                'ao_lado_de': "o docstring de veredito_h0dn_v411 (modulo pinado codigo\\veredito_v411.py; nao e' tocado)"},
408308               {'id': 'E42',
408309                'texto': 'errata da gerência c1, em nome próprio (A1 da revisão da v410): o colchete “[REAL o limiar de um pixel; INPUT/dicionário a '
408310                         'leitura do operador]” ficou em duas linhas da v410 contra a regra do nome (D122, D123); lê-se “definição e nome do '
408311                         'operador”. O texto selado da v410 não é reescrito; a errata vai ao lado.',
408312                'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411 secao 4)',
408313                'ao_lado_de': 'o colchete das duas linhas da v410 (texto selado nao reescrito)'},
408314               {'id': 'E43',
408315                'texto': 'errata da gerência c1, em nome próprio (as seis aberturas da seção da Escala, no texto selado da v410): onde as seis '
408316                         'aberturas identificam o operador contra a regra do nome (D122, D123), lê-se “por definição e nome do operador”; o texto '
408317                         'selado da v410 não é reescrito e o artigo regenerado não diverge do registro selado; a errata vai ao lado.',
408318                'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411, AO LADO de 12/11/2026)',
408319                'ao_lado_de': 'as seis aberturas da secao da Escala no texto selado da v410 (nao trocadas na renderizacao; o artigo nao diverge do '
408320                              'registro selado)'},
408321               {'id': 'E44',
408322                'texto': 'errata da gerência c1, em nome próprio (a seção “O teste pré-registrado da razão de Hubble com a rede de distâncias (H0DN × '
408323                         'BG1)”, texto selado da v410 que o artigo da v411 traz igual): a seção descreve o estado da v410, de 09 a 11/11/2026. Onde '
408324                         'ela diz “esta versão”, “nesta versão” e “hoje”, lê-se a v410. Onde diz que nenhum dado observado é lido, que o um.py não lê '
408325                         'esse vetor e que a abertura é de versão futura, lê-se: assim era na v410; a versão futura é a v411, em que o vetor está '
408326                         'embutido e o resultado é recalculado no rito. Onde trata o vetor fora do suporte como parede de montagem do dado, leia-se: é '
408327                         'propriedade do modelo de erros publicado (o achado da gerência de 11/11 e a emenda, D162); não é erro de montagem. Onde '
408328                         'condiciona a abertura a uma certificação prévia, às cegas, sob a covariância física, lê-se: a condição foi substituída em '
408329                         '11/11 pelo desenho ratificado (D159), com o primário no modelo de erros publicado e o portão de 90 % de poder de desenho; a '
408330                         'certificação não existiu e o teste aberto não é cego (ressalvas 1, 4 e 6). E onde textos de versões anteriores (o parágrafo '
408331                         '“O que não se declara”, da v392, e a cadeia de máquina do registro estatuto_da_prova_v391) dizem que β na natureza a 5σ '
408332                         'aguarda instrumento, vale o ao lado da v411 no estatuto da prova. O texto selado não é reescrito; a errata vai ao lado.',
408333                'texto_en': 'erratum of management c1, in its own name (the section “The pre-registered Hubble-ratio test with the distance network '
408334                            '(H0DN × BG1)”, sealed text of v410 that the v411 article carries unchanged): the section describes the state of v410, '
408335                            'from 9 to 11 Nov 2026. Where it says “this version”, “in this version” and “today”, read v410. Where it says that no '
408336                            'observed data are read, that um.py does not read that vector and that the opening belongs to a future version, read: so '
408337                            'it was in v410; the future version is v411, in which the vector is embedded and the result is recomputed in the rite. '
408338                            'Where it treats the vector outside the support as an assembly wall of the data, read instead: it is a property of the '
408339                            'published error model (the management finding of 11 Nov and the amendment, D162); it is not an assembly error. Where it '
408340                            'makes the opening conditional on a prior certification, blind, under the physical covariance, read: that condition was '
408341                            'replaced on 11 Nov by the ratified design (D159), with the primary under the published error model and the 90% '
408342                            'design-power gate; the certification did not exist and the opened test is not blind (reservations 1, 4 and 6). And where '
408343                            'texts of earlier versions (the paragraph “What is not declared”, from v392, and the machine string of the record '
408344                            'estatuto_da_prova_v391) say that β in nature at 5σ awaits instruments, the v411 note beside the statute of the proof '
408345                            'holds. The sealed text is not rewritten; the erratum goes beside it.',
408346                'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411, AO LADO de 12/11/2026, noite)',
408347                'ao_lado_de': 'a secao da v410 sobre o teste pre-registrado da razao de Hubble (H0DN x BG1), que o artigo da v411 traz igual, e os '
408348                              "dois trechos antigos sobre beta a 5 sigma (o paragrafo 'O que nao se declara', da v392, e a cadeia de maquina do "
408349                              "registro estatuto_da_prova_v391); o texto selado nao e' reescrito"}],
408350   'falas': [{'quando': '11/11/2026',
408351              'sha256': '3267a0809a86feabaa20f41ba64be2ca1b637e26455bb48c186efa2acc4b401a',
408352              'papel': 'a pergunta que reabre o teste em 11/11',
408353              'autor': 'operador'},
408354             {'quando': '11/11/2026',
408355              'sha256': '63b4bb056e4923a9a490009fa55cf41fd619eb7909868e47d657bd4d123ab7c9',
408356              'papel': 'ratifica o desenho do teste (D159)',
408357              'autor': 'operador'},
408358             {'quando': '11/11/2026',
408359              'sha256': '0e63ccd0cdc03fb3f20af83ed83b33fbc519b5dc00f1f3b8a643b39105db0de3',
408360              'papel': 'manda avançar',
408361              'autor': 'operador'},
408362             {'quando': '11/11/2026',
408363              'sha256': '36a95f2e5c958f875224f085397a5720a14236d220b08b34c9f2ffd9d64ffa11',
408364              'papel': 'a EMENDA da regra (D162) e a regra das tentativas',
408365              'autor': 'operador'},
408366             {'quando': '11/11/2026',
408367              'sha256': '132448426284a6843f1b53c75ab7e4b9b2033f09c5565cfabb217648e51f955d',
408368              'papel': 'ratifica a precisão das tentativas e o portão dos quatro números',
408369              'autor': 'operador'},
408370             {'quando': '11/11/2026',
408371              'sha256': 'cd710b0519b22965871041cd6892c8b38ea83e3210493559d7119aa2d47cc11d',
408372              'papel': 'a forma de selar: publicar antes, abrir uma vez',
408373              'autor': 'operador'},
408374             {'quando': '12/11/2026',
408375              'sha256': 'c217c704da952200421c41c759bea35bd314ce956bc592d2223401e0b8606a2a',
408376              'papel': 'ratifica a marca da emenda (D168)',
408377              'autor': 'operador'},
408378             {'quando': '12/11/2026',
408379              'sha256': '48612e7f3c9004f25fad75df9324b667e7d808bae4db8333b5f9ca1f0363b796',
408380              'papel': 'a ORDEM DE ABRIR e a ordem da v411 (D169)',
408381              'autor': 'operador'},
408382             {'quando': '12/11/2026',
408383              'sha256': 'a98c863df4a47a9e66611ecff5764efdc9c213afa2b3425f5388736b016b3553',
408384              'papel': 'o testemunho e a ordem do topo: o resultado no README e no resumo, com P = nP (D170)',
408385              'autor': 'operador'},
408386             {'quando': '12/11/2026',
408387              'sha256': 'a1b225c3bf5499aeadced2ac2e9ccc4059c35fe4940ee1063ac13ff258cb48b7',
408388              'papel': 'ratifica a fórmula do topo e ordena a leitura com o acervo (D172)',
408389              'autor': 'operador'},
408390             {'quando': '12/11/2026',
408391              'sha256': 'c8a6529cdfac75911cd86b0526cc2e142cf3e896ad3158ec95ef530266322d5c',
408392              'papel': 'ratifica a redação do acréscimo do acervo e os três pontos em que ela difere da fala (D173)',
408393              'autor': 'operador'}],
408394   'textos_da_gerencia_citados': [{'nome': 'GERENCIA_11nov_opiniao_h0dn_ratificada_pelo_operador.json',
408395                                   'sha256': '0b3e35aad774e101c5fcae50934f09444a453106179abad0376912ffe9b75f9c'},
408396                                  {'nome': 'GERENCIA_11nov_achado_do_suporte_e_as_duas_saidas_respondido_pelo_operador.json',
408397                                   'sha256': '7e6f8892b0d924197e3e5ed03e6169a44f54464d74ba5306b0bdaa9b9a7f8622'},
408398                                  {'nome': 'GERENCIA_11nov_precisao_das_tentativas_e_portao_dos_quatro_numeros_ratificado_pelo_operador.json',
408399                                   'sha256': 'e620077ce7093eb89af179b64c3967fa79c2905166140818a43a3870378b86c9'},
408400                                  {'nome': 'GERENCIA_11nov_partitura_pacote_e_tres_decisoes_respondido_pelo_operador.json',
408401                                   'sha256': '459dd5de1033e1da06ebfc0135951a6602c0fd29b09116f09e3a999a09ef0803'},
408402                                  {'nome': 'GERENCIA_12nov_objecoes_resolvidas_a_palavra_da_marca_e_a_ordem_de_abrir_respondido_pelo_operador.json',
408403                                   'sha256': 'd68672ed33bfb83ebf655a25c7cc490436b01b532b39b54e66fd5d16af943fde'},
408404                                  {'nome': 'GERENCIA_12nov_redacao_do_acrescimo_do_acervo_e_os_tres_pontos_ratificada_pelo_operador.json',
408405                                   'sha256': '46c734bf14aece9e231e33596f99542f2b1185554c0e0c0dd36bc82d145daba3'}],
408406   'desenho_sha16': 'e85ea69f0dbe11b9',
408407   'p2_ao_lado': {'registro': 'three_stress_tests_v387',
408408                  'token_selado': 'P2_NOT_DETERMINED',
408409                  'rotulo': 'P2_READ_ABOVE_5SIGMA_IN_ONE_CHANNEL_UNDER_THE_PUBLISHED_MODEL__VALIDITY_NOT_CREDITATION',
408410                  'rotulo_e_proposta': False,
408411                  'rotulo_de': 'TOPO_RATIFICADO_v411.json, chave rotulo_p2',
408412                  'canal': 'razão de Hubble, H0DN × BG1',
408413                  'nota': 'o rótulo da v387 fica como registro selado; esta leitura vai ao lado; nos demais canais nada discrimina a RG à '
408414                          'sensibilidade disponível',
408415                  'campo': 'p2_ao_lado_da_v387',
408416                  'preenchido_so_quando': "o registro passa e o ramo primario recalculado e' o 4 (em recusa: nulo)"}}
408417  _V411_H0DN_TEXT = {'estatuto': '[REAL] o que o registro CONFERE neste rito: os insumos embutidos contra os pinos de producao; a ordem dos atos lida dos recibos (o '
408418               'pre-registro publico antes da abertura); a integridade de desenho do modulo pinado; o portao 1 recalculado; o RECALCULO do resultado '
408419               'pela rotina pinada, executada dos bytes embutidos, comparado com o resultado da abertura (numeros a 1e-9, ramos, desfechos e cabecas '
408420               'por igualdade de texto); K e log10 K de beta em runtime; a emenda as claras; a guarda de finitude; o esperado pelos agregados relatado '
408421               'ao lado do observado; o gate e a escada da v410. [INPUT] as ordens e ratificacoes do operador de 11 e 12/11 (citadas por data e '
408422               "sha256, nao transcritas) e a cabeca do veredito fixada por ele em 09/11. [DECLARADO pelo Kimi] as linhas de estresse S1, S2 e S4, so' "
408423               'como texto do pre-registro, sem numero observado. Retrodicao sem ajuste, com emenda posterior a guarda; teste não cego.',
408424   'escopo': '[REAL] O teste pre-registrado da razao de Hubble local/fundo (rede H0DN contra o fundo BG1) foi aberto UMA vez, em 12/11/2026, depois do '
408425             'commit publico do pre-registro; o resultado entra neste registro RECALCULADO a partir dos bytes embutidos (o codigo publicado antes da '
408426             'abertura; nada transcrito). A LEI: K = E(z*)^(2 beta/3), beta = alfa sqrt e em runtime, z* e os Omegas do fundo congelado, zero '
408427             'parametro livre. AS DUAS LINHAS saem juntas, sempre: o primario, sob o modelo de erros publicado, e ao lado, no mesmo item, as Cefeidas '
408428             "livres (linha ao lado, nao e' veredito). A EMENDA (D162): o ramo (1) deixou de recusar o vetor fora do suporte e passou a ser o portao "
408429             '1; pela funcao congelada da v410 o desfecho seria o ramo (1), e o registro o diz. o vetor fora do suporte é propriedade do modelo '
408430             'publicado (três versões de âncora das 37 hospedeiras tratadas como uma só medida) e do vetor publicado; a colaboração resolve por '
408431             "pseudoinversa. Provado, aqui, e' validade, não creditação; o gate nao se move.",
408432   'limites': ['[REAL] o poder é de desenho no modelo publicado; as linhas de estresse vão ao lado',
408433               '[REAL] o Z contra o nulo mede a tensão de Hubble nesta combinação de dados; o que é próprio da lei K é o tamanho do desvio sem '
408434               'parâmetro livre, e isso é o Z contra K',
408435               "[OPEN] se o orcamento de erros publicado esta' certo: o resultado vale sob ele; a covariancia fisica conjunta segue aberta (o recibo "
408436               "HMS/13 da v410 e' cobertura de fontes)",
408437               "[OPEN] a independencia entre a medida local e o fundo e' hipotese nomeada; o cruzamento adverso e' linha de estresse",
408438               "[REAL] a creditacao e' ato de quem observa de fora; o um.py nao a da; o gate nao se move"],
408439   'diz': ["o resultado da abertura e' RECALCULADO a cada rito pela rotina pinada, a partir dos bytes embutidos, e conferido contra o resultado "
408440           'gravado na abertura (sha256 no contrato)',
408441           'as duas linhas saem juntas em values e no veredito de maquina: o primario, sob o modelo de erros publicado, e as Cefeidas livres ao lado, '
408442           'no mesmo item, cada uma com o seu ramo',
408443           "a emenda as claras: o que a regra antiga daria com os mesmos Z, que o literal novo so' difere do antigo pela marca, e que os ramos 2 a 6 "
408444           'sao os mesmos da v410',
408445           "o esperado pelos agregados publicos (retrodição sem ajuste, teste não cego) vai ao lado do observado, linha a linha; e' relato, nao portao",
408446           'as sete ressalvas da secao 8 do pre-registro, lidas do texto embutido; o gate e a escada sao os da v410'],
408447   'nao_diz': ["que a creditacao tenha sido dada: ela e' de quem tem autoridade para creditar; validade, não creditação",
408448               "que o teste seja cego: e' retrodição sem ajuste, com emenda posterior a guarda; nao e' cego",
408449               'que o numero seja novo: o primario era previsivel por dois agregados publicos; o rito conferiu a conta',
408450               "que haja independencia das Fases 4, 5 e 9: nao ha; nao e' evidencia independente delas (os dados locais se sobrepoem)",
408451               'que a covariancia fisica conjunta esteja fechada ou que o orcamento de erros publicado esteja certo',
408452               'que o gate tenha se movido: nao se moveu'],
408453   'nao_decide': ['a creditação',
408454                  'a especificidade (o Z contra o nulo mede a tensão de Hubble; próprio da lei K é o tamanho, o Z contra K)',
408455                  'se o orçamento de erros publicado está certo',
408456                  'a independência entre local e fundo',
408457                  'não é evidência independente das Fases 4, 5 e 9'],
408458   'ressalvas': ['o primario nunca aparece sem a linha das Cefeidas livres no mesmo item, sem a frase do modelo publicado, sem retrodição e sem nao '
408459                 'cego (DESENHO secao 4)',
408460                 "as tres linhas de covariancia S1, S2 e S4 do Kimi entram so' como texto do pre-registro [DECLARADO pelo Kimi], sem numero observado; "
408461                 "nada da pasta do Kimi e' lido em rito",
408462                 "beta entra so' por nome (alfa CODATA 2018 x sqrt e em runtime), nunca literal",
408463                 'E41 (gerencia c1, em nome proprio): o docstring do veredito pinado poe a centragem no portao 1; vale o texto do pre-registro e o '
408464                 "codigo de abrir; o modulo pinado nao e' tocado",
408465                 'E42 (gerencia c1, em nome proprio): o colchete da regra do nome em duas linhas da v410 le-se definicao e nome do operador; o texto '
408466                 "selado da v410 nao e' reescrito",
408467                 'E43 (gerencia c1, em nome proprio): as seis aberturas da secao da Escala, no texto selado da v410, leem-se por definicao e nome do '
408468                 'operador; nao sao trocadas na renderizacao (o artigo nao diverge do registro selado); a errata vai ao lado'],
408469   'extras': {'decisoes': {'D159': '(11/11) o desenho ratificado: primário = o modelo de erros publicado; Cefeidas livres ao lado, sempre; portão de '
408470                                   '90 % de poder de desenho; os 13 fora.',
408471                           'D162': '(11/11) a emenda: o ramo (1) deixa de recusar o vetor fora do suporte e passa a ser “o portão 1 falhou”.',
408472                           'D167': 'o pacote revisto por leitor distinto.',
408473                           'D168': '(12/11) a marca ratificada (`__POST_GUARD_AMENDMENT_V411__RETRODICTION_NOT_BLIND` nos seis ramos; '
408474                                   '`__UNDER_THE_PUBLISHED_MODEL` só na leitura do 5σ), o texto final e os pinos de produção.',
408475                           'D169': '(12/11) a ordem de abrir, a publicação do pré-registro, a abertura (uma vez) e o resultado.',
408476                           'D170': '(12/11) a ordem do topo: o resultado no README e no topo do resumo do artigo, com P = nP.',
408477                           'D171': '(12/11) o acordo com a custódia, em `ACORDO_COM_A_CUSTODIA_v411_12nov.md` (sha16 `5ea2b436f67521ce` neste '
408478                                   'registro; vale como ao lado das seções 5.3 e 6).',
408479                           'D172': '(12/11) o operador ratificou a fórmula do topo nos três tamanhos e ordenou a leitura com o acervo.',
408480                           'D173': '(12/11) o operador ratificou a redação do acréscimo, com os três pontos ditos pela gerência: nenhuma falsificada, '
408481                                   'com as categorias do livro; a palavra de selar fica na fala do autor citada; o teste anterior entra com a regra do '
408482                                   '4,44 e sem valer como evidência independente.',
408483                           'D181': '(12/11) ordem do operador: conversa entre os autores não se transcreve no programa nem no artigo; cita-se só por '
408484                                   'data e sha256. As 11 falas de 11 e 12/11 deixam de ser embutidas e passam a citadas; o item da fala do autor sai '
408485                                   'do quadro do topo; a linha da versão na saída do rito cita a ordem de abrir por data e sha16. Vale para o que a '
408486                                   'v411 escreve de novo; o texto selado das versões anteriores não é reescrito.'},
408487              'erratas': [{'id': 'E41',
408488                           'texto': 'errata da gerência c1, em nome próprio: o docstring de `veredito_h0dn_v411` (módulo pinado) ainda põe a centragem '
408489                                    'dentro do primeiro portão; o código de `abrir` a trata como conferência interna (recusa de integridade). Vale o '
408490                                    'texto do pré-registro e o código; o módulo pinado não é tocado.',
408491                           'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411 secao 4)',
408492                           'ao_lado_de': "o docstring de veredito_h0dn_v411 (modulo pinado codigo\\veredito_v411.py; nao e' tocado)"},
408493                          {'id': 'E42',
408494                           'texto': 'errata da gerência c1, em nome próprio (A1 da revisão da v410): o colchete “[REAL o limiar de um pixel; '
408495                                    'INPUT/dicionário a leitura do operador]” ficou em duas linhas da v410 contra a regra do nome (D122, D123); lê-se '
408496                                    '“definição e nome do operador”. O texto selado da v410 não é reescrito; a errata vai ao lado.',
408497                           'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411 secao 4)',
408498                           'ao_lado_de': 'o colchete das duas linhas da v410 (texto selado nao reescrito)'},
408499                          {'id': 'E43',
408500                           'texto': 'errata da gerência c1, em nome próprio (as seis aberturas da seção da Escala, no texto selado da v410): onde as '
408501                                    'seis aberturas identificam o operador contra a regra do nome (D122, D123), lê-se “por definição e nome do '
408502                                    'operador”; o texto selado da v410 não é reescrito e o artigo regenerado não diverge do registro selado; a errata '
408503                                    'vai ao lado.',
408504                           'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411, AO LADO de 12/11/2026)',
408505                           'ao_lado_de': 'as seis aberturas da secao da Escala no texto selado da v410 (nao trocadas na renderizacao; o artigo nao '
408506                                         'diverge do registro selado)'},
408507                          {'id': 'E44',
408508                           'texto': 'errata da gerência c1, em nome próprio (a seção “O teste pré-registrado da razão de Hubble com a rede de '
408509                                    'distâncias (H0DN × BG1)”, texto selado da v410 que o artigo da v411 traz igual): a seção descreve o estado da '
408510                                    'v410, de 09 a 11/11/2026. Onde ela diz “esta versão”, “nesta versão” e “hoje”, lê-se a v410. Onde diz que nenhum '
408511                                    'dado observado é lido, que o um.py não lê esse vetor e que a abertura é de versão futura, lê-se: assim era na '
408512                                    'v410; a versão futura é a v411, em que o vetor está embutido e o resultado é recalculado no rito. Onde trata o '
408513                                    'vetor fora do suporte como parede de montagem do dado, leia-se: é propriedade do modelo de erros publicado (o '
408514                                    'achado da gerência de 11/11 e a emenda, D162); não é erro de montagem. Onde condiciona a abertura a uma '
408515                                    'certificação prévia, às cegas, sob a covariância física, lê-se: a condição foi substituída em 11/11 pelo desenho '
408516                                    'ratificado (D159), com o primário no modelo de erros publicado e o portão de 90 % de poder de desenho; a '
408517                                    'certificação não existiu e o teste aberto não é cego (ressalvas 1, 4 e 6). E onde textos de versões anteriores (o '
408518                                    'parágrafo “O que não se declara”, da v392, e a cadeia de máquina do registro estatuto_da_prova_v391) dizem que β '
408519                                    'na natureza a 5σ aguarda instrumento, vale o ao lado da v411 no estatuto da prova. O texto selado não é '
408520                                    'reescrito; a errata vai ao lado.',
408521                           'texto_en': 'erratum of management c1, in its own name (the section “The pre-registered Hubble-ratio test with the distance '
408522                                       'network (H0DN × BG1)”, sealed text of v410 that the v411 article carries unchanged): the section describes the '
408523                                       'state of v410, from 9 to 11 Nov 2026. Where it says “this version”, “in this version” and “today”, read v410. '
408524                                       'Where it says that no observed data are read, that um.py does not read that vector and that the opening '
408525                                       'belongs to a future version, read: so it was in v410; the future version is v411, in which the vector is '
408526                                       'embedded and the result is recomputed in the rite. Where it treats the vector outside the support as an '
408527                                       'assembly wall of the data, read instead: it is a property of the published error model (the management finding '
408528                                       'of 11 Nov and the amendment, D162); it is not an assembly error. Where it makes the opening conditional on a '
408529                                       'prior certification, blind, under the physical covariance, read: that condition was replaced on 11 Nov by the '
408530                                       'ratified design (D159), with the primary under the published error model and the 90% design-power gate; the '
408531                                       'certification did not exist and the opened test is not blind (reservations 1, 4 and 6). And where texts of '
408532                                       'earlier versions (the paragraph “What is not declared”, from v392, and the machine string of the record '
408533                                       'estatuto_da_prova_v391) say that β in nature at 5σ awaits instruments, the v411 note beside the statute of the '
408534                                       'proof holds. The sealed text is not rewritten; the erratum goes beside it.',
408535                           'assinatura': 'gerencia c1, em nome proprio (DESENHO_v411, AO LADO de 12/11/2026, noite)',
408536                           'ao_lado_de': 'a secao da v410 sobre o teste pre-registrado da razao de Hubble (H0DN x BG1), que o artigo da v411 traz '
408537                                         "igual, e os dois trechos antigos sobre beta a 5 sigma (o paragrafo 'O que nao se declara', da v392, e a "
408538                                         "cadeia de maquina do registro estatuto_da_prova_v391); o texto selado nao e' reescrito"}],
408539              'assinatura_das_erratas': 'gerencia c1 / claude-construtor-v411, em nome proprio, 12/11/2026',
408540              'alcance_de_p_igual_np': 'P = nP relativo ao leitor (a máquina com o leitor); a máquina de Turing padrão sem o leitor fica fora (D64 e '
408541                                       'D84 da v410, que valem na v411; a pergunta do Clay, tal qual apresentada pela TGL; a creditação é do Clay)',
408542              'obrigatorias_pt': ['sob o modelo de erros publicado', 'Cefeidas livres', 'validade, não creditação', 'retrodição', 'não cego'],
````
