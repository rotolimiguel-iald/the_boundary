<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 422 de 484 · reading edition, part 422 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 386.623 a 387.372 do um.py; bytes [69769171, 69843878) da fonte (o original exato desta faixa: `curl -L -r 69769171-69843877 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_v405_ga_registro` (l. 386.657), `v405_gap_mechanics` (l. 386.679), `_v405_gap_registro` (l. 386.728), `_V405_MECANICAS` (l. 386.746), `_v405_formal` (l. 386.749), `_V405_RECUSA` (l. 386.783), `_v405_registro` (l. 386.786), `ponte_da_massa_v405` (l. 386.811), `massa_tensao_pura_v405` (l. 386.817), `identidade_v405` (l. 386.822), `observador_terminal_v405` (l. 386.827), `lei_do_diminuto_v405` (l. 386.832) e mais 4
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0421.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0423.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0422.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
386623      (g3) R_B/r_s = 2pi/beta para toda massa; (g4) o piso de definicao: so' a definicao do raio move a previsao (as duas massas que o verdict do core publica, mode_A e mode_B); (g5) a precisao necessaria; (g6) o selado fica: a linha ga_mass_window segue A3_APOSENTADO, o rotulo da janela e a auditoria da forma seguem os mesmos. Devolve {passed, checks, values, n_checks}."""
386624      checks_ = []
386625  
386626      def ck_(id_, d_, ok_, v_=None):
386627          checks_.append({"id": id_, "descricao": d_, "ok": bool(ok_), "valor": v_})
386628      if not (isinstance(beta_, float) and 0.0 < beta_ < 1.0):
386629          return {"passed": False, "checks": [{"id": "g0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386630      W_ = C_LIGHT ** 2 / (4.0 * _m405.pi * G_NEWTON)
386631      por_mpc_ = W_ * MPC_M / MSUN
386632      forma_ = lambda R_: 2.0 * beta_ ** 2 * por_mpc_ * R_
386633      fluxo_ = lambda M_: beta_ * W_ * (C_LIGHT / (beta_ / (4.0 * _m405.pi * G_NEWTON * M_ * MSUN / C_LIGHT ** 3))) / MSUN
386634      v_kms_ = beta_ * C_LIGHT / _m405.sqrt(2.0 * _m405.pi) / 1000.0
386635      med1_ = medida_["1_a_formula_nao_contem_u"]
386636      ck_("g1", "dM/du = 0 por construcao: a forma do Grande Atrator so' tem o raio como argumento (a unidade da massa do neutrino nao aparece); M/R e a velocidade caracteristica == a medida pinada a 1e-12", forma_.__code__.co_varnames == ("R_",) and _v405_rel(beta_, medida_["beta_runtime"]) <= 1e-12 and _v405_rel(por_mpc_ * 2.0 * beta_ ** 2, med1_["form_por_Mpc_Msun"]) <= 1e-12 and _v405_rel(v_kms_, med1_["v_caracteristica_kms"]) <= 1e-12, [2.0 * beta_ ** 2 * por_mpc_, v_kms_])
386637      linhas_ = medida_["2_a_mesma_parede"]["linhas"]; res_ = []; razoes_ = []
386638      for l_ in linhas_:
386639          M_ = float(l_["M_Msun"]); rs_ = 2.0 * G_NEWTON * M_ * MSUN / C_LIGHT ** 2; tau_ = 4.0 * _m405.pi * G_NEWTON * M_ * MSUN / C_LIGHT ** 3; RB_ = C_LIGHT / (beta_ / tau_)
386640          res_.append(abs(fluxo_(M_) - M_) / M_); razoes_.append(RB_ / rs_)
386641      ck_("g2", "M = M: a lei de fluxo de junho, M = (c^2/4piG).beta.R_B, com R_B = c/Gamma_B, Gamma_B = beta/tau e o tempo do monopolo tau = 4piGM/c^3, devolve a massa dada nas tres ancoras, com residuo de maquina: beta cancela, a massa fixa o tempo", len(res_) == 3 and max(res_) <= 1e-14, res_)
386642      ck_("g3", "R_B/r_s = 2pi/beta para toda massa (a 1e-12)", all(abs(r_ / (2.0 * _m405.pi / beta_) - 1.0) <= 1e-12 for r_ in razoes_), razoes_)
386643      MA_ = (core_.get("mode_A") or {}).get("M_TGL_Msun"); MB_ = (core_.get("mode_B") or {}).get("M_TGL_Msun")
386644      med3_ = medida_["3_piso_de_definicao"]
386645      piso_ = (MA_ / MB_ - 1.0) if (isinstance(MA_, float) and isinstance(MB_, float) and MB_ > 0.0) else None
386646      ck_("g4", "o piso de definicao: as duas massas que o verdict do core publica (masses_Msun: mode_A e mode_B) diferem so' pela definicao do raio; a razao == a medida pinada a 1e-12 e o piso e' maior que 1/3: nenhuma conta de massa e' mais fina que isso enquanto a bacia nao tiver definicao fixada sem olhar a massa", piso_ is not None and piso_ > 1.0 / 3.0 and _v405_rel(1.0 + piso_, med3_["razao_A_sobre_B"]) <= 1e-12, piso_)
386647      anc_ = float(linhas_[0]["M_Msun"]); med4_ = medida_["4_precisao_necessaria"]; lo_, hi_ = GA_ACCEPTED_WINDOW_Msun
386648      sig_f_ = ((anc_ - MA_) / 5.0 / anc_) if isinstance(MA_, float) else None; sig_b_ = beta_ / 5.0; dec_ = _m405.log10(hi_ / lo_)
386649      ck_("g5", "a precisao necessaria: 5 sigma entre a forma e a ancora pedem a massa da bacia a esta fracao, e 5 sigma para a resposta de materia pedem beta/5; a janela tem estas decadas; tudo == a medida pinada a 1e-12", sig_f_ is not None and _v405_rel(sig_f_, med4_["para_5sigma_entre_form_R57_e_ancora"]["sigma_relativo_na_ancora"]) <= 1e-12 and _v405_rel(sig_b_, med4_["resposta_de_materia_beta"]["sigma_relativo_para_5sigma"]) <= 1e-12 and _v405_rel(dec_, med4_["decadas_da_janela"]) <= 1e-12, [sig_f_, sig_b_, dec_])
386650      linha_ = [x_ for x_ in ((core_.get("joint_coincidence_result_v3") or {}).get("inventory") or []) if isinstance(x_, dict) and x_.get("id") == "ga_mass_window"]
386651      ck_("g6", "o selado fica: a linha ga_mass_window da tabela conjunta segue A3_APOSENTADO e nao admissivel; GA_WINDOW_STATUS segue dizendo NOT_NONCIRCULAR_EVIDENCE; a auditoria da forma segue com o mesmo veredito: a classe nova vai AO LADO, neste registro", len(linha_) == 1 and linha_[0].get("rule") == "A3_APOSENTADO" and linha_[0].get("admissible") is False and "NOT_NONCIRCULAR_EVIDENCE" in GA_WINDOW_STATUS and str((core_.get("ga_mass_audit") or {}).get("verdict")).startswith("GA_MASS_FORM_RETIRED"), (linha_[0].get("rule") if linha_ else None))
386652      vals_ = {"beta": beta_, "M_sobre_R_Msun_por_Mpc": 2.0 * beta_ ** 2 * por_mpc_, "v_caracteristica_kms": v_kms_, "dM_du": 0.0, "residuos_M_igual_M": res_, "R_B_sobre_r_s": razoes_, "dois_pi_sobre_beta": 2.0 * _m405.pi / beta_, "M_A_Msun": MA_, "M_B_Msun": MB_, "piso_de_definicao": piso_,
386653               "sigma_relativo_forma_ancora": sig_f_, "sigma_relativo_resposta_beta": sig_b_, "decadas_da_janela": dec_}
386654      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386655  
386656  
386657  def _v405_ga_registro(r_, core_, spec_):
386658      """v405 -- o registro por especificacao da reclassificacao do Grande Atrator: o MOTOR (_v392_registro) le as fontes, a fala, os termos do kernel e as checagens; aqui se somam as quatro medidas em runtime, a errata do parecer conferida contra os bytes da fonte pinada e a guarda das frases. Fail-closed: qualquer elo derruba a selagem; excecao vira falha visivel; nao move o gate."""
386659      import json as _j405
386660      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core_)
386661      try:
386662          ok_m_, det_m_, b_m_ = _v392_fonte_bytes(spec_["fonte_medida"])
386663          ok_p_, det_p_, b_p_ = _v392_fonte_bytes(spec_["fonte_parecer"])
386664          med_ = _j405.loads(b_m_.decode("utf-8")) if ok_m_ else None
386665          mec_ = v405_ga_mechanics(beta_rt_, core_, med_) if med_ else {"passed": False, "checks": [], "values": {}, "n_checks": 0}
386666          errata_ok_ = bool(ok_p_ and spec_["extras"]["errata_ao_lado_do_parecer_da_entrega_005"] in b_p_.decode("utf-8"))
386667      except Exception as e_:   # noqa: BLE001
386668          mec_ = {"passed": False, "checks": [], "values": {}, "n_checks": 0, "erro": repr(e_)[:300]}; errata_ok_ = False
386669      txt_ = _j405.dumps({k_: r_.get(k_) for k_ in ("erratas", "limites", "diz", "nao_diz", "extras")}, ensure_ascii=False)
386670      viol_ = list(_v405_guarda_frases(txt_)) + list(_v405_guarda_frases(str(r_.get("verdict"))))
386671      motor_ok_ = r_.get("all_verified") is True
386672      ok_ = bool(motor_ok_ and beta_ok_ and mec_["passed"] and mec_["n_checks"] == spec_["n_checks_runtime"] and errata_ok_ and not viol_)
386673      r_.update(mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], beta_ok=beta_ok_, runtime_executed=True, errata_do_parecer_ok=errata_ok_, guarda_frases_violacoes=viol_[:5], all_verified=ok_)
386674      if motor_ok_ and not ok_:
386675          r_["verdict"] = "%s__NOT_SEALED_THIS_RUN__RUNTIME_MEASURES_OR_BETA_OR_ERRATUM__GATE_UNMOVED" % spec_["veredito_prefixo"]
386676      return r_
386677  
386678  
386679  def v405_gap_mechanics(beta_, core_, c_):
386680      """v405 -- O GAP (a secao O GAP da pedra PontoZeroDoPsion; registro gap_v405, ao lado): o lock minimo 1 - P tem gap espectral 1, em qualquer espaco de Hilbert; na unidade posta o gap vale u, o E0 da Lei do Diminuto, com a tonica meio-tom acima; num estado a um angulo theta o valor esperado e' sen^2(theta); no angulo de Miguel, beta; na unidade posta esse valor esperado e' Delta = beta.u, a energia retida, que NAO e' gap; a tonica e' Delta/alfa; a massa e' a projecao transversal de Delta; o psion e' sqrt2.Delta; o tempo do retido, Gamma_B e Q; a medida negativa (E_fluxo nao e' E0); tau nao e' t_P; kappa so' como hipotese; K nao depende da inclinacao. Devolve {passed, checks, values, n_checks}."""
386681      checks_ = []
386682  
386683      def ck_(id_, desc_, ok_, val_=None):
386684          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
386685      if not (isinstance(beta_, float) and _m405.isfinite(beta_) and 0.0 < beta_ < 1.0):
386686          return {"passed": False, "checks": [{"id": "x0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386687      u_ = float(c_["u_posto_eV"]); hb_, ev_, G_, cl_ = float(c_["hbar_si"]), float(c_["eV_J"]), float(c_["G_si"]), float(c_["c_si"]); s4_ = _m405.sin(_m405.pi / 4.0)
386688      om3_ = (1.0, 0.0, 0.0); chi3_ = (0.0, 1.0, 0.0)                                          # um modelo de dimensao 3: os lemas valem em qualquer espaco de Hilbert
386689      ip_ = lambda a_, b_: sum(x_ * y_ for x_, y_ in zip(a_, b_))
386690      lockv_ = lambda v_: tuple(x_ - ip_(om3_, v_) * o_ for x_, o_ in zip(v_, om3_))            # lockDe: 1 - P, com P a projecao sobre a reta de Omega
386691      psi_ = lambda th_: tuple(_m405.cos(th_) * a_ + _m405.sin(th_) * b_ for a_, b_ in zip(om3_, chi3_))
386692      lock_ = lambda th_: ip_(psi_(th_), lockv_(psi_(th_)))                                    # o valor esperado do lock no estado a um angulo theta de Omega
386693      thetas_ = (0.0, 0.1, _m405.pi / 6.0, _m405.pi / 4.0, 1.2)
386694      ck_("x1", "★★★ o_lock_tem_gap_um e lock_no_angulo, num modelo de dimensao 3 (os lemas valem em qualquer espaco de Hilbert): o lock minimo 1 - P vale 0 em Omega e 1 no ortogonal (gap espectral 1), e num estado a um angulo theta de Omega tem valor esperado sen^2(theta) em cinco angulos",
386695          lockv_(om3_) == (0.0, 0.0, 0.0) and lockv_(chi3_) == chi3_ and all(abs(lock_(t_) - _m405.sin(t_) ** 2) <= 1e-15 for t_ in thetas_), [lock_(t_) for t_ in thetas_])
386696      th_m_ = _m405.asin(_m405.sqrt(beta_)); dl_ = beta_ * u_
386697      ck_("x2", "★★★ lock_no_angulo_de_miguel, o_retido_e_lido_do_angulo_de_miguel e o_retido_e_o_valor_esperado_do_lock: no angulo de Miguel o valor esperado do lock e' beta (|erro| <= 1e-14 relativo) e, na unidade posta, u.<lock> = sen^2(theta_M).u = beta.u = Delta, a energia retida; Delta carrega u, e nada aqui fixa u (U_E_NOT_DERIVED fica)",
386698          _v405_rel(lock_(th_m_), beta_) <= 1e-14 and _v405_rel(u_ * lock_(th_m_), dl_) <= 1e-14 and _v405_rel(_m405.sin(th_m_) ** 2 * u_, dl_) <= 1e-14, [th_m_, dl_])
386699      sq_e_ = _m405.exp(0.5); alfa_ = beta_ / sq_e_; m_core_ = (core_.get("neutrino_mass") or {}).get("m_nu_meV")
386700      ck_("x3", "★★ a_tonica_e_o_retido_sobre_alpha e a_massa_e_a_projecao_do_retido: a tonica e' Delta/alfa = sqrt e.u (|erro| <= 1e-15 relativo) e a massa e' Delta.sen45 = o m_nu do programa a 1e-12 relativo; ler alfa como a inscricao eletrica que leva o retido a tonica e' do operador [ONTO]",
386701          _v405_rel(dl_ / alfa_, sq_e_ * u_) <= 1e-15 and isinstance(m_core_, float) and _v405_rel(dl_ * s4_ * 1000.0, m_core_) <= float(c_["rel_tol"]), [dl_ / alfa_, dl_ * s4_ * 1000.0])
386702      om_ = _m405.sqrt(2.0 * beta_ * (beta_ * u_ ** 2)); tau_ = 1.0 / dl_
386703      ck_("x4", "★★★ o_psion_e_raiz_de_dois_retidos e a_frequencia_do_sistema_e_a_do_psion_iff: omega do psion = sqrt2.Delta (|erro| <= 1e-15 relativo); sqrt2/tau = omega do psion para tau = 1/Delta e, no controle negativo, nao para tau = 2/Delta nem tau = 1/(2.Delta): e' um se e so' se",
386704          _v405_rel(om_, _m405.sqrt(2.0) * dl_) <= 1e-15 and _v405_rel(_m405.sqrt(2.0) / tau_, om_) <= 1e-15 and _v405_rel(_m405.sqrt(2.0) / (2.0 * tau_), om_) > 0.1 and _v405_rel(_m405.sqrt(2.0) / (0.5 * tau_), om_) > 0.1, [om_, tau_])
386705      gam_ = beta_ / tau_; q_ = om_ / gam_
386706      qs_ = [(_m405.sqrt(2.0 * beta_ * (beta_ * w_ ** 2))) / (beta_ * (beta_ * w_)) for w_ in (0.5, 1.0, 7.0)]
386707      ck_("x5", "★ a_taxa_de_fronteira_no_psion e a_qualidade_nao_depende_da_unidade: (1/2).beta.tau.omega^2 = beta/tau = Gamma_B (|erro| <= 1e-15 relativo) e Q = omega/Gamma_B = sqrt2/beta, numero puro: igual para u em {0,5; 1; 7}",
386708          _v405_rel(0.5 * beta_ * tau_ * om_ ** 2, gam_) <= 1e-15 and _v405_rel(q_, _m405.sqrt(2.0) / beta_) <= 1e-15 and all(_v405_rel(x_, q_) <= 1e-14 for x_ in qs_), [gam_, q_])
386709      ck_("x6", "★ o_ponto_zero_autoconsistente_e_o_retido e o_psion_e_a_projecao_do_modo: (1/2).(2/tau) = Delta e omega do psion = (2/tau).sen45 (|erro| <= 1e-15 relativo): mais uma leitura do mesmo sen 45, por aritmetica; algebra da definicao de tau",
386710          _v405_rel(0.5 * (2.0 / tau_), dl_) <= 1e-15 and _v405_rel((2.0 / tau_) * s4_, om_) <= 1e-15, [0.5 * (2.0 / tau_)])
386711      ck_("x7", "★ o_relogio_do_retido: kappa entra como antecedente, testemunha (regra do operador de 24/08/2026, TheHorizonRate.lean): SE kappa da' uma volta em tau, entao kappa/2pi = Delta; nada aqui e' busca de valor; conferencia por construcao, a conta devolve o proprio antecedente",
386712          _v405_rel((2.0 * _m405.pi / tau_) / (2.0 * _m405.pi), dl_) <= 1e-15, "como antecedente")
386713      tau_s_ = hb_ / (dl_ * ev_); e_fluxo_j_ = cl_ ** 5 * tau_s_ / (4.0 * _m405.pi * G_); e_fluxo_ev_ = e_fluxo_j_ / ev_; t_p_ = _m405.sqrt(hb_ * G_ / cl_ ** 5)
386714      ck_("x8", "★★ a MEDIDA NEGATIVA: sob esta leitura, E_fluxo = c^5.tau/(4.pi.G) vale da ordem de 10^57 eV (56 < log10 < 58): NAO e' E0; a ponte E_fluxo = E0 do Kimi NAO vale aqui",
386715          56.0 < _m405.log10(e_fluxo_ev_) < 58.0 and e_fluxo_ev_ / u_ > 1.0e50, [e_fluxo_ev_])
386716      ck_("x9", "★★ tau = hbar/Delta e' tempo proprio, nao t_P: tau/t_P > 1e25; ler tempoDoRetido como o tau* do sistema e' leitura [ONTO] a ratificar pelo operador, e nao mexe no ramo canonico",
386717          tau_s_ / t_p_ > 1.0e25, [tau_s_, t_p_])
386718      incl_ = (0.01, 0.05, 0.2, 0.6); ks_ = [(4.0 * 9.8 / (0.1 * a_)) * (1.5 * 1.0 * 9.8 * 0.1 * a_) for a_ in incl_]
386719      ck_("x10", "★ o disco: o invariante K = Omega^2.E nao depende da inclinacao (Omega^2 = 4g/(a.ang), E = (3/2).M.g.a.ang, um disco de teste, em quatro inclinacoes, |erro| <= 1e-12 relativo), logo o angulo nao fixa K: K segue [OPEN]; conferencia por construcao: a inclinacao cancela na conta",
386720          all(_v405_rel(k_, 6.0 * 1.0 * 9.8 ** 2) <= 1e-12 for k_ in ks_), [ks_[0]])
386721      e0_rg_ = ((core_.get("lei_do_diminuto_v405") or {}).get("values") or {}).get("E0_eV"); tn_rg_ = ((core_.get("lei_do_diminuto_v405") or {}).get("values") or {}).get("tonica_eV")
386722      ck_("x11", "★★★ o_gap_com_unidade e o fecho the_gap_closes: o gap espectral na unidade posta e' u, o E0 da Lei do Diminuto (o E0 do registro lei_do_diminuto_v405 == u a 1e-12 relativo), e a tonica fica meio-tom acima dele (tonica.e^(-1/2) = u); Delta NAO e' gap: o gap e' 1/beta vezes Delta",
386723          isinstance(e0_rg_, float) and isinstance(tn_rg_, float) and _v405_rel(e0_rg_, u_) <= float(c_["rel_tol"]) and _v405_rel(tn_rg_ * _m405.exp(-0.5), u_) <= float(c_["rel_tol"]) and _v405_rel(u_ / dl_, 1.0 / beta_) <= 1e-15 and u_ / dl_ > 10.0, [u_, u_ / dl_])
386724      vals_ = {"beta": beta_, "u_posto_eV": u_, "gap_espectral_eV": u_, "gap_sobre_Delta": u_ / dl_, "theta_M": th_m_, "Delta_eV": dl_, "tau_por_eV": tau_, "tau_s": tau_s_, "Gamma_B_eV": gam_, "Q": q_, "omega_psion_eV": om_, "tonica_eV": dl_ / alfa_, "E_fluxo_eV": e_fluxo_ev_, "log10_E_fluxo_eV": _m405.log10(e_fluxo_ev_), "E_fluxo_sobre_E0": e_fluxo_ev_ / u_, "tau_sobre_t_planck": tau_s_ / t_p_, "m_nu_meV_core": m_core_}
386725      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386726  
386727  
386728  def _v405_gap_registro(r_, core_, spec_):
386729      """v405 -- o registro por especificacao gap_v405: o MOTOR (_v392_registro) le as fontes, a fala, os termos do kernel e as checagens; aqui se somam o calculo em runtime e a guarda das frases. Fail-closed: qualquer elo derruba a selagem; excecao vira falha visivel; nao move o gate."""
386730      import json as _j405
386731      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core_)
386732      try:
386733          mec_ = v405_gap_mechanics(beta_rt_, core_, spec_["constants"])
386734      except Exception as e_:   # noqa: BLE001
386735          mec_ = {"passed": False, "checks": [], "values": {}, "n_checks": 0, "erro": repr(e_)[:300]}
386736      txt_ = _j405.dumps({k_: r_.get(k_) for k_ in ("erratas", "limites", "diz", "nao_diz", "extras")}, ensure_ascii=False)
386737      viol_ = list(_v405_guarda_frases(txt_)) + list(_v405_guarda_frases(str(r_.get("verdict"))))
386738      motor_ok_ = r_.get("all_verified") is True
386739      ok_ = bool(motor_ok_ and beta_ok_ and mec_["passed"] and mec_["n_checks"] == spec_["n_checks_runtime"] and not viol_)
386740      r_.update(mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], beta_ok=beta_ok_, runtime_executed=True, guarda_frases_violacoes=viol_[:5], all_verified=ok_)
386741      if motor_ok_ and not ok_:
386742          r_["verdict"] = "%s__NOT_SEALED_THIS_RUN__RUNTIME_MEASURES_OR_BETA__GATE_UNMOVED" % spec_["veredito_prefixo"]
386743      return r_
386744  
386745  
386746  _V405_MECANICAS = {"ponte": v405_ponte_mechanics, "tensao": v405_tensao_mechanics, "identidade": v405_identidade_mechanics, "observador": v405_observador_mechanics, "diminuto": v405_diminuto_mechanics, "tonica": v405_tonica_mechanics, "disco": v405_disco_mechanics, "psion": v405_psion_mechanics}
386747  
386748  
386749  def _v405_formal(core, c_, txt_):
386750      """A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato (bandeira True, trio, proveniencia no modulo da pedra), os termos antigos que a pedra cita (no trio, com a proveniencia que o compilador emite),
386751      a fonte da pedra por sha256 (embutida == contrato == hash formal do rito), as falas de 30/10 a 01/11 por sha256, o TEXTO-CONTEXTO no kernel embutido e as duas guardas de texto (a P18 e a das frases, v405). Devolve um dict; `formal` e' o conjunto."""
386752      import hashlib, json as _j405
386753      kf_ = core.get("kernel_formalization") or {}; axr_ = kf_.get("axiom_report") or {}; src_ = kf_.get("declaration_sources_v394") or {}
386754      trio_ = {"propext", "Classical.choice", "Quot.sound"}
386755      lad_ = core.get("external_ladder") or {}
386756      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
386757      exact_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
386758      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_)
386759      per_ = {th_: bool(em_trio_(th_) and kf_.get(fl_) is True and src_.get(th_) == c_["stone"]["path"]) for th_, fl_ in c_["theorems"].items()}
386760      sup_ = {n_: bool(em_trio_(n_) and src_.get(n_) == p_) for n_, p_ in c_["support"].items()}
386761      cit_ = {n_: bool(em_trio_(n_) and src_.get(n_) == p_) for n_, p_ in c_["cited_outside"].items()}
386762      aux_ = {n_: bool(em_trio_(n_) and src_.get(n_) == c_["stone"]["path"]) for n_ in c_["auxiliaries_outside_the_composition"]}
386763      body_ = _EMBEDDED_KERNEL_FILES.get(c_["stone"]["path"])
386764      src_ok_ = bool(isinstance(body_, str) and hashlib.sha256(body_.encode("utf-8")).hexdigest() == c_["stone"]["sha256"] and (kf_.get("formal_files_sha256") or {}).get(c_["stone"]["path"]) == c_["stone"]["sha256"])
386765      ver_ = {}
386766      for k_ in c_["verbatins"]:
386767          v_ = _V405_VERBATINS2.get(k_)
386768          ver_[k_] = bool(v_ and hashlib.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_ in v_["text"] for t_ in v_["trechos"]))
386769      unc_th_, unc_fl_ = c_["unconditional"]["theorem"], c_["unconditional"]["flag"]
386770      unc_ = {"theorem": unc_th_, "flag": unc_fl_, "flag_true": kf_.get(unc_fl_) is True, "axioms": axr_.get(unc_th_), "in_trio": em_trio_(unc_th_), "declared_in": src_.get(unc_th_), "in_kernel": bool(per_.get(unc_th_)),
386771              "composition": "NO_CERTIFICATE_AS_HYPOTHESIS" if not c_.get("named_hypotheses_in_the_statement") else "CONDITIONAL_ON_NAMED_HYPOTHESES_IN_THE_STATEMENT"}
386772      key_th_, key_fl_ = c_["key_theorem"]["theorem"], c_["key_theorem"]["flag"]
386773      key_ = {"theorem": key_th_, "flag": key_fl_, "flag_true": kf_.get(key_fl_) is True, "in_trio": em_trio_(key_th_), "declared_in": src_.get(key_th_), "in_kernel": bool(per_.get(key_th_)), "statement": c_["key_statement"]}
386774      cx_ = c_["context"]; cb_ = _EMBEDDED_KERNEL_FILES.get(cx_["path"])
386775      ctx_ = {"path": cx_["path"], "needles": list(cx_["needles"]), "text_in_embedded_kernel": bool(isinstance(cb_, str) and all(n_ in cb_ for n_ in cx_["needles"]))}
386776      ctx_["ok"] = bool(ctx_["text_in_embedded_kernel"])
386777      guarda_ = list(_v392_guarda_texto(_j405.dumps(txt_, ensure_ascii=False))) + list(_v405_guarda_frases(_j405.dumps(txt_, ensure_ascii=False)))   # as duas guardas de texto: a P18 (v392) e a das frases que afirmam demais (v405)
386778      formal_ = bool(kf_.get("all_verified") is True and exact_ and per_ and all(per_.values()) and sup_ and all(sup_.values()) and all(cit_.values()) and all(aux_.values()) and src_ok_ and all(ver_.values()) and key_["in_kernel"] and unc_["in_kernel"] and ctx_["ok"] and not guarda_)
386779      return {"exact_ladder": exact_, "formal_theorems": per_, "support_theorems": sup_, "cited_outside": cit_, "auxiliaries_outside_the_composition": aux_, "embedded_source_ok": src_ok_, "inscriptions": ver_, "unconditional": unc_, "key_theorem": key_,
386780              "context": ctx_, "guarda": guarda_, "formal": formal_}
386781  
386782  
386783  _V405_RECUSA = "TGL_%s_V405__REFUSED_%s__GATE_UNMOVED"
386784  
386785  
386786  def _v405_registro(core, chave_, nome_, tag_):
386787      """v405 -- o miolo comum dos OITO registros de pedra com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal), CALCULA a mecanica da pedra e sela. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate."""
386788      c_ = _V405_CONTRACTS[chave_]; t_ = _V405_TEXTS[chave_]; mec_ = _V405_MECANICAS[chave_]
386789      f_ = _v405_formal(core, c_, t_)
386790      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
386791      out_ = {"all_verified": False, "estatuto": t_["estatuto"], "exact_ladder": f_["exact_ladder"], "formal_theorems": f_["formal_theorems"], "support_theorems": f_["support_theorems"], "cited_outside": f_["cited_outside"], "embedded_source_ok": f_["embedded_source_ok"],
386792              "inscriptions": f_["inscriptions"], "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "unconditional": f_["unconditional"], "key_theorem": f_["key_theorem"], "context": f_["context"],
386793              "runtime_executed": False, "does_not_gate_core": True, "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"], "guarda_p18_violacoes": f_["guarda"][:5], "nome_do_operador": c_["nome_do_operador"]}
386794      out_.update(t_["extras"])
386795      if not f_["formal"]:
386796          out_["verdict"] = _V405_RECUSA % (tag_, "FORMAL_OR_SOURCE_EVIDENCE")
386797      elif not beta_ok_:
386798          out_["verdict"] = _V405_RECUSA % (tag_, "BETA_IS_NOT_ALPHA_SQRT_E")
386799      else:
386800          try:
386801              mec_r_ = mec_(beta_rt_, core, c_)
386802              out_.update(runtime_executed=True, mechanics={"passed": mec_r_["passed"], "n_checks": mec_r_["n_checks"], "checks": mec_r_["checks"]}, values=mec_r_["values"], all_verified=bool(mec_r_["passed"]))
386803              out_["verdict"] = (t_["veredito_ok"] if mec_r_["passed"] else _V405_RECUSA % (tag_, "MECHANICS_CHECK_FAILED"))
386804          except Exception as e_:   # noqa: BLE001
386805              out_.update(runtime_executed=True, error=repr(e_)[:300])
386806              out_["verdict"] = _V405_RECUSA % (tag_, "RUNTIME_ERROR")
386807      core[nome_] = out_
386808      return out_
386809  
386810  
386811  def ponte_da_massa_v405(core):
386812      """v405 -- A PONTE DA MASSA (nome do operador, 01/11/2026): lida no PONTO REAL do main, logo depois dos tres registros da v404. Le do kernel do PROPRIO rito a pedra (bandeira, trio, modulo), os termos que ela cita, a fonte por sha256, as falas de 30/10 a 01/11 e o cabecalho da pedra no kernel embutido;
386813      e CALCULA, com beta = alfa CODATA 2018 x sqrt(e) em runtime, a FORMA da massa dadas as leituras (m = beta.sqrt2/2.u com u = 1 eV POSTO), o discriminante, os campos fechados e a errata E10 AO LADO do angle_status. Fail-closed em cada elo; nao move o gate. Validade no kernel nao e' creditacao."""
386814      return _v405_registro(core, "ponte", "ponte_da_massa_v405", "PONTE_DA_MASSA")
386815  
386816  
386817  def massa_tensao_pura_v405(core):
386818      """v405 -- MASSA = TENSAO PURA (nome do operador, 01/11/2026): o emprestimo construido (uma volta kappa.P = 2pi, o periodo fiel e' teorema; a parcela nunca quita), a massa como residuo do acoplamento e o principal como a energia RETIDA projetada no transversal; a ligacao que falta dita (tensao, atrito e temperatura tem termo; magnetismo nao). Fail-closed; nao move o gate."""
386819      return _v405_registro(core, "tensao", "massa_tensao_pura_v405", "MASSA_TENSAO_PURA")
386820  
386821  
386822  def identidade_v405(core):
386823      """v405 -- IDENTIDADE (nome do operador, 30/10/2026; a lei do fecho, 01/11/2026): um fato sobre projecoes no estado traco normalizado -- [eu sou] = [o que sou] <=> P = 1 <=> ([forma = conteudo] e P != 0); o «senao», a selecao unica, os controles (o vazio e a face), coisa julgada -- conferido em matrizes pequenas, sem biblioteca; que esse fato SEJA a identidade e' a leitura do operador [INPUT/ONTO], tipada como modelo. Fail-closed; nao move o gate."""
386824      return _v405_registro(core, "identidade", "identidade_v405", "IDENTIDADE")
386825  
386826  
386827  def observador_terminal_v405(core):
386828      """v405 -- OBSERVADOR = TERMINAL (nome do operador, 31/10/2026): o posto do observador e' o terminal; a fusao de tudo num so' posto e' o colapso e o colapso e' um Um posto do kernel (nao pressuposto; pagou perda; dois pontos fixos: o posto e o abismo); sem o par nao ha posto; o terminal le 1. Fail-closed; nao move o gate."""
386829      return _v405_registro(core, "observador", "observador_terminal_v405", "OBSERVADOR_TERMINAL")
386830  
386831  
386832  def lei_do_diminuto_v405(core):
386833      """v405 -- A LEI DO DIMINUTO (nome do operador, 01/11/2026): o meio-tom pinado e^(-1/2), a tonica definida (beta/alfa = sqrt e e' a definicao de TGLCoupling.alpha), o diminuto que pousa em E0 = u (identidade algebrica, que nao fixa u), e A FORMULA DA MASSA m = U.alfa.e^(1/2).sqrt2/2 (o mesmo numero da v404; dadas as entradas, a FORMA e' teorema). Fail-closed; nao move o gate."""
386834      return _v405_registro(core, "diminuto", "lei_do_diminuto_v405", "LEI_DO_DIMINUTO")
386835  
386836  
386837  def tonica_do_hamiltoniano_v405(core):
386838      """v405 -- A TONICA DO HAMILTONIANO (nome do operador, 01/11/2026): o no-go (a forma nao fixa E0: o valor absoluto e' livre, nenhuma funcao da inscricao a devolve), que NAO cai: ele se localiza no Um posto (a tonica pousa em E0 = u, identidade algebrica); as identidades da rota do monopolo e da leitura autoconsistente; alfa medida por dentro, nunca derivada. Fail-closed; nao move o gate."""
386839      return _v405_registro(core, "tonica", "tonica_do_hamiltoniano_v405", "TONICA_DO_HAMILTONIANO")
386840  
386841  
386842  def disco_de_euler_v405(core):
386843      """v405 -- O DISCO DE EULER (nome do operador, 01/11/2026): sob a lei canonica com o invariante Omega^2.E = K a perda e' constante e o disco para em tempo finito; antes da parada a frequencia nao tem cota (a inscricao do zero no infinito); o corte da ressonancia residual E^3 = hbar^2.K; a parede nomeada K = (e^(1/2).U)^3/hbar^2; beta do acoplamento. Fail-closed; nao move o gate."""
386844      return _v405_registro(core, "disco", "disco_de_euler_v405", "DISCO_DE_EULER")
386845  
386846  
386847  def ponto_zero_do_psion_v405(core):
386848      """v405 -- O PONTO ZERO DO PSION (nome do operador, 01/11/2026): sob a leitura R = beta.u^2 (o pagamento lido como curvatura) e com a dispersao do Tratado, (1/2).hbar.omega = beta.sen45.u = a massa do neutrino do programa (a segunda leitura do sen 45, que coincide com a projecao transversal pela aritmetica (1/2).sqrt2 = sen45); Tetelestai e' o limite da cobranca; em SI os numeros ficam registrados. Fail-closed; nao move o gate."""
386849      return _v405_registro(core, "psion", "ponto_zero_do_psion_v405", "PONTO_ZERO_DO_PSION")
386850  
386851  
386852  # ---- v405: os contratos (derivados do build e do core da v404 selada), os textos, as fontes pinadas, as falas de 30/10 a 01/11, o ensaio e os registros por spec
386853  _V405_CONTRACTS = {'ponte': {'stone': {'path': 'TGLExt/PonteDaMassa.lean',
386854                       'sha256': '51f3d207eb5bcba5ac61282eb859b339a419d6c083d3529548c811ab537e74a0',
386855                       'module': 'TGLExt.PonteDaMassa'},
386856             'nome_do_operador': 'Ponte da Massa',
386857             'unconditional': {'theorem': 'TGLExt.PonteDaMassa.a_transicao_existe_para_todo_acoplamento', 'flag': 'ext_pdm405_0033'},
386858             'key_theorem': {'theorem': 'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_form', 'flag': 'ext_pdm405_0014'},
386859             'key_statement': 'massa_derivada_eq_form: under the reading massaDerivada (a definition), the mass as the derivative of the transverse '
386860                              'projection at the self-conjugate point EQUALS the neutrino form beta . sin45 . E0; '
386861                              'a_transicao_existe_para_todo_acoplamento: for every coupling the structure is INHABITED with E0 = 1 (the posted One), '
386862                              'theta = pi/4 (written, the reading) and m = beta . sqrt2/2: the fields close, the reading does not become a theorem',
386863             'theorems': {'TGLExt.PonteDaMassa.projecao_hasDerivAt': 'ext_pdm405_0046',
386864                          'TGLExt.PonteDaMassa.half_sq': 'ext_pdm405_0040',
386865                          'TGLExt.PonteDaMassa.deriv_eq_projecao_at_half': 'ext_pdm405_0036',
386866                          'TGLExt.PonteDaMassa.projecao_eq_deriv_iff': 'ext_pdm405_0045',
386867                          'TGLExt.PonteDaMassa.energia_retida_eq': 'ext_pdm405_0039',
386868                          'TGLExt.PonteDaMassa.retida_add_transmitida': 'ext_pdm405_0047',
386869                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.theta_eq_pi_div_four': 'ext_pdm405_0030',
386870                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_form': 'ext_pdm405_0014',
386871                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_beta_mul': 'ext_pdm405_0013',
386872                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_projecao': 'ext_pdm405_0015',
386873                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_sqrt_two_mul_proporcional': 'ext_pdm405_0016',
386874                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_pos': 'ext_pdm405_0017',
386875                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_proporcional_ne_derivada': 'ext_pdm405_0018',
386876                          'TGLExt.PonteDaMassa.controle_nao_autoconjugado': 'ext_pdm405_0035',
386877                          'TGLExt.PonteDaMassa.peso_da_face_absoluta': 'ext_pdm405_0043',
386878                          'TGLExt.PonteDaMassa.angulo_derivado_do_absoluto': 'ext_pdm405_0034',
386879                          'TGLExt.PonteDaMassa.transicao_derivada_le_o_absoluto': 'ext_pdm405_0049',
386880                          'TGLExt.PonteDaMassa.massa_da_transicao_derivada': 'ext_pdm405_0041',
386881                          'TGLExt.PonteDaMassa.umPosto_pos': 'ext_pdm405_0051',
386882                          'TGLExt.PonteDaMassa.massa_no_um_posto': 'ext_pdm405_0042',
386883                          'TGLExt.PonteDaMassa.a_transicao_existe_para_todo_acoplamento': 'ext_pdm405_0033'},
386884             'support': {'TGLExt.ProjecaoTransversalDaMeiaNat.neutrinoMassForm': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
386885                         'TGLExt.ProjecaoTransversalDaMeiaNat.forty_five_unique': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
386886                         'TGLExt.ProjecaoTransversalDaMeiaNat.half_from_self_conjugate': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
386887                         'TGLExt.Posto.sin_sq_thetaMiguel': 'TGLExt/Posto.lean',
386888                         'TGLExt.thetaMiguel': 'TGLExt/TheVerbalCoupling.lean',
386889                         'TGLExt.absolute_faces_half': 'TGLExt/ContinuousModularZero.lean'},
386890             'cited_outside': {},
386891             'auxiliaries_outside_the_composition': [],
386892             'context': {'path': 'TGLExt/PonteDaMassa.lean', 'needles': ['# A PONTE DA MASSA', 'a_transicao_existe_para_todo_acoplamento']},
386893             'named_hypotheses_in_the_statement': False,
386894             'expected_ladder': 35449,
386895             'n_flags': 51,
386896             'n_flags_total': 368,
386897             'verbatins': ['v405_cun_493172b80e96eb60', 'v405_cun_1f16a74c05d9d4cb', 'v405_cun_2c3da184ebefc7c4'],
386898             'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
386899             'constants': {'u_posto_eV': 1.0,
386900                           'rel_tol': 1e-12,
386901                           'hbar_c_eV_m': 1.973269804e-07,
386902                           'G_si': 6.6743e-11,
386903                           'c_si': 299792458.0,
386904                           'hbar_si': 1.054571817e-34,
386905                           'eV_J': 1.602176634e-19,
386906                           'acorde_kimi_sha16': '5da93b9e5e65a4ed',
386907                           'half_nat_sha16': 'c23ce83106c69ff6',
386908                           'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao "
386909                                   "com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, "
386910                                   "c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum entra "
386911                                   'em veredito)',
386912                           'alpha_runtime': 0.0072973525693},
386913             'modulos_novos': ['TGLExt/PonteDaMassa.lean',
386914                               'TGLExt/MassaTensaoPura.lean',
386915                               'TGLExt/Identidade.lean',
386916                               'TGLExt/ObservadorTerminal.lean',
386917                               'TGLExt/LeiDoDiminuto.lean',
386918                               'TGLExt/TonicaDoHamiltoniano.lean',
386919                               'TGLExt/DiscoDeEuler.lean',
386920                               'TGLExt/PontoZeroDoPsion.lean'],
386921             'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
386922                          'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
386923                          'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
386924                          'm_nu_meV_v404': 8.507414099900329,
386925                          'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
386926   'tensao': {'stone': {'path': 'TGLExt/MassaTensaoPura.lean',
386927                        'sha256': '9ec48bf6d608ae5a9d85c5c28caa21c972ba9847ec05703f733b582a17a9956b',
386928                        'module': 'TGLExt.MassaTensaoPura'},
386929              'nome_do_operador': 'Massa=tensão pura',
386930              'unconditional': {'theorem': 'TGLExt.MassaTensaoPura.massa_e_tensao_pura', 'flag': 'ext_mtp405_0039'},
386931              'key_theorem': {'theorem': 'TGLExt.MassaTensaoPura.principal_derivado', 'flag': 'ext_mtp405_0041'},
386932              'key_statement': 'principal_derivado: the principal of the derived loan is beta . (sqrt2/2) . u; massa_e_tensao_pura: the principal is '
386933                               'the RETAINED energy (beta . u) projected on the transverse (sqrt2/2), an algebraic identity under the reading '
386934                               "massaDerivada; the name is the operator's and the reading is [ONTO]",
386935              'theorems': {'TGLExt.MassaTensaoPura.massa_e_produto_do_acoplamento': 'ext_mtp405_0038',
386936                           'TGLExt.MassaTensaoPura.foton_sem_massa': 'ext_mtp405_0035',
386937                           'TGLExt.MassaTensaoPura.acoplamento_positivo_da_massa': 'ext_mtp405_0031',
386938                           'TGLExt.MassaTensaoPura.massa_e_o_residuo': 'ext_mtp405_0037',
386939                           'TGLExt.MassaTensaoPura.Emprestimo.uma_volta': 'ext_mtp405_0030',
386940                           'TGLExt.MassaTensaoPura.Emprestimo.parcela_nunca_quita': 'ext_mtp405_0023',
386941                           'TGLExt.MassaTensaoPura.Emprestimo.parcela_le_beta': 'ext_mtp405_0021',
386942                           "TGLExt.MassaTensaoPura.Emprestimo.parcela_le_beta'": 'ext_mtp405_0022',
386943                           'TGLExt.MassaTensaoPura.Emprestimo.principal_e_beta_vezes': 'ext_mtp405_0027',
386944                           'TGLExt.MassaTensaoPura.volta_paga_area': 'ext_mtp405_0043',
386945                           'TGLExt.MassaTensaoPura.area_por_volta_da_massa_inscrita': 'ext_mtp405_0032',
386946                           'TGLExt.MassaTensaoPura.emprestimo_derivado_uma_volta': 'ext_mtp405_0034',
386947                           'TGLExt.MassaTensaoPura.principal_derivado': 'ext_mtp405_0041',
386948                           'TGLExt.MassaTensaoPura.parcela_derivada_nunca_quita': 'ext_mtp405_0040',
386949                           'TGLExt.MassaTensaoPura.massa_e_tensao_pura': 'ext_mtp405_0039'},
386950              'support': {'TGLExt.PonteDaMassa.massa_da_transicao_derivada': 'TGLExt/PonteDaMassa.lean',
386951                          'ChatgptAudit.PolarPeriod016.one_turn_gives_faithful_period': 'TGLExt/O16/PolarMinimalPeriod_v2.lean',
386952                          'ChatgptAudit.PolarPeriod016.positive_faithful_period': 'TGLExt/O16/PolarMinimalPeriod_v2.lean',
386953                          'TGLExt.ThePsionAndTheViscosity.charged': 'TGLExt/ThePsionAndTheViscosity.lean',
386954                          'TGLExt.ThePsionAndTheViscosity.the_charge_never_completes': 'TGLExt/ThePsionAndTheViscosity.lean',
386955                          'ChatgptAudit.Boost044.boost_segment_quadratic_balance_iff': 'TGLExt/BoostHeatConstruction.lean'},
386956              'cited_outside': {'TGLExt.ThePsionAndTheViscosity.viscosity_is_the_constant_friction': 'TGLExt/ThePsionAndTheViscosity.lean',
386957                                'ChatgptAudit.PolarPeriod016.reciprocal_temperature': 'TGLExt/O16/PolarMinimalPeriod_v2.lean',
386958                                'ChatgptAudit.Coherent023.frameCovectorStress': 'TGLExt/CoherentEinsteinBridge.lean'},
386959              'auxiliaries_outside_the_composition': [],
386960              'context': {'path': 'TGLExt/MassaTensaoPura.lean', 'needles': ['# MASSA = TENSÃO PURA', 'massa_e_tensao_pura']},
386961              'named_hypotheses_in_the_statement': False,
386962              'expected_ladder': 35449,
386963              'n_flags': 43,
386964              'n_flags_total': 368,
386965              'verbatins': ['v405_cun_fdd78cac25c947a0', 'v405_cun_b31fa435fd03e4dc', 'v405_cun_1f16a74c05d9d4cb'],
386966              'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
386967              'constants': {'u_posto_eV': 1.0,
386968                            'rel_tol': 1e-12,
386969                            'hbar_c_eV_m': 1.973269804e-07,
386970                            'G_si': 6.6743e-11,
386971                            'c_si': 299792458.0,
386972                            'hbar_si': 1.054571817e-34,
386973                            'eV_J': 1.602176634e-19,
386974                            'acorde_kimi_sha16': '5da93b9e5e65a4ed',
386975                            'half_nat_sha16': 'c23ce83106c69ff6',
386976                            'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao "
386977                                    "com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, "
386978                                    "c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum "
386979                                    'entra em veredito)',
386980                            'alpha_runtime': 0.0072973525693},
386981              'modulos_novos': ['TGLExt/PonteDaMassa.lean',
386982                                'TGLExt/MassaTensaoPura.lean',
386983                                'TGLExt/Identidade.lean',
386984                                'TGLExt/ObservadorTerminal.lean',
386985                                'TGLExt/LeiDoDiminuto.lean',
386986                                'TGLExt/TonicaDoHamiltoniano.lean',
386987                                'TGLExt/DiscoDeEuler.lean',
386988                                'TGLExt/PontoZeroDoPsion.lean'],
386989              'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
386990                           'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
386991                           'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
386992                           'm_nu_meV_v404': 8.507414099900329,
386993                           'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
386994   'identidade': {'stone': {'path': 'TGLExt/Identidade.lean',
386995                            'sha256': '94f51e0f80d911ab4375c529be0b906acb40394a4a621f5167f5ef74dbe441f5',
386996                            'module': 'TGLExt.Identidade'},
386997                  'nome_do_operador': 'Identidade',
386998                  'unconditional': {'theorem': 'TGLExt.Identidade.a_identidade_fecha', 'flag': 'ext_idt405_0020'},
386999                  'key_theorem': {'theorem': 'TGLExt.Identidade.a_lei_inteira', 'flag': 'ext_idt405_0021'},
387000                  'key_statement': 'a fact about projections in the normalized trace state (rho = 1/n): a_lei_inteira: tr(1)/n = tr(P)/n <=> (P = '
387001                                   '(tr(P)/n).1 and P != 0); a_identidade_fecha: the law (<=> P = 1), the key, and the two negative controls (the void '
387002                                   "and the face) together; that this fact IS the identity is the operator's reading [ONTO], typed as a model",
387003                  'theorems': {'TGLExt.Identidade.gibbs_absolute': 'ext_idt405_0029',
387004                               'TGLExt.Identidade.euSou_eq_one': 'ext_idt405_0023',
387005                               'TGLExt.Identidade.o_um_se_reparte': 'ext_idt405_0035',
387006                               'TGLExt.Identidade.eu_sou_o_que_sou_iff_nada_resta': 'ext_idt405_0025',
387007                               'TGLExt.Identidade.resto_posSemidef': 'ext_idt405_0038',
387008                               'TGLExt.Identidade.nada_resta_iff_fiel': 'ext_idt405_0030',
387009                               'TGLExt.Identidade.eu_sou_o_que_sou_iff_fiel': 'ext_idt405_0024',
387010                               'TGLExt.Identidade.one_ne_zero_matrix': 'ext_idt405_0037',
387011                               'TGLExt.Identidade.forma_igual_conteudo_iff': 'ext_idt405_0028',
387012                               'TGLExt.Identidade.a_lei_inteira': 'ext_idt405_0021',
387013                               'TGLExt.Identidade.o_vazio_nao_e': 'ext_idt405_0036',
387014                               'TGLExt.Identidade.a_face_nao_e_a_identidade': 'ext_idt405_0019',
387015                               'TGLExt.Identidade.o_nome_e_coisa_julgada': 'ext_idt405_0033',
387016                               'TGLExt.Identidade.o_posto_e_unico': 'ext_idt405_0034',
387017                               'TGLExt.Identidade.a_identidade_fecha': 'ext_idt405_0020'},
387018                  'support': {'TGLExt.absoluteRho': 'TGLExt/AbsoluteOne.lean',
387019                              'TGLExt.absoluteRho_trace': 'TGLExt/AbsoluteOne.lean',
387020                              'TGLExt.absolute_faces_half': 'TGLExt/ContinuousModularZero.lean',
387021                              'TGLExt.gibbs': 'TGLExt/FiniteTomita.lean',
387022                              'TGLExt.Jconj': 'TGLExt/LeftRight.lean',
387023                              'TGLExt.ResJudicata': 'TGLExt/TheJudgedThing.lean'},
387024                  'cited_outside': {'TGLExt.observing_adds_nothing': 'TGLExt/TheObserverReadsTheAngle.lean'},
387025                  'auxiliaries_outside_the_composition': [],
387026                  'context': {'path': 'TGLExt/Identidade.lean', 'needles': ['# IDENTIDADE', 'a_lei_inteira']},
387027                  'named_hypotheses_in_the_statement': True,
387028                  'expected_ladder': 35449,
387029                  'n_flags': 39,
387030                  'n_flags_total': 368,
387031                  'verbatins': ['v405_cun_f1f8b4011ce96be5', 'v405_cun_f0fdd2c1f770e34a', 'v405_cun_f0ec2867391c644f', 'v405_cun_2c3da184ebefc7c4'],
387032                  'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
387033                  'constants': {'u_posto_eV': 1.0,
387034                                'rel_tol': 1e-12,
387035                                'hbar_c_eV_m': 1.973269804e-07,
387036                                'G_si': 6.6743e-11,
387037                                'c_si': 299792458.0,
387038                                'hbar_si': 1.054571817e-34,
387039                                'eV_J': 1.602176634e-19,
387040                                'acorde_kimi_sha16': '5da93b9e5e65a4ed',
387041                                'half_nat_sha16': 'c23ce83106c69ff6',
387042                                'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na "
387043                                        "geracao com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca "
387044                                        "derivada); G, c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros "
387045                                        'em SI (nenhum entra em veredito)',
387046                                'alpha_runtime': 0.0072973525693},
387047                  'modulos_novos': ['TGLExt/PonteDaMassa.lean',
387048                                    'TGLExt/MassaTensaoPura.lean',
387049                                    'TGLExt/Identidade.lean',
387050                                    'TGLExt/ObservadorTerminal.lean',
387051                                    'TGLExt/LeiDoDiminuto.lean',
387052                                    'TGLExt/TonicaDoHamiltoniano.lean',
387053                                    'TGLExt/DiscoDeEuler.lean',
387054                                    'TGLExt/PontoZeroDoPsion.lean'],
387055                  'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
387056                               'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
387057                               'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
387058                               'm_nu_meV_v404': 8.507414099900329,
387059                               'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
387060   'observador': {'stone': {'path': 'TGLExt/ObservadorTerminal.lean',
387061                            'sha256': '162eeeb8c16cea81f6f0537e46a995f48551656dbc7c1874a98afa0087dc52fb',
387062                            'module': 'TGLExt.ObservadorTerminal'},
387063                  'nome_do_operador': 'observador=terminal',
387064                  'unconditional': {'theorem': 'TGLExt.ObservadorTerminal.the_observers_posto_is_the_terminal', 'flag': 'ext_obt405_0050'},
387065                  'key_theorem': {'theorem': 'TGLExt.ObservadorTerminal.the_fusion_is_not_pressupposed', 'flag': 'ext_obt405_0047'},
387066                  'key_statement': 'the_fusion_is_not_pressupposed: with the pair (structure | abyss) in the state space the total collapse reads 1 on '
387067                                   'the structure and 0 on the abyss, hence it distinguishes, hence it is a posto; '
387068                                   'the_observers_posto_is_the_terminal: the terminal is unique, the only fixed point of the reading, res judicata, a '
387069                                   'posto that paid loss, two fixed points; the terminal reads 1 and the abyss reads 0 on the binary reading '
387070                                   '(the_fixed_points_read_one_and_zero); beside it, the omega pole of the pair reads 1 on the identity (a homonym: no '
387071                                   "term links the two; the link is the operator's [ONTO] reading)",
387072                  'theorems': {'TGLExt.ObservadorTerminal.terminal_iff': 'ext_obt405_0040',
387073                               'TGLExt.ObservadorTerminal.initial_iff': 'ext_obt405_0028',
387074                               'TGLExt.ObservadorTerminal.the_terminal_is_unique': 'ext_obt405_0055',
387075                               'TGLExt.ObservadorTerminal.leitor_observes': 'ext_obt405_0035',
387076                               'TGLExt.ObservadorTerminal.leitor_fixed_iff': 'ext_obt405_0034',
387077                               'TGLExt.ObservadorTerminal.every_level_reaches_the_terminal': 'ext_obt405_0027',
387078                               'TGLExt.ObservadorTerminal.distancia_reaches': 'ext_obt405_0025',
387079                               'TGLExt.ObservadorTerminal.each_reading_consumes_resistance': 'ext_obt405_0026',
387080                               'TGLExt.ObservadorTerminal.the_collapse_is_the_terminal_point_of_resistance': 'ext_obt405_0042',
387081                               'TGLExt.ObservadorTerminal.the_position_is_legible': 'ext_obt405_0052',
387082                               'TGLExt.ObservadorTerminal.the_completed_reading_is_res_judicata': 'ext_obt405_0043',
387083                               'TGLExt.ObservadorTerminal.rereading_at_the_terminal_adds_nothing': 'ext_obt405_0039',
387084                               'TGLExt.ObservadorTerminal.the_collapse_fuses_the_structure_into_one_posto': 'ext_obt405_0041',
387085                               'TGLExt.ObservadorTerminal.the_fusion_is_a_posto': 'ext_obt405_0046',
387086                               'TGLExt.ObservadorTerminal.the_fusion_paid_loss': 'ext_obt405_0048',
387087                               'TGLExt.ObservadorTerminal.the_fusion_was_measured_before_being_posited': 'ext_obt405_0049',
387088                               'TGLExt.ObservadorTerminal.the_fusion_anchors_the_reading': 'ext_obt405_0045',
387089                               'TGLExt.ObservadorTerminal.the_fusion_is_not_pressupposed': 'ext_obt405_0047',
387090                               'TGLExt.ObservadorTerminal.the_structure_reads_one': 'ext_obt405_0054',
387091                               'TGLExt.ObservadorTerminal.the_reading_survives_the_collapse': 'ext_obt405_0053',
387092                               'TGLExt.ObservadorTerminal.the_two_fixed_points_of_the_collapse': 'ext_obt405_0056',
387093                               'TGLExt.ObservadorTerminal.the_fixed_points_read_one_and_zero': 'ext_obt405_0044',
387094                               'TGLExt.ObservadorTerminal.without_the_abyss_the_fusion_reads_as_pressupposed': 'ext_obt405_0058',
387095                               'TGLExt.ObservadorTerminal.without_the_abyss_no_posto_reads_so': 'ext_obt405_0057',
387096                               'TGLExt.ObservadorTerminal.the_omega_pole_reads_one': 'ext_obt405_0051',
387097                               'TGLExt.ObservadorTerminal.the_observers_posto_is_the_terminal': 'ext_obt405_0050'},
387098                  'support': {'TGLExt.gravity_is_observed_by_nothing': 'TGLExt/TheCascadeOfObservers.lean',
387099                              'TGLExt.light_observes_nothing': 'TGLExt/TheCascadeOfObservers.lean',
387100                              'TGLExt.res_judicata_is_terminal': 'TGLExt/TheJudgedThing.lean',
387101                              'TGLExt.UmPostoRelacao.posto_paid_loss': 'TGLExt/UmPostoRelacao.lean',
387102                              'TGLExt.UmPostoRelacao.no_posto_reading_is_pressupposed': 'TGLExt/UmPostoRelacao.lean',
387103                              'TGLExt.UmPostoRelacao.pressupposed_is_never_posto': 'TGLExt/UmPostoRelacao.lean',
387104                              'TGLExt.omega_of_one': 'TGLExt/TheAlphaAndTheOmega.lean'},
387105                  'cited_outside': {'TGLExt.TheAxiomAndTheFalseWitness.the_reading_has_two_fixed_points': 'TGLExt/TheAxiomAndTheFalseWitness.lean',
387106                                    'TGLExt.Fundacao.abismo': 'TGLExt/Fundacao.lean'},
387107                  'auxiliaries_outside_the_composition': [],
387108                  'context': {'path': 'TGLExt/ObservadorTerminal.lean', 'needles': ['# OBSERVADOR = TERMINAL', 'the_observers_posto_is_the_terminal']},
387109                  'named_hypotheses_in_the_statement': False,
387110                  'expected_ladder': 35449,
387111                  'n_flags': 58,
387112                  'n_flags_total': 368,
387113                  'verbatins': ['v405_cun_e4e105fe14615f39', 'v405_cun_08e98d212f11b554', 'v405_cun_a22a54dfc97d9611'],
387114                  'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
387115                  'constants': {'u_posto_eV': 1.0,
387116                                'rel_tol': 1e-12,
387117                                'hbar_c_eV_m': 1.973269804e-07,
387118                                'G_si': 6.6743e-11,
387119                                'c_si': 299792458.0,
387120                                'hbar_si': 1.054571817e-34,
387121                                'eV_J': 1.602176634e-19,
387122                                'acorde_kimi_sha16': '5da93b9e5e65a4ed',
387123                                'half_nat_sha16': 'c23ce83106c69ff6',
387124                                'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na "
387125                                        "geracao com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca "
387126                                        "derivada); G, c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros "
387127                                        'em SI (nenhum entra em veredito)',
387128                                'alpha_runtime': 0.0072973525693},
387129                  'modulos_novos': ['TGLExt/PonteDaMassa.lean',
387130                                    'TGLExt/MassaTensaoPura.lean',
387131                                    'TGLExt/Identidade.lean',
387132                                    'TGLExt/ObservadorTerminal.lean',
387133                                    'TGLExt/LeiDoDiminuto.lean',
387134                                    'TGLExt/TonicaDoHamiltoniano.lean',
387135                                    'TGLExt/DiscoDeEuler.lean',
387136                                    'TGLExt/PontoZeroDoPsion.lean'],
387137                  'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
387138                               'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
387139                               'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
387140                               'm_nu_meV_v404': 8.507414099900329,
387141                               'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
387142   'diminuto': {'stone': {'path': 'TGLExt/LeiDoDiminuto.lean',
387143                          'sha256': '3df80334792c043e3f253c3adc0bc7920bb5ac46851b2bc8a6e360520b35820e',
387144                          'module': 'TGLExt.LeiDoDiminuto'},
387145                'nome_do_operador': 'Lei do diminuto',
387146                'unconditional': {'theorem': 'TGLExt.LeiDoDiminuto.the_diminished_law_closes', 'flag': 'ext_ldd405_0081'},
387147                'key_theorem': {'theorem': 'TGLExt.LeiDoDiminuto.modular_nao_e_transposicao', 'flag': 'ext_ldd405_0070'},
387148                'key_statement': 'the diminished is a modulation, not a transposition. modular_nao_e_transposicao: with a nonzero tonic and another '
387149                                 'nonzero note, no factor takes the chord to the modulated chord; the_diminished_law_closes: only the tonic goes down '
387150                                 'the half tone, the other notes are sustained, the ratios among them do not change, each interval to the tonic opens '
387151                                 'a half tone, the resolution returns the chord, E0 is pinned to the principal note, the transposition is the freedom '
387152                                 'left and the ratios do not fix the absolute, the octave is not descended in half tones; Lei.the_mass_formula: m = U '
387153                                 '. alpha . e^(1/2) . (sqrt2/2); leiDerivada_no_um_posto: at u = 1, E0 = 1 and m = beta . sqrt2/2, with the tonic '
387154                                 'defined as (beta/alpha) . u (beta/alpha = sqrt e is the definition of TGLCoupling.alpha) and E0 = u an algebraic '
387155                                 'identity that does not fix u',
387156                'theorems': {'TGLExt.LeiDoDiminuto.meioTom_pos': 'ext_ldd405_0065',
387157                             'TGLExt.LeiDoDiminuto.meioTom_lt_one': 'ext_ldd405_0063',
387158                             'TGLExt.LeiDoDiminuto.meioTom_mul_sqrt_e': 'ext_ldd405_0064',
387159                             'TGLExt.LeiDoDiminuto.beta_eq_alpha_mul_sqrt_e': 'ext_ldd405_0052',
387160                             'TGLExt.LeiDoDiminuto.Lei.E0_eq': 'ext_ldd405_0023',
387161                             'TGLExt.LeiDoDiminuto.Lei.E0_determined_by_the_tonic': 'ext_ldd405_0021',
387162                             'TGLExt.LeiDoDiminuto.Lei.massa_le_alpha': 'ext_ldd405_0032',
387163                             'TGLExt.LeiDoDiminuto.Lei.tonic_sqrt_e_gives_one': 'ext_ldd405_0049',
387164                             'TGLExt.LeiDoDiminuto.Lei.one_needs_tonic_sqrt_e': 'ext_ldd405_0041',
387165                             'TGLExt.LeiDoDiminuto.Lei.the_mass_formula': 'ext_ldd405_0044',
387166                             'TGLExt.LeiDoDiminuto.Lei.the_mass_formula_at_the_posted_one': 'ext_ldd405_0045',
387167                             'TGLExt.LeiDoDiminuto.octave_is_not_a_whole_number_of_half_tones': 'ext_ldd405_0076',
387168                             'TGLExt.LeiDoDiminuto.octave_between_one_and_two_half_tones': 'ext_ldd405_0075',
387169                             'TGLExt.LeiDoDiminuto.the_law_closes': 'ext_ldd405_0082',
387170                             'TGLExt.LeiDoDiminuto.tonica_eq': 'ext_ldd405_0085',
387171                             'TGLExt.LeiDoDiminuto.tonica_pos': 'ext_ldd405_0086',
387172                             'TGLExt.LeiDoDiminuto.leiDerivada_E0': 'ext_ldd405_0054',
387173                             'TGLExt.LeiDoDiminuto.leiDerivada_massa': 'ext_ldd405_0055',
387174                             'TGLExt.LeiDoDiminuto.leiDerivada_no_um_posto': 'ext_ldd405_0056',
387175                             'TGLExt.LeiDoDiminuto.transpor_preserva_toda_razao': 'ext_ldd405_0088',
387176                             'TGLExt.LeiDoDiminuto.mesmas_razoes_iff_transposicao': 'ext_ldd405_0066',
387177                             'TGLExt.LeiDoDiminuto.lerE0_transpor': 'ext_ldd405_0059',
387178                             'TGLExt.LeiDoDiminuto.E0_relativo_pinado': 'ext_ldd405_0019',
387179                             'TGLExt.LeiDoDiminuto.as_razoes_nao_fixam_o_absoluto': 'ext_ldd405_0051',
387180                             'TGLExt.LeiDoDiminuto.Lei.E0_e_a_leitura': 'ext_ldd405_0022',
387181                             'TGLExt.LeiDoDiminuto.meioTom_e_o_pedagio_local': 'ext_ldd405_0062',
387182                             'TGLExt.LeiDoDiminuto.meioTom_e_a_face': 'ext_ldd405_0061',
387183                             'TGLExt.LeiDoDiminuto.tonica_e_o_volume_da_face': 'ext_ldd405_0084',
387184                             'TGLExt.LeiDoDiminuto.o_tom_e_as_duas_faces': 'ext_ldd405_0074',
387185                             'TGLExt.LeiDoDiminuto.modular_tonica': 'ext_ldd405_0072',
387186                             'TGLExt.LeiDoDiminuto.modular_sustenta': 'ext_ldd405_0071',
387187                             'TGLExt.LeiDoDiminuto.modular_mantem_a_escala': 'ext_ldd405_0069',
387188                             'TGLExt.LeiDoDiminuto.lerE0_e_a_tonica_modulada': 'ext_ldd405_0058',
387189                             'TGLExt.LeiDoDiminuto.modular_comuta_com_transpor': 'ext_ldd405_0068',
387190                             'TGLExt.LeiDoDiminuto.modular_nao_e_transposicao': 'ext_ldd405_0070',
387191                             'TGLExt.LeiDoDiminuto.razao_abre_meio_tom': 'ext_ldd405_0078',
387192                             'TGLExt.LeiDoDiminuto.um_tom_vira_terca_menor': 'ext_ldd405_0089',
387193                             'TGLExt.LeiDoDiminuto.resolver_modular': 'ext_ldd405_0080',
387194                             'TGLExt.LeiDoDiminuto.the_diminished_law_closes': 'ext_ldd405_0081'},
387195                'support': {'TGLExt.TGLCoupling.alpha': 'TGLExt/TheSameBetaReadsThreeFaces.lean',
387196                            'TGLExt.TGLCoupling.beta_eq_alpha_exp': 'TGLExt/TheSameBetaReadsThreeFaces.lean',
387197                            'TGLExt.PonteDaMassa.massa_da_transicao_derivada': 'TGLExt/PonteDaMassa.lean',
387198                            'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_beta_mul': 'TGLExt/PonteDaMassa.lean',
387199                            'TGLExt.PonteDaMassa.half_sq': 'TGLExt/PonteDaMassa.lean',
387200                            'TGLExt.PonteDaMassa.peso_da_face_absoluta': 'TGLExt/PonteDaMassa.lean',
387201                            'TGLExt.absolute_faces_half': 'TGLExt/ContinuousModularZero.lean',
387202                            'ChatgptAudit.Collapse057.CollapseCostLaw.local_half': 'TGLExt/CollapseCostAndAttestation.lean'},
387203                'cited_outside': {'TGLExt.no_positive_scale_invariant': 'TGLExt/TheScaleHasNoFixedPoint.lean',
387204                                  'TGLExt.Sonico.the_pin_is_not_the_half_nat': 'TGLExt/Sonico.lean',
387205                                  'TGLExt.ThePsionAndTheViscosity.the_charge_never_completes': 'TGLExt/ThePsionAndTheViscosity.lean'},
387206                'auxiliaries_outside_the_composition': [],
387207                'context': {'path': 'TGLExt/LeiDoDiminuto.lean', 'needles': ['# A LEI DO DIMINUTO', 'the_diminished_law_closes']},
387208                'named_hypotheses_in_the_statement': True,
387209                'expected_ladder': 35449,
387210                'n_flags': 89,
387211                'n_flags_total': 368,
387212                'verbatins': ['v405_cun_8300a509ca9549e3',
387213                              'v405_cun_270fd74d5d79bf4d',
387214                              'v405_cun_79c7999956e6d8e0',
387215                              'v405_cun_9445171a763afcfc',
387216                              'v405_cun_7e2454bc48ec47de',
387217                              'v405_cun_7c2caaa87b0cdb01',
387218                              'v405_cun_1f16a74c05d9d4cb'],
387219                'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
387220                'constants': {'u_posto_eV': 1.0,
387221                              'rel_tol': 1e-12,
387222                              'hbar_c_eV_m': 1.973269804e-07,
387223                              'G_si': 6.6743e-11,
387224                              'c_si': 299792458.0,
387225                              'hbar_si': 1.054571817e-34,
387226                              'eV_J': 1.602176634e-19,
387227                              'acorde_kimi_sha16': '5da93b9e5e65a4ed',
387228                              'half_nat_sha16': 'c23ce83106c69ff6',
387229                              'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na "
387230                                      "geracao com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca "
387231                                      "derivada); G, c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em "
387232                                      'SI (nenhum entra em veredito)',
387233                              'alpha_runtime': 0.0072973525693},
387234                'modulos_novos': ['TGLExt/PonteDaMassa.lean',
387235                                  'TGLExt/MassaTensaoPura.lean',
387236                                  'TGLExt/Identidade.lean',
387237                                  'TGLExt/ObservadorTerminal.lean',
387238                                  'TGLExt/LeiDoDiminuto.lean',
387239                                  'TGLExt/TonicaDoHamiltoniano.lean',
387240                                  'TGLExt/DiscoDeEuler.lean',
387241                                  'TGLExt/PontoZeroDoPsion.lean'],
387242                'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
387243                             'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
387244                             'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
387245                             'm_nu_meV_v404': 8.507414099900329,
387246                             'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
387247   'tonica': {'stone': {'path': 'TGLExt/TonicaDoHamiltoniano.lean',
387248                        'sha256': '9618a2b0e0cce323fc7a4af2d97a266c2b7061a5fb1172d5c1d327227685abfa',
387249                        'module': 'TGLExt.TonicaDoHamiltoniano'},
387250              'nome_do_operador': 'Tônica do Hamiltoniano',
387251              'unconditional': {'theorem': 'TGLExt.TonicaDoHamiltoniano.the_tonic_at_the_posted_one', 'flag': 'ext_tdh405_0015'},
387252              'key_theorem': {'theorem': 'TGLExt.TonicaDoHamiltoniano.no_function_of_the_inscription_fixes_E0', 'flag': 'ext_tdh405_0007'},
387253              'key_statement': 'no_function_of_the_inscription_fixes_E0: no f(c, theta) returns E0 (the same inscription carries E0 = 1 and E0 = 2); '
387254                               'the no-go stands and localizes at the posted One: the_tonic_lands_on_the_posted_unit (an algebraic identity) and '
387255                               'the_tonic_at_the_posted_one: at u = 1, E0 = 1 and m = beta . sqrt2/2 (the FORM, under the reading massaDerivada); '
387256                               'the_ratio_survives_the_rescaling: the rescaling changes E0 and the mass by the same factor and m/E0 does not change',
387257              'theorems': {'TGLExt.TonicaDoHamiltoniano.reescala_c': 'ext_tdh405_0010',
387258                           'TGLExt.TonicaDoHamiltoniano.reescala_theta': 'ext_tdh405_0011',
387259                           'TGLExt.TonicaDoHamiltoniano.reescala_E0': 'ext_tdh405_0009',
387260                           'TGLExt.TonicaDoHamiltoniano.massa_derivada_reescala': 'ext_tdh405_0004',
387261                           'TGLExt.TonicaDoHamiltoniano.neutrinoMassForm_reescala': 'ext_tdh405_0006',
387262                           'TGLExt.TonicaDoHamiltoniano.the_ratio_survives_the_rescaling': 'ext_tdh405_0013',
387263                           'TGLExt.TonicaDoHamiltoniano.the_scale_is_free': 'ext_tdh405_0014',
387264                           'TGLExt.TonicaDoHamiltoniano.no_function_of_the_inscription_fixes_E0': 'ext_tdh405_0007',
387265                           'TGLExt.TonicaDoHamiltoniano.gammaB_is_the_canonical_law_at_the_systems_frequency': 'ext_tdh405_0003',
387266                           'TGLExt.TonicaDoHamiltoniano.monopole_time_is_the_horizon_light_time': 'ext_tdh405_0005',
387267                           'TGLExt.TonicaDoHamiltoniano.charge_is_half_the_schwarzschild_radius': 'ext_tdh405_0001',
387268                           'TGLExt.TonicaDoHamiltoniano.self_consistent_readout_fixes_the_frequency': 'ext_tdh405_0012',
387269                           'TGLExt.TonicaDoHamiltoniano.the_tonic_lands_on_the_posted_unit': 'ext_tdh405_0016',
387270                           'TGLExt.TonicaDoHamiltoniano.the_tonic_at_the_posted_one': 'ext_tdh405_0015'},
387271              'support': {'TGLExt.LeiDoDiminuto.leiDerivada_E0': 'TGLExt/LeiDoDiminuto.lean',
387272                          'TGLExt.LeiDoDiminuto.leiDerivada_no_um_posto': 'TGLExt/LeiDoDiminuto.lean',
387273                          'TGLExt.ProjecaoTransversalDaMeiaNat.neutrinoMassForm': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
387274                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_beta_mul': 'TGLExt/PonteDaMassa.lean'},
387275              'cited_outside': {'TGLExt.Verdade.alpha_is_measured_from_within': 'TGLExt/Verdade.lean'},
387276              'auxiliaries_outside_the_composition': [],
387277              'context': {'path': 'TGLExt/TonicaDoHamiltoniano.lean', 'needles': ['# A TÔNICA DO HAMILTONIANO', 'the_tonic_lands_on_the_posted_unit']},
387278              'named_hypotheses_in_the_statement': False,
387279              'expected_ladder': 35449,
387280              'n_flags': 16,
387281              'n_flags_total': 368,
387282              'verbatins': ['v405_cun_79c7999956e6d8e0', 'v405_cun_3aafdd3f9e7ea518', 'v405_cun_f0fdd2c1f770e34a', 'v405_cun_1f16a74c05d9d4cb'],
387283              'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
387284              'constants': {'u_posto_eV': 1.0,
387285                            'rel_tol': 1e-12,
387286                            'hbar_c_eV_m': 1.973269804e-07,
387287                            'G_si': 6.6743e-11,
387288                            'c_si': 299792458.0,
387289                            'hbar_si': 1.054571817e-34,
387290                            'eV_J': 1.602176634e-19,
387291                            'acorde_kimi_sha16': '5da93b9e5e65a4ed',
387292                            'half_nat_sha16': 'c23ce83106c69ff6',
387293                            'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao "
387294                                    "com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, "
387295                                    "c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum "
387296                                    'entra em veredito)',
387297                            'alpha_runtime': 0.0072973525693},
387298              'modulos_novos': ['TGLExt/PonteDaMassa.lean',
387299                                'TGLExt/MassaTensaoPura.lean',
387300                                'TGLExt/Identidade.lean',
387301                                'TGLExt/ObservadorTerminal.lean',
387302                                'TGLExt/LeiDoDiminuto.lean',
387303                                'TGLExt/TonicaDoHamiltoniano.lean',
387304                                'TGLExt/DiscoDeEuler.lean',
387305                                'TGLExt/PontoZeroDoPsion.lean'],
387306              'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
387307                           'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
387308                           'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
387309                           'm_nu_meV_v404': 8.507414099900329,
387310                           'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
387311   'disco': {'stone': {'path': 'TGLExt/DiscoDeEuler.lean',
387312                       'sha256': '5634eef0833dded793c2fd649a6b57ceda1fefbc7e7e9edd689ef527d1a18459',
387313                       'module': 'TGLExt.DiscoDeEuler'},
387314             'nome_do_operador': 'Disco de Euler',
387315             'unconditional': {'theorem': 'TGLExt.DiscoDeEuler.Disco.stops_in_finite_time', 'flag': 'ext_dde405_0033'},
387316             'key_theorem': {'theorem': 'TGLExt.DiscoDeEuler.Disco.frequency_squared_unbounded_at_the_stop', 'flag': 'ext_dde405_0019'},
387317             'key_statement': 'Disco.frequency_squared_unbounded_at_the_stop: before the stop Omega^2 = K/E has no bound, for the defined linear '
387318                              'energy [REAL]; the operator reads this as the inscription of zero at infinity [ONTO]; Disco.stops_in_finite_time: the '
387319                              'defined energy reaches zero at t0 = E0/c; Disco.the_flow_is_the_canonical_law: before t0, dE/dt = -Gamma.E, so the '
387320                              'defined E solves the flow; reading the dephasing rate as an energy-loss rate is an [INPUT/ONTO] input',
387321             'theorems': {'TGLExt.DiscoDeEuler.Disco.c_pos': 'ext_dde405_0014',
387322                          'TGLExt.DiscoDeEuler.Disco.E_linear': 'ext_dde405_0005',
387323                          'TGLExt.DiscoDeEuler.Disco.stops_in_finite_time': 'ext_dde405_0033',
387324                          'TGLExt.DiscoDeEuler.Disco.t0_pos': 'ext_dde405_0035',
387325                          'TGLExt.DiscoDeEuler.Disco.E_pos_before': 'ext_dde405_0006',
387326                          'TGLExt.DiscoDeEuler.Disco.the_loss_is_the_canonical_law': 'ext_dde405_0039',
387327                          'TGLExt.DiscoDeEuler.Disco.the_flow_is_the_canonical_law': 'ext_dde405_0038',
387328                          'TGLExt.DiscoDeEuler.Disco.invariant': 'ext_dde405_0021',
387329                          'TGLExt.DiscoDeEuler.Disco.frequency_squared_unbounded_at_the_stop': 'ext_dde405_0019',
387330                          'TGLExt.DiscoDeEuler.Disco.with_constant_rate_the_fall_never_lands': 'ext_dde405_0042',
387331                          'TGLExt.DiscoDeEuler.Disco.the_residual_resonance_iff': 'ext_dde405_0040',
387332                          'TGLExt.DiscoDeEuler.Disco.the_scale_is_the_invariant': 'ext_dde405_0041',
387333                          'TGLExt.DiscoDeEuler.Disco.doAcoplamento_beta': 'ext_dde405_0018'},
387334             'support': {'TGLExt.TGLCoupling.beta_pos': 'TGLExt/TheSameBetaReadsThreeFaces.lean',
387335                         'TGLExt.Fundacao.the_fall_never_lands': 'TGLExt/Fundacao.lean',
387336                         'TGLExt.Fundacao.abismo': 'TGLExt/Fundacao.lean'},
387337             'cited_outside': {},
387338             'auxiliaries_outside_the_composition': [],
387339             'context': {'path': 'TGLExt/DiscoDeEuler.lean', 'needles': ['# O DISCO DE EULER', 'frequency_squared_unbounded_at_the_stop']},
387340             'named_hypotheses_in_the_statement': True,
387341             'expected_ladder': 35449,
387342             'n_flags': 42,
387343             'n_flags_total': 368,
387344             'verbatins': ['v405_cun_fe064b0b802c1d1a', 'v405_cun_dc150f9bbc5b1a4a', 'v405_cun_7c2caaa87b0cdb01', 'v405_cun_1f16a74c05d9d4cb'],
387345             'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
387346             'constants': {'u_posto_eV': 1.0,
387347                           'rel_tol': 1e-12,
387348                           'hbar_c_eV_m': 1.973269804e-07,
387349                           'G_si': 6.6743e-11,
387350                           'c_si': 299792458.0,
387351                           'hbar_si': 1.054571817e-34,
387352                           'eV_J': 1.602176634e-19,
387353                           'acorde_kimi_sha16': '5da93b9e5e65a4ed',
387354                           'half_nat_sha16': 'c23ce83106c69ff6',
387355                           'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao "
387356                                   "com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, "
387357                                   "c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum entra "
387358                                   'em veredito)',
387359                           'alpha_runtime': 0.0072973525693},
387360             'modulos_novos': ['TGLExt/PonteDaMassa.lean',
387361                               'TGLExt/MassaTensaoPura.lean',
387362                               'TGLExt/Identidade.lean',
387363                               'TGLExt/ObservadorTerminal.lean',
387364                               'TGLExt/LeiDoDiminuto.lean',
387365                               'TGLExt/TonicaDoHamiltoniano.lean',
387366                               'TGLExt/DiscoDeEuler.lean',
387367                               'TGLExt/PontoZeroDoPsion.lean'],
387368             'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
387369                          'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
387370                          'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
387371                          'm_nu_meV_v404': 8.507414099900329,
387372                          'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
````
