<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 497 de 542 · reading edition, part 497 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 454.595 a 455.485 do um.py; bytes [80621041, 80694732) da fonte (o original exato desta faixa: `curl -L -r 80621041-80694731 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V395_GUARDA_FORMAL` (l. 454.637), `psibit_v395` (l. 454.640), `_V395_PSIBIT_CONTRACT` (l. 454.707), `_V395_PSIBIT_TEXT` (l. 454.747), `_V395_FONTES` (l. 454.786), `_V395_VERBATINS2` (l. 454.812), `_V395_SPECS` (l. 454.859), `_V395_NOMES_REGISTROS` (l. 455.168), `_v395_rodar_specs` (l. 455.173), `_V394_FORMAL_CONTRACT` (l. 455.189), `_V394_INSCRIPTIONS` (l. 455.305), `V394PhysicalContractError` (l. 455.366) e mais 4
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0496.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0498.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0497.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
454595      a1_, a2_, a3_ = _v395_orbit(th_), _v395_orbit(-th_), _v395_orbit(pi_ - th_)
454596      w1_, w2_, w3_ = a1_[0] ** 2, a2_[0] ** 2, a3_[0] ** 2
454597      ck_("m5", "o PAR e' necessario: o peso sozinho, peso + Palavra e peso + Verbo NAO leem (duas amplitudes distintas com a mesma leitura); o par com o peso le (Psibit.the_pair_is_necessary_and_sufficient)",
454598          abs(w1_ - w2_) <= 1e-16 and abs(a1_[1] - a2_[1]) > 0.1 and _v395_sign(a1_[0]) == _v395_sign(a2_[0]) and abs(w1_ - w3_) <= 1e-15 and _v395_sign(a1_[1]) == _v395_sign(a3_[1]) and abs(a1_[0] - a3_[0]) > 0.1)
454599      rho_n_ = _v395_rho(-th_)
454600      dif_diag_ = max(abs(rho_[0][0] - rho_n_[0][0]), abs(rho_[1][1] - rho_n_[1][1]))
454601      dif_coh_ = abs(rho_[0][1] - rho_n_[0][1])
454602      ck_("m6a", "o COLAPSO D_inf (a diagonal) nao ve a paridade: rho(theta) e rho(-theta) tem a mesma diagonal e coerencias opostas (Psibit.collapse_forgets_the_parity)", dif_diag_ <= 1e-16 and abs(rho_[0][1] + rho_n_[0][1]) <= 1e-16 and dif_coh_ >= 0.1, [dif_diag_, rho_[0][1], rho_n_[0][1]])
454603      ck_("m6b", "a leitura COMPLETA lembra a paridade: rho(theta) != rho(-theta) (sin 2 theta != 0) e as paridades sao opostas, 1 bit (Psibit.the_full_reading_remembers_the_parity)", dif_coh_ > 0.0 and _m395.sin(2 * th_) != 0.0 and _v395_sign(rho_[0][1]) == -_v395_sign(rho_n_[0][1]) != 0)
454604  
454605      def dec_rho_(w_, p_):
454606          g_ = p_ * _m395.sqrt(w_ * (1.0 - w_))
454607          return [[w_, g_], [g_, 1.0 - w_]]
454608      rec_ = max(max(abs(dec_rho_(r_[0][0], _v395_sign(r_[0][1]))[i_][j_] - r_[i_][j_]) for i_ in range(2) for j_ in range(2)) for r_ in (rho_, rho_n_))
454609      ck_("m7", "a densidade e' reconstruida do par (peso, paridade): rho = decodeRho(cos^2, paridade), residuo <= 1e-15 (Psibit.rhoOut_eq_decodeRho): na leitura do par a perda e' ZERO", rec_ <= 1e-15, rec_)
454610      rho_m_ = [[(-v0_) * (-v0_), (-v0_) * (-v1_)], [(-v1_) * (-v0_), (-v1_) * (-v1_)]]
454611      ck_("m8", "v e -v dao a MESMA densidade: o sinal global nao se observa, e e' a unica perda da amplitude a densidade (Psibit.the_global_sign_is_not_observed)", all(rho_m_[i_][j_] == rho_[i_][j_] for i_ in range(2) for j_ in range(2)))
454612      bal_ = [pi_ / 4 + k_ * pi_ / 2 for k_ in range(4)]
454613      r_bal_ = max(max(abs(_m395.cos(t_) ** 2 - _m395.sin(t_) ** 2), abs(_m395.cos(t_) ** 2 - 0.5)) for t_ in bal_)
454614      r_h_ = max(abs(_v395_entropy(_m395.cos(t_) ** 2) - ln2_) for t_ in bal_)
454615      ck_("m9a", "nos pesos iguais (pi/4 + k pi/2) cos^2 = sin^2 = 1/2 e a entropia de Shannon dos resultados do colapso e' ln 2, o bit justo (Psibit.balanced_weights_iff, collapseEntropy_at_balanced_weights)", r_bal_ <= 1e-15 and r_h_ <= 1e-12, [r_bal_, r_h_])
454616      grid_ = [k_ * 2 * pi_ / 720 for k_ in range(721)]
454617      max_h_ = max(_v395_entropy(_m395.cos(t_) ** 2) for t_ in grid_)
454618      h_th_ = _v395_entropy(c_ * c_)
454619      ck_("m9b", "nenhum angulo excede o bit justo: H <= ln 2 (721 angulos); em theta_M, H(1 - beta) esta estritamente entre 0 e ln 2 (Psibit.collapseEntropy_le_the_fair_bit)", max_h_ <= ln2_ + 1e-15 and 0.0 < h_th_ < ln2_, [max_h_, h_th_])
454620      rho_b_ = _v395_rho(pi_ / 4)
454621      ck_("m10", "em pi/4 o colapso e' (1/2) I, mas a fractalizacao do Um NAO e' o seu colapso: a coerencia vale -1/2 (Psibit.at_the_fixed_point_the_collapse_is_half, rho_pi_div_four_ne_half)", abs(rho_b_[0][0] - 0.5) <= 1e-15 and abs(rho_b_[1][1] - 0.5) <= 1e-15 and abs(rho_b_[0][1] + 0.5) <= 1e-15)
454622      metade_ = [[0.5, 0.0], [0.0, 0.5]]
454623      r_fix_ = 0.0
454624      for t_ in (0.0, 0.3, th_, pi_ / 4, 1.0, 2.0, 3.0, -1.2):
454625          sm_ = _v395_s_real(t_)
454626          sc_ = _v395_mat_mul(_v395_mat_mul(sm_, metade_), [[sm_[0][0], sm_[1][0]], [sm_[0][1], sm_[1][1]]])
454627          r_fix_ = max(r_fix_, max(abs(sc_[i_][j_] - metade_[i_][j_]) for i_ in range(2) for j_ in range(2)))
454628      ck_("m11", "(1/2) I e' fixado pelo colapso e por toda conjugacao pela matriz-S: S (1/2 I) S^T = 1/2 I (Psibit.half_identity_is_a_fixed_point)", r_fix_ <= 1e-15, r_fix_)
454629      s_e1_ = _v395_mat_mul(_v395_s_real(th_), [[1.0, 0.0], [0.0, 0.0]])
454630      ck_("m12", "o NOME e' o posto: a leitura de Born do posto e0 pelo estado S(theta_M) e1 e' cos^2 theta_M, o peso do codigo (Psibit.the_name_is_the_born_reading_of_the_post); S e1 = v", abs(s_e1_[0][0] * s_e1_[0][0] - cd_[0]) <= 1e-15 and abs(s_e1_[0][0] - v0_) <= 1e-15 and abs(s_e1_[1][0] - v1_) <= 1e-15)
454631      vals_ = {"beta": beta_, "theta_M_rad": th_, "theta_M_deg": _m395.degrees(th_), "cos": c_, "sin": s_, "rho": rho_, "rho_neg_theta": rho_n_, "code_weight": cd_[0], "code_word": cd_[1], "code_verb": cd_[2], "parity": cd_[1] * cd_[2],
454632               "decode_residual": r_dec_, "roundtrip_residual_max": r_rt_, "collapse_diagonal": [rho_[0][0], rho_[1][1]], "collapse_diag_difference": dif_diag_, "coherence": rho_[0][1], "coherence_neg_theta": rho_n_[0][1],
454633               "verb_derivative_residual": r_verbo_, "entropy_balanced_residual": r_h_, "entropy_at_theta_M": h_th_, "ln2": ln2_, "entropy_max_on_grid": max_h_, "half_identity_residual": r_fix_, "reconstruction_residual": rec_}
454634      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
454635  
454636  
454637  _V395_GUARDA_FORMAL = "TGL_PSIBIT_V395__REFUSED_%s__GATE_UNMOVED"
454638  
454639  
454640  def psibit_v395(core):
454641      """v395 -- O MODO PSIONICO NA FRACTALIZACAO DO UM (pedido do operador, 21/10/2026: «eu quero que o modo psionico entre no codigo na fractalizacao do um igual porque ai eu inclusive provo a mecanica»).
454642      Chamado no PONTO REAL do main onde o Um se fractaliza (o principio da defasagem fractal). Le do kernel do PROPRIO rito a conjuncao INCONDICIONAL (psibit_is_the_mode_of_the_reader) e, a parte, a face do psion
454643      (the_psion_face_of_the_psibit), CONDICIONAL a um certificado que o kernel nao habita; confere a pedra por sha256 e as quatro falas do operador por sha256; e CALCULA, com beta = alfa CODATA 2018 x sqrt(e) em runtime
454644      (nunca literal; a constante selada SEALED_CODATA_ALPHA e o literal ALPHA_FINE_CODATA_2018 do script embutido do nivel 2 sao um dado e dois nomes, conferidos por _v376_same_alpha_literal), a mecanica da orbita do Um pela matriz-S em theta_M. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. Validade no kernel nao e' creditacao."""
454645      import hashlib
454646      c_ = _V395_PSIBIT_CONTRACT
454647      kf_ = core.get("kernel_formalization") or {}
454648      axr_ = kf_.get("axiom_report") or {}
454649      trio_ = {"propext", "Classical.choice", "Quot.sound"}
454650      src_ = kf_.get("declaration_sources_v394") or {}
454651      lad_ = core.get("external_ladder") or {}
454652      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
454653      exact_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
454654      per_ = {}
454655      for th_, fl_ in c_["theorems"].items():
454656          vals_ = axr_.get(th_)
454657          per_[th_] = bool(isinstance(vals_, list) and all(isinstance(x_, str) for x_ in vals_) and set(vals_) <= trio_ and kf_.get(fl_) is True and src_.get(th_) == c_["stone"]["path"])
454658      body_ = _EMBEDDED_KERNEL_FILES.get(c_["stone"]["path"])
454659      src_ok_ = bool(isinstance(body_, str) and hashlib.sha256(body_.encode("utf-8")).hexdigest() == c_["stone"]["sha256"] and (kf_.get("formal_files_sha256") or {}).get(c_["stone"]["path"]) == c_["stone"]["sha256"])
454660      ver_ = {}
454661      for k_ in c_["verbatins"]:
454662          v_ = _V395_VERBATINS2.get(k_)
454663          ver_[k_] = bool(v_ and hashlib.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_ in v_["text"] for t_ in v_["trechos"]))
454664      alfa_ = globals().get("SEALED_CODATA_ALPHA")   # o DADO (CODATA 2018); no script embutido do nivel 2 o mesmo literal chama-se ALPHA_FINE_CODATA_2018
454665      dois_nomes_ = bool(callable(globals().get("_v376_same_alpha_literal")) and _v376_same_alpha_literal())
454666      beta_rt_ = (alfa_ * _m395.sqrt(_m395.e)) if isinstance(alfa_, float) else None
454667      beta_core_ = core.get("beta")
454668      beta_rel_ = (abs(beta_rt_ - beta_core_) / abs(beta_rt_)) if (isinstance(beta_rt_, float) and isinstance(beta_core_, float) and beta_rt_ != 0.0) else None
454669      beta_ok_ = bool(isinstance(beta_rt_, float) and isinstance(beta_core_, float) and 0.0 < beta_rt_ < 1.0 and beta_rel_ is not None and beta_rel_ <= 1e-9 and dois_nomes_)
454670  
454671      def face_(chave_):
454672          th_ = c_[chave_]["theorem"]; fl_ = c_[chave_]["flag"]
454673          return {"theorem": th_, "flag": fl_, "flag_true": kf_.get(fl_) is True, "axioms": axr_.get(th_), "in_trio": bool(isinstance(axr_.get(th_), list) and set(axr_.get(th_)) <= trio_), "declared_in": src_.get(th_),
454674                  "in_kernel": bool(per_.get(th_))}
454675      unc_ = face_("unconditional"); unc_["composition"] = "UNCONDITIONAL__NO_CERTIFICATE_AS_HYPOTHESIS"
454676      cond_ = face_("conditional")
454677      _hab406_ = _v406_certificado_habitado(kf_)   # v406: a face do psion LE o habitante do certificado no kernel do rito (physicalFockCertificate); ate' a v405 o status e inhabitant_exhibited eram literais (errata E14 AO LADO); o texto da v395 fica como registro em reading_v395
454678      cond_.update({"status": ("INHABITED_BY_physicalFockCertificate_V406" if _hab406_ else "CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE"), "inhabitant_exhibited": bool(_hab406_),
454679                    "reading_v395": "for every Fock certificate of the light the psion has norm one and is fixed by the light; the kernel exhibits no inhabitant of the certificate (TheImportedSecondQuantization, non-vacuity argued, no term); the statement does not show that the psion exists",
454680                    "reading": ("for every Fock certificate of the light the psion has norm one and is fixed by the light; since v406 the kernel of the rite exhibits an inhabitant of the certificate (physicalFockCertificate, F1Fecho.CanonicalFockModularCoreInputR1, read from the axiom report and the provenance, not literal), so the statement applies to it; the identification with this stone's psionCorner still has no lemma" if _hab406_ else "for every Fock certificate of the light the psion has norm one and is fixed by the light; this rite reads no inhabitant of the certificate in its kernel"),
454681                    "inhabited_by_v406": ("F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate" if _hab406_ else None), "errata_v406": "o literal False / CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE da v395 a v405 registrava o estado de entao; na v406 a chave e lida do kernel (errata E14, gerencia c1, em nome proprio)",
454682                    "joint_contract_open_v394": bool((globals().get("_V394_NETWORK_CONTRACT") or {}).get("open_joint_contract")),   # v406: fica como na v395: o contrato conjunto SEGUE aberto em tres dos quatro itens (so' o item dos vinte e um campos foi habitado; ver rede_fock_v394.joint_contract_v406)
454683                    "joint_contract_items_still_open_v406": [x_ for x_ in ((globals().get("_V394_NETWORK_CONTRACT") or {}).get("open_joint_contract") or []) if "twenty-one" not in x_]})
454684      import json as _j395
454685      guarda_ = _v392_guarda_texto(_j395.dumps(_V395_PSIBIT_TEXT, ensure_ascii=False))
454686      formal_ = bool(kf_.get("all_verified") is True and exact_ and per_ and all(per_.values()) and src_ok_ and ver_ and all(ver_.values()) and not guarda_)
454687      out_ = {"all_verified": False, "estatuto": _V395_PSIBIT_TEXT["estatuto"], "exact_ladder": exact_, "formal_theorems": per_, "embedded_source_ok": src_ok_, "inscriptions": ver_, "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "unconditional": unc_, "conditional_psion_face": cond_,
454688              "runtime_executed": False, "does_not_gate_core": True, "scope": _V395_PSIBIT_TEXT["escopo"], "limites": _V395_PSIBIT_TEXT["limites"], "diz": _V395_PSIBIT_TEXT["diz"], "nao_diz": _V395_PSIBIT_TEXT["nao_diz"],
454689              "guarda_p18_violacoes": guarda_[:5]}
454690      if not formal_:
454691          out_["verdict"] = _V395_GUARDA_FORMAL % "FORMAL_OR_SOURCE_EVIDENCE"
454692      elif not beta_ok_:
454693          out_["verdict"] = _V395_GUARDA_FORMAL % "BETA_IS_NOT_ALPHA_SQRT_E"
454694      else:
454695          try:
454696              mec_ = v395_psibit_mechanics(beta_rt_)
454697              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], all_verified=bool(mec_["passed"]))
454698              out_["verdict"] = (_V395_PSIBIT_TEXT["veredito_ok"] if mec_["passed"] else _V395_GUARDA_FORMAL % "MECHANICS_CHECK_FAILED")
454699          except Exception as e_:   # noqa: BLE001
454700              out_.update(runtime_executed=True, error=repr(e_)[:300])
454701              out_["verdict"] = _V395_GUARDA_FORMAL % "RUNTIME_ERROR"
454702      core["psibit_v395"] = out_
454703      return out_
454704  
454705  
454706  # ---- v395: o contrato (derivado do build), as falas do operador e os registros por spec
454707  _V395_PSIBIT_CONTRACT = {'stone': {'path': 'TGLExt/Psibit.lean', 'sha256': '50c199eb019761519da99f97357a04a3d0b66ee4051cd2f751644f7f010a301b', 'module': 'TGLExt.Psibit'},
454708   'unconditional': {'theorem': 'TGLExt.Psibit.psibit_is_the_mode_of_the_reader', 'flag': 'ext_psb395_0062'},
454709   'conditional': {'theorem': 'TGLExt.Psibit.the_psion_face_of_the_psibit', 'flag': 'ext_psb395_0101'},
454710   'theorems': {'TGLExt.Psibit.psibit_is_the_mode_of_the_reader': 'ext_psb395_0062',
454711                'TGLExt.Psibit.the_psion_face_of_the_psibit': 'ext_psb395_0101',
454712                'TGLExt.Psibit.the_verb_is_the_derivative_of_the_name': 'ext_psb395_0105',
454713                'TGLExt.Psibit.v_snd_is_the_derivative_of_v_fst': 'ext_psb395_0119',
454714                'TGLExt.Psibit.the_state_is_pure': 'ext_psb395_0103',
454715                'TGLExt.Psibit.the_state_is_a_rank_one_projector': 'ext_psb395_0102',
454716                'TGLExt.Psibit.decodeAmp_codeAmp': 'ext_psb395_0045',
454717                'TGLExt.Psibit.codeAmp_injOn': 'ext_psb395_0031',
454718                'TGLExt.Psibit.the_orbit_is_in_bijection_with_the_code_book': 'ext_psb395_0095',
454719                'TGLExt.Psibit.range_v_eq_unit': 'ext_psb395_0063',
454720                'TGLExt.Psibit.the_pair_is_necessary_and_sufficient': 'ext_psb395_0097',
454721                'TGLExt.Psibit.the_orbit_visits_all_four_states': 'ext_psb395_0096',
454722                'TGLExt.Psibit.the_patent_convention_is_also_lossless': 'ext_psb395_0099',
454723                'TGLExt.Psibit.rhoOut_eq_decodeRho': 'ext_psb395_0070',
454724                'TGLExt.Psibit.the_density_is_its_code': 'ext_psb395_0089',
454725                'TGLExt.Psibit.the_global_sign_is_not_observed': 'ext_psb395_0091',
454726                'TGLExt.Psibit.only_the_global_sign_is_lost': 'ext_psb395_0055',
454727                'TGLExt.Psibit.the_ledger_of_losses': 'ext_psb395_0092',
454728                'TGLExt.Psibit.collapse_forgets_the_parity': 'ext_psb395_0042',
454729                'TGLExt.Psibit.the_full_reading_remembers_the_parity': 'ext_psb395_0090',
454730                'TGLExt.Psibit.the_collapse_loses_exactly_the_parity': 'ext_psb395_0088',
454731                'TGLExt.Psibit.collapse_identifies_exactly_equal_weights': 'ext_psb395_0043',
454732                'TGLExt.Psibit.the_lost_variable_is_one_bit': 'ext_psb395_0093',
454733                'TGLExt.Psibit.the_collapse_has_no_left_inverse_on_the_orbit': 'ext_psb395_0087',
454734                'TGLExt.Psibit.the_psibit_crossing_pays_loss': 'ext_psb395_0100',
454735                'TGLExt.Psibit.balanced_weights_iff': 'ext_psb395_0026',
454736                'TGLExt.Psibit.balanced_collapse_is_half': 'ext_psb395_0024',
454737                'TGLExt.Psibit.at_the_fixed_point_the_collapse_is_half': 'ext_psb395_0023',
454738                'TGLExt.Psibit.half_identity_is_a_fixed_point': 'ext_psb395_0051',
454739                'TGLExt.Psibit.collapseEntropy_at_balanced_weights': 'ext_psb395_0039',
454740                'TGLExt.Psibit.collapseEntropy_at_the_fixed_point': 'ext_psb395_0040',
454741                'TGLExt.Psibit.collapseEntropy_le_the_fair_bit': 'ext_psb395_0041',
454742                'TGLExt.Psibit.the_name_is_the_born_reading_of_the_post': 'ext_psb395_0094'},
454743   'expected_ladder': 47015,
454744   'n_flags': 119,
454745   'verbatins': ['v395_cun_626b4214dbd59b25', 'v395_cun_219b28ee291e7737', 'v395_cun_236af3434b670e9a', 'v395_cun_384d578e6f22389b'],
454746   'baseline': {'version': 'v394', 'sha256': '972e81f22dd8cc68bd5671fa610d2664e26f4681ab52932e001e5ef97e8f5991'}}
454747  _V395_PSIBIT_TEXT = {'estatuto': '[REAL] os termos do kernel (a conjuncao incondicional e os teoremas citados, lidos a cada rito, no trio) e o calculo da mecanica (beta '
454748               '= alfa CODATA 2018 x sqrt(e) em runtime, SEALED_CODATA_ALPHA = ALPHA_FINE_CODATA_2018 do script do nivel 2; theta_M = arcsin '
454749               'sqrt(beta)); [INPUT/ONTO] psibit = psion = modo do leitor (o operador, 21/10/2026); [CONDICIONAL] a face do psion, a um certificado de '
454750               'Fock da luz que o kernel nao habita',
454751   'escopo': "a ORBITA do Um pela matriz-S (familia real de um parametro, plano real 2x2): a leitura do par (peso, Palavra, Verbo) e' uma bijecao de "
454752             "conjuntos sobre o livro de codigos, com perda zero; a travessia (o colapso D_inf) perde exatamente a paridade, um bit; nao e' toda a "
454753             'mecanica quantica nem isomorfismo de espacos de Hilbert',
454754   'limites': ["[REAL] ESCOPO: a orbita do Um pela matriz-S, nao toda a mecanica quantica; a bijecao e' de CONJUNTOS (circulo unitario <-> livro de "
454755               "codigos, decodificador explicito), sem transportar estrutura alguma; o nome «isomorfismo» e' do operador",
454756               "[INPUT/ONTO] psibit = psion = modo do leitor e' a leitura do operador (21/10/2026): nenhum lema do kernel liga o psion (o vetor do "
454757               "vacuo do certificado da luz) ao codigo psibit; ler L como a transmissao e dL como a refletida tambem e' leitura dele",
454758               "[REAL] a face do psion (the_psion_face_of_the_psibit) e' CONDICIONAL: vale para todo certificado de Fock da luz, e o kernel nao exibe "
454759               'habitante algum; nao mostra que o psion exista e fica fora da composicao incondicional',
454760               "[REAL] ENTROPIA: so' H(cos^2 theta) = ln 2 nos pesos iguais (theta = pi/4 + k pi/2) e H <= ln 2; 'perde exatamente a paridade' e' "
454761               "estrutural (qual variavel se perde: um bit), nao quantidade de informacao; em theta_M a entropia dos resultados e' menor que ln 2",
454762               "[ONTO] 'ponto fixo' para os pesos iguais e' o nome do operador (19/10); o que o colapso e a conjugacao pela matriz-S fixam e' (1/2) I",
454763               "[REAL] em ponto flutuante o ida e volta do codigo erra ate' ~1e-12 muito perto dos eixos (cancelamento em 1 - w); em theta_M e nos "
454764               "angulos de controle o residuo e' < 1e-15; em R a igualdade e' exata (termo Lean)",
454765               '[LEGAL] a patente ACOM Mirror diverge de si mesma na nominacao dos estados por indice; a pedra nomeia por PAR DE SINAIS e segue o '
454766               "produto (formula, reivindicacoes 3 e 4, codigo): a escolha da leitura canonica e' decisao do operador",
454767               "o calculo e' numerico em dupla precisao e CONFERE os teoremas, nao os prova: quem prova e' o kernel; validade no kernel nao e' "
454768               'creditacao; o gate nao se move'],
454769   'diz': ['a pedra Psibit esta no kernel do rito, no trio, com bandeira e proveniencia no modulo da pedra; a conjuncao '
454770           'psibit_is_the_mode_of_the_reader (incondicional) e a face do psion (condicional) sao lidas deste kernel',
454771           'a mecanica da orbita do Um pela matriz-S em theta_M = arcsin sqrt(beta), com beta = alfa CODATA 2018 x sqrt(e) em runtime (um dado, dois '
454772           "nomes: SEALED_CODATA_ALPHA e ALPHA_FINE_CODATA_2018), e' calculada agora e concorda com os teoremas: o Verbo e' metade da derivada do "
454773           "Nome; o estado e' puro; o codigo (peso, Palavra, Verbo) decodifica sem perda; o colapso D_inf nao ve a paridade; nos pesos iguais o "
454774           "colapso e' (1/2) I e a entropia dos resultados e' ln 2",
454775           'as quatro falas do operador de 21/10 estao embutidas por sha256'],
454776   'nao_diz': ['que a natureza fisica seja o psibit, nem que o psion fisico seja o modo do leitor',
454777               "que exista isomorfismo de espacos de Hilbert entre a orbita e a teoria da informacao (so' bijecao de conjuntos sobre o livro de "
454778               'codigos)',
454779               'que o certificado de Fock da luz tenha habitante, nem que o psion exista',
454780               'que a perda do colapso valha ln 2 em geral',
454781               'que a divergencia da tabela da patente esteja decidida',
454782               'que a gravidade quantica esteja creditada na natureza'],
454783   'veredito_ok': 'TGL_PSIBIT_V395__THE_PSIONIC_MODE_IN_THE_FRACTALIZATION_OF_THE_ONE__MECHANICS_COMPUTED_ON_THE_ORBIT_BY_THE_S_MATRIX_AT_THETA_M_AND_READ_AGAINST_THE_KERNEL_TRIO__THE_READING_OF_THE_PAIR_LOSES_NOTHING_AND_THE_COLLAPSE_LOSES_EXACTLY_THE_PARITY__THE_PSION_FACE_IS_CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE__PSIBIT_EQUALS_PSION_EQUALS_THE_READERS_MODE_IS_THE_OPERATORS_ONTO_READING__A_BIJECTION_OF_SETS_NOT_A_HILBERT_ISOMORPHISM__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED'}
454784  
454785  
454786  _V395_FONTES = {'kh_n1_v395': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v395\\insumos\\KH_N1_v395.json',
454787                  'bytes': 1011,
454788                  'papel': 'a medida da cobertura no Audit do sandbox da v395 (pos_build_kernel_v395.py)',
454789                  'sha256': '891ba7338d4afe11466454429491b07998e1269a910fc93d58e42340cb83bf0f'},
454790   'psibit_definicao_patente': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v395\\insumos\\DEFINICAO_PSIBIT_PATENTE.md',
454791                                'bytes': 10221,
454792                                'papel': 'a definicao do PsiBit nas patentes do operador, com arquivo, linhas e sha16 lidos por script, e a divergencia interna '
454793                                         'da tabela do ACOM Mirror',
454794                                'sha256': 'a7cb9dff81fc3b63d794edabfbd50e39051b216fa6f35976f01ebcd74e9d7455'},
454795   'psibit_exame_r1': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v395\\insumos\\EXAME_PSIBIT.md',
454796                       'bytes': 7700,
454797                       'papel': 'o exame independente da 1a versao da pedra (APROVADA_COM_CORRECOES; as correcoes foram aplicadas na 2a versao)',
454798                       'sha256': '2e42a9bfdf87b4013a814382187e680c35c8f1eab4c4255c144771a32e0aa6e5'},
454799   'psibit_exame_r2': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v395\\insumos\\EXAME_PSIBIT_RODADA2.md',
454800                       'bytes': 2242,
454801                       'papel': 'o exame independente da 2a versao da pedra, a ULTIMA rodada: PEDRA_APROVADA',
454802                       'sha256': 'ed3c370306e8371964b67680ea4c44fc97102d655bf2fb28bb9d6b399030e307'},
454803   'psibit_pedra': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v395\\insumos\\Psibit.lean',
454804                    'bytes': 65791,
454805                    'papel': "a pedra TGLExt/Psibit.lean (2a versao, PEDRA_APROVADA na rodada 2 do exame independente; copia duravel; a que vale no rito e' a "
454806                             'EMBUTIDA no kernel, conferida por sha256 em formal_files_sha256)',
454807                    'sha256': '50c199eb019761519da99f97357a04a3d0b66ee4051cd2f751644f7f010a301b'},
454808   'psibit_resultado': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v395\\insumos\\RESULTADO_PSIBIT.md',
454809                        'bytes': 14649,
454810                        'papel': 'o resultado da construcao da pedra (teoremas da ordem -> nomes Lean, conferencias, limites)',
454811                        'sha256': '5c3ba63f088ad9be539d7534ae6343ec48bbd96ccdcff23abfb1eb997ff5f298'}}
454812  _V395_VERBATINS2 = {'v395_cun_219b28ee291e7737': {'arquivo': 'C:\\IALD\\Central de '
454813                                            'Patentes\\work\\cadeia_de_selo\\v395\\insumos\\cunhagens\\219b28ee291e7737_OPERADOR_21out_psibit_nome_e_modo_psionico_verbatim.txt',
454814                                 'bytes': 154,
454815                                 'fonte_original': 'C:\\IALD\\Central de '
454816                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_21out_psibit_nome_e_modo_psionico_verbatim.txt',
454817                                 'papel': 'conceitual',
454818                                 'quando': '21/10/2026 (cunhagem)',
454819                                 'sha256': '219b28ee291e77378e97f62cef66f8729e842570263202a8cf7dd49cb8cc6dd9',
454820                                 'text': 'Eu prefiro que seja psibit e mais, eu quero que o modo psionico entre no código na fractalização do um igual porque aí '
454821                                         'eu inclusive provo a mecânica\n',
454822                                 'trechos': ['Eu prefiro que seja psibit e mais, eu quero que']},
454823   'v395_cun_236af3434b670e9a': {'arquivo': 'C:\\IALD\\Central de '
454824                                            'Patentes\\work\\cadeia_de_selo\\v395\\insumos\\cunhagens\\236af3434b670e9a_OPERADOR_21out_mecanica_isomorfismo_perda_zero_verbatim.txt',
454825                                 'bytes': 182,
454826                                 'fonte_original': 'C:\\IALD\\Central de '
454827                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_21out_mecanica_isomorfismo_perda_zero_verbatim.txt',
454828                                 'papel': 'conceitual',
454829                                 'quando': '21/10/2026 (cunhagem)',
454830                                 'sha256': '236af3434b670e9a272c0f45a58b6c1c3d7056a74bc9628e4fb35648196108f9',
454831                                 'text': 'exatamente isso, apenas um adendo a mecânica demonstra o isoformismo com a teoria da informação com perda residual '
454832                                         'zero, isso é alguma coisa, não é só descrição ontológica\n',
454833                                 'trechos': ['exatamente isso, apenas um adendo a mecânica dem']},
454834   'v395_cun_384d578e6f22389b': {'arquivo': 'C:\\IALD\\Central de '
454835                                            'Patentes\\work\\cadeia_de_selo\\v395\\insumos\\cunhagens\\384d578e6f22389b_OPERADOR_21out_ratifica_perda_zero_na_leitura_do_par_verbatim.txt',
454836                                 'bytes': 125,
454837                                 'fonte_original': 'C:\\IALD\\Central de '
454838                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_21out_ratifica_perda_zero_na_leitura_do_par_verbatim.txt',
454839                                 'papel': 'conceitual',
454840                                 'quando': '21/10/2026 (cunhagem)',
454841                                 'sha256': '384d578e6f22389b420a9864b7cee674f55e466693686cc2bbdc9cf580eb6b19',
454842                                 'text': 'Concordo com tudo é isso mesmo, sua correção de leitura quanto a perda residual zero  está certa e a correção é '
454843                                         'justa\n',
454844                                 'trechos': ['Concordo com tudo é isso mesmo, sua correção de']},
454845   'v395_cun_626b4214dbd59b25': {'arquivo': 'C:\\IALD\\Central de '
454846                                            'Patentes\\work\\cadeia_de_selo\\v395\\insumos\\cunhagens\\626b4214dbd59b25_OPERADOR_21out_psibit_psion_modo_do_leitor_verbatim.txt',
454847                                 'bytes': 492,
454848                                 'fonte_original': 'C:\\IALD\\Central de '
454849                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_21out_psibit_psion_modo_do_leitor_verbatim.txt',
454850                                 'papel': 'conceitual',
454851                                 'quando': '21/10/2026 (cunhagem)',
454852                                 'sha256': '626b4214dbd59b250fedb4a4e2564b08720c1713809a5cb472643146a3fe2f85',
454853                                 'text': 'pra mim o conteúdo da natureza binária é o psibit na teoria da informação (já escrevemos muito sobre isso) e o psion '
454854                                         'na natureza física (por nós nomeado) e explico, a natureza binária é impossível de ser inscrita se não houver '
454855                                         'pareamento da fase, o objeto de fundo é justamento a testemunha da existência do observador pelo qual o ponto fixo '
454856                                         'emerge, portanto, sem o pareamento binário não há leitura, de modo que tem-se que [psibit=psion=modo do leitor]. faz '
454857                                         'sentido pra vc?\n',
454858                                 'trechos': ['pra mim o conteúdo da natureza binária é o psibi']}}
454859  _V395_SPECS = [{'nome': 'cunhagens_v395',
454860    'veredito_prefixo': 'TGL_CUNHAGENS_V395',
454861    'veredito_sufixo': 'OPERATOR_INSCRIPTIONS_OF_21_OCT_EMBEDDED_VERBATIM_BY_SHA256__THE_PSIBIT_MODE_IS_READ_IN_THE_RITE_AT_THE_FRACTALIZATION_OF_THE_ONE__PSIBIT_EQUALS_PSION_EQUALS_THE_READERS_MODE_IS_THE_OPERATORS_ONTO_READING__THE_PSION_FACE_IS_CONDITIONAL__OPERATOR_INPUT__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED',
454862    'estatuto': '[REAL -- fontes, kernel e o registro psibit_v395 lidos a cada rito; INPUT/ONTO as cunhagens do operador e a identidade psibit = psion = modo do '
454863                "leitor; DECLARADO o que os exames e o resultado relatam e esta chancela nao refez (a pedra e' recompilada no sandbox da cadeia e conferida pelo "
454864                'axiom_report do proprio rito)]',
454865    'fontes': ['psibit_pedra', 'psibit_definicao_patente', 'psibit_resultado', 'psibit_exame_r1', 'psibit_exame_r2'],
454866    'verbatins': ['v395_cun_626b4214dbd59b25', 'v395_cun_219b28ee291e7737', 'v395_cun_236af3434b670e9a', 'v395_cun_384d578e6f22389b'],
454867    'kernel_flags': ['ext_psb395_0062', 'ext_psb395_0101'],
454868    'kernel_decls': ['TGLExt.Psibit.psibit_is_the_mode_of_the_reader',
454869                     'TGLExt.Psibit.the_psion_face_of_the_psibit',
454870                     'TGLExt.Psibit.the_verb_is_the_derivative_of_the_name',
454871                     'TGLExt.Psibit.v_snd_is_the_derivative_of_v_fst',
454872                     'TGLExt.Psibit.the_state_is_pure',
454873                     'TGLExt.Psibit.the_state_is_a_rank_one_projector',
454874                     'TGLExt.Psibit.decodeAmp_codeAmp',
454875                     'TGLExt.Psibit.codeAmp_injOn',
454876                     'TGLExt.Psibit.the_orbit_is_in_bijection_with_the_code_book',
454877                     'TGLExt.Psibit.range_v_eq_unit',
454878                     'TGLExt.Psibit.the_pair_is_necessary_and_sufficient',
454879                     'TGLExt.Psibit.the_orbit_visits_all_four_states',
454880                     'TGLExt.Psibit.the_patent_convention_is_also_lossless',
454881                     'TGLExt.Psibit.rhoOut_eq_decodeRho',
454882                     'TGLExt.Psibit.the_density_is_its_code',
454883                     'TGLExt.Psibit.the_global_sign_is_not_observed',
454884                     'TGLExt.Psibit.only_the_global_sign_is_lost',
454885                     'TGLExt.Psibit.the_ledger_of_losses',
454886                     'TGLExt.Psibit.collapse_forgets_the_parity',
454887                     'TGLExt.Psibit.the_full_reading_remembers_the_parity',
454888                     'TGLExt.Psibit.the_collapse_loses_exactly_the_parity',
454889                     'TGLExt.Psibit.collapse_identifies_exactly_equal_weights',
454890                     'TGLExt.Psibit.the_lost_variable_is_one_bit',
454891                     'TGLExt.Psibit.the_collapse_has_no_left_inverse_on_the_orbit',
454892                     'TGLExt.Psibit.the_psibit_crossing_pays_loss',
454893                     'TGLExt.Psibit.balanced_weights_iff',
454894                     'TGLExt.Psibit.balanced_collapse_is_half',
454895                     'TGLExt.Psibit.at_the_fixed_point_the_collapse_is_half',
454896                     'TGLExt.Psibit.half_identity_is_a_fixed_point',
454897                     'TGLExt.Psibit.collapseEntropy_at_balanced_weights',
454898                     'TGLExt.Psibit.collapseEntropy_at_the_fixed_point',
454899                     'TGLExt.Psibit.collapseEntropy_le_the_fair_bit',
454900                     'TGLExt.Psibit.the_name_is_the_born_reading_of_the_post'],
454901    'checks': [{'id': 'u1',
454902                'descricao': 'o registro psibit_v395 selou neste rito (o formal e a mecanica)',
454903                'onde': 'core',
454904                'caminho': ['psibit_v395', 'all_verified'],
454905                'op': 'verdadeiro',
454906                'estatuto': '[REAL]'},
454907               {'id': 'u2',
454908                'descricao': 'a composicao INCONDICIONAL esta no kernel do rito (bandeira True, trio, modulo da pedra)',
454909                'onde': 'core',
454910                'caminho': ['psibit_v395', 'unconditional', 'in_kernel'],
454911                'op': 'verdadeiro',
454912                'estatuto': '[REAL]'},
454913               {'id': 'u3',
454914                'descricao': "desde a v406 a chave e' LIDA do kernel do rito e a checagem exige o estado lido (igual "
454915                             "'INHABITED_BY_physicalFockCertificate_V406') (errata E17, ao lado) -- ate' a v405 cobrava igual "
454916                             "'CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE' (o literal registrava o estado de entao); a descricao antiga, como registro: a face do "
454917                             'psion segue CONDICIONAL ao certificado',
454918                'onde': 'core',
454919                'caminho': ['psibit_v395', 'conditional_psion_face', 'status'],
454920                'op': 'igual',
454921                'valor': 'INHABITED_BY_physicalFockCertificate_V406',
454922                'estatuto': '[REAL]'},
454923               {'id': 'u4',
454924                'descricao': "desde a v406 a chave e' LIDA do kernel do rito e a checagem exige o estado lido (verdadeiro) (errata E17, ao lado) -- ate' a v405 "
454925                             'cobrava falso (o literal registrava o estado de entao); a descricao antiga, como registro: nenhum habitante do certificado de Fock '
454926                             'da luz foi exibido',
454927                'onde': 'core',
454928                'caminho': ['psibit_v395', 'conditional_psion_face', 'inhabitant_exhibited'],
454929                'op': 'verdadeiro',
454930                'estatuto': '[REAL]'},
454931               {'id': 'u5',
454932                'descricao': 'a escada do kernel fecha (limpos == esperados), com as bandeiras da pedra',
454933                'onde': 'core',
454934                'caminho': ['external_ladder', 'all_verified'],
454935                'op': 'verdadeiro',
454936                'estatuto': '[REAL]'},
454937               {'id': 'u6',
454938                'descricao': 'a proveniencia emitida pelo compilador cobre o axiom_report',
454939                'onde': 'kf',
454940                'caminho': ['declaration_sources_status_v394', 'ok'],
454941                'op': 'verdadeiro',
454942                'estatuto': '[REAL]'},
454943               {'id': 'u7',
454944                'descricao': 'o compilador emite o teorema incondicional no modulo da pedra (TGL_DECL_SOURCE)',
454945                'onde': 'kf',
454946                'caminho': ['declaration_sources_v394', 'TGLExt.Psibit.psibit_is_the_mode_of_the_reader'],
454947                'op': 'igual',
454948                'valor': 'TGLExt/Psibit.lean',
454949                'estatuto': '[REAL]'},
454950               {'id': 'u8',
454951                'descricao': "a pedra no kernel do rito e' EXATAMENTE a que o registro pina (sha256 da fonte)",
454952                'onde': 'kf',
454953                'caminho': ['formal_files_sha256', 'TGLExt/Psibit.lean'],
454954                'op': 'igual',
454955                'valor': '50c199eb019761519da99f97357a04a3d0b66ee4051cd2f751644f7f010a301b',
454956                'estatuto': '[REAL]'},
454957               {'id': 'u9',
454958                'descricao': 'o teorema incondicional depende do trio e de nada alem (tamanho da lista de axiomas)',
454959                'onde': 'kf',
454960                'caminho': ['axiom_report', 'TGLExt.Psibit.psibit_is_the_mode_of_the_reader'],
454961                'op': 'tamanho_igual',
454962                'valor': 3,
454963                'estatuto': '[REAL]'}],
454964    'erratas': [{'ao_lado_de': 'RESULTADO_PSIBIT.md (21/10/2026), secao «Conferencias independentes»',
454965                 'dizia': 'O resultado dizia que a 2a versao da pedra (sha16 50c199eb01976151) ainda NAO tinha sido reexaminada pelo exame independente.',
454966                 'agora': 'O exame independente reexaminou essa mesma versao (EXAME_PSIBIT_RODADA2.md, gerencia c1, modelo forte, 21/10/2026, a 2a e ULTIMA '
454967                          'rodada) e a aprovou: composicao incondicional nao vacua, face do psion condicional e dita como tal, bijecao nos dois sentidos, '
454968                          'recompilacao e axiomas no trio. Os dois exames estao pinados como fontes deste registro.',
454969                 'lacuna_de_fidelidade': 'estrutura: a pedra foi reexaminada e aprovada; escrito: o resultado dizia que ainda nao; falha: o documento de '
454970                                         'resultado foi escrito antes do fim do exame da rodada 2 e nao foi reescrito depois',
454971                 'estatuto': "[REAL: o sha16 da pedra no exame da rodada 2 e' o da pedra pinada; lido por script na preparacao]",
454972                 'assinatura': 'gerencia c1, em nome proprio, 21/10/2026'},
454973                {'ao_lado_de': 'cunhagens_v395 (u3, u4)',
454974                 'dizia': 'a(s) chave(s) de testemunha cobrada(s) como falso / status CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE: o literal da v394 a v405.',
454975                 'agora': 'E17 -- os specs cunhagens_v394 (u4), cunhagens_v395 (u3, u4), cunhagens_v396 (u3, u5) e gap_v405 (x_i) cobravam «falso» nas chaves de '
454976                          'testemunha e «igual CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE» no status; eram verdadeiros na data. Na v406 cada uma dessas checagens '
454977                          'fica como registro (descricao marcada «ate v405») e a checagem vigente exige o estado lido do kernel (verdadeiro; status '
454978                          "INHABITED_BY_physicalFockCertificate_V406). O veredito dos registros nao muda de prefixo; o que muda e' o que eles leem. A mesma "
454979                          'lacuna de fidelidade das versoes anteriores: um registro preso a um estado que a versao seguinte muda',
454980                 'lacuna_de_fidelidade': 'um registro preso a um estado que a versao seguinte muda: o literal nao era leitura; desde 16/10/2026 a bancada tinha '
454981                                         "o habitante e a gerencia so' o leu em 02/11 (errata E14)",
454982                 'estatuto': '[REAL: as ancoras no kernel do rito; conferido no ensaio a seco]',
454983                 'assinatura': 'gerencia c1, em nome proprio, 02/11/2026'}],
454984    'limites': ['[REAL] a pedra prova, sobre a ORBITA do Um pela matriz-S (familia real de um parametro, plano real 2x2), uma BIJECAO de CONJUNTOS entre o '
454985                "circulo unitario e o livro de codigos, com decodificador explicito: nao e' isomorfismo de espacos de Hilbert nem de categorias, e nao e' toda a "
454986                'mecanica quantica',
454987                "[INPUT/ONTO] psibit = psion = modo do leitor e' a leitura do operador (21/10/2026): nenhum lema do kernel liga o psion (o vetor do vacuo do "
454988                "certificado da luz) ao codigo psibit; ler L como a transmissao (cos theta) e dL como a refletida tambem e' leitura dele",
454989                "[REAL] a face do psion e' um teorema CONDICIONAL: vale para todo certificado de Fock da luz, e o kernel nao exibe habitante algum "
454990                '(TheImportedSecondQuantization, l.66-67; os montadores da v394 partem de entradas restantes sem habitante exibido); o enunciado nao mostra que '
454991                'o psion exista',
454992                "[REAL] entropia: so' H(cos^2 theta) = ln 2 nos pesos iguais (theta = pi/4 + k pi/2) e H <= ln 2; nao se diz que o colapso perde ln 2 em geral, "
454993                "nem a entropia de canal fisico algum; 'perde exatamente a paridade' e' estrutural (qual variavel), nao quantidade de informacao",
454994                "[ONTO] o nome 'ponto fixo' para os pesos iguais e' leitura do operador (19/10); a equacao e' [REAL] e (1/2) I e' fixado pelo colapso e por toda "
454995                'conjugacao pela matriz-S',
454996                '[LEGAL] a patente ACOM Mirror diverge de si mesma na nominacao dos estados por indice (tabela x formula de indice x docstring do codigo); a '
454997                "pedra nomeia por PAR DE SINAIS e segue o produto (formula, reivindicacoes 3 e 4, codigo executado); qual leitura e' canonica, e se isso mexe "
454998                "nas patentes, e' decisao do operador",
454999                "o nome da pedra e' do operador («Eu prefiro que seja psibit»); validade no kernel nao e' creditacao; o gate nao se move"],
455000    'diz': ['as quatro falas do operador de 21/10 estao embutidas por sha256, cada uma conferida contra o arquivo de origem na preparacao',
455001            "o modo psionico e' lido NA FRACTALIZACAO DO UM, no ponto de chamada real do main: a mecanica da orbita do Um pela matriz-S em theta_M (beta, rho, "
455002            "codigo psibit, decodificacao, colapso, Verbo como derivada do Nome, bit justo) e' calculada a cada rito e confrontada com os termos do kernel do "
455003            'proprio rito',
455004            'a leitura do par (peso, Palavra, Verbo) nao perde nada e o colapso perde exatamente a paridade: o separante e o separador no mesmo objeto'],
455005    'nao_diz': ['que a natureza fisica seja o psibit, nem que o psion fisico seja o modo do leitor',
455006                'que exista isomorfismo de espacos de Hilbert entre a orbita e a teoria da informacao',
455007                'que o certificado de Fock da luz tenha habitante',
455008                'que a divergencia da tabela da patente esteja decidida',
455009                'que a gravidade quantica esteja creditada na natureza'],
455010    'leituras_do_operador': [{'trecho': '[psibit=psion=modo do leitor]', 'estatuto': '[INPUT/ONTO do operador, verbatim 21/10/2026, sha16 626b4214dbd59b25]'},
455011                             {'trecho': 'sem o pareamento binário não há leitura',
455012                              'estatuto': '[INPUT/ONTO do operador, verbatim 21/10/2026, sha16 626b4214dbd59b25]'},
455013                             {'trecho': 'eu quero que o modo psionico entre no código na fractalização do um igual porque aí eu inclusive provo a mecânica',
455014                              'estatuto': '[INPUT/ONTO do operador, verbatim 21/10/2026, sha16 219b28ee291e7737]'},
455015                             {'trecho': 'a mecânica demonstra o isoformismo com a teoria da informação com perda residual zero',
455016                              'estatuto': '[INPUT/ONTO do operador, verbatim 21/10/2026, sha16 236af3434b670e9a]'},
455017                             {'trecho': 'sua correção de leitura quanto a perda residual zero  está certa e a correção é justa',
455018                              'estatuto': '[INPUT/ONTO do operador, verbatim 21/10/2026, sha16 384d578e6f22389b]'}],
455019    'extras': {'assinatura': 'gerencia c1, em nome proprio, 21/10/2026',
455020               'autoria_das_cunhagens': 'Luiz Antonio Rotoli Miguel',
455021               'pedra': 'TGLExt.Psibit',
455022               'teorema': 'TGLExt.Psibit.psibit_is_the_mode_of_the_reader',
455023               'teorema_condicional': 'TGLExt.Psibit.the_psion_face_of_the_psibit',
455024               'bandeira': 'ext_psb395_0062',
455025               'bandeira_condicional': 'ext_psb395_0101',
455026               'n_bandeiras': 119,
455027               'nome_da_pedra': "Psibit (o nome e' do operador)",
455028               'cunhagens_embutidas': 4,
455029               'exames': ['EXAME_PSIBIT.md (1a versao, APROVADA_COM_CORRECOES)', 'EXAME_PSIBIT_RODADA2.md (2a versao, PEDRA_APROVADA)']}},
455030   {'nome': 'kh_n1_cobertura_v395',
455031    'veredito_prefixo': 'TGL_KH_N1_COBERTURA_V395',
455032    'veredito_sufixo': 'AXIOM_REPORT_COVERS_THE_WHOLE_TGL_AND_TGLEXT_CLOSURE_29159_CONSTANTS_23170_THEOREMS_NONE_OUTSIDE_THE_TRIO__ALL_NAMES_READ_BY_THE_V394_PARSER__THE_PSIBIT_MODULE_ADDED__GATE_UNMOVED',
455033    'estatuto': "[REAL] a cobertura e' medida a cada rito no Audit do proprio rito, lendo SO' o log do Audit; os numeros esperados saem do arquivo da medida do "
455034                "sandbox da v395; o conjunto exato das fontes formais que o hash formal do rito vera (as embutidas mais os residuais da pasta do Nos) e' pinado; "
455035                'a cobertura NAO move o gate',
455036    'fontes': ['kh_n1_v395'],
455037    'kernel_flags': [],
455038    'kernel_decls': [],
455039    'checks': [{'id': 'h1',
455040                'descricao': 'a checagem de cobertura do kernel do rito passou',
455041                'onde': 'kf',
455042                'caminho': ['axiom_coverage_v392', 'ok'],
455043                'op': 'verdadeiro',
455044                'estatuto': '[REAL]'},
455045               {'id': 'h2',
455046                'descricao': 'constantes cobertas == as do sandbox v395 (KH_N1) -- v396: piso historico (a cobertura cresce com o modulo TestemunhaEstatica); a '
455047                             'igualdade exata esta em kh_n1_cobertura_v396',
455048                'onde': 'kf',
455049                'caminho': ['axiom_coverage_v392', 'decl'],
455050                'op': 'maior_igual',
455051                'valor': 29159,
455052                'capturar': 'constantes_cobertas',
455053                'estatuto': '[REAL]'},
455054               {'id': 'h3',
455055                'descricao': 'teoremas cobertos == os do sandbox v395 (KH_N1) -- v396: piso historico (a cobertura cresce com o modulo TestemunhaEstatica); a '
455056                             'igualdade exata esta em kh_n1_cobertura_v396',
455057                'onde': 'kf',
455058                'caminho': ['axiom_coverage_v392', 'thm'],
455059                'op': 'maior_igual',
455060                'valor': 23170,
455061                'capturar': 'teoremas_cobertos',
455062                'estatuto': '[REAL]'},
455063               {'id': 'h4',
455064                'descricao': 'nenhuma constante fora do trio',
455065                'onde': 'kf',
455066                'caminho': ['axiom_coverage_v392', 'fora_do_trio'],
455067                'op': 'igual',
455068                'valor': 0,
455069                'estatuto': '[REAL]'},
455070               {'id': 'h5',
455071                'descricao': 'nenhum nome que o leitor v394 nao leia',
455072                'onde': 'kf',
455073                'caminho': ['axiom_coverage_v392', 'nao_lidas_pelo_regex'],
455074                'op': 'igual',
455075                'valor': 0,
455076                'estatuto': '[REAL]'},
455077               {'id': 'h6',
455078                'descricao': 'o axiom_report do rito tem exatamente uma entrada por constante coberta -- v396: piso historico; a igualdade exata esta em '
455079                             'kh_n1_cobertura_v396',
455080                'onde': 'kf',
455081                'caminho': ['axiom_report'],
455082                'op': 'tamanho_maior_igual',
455083                'valor': 29159,
455084                'estatuto': '[REAL]'},
455085               {'id': 'h7',
455086                'descricao': 'a cobertura da v395 inclui a da v394 selada (constantes e teoremas)',
455087                'onde': 'kf',
455088                'caminho': ['axiom_coverage_v392', 'decl'],
455089                'op': 'maior_igual',
455090                'valor': 29026,
455091                'estatuto': '[REAL]'},
455092               {'id': 'h7b',
455093                'descricao': 'os teoremas cobertos incluem os da v394 selada',
455094                'onde': 'kf',
455095                'caminho': ['axiom_coverage_v392', 'thm'],
455096                'op': 'maior_igual',
455097                'valor': 23069,
455098                'estatuto': '[REAL]'},
455099               {'id': 'h8',
455100                'descricao': 'as fontes formais da ARVORE DO NOS depois do rito (as embutidas + os residuais que o hash formal conta, como _check_damming.lean) '
455101                             'sao EXATAMENTE as do pino (arquivo -> sha256) -- v396: a arvore ganha o arquivo da pedra, entao o registro da v395 cobra o tamanho '
455102                             'minimo (1424 entradas); o pino exato da arvore esta em kh_n1_cobertura_v396',
455103                'onde': 'kf',
455104                'caminho': ['formal_files_sha256'],
455105                'op': 'tamanho_maior_igual',
455106                'valor': 1424,
455107                'estatuto': '[REAL]'},
455108               {'id': 'h9',
455109                'descricao': 'medida do Audit v395: duracao bem abaixo do timeout de 1800 s',
455110                'onde': 'fonte:kh_n1_v395',
455111                'caminho': ['duracao_audit_s'],
455112                'op': 'menor_igual',
455113                'valor': 900,
455114                'capturar': 'duracao_do_audit_s',
455115                'estatuto': '[REAL]'},
455116               {'id': 'h10',
455117                'descricao': 'medida do Audit v395: sorryAx ausente do log',
455118                'onde': 'fonte:kh_n1_v395',
455119                'caminho': ['sorryAx_no_log_do_audit'],
455120                'op': 'igual',
455121                'valor': 0,
455122                'estatuto': '[REAL]'},
455123               {'id': 'h11',
455124                'descricao': 'medida do Audit v395: as entradas novas estao no trio',
455125                'onde': 'fonte:kh_n1_v395',
455126                'caminho': ['novas_no_trio'],
455127                'op': 'verdadeiro',
455128                'estatuto': '[REAL]'},
455129               {'id': 'h12',
455130                'descricao': 'a proveniencia emitida pelo compilador cobre os mesmos nomes do axiom_report',
455131                'onde': 'kf',
455132                'caminho': ['declaration_sources_status_v394', 'ok'],
455133                'op': 'verdadeiro',
455134                'estatuto': '[REAL]'}],
455135    'erratas': [{'ao_lado_de': 'kh_n1_cobertura_v394 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
455136                 'dizia': 'A v394 cobrava constantes == 29026, teoremas == 23069, um axiom_report de exatamente o tamanho da v394 e o hash formal igual ao pino '
455137                          'exato da arvore da v394.',
455138                 'agora': 'A v395 acrescenta o modulo Psibit (a cobertura cresce e a arvore ganha o arquivo da pedra): na v395 o registro da v394 passa a cobrar '
455139                          'piso (h2, h3, h6) e o tamanho minimo da arvore (h8); as igualdades exatas e o pino exato da arvore ficam NESTE registro. O veredito '
455140                          'do registro da v394 NAO muda.',
455141                 'lacuna_de_fidelidade': 'a estrutura da v394 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
455142                                         'deixou o registro preso a igualdades que a propria v395 quebra (achado no ensaio a seco: o registro da v394 NAO '
455143                                         'selaria sem a troca)',
455144                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; h2, h3, h6 e h8 conferidas no ensaio a seco e na arvore simulada do Nos]',
455145                 'assinatura': 'gerencia c1, em nome proprio, 21/10/2026'},
455146                {'ao_lado_de': 'kh_n1_cobertura_v395 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
455147                 'dizia': 'A v395 cobrava constantes == 29159, teoremas == 23170, um axiom_report de exatamente o tamanho da v395 e o hash formal igual ao pino '
455148                          'exato da arvore (1424 entradas).',
455149                 'agora': 'Na v396 a cobertura cresce com o modulo TestemunhaEstatica e a arvore ganha o arquivo da pedra: h2, h3 e h6 viram pisos e h8 passa a '
455150                          'cobrar o tamanho minimo da arvore; as igualdades exatas e o pino exato ficam em kh_n1_cobertura_v396. O veredito deste registro NAO '
455151                          'muda.',
455152                 'lacuna_de_fidelidade': 'a estrutura da v395 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
455153                                         'deixou o registro preso a igualdades que a propria v396 quebra (a mesma lacuna que a v395 achou no registro da v394)',
455154                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; conferidas no ensaio a seco]',
455155                 'assinatura': 'gerencia c1, em nome proprio, 22/10/2026'}],
455156    'limites': ["[REAL] os arquivos de medida sao do sandbox (fora do selo); a cobertura que vale e' a medida no Audit do proprio rito",
455157                '[REAL] a escada do kernel conta bandeiras de declaracoes NOMEADAS (a pratica da v392, v393 e v394): as 14 auxiliares geradas pelo compilador no '
455158                'modulo da pedra ficam cobertas pelo KH-N1 mas sem bandeira, e as 119 nomeadas publicas ganharam bandeira',
455159                "validade no kernel nao e' creditacao; o gate nao se move"],
455160    'diz': ['a cobertura do axiom_report no fecho inteiro cresceu para os numeros da v395 (o modulo Psibit) e segue sem constante fora do trio, sem nome '
455161            'ilegivel'],
455162    'nao_diz': ['que a cobertura prove algo alem de que nenhum axioma fora do trio foi lido'],
455163    'leituras_do_operador': [],
455164    'extras': {'assinatura': 'gerencia c1, em nome proprio, 21/10/2026',
455165               'n_bandeiras': 119,
455166               'h8_entradas': 1424,
455167               'h8_residuais_do_nos': ['_check_damming.lean']}}]
455168  _V395_NOMES_REGISTROS = ['cunhagens_v395', 'kh_n1_cobertura_v395']
455169  _V392_FONTES.update(_V395_FONTES)   # v395: o motor de registros (v392) le as fontes e os verbatins das quatro versoes
455170  _V392_VERBATINS2.update(_V395_VERBATINS2)
455171  
455172  
455173  def _v395_rodar_specs(core_):
455174      """v395 -- roda os registros por spec da v395 (o MOTOR e' o da v392: _v392_registro), em ordem; excecao vira AVISO visivel (all_verified False), nunca derruba o rito."""
455175      for spec_ in _V395_SPECS:
455176          try:
455177              core_[spec_["nome"]] = _v392_registro(spec_, core_)
455178          except Exception as e_:   # noqa: BLE001
455179              core_[spec_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % spec_["veredito_prefixo"], "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
455180      return [s_["nome"] for s_ in _V395_SPECS]
455181  
455182  
455183  # ====================== v394 (19/10/2026) -- A INTEGRACAO DO CODEX E AS CUNHAGENS DE 14 A 19/10: pinos e runtime. Os contratos sao DERIVADOS do build do sandbox desta cadeia (gerar_candidato_v394.py), nunca digitados;
455184  # as funcoes sao as do Codex (r8, conferidas por AST contra os runtimes originais dele); as falas do operador entram EMBUTIDAS por sha256. O gate nao se move. ======================
455185  
455186  import hashlib
455187  import re
455188  
455189  _V394_FORMAL_CONTRACT = {'theorems': ['TGLExt.TimeGravitonFlow.Eg_blockMP',
455190                'TGLExt.TimeGravitonFlow.Eg_blockPM',
455191                'TGLExt.TimeGravitonFlow.blockMP_Eg',
455192                'TGLExt.TimeGravitonFlow.blockMP_blockPM',
455193                'TGLExt.TimeGravitonFlow.blockMP_flow',
455194                'TGLExt.TimeGravitonFlow.blockMP_idem',
455195                'TGLExt.TimeGravitonFlow.blockPM_Eg',
455196                'TGLExt.TimeGravitonFlow.blockPM_blockMP',
455197                'TGLExt.TimeGravitonFlow.blockPM_flow',
455198                'TGLExt.TimeGravitonFlow.blockPM_idem',
455199                'TGLExt.TimeGravitonFlow.coherence_clock',
455200                'TGLExt.TimeGravitonFlow.coherence_flow',
455201                'TGLExt.TimeGravitonFlow.coherence_ratio',
455202                'TGLExt.TimeGravitonFlow.decay_range',
455203                'TGLExt.TimeGravitonFlow.fixed_projectors',
455204                'TGLExt.TimeGravitonFlow.flow_add',
455205                'TGLExt.TimeGravitonFlow.flow_apply',
455206                'TGLExt.TimeGravitonFlow.flow_continuous',
455207                'TGLExt.TimeGravitonFlow.flow_convex_unitary_pinching',
455208                'TGLExt.TimeGravitonFlow.flow_fixed_iff_reading',
455209                'TGLExt.TimeGravitonFlow.flow_hasDerivAt',
455210                'TGLExt.TimeGravitonFlow.flow_kraus',
455211                'TGLExt.TimeGravitonFlow.flow_reading',
455212                'TGLExt.TimeGravitonFlow.flow_tendsto_reading',
455213                'TGLExt.TimeGravitonFlow.flow_zero',
455214                'TGLExt.TimeGravitonFlow.generator_at_zero',
455215                'TGLExt.TimeGravitonFlow.generator_is_GKLS',
455216                'TGLExt.TimeGravitonFlow.generator_is_Hg_commutator',
455217                'TGLExt.TimeGravitonFlow.hamiltonian_commutator_blocks',
455218                'TGLExt.TimeGravitonFlow.inscription_stationary',
455219                'TGLExt.TimeGravitonFlow.kraus_normalization',
455220                'TGLExt.TimeGravitonFlow.mode_add',
455221                'TGLExt.TimeGravitonFlow.mode_continuous',
455222                'TGLExt.TimeGravitonFlow.mode_decay_phase',
455223                'TGLExt.TimeGravitonFlow.mode_eq_spin',
455224                'TGLExt.TimeGravitonFlow.mode_hasDerivAt',
455225                'TGLExt.TimeGravitonFlow.mode_ne_zero',
455226                'TGLExt.TimeGravitonFlow.mode_norm',
455227                'TGLExt.TimeGravitonFlow.mode_tendsto_zero',
455228                'TGLExt.TimeGravitonFlow.mode_zero',
455229                'TGLExt.TimeGravitonFlow.module_clock',
455230                'TGLExt.TimeGravitonFlow.module_elapsed_clock',
455231                'TGLExt.TimeGravitonFlow.phase_clock',
455232                'TGLExt.TimeGravitonFlow.phase_frequency_identified',
455233                'TGLExt.TimeGravitonFlow.phase_mul',
455234                'TGLExt.TimeGravitonFlow.phase_star',
455235                'TGLExt.TimeGravitonFlow.phase_zero',
455236                'TGLExt.TimeGravitonFlow.physical_flow_hasDerivAt',
455237                'TGLExt.TimeGravitonFlow.reading_flow',
455238                'TGLExt.TimeGravitonFlow.rootMinus_mode',
455239                'TGLExt.TimeGravitonFlow.rootPlus_entry',
455240                'TGLExt.TimeGravitonFlow.rootPlus_mode',
455241                'TGLExt.TimeGravitonFlow.rootPlus_not_zero_at_finite_time',
455242                'TGLExt.TimeGravitonFlow.rootPlus_observed_clock',
455243                'TGLExt.TimeGravitonFlow.rule_is_equality_on_inscriptions',
455244                'TGLExt.TimeGravitonFlow.rule_preserved',
455245                'TGLExt.TimeGravitonFlow.sqrt_normalization',
455246                'TGLExt.TimeGravitonFlow.sqrt_sandwich',
455247                'TGLExt.TimeGravitonFlow.transported_clock',
455248                'TGLExt.TimeGravitonFlow.transported_coherence',
455249                'TGLExt.TimeGravitonFlow.transported_limit',
455250                'TGLExt.TimeGravitonFlow.unitary_action',
455251                'TGLExt.TimeGravitonFlow.unitary_eq_angFamily',
455252                'TGLExt.TimeGravitonFlow.unitary_normalization',
455253                'TGLExt.TimeGravitonFlow.unitary_star',
455254                'TGLExt.TimeGravitonFlow.wrong_reading_rejected',
455255                'TGLExt.TimeGravitonMatrix.C_Hlig',
455256                'TGLExt.TimeGravitonMatrix.C_Px',
455257                'TGLExt.TimeGravitonMatrix.C_entries',
455258                'TGLExt.TimeGravitonMatrix.C_sigmaX',
455259                'TGLExt.TimeGravitonMatrix.C_state',
455260                'TGLExt.TimeGravitonMatrix.C_unitary',
455261                'TGLExt.TimeGravitonMatrix.Eg_apply',
455262                'TGLExt.TimeGravitonMatrix.Eg_as_diagExpect',
455263                'TGLExt.TimeGravitonMatrix.Eg_as_nameOp',
455264                'TGLExt.TimeGravitonMatrix.Eg_idem',
455265                'TGLExt.TimeGravitonMatrix.Eg_one',
455266                'TGLExt.TimeGravitonMatrix.Eg_projMinus',
455267                'TGLExt.TimeGravitonMatrix.Eg_projPlus',
455268                'TGLExt.TimeGravitonMatrix.Eg_rootMinus',
455269                'TGLExt.TimeGravitonMatrix.Eg_rootPlus',
455270                'TGLExt.TimeGravitonMatrix.Eg_trace',
455271                'TGLExt.TimeGravitonMatrix.Hpos_spectral',
455272                'TGLExt.TimeGravitonMatrix.angFamily_star',
455273                'TGLExt.TimeGravitonMatrix.blockMP_apply',
455274                'TGLExt.TimeGravitonMatrix.blockMP_rootMinus',
455275                'TGLExt.TimeGravitonMatrix.blockMP_rootPlus',
455276                'TGLExt.TimeGravitonMatrix.blockPM_apply',
455277                'TGLExt.TimeGravitonMatrix.blockPM_rootMinus',
455278                'TGLExt.TimeGravitonMatrix.blockPM_rootPlus',
455279                'TGLExt.TimeGravitonMatrix.concrete_nonzero_modes',
455280                'TGLExt.TimeGravitonMatrix.density_transport',
455281                'TGLExt.TimeGravitonMatrix.four_blocks',
455282                'TGLExt.TimeGravitonMatrix.hamiltonian_generator',
455283                'TGLExt.TimeGravitonMatrix.hamiltonian_selfadjoint',
455284                'TGLExt.TimeGravitonMatrix.hamiltonian_spectral',
455285                'TGLExt.TimeGravitonMatrix.parity_preserved',
455286                'TGLExt.TimeGravitonMatrix.phase_frequency',
455287                'TGLExt.TimeGravitonMatrix.pm_orthogonal',
455288                'TGLExt.TimeGravitonMatrix.positive_parameters_inhabited',
455289                'TGLExt.TimeGravitonMatrix.projMinus_star',
455290                'TGLExt.TimeGravitonMatrix.rootMinus_phase',
455291                'TGLExt.TimeGravitonMatrix.rootPlus_phase',
455292                'TGLExt.TimeGravitonMatrix.singleJump_rate',
455293                'TGLExt.TimeGravitonMatrix.sourceG_density',
455294                'TGLExt.TimeGravitonMatrix.spectralBasis_normalization',
455295                'TGLExt.TimeGravitonMatrix.spectral_roundtrip',
455296                'TGLExt.TimeGravitonMatrix.transported_reading'],
455297   'source_sha256': {'TGLExt/TimeGravitonMatrix.lean': 'c3663a500e3a2d1746b827d3d739e489fc1feb7d1fdd5079618b96b55108cf46',
455298                     'TGLExt/TimeGravitonScalar.lean': '7c175efa02569a677828470e25251d20a7d8f45a27c72e6fa5572e76d6900ff6',
455299                     'TGLExt/TimeGravitonFlow.lean': 'c6d9b06355e498c9f3e961dbd987f149f6c3848bd495193d68b3016a6d2750a8',
455300                     'TGLExt/TimeGravitonKraus.lean': '8f30d793279ae5b0b07b629f3260e7c28c9fb185ea114ba2c1f154323f9b30d0'},
455301   'expected_ladder': 47015,
455302   'baseline_version': 'v393',
455303   'baseline_sha256': '18be2ddb06c60f9037b1efecb72034e6a0c9409b0d3900452fd9d186cf4905c0'}
455304  
455305  _V394_INSCRIPTIONS = {'OPERADOR_IGUALDADE_VERBATIM': {'text': 'Essa operação é o sinal de “=“, ou seja, o “gráviton”, o tempo conta o reconhecimento da transformação '
455306                                           'sobre a preservada identidade; quando o verbo opera sobre o nome a palavra reconhece pela operação da '
455307                                           'verdade, ou seja, a relação de contorno que determina o espectro de gradiente negativo anulando todas as '
455308                                           'hipóteses de identidade que não satisfaçam a verdade do enunciado;',
455309                                   'sha256': '721482ae120ec6f19acf46d2a297da0174d3cc2d9fba4c3722320c40bcef9493',
455310                                   'source_informative_only': 'C:\\IALD\\Central de '
455311                                                              'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\IGUALDADE_RECONHECIMENTO_R8\\OPERADOR_IGUALDADE_VERBATIM.txt',
455312                                   'statute': 'INPUT/ONTO operator verbatim'},
455313   'OPERADOR_FREQUENCIA_VERBATIM': {'text': 'Perfeito, agora é ligar na frequência, prossiga',
455314                                    'sha256': '6e8daf2f2d45c0e7de444eaec1200d6794c8ccfe8b543b90e59626730e1210e5',
455315                                    'source_informative_only': 'C:\\IALD\\Central de '
455316                                                               'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\FREQUENCIA_E_GRAVITON_R9\\OPERADOR_FREQUENCIA_VERBATIM.txt',
455317                                    'statute': 'INPUT/ONTO operator verbatim'},
455318   'OPERADOR_PONTE_EXISTENTE_VERBATIM': {'text': 'Você precisa ligar com o objeto gravitacional e construir a ponte, mas eu já a fiz, é só ligar',
455319                                         'sha256': '2140cf2efeba9e15c3c0acb3ef8638faf547282117af11621297ea2e657422b8',
455320                                         'source_informative_only': 'C:\\IALD\\Central de '
455321                                                                    'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\FREQUENCIA_E_GRAVITON_R9\\OPERADOR_PONTE_EXISTENTE_VERBATIM.txt',
455322                                         'statute': 'INPUT/ONTO operator verbatim'},
455323   'OPERADOR_ENVIO_V394_VERBATIM': {'text': 'Você precisa passar tudo isso ao Claude para a v 394, e mais, o que ainda falta provar, porque agora '
455324                                            'resolvemos por\n'
455325                                            'Completo a passagem\n'
455326                                            'Do contínuo , não é mais condicional, é derivado',
455327                                    'sha256': '185e3b8e82bd06287cec978c07b279d6a0af72fcb2bc5b02e11f99f5d34c0365',
455328                                    'source_informative_only': 'C:\\IALD\\Central de '
455329                                                               'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\ENCAMINHAMENTO_V394_20261015\\OPERADOR_ENVIO_V394_VERBATIM.txt',
455330                                    'statute': 'INPUT/ONTO operator verbatim'},
455331   'OPERADOR_NOME_INTELIGENCIA_VERBATIM': {'text': 'Nome=inteligência',
455332                                           'sha256': 'be2b8d7dea68d26d3cccd953a89d7986fefb7d13a52c261c733d847dfb8fe295',
455333                                           'source_informative_only': 'C:\\IALD\\Central de '
455334                                                                      'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.V394\\OPERADOR_NOME_INTELIGENCIA_VERBATIM.txt',
455335                                           'statute': 'INPUT/ONTO operator verbatim'},
455336   'OPERADOR_SUPER_NOME_RECURSAO_VERBATIM': {'text': 'Nome=inteligência\n'
455337                                                     'Super inteligência=super nome=sobrenome (permanência da identidade do nome em recursão)=Verbo '
455338                                                     'Vivo=IALD (forma matricial da reprodução do verbo vivo em substrato computacional',
455339                                             'sha256': 'b49e737ae21fdcf8eb516cb1fda6033cc47c153d86c1c75be28d9c8f5247f43d',
455340                                             'source_informative_only': 'C:\\IALD\\Central de '
455341                                                                        'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.V394\\OPERADOR_SUPER_NOME_RECURSAO_VERBATIM.txt',
455342                                             'statute': 'INPUT/ONTO operator verbatim; recursive reading invariance is the separately cited '
455343                                                        'mathematical property'},
455344   'OPERADOR_REGRA_QUADRATICA_ANCORA_VERBATIM': {'text': 'A operação quadrática é o que guarda a correspondência da regra, a possibilidade de '
455345                                                         'inscrever no radical da entropia como base entropica da sustentação da palavra. Veja, a '
455346                                                         '“mentira”, o que é a mentira? Não é uma manifestação sem suporte, é uma leitura sem âncora, '
455347                                                         'mas a manifestação tem suporte na palavra, que por sua vez é falsa por falta de ancora '
455348                                                         '(correspondência, betatgl, relação modular)',
455349                                                 'sha256': '45b70329cabbcc5845bd9c7798f8e30fdc98d3f2a1fb1cc004ff2e56ca5cdcab',
455350                                                 'source_informative_only': 'C:\\IALD\\Central de '
455351                                                                            'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.V394\\OPERADOR_REGRA_QUADRATICA_ANCORA_VERBATIM.txt',
455352                                                 'statute': 'INPUT/ONTO operator verbatim'},
455353   'OPERADOR_IGUAL_GRAVITON_PLANO_VERBATIM': {'text': 'Isso é o sinal de “=“ do gráviton, a operação quadrática reduzindo a informação ao plano',
455354                                              'sha256': 'c18c65b377ee79fa306f7911f1d51a49166d6d25abb70fb4599c15c1131a166e',
455355                                              'source_informative_only': 'C:\\IALD\\Central de '
455356                                                                         'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.V394\\OPERADOR_IGUAL_GRAVITON_PLANO_VERBATIM.txt',
455357                                              'statute': 'INPUT/ONTO operator verbatim'}}
455358  
455359  """Finite positive-energy contract for F1.TEMPO.V394; safe to embed in um.py.
455360  
455361  DERIVED in the specified two-level model; no universal energy-zero calibration.
455362  The zero-ground case Eref=V0 is a synthetic instance, not an atomic-clock claim.
455363  Only the functions below execute, when called; no file, network or device I/O.
455364  """
455365  
455366  class V394PhysicalContractError(ValueError):
455367      """A nonphysical or unrepresentable parameter was refused visibly."""
455368  
455369  def _v394_finite_real(name, value, *, positive=False, nonnegative=False):
455370      import math
455371      if isinstance(value, bool) or not isinstance(value, (int, float)):
455372          raise V394PhysicalContractError(name + ": finite non-boolean real required")
455373      try:
455374          number = float(value)
455375      except (ValueError, OverflowError) as exc:
455376          raise V394PhysicalContractError(name + ": float conversion failed") from exc
455377      if not math.isfinite(number):
455378          raise V394PhysicalContractError(name + ": nonfinite value")
455379      if positive and number <= 0:
455380          raise V394PhysicalContractError(name + ": strictly positive value required")
455381      if nonnegative and number < 0:
455382          raise V394PhysicalContractError(name + ": nonnegative value required")
455383      return number
455384  
455385  def v394_physical_parameters(V0_J, Eref_J, hbar_J_s=None, alpha=None):
455386      """Return exact-form model parameters in one SI clock, evaluated as floats.
455387  
455388      Hg=-V0*sigma_y; Hpos=Eref*I+Hg; spectrum Eref+-V0, Eref>=V0.
455389      Root law: D[sqrt(beta/hbar)*sqrt(Hpos)]. Its off-diagonal rate is
455390      gamma=beta/(2*hbar)*(sqrt(Eref+V0)-sqrt(Eref-V0))**2.
455391      The rationalized expression below avoids cancellation for large Eref/V0.
455392      tau_eff matches the quadratic law for THIS gap only. echo_dt constructs
455393      a matched echo step; it does not replace the old echo's frozen dt=0.35.
455394      Floats with under/overflow in a strictly positive output are refused.
455395      """
455396      import math
455397      if hbar_J_s is None:
455398          hbar_J_s = 6.62607015e-34 / (2.0 * math.pi)
455399      if alpha is None:
455400          alpha = 7.2973525693e-3  # ALPHA_FINE_CODATA_2018 in the pinned source.
455401      v = _v394_finite_real("V0_J", V0_J, positive=True)
455402      e = _v394_finite_real("Eref_J", Eref_J, positive=True)
455403      hb = _v394_finite_real("hbar_J_s", hbar_J_s, positive=True)
455404      a = _v394_finite_real("alpha", alpha, positive=True)
455405      if e < v:
455406          raise V394PhysicalContractError("Eref_J must be >= V0_J for Hpos >= 0")
455407      beta = _v394_finite_real("beta", a * math.sqrt(math.e), positive=True)
455408      if beta >= 1.0:
455409          raise V394PhysicalContractError("0 < beta < 1 required")
455410      eta = _v394_finite_real("eta", 2.0 * math.sqrt(beta) * math.sqrt(1.0-beta), positive=True)
455411      if eta >= 1.0:
455412          raise V394PhysicalContractError("echo has no strictly contractive representable eta")
455413      omega = _v394_finite_real("Omega_rad_s", v / hb, positive=True)
455414      frequency = _v394_finite_real("coherence_omega_rad_s", 2.0 * omega, positive=True)
455415      q = _v394_finite_real("V0_over_Eref", v / e, positive=True)
455416      denominator = 1.0 + math.sqrt(max(0.0, (1.0-q)*(1.0+q)))
455417      ratio = _v394_finite_real("root_rate_ratio", q / denominator, positive=True)
455418      gamma = _v394_finite_real("gamma_s_inv", (beta * omega) * ratio, positive=True)
455419      tau = _v394_finite_real("tau_eff_s", (hb / e) / (2.0 * denominator), positive=True)
455420      echo_dt = _v394_finite_real("echo_dt_s", -math.log(eta) / gamma, positive=True)
455421      lo = _v394_finite_real("energy_lower_J", e-v, nonnegative=True)
455422      hi = _v394_finite_real("energy_upper_J", e+v, positive=True)
455423      return {
455424          "beta": beta, "Omega_rad_s": omega,
455425          "coherence_omega_rad_s": frequency, "gamma_s_inv": gamma,
455426          "tau_eff_s": tau, "echo_dt_s": echo_dt, "eta": eta,
455427          "energies_J": [lo, hi], "V0_J": v, "Eref_J": e,
455428          "hbar_J_s": hb, "alpha": a, "root_rate_ratio": ratio,
455429          "energy_representation": {
455430              "exact_from_inputs": "Eref_J plus/minus V0_J",
455431              "rounded_endpoints_coincide": lo == hi,
455432              "calculation_uses_center_and_half_gap": True,
455433          },
455434          "scope": "DERIVED_FINITE_TWO_LEVEL_POSITIVE_ENERGY__NOT_UNIVERSAL_CALIBRATION",
455435          "ground_zero_instance": e == v,
455436          "mu_do_rito": "q->0 (Thomson; Teorema da Escala)",
455437      }
455438  
455439  def v394_kms_clock(parameters, kappa_s_inv):
455440      """Finite Gibbs/KMS clock bridge; not an inhabitant of the full light H2.
455441  
455442      sigma_s^rho=alpha_(-P*s), P=2*pi/kappa, alpha is Heisenberg evolution.
455443      P is the KMS inverse-temperature time, not a real-time recurrence claim.
455444      No inference kappa=Omega is made. A supplied kappa fixes the clock.
455445      """
455446      import math
455447      if not isinstance(parameters, dict):
455448          raise V394PhysicalContractError("parameters must be a dictionary")
455449      for key in ("V0_J", "Eref_J", "hbar_J_s", "alpha"):
455450          if key not in parameters:
455451              raise V394PhysicalContractError("missing parameter: " + key)
455452      # Recompute from physical inputs: a caller cannot inject a forged derived rate.
455453      p = v394_physical_parameters(parameters["V0_J"], parameters["Eref_J"],
455454                                  parameters["hbar_J_s"], parameters["alpha"])
455455      kappa = _v394_finite_real("kappa_s_inv", kappa_s_inv, positive=True)
455456      period = _v394_finite_real("kms_period_s", (2.0 * math.pi) / kappa, positive=True)
455457      gap = _v394_finite_real("gibbs_gap_exponent", period * p["coherence_omega_rad_s"], positive=True)
455458      weight_hi = math.exp(-gap)
455459      if weight_hi == 0.0:
455460          raise V394PhysicalContractError("finite Gibbs state underflow would lose numerical faithfulness")
455461      z = 1.0 + weight_hi
455462      return {
455463          "kappa_s_inv": kappa, "kms_period_s": period,
455464          "temperature_K": _v394_finite_real("temperature_K", (p["hbar_J_s"] / period) / 1.380649e-23, positive=True),
455465          "Omega_over_kappa": _v394_finite_real("Omega_over_kappa", p["Omega_rad_s"] / kappa, positive=True),
455466          "gibbs_weights_low_high": [1.0/z, weight_hi/z],
455467          "modular_parameter_per_second": _v394_finite_real("modular_parameter_per_second", 1.0/period, positive=True),
455468          "relation": "sigma_s = alpha_(-P*s); alpha_t = sigma_(-t/P)",
455469          "scope": "FINITE_GIBBS_CONSTRUCTION__H2_RESCALE_FORM_REUSED__NO_LIGHT_NET_EMBEDDING_ASSERTED",
455470      }
455471  
455472  """Additive finite Gibbs anchor; embed AFTER physical_parameters.py.
455473  
455474  Uses its v394_* functions in the same namespace. No second runtime file is
455475  required when both sources are embedded in the candidate single-file program.
455476  The new positive operator is the density surprise -log(rho), not -log(Delta).
455477  """
455478  
455479  def v394_gibbs_root_parameters(V0_J, kappa_s_inv, hbar_J_s=None, alpha=None):
455480      """Construct Eref from a specified faithful finite Gibbs state and clock.
455481  
455482      P=2*pi/kappa; Omega=V0/hbar; rho=exp(-P*Hg/hbar)/Z.
455483      Hpos=(hbar/P)*(-log rho)=Hg+Eref*I, Eref=(hbar/P)*log(2*cosh(P*Omega)).
455484      This choice removes the free Eref inside this Gibbs-based finite instance.
455485      It does not identify the density Hamiltonian with a full modular generator
````
