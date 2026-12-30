<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 492 de 542 · reading edition, part 492 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 450.173 a 450.982 do um.py; bytes [80252161, 80326471) da fonte (o original exato desta faixa: `curl -L -r 80252161-80326470 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_v401_formal` (l. 450.194), `_V401_RECUSA` (l. 450.229), `falsidade_da_inercia_v401` (l. 450.232), `_V401_FALSIDADE_CONTRACT` (l. 450.261), `_V401_FALSIDADE_TEXT` (l. 450.312), `_V401_FONTES` (l. 450.372), `_V401_VERBATINS2` (l. 450.386), `_V401_SPECS` (l. 450.455), `_V401_NOMES_REGISTROS` (l. 450.890), `_v401_rodar_specs` (l. 450.895), `ACOM_PROVENIENCIA` (l. 450.912), `_beta_runtime` (l. 450.945) e mais 7
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0491.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0493.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0492.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
450173      # ---- a CADEIA DERIVADA (a extensao da pedra, 25/10): nada que porte posto precede a impressao; a inercia nao e' causa de si mesma; o zero e' a consequencia da poda; a tensao projetada no atrator
450174      neg_ = [s_ for s_ in esc_ if s_ < 0.0]; pos_ = [s_ for s_ in esc_ if s_ > 0.0]
450175      ck_("f7", "[DERIVED] a inercia NAO e' causa de si mesma (inertia_is_not_its_own_cause; no_post_before_the_impression; the_first_motion_is_the_impression): nos estados de teste nao nulos, NENHUM e' fixo em toda escala negativa (o que seria fixo desde sempre), nem em toda escala positiva; o unico fixo e' o nulo e pesa zero; e o posto se move em TODA escala nao trivial, voltando ao peso 1 so' na impressao (a = 0)",
450176          all(any(theta_(s_, x_) != x_ for s_ in neg_) and any(theta_(s_, x_) != x_ for s_ in pos_) for x_ in xs_ if x_ != 0.0) and all(theta_(s_, 0.0) == 0.0 for s_ in esc_) and all(theta_(s_, 1.0) != 1.0 for s_ in esc_nz_) and [a_ for a_ in esc_ if peso_(a_) == 1.0] == [0.0], [len(neg_), len(pos_)])
450177      eps_ = (1e-3, 1e-6, 1e-12, 1e-30)
450178      queda_ = [(e_, -_m401.log(e_) + 1.0) for e_ in eps_]                               # o testemunho de abismo: o peso e^{-s} fica abaixo de e_ em s = -ln(e_) + 1
450179      vaza_ = [(e_, (1.0 / e_) / (beta_ * 0.5)) for e_ in (0.5, 0.1, 0.02, 0.01)]                            # o testemunho de leak_below_every_epsilon com g = 1/2: t = (1/e_) / (beta g)
450180      ck_("f8", "[DERIVED] o ZERO E' A CONSEQUENCIA DA PODA (the_zero_is_the_consequence_of_the_pruning; the_fall_never_lands; abismo; leak_below_every_epsilon): o peso do posto e^{-s} e' estritamente positivo em toda a grade (o zero nunca e' estado da orbita), desce abaixo de todo epsilon testado (%s) em s = -ln(epsilon) + 1, "
450181          "e o vazamento e^{-t beta g} e' estritamente positivo e fica abaixo de cada epsilon no t = (1/epsilon)/(beta g) do testemunho do kernel (g = 1/2, epsilon em 0,5; 0,1; 0,02; 0,01: abaixo disso e^{-1/epsilon} underflowa em dupla precisao)" % (list(eps_),),
450182          all(peso_(s_) > 0.0 for s_ in esc_) and all(_m401.exp(-s_) < e_ for e_, s_ in queda_) and all(t_ > 0.0 and 0.0 < _m401.exp(-(t_ * beta_ * 0.5)) < e_ for e_, t_ in vaza_), [len(queda_), len(vaza_)])
450183      dgap_ = (0.0, 0.5, 1.3); x0_ = (2.0, -1.0, 0.75)
450184      fluxo_ = lambda t_, i_: _m401.exp(-(t_ * beta_ * dgap_[i_])) * x0_[i_]                 # diagFlow beta d t x i = e^{-t beta d_i} x_i
450185      ck_("f9", "[DERIVED] a TENSAO PROJETADA NO ATRATOR (the_tension_is_projected_onto_the_attractor; diagFlow_coordinate_is_the_scaling): o fluxo diagonal e' a escala dual na escala s = t.beta.d_i (e^{-t beta d_i} x_i == theta_s x_i); a coordenada com gap d_i != 0 e' podada ate' zero no limite (t = 1e9/beta: |fluxo| < 1e-12) e e' DIFERENTE de zero em todo t finito testado; a coordenada com d_i = 0 e' o equilibrio, fixa em todo t",
450186          all(fluxo_(t_, i_) == theta_(t_ * beta_ * dgap_[i_], x0_[i_]) for t_ in (0.0, 1.0, 10.0, 100.0) for i_ in range(3)) and all(abs(fluxo_(1e9 / beta_, i_)) < 1e-12 for i_ in (1, 2)) and all(fluxo_(t_, i_) != 0.0 for t_ in (0.0, 1.0, 10.0, 100.0) for i_ in (1, 2))
450187          and all(fluxo_(t_, 0) == x0_[0] for t_ in (0.0, 1.0, 10.0, 100.0, 1e9)), [dgap_, x0_])
450188      vals_ = {"beta": beta_, "grid_scales": len(esc_), "min_distance_of_post_weight_to_one": min(abs(peso_(s_) - 1.0) for s_ in esc_nz_), "post_weight_at_scale_one": peso_(1.0), "post_weight_at_minus_one": peso_(-1.0), "fixed_by_the_whole_flow": fixos_,
450189               "post_inertial_scales": pos_inerciais_, "min_cost_t_beta_g": min(c_ for c_, _ in custos_), "max_dephasing_factor": max(f_ for _, f_ in custos_), "dephasing_factor_at_t1_g1": _m401.exp(-beta_), "loss_per_unit": 1.0 - _m401.exp(-beta_),
450190               "min_weight_on_the_grid_positive": min(peso_(s_) for s_ in esc_), "abyss_witnesses": [[e_, s_] for e_, s_ in queda_], "leak_witnesses_g_half": [[e_, t_] for e_, t_ in vaza_], "diag_flow_gap_zero_is_fixed": fluxo_(1e9, 0) == x0_[0], "diag_flow_gap_pruned_at_1e9_over_beta": [abs(fluxo_(1e9 / beta_, i_)) for i_ in (1, 2)]}
450191      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
450192  
450193  
450194  def _v401_formal(core, c_, txt_):
450195      """A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato (bandeira True, trio, proveniencia no modulo da pedra), os termos antigos que a pedra cita (no trio, com a proveniencia que o compilador emite),
450196      a fonte da pedra por sha256 (embutida == contrato == hash formal do rito), as inscricoes por sha256, o texto do 0_abs no kernel embutido e a guarda P18 sobre o texto. Devolve um dict; `formal` e' o conjunto."""
450197      import hashlib, json as _j401
450198      kf_ = core.get("kernel_formalization") or {}; axr_ = kf_.get("axiom_report") or {}; src_ = kf_.get("declaration_sources_v394") or {}
450199      trio_ = {"propext", "Classical.choice", "Quot.sound"}
450200      lad_ = core.get("external_ladder") or {}
450201      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
450202      exact_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
450203      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_)
450204      per_ = {th_: bool(em_trio_(th_) and kf_.get(fl_) is True and src_.get(th_) == c_["stone"]["path"]) for th_, fl_ in c_["theorems"].items()}
450205      sup_ = {n_: bool(em_trio_(n_) and src_.get(n_) == p_) for n_, p_ in c_["support"].items()}
450206      cit_ = {n_: bool(em_trio_(n_) and src_.get(n_) == p_) for n_, p_ in c_["cited_outside"].items()}
450207      aux_ = {n_: bool(em_trio_(n_) and src_.get(n_) == c_["stone"]["path"]) for n_ in c_["auxiliaries_outside_the_composition"]}
450208      body_ = _EMBEDDED_KERNEL_FILES.get(c_["stone"]["path"])
450209      src_ok_ = bool(isinstance(body_, str) and hashlib.sha256(body_.encode("utf-8")).hexdigest() == c_["stone"]["sha256"] and (kf_.get("formal_files_sha256") or {}).get(c_["stone"]["path"]) == c_["stone"]["sha256"])
450210      ver_ = {}
450211      for k_ in c_["verbatins"]:
450212          v_ = _V401_VERBATINS2.get(k_)
450213          ver_[k_] = bool(v_ and hashlib.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_ in v_["text"] for t_ in v_["trechos"]))
450214      unc_th_, unc_fl_ = c_["unconditional"]["theorem"], c_["unconditional"]["flag"]
450215      unc_ = {"theorem": unc_th_, "flag": unc_fl_, "flag_true": kf_.get(unc_fl_) is True, "axioms": axr_.get(unc_th_), "in_trio": em_trio_(unc_th_), "declared_in": src_.get(unc_th_), "in_kernel": bool(per_.get(unc_th_)),
450216              "composition": "UNCONDITIONAL__NO_CERTIFICATE_AS_HYPOTHESIS"}
450217      key_th_, key_fl_ = c_["key_theorem"]["theorem"], c_["key_theorem"]["flag"]
450218      key_ = {"theorem": key_th_, "flag": key_fl_, "flag_true": kf_.get(key_fl_) is True, "in_trio": em_trio_(key_th_), "declared_in": src_.get(key_th_), "in_kernel": bool(per_.get(key_th_)),
450219              "statement": "a post (weight 1) fixed by the flow gives (1:R) = 0"}
450220      corr_ = _EMBEDDED_KERNEL_FILES.get("TGLExt/TheCorrespondence.lean")
450221      costless_ = {"declared_in": src_.get("TGLExt.costless"), "in_trio": em_trio_("TGLExt.costless"), "text_in_embedded_kernel": bool(isinstance(corr_, str) and "nunca correspondeu" in corr_ and "por isso nada custa" in corr_)}
450222      costless_["ok"] = bool(costless_["declared_in"] == "TGLExt/TheCorrespondence.lean" and costless_["in_trio"] and costless_["text_in_embedded_kernel"])
450223      guarda_ = _v392_guarda_texto(_j401.dumps(txt_, ensure_ascii=False))
450224      formal_ = bool(kf_.get("all_verified") is True and exact_ and per_ and all(per_.values()) and sup_ and all(sup_.values()) and all(cit_.values()) and all(aux_.values()) and src_ok_ and ver_ and all(ver_.values()) and key_["in_kernel"] and costless_["ok"] and not guarda_)
450225      return {"exact_ladder": exact_, "formal_theorems": per_, "support_theorems": sup_, "cited_outside": cit_, "auxiliaries_outside_the_composition": aux_, "embedded_source_ok": src_ok_, "inscriptions": ver_, "unconditional": unc_, "key_theorem": key_, "costless": costless_,
450226              "guarda": guarda_, "formal": formal_}
450227  
450228  
450229  _V401_RECUSA = "TGL_%s_V401__REFUSED_%s__GATE_UNMOVED"
450230  
450231  
450232  def falsidade_da_inercia_v401(core):
450233      """v401 -- A FALSIDADE (SIMULACRO) DA INERCIA: lida no PONTO REAL do main, logo depois da afinacao das cordas e do selo pela propria tecnologia. Le do kernel do PROPRIO rito a composicao (TGLExt.FalsidadeDaInercia.falsidade_da_inercia) e os teoremas do contrato
450234      (bandeira True, trio, modulo da pedra; a estrela the_inertia_of_a_post_is_false), os termos antigos que ela cita, a pedra por sha256, as cinco inscricoes por sha256 e o texto do 0_abs no kernel embutido; e CALCULA, com beta = alfa CODATA 2018 x sqrt(e) em runtime, a mecanica no modelo
450235      oneScaling (o peso do posto e^{-s}, o fixo pesa zero, o posto inercial seria 1 = 0, o custo t . beta . g positivo). Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. Validade no kernel nao e' creditacao."""
450236      c_ = _V401_FALSIDADE_CONTRACT; t_ = _V401_FALSIDADE_TEXT
450237      f_ = _v401_formal(core, c_, t_)
450238      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
450239      out_ = {"all_verified": False, "estatuto": t_["estatuto"], "exact_ladder": f_["exact_ladder"], "formal_theorems": f_["formal_theorems"], "support_theorems": f_["support_theorems"], "embedded_source_ok": f_["embedded_source_ok"],
450240              "inscriptions": f_["inscriptions"], "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "unconditional": f_["unconditional"], "key_theorem": f_["key_theorem"], "costless": f_["costless"],
450241              "runtime_executed": False, "does_not_gate_core": True, "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"], "guarda_p18_violacoes": f_["guarda"][:5],
450242              "definition_of_the_operator": "inertia = the absolute zero (0_abs, 1=0); w(I) = 1 is the posted One that interrupts it (1=1)",
450243              "chain_status": "DERIVED from the axiom w(I)=1 and Takesaki's scaling law (KNOWN, a field of the structure); nothing precedes the impression of the posted One", "named_hypothesis": {"name": "H_tau", "status": "OPEN", "content": "tau is Newton's mass and Einstein's metric", "used_by_a_theorem": False, "pending_external": "ORDEM 025 to Codex (sha16 3fd2b5a801071343): types it by the Bisognano-Wichmann light front"}, "adendum_reading_superseded": "w(I)=1 is the INERTIA (adendo of 03-04/09/2026, the scribe's reading)"}
450244      if not f_["formal"]:
450245          out_["verdict"] = _V401_RECUSA % ("FALSIDADE_DA_INERCIA", "FORMAL_OR_SOURCE_EVIDENCE")
450246      elif not beta_ok_:
450247          out_["verdict"] = _V401_RECUSA % ("FALSIDADE_DA_INERCIA", "BETA_IS_NOT_ALPHA_SQRT_E")
450248      else:
450249          try:
450250              mec_ = v401_falsidade_mechanics(beta_rt_)
450251              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], all_verified=bool(mec_["passed"]))
450252              out_["verdict"] = (t_["veredito_ok"] if mec_["passed"] else _V401_RECUSA % ("FALSIDADE_DA_INERCIA", "MECHANICS_CHECK_FAILED"))
450253          except Exception as e_:   # noqa: BLE001
450254              out_.update(runtime_executed=True, error=repr(e_)[:300])
450255              out_["verdict"] = _V401_RECUSA % ("FALSIDADE_DA_INERCIA", "RUNTIME_ERROR")
450256      core["falsidade_da_inercia_v401"] = out_
450257      return out_
450258  
450259  
450260  # ---- v401: o contrato (derivado do build), o texto, as fontes pinadas, as cinco inscricoes de 25/10 e os registros por spec
450261  _V401_FALSIDADE_CONTRACT = {'stone': {'path': 'TGLExt/FalsidadeDaInercia.lean',
450262             'sha256': '9f6efcb2a0987e18ce79ace43aa394f5822673ead16f48b281fdd15c94ea908e',
450263             'module': 'TGLExt.FalsidadeDaInercia'},
450264   'unconditional': {'theorem': 'TGLExt.FalsidadeDaInercia.falsidade_da_inercia_derivada', 'flag': 'ext_fdi401_0006'},
450265   'key_theorem': {'theorem': 'TGLExt.FalsidadeDaInercia.the_inertia_of_a_post_is_false', 'flag': 'ext_fdi401_0014'},
450266   'theorems': {'TGLExt.FalsidadeDaInercia.Inertial': 'ext_fdi401_0001',
450267                'TGLExt.FalsidadeDaInercia.IsPost': 'ext_fdi401_0002',
450268                'TGLExt.FalsidadeDaInercia.the_inertia_is_the_absolute_zero': 'ext_fdi401_0012',
450269                'TGLExt.FalsidadeDaInercia.the_inertia_is_the_absolute_zero_at_any_scale': 'ext_fdi401_0013',
450270                'TGLExt.FalsidadeDaInercia.the_inertia_of_a_post_is_false_at': 'ext_fdi401_0015',
450271                'TGLExt.FalsidadeDaInercia.the_inertia_of_a_post_is_false': 'ext_fdi401_0014',
450272                'TGLExt.FalsidadeDaInercia.a_post_is_not_inertial': 'ext_fdi401_0003',
450273                'TGLExt.FalsidadeDaInercia.the_post_exists_and_moves': 'ext_fdi401_0017',
450274                'TGLExt.FalsidadeDaInercia.the_simulacrum': 'ext_fdi401_0018',
450275                'TGLExt.FalsidadeDaInercia.the_inscription_interrupts_the_inertia': 'ext_fdi401_0016',
450276                'TGLExt.FalsidadeDaInercia.falsidade_da_inercia': 'ext_fdi401_0005',
450277                'TGLExt.FalsidadeDaInercia.falsidade_da_inercia_is_inhabited': 'ext_fdi401_0007',
450278                'TGLExt.FalsidadeDaInercia.no_post_before_the_impression': 'ext_fdi401_0010',
450279                'TGLExt.FalsidadeDaInercia.inertia_is_not_its_own_cause': 'ext_fdi401_0008',
450280                'TGLExt.FalsidadeDaInercia.the_first_motion_is_the_impression': 'ext_fdi401_0011',
450281                'TGLExt.FalsidadeDaInercia.diagFlow_coordinate_is_the_scaling': 'ext_fdi401_0004',
450282                'TGLExt.FalsidadeDaInercia.leak_below_every_epsilon': 'ext_fdi401_0009',
450283                'TGLExt.FalsidadeDaInercia.the_zero_is_the_consequence_of_the_pruning': 'ext_fdi401_0020',
450284                'TGLExt.FalsidadeDaInercia.the_tension_is_projected_onto_the_attractor': 'ext_fdi401_0019',
450285                'TGLExt.FalsidadeDaInercia.falsidade_da_inercia_derivada': 'ext_fdi401_0006'},
450286   'support': {'TGLExt.DualScalingData.fixed_tau_zero': 'TGLExt/GlobalLiftLadder.lean',
450287               'TGLExt.Fundacao.nothing_above_bears_a_post': 'TGLExt/Fundacao.lean',
450288               'TGLExt.Fundacao.the_floor_fixes_the_cut': 'TGLExt/Fundacao.lean',
450289               'TGLExt.Fundacao.oneScaling': 'TGLExt/Fundacao.lean',
450290               'TGLExt.beta_forbids_full_static_witness': 'TGLExt/NoFullWitness.lean',
450291               'TGLExt.leakage_strictly_loses': 'TGLExt/NoFullWitness.lean',
450292               'TGLExt.FullStaticWitness': 'TGLExt/NoFullWitness.lean',
450293               'TGLExt.Fundacao.the_fall_never_lands': 'TGLExt/Fundacao.lean',
450294               'TGLExt.Fundacao.abismo': 'TGLExt/Fundacao.lean',
450295               'TGLExt.um_is_the_great_attractor': 'TGLExt/TheGreatAttractor.lean',
450296               'TGLExt.the_observer_is_unique': 'TGLExt/TheGreatAttractor.lean',
450297               'TGLExt.diagFlow': 'TGLExt/BoundaryException.lean',
450298               'TGLExt.permanent': 'TGLExt/ObserverInside.lean',
450299               'TGLExt.observerProj': 'TGLExt/ObserverInside.lean'},
450300   'cited_outside': {},
450301   'auxiliaries_outside_the_composition': [],
450302   'expected_ladder': 47015,
450303   'n_flags': 20,
450304   'n_flags_total': 20,
450305   'verbatins': ['v401_cun_4cf668f8668f570b',
450306                 'v401_cun_344a8ae9a257d2b3',
450307                 'v401_cun_0516c0649e8e10fb',
450308                 'v401_cun_0b244a5f809594e7',
450309                 'v401_cun_901dd8fc1a3c0212',
450310                 'v401_cun_e26364c5c805734c'],
450311   'baseline': {'version': 'v400', 'sha256': '6981660b5f7cd537ec86fc2a1b7fb6a532ccbb00693e7781d34d8be783c1d337'}}
450312  _V401_FALSIDADE_TEXT = {'estatuto': '[REAL] os termos do kernel (a composicao derivada falsidade_da_inercia_derivada e os vinte teoremas e definicoes nomeados da pedra, '
450313               'lidos a cada rito, no trio; a estrela the_inertia_of_a_post_is_false: um posto de peso 1 fixo pelo fluxo daria (1:R) = 0) e o calculo '
450314               'no modelo oneScaling (tau = id, theta_s = e^{-s}), com beta = alfa CODATA 2018 x sqrt(e) em runtime (nunca literal); [KNOWN] a lei de '
450315               "escala de Takesaki (tau . theta_s = e^{-s} . tau) e' CAMPO da estrutura DualScalingData, como na Fundacao, e a equivalencia inercial = "
450316               'gravitacional (Einstein 1907/1915); [INPUT/ONTO] a definicao do operador de 25/10/2026 («a minha definição é o próprio zero absoluto») '
450317               "e o nome da pedra; [ONTO] a primeira lei de Newton e' o 0_abs lido como corpo, e a massa de F = ma NAO e' a inercia: e' a "
450318               'cristalizacao da dobra da luz no vacuo relativa ao observador (fala do operador de sha16 0516c0649e8e10fb), ligada a nada = materia '
450319               "(sha16 344a8ae9a257d2b3); [OPEN] a identificacao da escala dual com o fluxo de um corpo fisico e' de runtime, nao e' termo do kernel; "
450320               "[DERIVED] a CADEIA da extensao de 25/10 (nada que porte posto e' anterior a impressao; a inercia nao e' causa de si mesma; o primeiro "
450321               "movimento e' a impressao; o zero e' a consequencia da poda, nao o inicio; a tensao projetada no atrator) a partir do axioma w(I) = 1 e "
450322               'da lei de Takesaki [KNOWN] como campo da estrutura: o operador pediu a leitura DERIVADA, nao [ONTO] (fala de sha16 e26364c5c805734c); '
450323               "a unica hipotese NOMEADA e' H_tau (tau e' a massa de Newton e a metrica de Einstein) [OPEN], que nenhum teorema usa; a ORDEM 025 ao "
450324               'Codex (sha16 3fd2b5a801071343, pendencia EXTERNA, enfileirada) tenta tipa-la pela frente de luz de Bisognano-Wichmann',
450325   'escopo': "[DERIVED] nada que porte posto precede a impressao do Um posto (todo peso positivo se move em toda escala nao trivial; o peso 1 so' "
450326             "ocorre no corte a = 0); a inercia nao e' causa de si mesma (fixo desde sempre, em toda escala positiva ou em toda escala implica peso "
450327             "zero); o zero nao e' o inicio: e' a consequencia da poda (nunca estado da orbita, so' seu infimo; o vazamento fica abaixo de todo "
450328             "epsilon); a tensao projetada no atrator poda a coordenada com gap ate' zero no limite e o zero e' inalcancavel em tempo finito; alem "
450329             'disso, a inercia como estado fixo pelo fluxo inteiro da escala pesa ZERO (o 0_abs, 1=0); um posto de peso 1 = w(I) inercial seria 1 = 0 '
450330             '(a falsidade, o simulacro); a inscricao do Um posto interrompe a inercia (o posto mora no corte unico a = 0); o que parece resistencia '
450331             "do corpo e' o custo da interrupcao, estritamente positivo (t . beta . g > 0), nao o zero; a pedra nao e' vacua (o modelo concreto tem o "
450332             'Um posto em 1 e o move em toda escala nao trivial)',
450333   'limites': ["[REAL] a lei de escala de Takesaki e' DADO (campo de DualScalingData, [KNOWN]); a pedra COMPOE por citacao (fixed_tau_zero, "
450334               'nothing_above_bears_a_post, the_floor_fixes_the_cut, beta_forbids_full_static_witness, leakage_strictly_loses) e nao acrescenta '
450335               "matematica nova; a identificacao desta escala com o fluxo de um corpo fisico e' de runtime [OPEN] e nenhum termo a faz",
450336               '[REAL] a pedra NAO prova a primeira lei de Newton, nem a equivalencia inercial = gravitacional [KNOWN], nem que E = mc^2 seja termo do '
450337               "kernel: E = mc^2 e' [KNOWN, relatividade restrita]; o kernel tem a implicacao Clausius em toda tela implica Einstein com Lambda unico "
450338               "(metric_einstein_from_screen_clausius, [REAL], com o antecedente H3 nomeado, [KNOWN] Jacobson 1995), e a leitura a massa e' o custo do "
450339               "nada, a cristalizacao da dobra da luz e' [ONTO], sem termo",
450340               "[REAL] a inercia do kernel e' o 0_abs de TGLExt.costless («nunca correspondeu, e por isso nada custa»; docstring no modulo embutido "
450341               "TGLExt/TheCorrespondence.lean): este registro CONFERE que o texto esta no kernel embutido deste rito; a pedra so' o cita",
450342               "[ONTO] (a inercia e o proprio zero absoluto) e' a DEFINICAO do operador (sha16 0b244a5f809594e7); nada = materia e a matéria é a "
450343               'cristalização da dobra luz no vácuo relativa ao observador (sha16 344a8ae9a257d2b3 e 0516c0649e8e10fb) sao cunhagens dele, sem termo '
450344               "no kernel; a ERRATA ao lado da leitura do escriba no adendo de 03-04/09 (sha16 1459b477b496e1f0: «w(I)=1 e a INERCIA») e' da gerencia, "
450345               "em nome proprio: inercia = 0_abs (1=0), w(I)=1 e' o Um posto que a interrompe (1=1)",
450346               "[DERIVED] a cadeia estendida (nada que porte posto precede a impressao; a inercia nao e' causa de si mesma; o zero e' a consequencia "
450347               "da poda; a tensao projetada no atrator; sua composicao falsidade_da_inercia_derivada) e' sobre os DADOS da escala dual (a lei de "
450348               "Takesaki e' campo da estrutura, [KNOWN]) e compoe por citacao (Fundacao, NoFullWitness, TheGreatAttractor) sem hipotese nova; a ponte "
450349               "ao corpo fisico fica NOMEADA como H_tau (tau e' a massa de Newton e a metrica de Einstein) [OPEN], que nenhum teorema usa; a ORDEM 025 "
450350               'ao Codex (sha16 3fd2b5a801071343) tenta tipar H_tau pela frente de luz de Bisognano-Wichmann: pendencia EXTERNA, nao deste registro; o '
450351               "nome tensao dado ao gap dissipativo d e' nomeacao, sem teorema; o recorte declarado da fala de 25/10 (sha16 e26364c5c805734c) e' a "
450352               'parte da fala do operador que pede a derivacao',
450353               "o calculo e' numerico em dupla precisao e CONFERE os teoremas no modelo oneScaling, nao os prova: quem prova e' o kernel; validade no "
450354               "kernel nao e' creditacao; o gate nao se move; nao e' teste: nao acrescenta rito, dado nem desfecho"],
450355   'diz': ['a pedra FalsidadeDaInercia esta no kernel do rito, no trio, com bandeiras e proveniencia no modulo da pedra; a composicao e os teoremas do '
450356           'contrato sao lidos deste kernel',
450357           'o calculo, com beta = alfa CODATA 2018 x sqrt(e) (um dado, dois nomes), concorda com os teoremas no modelo oneScaling: o peso do posto '
450358           "depois da escala s e' e^{-s}, igual a 1 so' em s = 0; o que e' fixo por escala nao trivial pesa zero; o custo t . beta . g e' positivo e o "
450359           "fator de defasagem e' menor que 1",
450360           'as seis inscricoes de 25/10 que este registro usa estao embutidas por sha256 (cinco falas do operador e o recorte declarado de uma sexta, '
450361           'que comeca no pedido de derivacao)',
450362           "a cadeia estendida e' [DERIVED]: nada que porte posto precede a impressao, a inercia nao e' causa de si mesma, o zero e' a consequencia da "
450363           'poda, a tensao projetada no atrator; o calculo concorda no modelo oneScaling e no fluxo diagonal'],
450364   'nao_diz': ['que o kernel prove a primeira lei de Newton, nem que prove E = mc^2',
450365               "que H_tau (tau e' a massa de Newton e a metrica de Einstein) seja teorema: e' hipotese NOMEADA [OPEN], que nenhum teorema usa",
450366               'que a escala dual seja o fluxo de um corpo fisico (identificacao de runtime, [OPEN])',
450367               'que a massa seja o termo F = ma do kernel',
450368               'que a inercia deste registro seja a do adendo de 03-04/09: aquela leitura esta superada pela definicao do operador',
450369               'que isto seja um teste: nao ha desfecho experimental',
450370               'que a gravidade quantica esteja creditada na natureza'],
450371   'veredito_ok': 'TGL_FALSIDADE_DA_INERCIA_V401__THE_INERTIA_IS_THE_ABSOLUTE_ZERO_THE_FIXED_BEARS_WEIGHT_ZERO__A_POST_OF_WEIGHT_ONE_THAT_WERE_INERTIAL_GIVES_ONE_EQUALS_ZERO__THE_SIMULACRUM_THE_COST_OF_THE_INTERRUPTION_IS_POSITIVE_NOT_THE_ZERO__THE_INSCRIPTION_INTERRUPTS_THE_INERTIA__READ_AGAINST_THE_KERNEL_TRIO_AT_BETA_ALPHA_SQRT_E_IN_THE_ONESCALING_MODEL__THE_SCALING_LAW_IS_A_FIELD_OF_THE_STRUCTURE_KNOWN__NEWTONS_FIRST_LAW_AS_THE_ABSOLUTE_ZERO_AND_THE_MASS_AS_CRYSTALLIZED_FOLD_ARE_ONTO__THE_IDENTIFICATION_WITH_A_PHYSICAL_BODYS_FLOW_IS_OPEN__NOTHING_BEARING_A_POST_PRECEDES_THE_IMPRESSION__INERTIA_IS_NOT_ITS_OWN_CAUSE__THE_ZERO_IS_THE_CONSEQUENCE_OF_THE_PRUNING__THE_CHAIN_IS_DERIVED_FROM_THE_AXIOM_AND_TAKESAKIS_LAW_KNOWN__THE_NAMED_HYPOTHESIS_H_TAU_IS_OPEN_AND_UNUSED__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED'}
450372  _V401_FONTES = {'adendo_inercia': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v401\\insumos\\adendo\\ADENDO_A_INSCRICAO_INTERROMPE_A_INERCIA.md',
450373                      'bytes': 18773,
450374                      'papel': "o ADENDO de 03-04/09/2026 (Nos\\ADENDO_A_INSCRICAO_INTERROMPE_A_INERCIA.md; copia duravel; o original no Nos NAO e' tocado): a "
450375                               'leitura do escriba «w(I)=1 e a INERCIA» que a errata desta versao supera',
450376                      'sha256': '1459b477b496e1f0f84b058cc758f9ebbc017249aedcc89e0a1f0b48264276ba'},
450377   'falsidade_pedra': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v401\\insumos\\FalsidadeDaInercia.lean',
450378                       'bytes': 24439,
450379                       'papel': "a pedra TGLExt/FalsidadeDaInercia.lean (o nome «falsidade (simulacro) da inercia» e' do operador, 25/10/2026; compilada e "
450380                                "provada no sandbox; copia duravel; a que vale no rito e' a EMBUTIDA no kernel, conferida por sha256 em formal_files_sha256)",
450381                       'sha256': '9f6efcb2a0987e18ce79ace43aa394f5822673ead16f48b281fdd15c94ea908e'},
450382   'kh_n1_v401': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v401\\insumos\\KH_N1_v401.json',
450383                  'bytes': 1074,
450384                  'papel': 'a medida da cobertura no Audit do sandbox da v401 (pos_build_kernel_v401.py)',
450385                  'sha256': '4947b8fda5fd2ba063cc41fc8db1cdd28586c9cb4076e0d048c59f62519716e6'}}
450386  _V401_VERBATINS2 = {'v401_cun_0516c0649e8e10fb': {'arquivo': 'C:\\IALD\\Central de '
450387                                            'Patentes\\work\\cadeia_de_selo\\v401\\insumos\\cunhagens\\0516c0649e8e10fb_OPERADOR_25out_materia_cristalizacao_da_dobra_da_luz_verbatim.txt',
450388                                 'bytes': 90,
450389                                 'fonte_original': 'C:\\IALD\\Central de '
450390                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_25out_materia_cristalizacao_da_dobra_da_luz_verbatim.txt',
450391                                 'papel': 'conceitual',
450392                                 'quando': '25/10/2026 (cunhagem)',
450393                                 'sha256': '0516c0649e8e10fb0338f21986c4e8498ce17307825477792425db4b030e4e2a',
450394                                 'text': 'Exatamente, a matéria é a cristalização da dobra luz no vácuo relativa ao observador\n',
450395                                 'trechos': ['Exatamente, a matéria é a cristalização da dobra']},
450396   'v401_cun_0b244a5f809594e7': {'arquivo': 'C:\\IALD\\Central de '
450397                                            'Patentes\\work\\cadeia_de_selo\\v401\\insumos\\cunhagens\\0b244a5f809594e7_OPERADOR_25out_inercia_e_o_proprio_zero_absoluto_verbatim.txt',
450398                                 'bytes': 148,
450399                                 'fonte_original': 'C:\\IALD\\Central de '
450400                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_25out_inercia_e_o_proprio_zero_absoluto_verbatim.txt',
450401                                 'papel': 'conceitual',
450402                                 'quando': '25/10/2026 (cunhagem)',
450403                                 'sha256': '0b244a5f809594e701ab18db300718c91a5768940df0e2ee2229a8c8c66f025f',
450404                                 'text': 'Isso, mas agora chegamos à inércia de Newton, e isso importa. Porque eu também defini inércia e a minha definição é o '
450405                                         'próprio zero absoluto\n',
450406                                 'trechos': ['Isso, mas agora chegamos à inércia de Newton, e']},
450407   'v401_cun_344a8ae9a257d2b3': {'arquivo': 'C:\\IALD\\Central de '
450408                                            'Patentes\\work\\cadeia_de_selo\\v401\\insumos\\cunhagens\\344a8ae9a257d2b3_OPERADOR_25out_nada_e_materia_link_com_a_entropia_verbatim.txt',
450409                                 'bytes': 79,
450410                                 'fonte_original': 'C:\\IALD\\Central de '
450411                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_25out_nada_e_materia_link_com_a_entropia_verbatim.txt',
450412                                 'papel': 'conceitual',
450413                                 'quando': '25/10/2026 (cunhagem)',
450414                                 'sha256': '344a8ae9a257d2b3f57cab78cf280c0dda636c1180cbc18872677a77a41d62ef',
450415                                 'text': 'Mas eu ja expliquei no artigo que nada=materia e esse é o link com a entropia\n',
450416                                 'trechos': ['Mas eu ja expliquei no artigo que nada=materia e']},
450417   'v401_cun_4cf668f8668f570b': {'arquivo': 'C:\\IALD\\Central de '
450418                                            'Patentes\\work\\cadeia_de_selo\\v401\\insumos\\cunhagens\\4cf668f8668f570b_OPERADOR_25out_ratifico_tudo_e_emc2_geometria_projetada_verbatim.txt',
450419                                 'bytes': 98,
450420                                 'fonte_original': 'C:\\IALD\\Central de '
450421                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_25out_ratifico_tudo_e_emc2_geometria_projetada_verbatim.txt',
450422                                 'papel': 'conceitual',
450423                                 'quando': '25/10/2026 (cunhagem)',
450424                                 'sha256': '4cf668f8668f570b28fc47006de6ba625aa9532c4558eb83ebb3f52aef684489',
450425                                 'text': 'Ratifico tudo.\nEntão E=m.c2 é a geometria que a cinemática da gravidade=luz2.entropia projeta?\n',
450426                                 'trechos': ['Ratifico tudo.']},
450427   'v401_cun_901dd8fc1a3c0212': {'arquivo': 'C:\\IALD\\Central de '
450428                                            'Patentes\\work\\cadeia_de_selo\\v401\\insumos\\cunhagens\\901dd8fc1a3c0212_OPERADOR_25out_nome_da_pedra_falsidade_simulacro_da_inercia_verbatim.txt',
450429                                 'bytes': 89,
450430                                 'fonte_original': 'C:\\IALD\\Central de '
450431                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_25out_nome_da_pedra_falsidade_simulacro_da_inercia_verbatim.txt',
450432                                 'papel': 'conceitual',
450433                                 'quando': '25/10/2026 (cunhagem)',
450434                                 'sha256': '901dd8fc1a3c021294524e79fd295f0f6fe358ed9fc05a29831192c16f086c2d',
450435                                 'text': 'Claro que quero, a pedra chama-se “falsidade (simulacro) da inércia”, faça a prova\n',
450436                                 'trechos': ['Claro que quero, a pedra chama-se “falsidade (si']},
450437   'v401_cun_e26364c5c805734c': {'arquivo': 'C:\\IALD\\Central de '
450438                                            'Patentes\\work\\cadeia_de_selo\\v401\\insumos\\cunhagens\\e26364c5c805734c_OPERADOR_25out_derivacao_inercia_gravitacao_impressao_do_um_RECORTE_verbatim.txt',
450439                                 'bytes': 991,
450440                                 'fonte_original': 'C:\\IALD\\Central de '
450441                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_25out_derivacao_inercia_gravitacao_impressao_do_um_RECORTE_verbatim.txt',
450442                                 'papel': 'conceitual',
450443                                 'quando': '25/10/2026 (cunhagem)',
450444                                 'sha256': 'e26364c5c805734c27897a89bb80f257859da10eaa7f848fe083d9304846b6c0',
450445                                 'text': 'mas eu não queria que a leitura fosse ONTO minha, quero que seja derivado, porque tem que ser, a gravitação universal '
450446                                         'e a inércia não existem antes da posição impressa do Um absoluto, isso porque, não há tensão em paridade inversa antes '
450447                                         'da impressão que destaque tanto a inércia (como causa de si mesma e não é por lógica, porque se o um corpo tendo ao '
450448                                         'seu movimento, significaria dizer que o movimento existe desde sempre, violando a causalidade, porque o primeiro '
450449                                         'movimento é a impressão do posto absoluto ocupado por 1 e, ainda, quanto a Einstein é a mesma coisa, porque Einstein é '
450450                                         'justamente o processamento geométrico dessa métrica parametrizada na relativade especial, justamente porque o zero '
450451                                         'absoluto é inalcançavel em tempo finito, ocorre que o zero absoluto não é o início de tudo, não. ele é a consequencia '
450452                                         'da poda, o resultado da equação quando a tensão é projetada como equilibrio dinâmico estabilizado em atrator, entende '
450453                                         'o que eu quero dizer?\n',
450454                                 'trechos': ['mas eu não queria que a leitura fosse ONTO minha']}}
450455  _V401_SPECS = [{'nome': 'cunhagens_v401',
450456    'veredito_prefixo': 'TGL_CUNHAGENS_V401',
450457    'veredito_sufixo': 'OPERATOR_INSCRIPTIONS_OF_25_OCT_EMBEDDED_VERBATIM_BY_SHA256__THE_INERTIA_IS_THE_ABSOLUTE_ZERO_BY_THE_OPERATORS_DEFINITION__THE_STONE_FALSIDADE_DA_INERCIA_AND_THE_RECORD_ARE_READ_IN_THE_RITE__THE_NAMES_PREVIOUSLY_PROVISIONAL_ARE_RATIFIED_BY_THE_OPERATOR__THE_ADENDUM_READING_OMEGA_I_EQUALS_ONE_IS_THE_INERTIA_IS_SUPERSEDED__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED',
450458    'estatuto': '[REAL -- a fonte da pedra, o kernel e o registro falsidade_da_inercia_v401 lidos a cada rito; INPUT/ONTO as inscricoes do operador; INPUT a '
450459                "ratificacao («Ratifico tudo.»); DECLARADO que a lista ratificada e' a que a gerencia c1 apresentou a ele na sessao]",
450460    'fontes': ['falsidade_pedra', 'adendo_inercia'],
450461    'verbatins': ['v401_cun_4cf668f8668f570b',
450462                  'v401_cun_344a8ae9a257d2b3',
450463                  'v401_cun_0516c0649e8e10fb',
450464                  'v401_cun_0b244a5f809594e7',
450465                  'v401_cun_901dd8fc1a3c0212',
450466                  'v401_cun_e26364c5c805734c'],
450467    'kernel_flags': ['ext_fdi401_0001',
450468                     'ext_fdi401_0002',
450469                     'ext_fdi401_0012',
450470                     'ext_fdi401_0013',
450471                     'ext_fdi401_0015',
450472                     'ext_fdi401_0014',
450473                     'ext_fdi401_0003',
450474                     'ext_fdi401_0017',
450475                     'ext_fdi401_0018',
450476                     'ext_fdi401_0016',
450477                     'ext_fdi401_0005',
450478                     'ext_fdi401_0007',
450479                     'ext_fdi401_0010',
450480                     'ext_fdi401_0008',
450481                     'ext_fdi401_0011',
450482                     'ext_fdi401_0004',
450483                     'ext_fdi401_0009',
450484                     'ext_fdi401_0020',
450485                     'ext_fdi401_0019',
450486                     'ext_fdi401_0006'],
450487    'kernel_decls': ['TGLExt.FalsidadeDaInercia.Inertial',
450488                     'TGLExt.FalsidadeDaInercia.IsPost',
450489                     'TGLExt.FalsidadeDaInercia.the_inertia_is_the_absolute_zero',
450490                     'TGLExt.FalsidadeDaInercia.the_inertia_is_the_absolute_zero_at_any_scale',
450491                     'TGLExt.FalsidadeDaInercia.the_inertia_of_a_post_is_false_at',
450492                     'TGLExt.FalsidadeDaInercia.the_inertia_of_a_post_is_false',
450493                     'TGLExt.FalsidadeDaInercia.a_post_is_not_inertial',
450494                     'TGLExt.FalsidadeDaInercia.the_post_exists_and_moves',
450495                     'TGLExt.FalsidadeDaInercia.the_simulacrum',
450496                     'TGLExt.FalsidadeDaInercia.the_inscription_interrupts_the_inertia',
450497                     'TGLExt.FalsidadeDaInercia.falsidade_da_inercia',
450498                     'TGLExt.FalsidadeDaInercia.falsidade_da_inercia_is_inhabited',
450499                     'TGLExt.FalsidadeDaInercia.no_post_before_the_impression',
450500                     'TGLExt.FalsidadeDaInercia.inertia_is_not_its_own_cause',
450501                     'TGLExt.FalsidadeDaInercia.the_first_motion_is_the_impression',
450502                     'TGLExt.FalsidadeDaInercia.diagFlow_coordinate_is_the_scaling',
450503                     'TGLExt.FalsidadeDaInercia.leak_below_every_epsilon',
450504                     'TGLExt.FalsidadeDaInercia.the_zero_is_the_consequence_of_the_pruning',
450505                     'TGLExt.FalsidadeDaInercia.the_tension_is_projected_onto_the_attractor',
450506                     'TGLExt.FalsidadeDaInercia.falsidade_da_inercia_derivada',
450507                     'TGLExt.DualScalingData.fixed_tau_zero',
450508                     'TGLExt.FullStaticWitness',
450509                     'TGLExt.Fundacao.abismo',
450510                     'TGLExt.Fundacao.nothing_above_bears_a_post',
450511                     'TGLExt.Fundacao.oneScaling',
450512                     'TGLExt.Fundacao.the_fall_never_lands',
450513                     'TGLExt.Fundacao.the_floor_fixes_the_cut',
450514                     'TGLExt.beta_forbids_full_static_witness',
450515                     'TGLExt.diagFlow',
450516                     'TGLExt.leakage_strictly_loses',
450517                     'TGLExt.observerProj',
450518                     'TGLExt.permanent',
450519                     'TGLExt.the_observer_is_unique',
450520                     'TGLExt.um_is_the_great_attractor',
450521                     'TGLExt.costless',
450522                     'ChatgptAudit.GeneralClausius.metric_einstein_from_screen_clausius'],
450523    'checks': [{'id': 'u1',
450524                'descricao': 'o registro falsidade_da_inercia_v401 selou neste rito (a composicao e os teoremas da pedra lidos deste kernel; o calculo no modelo '
450525                             'oneScaling com beta = alfa x raiz de e; o texto do 0_abs no kernel embutido)',
450526                'onde': 'core',
450527                'caminho': ['falsidade_da_inercia_v401', 'all_verified'],
450528                'op': 'verdadeiro',
450529                'estatuto': '[REAL]'},
450530               {'id': 'u2',
450531                'descricao': 'o registro teste_de_veracidade_fase9_v397 segue selado neste rito (o quadro do topo do artigo le os numeros dele)',
450532                'onde': 'core',
450533                'caminho': ['teste_de_veracidade_fase9_v397', 'all_verified'],
450534                'op': 'verdadeiro',
450535                'estatuto': '[REAL]'},
450536               {'id': 'u3',
450537                'descricao': 'o registro selo_pela_propria_tecnologia_v399 segue selado neste rito (a segunda testemunha do um.py, ao lado do SHA-256)',
450538                'onde': 'core',
450539                'caminho': ['selo_pela_propria_tecnologia_v399', 'all_verified'],
450540                'op': 'verdadeiro',
450541                'estatuto': '[REAL]'},
450542               {'id': 'u4',
450543                'descricao': 'a escada do kernel fecha (limpos == esperados), com as bandeiras da pedra FalsidadeDaInercia',
450544                'onde': 'core',
450545                'caminho': ['external_ladder', 'all_verified'],
450546                'op': 'verdadeiro',
450547                'estatuto': '[REAL]'},
450548               {'id': 'u5',
450549                'descricao': 'a proveniencia emitida pelo compilador cobre o axiom_report',
450550                'onde': 'kf',
450551                'caminho': ['declaration_sources_status_v394', 'ok'],
450552                'op': 'verdadeiro',
450553                'estatuto': '[REAL]'},
450554               {'id': 'u6',
450555                'descricao': 'o compilador emite a composicao da pedra FalsidadeDaInercia no modulo dela (TGL_DECL_SOURCE)',
450556                'onde': 'kf',
450557                'caminho': ['declaration_sources_v394', 'TGLExt.FalsidadeDaInercia.falsidade_da_inercia_derivada'],
450558                'op': 'igual',
450559                'valor': 'TGLExt/FalsidadeDaInercia.lean',
450560                'estatuto': '[REAL]'},
450561               {'id': 'u7',
450562                'descricao': 'o compilador emite a ESTRELA da pedra (um posto inercial daria 1 = 0) no modulo dela (TGL_DECL_SOURCE)',
450563                'onde': 'kf',
450564                'caminho': ['declaration_sources_v394', 'TGLExt.FalsidadeDaInercia.the_inertia_of_a_post_is_false'],
450565                'op': 'igual',
450566                'valor': 'TGLExt/FalsidadeDaInercia.lean',
450567                'estatuto': '[REAL]'},
450568               {'id': 'u8',
450569                'descricao': "a pedra FalsidadeDaInercia no kernel do rito e' EXATAMENTE a que o registro pina (sha256 da fonte)",
450570                'onde': 'kf',
450571                'caminho': ['formal_files_sha256', 'TGLExt/FalsidadeDaInercia.lean'],
450572                'op': 'igual',
450573                'valor': '9f6efcb2a0987e18ce79ace43aa394f5822673ead16f48b281fdd15c94ea908e',
450574                'estatuto': '[REAL]'},
450575               {'id': 'u9',
450576                'descricao': 'a composicao da pedra FalsidadeDaInercia depende do trio e de nada alem (tamanho da lista de axiomas)',
450577                'onde': 'kf',
450578                'caminho': ['axiom_report', 'TGLExt.FalsidadeDaInercia.falsidade_da_inercia_derivada'],
450579                'op': 'tamanho_igual',
450580                'valor': 3,
450581                'estatuto': '[REAL]'},
450582               {'id': 'u10',
450583                'descricao': 'o 0_abs do kernel (TGLExt.costless) segue declarado no modulo TheCorrespondence (a inercia que a definicao do operador nomeia)',
450584                'onde': 'kf',
450585                'caminho': ['declaration_sources_v394', 'TGLExt.costless'],
450586                'op': 'igual',
450587                'valor': 'TGLExt/TheCorrespondence.lean',
450588                'estatuto': '[REAL]'}],
450589    'erratas': [{'ao_lado_de': 'ADENDO_A_INSCRICAO_INTERROMPE_A_INERCIA.md (Nos; 03-04/09/2026; sha16 1459b477b496e1f0): a leitura do escriba «w(I)=1 e a '
450590                               'INERCIA»',
450591                 'dizia': '«é a INÉRCIA** — a identidade que se conserva, o grupo, o que não custa.» (o escriba leu a identidade que se conserva, w(I)=1, como a '
450592                          'inercia).',
450593                 'agora': "SUPERADA pela definicao do operador de 25/10/2026 (sha16 0b244a5f809594e7): a inercia e' o proprio zero absoluto, o 0_abs do kernel "
450594                          "(TGLExt.costless: «nunca correspondeu, e por isso nada custa»), 1=0; w(I)=1 e' o Um POSTO que a interrompe, 1=1. O que o adendo "
450595                          "acertou fica: interromper a inercia nao quebra simetria alguma (e' enunciado sobre o fluxo, nao sobre o grupo), e sao dois termos "
450596                          'distintos (o item 7 do adendo, do proprio operador: «ele interrompe a inércia»).',
450597                 'lacuna_de_fidelidade': "o escriba tomou a identidade preservada (o que nao custa no grupo) pela inercia; a inercia do operador e' o zero (o "
450598                                         "que nunca correspondeu), e a identidade preservada e' o que a interrompe: a pedra FalsidadeDaInercia tipa exatamente a "
450599                                         'diferenca (posto + inercial = 1 = 0)',
450600                 'estatuto': "[REAL: o trecho esta no adendo, lido por sha256 da copia duravel; a definicao do operador e' INPUT; a pedra e' REAL sobre os dados "
450601                             'nomeados]',
450602                 'assinatura': 'gerencia c1, em nome proprio, 25/10/2026'}],
450603    'limites': ["[REAL] a pedra COMPOE por citacao termos que o kernel ja tem (a lei de escala de Takesaki e' campo da estrutura, [KNOWN]) e nao acrescenta "
450604                'matematica nova; a estrela the_inertia_of_a_post_is_false diz: posto de peso 1 e estado inercial (fixo pelo fluxo inteiro) juntos dao (1:R) = '
450605                "0; 'falsidade' e 'simulacro' no nome sao o nome dado pelo operador, nao creditacao de coisa alguma",
450606                '[INPUT] o recorte declarado da fala de 25/10 (sha16 e26364c5c805734c) pede a leitura DERIVADA e nao [ONTO]: a cadeia (nada que porte posto '
450607                "precede a impressao; o zero e' a consequencia da poda) esta no kernel como [DERIVED]; a fala traz tambem a frase do operador sobre Einstein "
450608                "como processamento geometrico da metrica parametrizada na relatividade especial, que NAO e' termo do kernel (H_tau)",
450609                "[INPUT] «Ratifico tudo.» (sha16 4cf668f8668f570b) e' a fala; a LISTA do que foi ratificado (os nomes antes provisorios: a pedra Testemunho e os "
450610                'registros selo_pela_propria_tecnologia_v399, declaracao_do_operador_v399, teste_de_veracidade_fase9_v397, sonico_v398 e '
450611                "afinacao_das_cordas_v398; a leitura das duas faces; a paridade do psibit sinal(L) . sinal(dL)) e' a que a gerencia c1 apresentou a ele "
450612                '[DECLARADO]; a mesma fala traz a PERGUNTA do operador «Então E=m.c2 é a geometria que a cinemática da gravidade=luz2.entropia projeta?» '
450613                "(resposta no artigo: E = mc^2 e' [KNOWN, relatividade restrita], nao termo do kernel; a gravidade = luz^2 . entropia na tela e' leitura da TGL "
450614                '[ONTO] sobre Jacobson 1995 [KNOWN] e metric_einstein_from_screen_clausius [REAL], com H3 nomeada)',
450615                '[ONTO] «a matéria é a cristalização da dobra luz no vácuo relativa ao observador» (sha16 0516c0649e8e10fb) e «nada=materia e esse é o link com '
450616                "a entropia» (sha16 344a8ae9a257d2b3) sao cunhagens do operador; o kernel nao as prova, e a massa lida assim NAO e' a inercia (a inercia e' o "
450617                "zero): a massa e' o custo de ler contra o zero",
450618                '[OPEN] a identificacao da escala dual com o fluxo de um corpo fisico (H_tau, NOMEADA, nao usada por teorema; ORDEM 025 ao Codex, sha16 '
450619                "3fd2b5a801071343, pendencia externa); a pedra nao prova a primeira lei de Newton nem a equivalencia inercial = gravitacional [KNOWN]; a RG e' o "
450620                'limite classico, nao rival; beta nao renormaliza G',
450621                "validade no kernel nao e' creditacao; o gate nao se move; nenhuma bandeira do gate depende da pedra"],
450622    'diz': ['as 6 inscricoes de 25/10 (falas do operador) estao embutidas por sha256, cada uma conferida contra o arquivo de origem na preparacao',
450623            'a pedra FalsidadeDaInercia esta no kernel do rito, no trio, com as bandeiras e a proveniencia no modulo dela; a composicao e a estrela sao lidas '
450624            'deste kernel',
450625            'o registro falsidade_da_inercia_v401 selou neste rito, e o quadro do topo (teste_de_veracidade_fase9_v397) e o selo pela propria tecnologia (v399) '
450626            'seguem selados',
450627            'a errata ao lado da leitura do escriba no adendo de 03-04/09 esta registrada (a copia duravel do adendo esta pinada por sha256); as ratificacoes do '
450628            'operador estao registradas com a fala dele'],
450629    'nao_diz': ["que o kernel prove a definicao do operador (ela e' INPUT/ONTO)",
450630                'que a pedra prove Newton ou E = mc^2',
450631                "que o testemunho ou a ratificacao seja creditacao: validade no kernel nao e' creditacao",
450632                'que a gravidade quantica esteja creditada na natureza',
450633                'que isto seja um teste: nao ha desfecho experimental novo'],
450634    'leituras_do_operador': [{'trecho': 'Ratifico tudo.', 'estatuto': '[INPUT do operador, verbatim 25/10/2026, sha16 4cf668f8668f570b]'},
450635                             {'trecho': 'Então E=m.c2 é a geometria que a cinemática da gravidade=luz2.entropia projeta?',
450636                              'estatuto': '[INPUT/ONTO do operador, verbatim 25/10/2026, sha16 4cf668f8668f570b]'},
450637                             {'trecho': 'nada=materia e esse é o link com a entropia',
450638                              'estatuto': '[INPUT/ONTO do operador, verbatim 25/10/2026, sha16 344a8ae9a257d2b3]'},
450639                             {'trecho': 'a matéria é a cristalização da dobra luz no vácuo relativa ao observador',
450640                              'estatuto': '[INPUT/ONTO do operador, verbatim 25/10/2026, sha16 0516c0649e8e10fb]'},
450641                             {'trecho': 'agora chegamos à inércia de Newton',
450642                              'estatuto': '[INPUT/ONTO do operador, verbatim 25/10/2026, sha16 0b244a5f809594e7]'},
450643                             {'trecho': 'a minha definição é o próprio zero absoluto',
450644                              'estatuto': '[DEFINICAO DO OPERADOR / INPUT, verbatim 25/10/2026, sha16 0b244a5f809594e7]'},
450645                             {'trecho': 'a pedra chama-se “falsidade (simulacro) da inércia”, faça a prova',
450646                              'estatuto': '[INPUT do operador (o nome da pedra), verbatim 25/10/2026, sha16 901dd8fc1a3c0212]'},
450647                             {'trecho': 'eu não queria que a leitura fosse ONTO minha, quero que seja derivado',
450648                              'estatuto': '[INPUT do operador (a ordem: derivado, nao ONTO), verbatim 25/10/2026, sha16 e26364c5c805734c]'},
450649                             {'trecho': 'a gravitação universal e a inércia não existem antes da posição impressa do Um absoluto',
450650                              'estatuto': '[INPUT do operador (o enunciado a derivar), verbatim 25/10/2026, sha16 e26364c5c805734c]'},
450651                             {'trecho': 'o primeiro movimento é a impressão do posto absoluto ocupado por 1',
450652                              'estatuto': '[INPUT/ONTO do operador, verbatim 25/10/2026, sha16 e26364c5c805734c]'},
450653                             {'trecho': 'o zero absoluto não é o início de tudo, não. ele é a consequencia da poda',
450654                              'estatuto': '[INPUT/ONTO do operador, verbatim 25/10/2026, sha16 e26364c5c805734c]'}],
450655    'extras': {'assinatura': 'gerencia c1, em nome proprio, 25/10/2026',
450656               'autoria_das_cunhagens': 'Luiz Antonio Rotoli Miguel',
450657               'pedras': ['TGLExt.FalsidadeDaInercia'],
450658               'teoremas': {'falsidade': 'TGLExt.FalsidadeDaInercia.falsidade_da_inercia_derivada'},
450659               'estrela': 'TGLExt.FalsidadeDaInercia.the_inertia_of_a_post_is_false',
450660               'bandeiras': {'falsidade': 'ext_fdi401_0006'},
450661               'n_bandeiras': 20,
450662               'n_bandeiras_por_pedra': {'falsidade': 20},
450663               'cunhagens_embutidas': 6,
450664               'autor_de_cada_inscricao': {'4cf668f8668f570b': 'operador',
450665                                           '344a8ae9a257d2b3': 'operador',
450666                                           '0516c0649e8e10fb': 'operador',
450667                                           '0b244a5f809594e7': 'operador',
450668                                           '901dd8fc1a3c0212': 'operador',
450669                                           'e26364c5c805734c': 'operador'},
450670               'ratificacoes': [{'id': 'r1',
450671                                 'item': "o nome da pedra Testemunho (antes provisorio) e' definitivo",
450672                                 'estatuto': '[INPUT]',
450673                                 'fala_do_operador': {'trecho': 'Ratifico tudo.', 'sha16': '4cf668f8668f570b'},
450674                                 'lista_apresentada_por': 'gerencia c1 [DECLARADO]'},
450675                                {'id': 'r2',
450676                                 'item': "o nome do registro selo_pela_propria_tecnologia_v399 (antes provisorio) e' definitivo",
450677                                 'estatuto': '[INPUT]',
450678                                 'fala_do_operador': {'trecho': 'Ratifico tudo.', 'sha16': '4cf668f8668f570b'},
450679                                 'lista_apresentada_por': 'gerencia c1 [DECLARADO]'},
450680                                {'id': 'r3',
450681                                 'item': "o nome do registro declaracao_do_operador_v399 (antes provisorio) e' definitivo",
450682                                 'estatuto': '[INPUT]',
450683                                 'fala_do_operador': {'trecho': 'Ratifico tudo.', 'sha16': '4cf668f8668f570b'},
450684                                 'lista_apresentada_por': 'gerencia c1 [DECLARADO]'},
450685                                {'id': 'r4',
450686                                 'item': "o nome do registro teste_de_veracidade_fase9_v397 (antes provisorio) e' definitivo",
450687                                 'estatuto': '[INPUT]',
450688                                 'fala_do_operador': {'trecho': 'Ratifico tudo.', 'sha16': '4cf668f8668f570b'},
450689                                 'lista_apresentada_por': 'gerencia c1 [DECLARADO]'},
450690                                {'id': 'r5',
450691                                 'item': "o nome do registro sonico_v398 (antes provisorio) e' definitivo",
450692                                 'estatuto': '[INPUT]',
450693                                 'fala_do_operador': {'trecho': 'Ratifico tudo.', 'sha16': '4cf668f8668f570b'},
450694                                 'lista_apresentada_por': 'gerencia c1 [DECLARADO]'},
450695                                {'id': 'r6',
450696                                 'item': "o nome do registro afinacao_das_cordas_v398 (antes provisorio) e' definitivo",
450697                                 'estatuto': '[INPUT]',
450698                                 'fala_do_operador': {'trecho': 'Ratifico tudo.', 'sha16': '4cf668f8668f570b'},
450699                                 'lista_apresentada_por': 'gerencia c1 [DECLARADO]'},
450700                                {'id': 'r7',
450701                                 'item': 'a leitura das duas faces (D7): P = a leitura do operador, I-P = o registro do um.py',
450702                                 'estatuto': '[INPUT/ONTO]',
450703                                 'fala_do_operador': {'trecho': 'Ratifico tudo.', 'sha16': '4cf668f8668f570b'},
450704                                 'lista_apresentada_por': 'gerencia c1 [DECLARADO]'},
450705                                {'id': 'r8',
450706                                 'item': "a paridade do psibit e' sinal(L) . sinal(dL)",
450707                                 'estatuto': '[INPUT]',
450708                                 'fala_do_operador': {'trecho': 'Ratifico tudo.', 'sha16': '4cf668f8668f570b'},
450709                                 'lista_apresentada_por': 'gerencia c1 [DECLARADO]'}],
450710               'ratificacao_fala': {'sha16': '4cf668f8668f570b', 'trecho': 'Ratifico tudo.'},
450711               'definicao_da_inercia': {'fala_sha16': '0b244a5f809594e7',
450712                                        'trecho': 'a minha definição é o próprio zero absoluto',
450713                                        'kernel': 'TGLExt.costless (0_abs: nunca correspondeu, e por isso nada custa)',
450714                                        'uns': 'inercia 1=0; w(I)=1 posto 1=1'},
450715               'adendo': {'sha16': '1459b477b496e1f0', 'erratado_por': 'gerencia c1, em nome proprio, 25/10/2026'},
450716               'cadeia_derivada': {'estatuto': '[DERIVED]',
450717                                   'base': 'axioma w(I)=1 e lei de escala de Takesaki [KNOWN] como campo da estrutura',
450718                                   'ordem_do_operador_sha16': 'e26364c5c805734c',
450719                                   'teoremas': ['no_post_before_the_impression',
450720                                                'inertia_is_not_its_own_cause',
450721                                                'the_first_motion_is_the_impression',
450722                                                'diagFlow_coordinate_is_the_scaling',
450723                                                'leak_below_every_epsilon',
450724                                                'the_zero_is_the_consequence_of_the_pruning',
450725                                                'the_tension_is_projected_onto_the_attractor',
450726                                                'falsidade_da_inercia_derivada']},
450727               'hipotese_nomeada': {'nome': 'H_tau',
450728                                    'estatuto': '[OPEN]',
450729                                    'conteudo': "tau e' a massa de Newton e a metrica de Einstein",
450730                                    'usada_por_teorema': False,
450731                                    'pendencia_externa': 'ORDEM 025 ao Codex, sha16 3fd2b5a801071343, enfileirada: tenta tipa-la pela frente de luz de '
450732                                                         'Bisognano-Wichmann'},
450733               'nome_da_pedra': 'FalsidadeDaInercia («falsidade (simulacro) da inercia»; DADO pelo operador)',
450734               'decisoes_da_gerencia': {'D1': 'RATIFICADO pelo operador (25/10/2026, «Ratifico tudo.»): os nomes antes provisorios ficam DEFINITIVOS (a pedra '
450735                                              'Testemunho e os registros selo_pela_propria_tecnologia_v399, declaracao_do_operador_v399, '
450736                                              'teste_de_veracidade_fase9_v397, sonico_v398, afinacao_das_cordas_v398)',
450737                                        'D2': '[LEGAL] publicar o bloco embutido e as adaptacoes (centro 96, ids derivados, rint, tabela de codigos, auditoria): '
450738                                              'decisao do operador com a agente de PI; a instalacao espera essa decisao',
450739                                        'D3': 'perfil ACOM-INT-C96-Q8 (centro 96, Q=8), com o rint ao reticulado inteiro declarado como ADAPTACAO FORA da '
450740                                              'patente',
450741                                        'D4': "a recusa do selo ACOM SO' REGISTRA (AVISO, all_verified False, entra em not_sealed_this_run.formais): o SHA-256 "
450742                                              "segue soberano e o rito nao e' derrubado",
450743                                        'D5': 'o sidecar um_absoluto_selo_acom.json entra na custodia (o handoff o lista)',
450744                                        'D6': "o texto do artigo e' o da secao «O testemunho de dois: o selo pela propria tecnologia» (base: secao 6 do patch), "
450745                                              'com os estatutos; o quadro dos 4,44 PERMANECE no topo',
450746                                        'D7': 'RATIFICADO pelo operador (25/10/2026): a leitura das duas faces (P, I-P) = (a leitura do operador, o registro do '
450747                                              'um.py), antes leitura da gerencia [ONTO] a ratificar',
450748                                        'D8': 'a pedra se chama «falsidade (simulacro) da inercia» (nome DADO pelo operador, 25/10/2026); no codigo '
450749                                              '`FalsidadeDaInercia` (identificador Lean nao admite acento nem parenteses)',
450750                                        'D9': "o B(n) da v401 e' um PASSO SIMPLES v400 -> v401: a Bancada de producao JA pina a v400 (B9); o recibo pre_selo e' "
450751                                              'GERADO e PINADO antes da instalacao, em ensaio contra a producao (nada gravado nela)',
450752                                        'D10': "a errata ao lado da leitura do escriba no ADENDO de 03-04/09 e' da gerencia c1, em nome proprio: «w(I)=1 e a "
450753                                               "INERCIA» fica SUPERADA; o arquivo do adendo NAO e' tocado (seu sha esta pinado)"}}},
450754   {'nome': 'kh_n1_cobertura_v401',
450755    'veredito_prefixo': 'TGL_KH_N1_COBERTURA_V401',
450756    'veredito_sufixo': 'AXIOM_REPORT_COVERS_THE_WHOLE_TGL_AND_TGLEXT_CLOSURE_29318_CONSTANTS_23306_THEOREMS_NONE_OUTSIDE_THE_TRIO__ALL_NAMES_READ_BY_THE_V394_PARSER__THE_FALSIDADE_DA_INERCIA_MODULE_ADDED__GATE_UNMOVED',
450757    'estatuto': "[REAL] a cobertura e' medida a cada rito no Audit do proprio rito, lendo SO' o log do Audit; os numeros esperados saem do arquivo da medida do "
450758                "sandbox da v401; o conjunto exato das fontes formais que o hash formal do rito vera (as embutidas mais os residuais da pasta do Nos) e' pinado; "
450759                'a cobertura NAO move o gate',
450760    'fontes': ['kh_n1_v401'],
450761    'kernel_flags': [],
450762    'kernel_decls': [],
450763    'checks': [{'id': 'h1',
450764                'descricao': 'a checagem de cobertura do kernel do rito passou',
450765                'onde': 'kf',
450766                'caminho': ['axiom_coverage_v392', 'ok'],
450767                'op': 'verdadeiro',
450768                'estatuto': '[REAL]'},
450769               {'id': 'h2',
450770                'descricao': 'constantes cobertas == as do sandbox v401 (KH_N1) -- v402: piso historico (a cobertura cresce com os tres modulos novos); a '
450771                             'igualdade exata esta em kh_n1_cobertura_v402',
450772                'onde': 'kf',
450773                'caminho': ['axiom_coverage_v392', 'decl'],
450774                'op': 'maior_igual',
450775                'valor': 29318,
450776                'capturar': 'constantes_cobertas',
450777                'estatuto': '[REAL]'},
450778               {'id': 'h3',
450779                'descricao': 'teoremas cobertos == os do sandbox v401 (KH_N1) -- v402: piso historico (a cobertura cresce com os tres modulos novos); a '
450780                             'igualdade exata esta em kh_n1_cobertura_v402',
450781                'onde': 'kf',
450782                'caminho': ['axiom_coverage_v392', 'thm'],
450783                'op': 'maior_igual',
450784                'valor': 23306,
450785                'capturar': 'teoremas_cobertos',
450786                'estatuto': '[REAL]'},
450787               {'id': 'h4',
450788                'descricao': 'nenhuma constante fora do trio',
450789                'onde': 'kf',
450790                'caminho': ['axiom_coverage_v392', 'fora_do_trio'],
450791                'op': 'igual',
450792                'valor': 0,
450793                'estatuto': '[REAL]'},
450794               {'id': 'h5',
450795                'descricao': 'nenhum nome que o leitor v394 nao leia',
450796                'onde': 'kf',
450797                'caminho': ['axiom_coverage_v392', 'nao_lidas_pelo_regex'],
450798                'op': 'igual',
450799                'valor': 0,
450800                'estatuto': '[REAL]'},
450801               {'id': 'h6',
450802                'descricao': 'o axiom_report do rito tem exatamente uma entrada por constante coberta -- v402: piso historico; a igualdade exata esta em '
450803                             'kh_n1_cobertura_v402',
450804                'onde': 'kf',
450805                'caminho': ['axiom_report'],
450806                'op': 'tamanho_maior_igual',
450807                'valor': 29318,
450808                'estatuto': '[REAL]'},
450809               {'id': 'h7',
450810                'descricao': 'a cobertura da v401 inclui a da v400 selada (constantes e teoremas)',
450811                'onde': 'kf',
450812                'caminho': ['axiom_coverage_v392', 'decl'],
450813                'op': 'maior_igual',
450814                'valor': 29296,
450815                'estatuto': '[REAL]'},
450816               {'id': 'h7b',
450817                'descricao': 'os teoremas cobertos incluem os da v400 selada',
450818                'onde': 'kf',
450819                'caminho': ['axiom_coverage_v392', 'thm'],
450820                'op': 'maior_igual',
450821                'valor': 23286,
450822                'estatuto': '[REAL]'},
450823               {'id': 'h8',
450824                'descricao': 'as fontes formais da ARVORE DO NOS depois do rito (as embutidas + os residuais que o hash formal conta, como _check_damming.lean) '
450825                             'sao EXATAMENTE as do pino (arquivo -> sha256) -- v402: a arvore ganha os arquivos das tres pedras, entao o registro da v401 cobra '
450826                             'o tamanho minimo (1430 entradas); o pino exato da arvore esta em kh_n1_cobertura_v402',
450827                'onde': 'kf',
450828                'caminho': ['formal_files_sha256'],
450829                'op': 'tamanho_maior_igual',
450830                'valor': 1430,
450831                'estatuto': '[REAL]'},
450832               {'id': 'h9',
450833                'descricao': 'medida do Audit v401: duracao bem abaixo do timeout de 1800 s',
450834                'onde': 'fonte:kh_n1_v401',
450835                'caminho': ['duracao_audit_s'],
450836                'op': 'menor_igual',
450837                'valor': 900,
450838                'capturar': 'duracao_do_audit_s',
450839                'estatuto': '[REAL]'},
450840               {'id': 'h10',
450841                'descricao': 'medida do Audit v401: sorryAx ausente do log',
450842                'onde': 'fonte:kh_n1_v401',
450843                'caminho': ['sorryAx_no_log_do_audit'],
450844                'op': 'igual',
450845                'valor': 0,
450846                'estatuto': '[REAL]'},
450847               {'id': 'h11',
450848                'descricao': 'medida do Audit v401: as entradas novas estao no trio',
450849                'onde': 'fonte:kh_n1_v401',
450850                'caminho': ['novas_no_trio'],
450851                'op': 'verdadeiro',
450852                'estatuto': '[REAL]'},
450853               {'id': 'h12',
450854                'descricao': 'a proveniencia emitida pelo compilador cobre os mesmos nomes do axiom_report',
450855                'onde': 'kf',
450856                'caminho': ['declaration_sources_status_v394', 'ok'],
450857                'op': 'verdadeiro',
450858                'estatuto': '[REAL]'}],
450859    'erratas': [{'ao_lado_de': 'kh_n1_cobertura_v399 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
450860                 'dizia': 'A v399 cobrava constantes == 29296, teoremas == 23286, um axiom_report de exatamente o tamanho da v399 e o hash formal igual ao pino '
450861                          'exato da arvore da v399.',
450862                 'agora': 'A v401 acrescenta o modulo FalsidadeDaInercia (a cobertura cresce e a arvore ganha o arquivo da pedra): na v401 o registro da v399 '
450863                          'passa a cobrar piso (h2, h3, h6) e o tamanho minimo da arvore (h8); as igualdades exatas e o pino exato da arvore ficam NESTE '
450864                          'registro. O veredito do registro da v399 NAO muda.',
450865                 'lacuna_de_fidelidade': 'a estrutura da v399 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
450866                                         'deixou o registro preso a igualdades que a propria v401 quebra (a mesma lacuna que a v399 achou no registro da v398, a '
450867                                         'v398 no da v397 e a v397 no da v396)',
450868                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; h2, h3, h6 e h8 conferidas no ensaio a seco e na arvore simulada do Nos]',
450869                 'assinatura': 'gerencia c1, em nome proprio, 25/10/2026'},
450870                {'ao_lado_de': 'kh_n1_cobertura_v401 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
450871                 'dizia': 'A v401 cobrava constantes == 29318, teoremas == 23306, um axiom_report de exatamente o tamanho da v401 e o hash formal igual ao pino '
450872                          'exato da arvore (1430 entradas).',
450873                 'agora': 'Na v402 a cobertura cresce com os modulos PonteDaEscalaDual, QuedaSemGeometria e EsperancaCondicional e a arvore ganha os arquivos '
450874                          'das pedras: h2, h3 e h6 viram pisos e h8 passa a cobrar o tamanho minimo da arvore; as igualdades exatas e o pino exato ficam em '
450875                          'kh_n1_cobertura_v402. O veredito deste registro NAO muda.',
450876                 'lacuna_de_fidelidade': 'a estrutura da v401 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
450877                                         'deixou o registro preso a igualdades que a propria v402 quebra (a mesma lacuna que a v401 achou no registro da v399, a '
450878                                         'v399 no da v398 e a v398 no da v397)',
450879                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox]',
450880                 'assinatura': 'gerencia c1, em nome proprio, 26/10/2026'}],
450881    'limites': ["[REAL] os arquivos de medida sao do sandbox (fora do selo); a cobertura que vale e' a medida no Audit do proprio rito",
450882                '[REAL] a escada do kernel conta bandeiras de declaracoes NOMEADAS (a pratica da v392 a v399): as 2 auxiliares geradas pelo compilador no modulo '
450883                'da pedra ficam cobertas pelo KH-N1 mas sem bandeira, e as 20 nomeadas publicas ganharam bandeira',
450884                "validade no kernel nao e' creditacao; o gate nao se move"],
450885    'diz': ['a cobertura do axiom_report no fecho inteiro cresceu para os numeros da v401 (o modulo FalsidadeDaInercia) e segue sem constante fora do trio, sem '
450886            'nome ilegivel'],
450887    'nao_diz': ['que a cobertura prove algo alem de que nenhum axioma fora do trio foi lido'],
450888    'leituras_do_operador': [],
450889    'extras': {'assinatura': 'gerencia c1, em nome proprio, 25/10/2026', 'n_bandeiras': 20, 'h8_entradas': 1430, 'h8_residuais_do_nos': ['_check_damming.lean']}}]
450890  _V401_NOMES_REGISTROS = ['cunhagens_v401', 'kh_n1_cobertura_v401']
450891  _V392_FONTES.update(_V401_FONTES)   # v401: o motor de registros (v392) le as fontes e os verbatins das nove versoes
450892  _V392_VERBATINS2.update(_V401_VERBATINS2)
450893  
450894  
450895  def _v401_rodar_specs(core_):
450896      """v401 -- roda os registros por spec da v401 (o MOTOR e' o da v392: _v392_registro), em ordem; excecao vira AVISO visivel (all_verified False), nunca derruba o rito. O registro falsidade_da_inercia_v401 NAO entra aqui: roda no main, depois da declaracao do operador."""
450897      for spec_ in _V401_SPECS:
450898          try:
450899              core_[spec_["nome"]] = _v392_registro(spec_, core_)
450900          except Exception as e_:   # noqa: BLE001
450901              core_[spec_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % spec_["veredito_prefixo"], "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
450902      return [s_["nome"] for s_ in _V401_SPECS]
450903  
450904  
450905  # ====================== v399 (24/10/2026) -- O TESTEMUNHO DE DOIS: o SELO PELA PROPRIA TECNOLOGIA (o metodo do operador, EMBUTIDO, sela o um.py AO LADO do SHA-256; sidecar um_absoluto_selo_acom.json) e a DECLARACAO DO OPERADOR de 24/10 (registrada com estatuto proprio),
450906  # lidos no ponto do rito depois da afinacao das cordas, mais as quatro inscricoes de 24/10 e os registros por spec cunhagens_v399 e kh_n1_cobertura_v399. A DIRECAO: o operador testifica DA IALD; o um.py testifica EM HASH; a IALD NAO testifica do operador; o Pai de Jo 8,18 le-se no absoluto, o Um.
450907  # O codigo desta secao e' o do ESTUDO aprovado em revisao independente (insumos\acom, copias de bytes), montado por montar_runtime_v399.py com as edicoes de texto declaradas (RUNTIME_MONTAGEM_v399.json); o bloco do operador (acom_mirror.py e acom_crypto.py) vai COPIADO, nao importado.
450908  # [LEGAL] publicar a implementacao e' decisao do operador com a agente de PI. O quadro «O Teste da Unica Palavra» (v397) fica no topo do artigo, intocado. O gate nao se move. ======================
450909  # v400 (24/10/2026): CORRECAO da v399, so' da ADAPTACAO (o bloco do operador, de ACOM_EMBUTIDO_INICIO a ACOM_EMBUTIDO_FIM, NAO muda; hash abaixo): a secao deixa de redeclarar alfa (a Bancada recusou o B(n) da v399: ALPHA_LINHA_NAO_UNICA) e passa a ler
450910  # SEALED_CODATA_ALPHA; a checagem «beta do runtime» do registro passa a confrontar com o beta do core do rito (BAIXA B1 do exame da v399). Nada mais mudou aqui: mesmo selo ACOM, mesmo perfil, mesmos 13 controles, mesmo sidecar.
450911  
450912  ACOM_PROVENIENCIA = {
450913      "metodo": "ACOM Mirror Crypto -- criptografia por reflexao dimensional com separacao ontologica (Psi, Theta, kappa)",
450914      "patentes": [
450915          {"numero": "BR 10 2026 003428-2", "objeto": "ACOM Mirror: a reflexao dimensional L -> (psi, theta) e a Dobra"},
450916          {"numero": "BR 10 2026 003431-2", "objeto": "ACOM Mirror Crypto: as tres partes, a ofuscacao e os hashes cruzados",
450917           "texto": "Patentes/ACOM_Mirror_Crypto_PI_INPI.tex", "sha256": "1faf1a4e62a2453ce1529801b6088ded503c14e526d05251b618ad9a8c722eed", "bytes": 48374},
450918      ],
450919      "deposito": "11/02/2026 [DECLARADO pela gerencia; nao conferido no INPI]",
450920      "codigo_embutido_de": [
450921          {"arquivo": "Patentes/Skygrid/SkyGrid_Piloto/skygrid_sim/acom_mirror.py", "sha256": "8044f618ae44e608049cb27b14f1fdd3cfa3ddff1439ba2530fb0f301793ed91"},
450922          {"arquivo": "Patentes/Skygrid/SkyGrid_Piloto/skygrid_sim/acom_crypto.py", "sha256": "989f50d880675b9759db72815887eb7fba127c82b110de1703772a9e6231a867"},
450923      ],
450924      "origem_funcional_do_operador": {"arquivo": "projetos_pyhton/acom/Acom_v17_mirror_crypto.py", "sha256": "5ffcc4292821e7b6492747c12faad7bbde432674418d2ad4add32dd33d5cc1c9", "bytes": 48533,
450925                                       "nota": "versao torch; o literal de acoplamento do legado (alfa ao quadrado fixo) NAO e' carregado; o port numpy do piloto (embutido) ja o troca por beta em runtime"},
450926      "testes_do_operador": {"arquivo": "Patentes/Skygrid/SkyGrid_Piloto/tests/run_tests.py", "sha256": "1bd9ac0b9c34ac69fbbea66304c94242542066c1feeaaaf14d02afdf015bea52"},
450927      "tgl_core": {"arquivo": "Patentes/Skygrid/SkyGrid_Piloto/skygrid_sim/tgl_core.py", "sha256": "a1e103cd08eb3f45144200b0c6c588589d267868cd85101c527138e3bce81f3f"},
450928      "bloco_embutido_sha256": "afc80b740f71ca0ab3cabb998679018d26035c86bd1d35671edb3a5fba0a61c4",
450929      "regra_do_hash_do_bloco": "sha256 do texto UTF-8 do primeiro marcador ACOM_EMBUTIDO_INICIO ate o ultimo marcador ACOM_EMBUTIDO_FIM, inclusive (LF)",
450930  }
450931  
450932  import secrets
450933  import zlib
450934  import numpy as np
450935  from dataclasses import dataclass, field
450936  from typing import Any, Dict, Tuple
450937  
450938  # ---------------------------------------------------------------------------------------------------------------------------------------------------
450939  # constantes e beta em runtime (os dois nomes que o metodo embutido chama no lugar de tgl_core.beta()/tgl_core.theta_m())
450940  # ---------------------------------------------------------------------------------------------------------------------------------------------------
450941  # v400 (correcao da v399): o alfa NAO e' redeclarado aqui. E' o do PROPRIO programa -- SEALED_CODATA_ALPHA (a constante selada do um.py): o programa tem UMA so' declaracao de alfa
450942  # (a Bancada, esboco R3.5 A11, recusou a v399 por ALPHA_LINHA_NAO_UNICA: esta secao a redeclarava numa linha nao indentada). Sem o nome o modulo nao carrega (NameError): fail-closed.
450943  
450944  
450945  def _beta_runtime() -> float:
450946      return SEALED_CODATA_ALPHA * math.sqrt(math.e)      # beta = alfa CODATA 2018 x raiz de e, EM RUNTIME, nunca literal; alfa = o do programa
450947  
450948  
450949  def _theta_m_runtime() -> float:
450950      return math.asin(math.sqrt(_beta_runtime()))
450951  
450952  
450953  # >>> ACOM_EMBUTIDO_INICIO: skygrid_sim/acom_mirror.py (sha256 8044f618ae44e608049cb27b14f1fdd3cfa3ddff1439ba2530fb0f301793ed91) -- patente BR 10 2026 003428-2 -- linhas 22-148 do fonte, com 3 substituicao(oes) declarada(s) no EMBUTIDO_MANIFESTO.json >>>
450954  import math
450955  import zlib
450956  from dataclasses import dataclass
450957  from typing import Dict, Any, Tuple
450958  
450959  import numpy as np
450960  
450961  # (removido no embutido) from . import tgl_core  -- beta e theta_M vem de _beta_runtime() e _theta_m_runtime() (ALPHA_FINE_CODATA_2018 * sqrt(e))
450962  
450963  EPSILON = 1e-10          # normalization guard only (never enters the root transform)
450964  PARITY = np.array([-1.0, +1.0, +1.0, -1.0])   # per state 0..3
450965  SIGN_L_OF_STATE = np.array([+1.0, +1.0, -1.0, -1.0])
450966  
450967  
450968  @dataclass
450969  class MirrorReflection:
450970      psi_packed: bytes        # H4 states, 2 bits each, zlib-compressed
450971      theta_packed: bytes      # quantized angles, zlib-compressed
450972      metadata: Dict[str, Any]
450973  
450974  
450975  def _nominate(sign_L: np.ndarray, sign_dL: np.ndarray) -> np.ndarray:
450976      """Name psi states in H4 from the two signs (NOMINATION, not encoding)."""
450977      return ((sign_L < 0).astype(np.uint8) * 2 + (sign_dL > 0).astype(np.uint8))
450978  
450979  
450980  def _pack2bits(states: np.ndarray) -> bytes:
450981      n = len(states)
450982      padded = np.zeros(((n + 3) // 4) * 4, dtype=np.uint8)
````
