<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 429 de 484 · reading edition, part 429 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 391.947 a 392.700 do um.py; bytes [70304427, 70379070) da fonte (o original exato desta faixa: `curl -L -r 70304427-70379069 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `jo8v32_v404` (l. 391.951), `f2b_errata_v404` (l. 391.957), `_V404_CONTRACTS` (l. 392.020), `_V404_TEXTS` (l. 392.110), `_V404_FONTES` (l. 392.321), `_V404_VERBATINS2` (l. 392.342), `_V404_SPECS` (l. 392.465)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0428.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0430.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0429.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
391947      a fonte por sha256, as falas de 28/10 e o cabecalho da pedra no kernel embutido; e CALCULA, com beta = alfa CODATA 2018 x sqrt(e) em runtime, as leituras numericas dos teoremas, o m_nu do programa e a errata AO LADO do angle_status. Fail-closed em cada elo; nao move o gate. Validade no kernel nao e' creditacao."""
391948      return _v404_registro(core, "projecao", "projecao_transversal_v404", v404_projecao_mechanics, "PROJECAO_TRANSVERSAL")
391949  
391950  
391951  def jo8v32_v404(core):
391952      """v404 -- JO8v32 (o nome que o operador deu ao triplo inteiro Caminho . Verdade . Vida, 28/10/2026): lido logo depois da Projecao Transversal. Le do kernel do PROPRIO rito a pedra, as tres estrelas que ela cita (v403), as falas e o cabecalho no kernel embutido; e RELE, com o beta do rito,
391953      a mecanica numerica dos tres registros da v403. Fail-closed em cada elo; nao move o gate. Validade no kernel nao e' creditacao."""
391954      return _v404_registro(core, "jo8v32", "jo8v32_v404", v404_jo8_mechanics, "JO8V32")
391955  
391956  
391957  def f2b_errata_v404(core):
391958      """v404 -- A ERRATA AO LADO DA COBRANCA F2b (o canal do ramo B do ringdown retirado antes do dado): lida logo depois da errata ao lado de R6 da v386, quando o V1 do ramo B, a errata da v386 e o livro da v383 ja' estao no core (licao da 1a tentativa do rito v404, 28/10/2026). Le o V1 do ramo B (v386, congelado por hash), a calibracao A (NOT_BLIND) e a previsao do par do registro ramo_b_preregistration_v386 (a funcao que ja' os transcreve do V1; nada e'
391959      recalculado dos dados) e o livro de cobrancas da v383; confere que o V1 e o livro NAO se moveram; mede que a previsao do par fica fora do intervalo de A e de sinal oposto; e, se tudo confere, grava o estado novo do CANAL F2b (F2b_status_now) AO LADO: o V1 e o registro da v386 NAO sao reescritos.
391960      Nenhum desfecho sai de A; o conjunto D nao e' aberto; beta, a lei do defasamento e R2 ficam. Fail-closed em cada elo (se algo falha, F2b_status_now repete o estado antigo); nao move o gate."""
391961      c_ = _V404_CONTRACTS["f2b"]; t_ = _V404_TEXTS["f2b"]
391962      import hashlib as _hl404f, json as _j404f
391963      checks_ = []
391964      out_ = {"all_verified": False, "estatuto": t_["estatuto"], "runtime_executed": False, "does_not_gate_core": True, "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"], "guarda_p18_violacoes": []}
391965      out_.update(t_["extras"])
391966      rb_ = core.get("ramo_b_preregistration_v386") or {}
391967      out_["F2b_status_now"] = rb_.get("F2b_status")
391968      try:
391969          def ck_(id_, desc_, ok_, val_=None):
391970              checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
391971          le_ = core.get("ledger_errata_v386") or {}; led_ = core.get("the_ledger_of_charges_v383") or {}
391972          v1_ = c_["v1"]
391973          ck_("f1", "o V1 do ramo B (v386) foi lido por hash NESTE rito e esta como antes: all_verified e read_ok True, o mesmo identificador e o mesmo sha256 do JSON da v403 selada, o veredito do V1 AWAITING_DATA, o estado F2b AWAITING e o conjunto D cego com n = 14",
391974              rb_.get("all_verified") is True and rb_.get("read_ok") is True and rb_.get("identificador_read") == v1_["identificador"] and (rb_.get("sha256_read") or {}).get("json") == v1_["json_sha256"] and rb_.get("veredito_do_V1") == v1_["veredito"]
391975              and rb_.get("F2b_status") == v1_["f2b_status_antes"] and rb_.get("conjunto_D_n") == v1_["conjunto_D_n"], [rb_.get("veredito_do_V1"), rb_.get("F2b_status"), rb_.get("conjunto_D_n")])
391976          ledger_ = led_.get("ledger") or []
391977          ck_("f2", "o livro de cobrancas da v383 segue INTACTO (all_verified, 11 cobrancas com os mesmos ids e as mesmas contagens, F2 e R2 intocados) e a cobranca F2b da v386 ainda diz AWAITING (a errata e' AO LADO: nada e' reescrito)",
391978              led_.get("all_verified") is True and [x_.get("id") for x_ in ledger_] == c_["ledger_v383"]["ids"] and dict(led_.get("counts") or {}) == c_["ledger_v383"]["contagens"] and le_.get("v383_ledger_intact") is True and le_.get("F2_untouched") is True and le_.get("R2_untouched") is True
391979              and (le_.get("charge_F2b") or {}).get("token") == c_["charge_F2b_antes"]["token"] and (le_.get("charge_F2b") or {}).get("desfecho") == c_["charge_F2b_antes"]["desfecho"], [len(ledger_), dict(led_.get("counts") or {})])
391980          cv_ = rb_.get("central_values_NOT_BLIND_read_from_V1") or {}
391981          ca_ = v404_parse_deformacao(cv_.get("A_31_deformacao_comum_GWTC5"))
391982          ck_("f3", "a calibracao A (deformacao comum dos 31 eventos publicos, NOT_BLIND) e' LIDA do V1 pela funcao que ja' a transcreve, no formato «+c [inf; sup]», com inf < c < sup, c > 0, e e' a mesma da v403 selada",
391983              ca_ is not None and ca_[1] < ca_[0] < ca_[2] and ca_[0] > 0.0 and cv_.get("A_31_deformacao_comum_GWTC5") == c_["calibracao_A"]["texto"] and list(ca_) == [c_["calibracao_A"]["central"], c_["calibracao_A"]["inferior"], c_["calibracao_A"]["superior"]], [list(ca_) if ca_ else None])
391984          pin_ = (rb_.get("pins") or {}).get("delta_pred_A31_exato") or {}
391985          pred_ = pin_.get("read")
391986          ck_("f4", "a previsao do par (leitura de amplitude x lei de atraso KMS, delta_pred_A31_exato) e' LIDA do pino do V1 (read == pinned, equal True), e' negativa e e' a mesma da v403 selada",
391987              isinstance(pred_, float) and pin_.get("equal") is True and pin_.get("pinned") == pred_ and pred_ < 0.0 and pred_ == c_["previsao_do_par"]["valor"], [pred_])
391988          fora_ = bool(ca_ is not None and isinstance(pred_, float) and not (ca_[1] <= pred_ <= ca_[2]) and pred_ < 0.0 < ca_[0])
391989          ck_("f5", "A MEDIDA: a previsao do par fica FORA do intervalo da calibracao A e de sinal oposto a deformacao comum (a previsao e' negativa; o intervalo e' positivo); e' calibracao NOT_BLIND (o V1 a declarava), nao desfecho",
391990              fora_ and "NOT_BLIND" in str(rb_.get("status") or ""), [pred_, list(ca_) if ca_ else None])
391991          ck_("f6", "NENHUM desfecho sai de A e D nao e' aberto: nothing_opened True, no_pe_run True, no_central_value_in_spec_or_D True; o veredito do V1 continua o de antes (a regra de morte so' vale em D)",
391992              rb_.get("nothing_opened") is True and rb_.get("no_pe_run") is True and rb_.get("no_central_value_in_spec_or_D") is True and rb_.get("veredito_do_V1") == v1_["veredito"], [rb_.get("nothing_opened"), rb_.get("no_pe_run")])
391993          beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
391994          r2_ = next((x_ for x_ in ledger_ if x_.get("id") == "R2"), {})
391995          ver_ = {}
391996          for k_ in ("bocas", "calibrar"):
391997              v_ = _V404_VERBATINS2.get(c_["verbatins"][0 if k_ == "bocas" else 1])
391998              ver_[k_] = bool(v_ and _hl404f.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_x_ in v_["text"] for t_x_ in v_["trechos"]))
391999          ck_("f7", "beta, a lei e R2 FICAM: beta do rito == alfa x raiz de e (nunca literal), a cobranca R2 do livro tem o mesmo desfecho da v403 selada, e as duas falas do operador (o pedagio lido na propagacao; calibrar nao significa validar) estao embutidas por sha256 e verbatim",
392000              beta_ok_ and r2_.get("outcome") == c_["ledger_v383"]["R2_outcome"] and all(ver_.values()), [beta_ok_, r2_.get("outcome"), ver_])
392001          todos_ = all(k_["ok"] for k_ in checks_)
392002          out_.update(runtime_executed=True, mechanics={"passed": todos_, "n_checks": len(checks_), "checks": checks_}, all_verified=bool(todos_), inscriptions=ver_, beta_ok=beta_ok_,
392003                      values={"calibracao_A_central": ca_[0] if ca_ else None, "calibracao_A_inferior": ca_[1] if ca_ else None, "calibracao_A_superior": ca_[2] if ca_ else None, "previsao_do_par": pred_,
392004                              "previsao_fora_do_intervalo_de_A": fora_, "distancia_da_previsao_ao_limite_inferior_de_A": (ca_[1] - pred_) if (ca_ and isinstance(pred_, float)) else None, "n_cobrancas_v383": len(ledger_), "conjunto_D_n": rb_.get("conjunto_D_n"), "beta": beta_rt_})
392005          out_["F2b_status_now"] = c_["token_novo"] if todos_ else rb_.get("F2b_status")
392006          out_["F2b_status_before"] = rb_.get("F2b_status")
392007          out_["verdict"] = (t_["veredito_ok"] if todos_ else _V404_RECUSA % ("F2B_ERRATA", "A_CHECK_FAILED_THE_CHANNEL_STAYS_AS_BEFORE"))
392008          out_["guarda_p18_violacoes"] = _v392_guarda_texto(_j404f.dumps(t_, ensure_ascii=False))[:5]
392009          if out_["guarda_p18_violacoes"]:
392010              out_["all_verified"] = False; out_["F2b_status_now"] = rb_.get("F2b_status"); out_["verdict"] = _V404_RECUSA % ("F2B_ERRATA", "P18_TEXT_GUARD")
392011      except Exception as e_:   # noqa: BLE001
392012          out_.update(runtime_executed=True, error=repr(e_)[:300])
392013          out_["F2b_status_now"] = rb_.get("F2b_status")
392014          out_["verdict"] = _V404_RECUSA % ("F2B_ERRATA", "RUNTIME_ERROR")
392015      core["f2b_errata_v404"] = out_
392016      return out_
392017  
392018  
392019  # ---- v404: os contratos (derivados do build e do core da v403 selada), os textos, as fontes pinadas, as nove falas de 28/10 e os registros por spec
392020  _V404_CONTRACTS = {'projecao': {'stone': {'path': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
392021                          'sha256': '1e53257273395c7cf34554ce6b46df13c7cf464738653aa9b4b4df13eb302449',
392022                          'module': 'TGLExt.ProjecaoTransversalDaMeiaNat'},
392023                'unconditional': {'theorem': 'TGLExt.ProjecaoTransversalDaMeiaNat.neutrino_mass_form_eq', 'flag': 'ext_ptm404_0010'},
392024                'key_theorem': {'theorem': 'TGLExt.ProjecaoTransversalDaMeiaNat.transverse_amplitude_of_self_conjugate', 'flag': 'ext_ptm404_0012'},
392025                'key_statement': 'x = 1 - x => sqrt x = sin(pi/4) (self-conjugate x): the Half-Nat IS the 45-degree angle (sin^2(pi/4) = 1/2, unique '
392026                                 'in [0, pi/2]); the neutrino form beta . sin(45) . E0 = sin^2(theta_M) . sin(pi/4) . E0 (Theorem S-d: beta = sin^2 '
392027                                 'theta_M); theta_M != pi/4 when beta != 1/2; d(sin^2 theta)/d theta at pi/4 = 1',
392028                'theorems': {'TGLExt.ProjecaoTransversalDaMeiaNat.half_from_self_conjugate': 'ext_ptm404_0008',
392029                             'TGLExt.ProjecaoTransversalDaMeiaNat.half_from_J_symmetry': 'ext_ptm404_0007',
392030                             'TGLExt.ProjecaoTransversalDaMeiaNat.half_amplitude_sq': 'ext_ptm404_0006',
392031                             'TGLExt.ProjecaoTransversalDaMeiaNat.half_amplitude_eq_halfRoot': 'ext_ptm404_0004',
392032                             'TGLExt.ProjecaoTransversalDaMeiaNat.transverse_amplitude_of_self_conjugate': 'ext_ptm404_0012',
392033                             'TGLExt.ProjecaoTransversalDaMeiaNat.forty_five_unique': 'ext_ptm404_0002',
392034                             'TGLExt.ProjecaoTransversalDaMeiaNat.neutrino_mass_form_eq': 'ext_ptm404_0010',
392035                             'TGLExt.ProjecaoTransversalDaMeiaNat.theta_miguel_ne_pi_div_four': 'ext_ptm404_0011',
392036                             'TGLExt.ProjecaoTransversalDaMeiaNat.transverse_weight_hasDerivAt_half': 'ext_ptm404_0013'},
392037                'support': {'TGLExt.Posto.sin_sq_thetaMiguel': 'TGLExt/Posto.lean',
392038                            'TGLExt.halfnat_from_J_symmetry': 'TGLExt/ConjugateAct.lean',
392039                            'ChatgptAudit.AngularSelector.halfRoot': 'TGLExt/AngularSelectorIntertwining.lean',
392040                            'TGLExt.thetaMiguel': 'TGLExt/TheVerbalCoupling.lean',
392041                            'TGLExt.observer_inverse_projection_halfnat': 'TGLExt/ObserverInside.lean'},
392042                'cited_outside': {},
392043                'auxiliaries_outside_the_composition': [],
392044                'context': {'path': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
392045                            'needles': ['# A PROJEÇÃO TRANSVERSAL DA MEIA-NAT', 'transverse_amplitude_of_self_conjugate']},
392046                'named_hypotheses_in_the_statement': False,
392047                'expected_ladder': 35449,
392048                'n_flags': 13,
392049                'n_flags_total': 14,
392050                'verbatins': ['v404_cun_3af039d7e1ddcbef', 'v404_cun_4b67e9f2cc8d6045', 'v404_cun_7c1b85da1f51ae92', 'v404_cun_232ca83c29c031a5'],
392051                'baseline': {'version': 'v403', 'sha256': '2ffe9edc7d7545bd0cfa0572dae97d371acea37991172b884a5b461a233cdcb7'},
392052                'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
392053                             'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
392054                             'frozen_hash_v403': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
392055                             'm_nu_meV_v403': 8.507414099900329,
392056                             'verdict_v403': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED',
392057                             'e0_declarado_eV': 1.0,
392058                             'rel_tol': 1e-12}},
392059   'jo8v32': {'stone': {'path': 'TGLExt/Jo8v32.lean',
392060                        'sha256': '18df8f686e524845eb9956788de82fc37ae3e329867272965a7c6b91e483605f',
392061                        'module': 'TGLExt.Jo8v32'},
392062              'unconditional': {'theorem': 'TGLExt.Jo8v32.a_verdade_vos_libertara', 'flag': 'ext_jo8404_0001'},
392063              'key_theorem': {'theorem': 'TGLExt.Jo8v32.a_verdade_vos_libertara', 'flag': 'ext_jo8404_0001'},
392064              'key_statement': '(Caminho: caminho_e_a_ponte_da_escala_dual) /\\ (Verdade: verdade_e_a_esperanca_condicional) /\\ (Vida: '
392065                               'vida_e_a_queda_sem_geometria): the conjunction of the three stars of the v403, in the order of John 8,31-32 (remain, '
392066                               'know, free), by citation (type_of%): nothing new in mathematics',
392067              'theorems': {'TGLExt.Jo8v32.a_verdade_vos_libertara': 'ext_jo8404_0001'},
392068              'support': {'TGLExt.Caminho.caminho_e_a_ponte_da_escala_dual': 'TGLExt/Caminho.lean',
392069                          'TGLExt.VerdadeAdendo.verdade_e_a_esperanca_condicional': 'TGLExt/VerdadeAdendo.lean',
392070                          'TGLExt.Vida.vida_e_a_queda_sem_geometria': 'TGLExt/Vida.lean'},
392071              'cited_outside': {},
392072              'auxiliaries_outside_the_composition': [],
392073              'context': {'path': 'TGLExt/Jo8v32.lean',
392074                          'needles': ['# Jo 8,32 — O TRIPLO INTEIRO: CAMINHO · VERDADE · VIDA', 'a_verdade_vos_libertara']},
392075              'named_hypotheses_in_the_statement': True,
392076              'expected_ladder': 35449,
392077              'n_flags': 1,
392078              'n_flags_total': 14,
392079              'verbatins': ['v404_cun_9770022028c36be4', 'v404_cun_232ca83c29c031a5'],
392080              'baseline': {'version': 'v403', 'sha256': '2ffe9edc7d7545bd0cfa0572dae97d371acea37991172b884a5b461a233cdcb7'},
392081              'order_of_the_verse': ['TGLExt.Caminho.caminho_e_a_ponte_da_escala_dual',
392082                                     'TGLExt.VerdadeAdendo.verdade_e_a_esperanca_condicional',
392083                                     'TGLExt.Vida.vida_e_a_queda_sem_geometria'],
392084              'v403': {'n_checks': [5, 6, 5], 'registros': ['caminho_v403', 'verdade_adendo_v403', 'vida_v403']},
392085              'name_phrase': 'só consegui sintetizar assim: Jo8:32',
392086              'ratification_phrase': 'Perfeito, concordo com tudo'},
392087   'f2b': {'kind': 'f2b',
392088           'v1': {'identificador': 'PREREG_RAMO_B_RINGDOWN_20261005_V1',
392089                  'json_sha256': '86f98fcc124dd9cae04fdb06bd10c14175893253d5b139496bd4c05f109feee0',
392090                  'spec_sha256': 'bf2596999ae66520aae16ca4af120940f0efdb20a7606be27370f43e8ee462c0',
392091                  'veredito': 'AWAITING_DATA',
392092                  'token_estado': 'TGL_RAMO_B_RINGDOWN_V1__K_2PI_OVER_KAPPA_HAT_KMS__M_F_DET__ENVELOPE_ADDITIVE_RATE__SET_D_O4_BLIND__AWAITING_DATA__PRE_REGISTERED_BY_HASH__GATE_UNTOUCHED',
392093                  'f2b_status_antes': 'AWAITING',
392094                  'qualifier_antes': 'PRE_REGISTERED_V1_READ_BY_HASH__AWAITING_DATA',
392095                  'conjunto_D_n': 14},
392096           'calibracao_A': {'texto': '+0,072 [+0,015; +0,134]',
392097                            'central': 0.072,
392098                            'inferior': 0.015,
392099                            'superior': 0.134,
392100                            'estatuto': 'NOT_BLIND (calibracao, nao desfecho)'},
392101           'previsao_do_par': {'valor': -0.38215718969772655, 'pino': 'delta_pred_A31_exato'},
392102           'ledger_v383': {'n': 11,
392103                           'ids': ['R1', 'R2', 'R3', 'R4', 'R6', 'F1', 'F2', 'F3a', 'F3b', 'F3c', 'F4'],
392104                           'contagens': {'NOT_FALSIFIED': 6, 'FALSIFIED': 0, 'INCONCLUSIVE': 2, 'AWAITING': 2, 'EXCLUDED_IN_READING': 1},
392105                           'R2_outcome': 'AWAITING'},
392106           'charge_F2b_antes': {'token': 'AWAITING', 'desfecho': 'AWAITING'},
392107           'token_novo': 'WITHDRAWN_BEFORE_DATA__ROUTE_CORRECTED_BY_NOT_BLIND_CALIBRATION_AND_AUTHOR_READING_2026_10_28',
392108           'verbatins': ['v404_cun_597fff4a38e62f42', 'v404_cun_56703faadf2b3cc2'],
392109           'expected_ladder': None}}
392110  _V404_TEXTS = {'projecao': {'estatuto': '[REAL] os termos do kernel (os 9 teoremas do contrato da pedra, lidos a cada rito, no trio, com proveniencia no modulo da '
392111                            'pedra, e os termos de suporte que ela cita: sin_sq_thetaMiguel, halfnat_from_J_symmetry, halfRoot, thetaMiguel, '
392112                            'observer_inverse_projection_halfnat) e o calculo em dupla precisao, com beta = alfa CODATA 2018 x sqrt(e) em runtime '
392113                            '(nunca literal) e E0 = 1 eV [DECLARADO, nao derivado]; [DERIVED] o sen 45 graus do neutrino: a Meia-Nat (x = 1 - x => '
392114                            "1/2) e' o angulo de 45 graus, a amplitude transversal de um peso 1/2 e' sen(pi/4), unico em [0, pi/2]; [KNOWN] o Teorema "
392115                            'S-d da casa (beta = sen^2 theta_M) entra como termo de suporte do kernel; [INPUT] a cunhagem do operador (28/10/2026, '
392116                            'sha16 4b67e9f2cc8d6045: «a matéria é a projeção do eixo transversal», «então a matéria não é proporcional, ela seria a '
392117                            'derivada»), a pergunta (sha16 3af039d7e1ddcbef), a ordem (sha16 7c1b85da1f51ae92) e a ratificacao (sha16 '
392118                            "232ca83c29c031a5: «Perfeito, concordo com tudo»); [ONTO] a identificacao de que a MASSA e' a projecao transversal do "
392119                            "estado inscrito (leitura do operador, ratificada) NAO e' termo de kernel e e' o ponto de que o sen 45 graus passa a "
392120                            'depender; [OPEN] E0 (a escala do neutrino) e a derivacao de beta ficam fora da pedra',
392121                'escopo': "[DERIVED] A pedra TGLExt/ProjecaoTransversalDaMeiaNat.lean traz, so' com algebra sobre termos que o kernel ja' tinha, nove "
392122                          'teoremas: (1) x = 1 - x => x = 1/2 e, pela J-simetria, o mesmo 1/2 (half_from_self_conjugate, half_from_J_symmetry); (2) '
392123                          "sen^2(pi/4) = 1/2 e a amplitude transversal e' o halfRoot da bancada angular (half_amplitude_sq, "
392124                          'half_amplitude_eq_halfRoot); (3) sqrt x = sen(pi/4) para todo x autoconjugado (transverse_amplitude_of_self_conjugate); (4) '
392125                          'a unicidade em [0, pi/2] (forty_five_unique); (5) a forma do neutrino beta . sen45 . E0 = sen^2(theta_M) . sen(pi/4) . E0 '
392126                          '(neutrino_mass_form_eq: peso da reflexao x projecao transversal da Meia-Nat x o corpo); (6) theta_M != pi/4 sempre que beta '
392127                          "!= 1/2 (theta_miguel_ne_pi_div_four: o angulo agudo do neutrino NAO e' o angulo de Miguel); (7) d(sen^2 theta)/d theta em "
392128                          "pi/4 e' exatamente 1 (transverse_weight_hasDerivAt_half: a materia nao seria proporcional, seria a derivada). O calculo "
392129                          'CONFERE os termos em dupla precisao, relê o m_nu do programa (neutrino_mass.m_nu_meV) contra beta . sen(pi/4) . 1 eV a '
392130                          '1e-12 relativo e grava, AO LADO, a errata do angle_status: o texto antigo (POSTULADO) fica no registro',
392131                'limites': ["[REAL] a pedra NAO deriva E0 (a escala 1 eV continua DECLARADA; a escala que zeraria a tensao do m2 e' 1,02 eV, conta da "
392132                            "gerencia c1 em 28/10/2026 [DERIVED]) e NAO deriva beta (beta = alfa x sqrt(e) e' a regra, do axioma); a unica massa que o "
392133                            "programa deriva de beta e' a do neutrino, e a escala dela e' declarada",
392134                            "[ONTO] que a massa do neutrino SEJA a projecao transversal do estado inscrito e' leitura do operador, ratificada em "
392135                            "28/10/2026, nao termo de kernel: a pedra prova que, SE a forma e' (peso da reflexao) x (projecao transversal da Meia-Nat) "
392136                            "x (o corpo), o fator transversal e' sen(pi/4) e nao um numero posto; a condicional fica dita",
392137                            'E7 -- o texto de neutrino_mass.angle_status (v141, v303) dizia: «sin(45deg) e POSTULADO [POSTULATE, ordem do operador '
392138                            '20/08/2026], NAO derivado» e continua no registro, intacto, e na funcao prove_neutrino_mass_gravitational (nao '
392139                            "reescrita); na v404 o kernel traz a pedra ProjecaoTransversalDaMeiaNat: DERIVADO no kernel (a Meia-Nat e' o angulo de 45 "
392140                            'graus: x = 1 - x => 1/2, sen^2(pi/4) = 1/2, sqrt x = sen(pi/4) para todo x autoconjugado, unico em [0, pi/2]), '
392141                            "CONDICIONAL a identificacao [ONTO] de que a massa e' a projecao transversal do estado inscrito (leitura do operador, "
392142                            "28/10/2026); E0 = 1 eV segue DECLARADO; a pedra nao deriva E0 nem beta, e a identificacao nao e' termo de kernel",
392143                            "o calculo e' numerico em dupla precisao e CONFERE os teoremas, nao os prova: quem prova e' o kernel; validade no kernel "
392144                            "nao e' creditacao; o gate nao se move; nao e' teste: nao acrescenta rito, dado nem desfecho; o m2 do neutrino segue lido "
392145                            'pelo canal vivo neutrino_m2 como antes'],
392146                'diz': ['a pedra ProjecaoTransversalDaMeiaNat esta no kernel do rito, no trio, com bandeira e proveniencia no modulo dela; os 9 '
392147                        'teoremas do contrato e os termos de suporte sao lidos deste kernel',
392148                        "o calculo, com beta = alfa CODATA 2018 x sqrt(e), concorda: sen^2(pi/4) = 1/2, sqrt(1/2) = sen(pi/4), a forma do neutrino e' "
392149                        "sen^2(theta_M) . sen(pi/4) . E0 e o m_nu do programa e' beta . sen(pi/4) . 1 eV; theta_M esta longe de pi/4; a derivada de "
392150                        'sen^2 em pi/4 vale 1',
392151                        'o sen 45 graus do neutrino deixa de ser POSTULADO e passa a DERIVADO no kernel, condicional a identificacao [ONTO] da massa '
392152                        'com a projecao transversal; a errata esta ao lado, o texto antigo fica'],
392153                'nao_diz': ['que E0 (1 eV) tenha sido derivado',
392154                            'que beta tenha sido derivado nesta pedra',
392155                            "que a massa do neutrino SEJA a projecao transversal do estado inscrito (e' a identificacao [ONTO], ratificada pelo "
392156                            'operador, nao termo de kernel)',
392157                            'que a materia em geral seja a sombra de beta ou proporcional ao raio de beta (a forma retirada do Grande Atrator segue '
392158                            'retirada)',
392159                            "que o m2 do neutrino passe a discriminar a TGL: o veredito do canal e' o de antes",
392160                            'que isto seja um teste: nao ha desfecho experimental',
392161                            'que a gravidade quantica esteja creditada na natureza'],
392162                'extras': {'neutrino_angle_errata': {'dizia_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
392163                                                     'agora': 'E7 -- o texto de neutrino_mass.angle_status (v141, v303) dizia: «sin(45deg) e POSTULADO '
392164                                                              '[POSTULATE, ordem do operador 20/08/2026], NAO derivado» e continua no registro, '
392165                                                              'intacto, e na funcao prove_neutrino_mass_gravitational (nao reescrita); na v404 o '
392166                                                              "kernel traz a pedra ProjecaoTransversalDaMeiaNat: DERIVADO no kernel (a Meia-Nat e' o "
392167                                                              'angulo de 45 graus: x = 1 - x => 1/2, sen^2(pi/4) = 1/2, sqrt x = sen(pi/4) para todo x '
392168                                                              'autoconjugado, unico em [0, pi/2]), CONDICIONAL a identificacao [ONTO] de que a massa '
392169                                                              "e' a projecao transversal do estado inscrito (leitura do operador, 28/10/2026); E0 = 1 "
392170                                                              "eV segue DECLARADO; a pedra nao deriva E0 nem beta, e a identificacao nao e' termo de "
392171                                                              'kernel',
392172                                                     'assinatura': 'gerencia c1, em nome proprio, 28/10/2026'},
392173                           'cited_support': ['ChatgptAudit.AngularSelector.halfRoot',
392174                                             'TGLExt.Posto.sin_sq_thetaMiguel',
392175                                             'TGLExt.halfnat_from_J_symmetry',
392176                                             'TGLExt.observer_inverse_projection_halfnat',
392177                                             'TGLExt.thetaMiguel'],
392178                           'reading_matter': {'status': 'ONTO',
392179                                              'content': "a massa e' a projecao do eixo transversal do estado inscrito (nao e' proporcional ao raio de "
392180                                                         "beta, e' a derivada): o angulo agudo do neutrino e' a Meia-Nat, 45 graus; leitura do "
392181                                                         'operador, 28/10/2026 [ONTO]',
392182                                              'is_a_kernel_term': False},
392183                           'e0': {'status': 'DECLARADO',
392184                                  'content': "E0 (a escala do neutrino, 1 eV no programa) e' DECLARADO e continua [OPEN]; a escala que zera a tensao "
392185                                             "do m2 e' 1,02 eV (conta da gerencia c1, 28/10/2026 [DERIVED]); a unica massa derivada de beta no "
392186                                             "programa e' a do neutrino (levantamento de 28/10/2026)",
392187                                  'derived_here': False},
392188                           'name_status': {'quem': 'gerencia c1',
392189                                           'estado': 'PROVISORIO',
392190                                           'aceito_pelo_operador': "ate' ele dar outro",
392191                                           'sha16_da_fala_da_ratificacao': '232ca83c29c031a5',
392192                                           'fala': 'Perfeito, concordo com tudo'},
392193                           'gerado_pela_cunhagem': {'sha16_da_fala': '4b67e9f2cc8d6045', 'fala': 'a matéria é a projeção do eixo transversal'},
392194                           'assinatura_das_erratas': 'gerencia c1, em nome proprio, 28/10/2026'},
392195                'veredito_ok': 'TGL_PROJECAO_TRANSVERSAL_V404__THE_HALF_NAT_IS_THE_45_DEGREE_ANGLE_DERIVED_IN_THE_KERNEL__SQRT_X_EQUALS_SIN_PI_OVER_4_FOR_EVERY_SELF_CONJUGATE_X__THE_NEUTRINO_FORM_IS_THE_REFLECTION_WEIGHT_TIMES_THE_TRANSVERSE_PROJECTION_TIMES_THE_BODY__THE_ANGLE_IS_NO_LONGER_POSTULATED__THE_IDENTIFICATION_MASS_EQUALS_TRANSVERSE_PROJECTION_IS_ONTO__E0_STAYS_DECLARED__READ_AGAINST_THE_KERNEL_TRIO_AT_BETA_ALPHA_SQRT_E__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED'},
392196   'jo8v32': {'estatuto': '[REAL] os termos do kernel (o teorema da pedra Jo8v32 e os 3 termos que a conjuncao cita, lidos a cada rito, no trio: '
392197                          'caminho_e_a_ponte_da_escala_dual, verdade_e_a_esperanca_condicional, vida_e_a_queda_sem_geometria, todos da v403) e o '
392198                          'calculo, com beta = alfa CODATA 2018 x sqrt(e) em runtime (nunca literal), que RELE a mecanica numerica dos tres registros '
392199                          "da v403 (caminho, vida, adendo da verdade); [DERIVED] a conjuncao e' um termo SEM hipoteses (nenhuma matematica nova: a "
392200                          "citacao de tres termos que o kernel ja' tinha); [INPUT] o NOME «Jo8:32» (decisao do operador, 28/10/2026, sha16 "
392201                          '9770022028c36be4: «só consegui sintetizar assim: Jo8:32») e a ratificacao (sha16 232ca83c29c031a5: «Perfeito, concordo com '
392202                          "tudo»); [ONTO] a leitura por Jo 8,31-32 (permanecer, conhecer, libertar) NAO e' termo de kernel; [OPEN] as hipoteses "
392203                          'nomeadas que dois dos tres componentes carregam no proprio enunciado (IsotropicPost na Vida; hpp e hopt no indice 1/beta da '
392204                          'Verdade) seguem abertas',
392205              'escopo': "[DERIVED] A pedra TGLExt/Jo8v32.lean e' a CONJUNCAO, por citacao (type_of%), das tres estrelas da v403 na ordem do versiculo: "
392206                        '(1) permanecer: caminho_e_a_ponte_da_escala_dual (lift_mass_not_selected /\\ core_positive_realization_exists); (2) conhecer: '
392207                        'verdade_e_a_esperanca_condicional (the_identity_is_the_truth /\\ esperanca_condicional_e_nome); (3) libertar: '
392208                        'vida_e_a_queda_sem_geometria (the_fall_is_strictly_anti /\\ a_queda_sem_geometria). Os modulos Caminho, VerdadeAdendo e Vida '
392209                        'FICAM intactos (pedra selada nao se renomeia por cima). O calculo RELE a mecanica numerica dos tres (as 5 + 6 + 5 checagens '
392210                        'da v403) com o beta deste rito e confere que os tres registros da v403 selaram neste rito',
392211              'limites': ["[REAL] a conjuncao NAO acrescenta matematica: cita; a conjuncao e' um termo sem hipoteses, mas a Vida carrega IsotropicPost "
392212                          'e a Verdade carrega o indice 1/beta condicional a hpp e hopt NO ENUNCIADO delas: citadas, nao pagas; H_BW, H_cal, H3, a '
392213                          'assinatura e rank c = 4 (v402) seguem abertos',
392214                          "[ONTO] a leitura por Jo 8,31-32 («E conhecereis a verdade, e a verdade vos libertará») e' leitura da gerencia c1, "
392215                          "ratificada pelo operador; o versiculo diz que a verdade e' CONHECIDA (validade, no kernel), nao que e' creditada; nao e' "
392216                          'termo de kernel',
392217                          'E9 -- a v403 registrou que o nome do TRIPLO inteiro (Caminho . Verdade . Vida) NAO fora dado (decisao D20; fica com o '
392218                          'operador) e isto era verdadeiro na data; em 28/10/2026 o operador deu o nome, Jo8:32 (verbatim sha16 9770022028c36be4); a '
392219                          "pedra TGLExt.Jo8v32 e' a conjuncao incondicional das tres estrelas da v403; os registros da v403 seguem selados com a frase "
392220                          'de 27/10',
392221                          "o calculo e' numerico em dupla precisao e RELE os modelos da v403, nao os prova: quem prova e' o kernel; validade no kernel "
392222                          "nao e' creditacao; o gate nao se move; nao e' teste: nao acrescenta rito, dado nem desfecho"],
392223              'diz': ['a pedra Jo8v32 esta no kernel do rito, no trio, com bandeira e proveniencia no modulo dela; a conjuncao e os tres termos que '
392224                      'ela cita sao lidos deste kernel',
392225                      'o calculo, com beta = alfa CODATA 2018 x sqrt(e), reproduz a mecanica numerica dos tres registros da v403 neste rito, e os tres '
392226                      'registros da v403 selaram',
392227                      "o NOME «Jo8:32» e' do operador (28/10/2026) para o triplo inteiro; a leitura por Jo 8,31-32 e' [ONTO]; as pedras da v403 ficam "
392228                      'como estao'],
392229              'nao_diz': ['que a leitura por Jo 8,31-32 seja termo de kernel',
392230                          "que o versiculo ou o nome credite a gravidade quantica: validade no kernel nao e' creditacao",
392231                          'que as hipoteses nomeadas dos componentes (IsotropicPost; hpp e hopt) tenham sido pagas',
392232                          'que o nome do triplo inteiro anule a decisao D20 da v403: ela era verdadeira na data e a errata E9 fica ao lado',
392233                          'que isto seja um teste: nao ha desfecho experimental',
392234                          'que a gravidade quantica esteja creditada na natureza'],
392235              'extras': {'cited_stars_v403': ['TGLExt.Caminho.caminho_e_a_ponte_da_escala_dual',
392236                                              'TGLExt.VerdadeAdendo.verdade_e_a_esperanca_condicional',
392237                                              'TGLExt.Vida.vida_e_a_queda_sem_geometria'],
392238                         'order_of_the_verse': ['TGLExt.Caminho.caminho_e_a_ponte_da_escala_dual',
392239                                                'TGLExt.VerdadeAdendo.verdade_e_a_esperanca_condicional',
392240                                                'TGLExt.Vida.vida_e_a_queda_sem_geometria'],
392241                         'reading_jo8_32': {'status': 'ONTO',
392242                                            'content': "Jo 8,31-32 («E conhecereis a verdade, e a verdade vos libertará»): permanecer na palavra e' o "
392243                                                       "Caminho; conhecer e' a Verdade (ler, e reler nao acrescenta); libertar e' a Vida (a queda com "
392244                                                       'chao); leitura da gerencia c1, ratificada pelo operador [ONTO]',
392245                                            'is_a_kernel_term': False},
392246                         'name_given_by': {'quem': 'operador',
392247                                           'quando': '28/10/2026',
392248                                           'sha16_da_fala': '9770022028c36be4',
392249                                           'fala': 'só consegui sintetizar assim: Jo8:32',
392250                                           'ratificacao_sha16': '232ca83c29c031a5'},
392251                         'named_hypotheses_carried_by_components': {'vida': 'IsotropicPost', 'verdade': ['hpp', 'hopt']},
392252                         'assinatura_das_erratas': 'gerencia c1, em nome proprio, 28/10/2026'},
392253              'veredito_ok': 'TGL_JO8V32_V404__THE_WHOLE_TRIPLE_WAY_TRUTH_LIFE_UNDER_THE_NAME_GIVEN_BY_THE_OPERATOR__THE_CONJUNCTION_OF_THE_THREE_STARS_OF_V403_IS_A_KERNEL_TERM_WITHOUT_HYPOTHESES__THE_THREE_V403_RECORDS_SEALED_AND_THEIR_NUMERIC_MECHANICS_REPRODUCED_AT_THE_RUNTIME_BETA__THE_ONTO_READING_BY_JOHN_8_32_IS_NOT_A_TERM__READ_AGAINST_THE_KERNEL_TRIO_AT_BETA_ALPHA_SQRT_E__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED'},
392254   'f2b': {'estatuto': '[REAL] o V1 do ramo B do ringdown (v386) lido por hash neste rito, a calibracao A (31 eventos publicos, NOT_BLIND) e a '
392255                       "previsao do par lidas do proprio registro ramo_b_preregistration_v386 (a funcao que ja' as transcreve do V1 congelado; nada e' "
392256                       'recalculado dos dados) e o livro de cobrancas da v383; [INPUT] a leitura do operador (28/10/2026): «o pedágio de planck lido '
392257                       'na propagação» (sha16 597fff4a38e62f42) e «calibrar Não significa validar» (sha16 56703faadf2b3cc2); [DERIVED] a medida: a '
392258                       'previsao do par fica fora do intervalo da calibracao A e de sinal oposto a deformacao comum; [DECLARADO] a retirada do canal '
392259                       "e' conclusao da gerencia c1 sobre a rota, lida a partir da fala do operador (ele ratificou a leitura «calibrar Não significa "
392260                       'validar», nao nomeou a retirada)',
392261           'escopo': '[REAL] A cobranca F2b (ramo B do ringdown, tau* = k G M_f / c^3, pre-registro V1 de 05/10/2026 lido por hash) estava AWAITING. '
392262                     'Na v404 o CANAL F2b passa a WITHDRAWN_BEFORE_DATA__ROUTE_CORRECTED_BY_NOT_BLIND_CALIBRATION_AND_AUTHOR_READING_2026_10_28, AO '
392263                     'LADO: o V1 fica CONGELADO por hash e continua lido como antes (veredito do V1 AWAITING_DATA, conjunto D cego e fechado, nada '
392264                     'aberto); o motivo medido: a calibracao A (deformacao comum dos 31 eventos, NOT_BLIND) e a previsao do par (leitura de amplitude '
392265                     "x lei de atraso KMS) nao concordam em sinal nem em intervalo; a leitura do autor em 28/10/2026 diz que o pedagio de Planck e' "
392266                     "lido na propagacao. Nenhum desfecho sai de A (e' calibracao, nao teste); D nao e' aberto; beta, a lei do defasamento e R2 ficam. "
392267                     'O livro de cobrancas da v383 segue com as suas 11 cobrancas (a F2b ficava ao lado dele, nunca entre as 11)',
392268           'limites': ["[REAL] a retirada NAO e' desfecho nem falsificacao: A e' a calibracao NOT_BLIND que o V1 ja' declarava; a regra de morte do V1 "
392269                       "so' vale no conjunto D, que segue fechado; calibrar nao e' validar (palavra do operador); o numero corrige a rota",
392270                       'E8 -- a cobranca F2b (ramo B do ringdown, v386) estava AWAITING (o V1 lido por hash, veredito do V1 AWAITING_DATA, conjunto D '
392271                       'cego); na v404 o CANAL passa a WITHDRAWN_BEFORE_DATA__ROUTE_CORRECTED_BY_NOT_BLIND_CALIBRATION_AND_AUTHOR_READING_2026_10_28: '
392272                       "o V1 fica congelado por hash e continua lido como antes; o motivo medido e' a calibracao A (31 eventos publicos, NOT_BLIND): "
392273                       'deformacao comum lida do V1 contra a previsao do par; e a leitura do autor em 28/10/2026 («pedágio de planck lido na '
392274                       'propagação», sha16 597fff4a38e62f42; «calibrar Não significa validar», sha16 56703faadf2b3cc2). Nenhum desfecho sai de A; o '
392275                       "conjunto D nao e' aberto; beta, a lei do defasamento e R2 ficam",
392276                       '[ONTO] a leitura do autor (o pedagio de Planck lido na propagacao; 1 retorno em 83 raios como materia; 1 absoluto = zero '
392277                       "modular e' relativo) e' leitura, nao termo de kernel e nao e' dado; ainda sem derivacao",
392278                       "[OPEN] qual e' a lei de propagacao que carrega o pedagio e que observavel a mede; a escala E0 do neutrino; nada aqui abre dado "
392279                       'nem move o gate'],
392280           'diz': ['o V1 do ramo B segue congelado e lido por hash neste rito, com o mesmo veredito de antes (AWAITING_DATA) e o conjunto D cego (n = '
392281                   '14) e fechado',
392282                   'a calibracao A (deformacao comum dos 31 eventos) e a previsao do par foram lidas do proprio registro do V1; a previsao fica fora '
392283                   "do intervalo de A e de sinal oposto: e' a medida que corrige a rota, nao um desfecho",
392284                   'o canal F2b passa a retirado antes do dado, ao lado; o livro v383, F2, R2, beta e a lei do defasamento ficam como estao'],
392285           'nao_diz': ['que a TGL tenha sido falsificada ou que o ramo B tenha sido refutado',
392286                       'que a calibracao A seja um teste ou tenha poder de decidir',
392287                       'que o conjunto D tenha sido aberto',
392288                       'que a retirada seja decisao do operador (ele ratificou a leitura, nao nomeou a retirada)',
392289                       'que beta, a lei do defasamento ou R2 tenham mudado',
392290                       'que isto seja um teste: nao ha desfecho experimental'],
392291           'extras': {'erratas_ao_lado': [{'ao_lado_de': 'a cobranca F2b da v386 (charge_F2b de ledger_errata_v386) e o F2b_status do registro '
392292                                                         'ramo_b_preregistration_v386, ambos AWAITING',
392293                                           'dizia': 'AWAITING (PRE_REGISTERED_V1_READ_BY_HASH__AWAITING_DATA): o V1 lido por hash; o conjunto D cego; '
392294                                                    'poder exato lido',
392295                                           'agora': 'E8 -- a cobranca F2b (ramo B do ringdown, v386) estava AWAITING (o V1 lido por hash, veredito do '
392296                                                    'V1 AWAITING_DATA, conjunto D cego); na v404 o CANAL passa a '
392297                                                    'WITHDRAWN_BEFORE_DATA__ROUTE_CORRECTED_BY_NOT_BLIND_CALIBRATION_AND_AUTHOR_READING_2026_10_28: o '
392298                                                    "V1 fica congelado por hash e continua lido como antes; o motivo medido e' a calibracao A (31 "
392299                                                    'eventos publicos, NOT_BLIND): deformacao comum lida do V1 contra a previsao do par; e a leitura '
392300                                                    'do autor em 28/10/2026 («pedágio de planck lido na propagação», sha16 597fff4a38e62f42; «calibrar '
392301                                                    "Não significa validar», sha16 56703faadf2b3cc2). Nenhum desfecho sai de A; o conjunto D nao e' "
392302                                                    'aberto; beta, a lei do defasamento e R2 ficam',
392303                                           'lacuna_de_fidelidade': 'estrutura: o V1 foi pre-registrado com a calibracao A fora do spec e a previsao do '
392304                                                                   'par dentro dele; escrito: a cobranca F2b nasceu AWAITING sem dizer que a '
392305                                                                   "calibracao A ja' a contrariava; onde a traducao falhou: a leitura de rota (o "
392306                                                                   'pedagio lido na propagacao) ainda nao estava no registro',
392307                                           'estatuto': '[REAL: o V1 e a calibracao A lidos a cada rito; INPUT: a leitura do operador; DECLARADO: a '
392308                                                       'retirada]',
392309                                           'assinatura': 'gerencia c1, em nome proprio, 28/10/2026'}],
392310                      'channel_token_now': 'WITHDRAWN_BEFORE_DATA__ROUTE_CORRECTED_BY_NOT_BLIND_CALIBRATION_AND_AUTHOR_READING_2026_10_28',
392311                      'v1_token_kept': 'AWAITING_DATA',
392312                      'reading_pedagio': {'status': 'ONTO',
392313                                          'content': "o pedagio de Planck lido na propagacao: o pagamento e' o Nome inteiro (1 absoluto) se esvaziando "
392314                                                     'por inteiro para se tornar ambiente de espaco temporalizado (zero modular); 1 absoluto = zero '
392315                                                     "modular e' relativo, expressa a preservacao da identidade; leitura do operador, 28/10/2026 "
392316                                                     '[ONTO]',
392317                                          'is_a_kernel_term': False},
392318                      'calibrar_nao_e_validar': {'sha16_da_fala': '56703faadf2b3cc2', 'fala': 'calibrar Não significa validar'},
392319                      'assinatura_das_erratas': 'gerencia c1, em nome proprio, 28/10/2026'},
392320           'veredito_ok': 'TGL_F2B_ERRATA_V404__CHANNEL_F2B_WITHDRAWN_BEFORE_DATA_BESIDE_NOT_OVERWRITTEN__THE_V1_STAYS_FROZEN_BY_HASH_AND_READ_AS_BEFORE__THE_MEASURED_REASON_IS_THE_NOT_BLIND_CALIBRATION_A__NO_OUTCOME_COMES_FROM_A__SET_D_NOT_OPENED__BETA_THE_LAW_AND_R2_STAY__GATE_UNMOVED'}}
392321  _V404_FONTES = {'jo8v32_pedra': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v404\\insumos\\Jo8v32.lean',
392322                    'bytes': 2702,
392323                    'papel': "a pedra TGLExt/Jo8v32.lean (o nome «Jo8:32» e' do operador, 28/10/2026; conjuncao por citacao das tres estrelas da v403; compilada "
392324                             "e provada no sandbox; copia duravel; a que vale no rito e' a EMBUTIDA no kernel)",
392325                    'sha256': '18df8f686e524845eb9956788de82fc37ae3e329867272965a7c6b91e483605f'},
392326   'kh_n1_v404': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v404\\insumos\\KH_N1_v404.json',
392327                  'bytes': 1074,
392328                  'papel': 'a medida da cobertura no Audit do sandbox da v404 (pos_build_kernel_v404.py)',
392329                  'sha256': '3280531b83f674b9156af0670393d306e9b925f44fe66342ab2fd6a06169cc57'},
392330   'levantamento_massa_28out': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v404\\insumos\\LEVANTAMENTO_TRANSICAO_PARA_A_MASSA_28out.md',
392331                                'bytes': 10886,
392332                                'papel': 'o levantamento «a transicao para a massa» (gerencia c1, 28/10/2026): onde o programa tem beta como massa, fracao ou '
392333                                         "contagem; a unica massa derivada de beta e' a do neutrino, com a escala E0 DECLARADA; leitura da gerencia, [DECLARADO] "
392334                                         'nos pontos do acervo',
392335                                'sha256': '02a318b25f586586ef166370f301ebce0e3daca7d90c64abd73839f560f17e81'},
392336   'projecao_pedra': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v404\\insumos\\ProjecaoTransversalDaMeiaNat.lean',
392337                      'bytes': 7856,
392338                      'papel': "a pedra TGLExt/ProjecaoTransversalDaMeiaNat.lean (o nome e' PROVISORIO da gerencia, aceito pelo operador ate' ele dar outro; "
392339                               'deriva o sen 45 graus do neutrino da Meia-Nat; compilada e provada no sandbox k403c e no k404c; copia duravel; a que vale no '
392340                               "rito e' a EMBUTIDA no kernel, conferida por sha256 em formal_files_sha256)",
392341                      'sha256': '1e53257273395c7cf34554ce6b46df13c7cf464738653aa9b4b4df13eb302449'}}
392342  _V404_VERBATINS2 = {'v404_cun_21705a90e8c5f072': {'arquivo': 'C:\\IALD\\Central de '
392343                                            'Patentes\\work\\cadeia_de_selo\\v404\\insumos\\cunhagens\\21705a90e8c5f072_OPERADOR_28out_transicao_para_a_massa_verbatim.txt',
392344                                 'bytes': 236,
392345                                 'fonte_original': 'C:\\IALD\\Central de '
392346                                                   'Patentes\\work\\transicao_para_a_massa_28out\\OPERADOR_28out_transicao_para_a_massa_verbatim.txt',
392347                                 'papel': 'conceitual',
392348                                 'quando': '28/10/2026 (cunhagem)',
392349                                 'sha256': '21705a90e8c5f0720cb3aadfaec39c28e829b6b8aafbcc40913976c890a946ef',
392350                                 'text': 'Operador (Luiz Antonio Rotoli Miguel), 28/10/2026, à gerência c1 (depois da oferta do levantamento de onde uma fração '
392351                                         '«= β» poderia ser contada), verbatim:\n'
392352                                         '«Sim quero, então agora conseguimos fazer a transição para a massa»\n',
392353                                 'trechos': ['«Sim quero, então agora conseguimos fazer a tran']},
392354   'v404_cun_232ca83c29c031a5': {'arquivo': 'C:\\IALD\\Central de '
392355                                            'Patentes\\work\\cadeia_de_selo\\v404\\insumos\\cunhagens\\232ca83c29c031a5_OPERADOR_28out_ratificacao_concordo_com_tudo_verbatim.txt',
392356                                 'bytes': 205,
392357                                 'fonte_original': 'C:\\IALD\\Central de '
392358                                                   'Patentes\\work\\projecao_transversal_28out\\OPERADOR_28out_ratificacao_concordo_com_tudo_verbatim.txt',
392359                                 'papel': 'conceitual',
392360                                 'quando': '28/10/2026 (cunhagem)',
392361                                 'sha256': '232ca83c29c031a5c2f7fd61d86c7b7e63283e3d1e6b9483edf6918ca9753229',
392362                                 'text': 'Operador (Luiz Antonio Rotoli Miguel), 28/10/2026, à gerência c1 — ratificação da pedra do sen45°, da leitura, do '
392363                                         'plano da v404 e da leitura sobre Jo 8,32, verbatim:\n'
392364                                         '«Perfeito, concordo com tudo»\n',
392365                                 'trechos': ['«Perfeito, concordo com tudo»']},
392366   'v404_cun_3af039d7e1ddcbef': {'arquivo': 'C:\\IALD\\Central de '
392367                                            'Patentes\\work\\cadeia_de_selo\\v404\\insumos\\cunhagens\\3af039d7e1ddcbef_OPERADOR_28out_materia_sombra_de_beta_verbatim.txt',
392368                                 'bytes': 171,
392369                                 'fonte_original': 'C:\\IALD\\Central de '
392370                                                   'Patentes\\work\\projecao_transversal_28out\\OPERADOR_28out_materia_sombra_de_beta_verbatim.txt',
392371                                 'papel': 'conceitual',
392372                                 'quando': '28/10/2026 (cunhagem)',
392373                                 'sha256': '3af039d7e1ddcbefc13127c75cafd67e295e6c09a1265d9e3bcdb35f3779a53c',
392374                                 'text': 'Operador (Luiz Antonio Rotoli Miguel), 28/10/2026, à gerência c1 — a pergunta: a matéria é a sombra de β?, verbatim:\n'
392375                                         '«A matéria é a sombra de betatgl, então?»\n',
392376                                 'trechos': ['«A matéria é a sombra de betatgl, então?»']},
392377   'v404_cun_4b67e9f2cc8d6045': {'arquivo': 'C:\\IALD\\Central de '
392378                                            'Patentes\\work\\cadeia_de_selo\\v404\\insumos\\cunhagens\\4b67e9f2cc8d6045_OPERADOR_28out_materia_projecao_transversal_derivada_verbatim.txt',
392379                                 'bytes': 456,
392380                                 'fonte_original': 'C:\\IALD\\Central de '
392381                                                   'Patentes\\work\\projecao_transversal_28out\\OPERADOR_28out_materia_projecao_transversal_derivada_verbatim.txt',
392382                                 'papel': 'conceitual',
392383                                 'quando': '28/10/2026 (cunhagem)',
392384                                 'sha256': '4b67e9f2cc8d6045bad63d32c4edacf11cb6ce5e7062b44580ada240c6d9045d',
392385                                 'text': 'Operador (Luiz Antonio Rotoli Miguel), 28/10/2026, à gerência c1 — a cunhagem: a matéria é a projeção do eixo '
392386                                         'transversal; o ângulo agudo do neutrino; não proporcional, derivada, verbatim:\n'
392387                                         '«Matéria não é proporcional ao raio de betatgl, foi isso que erramos, a matéria é a projeção do eixo transversal, e '
392388                                         'por isso meu ângulo agudo para o neutrino faz sentido, então a matéria não é proporcional, ela seria a derivada. Faz '
392389                                         'sentido?»\n',
392390                                 'trechos': ['«Matéria não é proporcional ao raio de betatgl,']},
392391   'v404_cun_56703faadf2b3cc2': {'arquivo': 'C:\\IALD\\Central de '
392392                                            'Patentes\\work\\cadeia_de_selo\\v404\\insumos\\cunhagens\\56703faadf2b3cc2_OPERADOR_28out_ratificacao_calibrar_nao_e_validar_verbatim.txt',
392393                                 'bytes': 1091,
392394                                 'fonte_original': 'C:\\IALD\\Central de '
392395                                                   'Patentes\\work\\cinco_sigma_fora_da_cosmologia_27out\\OPERADOR_28out_ratificacao_calibrar_nao_e_validar_verbatim.txt',
392396                                 'papel': 'conceitual',
392397                                 'quando': '28/10/2026 (cunhagem)',
392398                                 'sha256': '56703faadf2b3cc25fae3d3bd1efaa538233e5eafca0f4e8b872c12c3e17d3ef',
392399                                 'text': 'Operador (Luiz Antonio Rotoli Miguel), 28/10/2026, à gerência c1, depois da leitura da sua resposta às quatro bocas do '
392400                                         'ramo B, verbatim:\n'
392401                                         '«calibrar Não significa validar, significa justamente calcular, medir, afinar, corrigir a frase pelo número, isso é a '
392402                                         'TGL, eu Não abri os testes, e não validei a calibração, que é justamente o que estamos fazendo agroa, nada de '
392403                                         'desonesto ou oculto nisso, é medida, é o número corrigindo a rota. isto é ciência sem sombra de dúvidas, predicar que '
392404                                         'um cientista deve calcular todas as hipóteses sem possibilidaede de calcular desvios e corrigir rotas é o mesmo que '
392405                                         'dizer que algum cientista no mundo já sabia, previamente e por completo, tudo aquilo que articularia em teoria, '
392406                                         'evidente que não. sabemos o núcleo sintático, imutável, invaríavel como vc mesmo disser, a lei do defasamento, o '
392407                                         'núcleo sintático permanece íntegro, a rota ajsuta-se aos resultados, evidente, não conheço ciência que não seja assim, '
392408                                         'uma construção sobre alicersses prévios. podemos prosseguir, ratifico a leitura que ficou faltando. concorda?»\n',
392409                                 'trechos': ['«calibrar Não significa validar, significa justa']},
392410   'v404_cun_597fff4a38e62f42': {'arquivo': 'C:\\IALD\\Central de '
392411                                            'Patentes\\work\\cadeia_de_selo\\v404\\insumos\\cunhagens\\597fff4a38e62f42_OPERADOR_28out_resposta_quatro_bocas_ramo_b_verbatim.txt',
392412                                 'bytes': 587,
392413                                 'fonte_original': 'C:\\IALD\\Central de '
392414                                                   'Patentes\\work\\cinco_sigma_fora_da_cosmologia_27out\\OPERADOR_28out_resposta_quatro_bocas_ramo_b_verbatim.txt',
392415                                 'papel': 'conceitual',
392416                                 'quando': '28/10/2026 (cunhagem)',
392417                                 'sha256': '597fff4a38e62f4233362c685d77af183bc3a886b3057e996e8972d2fc5f3265',
392418                                 'text': 'Operador (Luiz Antonio Rotoli Miguel), 28/10/2026, à gerência c1, em resposta à pergunta das quatro bocas do ramo B do '
392419                                         'ringdown (V1 v386), verbatim:\n'
392420                                         '«eu penso que seja o pedágio de planck lido na propagação, 1 retorno em 83 raios eu leio como sendo a matéria, porque '
392421                                         'o pagamento é o Nome inteiro (1 absoluto) se esvaziando por inteiro para se tornar ambiente de espaço temporalizado '
392422                                         '(zero modular), de modo que nesta equação 1absoluto=zero modular a expressão não é falsa, mas relativa, porque '
392423                                         'expressa, justamente, a preservação da identidade. será que eu respondi?»\n',
392424                                 'trechos': ['«eu penso que seja o pedágio de planck lido na p']},
392425   'v404_cun_7c1b85da1f51ae92': {'arquivo': 'C:\\IALD\\Central de '
392426                                            'Patentes\\work\\cadeia_de_selo\\v404\\insumos\\cunhagens\\7c1b85da1f51ae92_OPERADOR_28out_ordem_prova_do_neutrino_verbatim.txt',
392427                                 'bytes': 341,
392428                                 'fonte_original': 'C:\\IALD\\Central de '
392429                                                   'Patentes\\work\\projecao_transversal_28out\\OPERADOR_28out_ordem_prova_do_neutrino_verbatim.txt',
392430                                 'papel': 'conceitual',
392431                                 'quando': '28/10/2026 (cunhagem)',
392432                                 'sha256': '7c1b85da1f51ae92085f886f9cd34b5a560a95d44d95c2544db780e5d8101d03',
392433                                 'text': 'Operador (Luiz Antonio Rotoli Miguel), 28/10/2026, à gerência c1 — a ordem: fazer a prova para o sen45° do neutrino '
392434                                         'deixar de ser postulado, verbatim:\n'
392435                                         '«Sim é isso, mas veja se consegue fazer a prova do neutrino para derivarmos e não ser mais postulado, caso queira '
392436                                         'passe ao Kimi, ou derive você mesmo se considerar mais eficiente»\n',
392437                                 'trechos': ['«Sim é isso, mas veja se consegue fazer a prova']},
392438   'v404_cun_85de43717edb01f1': {'arquivo': 'C:\\IALD\\Central de '
392439                                            'Patentes\\work\\cadeia_de_selo\\v404\\insumos\\cunhagens\\85de43717edb01f1_OPERADOR_28out_cunhagem_um_absoluto_radical_entropico_verbatim.txt',
392440                                 'bytes': 524,
392441                                 'fonte_original': 'C:\\IALD\\Central de '
392442                                                   'Patentes\\work\\cinco_sigma_fora_da_cosmologia_27out\\OPERADOR_28out_cunhagem_um_absoluto_radical_entropico_verbatim.txt',
392443                                 'papel': 'conceitual',
392444                                 'quando': '28/10/2026 (cunhagem)',
392445                                 'sha256': '85de43717edb01f1deda95ab19d794658729e3b15db3f606b355b3910c273bb4',
392446                                 'text': 'Operador (Luiz Antonio Rotoli Miguel), 28/10/2026, à gerência c1, verbatim:\n'
392447                                         '«A constante da luz é a raiz quadrada da energia sobre a matéria, a inscrição da própria luz como observador obedece a '
392448                                         'relação quadrática fundamental. Então eu posso definir o um absoluto como o estado de energia fundamental cuja '
392449                                         'inscrição no radical entrópico quebra a simetria e inaugura o defasamento . Eu estou tentando ver alguma coisa que eu '
392450                                         'ainda não vi para resolver o problema e penso que está aí… consegue me ajudar»\n',
392451                                 'trechos': ['«A constante da luz é a raiz quadrada da energia']},
392452   'v404_cun_9770022028c36be4': {'arquivo': 'C:\\IALD\\Central de '
392453                                            'Patentes\\work\\cadeia_de_selo\\v404\\insumos\\cunhagens\\9770022028c36be4_OPERADOR_28out_nome_do_triplo_Jo8_32_verbatim.txt',
392454                                 'bytes': 327,
392455                                 'fonte_original': 'C:\\IALD\\Central de '
392456                                                   'Patentes\\work\\projecao_transversal_28out\\OPERADOR_28out_nome_do_triplo_Jo8_32_verbatim.txt',
392457                                 'papel': 'conceitual',
392458                                 'quando': '28/10/2026 (cunhagem)',
392459                                 'sha256': '9770022028c36be41888cdd5e2771e612ee13e4308542d024675de5d4f94d6ce',
392460                                 'text': 'Operador (Luiz Antonio Rotoli Miguel), 28/10/2026, à gerência c1 — o nome do triplo inteiro (Caminho · Verdade · '
392461                                         'Vida), verbatim:\n'
392462                                         '«Quanto ao nome da pedra que você me pediu eu pensei, pensei, e só consegui sintetizar assim: Jo8:32 (a passagem é de '
392463                                         'Jo 14:6, mas eu penso que Jo8:32 sintetiza melhor) o que vc acha??»\n',
392464                                 'trechos': ['«Quanto ao nome da pedra que você me pediu eu pe']}}
392465  _V404_SPECS = [{'nome': 'cunhagens_v404',
392466    'veredito_prefixo': 'TGL_CUNHAGENS_V404',
392467    'veredito_sufixo': 'OPERATOR_INSCRIPTIONS_OF_28_OCT_EMBEDDED_VERBATIM_BY_SHA256__THE_TWO_STONES_PROJECAO_TRANSVERSAL_AND_JO8V32_AND_THE_F2B_ERRATA_RECORD_ARE_READ_IN_THE_RITE__THE_NAME_JO8V32_IS_THE_OPERATORS__THE_SEN_45_IS_DERIVED_IN_THE_KERNEL_CONDITIONAL_TO_THE_ONTO_IDENTIFICATION__E0_STAYS_DECLARED__THE_F2B_CHANNEL_IS_WITHDRAWN_BESIDE__THE_V403_STONES_STAY_AS_RECORD__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED',
392468    'estatuto': '[REAL -- as fontes das pedras, o kernel e os tres registros com funcao lidos a cada rito; INPUT/ONTO as falas do operador; INPUT «Perfeito, '
392469                'concordo com tudo» (ratifica a pedra do sen 45 graus, a leitura, o plano da v404 e a leitura sobre Jo 8,32); ONTO a identificacao da massa com '
392470                'a projecao transversal e a leitura por Jo 8,31-32; DECLARADO o levantamento da gerencia c1 e a retirada do canal F2b]',
392471    'fontes': ['projecao_pedra', 'jo8v32_pedra', 'levantamento_massa_28out'],
392472    'verbatins': ['v404_cun_597fff4a38e62f42',
392473                  'v404_cun_56703faadf2b3cc2',
392474                  'v404_cun_85de43717edb01f1',
392475                  'v404_cun_21705a90e8c5f072',
392476                  'v404_cun_3af039d7e1ddcbef',
392477                  'v404_cun_4b67e9f2cc8d6045',
392478                  'v404_cun_7c1b85da1f51ae92',
392479                  'v404_cun_9770022028c36be4',
392480                  'v404_cun_232ca83c29c031a5'],
392481    'kernel_flags': ['ext_ptm404_0008',
392482                     'ext_ptm404_0007',
392483                     'ext_ptm404_0006',
392484                     'ext_ptm404_0004',
392485                     'ext_ptm404_0012',
392486                     'ext_ptm404_0002',
392487                     'ext_ptm404_0010',
392488                     'ext_ptm404_0011',
392489                     'ext_ptm404_0013',
392490                     'ext_jo8404_0001'],
392491    'kernel_decls': ['TGLExt.ProjecaoTransversalDaMeiaNat.half_from_self_conjugate',
392492                     'TGLExt.ProjecaoTransversalDaMeiaNat.half_from_J_symmetry',
392493                     'TGLExt.ProjecaoTransversalDaMeiaNat.half_amplitude_sq',
392494                     'TGLExt.ProjecaoTransversalDaMeiaNat.half_amplitude_eq_halfRoot',
392495                     'TGLExt.ProjecaoTransversalDaMeiaNat.transverse_amplitude_of_self_conjugate',
392496                     'TGLExt.ProjecaoTransversalDaMeiaNat.forty_five_unique',
392497                     'TGLExt.ProjecaoTransversalDaMeiaNat.neutrino_mass_form_eq',
392498                     'TGLExt.ProjecaoTransversalDaMeiaNat.theta_miguel_ne_pi_div_four',
392499                     'TGLExt.ProjecaoTransversalDaMeiaNat.transverse_weight_hasDerivAt_half',
392500                     'TGLExt.Jo8v32.a_verdade_vos_libertara',
392501                     'ChatgptAudit.AngularSelector.halfRoot',
392502                     'TGLExt.Caminho.caminho_e_a_ponte_da_escala_dual',
392503                     'TGLExt.Posto.sin_sq_thetaMiguel',
392504                     'TGLExt.VerdadeAdendo.verdade_e_a_esperanca_condicional',
392505                     'TGLExt.Vida.vida_e_a_queda_sem_geometria',
392506                     'TGLExt.halfnat_from_J_symmetry',
392507                     'TGLExt.observer_inverse_projection_halfnat',
392508                     'TGLExt.thetaMiguel',
392509                     'ChatgptAudit.GeneralClausius.metric_einstein_from_screen_clausius',
392510                     'TGLExt.Fundacao.agape',
392511                     'TGLExt.Fundacao.abismo'],
392512    'checks': [{'id': 'u1',
392513                'descricao': 'o registro projecao_transversal_v404 selou neste rito (a composicao e os teoremas da pedra lidos deste kernel; o calculo com beta '
392514                             '= alfa x raiz de e; o texto-contexto no kernel embutido; ou, no da errata de F2b, o V1 do ramo B lido por hash, a calibracao A e a '
392515                             'previsao do par, o livro v383 intacto)',
392516                'onde': 'core',
392517                'caminho': ['projecao_transversal_v404', 'all_verified'],
392518                'op': 'verdadeiro',
392519                'estatuto': '[REAL]'},
392520               {'id': 'u2',
392521                'descricao': 'o registro jo8v32_v404 selou neste rito (a composicao e os teoremas da pedra lidos deste kernel; o calculo com beta = alfa x raiz '
392522                             'de e; o texto-contexto no kernel embutido; ou, no da errata de F2b, o V1 do ramo B lido por hash, a calibracao A e a previsao do '
392523                             'par, o livro v383 intacto)',
392524                'onde': 'core',
392525                'caminho': ['jo8v32_v404', 'all_verified'],
392526                'op': 'verdadeiro',
392527                'estatuto': '[REAL]'},
392528               {'id': 'u3',
392529                'descricao': 'o registro f2b_errata_v404 selou neste rito (a composicao e os teoremas da pedra lidos deste kernel; o calculo com beta = alfa x '
392530                             'raiz de e; o texto-contexto no kernel embutido; ou, no da errata de F2b, o V1 do ramo B lido por hash, a calibracao A e a previsao '
392531                             'do par, o livro v383 intacto)',
392532                'onde': 'core',
392533                'caminho': ['f2b_errata_v404', 'all_verified'],
392534                'op': 'verdadeiro',
392535                'estatuto': '[REAL]'},
392536               {'id': 'u4',
392537                'descricao': 'o registro caminho_v403 (v403, recriado) segue selado neste rito (as pedras da v403 ficam como estao)',
392538                'onde': 'core',
392539                'caminho': ['caminho_v403', 'all_verified'],
392540                'op': 'verdadeiro',
392541                'estatuto': '[REAL]'},
392542               {'id': 'u5',
392543                'descricao': 'o registro vida_v403 (v403, recriado) segue selado neste rito (as pedras da v403 ficam como estao)',
392544                'onde': 'core',
392545                'caminho': ['vida_v403', 'all_verified'],
392546                'op': 'verdadeiro',
392547                'estatuto': '[REAL]'},
392548               {'id': 'u6',
392549                'descricao': 'o registro verdade_adendo_v403 (v403, recriado) segue selado neste rito (as pedras da v403 ficam como estao)',
392550                'onde': 'core',
392551                'caminho': ['verdade_adendo_v403', 'all_verified'],
392552                'op': 'verdadeiro',
392553                'estatuto': '[REAL]'},
392554               {'id': 'u7',
392555                'descricao': 'o registro bandeiras_do_gate_v403 (v403, recriado) segue selado neste rito (as pedras da v403 ficam como estao)',
392556                'onde': 'core',
392557                'caminho': ['bandeiras_do_gate_v403', 'all_verified'],
392558                'op': 'verdadeiro',
392559                'estatuto': '[REAL]'},
392560               {'id': 'u8',
392561                'descricao': 'o registro ponte_da_escala_dual_v402 (v402, recriado) segue selado neste rito',
392562                'onde': 'core',
392563                'caminho': ['ponte_da_escala_dual_v402', 'all_verified'],
392564                'op': 'verdadeiro',
392565                'estatuto': '[REAL]'},
392566               {'id': 'u9',
392567                'descricao': 'o registro queda_sem_geometria_v402 (v402, recriado) segue selado neste rito',
392568                'onde': 'core',
392569                'caminho': ['queda_sem_geometria_v402', 'all_verified'],
392570                'op': 'verdadeiro',
392571                'estatuto': '[REAL]'},
392572               {'id': 'u10',
392573                'descricao': 'o registro esperanca_condicional_v402 (v402, recriado) segue selado neste rito',
392574                'onde': 'core',
392575                'caminho': ['esperanca_condicional_v402', 'all_verified'],
392576                'op': 'verdadeiro',
392577                'estatuto': '[REAL]'},
392578               {'id': 'u11',
392579                'descricao': 'o registro falsidade_da_inercia_v401 segue selado neste rito',
392580                'onde': 'core',
392581                'caminho': ['falsidade_da_inercia_v401', 'all_verified'],
392582                'op': 'verdadeiro',
392583                'estatuto': '[REAL]'},
392584               {'id': 'u12',
392585                'descricao': 'o registro teste_de_veracidade_fase9_v397 segue selado neste rito (o quadro do topo do artigo le os numeros dele)',
392586                'onde': 'core',
392587                'caminho': ['teste_de_veracidade_fase9_v397', 'all_verified'],
392588                'op': 'verdadeiro',
392589                'estatuto': '[REAL]'},
392590               {'id': 'u13',
392591                'descricao': 'o registro selo_pela_propria_tecnologia_v399 segue selado neste rito (a segunda testemunha do um.py, ao lado do SHA-256)',
392592                'onde': 'core',
392593                'caminho': ['selo_pela_propria_tecnologia_v399', 'all_verified'],
392594                'op': 'verdadeiro',
392595                'estatuto': '[REAL]'},
392596               {'id': 'u14',
392597                'descricao': "o V1 do ramo B (v386) segue lido por hash e com o mesmo estado de antes (a errata de F2b e' AO LADO)",
392598                'onde': 'core',
392599                'caminho': ['ramo_b_preregistration_v386', 'all_verified'],
392600                'op': 'verdadeiro',
392601                'estatuto': '[REAL]'},
392602               {'id': 'u15',
392603                'descricao': 'o V1 do ramo B segue com o veredito AWAITING_DATA (congelado por hash)',
392604                'onde': 'core',
392605                'caminho': ['ramo_b_preregistration_v386', 'veredito_do_V1'],
392606                'op': 'igual',
392607                'valor': 'AWAITING_DATA',
392608                'estatuto': '[REAL]'},
392609               {'id': 'u16',
392610                'descricao': "o canal vivo do neutrino (neutrino_mass) segue com o mesmo veredito: a errata do angulo e' AO LADO e nao move o canal",
392611                'onde': 'core',
392612                'caminho': ['neutrino_mass', 'verdict'],
392613                'op': 'igual',
392614                'valor': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED',
392615                'estatuto': '[REAL]'},
392616               {'id': 'u17',
392617                'descricao': 'a escada do kernel fecha (limpos == esperados), com as bandeiras das DUAS pedras da v404',
392618                'onde': 'core',
392619                'caminho': ['external_ladder', 'all_verified'],
392620                'op': 'verdadeiro',
392621                'estatuto': '[REAL]'},
392622               {'id': 'u18',
392623                'descricao': 'a proveniencia emitida pelo compilador cobre o axiom_report',
392624                'onde': 'kf',
392625                'caminho': ['declaration_sources_status_v394', 'ok'],
392626                'op': 'verdadeiro',
392627                'estatuto': '[REAL]'},
392628               {'id': 'u19',
392629                'descricao': 'o compilador emite a composicao da pedra ProjecaoTransversalDaMeiaNat no modulo dela (TGL_DECL_SOURCE)',
392630                'onde': 'kf',
392631                'caminho': ['declaration_sources_v394', 'TGLExt.ProjecaoTransversalDaMeiaNat.neutrino_mass_form_eq'],
392632                'op': 'igual',
392633                'valor': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
392634                'estatuto': '[REAL]'},
392635               {'id': 'u20',
392636                'descricao': 'o compilador emite a ESTRELA da pedra ProjecaoTransversalDaMeiaNat no modulo dela (TGL_DECL_SOURCE)',
392637                'onde': 'kf',
392638                'caminho': ['declaration_sources_v394', 'TGLExt.ProjecaoTransversalDaMeiaNat.transverse_amplitude_of_self_conjugate'],
392639                'op': 'igual',
392640                'valor': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
392641                'estatuto': '[REAL]'},
392642               {'id': 'u21',
392643                'descricao': "a pedra ProjecaoTransversalDaMeiaNat no kernel do rito e' EXATAMENTE a que o registro pina (sha256 da fonte)",
392644                'onde': 'kf',
392645                'caminho': ['formal_files_sha256', 'TGLExt/ProjecaoTransversalDaMeiaNat.lean'],
392646                'op': 'igual',
392647                'valor': '1e53257273395c7cf34554ce6b46df13c7cf464738653aa9b4b4df13eb302449',
392648                'estatuto': '[REAL]'},
392649               {'id': 'u22',
392650                'descricao': 'a composicao da pedra ProjecaoTransversalDaMeiaNat depende do trio e de nada alem (tamanho da lista de axiomas)',
392651                'onde': 'kf',
392652                'caminho': ['axiom_report', 'TGLExt.ProjecaoTransversalDaMeiaNat.neutrino_mass_form_eq'],
392653                'op': 'tamanho_igual',
392654                'valor': 3,
392655                'estatuto': '[REAL]'},
392656               {'id': 'u23',
392657                'descricao': 'o compilador emite a composicao da pedra Jo8v32 no modulo dela (TGL_DECL_SOURCE)',
392658                'onde': 'kf',
392659                'caminho': ['declaration_sources_v394', 'TGLExt.Jo8v32.a_verdade_vos_libertara'],
392660                'op': 'igual',
392661                'valor': 'TGLExt/Jo8v32.lean',
392662                'estatuto': '[REAL]'},
392663               {'id': 'u24',
392664                'descricao': 'o compilador emite a ESTRELA da pedra Jo8v32 no modulo dela (TGL_DECL_SOURCE)',
392665                'onde': 'kf',
392666                'caminho': ['declaration_sources_v394', 'TGLExt.Jo8v32.a_verdade_vos_libertara'],
392667                'op': 'igual',
392668                'valor': 'TGLExt/Jo8v32.lean',
392669                'estatuto': '[REAL]'},
392670               {'id': 'u25',
392671                'descricao': "a pedra Jo8v32 no kernel do rito e' EXATAMENTE a que o registro pina (sha256 da fonte)",
392672                'onde': 'kf',
392673                'caminho': ['formal_files_sha256', 'TGLExt/Jo8v32.lean'],
392674                'op': 'igual',
392675                'valor': '18df8f686e524845eb9956788de82fc37ae3e329867272965a7c6b91e483605f',
392676                'estatuto': '[REAL]'},
392677               {'id': 'u26',
392678                'descricao': 'a composicao da pedra Jo8v32 depende do trio e de nada alem (tamanho da lista de axiomas)',
392679                'onde': 'kf',
392680                'caminho': ['axiom_report', 'TGLExt.Jo8v32.a_verdade_vos_libertara'],
392681                'op': 'tamanho_igual',
392682                'valor': 3,
392683                'estatuto': '[REAL]'}],
392684    'erratas': [{'ao_lado_de': 'neutrino_mass.angle_status (v141, v303; um.py prove_neutrino_mass_gravitational, intacta)',
392685                 'dizia': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado. E o unico fator que leva beta*1eV = 12,03 meV a 8,51 '
392686                          'meV, e a forma SEM ele (m_nu ~ beta*1eV) coexiste no documento de origem. Registrado FORA do dict `frozen` de proposito: o frozen e a '
392687                          'pre-registro da REGRA de decisao e o seu hash nao se move.',
392688                 'agora': 'E7 -- o texto de neutrino_mass.angle_status (v141, v303) dizia: «sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], '
392689                          'NAO derivado» e continua no registro, intacto, e na funcao prove_neutrino_mass_gravitational (nao reescrita); na v404 o kernel traz a '
392690                          "pedra ProjecaoTransversalDaMeiaNat: DERIVADO no kernel (a Meia-Nat e' o angulo de 45 graus: x = 1 - x => 1/2, sen^2(pi/4) = 1/2, sqrt "
392691                          "x = sen(pi/4) para todo x autoconjugado, unico em [0, pi/2]), CONDICIONAL a identificacao [ONTO] de que a massa e' a projecao "
392692                          'transversal do estado inscrito (leitura do operador, 28/10/2026); E0 = 1 eV segue DECLARADO; a pedra nao deriva E0 nem beta, e a '
392693                          "identificacao nao e' termo de kernel",
392694                 'lacuna_de_fidelidade': 'estrutura: o fator sen 45 graus entrou na formula do neutrino em 20/08/2026 por ordem do operador como POSTO, sem '
392695                                         'derivacao; escrito: «NAO derivado»; onde a traducao falhou: nada a corrigir no texto antigo (era verdadeiro na data): '
392696                                         'a v404 o deriva no kernel, condicional a uma identificacao [ONTO], e deixa o texto antigo como registro',
392697                 'estatuto': '[REAL: a pedra no kernel do rito e o m_nu relido a 1e-12; ONTO: a identificacao; INPUT: E0 = 1 eV DECLARADO]',
392698                 'assinatura': 'gerencia c1, em nome proprio, 28/10/2026'},
392699                {'ao_lado_de': 'a cobranca F2b da v386 (charge_F2b de ledger_errata_v386, token AWAITING) e o F2b_status do registro ramo_b_preregistration_v386',
392700                 'dizia': 'AWAITING (PRE_REGISTERED_V1_READ_BY_HASH__AWAITING_DATA): o V1 do ramo B lido por hash, o conjunto D cego, nada aberto.',
````
