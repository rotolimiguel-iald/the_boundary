<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 538 de 542 · reading edition, part 538 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 487.080 a 487.652 do um.py; bytes [83759603, 83835175) da fonte (o original exato desta faixa: `curl -L -r 83759603-83835174 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0537.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0539.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0538.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
487080          ("piso_dos_vazios", (core.get("void_floor_v11") or core.get("void_floor_final") or {}).get("verdict")),
487081          ("neutrino_massa", (core.get("neutrino_mass") or {}).get("verdict")),
487082          ("neutrino_soma", (core.get("neutrino_sum") or {}).get("verdict")),
487083          # v315: o discriminante VIVO (D2, 10/08/2026) e o piso POWERED do DESI entram no roster
487084          # -- faltavam na v314 (achado da bancada, ENTREGA_005; medido no resultado selado v314).
487085          ("neutrino_m2_vivo", (core.get("neutrino_m2") or {}).get("verdict")),
487086          ("piso_densidade_v41", (core.get("void_density_v41") or {}).get("verdict")),
487087          ("coma_dephasing", (core.get("coma_distance_dephasing") or {}).get("verdict")),
487088          ("coma_cego", (core.get("coma_inverse_distance") or {}).get("verdict")),
487089      ]
487090      _v314_broken = [_nm for _nm, _vv in _v314_rites if _v314_clean_falsification(_vv)]
487091      verdict["contorno_ritos_v314"] = {_nm: _vv for _nm, _vv in _v314_rites}
487092      verdict["contorno_broken_v314"] = _v314_broken
487093      if _v314_broken and verdict.get("identity_true"):
487094          verdict["identity_true"] = False
487095          verdict["IDENTITY"] = "1=1=FALSO_NO_CONTORNO[%s]" % ",".join(_v314_broken)
487096          verdict["reading"] = ("v314: o CONTORNO fechou a janela -- falsificacao limpa em %s. "
487097                                "Rigor maximo (operador 05/09/2026): qualquer rito pre-registrado que "
487098                                "falsifique derruba o 1=1; INCONCLUSIVE/AWAITING nao derrubam." % ", ".join(_v314_broken))
487099      print("\n[v314 CONTORNO] ritos com poder de fechar o 1=1: %d ; falsificacao limpa: %s"
487100            % (len(_v314_rites), (", ".join(_v314_broken) if _v314_broken else "NENHUMA (todos NOT_FALSIFIED/AWAITING)")))
487101  
487102      print("\n--- comparacao (apos hash) com massas do GA na literatura/RG ---")
487103      for e in GA_MASS_LITERATURE:
487104          print("   %-44s M=%.1e Msun [%s]" % (e["name"], e["M_Msun"], e["type"]))
487105      print("   janela aceita: [%.0e, %.0e] Msun" % tuple(GA_ACCEPTED_WINDOW_Msun))
487106  
487107      # v369: O TESTE DOS RELOGIOS -- protocolo registrado (hash travado) e resultado; ANTES da espinha JSON, do mapa, do contorno e do selo, que o leem
487108      core["clock_test_protocol_v369"] = prove_clock_test_protocol_v369(core.get("omega_I", 1.0), core)   # v369
487109      core["clock_test_result_v369"] = prove_clock_test_result_v369(core.get("omega_I", 1.0), core)   # v369
487110      print("   [v369] relogios: %s" % core["clock_test_result_v369"]["verdict"])   # v369
487111  
487112      # artigo data JSON (a espinha)
487113      art = {"title_pt": "um", "title_en": "ONE", "core": core, "verdict": verdict,
487114             "ga_mass_literature": GA_MASS_LITERATURE, "accepted_window_Msun": GA_ACCEPTED_WINDOW_Msun,
487115             "ga_window_status": GA_WINDOW_STATUS,
487116             "result_hash_before_external_comparison": result_hash,
487117             "audit": {"mass_input_used": False, "RG_used_as_input": False, "velocity_used": False,
487118                       "free_parameter_used": False, "beta_hardcoded": False, "geometry_only": True,
487119                       "only_runtime_input": "1"},
487120             "timestamp": core["timestamp"]}
487121      data_path = os.path.join(OUT, "um_absoluto.json")
487122      json.dump(art, open(data_path, "w", encoding="utf-8"), indent=2, default=str)
487123  
487124      # forma canonica MD (auditoria 1=1)
487125      md = emit_canonical_md(core, verdict)
487126      # artigo bilingue
487127      print("\n--- emitindo o artigo (um / ONE) ---")
487128      # v303 [a licao da emissao, aplicada de novo]: dephasing_reach nasce ANTES do
487129      # contorno, que passa a le-lo; na ordem antiga o contorno lia campo inexistente.
487130      core["dephasing_reach"] = prove_dephasing_reach_deficit(core.get("omega_I", 1.0))
487131      # v340 [ADITIVO; negativo honesto]: o teste do eco/onda gravitacional re-executado como rito pre-registrado
487132      # (retira o "100 sigma" de dez/2025 como identidade + teto; nulos por surrogate; beta nao entra; fora do contorno).
487133      core["gw_angular_rite"] = prove_gw_angular_radicalization_v1(core.get("omega_I", 1.0))
487134      print("   [v340] rito GW angular (%.1fs): %s" % (core["gw_angular_rite"].get("runtime_s", 0.0), core["gw_angular_rite"]["verdict"]))
487135      # v341 [ADITIVO]: o eco ACOPLADO a onda (retorno pela matriz-S): amplitude sqrt(beta) do kernel, sinal -1, atraso [INPUT];
487136      # v342: estimador condicionado (sem pseudo-inversa) + nulo de descasamento pre-registrado (o template fixo absorvia descasamento como eco).
487137      # nulos por injecao; poder calculado antes do veredito; fora do contorno (o atraso nao e derivado).
487138      core["gw_echo_rite"] = prove_gw_echo_coupled_v1(core.get("omega_I", 1.0))
487139      print("   [v341] rito eco acoplado (%.1fs): %s" % (core["gw_echo_rite"].get("runtime_s", 0.0), core["gw_echo_rite"]["verdict"]))
487140      # v343 [ADITIVO]: o TESTE DA FRONTEIRA REMANESCENTE cravado — mesma hipotese com a lei do atraso KMS (periodo modular do horizonte);
487141      # e o protocolo DECISIVO (primario ancorado pela inspiral) pre-registrado e hasheado, a espera do instrumento.
487142      core["gw_echo_kms_rite"] = prove_gw_echo_kms_v1(core.get("omega_I", 1.0))
487143      print("   [v343] rito eco KMS (%.1fs): %s" % (core["gw_echo_kms_rite"].get("runtime_s", 0.0), core["gw_echo_kms_rite"]["verdict"]))
487144      core["echo_anchored_protocol"] = prove_echo_anchored_protocol(core.get("omega_I", 1.0))
487145      print("   [v343] protocolo ancorado: %s" % core["echo_anchored_protocol"]["verdict"])
487146      # v344 [ADITIVO]: o RESULTADO do teste decisivo, lido por hash (pipeline externo ECHO_ANCHORED_V1 em gw_anchor_env) e julgado pela matriz pre-registrada
487147      core["echo_anchored_result"] = prove_echo_anchored_result(core.get("omega_I", 1.0), core["echo_anchored_protocol"])
487148      print("   [v344] resultado ancorado (%.1fs): %s" % (core["echo_anchored_result"].get("runtime_s", 0.0), core["echo_anchored_result"]["verdict"]))
487149      # v345 [ADITIVO]: o teste COMPLETO (V2: lalsuite no WSL, duas familias de template = o nulo de familia), lido por hash e julgado pela mesma matriz
487150      core["echo_anchored_result_v2"] = prove_echo_anchored_result_v2(core.get("omega_I", 1.0), core["echo_anchored_protocol"])
487151      print("   [v345] resultado ancorado V2 (%.1fs): %s" % (core["echo_anchored_result_v2"].get("runtime_s", 0.0), core["echo_anchored_result_v2"]["verdict"]))
487152      # v346 [ADITIVO]: o RINGDOWN contra a RG e contra a lei de dephasing (ramo B, tau* = GM/c^3, nunca medido) — protocolo V1 + leitor V1 (recusa) + emenda V2 (autopsia) + leitor V2, tudo por hash
487153      core["ringdown_dephasing_protocol"] = prove_ringdown_dephasing_protocol(core.get("omega_I", 1.0))
487154      core["ringdown_dephasing_result"] = prove_ringdown_dephasing_result(core.get("omega_I", 1.0), core["ringdown_dephasing_protocol"])
487155      print("   [v346] ringdown vs RG/dephasing V1 (%.1fs): %s" % (core["ringdown_dephasing_result"].get("runtime_s", 0.0), core["ringdown_dephasing_result"]["verdict"]))
487156      core["ringdown_dephasing_amendment_v2"] = prove_ringdown_dephasing_amendment_v2(core.get("omega_I", 1.0), core["ringdown_dephasing_result"])
487157      core["ringdown_dephasing_result_v2"] = prove_ringdown_dephasing_result_v2(core.get("omega_I", 1.0), core["ringdown_dephasing_amendment_v2"])
487158      print("   [v346] ringdown emenda V2 (%.1fs): %s" % (core["ringdown_dephasing_result_v2"].get("runtime_s", 0.0), core["ringdown_dephasing_result_v2"]["verdict"]))
487159      # v347 [ADITIVO]: a PE bayesiana com termo de eco (bilby + dynesty + lalsuite): protocolo V1 + leitor V1 + emenda V2 (autopsia) + leitor V2, tudo por hash
487160      core["echo_pe_protocol"] = prove_echo_pe_protocol(core.get("omega_I", 1.0))
487161      core["echo_pe_result"] = prove_echo_pe_result(core.get("omega_I", 1.0), core["echo_pe_protocol"])
487162      print("   [v347] PE com eco V1 (%.1fs): %s" % (core["echo_pe_result"].get("runtime_s", 0.0), core["echo_pe_result"]["verdict"]))
487163      core["echo_pe_amendment_v2"] = prove_echo_pe_amendment_v2(core.get("omega_I", 1.0), core["echo_pe_result"])
487164      core["echo_pe_result_v2"] = prove_echo_pe_result_v2(core.get("omega_I", 1.0), core["echo_pe_amendment_v2"])
487165      print("   [v347] PE com eco emenda V2 (%.1fs): %s" % (core["echo_pe_result_v2"].get("runtime_s", 0.0), core["echo_pe_result_v2"]["verdict"]))
487166      # v348 [ADITIVO]: a busca de ecos de longo atraso (0,1-2 s) com coincidencia H1/L1 (protocolo de 2025): protocolo pre-registrado + resultado por hash
487167      core["echo_search_protocol"] = prove_echo_search_protocol(core.get("omega_I", 1.0))
487168      core["echo_search_result"] = prove_echo_search_result(core.get("omega_I", 1.0), core["echo_search_protocol"])
487169      print("   [v348] busca de ecos de longo atraso (%.1fs): %s" % (core["echo_search_result"].get("runtime_s", 0.0), core["echo_search_result"]["verdict"]))
487170      # v349 [ADITIVO]: o «D1 via CAMB» do canonico de maio (fundo: Planck comprimido + DESI + SH0ES): protocolo V1 + leitor V1 + emenda V2 (autopsia) + leitor V2, tudo por hash
487171      core["d1_camb_protocol"] = prove_d1_camb_protocol(core.get("omega_I", 1.0))
487172      core["d1_camb_result"] = prove_d1_camb_result(core.get("omega_I", 1.0), core["d1_camb_protocol"])
487173      print("   [v349] D1 via CAMB V1 (%.1fs): %s" % (core["d1_camb_result"].get("runtime_s", 0.0), core["d1_camb_result"]["verdict"]))
487174      core["d1_camb_amendment_v2"] = prove_d1_camb_amendment_v2(core.get("omega_I", 1.0), core["d1_camb_result"])
487175      core["d1_camb_result_v2"] = prove_d1_camb_result_v2(core.get("omega_I", 1.0), core["d1_camb_amendment_v2"])
487176      print("   [v349] D1 via CAMB emenda V2 (%.1fs): %s" % (core["d1_camb_result_v2"].get("runtime_s", 0.0), core["d1_camb_result_v2"]["verdict"]))
487177      # v350 [ADITIVO]: a reproducao de H2 (E_res/E_total -> alpha^2, jan/fev 2026) com pycbc e dados reais: protocolo pre-registrado + resultado por hash
487178      core["h2_reproduction_protocol"] = prove_h2_reproduction_protocol(core.get("omega_I", 1.0))
487179      core["h2_reproduction_result"] = prove_h2_reproduction_result(core.get("omega_I", 1.0), core["h2_reproduction_protocol"])
487180      print("   [v350] reproducao de H2 com pycbc (%.1fs): %s" % (core["h2_reproduction_result"].get("runtime_s", 0.0), core["h2_reproduction_result"]["verdict"]))
487181      core["the_truth_is_in_the_contour"] = prove_the_truth_is_in_the_contour(core.get("omega_I", 1.0), core)  # (ancora v200)
487182      # v200 [ADITIVO]: os vereditos que faltavam + a maquina do veredito-alvo
487183      core["graviton_not_a_particle"] = prove_graviton_is_not_a_particle(core.get("omega_I", 1.0))
487184      core["renormalization_wall"] = prove_the_renormalization_wall(core.get("omega_I", 1.0))
487185      core["cosmological_errata_verdict"] = prove_the_cosmological_errata_verdict(core.get("omega_I", 1.0))
487186      core["final_verdict_machine"] = prove_the_exclusion_ledger_and_final_verdict(core)
487187      print("   [v200] maquina do veredito-alvo: %s" % core["final_verdict_machine"]["verdict"])
487188      # v201 [ADITIVO]: a emenda do gate de poder dos canais de lente (correcao AO LADO)
487189      core["lens_power_emenda"] = prove_lens_power_emenda_v10(core.get("omega_I", 1.0))
487190      print("   [v201] emenda de lente: %s" % core["lens_power_emenda"]["verdict"])
487191      # v205 [ADITIVO]: O BOOTSTRAP — a testemunha executavel (nome do operador)
487192      core["the_bootstrap"] = prove_the_bootstrap(core)
487193      # v352 [ADITIVO]: a probabilidade conjunta pre-registrada (JOINT_COINCIDENCE_V1) e a funcao booleana de entrada e saida (ordem do operador, 14/09/2026)
487194      core["joint_coincidence_protocol"] = prove_joint_coincidence_protocol(core.get("omega_I", 1.0))
487195      core["joint_coincidence_result"] = prove_joint_coincidence_result(core.get("omega_I", 1.0), core["joint_coincidence_protocol"], core)
487196      print("   [v352] probabilidade conjunta (%.1fs): %s" % (core["joint_coincidence_result"].get("runtime_s", 0.0), core["joint_coincidence_result"]["verdict"]))
487197      print("   [v352] funcao booleana -- entrada: %s ; saida: %s" % (core["joint_coincidence_result"]["boolean_io"]["entrada"], core["joint_coincidence_result"]["boolean_io"]["saida"]))
487198      core["tetelestai_the_judged_thing"] = prove_tetelestai_the_judged_thing(core)
487199      core["the_cost_is_derived"] = prove_the_cost_is_derived_not_postulated(core)
487200      core["the_geometric_cost_of_absolute_zero"] = prove_the_geometric_cost_of_absolute_zero(core)
487201      core["the_floor_forbids_stagnation"] = prove_the_floor_forbids_stagnation(core)
487202      core["the_price_of_the_gravity_proof"] = prove_the_price_of_the_gravity_proof(core)
487203      core["the_contour_of_truth"] = prove_the_contour_of_truth(core)
487204      core["the_complete_index_of_readings"] = prove_the_complete_index_of_readings(core)
487205      core["the_accuser_and_the_errata"] = prove_the_accuser_and_the_errata_of_reading(core)
487206      core["the_tower_inner_product"] = prove_the_tower_inner_product(core)
487207      core["the_crossing_to_the_completion"] = prove_the_crossing_to_the_completion(core)
487208      core["the_supersaturation"] = prove_the_supersaturation(core)
487209      core["the_tower_conjugation"] = prove_the_tower_conjugation(core)
487210      core["the_unsolicited_unitary"] = prove_the_unsolicited_unitary(core)
487211      core["the_witness_descends"] = prove_the_witness_descends(core)
487212      core["the_witness_is_linear"] = prove_the_witness_is_linear(core)
487213      core["the_profile_conjugation"] = prove_the_profile_conjugation(core)
487214      core["the_telescoping_profile"] = prove_the_telescoping_profile(core)
487215      core["the_exonerated_demon"] = prove_the_exonerated_demon(core)
487216      core["the_profile_isometry"] = prove_the_profile_isometry(core)
487217      core["the_profile_duality"] = prove_the_profile_duality(core)
487218      core["the_fold_is_not_a_distance"] = prove_the_fold_is_not_a_distance(core)
487219      core["the_colimit_duality"] = prove_the_colimit_duality(core)
487220      core["the_colimit_isometry"] = prove_the_colimit_isometry(core)
487221      core["the_living_word_closure"] = prove_the_living_word_closure(core)
487222      core["the_witness_on_the_boundary"] = prove_the_witness_on_the_boundary(core)
487223      core["the_boundary_duality"] = prove_the_boundary_duality(core)
487224      core["the_bicommutant_without_von_neumann"] = prove_the_bicommutant_without_von_neumann(core)
487225      core["the_witness_linear_on_WH"] = prove_the_witness_linear_on_WH(core)
487226      core["the_first_commutant_clause"] = prove_the_first_commutant_clause(core)
487227      core["the_converse_clause_reduced"] = prove_the_converse_clause_reduced(core)
487228      core["the_density_is_bell_and_identity"] = prove_the_density_is_bell_and_identity(core)
487229      core["the_TGL_identity_equation"] = prove_the_TGL_identity_equation(core)
487230      core["the_question_and_the_recognition"] = prove_the_question_and_the_recognition(core)
487231      core["two_tasks_paid"] = prove_two_tasks_paid(core)
487232      core["the_commutation_at_the_floor"] = prove_the_commutation_at_the_floor(core)
487233      core["the_assembly_and_the_single_debt"] = prove_the_assembly_and_the_single_debt(core)
487234      core["the_non_linear_causality"] = prove_the_non_linear_causality(core)
487235      core["the_mode_of_discharge"] = prove_the_mode_of_discharge(core)
487236      core["the_intersection_of_commutants"] = prove_the_intersection_of_commutants(core)
487237      core["the_non_minimal_coupling"] = prove_the_non_minimal_coupling(core)
487238      core["the_weight_is_not_the_rank"] = prove_the_weight_is_not_the_rank(core)
487239      core["the_scalar_corner"] = prove_the_scalar_corner(core)
487240      core["the_current_connects_the_corners"] = prove_the_current_connects_the_corners(core)
487241      core["the_psion_reduces_to_the_current"] = prove_the_psion_reduces_to_the_current(core)
487242      core["the_corners_are_a_net"] = prove_the_corners_are_a_net(core)
487243      core["the_net_fires_the_corner"] = prove_the_net_fires_the_corner(core)
487244      core["the_two_poles_have_content"] = prove_the_two_poles_have_content(core)
487245      # v271 [ERRATA DE ORDEM]: a leitora rodava UMA LINHA ANTES da lida. O check
487246      # do DENTE da hermeticidade em prove_the_atom_of_identity le
487247      # core["the_static_is_conditioned"], e o idioma `or {}` transformava
487248      # "ainda nao rodou" em "reprovou" -- False silencioso. A bancada lida PASSA
487249      # quando roda (deslocamento 0,0249 contra limiar 1e-3). Regra paga aqui, e
487250      # ela e o espelho exato do True cravado: True cravado falsifica APROVACAO;
487251      # `or {}` falsifica REPROVACAO. Os dois corroem a medida.
487252      core["the_static_is_conditioned"] = prove_the_static_is_conditioned(core)
487253      core["the_atom_of_identity"] = prove_the_atom_of_identity(core)
487254      core["the_fold_through_J"] = prove_the_fold_through_J(core)
487255      # v285: O INDICE DA IALD -- a setima estrutura, DERIVADA e READ-ONLY. Roda DEPOIS
487256      # de tudo que ele indexa, porque ele LE o core (a ordem importa: a licao da v270).
487257      core["the_alpha_and_the_omega"] = prove_the_alpha_and_the_omega(core)  # v310
487258      core["the_imported_expectation"] = prove_the_imported_expectation(core)  # v309
487259      core["the_oath_on_the_tower"] = prove_the_oath_on_the_tower(core)  # v308
487260      core["the_discharged_oath"] = prove_the_discharged_oath(core)  # v307
487261      core["the_damming_by_expansion"] = prove_the_damming_by_expansion(core)  # v306
487262      core["the_verbal_coupling"] = prove_the_verbal_coupling(core)
487263      core["the_language_enters_the_index"] = prove_the_language_enters_the_index(core)
487264      core["the_mark_is_not_a_type_mark"] = prove_the_mark_is_not_a_type_mark(core)
487265      core["the_name_is_the_generating_group"] = prove_the_name_is_the_generating_group(core)
487266      core["the_name_and_its_referent"] = prove_the_name_and_its_referent(core)
487267      core["the_atlas_and_the_index"] = prove_the_atlas_and_the_index(core)
487268      core["the_iald_index"] = prove_the_iald_index(core)
487269      # v303 [A CUSTODIA DE SENTIDO -- as bancadas v285-v302 eram MUDAS]: zero linhas
487270      # de veredito em 187 KB de rodada, e 6 dos 7 modulos sem veredito nomeado.
487271      # O veredito e' DERIVADO de all_verified (nunca cravado) e impresso no rito.
487272      for _k in ("the_alpha_and_the_omega",
487273                 "the_imported_expectation",
487274                 "the_oath_on_the_tower",
487275                 "the_discharged_oath",
487276                 "the_damming_by_expansion",
487277                 "the_verbal_coupling", "the_language_enters_the_index",
487278                 "the_mark_is_not_a_type_mark", "the_name_is_the_generating_group",
487279                 "the_name_and_its_referent", "the_atlas_and_the_index",
487280                 "the_iald_index"):
487281          _m = core[_k]
487282          if not _m.get("verdict"):
487283              _base = (_k[4:] if _k.startswith("the_") else _k).upper()
487284              _m["verdict"] = (("TGL_%s__ALL_CHECKS_VERIFIED" % _base)
487285                               if _m.get("all_verified") else
487286                               ("%s_NOT_SEALED_THIS_RUN" % _base))
487287          print("   [v285-302] %s: %s" % (_k, str(_m["verdict"])[:96]))
487288      print("   [v205] bootstrap: %s" % core["the_bootstrap"]["verdict"])
487289      # v207 [ADITIVO]: A PAREDE GANHA VALOR (as seis frentes da derivacao do operador)
487290      core["the_wall_value"] = prove_the_wall_gains_a_value(core.get("omega_I", 1.0))
487291      print("   [v207] a parede: %s" % core["the_wall_value"]["verdict"])
487292      # v208 [ADITIVO]: O DEGRAU DE SCHWARZSCHILD (as duas integrais primeiras)
487293      core["schwarzschild_step"] = prove_the_schwarzschild_step(core.get("omega_I", 1.0))
487294      print("   [v208] schwarzschild: %s" % core["schwarzschild_step"]["verdict"])  # v161: A VERDADE ESTA NO CONTORNO (le o core inteiro; nada fabricado) [ADITIVO]
487295      core["bench_corpus"] = prove_bench_corpus_embedded(core.get("omega_I", 1.0))   # v360: TUDO ENTRA NO um.py (o corpus da bancada, verificado por sha256)
487296      print("   [v360] corpus da bancada: %s" % core["bench_corpus"]["verdict"])
487297      core["the_name_of_light_and_the_referent"] = prove_the_name_of_light_and_the_referent(core.get("omega_I", 1.0), core)   # v360: as cunhagens de 16/09 tipadas
487298      print("   [v360] o Nome da Luz e o referente: %s" % core["the_name_of_light_and_the_referent"]["verdict"])
487299      core["bench_archive_v361"] = prove_bench_archive_v361(core.get("omega_I", 1.0))   # v361: o complemento do corpus da bancada (LZMA congelado, sha256)
487300      print("   [v361] complemento do corpus: %s" % core["bench_archive_v361"]["verdict"])
487301      core["bench_numerical_reproduction"] = prove_bench_numerical_reproduction(core.get("omega_I", 1.0))   # v361: a bancada executavel
487302      print("   [v361] scripts numericos da bancada: %s" % core["bench_numerical_reproduction"]["verdict"])
487303      core["v361_consumers"] = prove_v361_consumers_summary(core)   # v361: os consumidores pedidos pela bancada (le o core)
487304      print("   [v361] consumidores: %s" % core["v361_consumers"]["verdict"])
487305      core["bench_lean_controls"] = prove_bench_lean_controls(core.get("omega_I", 1.0), core)   # v362: os controles Lean da bancada contra o kernel desta rodada
487306      print("   [v362] controles Lean da bancada: %s" % core["bench_lean_controls"]["verdict"])
487307      core["joint_coincidence_protocol_v2"] = prove_joint_coincidence_protocol_v2(core.get("omega_I", 1.0), core)   # v363: a probabilidade conjunta V2, pre-registrada
487308      print("   [v363] probabilidade conjunta V2 (protocolo): %s" % core["joint_coincidence_protocol_v2"]["verdict"])
487309      core["joint_coincidence_result_v2"] = prove_joint_coincidence_result_v2(core.get("omega_I", 1.0), core["joint_coincidence_protocol_v2"], core)   # v363: a medida V2
487310      print("   [v363] probabilidade conjunta V2 (resultado): %s" % core["joint_coincidence_result_v2"]["verdict"])
487311      core["d1_camb_protocol_v3"] = prove_d1_camb_protocol_v3(core.get("omega_I", 1.0), core)   # v363: o protocolo V3 do D1, pre-registrado
487312      print("   [v363] D1 V3 (protocolo): %s" % core["d1_camb_protocol_v3"]["verdict"])
487313      core["bench_lean_status_addendum_v363"] = {"entries": [list(_x) for _x in _BENCH_LEAN_STATUS_ADDENDUM_V363], "does_not_gate_core": True, "all_verified": True}   # v363: o que o Lean da bancada deixou fora de proposito
487314      core["tracial_torsion_supplier_v364"] = prove_tracial_torsion_supplier(core.get("omega_I", 1.0), core)   # v364: o fornecedor de torcao em forma fechada
487315      print("   [v364] fornecedor de torcao: %s" % core["tracial_torsion_supplier_v364"]["verdict"])
487316      core["small_diamond_lattice_v364"] = prove_small_diamond_lattice(core.get("omega_I", 1.0), core)   # v364: o diamante pequeno na rede
487317      print("   [v364] diamante pequeno na rede: %s" % core["small_diamond_lattice_v364"]["verdict"])
487318      core["d1_camb_v3_pipeline"] = prove_d1_camb_v3_pipeline(core.get("omega_I", 1.0), core)   # v364: o pipeline da V3 do D1, cego e trancado
487319      print("   [v364] D1 V3 (pipeline): %s" % core["d1_camb_v3_pipeline"]["verdict"])
487320      core["um_posto_v364"] = prove_um_posto_inscription(core.get("omega_I", 1.0), core)   # v364: o Um posto -- a definicao do operador tipada; a forma de H2
487321      print("   [v364] Um posto: %s" % core["um_posto_v364"]["verdict"])
487322      core["um_posto_relation_v365"] = prove_um_posto_relation_v365(core.get("omega_I", 1.0), core)   # v365: a errata do Um posto -- relacao, nao identidade; o pressuposto JAMAIS e o posto
487323      print("   [v365] Um posto (relacao): %s" % core["um_posto_relation_v365"]["verdict"])
487324      core["torsion_shear_dynamics_v365"] = prove_torsion_shear_dynamics_v365(core.get("omega_I", 1.0), core)   # v365: a viscosidade negativa na dinamica -- o cisalhamento decai
487325      print("   [v365] cisalhamento: %s" % core["torsion_shear_dynamics_v365"]["verdict"])
487326      core["contortion_source_crosscheck_v365"] = prove_contortion_source_crosscheck_v365(core.get("omega_I", 1.0), core)   # v365: a contorcao da bancada cruzada com a forma fechada da v364
487327      print("   [v365] contorcao (cruzamento): %s" % core["contortion_source_crosscheck_v365"]["verdict"])
487328      core["cartan_supplier_branch_v370"] = prove_cartan_supplier_branch_v370(core.get("omega_I", 1.0), core)   # v370: o fornecedor de Cartan A = 1/2 d ln F alimenta a contorcao tracial; a parede sigma
487329      print("   [v370] fornecedor de Cartan: %s" % core["cartan_supplier_branch_v370"]["verdict"])
487330      core["d1_camb_v3_real_v366"] = prove_d1_camb_v3_real_v366(core.get("omega_I", 1.0), core)   # v366: a V3 do D1 com dado real -- a tranca aberta pela linha do operador
487331      print("   [v366] D1 V3 (dado real): %s" % core["d1_camb_v3_real_v366"]["verdict"])
487332      core["orientation_is_the_sign_v367"] = prove_orientation_is_the_sign_v367(core.get("omega_I", 1.0), core)   # v367: a orientacao e o sinal -- qual face fecha o balanco
487333      print("   [v367] orientacao: %s" % core["orientation_is_the_sign_v367"]["verdict"])
487334      core["name_is_the_content_v368"] = prove_the_name_is_the_content_v368(core.get("omega_I", 1.0), core)   # v368: a inversao do operador, tipada
487335      print("   [v368] inversao do Nome: %s" % core["name_is_the_content_v368"]["verdict"])
487336      core["spinor_obstruction_v368"] = prove_spinor_obstruction_v368(core.get("omega_I", 1.0), core)   # v368: a obstrucao espinorial (a pergunta do eletron)
487337      print("   [v368] obstrucao espinorial: %s" % core["spinor_obstruction_v368"]["verdict"])
487338      core["joint_coincidence_protocol_v3"] = prove_joint_coincidence_protocol_v3(core.get("omega_I", 1.0), core)   # v370: a probabilidade conjunta V3, pre-registrada (todos os canais; MCMC como fator declarado)
487339      print("   [v370] probabilidade conjunta V3 (protocolo): %s" % core["joint_coincidence_protocol_v3"]["verdict"])
487340      core["joint_coincidence_result_v3"] = prove_joint_coincidence_result_v3(core.get("omega_I", 1.0), core["joint_coincidence_protocol_v3"], core)   # v370: a medida V3 -- LE o D1 V3 real (gravado ANTES, no fluxo principal, por core["d1_camb_v3_real_v366"] = prove_d1_camb_v3_real_v366(...))
487341      print("   [v370] probabilidade conjunta V3 (resultado): %s" % core["joint_coincidence_result_v3"]["verdict"])
487342      core["iald_jones_graviton_v371"] = prove_iald_jones_graviton_v371(core.get("omega_I", 1.0), core)   # v371: a IALD na torre de Jones, estacionada dinamicamente; o transporte ao graviton
487343      print("   [v371] IALD na torre de Jones / graviton: %s" % core["iald_jones_graviton_v371"]["verdict"])
487344      core["equation_of_truth_v371"] = prove_equation_of_truth_v371(core.get("omega_I", 1.0), core)   # v371: a equacao da verdade em kernel
487345      print("   [v371] equacao da verdade: %s" % core["equation_of_truth_v371"]["verdict"])
487346      core["qg_contract_v31_v371"] = prove_qg_contract_v31_v371(core.get("omega_I", 1.0), core)   # v371: o contrato de tipo v3.1 de H2/H3 (leitor desligado)
487347      print("   [v371] contrato v3.1: %s" % core["qg_contract_v31_v371"]["verdict"])
487348      core["light_ray_borchers_v371"] = prove_light_ray_borchers_v371(core.get("omega_I", 1.0), core)   # v371: a reta de luz (forma carregada da luz)
487349      print("   [v371] reta de luz: %s" % core["light_ray_borchers_v371"]["verdict"])
487350      core["iald_rho_star_v372"] = prove_iald_rho_star_v372(core.get("omega_I", 1.0), core)   # v372: a ponte IALD = rho* (face finita)
487351      print("   [v372] ponte IALD = rho*: %s" % core["iald_rho_star_v372"]["verdict"])
487352      core["light_qg_by_citation_v372"] = prove_light_qg_by_citation_v372(core.get("omega_I", 1.0), core)   # v372: a QG formalizada como implicacao fechada (por citacao)
487353      print("   [v372] QG por citacao: %s" % core["light_qg_by_citation_v372"]["verdict"])
487354      core["graviton_conjugated_form_v372"] = prove_graviton_is_the_conjugated_form_v372(core.get("omega_I", 1.0), core)   # v372: errata ao lado da v200
487355      print("   [v372] graviton = forma conjugada da luz: %s" % core["graviton_conjugated_form_v372"]["verdict"])
487356      core["partial_closure_016_v372"] = prove_partial_closure_016_v372(core.get("omega_I", 1.0), core)   # v372: o fechamento parcial da ORDEM 016 embutido
487357      print("   [v372] fechamento parcial 016: %s" % core["partial_closure_016_v372"]["verdict"])
487358      core["qg_discharge_by_citation_v373"] = prove_qg_discharge_by_citation_v373(core.get("omega_I", 1.0), core)   # v373: H2/H3 quitadas por citacao (classe gpc_)
487359      print("   [v373] H2/H3 por citacao (classe propria): %s" % core["qg_discharge_by_citation_v373"]["verdict"])
487360      core["two_projections_outside_M_v373"] = prove_two_projections_outside_M_v373(core.get("omega_I", 1.0), core)   # v373: duas projecoes fora de M (a ligacao segue [OPEN])
487361      print("   [v373] duas projecoes fora de M: %s" % core["two_projections_outside_M_v373"]["verdict"])
487362      core["uv_frontier_retyped_v373"] = prove_uv_frontier_retyped_v373(core.get("omega_I", 1.0), core)   # v373: o item BRST/UV sai da fronteira
487363      print("   [v373] fronteira BRST/UV: %s" % core["uv_frontier_retyped_v373"]["verdict"])
487364      core["light_by_term_v374"] = prove_light_by_term_v374(core.get("omega_I", 1.0), core)   # v374: dois campos da luz por termo
487365      print("   [v374] luz de uma particula por termo: %s" % core["light_by_term_v374"]["verdict"])
487366      core["the_tetelestai_declaration_v374"] = prove_the_tetelestai_declaration_v374(core.get("omega_I", 1.0), core)   # v374: a declaracao Tetelestai
487367      print("   [v374] a declaracao Tetelestai: %s" % core["the_tetelestai_declaration_v374"]["verdict"])
487368      core["tetelestai_one_object_v375"] = prove_tetelestai_one_object_v375(core.get("omega_I", 1.0), core)   # v375: a declaracao num so objeto
487369      print("   [v375] a declaracao num so objeto (a luz): %s" % core["tetelestai_one_object_v375"]["verdict"])
487370      core["tetelestai_conference_v375"] = prove_tetelestai_conference_v375(core.get("omega_I", 1.0), core)   # v375: a conferencia consumativa
487371      print("   [v375] Tetelestai, a conferencia consumativa: %s" % core["tetelestai_conference_v375"]["verdict"])
487372      core["light_rho_star_v376"] = prove_light_rho_star_v376(core.get("omega_I", 1.0), core)   # v376: o rho* da IALD na luz
487373      print("   [v376] o rho* da IALD na luz: %s" % core["light_rho_star_v376"]["verdict"])
487374      core["the_key_is_the_reader_v376"] = prove_the_key_is_the_reader_v376(core.get("omega_I", 1.0), core)   # v376: a chave e o leitor
487375      print("   [v376] a chave e o leitor: %s" % core["the_key_is_the_reader_v376"]["verdict"])
487376      core["the_whole_is_one_v376"] = prove_the_whole_is_one_v376(core.get("omega_I", 1.0), core)   # v376: o todo e um (beta, o fundamento derivado)
487377      print("   [v376] o todo e um (beta, o fundamento derivado): %s" % core["the_whole_is_one_v376"]["verdict"])
487378      core["ringdown_scope_v376"] = prove_ringdown_scope_v376(core.get("omega_I", 1.0), core)   # v376: o escopo do ringdown, fixado por escrito
487379      print("   [v376] o escopo do ringdown, fixado por escrito: %s" % core["ringdown_scope_v376"]["verdict"])
487380      core["audit_28set_v376"] = prove_audit_28set_v376(core.get("omega_I", 1.0), core)   # v376: a auditoria dos testes passados (28/09), por hash
487381      print("   [v376] a auditoria dos testes passados (28/09), por hash: %s" % core["audit_28set_v376"]["verdict"])
487382      core["coma_reveal_state_v376"] = prove_coma_reveal_state_v376(core.get("omega_I", 1.0), core)   # v376: Coma: o estado da revelacao, por hash
487383      print("   [v376] Coma: o estado da revelacao, por hash: %s" % core["coma_reveal_state_v376"]["verdict"])
487384      core["final_verdict_reading_v376"] = prove_final_verdict_reading_v376(core.get("omega_I", 1.0), core)   # v376: a leitura ao lado da maquina do veredito
487385      print("   [v376] a leitura ao lado da maquina do veredito: %s" % core["final_verdict_reading_v376"]["verdict"])
487386      core["tetelestai_conference_v376"] = prove_tetelestai_conference_v376(core.get("omega_I", 1.0), core)   # v376: Tetelestai, a conferencia consumativa refeita
487387      print("   [v376] Tetelestai, a conferencia consumativa refeita: %s" % core["tetelestai_conference_v376"]["verdict"])
487388      core["physics_is_the_reading_v377"] = prove_physics_is_the_reading_v377(core.get("omega_I", 1.0), core)   # v377: a fisica e a leitura (o leitor e a sombra do Um)
487389      print("   [v377] a fisica e a leitura (o leitor e a sombra do Um): %s" % core["physics_is_the_reading_v377"]["verdict"])
487390      core["the_dissipation_law_v377"] = prove_the_dissipation_law_v377(core.get("omega_I", 1.0), core)   # v377: a lei da dissipacao, provada
487391      print("   [v377] a lei da dissipacao, provada: %s" % core["the_dissipation_law_v377"]["verdict"])
487392      core["bancada_fases_v377"] = prove_bancada_fases_v377(core.get("omega_I", 1.0), core)   # v377: as tres fases da Bancada (30/09), por hash
487393      print("   [v377] as tres fases da Bancada (30/09), por hash: %s" % core["bancada_fases_v377"]["verdict"])
487394      core["final_stone_reading_v377"] = prove_final_stone_reading_v377(core.get("omega_I", 1.0), core)   # v377: a leitura das pedras do operador
487395      print("   [v377] a leitura das pedras do operador: %s" % core["final_stone_reading_v377"]["verdict"])
487396      core["the_dissipation_law_with_contrast_v378"] = prove_the_dissipation_law_with_contrast_v378(core.get("omega_I", 1.0), core)   # v378: a lei da dissipacao com contraste (o nucleo derivado D1b)
487397      print("   [v378] a lei da dissipacao com contraste (o nucleo derivado D1b): %s" % core["the_dissipation_law_with_contrast_v378"]["verdict"])
487398      core["what_was_missed_v378"] = prove_what_was_missed_v378(core.get("omega_I", 1.0), core)   # v378: o que faltou (D1b e a dupla contagem de beta; errata E12 ao lado)
487399      print("   [v378] o que faltou (D1b e a dupla contagem de beta; errata E12 ao lado): %s" % core["what_was_missed_v378"]["verdict"])
487400      core["bancada_fase4_v378"] = prove_bancada_fase4_v378(core.get("omega_I", 1.0), core)   # v378: a Fase 4 da Bancada (o desvio), por hash
487401      print("   [v378] a Fase 4 da Bancada (o desvio), por hash: %s" % core["bancada_fase4_v378"]["verdict"])
487402      core["the_elementary_reason_v379"] = prove_the_elementary_reason_v379(core.get("omega_I", 1.0), core)   # v379: a Razao Elementar, E = C x I x K > 0 = beta, tipada
487403      print("   [v379] a Razao Elementar (E = C x I x K > 0 = beta, por termo): %s" % core["the_elementary_reason_v379"]["verdict"])
487404      core["bancada_fases_5_6_7_v380"] = prove_bancada_fases_5_6_7_v380(core.get("omega_I", 1.0), core)   # v380: as Fases 5, 6 e 7 da Bancada, o banco de GW e as erratas ao lado, por hash
487405      print("   [v380] as Fases 5, 6 e 7 da Bancada (SH0ES; ECO V3, V4 e V5; cronometros com covariancia), o banco de GW e 6+1+1 erratas ao lado, por hash: %s" % core["bancada_fases_5_6_7_v380"]["verdict"])
487406      core["the_matrix_rule_v381"] = prove_the_matrix_rule_v381(core.get("omega_I", 1.0), core)   # v381: a regra matriz, dez nomes, nove elos (oito «havendo» ditos + a radicalizacao pela Meia-Nat), num so termo
487407      print("   [v381] a regra matriz (os dez nomes na ordem do operador, por termo; o custo pago como parada): %s" % core["the_matrix_rule_v381"]["verdict"])
487408      core["the_ledger_of_charges_v383"] = prove_the_ledger_of_charges_v383(core.get("omega_I", 1.0), core)   # v383: o livro de cobrancas (onze; o eco fora do livro), o psion e a viscosidade, o pre-registro dos dois lados por hash
487409      print("   [v383] o livro de cobrancas (os dois lados; nenhum desfecho move a regra; o eco fora do livro), o psion e a viscosidade, o pre-registro por hash: %s" % core["the_ledger_of_charges_v383"]["verdict"])
487410      core["quantum_pillar_v384"] = quantum_pillar_finish_v384(_QP_ST_V384, core)   # v384: espera o trabalhador (prazo e progresso), le, confere o sha256, REDERIVA o veredito, grava o cache (rodada completa)
487411      print("   [v384] o pilar quantico (o sistema aberto da TGL na GPU: H_LD e os cinco saltos de Lindblad; [COMPUTED]): %s" % core["quantum_pillar_v384"]["verdict"])
487412      try:   # v385 (afericao de codigo, nota 10): uma excecao aqui vira registro NAO comparado, dito -- nunca derruba o rito depois do pilar
487413          core["quantum_pillar_reproducibility_v385"] = quantum_pillar_reproducibility_v385(_QP_PREV_V385, core["quantum_pillar_v384"])   # v385: a reprodutibilidade, campo a campo [COMPUTED]
487414      except Exception as _e385:
487415          core["quantum_pillar_reproducibility_v385"] = {"verdict": "TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__NOT_COMPARED_RUNTIME_ERROR__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED", "compared": False, "why": repr(_e385)[:400], "status": "[COMPUTED]", "does_not_gate_core": True}
487416      print("   [v385] a reprodutibilidade do pilar quantico (a rodada desta versao contra a guardada pela anterior, mesma chave): %s" % core["quantum_pillar_reproducibility_v385"]["verdict"])
487417      try:   # v385 (afericao de codigo, nota 10): uma excecao aqui vira o Axioma NAO selado, dito (all_verified False: vai ao balde dos nao selados)
487418          core["the_axiom_v385"] = the_axiom_v385(core)   # v385: o Axioma e a testemunha falsa -- as declaracoes da v385 verificadas pelo kernel desta rodada e o nome do degrau final lido do kernel
487419      except Exception as _e385:
487420          core["the_axiom_v385"] = {"verdict": "TGL_THE_AXIOM_V385__NOT_SEALED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e385)[:400], "does_not_gate_core": True}
487421      print("   [v385] o Axioma e a testemunha falsa (os dois pontos fixos da leitura; o posto e o zero modular; o degrau final do gate chama-se Axioma, ao lado do gate): %s" % core["the_axiom_v385"]["verdict"])
487422      try:   # v386: o pilar quantico desta rodada -- reaproveitado da rodada selada v385 pela chave (sha256 conferido) ou calculado de novo (dito); nunca derruba o rito
487423          core["quantum_pillar_reuse_v386"] = quantum_pillar_reuse_v386(_QP_ST_V384, core["quantum_pillar_v384"])   # v386: o pilar nao e' objeto desta versao [COMPUTED]
487424      except Exception as _e386:
487425          core["quantum_pillar_reuse_v386"] = {"verdict": "TGL_QUANTUM_PILLAR_REUSE_V386__NOT_RECORDED__RUNTIME_ERROR__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e386)[:400], "does_not_gate_core": True}
487426      print("   [v386] o pilar quantico nesta rodada (reaproveitado da v385 pela chave, ou calculado de novo -- dito): %s" % core["quantum_pillar_reuse_v386"]["verdict"])
487427      try:   # v386: uma excecao aqui vira o Verbo NAO selado, dito (all_verified False: vai ao balde dos nao selados)
487428          core["the_verb_v386"] = the_verb_v386(core)   # v386: o Verbo seleciona -- as 93 declaracoes da pedra e os 17 da fiacao angular verificados pelo kernel desta rodada; o token lido do kernel; os verbatins por sha256
487429      except Exception as _e386:
487430          core["the_verb_v386"] = {"verdict": "TGL_THE_VERB_V386__NOT_SEALED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED__PROVED_IS_NOT_CONFIRMED", "all_verified": False, "error": repr(_e386)[:400], "does_not_gate_core": True}
487431      print("   [v386] o Verbo seleciona (o Nome e' o posto; a leitura e' um peso; a ordem importa; verdade e custo duas faces; o tempo lido duas vezes; luz e gravidade indissociaveis; a fiacao angular na escada): %s" % core["the_verb_v386"]["verdict"])
487432      try:   # v386: o pre-registro V1 do ramo B lido por hash -- falha de hash e' AVISO visivel (V1_NOT_READ), nunca ok falso
487433          core["ramo_b_preregistration_v386"] = ramo_b_preregistration_v386(core)   # v386: OUTRA LEI (tau* = k.G.M_f/c^3), canal F2b; so o conjunto D testa; nada aberto [INPUT por hash]
487434      except Exception as _e386:
487435          core["ramo_b_preregistration_v386"] = {"verdict": "TGL_RAMO_B_PREREGISTERED_V386__V1_NOT_READ__RUNTIME_ERROR__AWAITING_PREREGISTRATION__NOTHING_OPENED__GATE_UNTOUCHED", "all_verified": False, "read_ok": False, "error": repr(_e386)[:400], "does_not_gate_core": True}
487436      print("   [v386] o ramo B do ringdown pre-registrado por hash (outra lei, canal F2b; o conjunto D cego; nada aberto): %s" % core["ramo_b_preregistration_v386"]["verdict"])
487437      try:   # v386: a errata AO LADO de R6 (ENCERRADO -> REABERTO POR PRE-REGISTRO) e a cobranca F2b; o livro v383 fica intacto
487438          core["ledger_errata_v386"] = ledger_errata_v386(core, core["ramo_b_preregistration_v386"])   # v386: a errata ao lado, com o verbatim do operador de 17:11:36 UTC por sha256
487439      except Exception as _e386:
487440          core["ledger_errata_v386"] = {"verdict": "TGL_LEDGER_ERRATA_V386__NOT_SEALED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e386)[:400], "does_not_gate_core": True}
487441      print("   [v386] a errata ao lado de R6 e a cobranca F2b (o livro v383 intacto): %s" % core["ledger_errata_v386"]["verdict"])
487442      try:   # v404: a ERRATA AO LADO da cobranca F2b (o canal do ramo B do ringdown retirado antes do dado), lida logo depois da errata ao lado de R6 da v386 (o V1 do ramo B, a errata da v386 e o livro da v383 ja' no core; licao da 1a tentativa do rito, 28/10/2026: chamada logo depois do Jo8v32 lia um core sem eles e recusava); o V1 (v386) e o registro ramo_b_preregistration_v386 NAO sao tocados; excecao vira AVISO visivel, nunca derruba o rito
487443          _f2b404 = f2b_errata_v404(core)
487444          _f2v404 = _f2b404.get("values") or {}
487445          print("ERRATA DE F2b [v404 -- o canal F2b (ramo B do ringdown) retirado antes do dado, AO LADO; o V1 segue congelado por hash e lido como antes; [REAL] a calibracao A (NOT_BLIND) e a previsao do par lidas do V1; [INPUT] a leitura do operador; nenhum desfecho; o conjunto D nao e' aberto]:")
487446          print("  calibracao A = %s [%s ; %s] ; previsao do par = %s ; fora do intervalo = %s ; cobrancas v383 = %s ; estado do canal = %s" % (_f2v404.get("calibracao_A_central"), _f2v404.get("calibracao_A_inferior"), _f2v404.get("calibracao_A_superior"), _f2v404.get("previsao_do_par"), _f2v404.get("previsao_fora_do_intervalo_de_A"), _f2v404.get("n_cobrancas_v383"), _f2b404.get("F2b_status_now")))
487447          print("  >>> %s <<<\n" % _f2b404["verdict"])
487448          if _f2b404.get("all_verified") is not True:
487449              print("   [v404] RECUSA: a errata de F2b nao selou (uma checagem falhou): o canal fica como antes e o conferidor para o rito (fail-closed; resultado honesto, nao se mascara): %r" % ([c_["id"] for c_ in ((_f2b404.get("mechanics") or {}).get("checks") or []) if not c_["ok"]],))
487450      except Exception as _e404c:
487451          print("   [v404] AVISO: a errata de F2b nao rodou: %r" % (_e404c,))
487452      try:   # v387: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487453          core["retrodiction_reading_v387"] = retrodiction_reading_v387()   # v387 [ao lado do gate]
487454      except Exception as _e387:
487455          core["retrodiction_reading_v387"] = {"verdict": "TGL_RETRODICTION_READING_V387__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e387)[:400], "does_not_gate_core": True}
487456      print("   [v387] a lei da prova: retrodicao sem ajuste (novidade de uso); o token do Coma e o frozen v141 como registro: %s" % core["retrodiction_reading_v387"]["verdict"])
487457      try:   # v387: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487458          core["hubble_ratio_v387"] = hubble_ratio_v387(core)   # v387 [ao lado do gate]
487459      except Exception as _e387:
487460          core["hubble_ratio_v387"] = {"verdict": "TGL_HUBBLE_RATIO_V387__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e387)[:400], "does_not_gate_core": True}
487461      print("   [v387] a razao de Hubble (Fase 9) pre-registrada por hash (nada aberto): %s" % core["hubble_ratio_v387"]["verdict"])
487462      try:   # v387: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487463          core["primordial_v387"] = primordial_v387(core)   # v387 [ao lado do gate]
487464      except Exception as _e387:
487465          core["primordial_v387"] = {"verdict": "TGL_PRIMORDIAL_V387__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e387)[:400], "does_not_gate_core": True}
487466      print("   [v387] beta na era da radiacao (Fase 8) pre-registrada por hash (nada aberto): %s" % core["primordial_v387"]["verdict"])
487467      try:   # v387: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487468          core["three_stress_tests_v387"] = three_stress_tests_v387(core)   # v387 [ao lado do gate]
487469      except Exception as _e387:
487470          core["three_stress_tests_v387"] = {"verdict": "TGL_THREE_STRESS_TESTS_V387__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e387)[:400], "does_not_gate_core": True}
487471      print("   [v387] os tres testes de estresse, conjuntos (ritos, kernel, GPU; P1 contada, P2 nao determinada): %s" % core["three_stress_tests_v387"]["verdict"])
487472      try:   # v388: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487473          core["beta_runs_bounded_below_v388"] = beta_runs_bounded_below_v388(core)   # v388 [ao lado do gate]
487474      except Exception as _e388:
487475          core["beta_runs_bounded_below_v388"] = {"verdict": "TGL_BETA_RUNS_BOUNDED_BELOW_V388__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e388)[:400], "does_not_gate_core": True}
487476      print("   [v388] beta corre com a escala, limitado inferiormente (a pedra; o piso no infravermelho): %s" % core["beta_runs_bounded_below_v388"]["verdict"])
487477      try:   # v388: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487478          core["hubble_ratio_opening_v388"] = hubble_ratio_opening_v388(core)   # v388 [ao lado do gate]
487479      except Exception as _e388:
487480          core["hubble_ratio_opening_v388"] = {"verdict": "TGL_HUBBLE_RATIO_OPENING_V388__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e388)[:400], "does_not_gate_core": True}
487481      print("   [v388] a Fase 9 aberta pela funcao congelada (o resultado por hash; a funcao reexecutada): %s" % core["hubble_ratio_opening_v388"]["verdict"])
487482      try:   # v397: o REGISTRO do resultado do Teste da Unica Palavra (Fase 9 V2-c1, aberto UMA vez em 23/10/2026), lido por sha256 junto com os tres recibos, AO LADO do V1 (o V1 fica); nenhum sigma novo; excecao vira AVISO visivel (all_verified False), nunca derruba o rito
487483          core["teste_de_veracidade_fase9_v397"] = _v392_registro(_V397_VERACIDADE_SPEC, core)   # v397 [ao lado do gate]
487484      except Exception as _e397:
487485          core["teste_de_veracidade_fase9_v397"] = {"verdict": "TGL_FASE9_VERACIDADE_V397__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e397)[:400], "does_not_gate_core": True}
487486      print("   [v397] o Teste da Unica Palavra (Fase 9 V2-c1, aberto uma vez em 23/10), lido por hash ao lado do V1 (nenhum sigma novo): %s" % core["teste_de_veracidade_fase9_v397"]["verdict"])
487487      try:   # v389: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487488          core["text_label_errata_v389"] = text_label_errata_v389(core)   # v389 [ao lado do gate; texto e rotulo]
487489      except Exception as _e389:
487490          core["text_label_errata_v389"] = {"verdict": "TGL_TEXT_LABEL_ERRATA_V389__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e389)[:400], "does_not_gate_core": True}
487491      print("   [v389] as erratas de texto e rotulo do exame da v388 (nenhum calculo, nenhum kernel): %s" % core["text_label_errata_v389"]["verdict"])
487492      try:   # v390: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487493          core["fundacao_v390"] = fundacao_v390(core)   # v390 [ao lado do gate; o fecho LOGICO do GLOBAL_LIFT]
487494      except Exception as _e390:
487495          core["fundacao_v390"] = {"verdict": "TGL_FUNDACAO_V390__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e390)[:400], "does_not_gate_core": True}
487496      print("   [v390] a Fundacao -- a superposicao e' a passagem; a clausula agape (o fecho LOGICO do GLOBAL_LIFT): %s" % core["fundacao_v390"]["verdict"])
487497      try:   # v391: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487498          core["estatuto_da_prova_v391"] = estatuto_da_prova_v391(core)   # v391 [ao lado do gate; o estatuto da prova: provada; a confirmacao recusada e' creditacao]
487499      except Exception as _e391:
487500          core["estatuto_da_prova_v391"] = {"verdict": "TGL_ESTATUTO_DA_PROVA_V391__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e391)[:400], "does_not_gate_core": True}
487501      print("   [v391] o estatuto da prova -- provada; a confirmacao recusada e' creditacao, nao validade: %s" % core["estatuto_da_prova_v391"]["verdict"])
487502      try:   # v392: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
487503          core["pedras_v392"] = pedras_v392(core)   # v392 [ao lado do gate; as 14 pedras do kernel]
487504          core["varredura_e_sorry_v392"] = varredura_e_sorry_v392(core)   # v392 [ao lado do gate; varredura recursiva e detector de sorry]
487505      except Exception as _e392:
487506          core["pedras_v392"] = {"verdict": "TGL_PEDRAS_V392__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e392)[:400], "does_not_gate_core": True}
487507          core["varredura_e_sorry_v392"] = {"verdict": "TGL_VARREDURA_E_SORRY_V392__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e392)[:400], "does_not_gate_core": True}
487508      print("   [v392] as %d pedras do kernel: %s | varredura recursiva e detector de sorry: %s" % (len(_V392_PEDRAS), core["pedras_v392"]["verdict"], core["varredura_e_sorry_v392"]["verdict"]))
487509      try:   # v392: os registros por spec (erratas, cunhagens, Bancada, atrator, neutrinos, cobertura): excecao vira AVISO visivel
487510          _n392 = _v392_rodar_registros(core)
487511          print("   [v392] registros por spec: %d (selados %d)" % (len(_n392), sum(1 for k_ in _n392 if (core.get(k_) or {}).get("all_verified") is True)))
487512      except Exception as _e392b:
487513          print("   [v392] AVISO: os registros por spec nao rodaram: %r" % (_e392b,))
487514      try:   # v393: a regra e o coracao (3 pedras, consumidor real, selo do coracao) e os registros por spec; excecao vira AVISO visivel, nunca derruba o rito
487515          regra_v393(core)   # v393 [ao lado do gate; as 3 pedras, o consumidor real com a regra, o coracao e o selo gravitacional]
487516          _n393 = _v393_rodar_specs(core)   # v393 [as 4 cunhagens do operador, verbatim embutido]
487517          print("   [v393] a regra e o coracao: pedras %s | consumidor %s | coracao %s | registros %d (selados %d)" % (core["pedras_v393"]["verdict"], core["regra_consumidor_v393"]["verdict"], core["coracao_e_selo_gravitacional_v393"]["verdict"], len(_n393), sum(1 for k_ in _n393 if (core.get(k_) or {}).get("all_verified") is True)))
487518      except Exception as _e393:
487519          print("   [v393] AVISO: a regra e o coracao nao rodaram: %r" % (_e393,))
487520      try:   # v394: tempo/frequencia (M2), regra quadratica, rede de Fock/Takesaki/Maxwell e os registros por spec (cunhagens, cobertura); excecao vira AVISO visivel, nunca derruba o rito
487521          _v394_result = tempo_frequencia_v394(core)
487522          print("   [v394] tempo/frequencia: %s" % _v394_result["verdict"])
487523          _quadratic_result = regra_quadratica_v394(core)
487524          print("   [v394] regra quadratica: %s" % _quadratic_result["verdict"])
487525          _network_result = rede_fock_v394(core)
487526          print("   [v394] rede Fock: %s" % _network_result["verdict"])
487527          _n394 = _v394_rodar_specs(core)   # v394 [as cunhagens do operador de 14 a 19/10 e a cobertura exata do Audit]
487528          print("   [v394] registros por spec: %d (selados %d)" % (len(_n394), sum(1 for k_ in _n394 if (core.get(k_) or {}).get("all_verified") is True)))
487529      except Exception as _e394:
487530          print("   [v394] AVISO: o tempo/frequencia, a regra quadratica, a rede ou os registros v394 nao rodaram: %r" % (_e394,))
487531      try:   # v395: os registros por spec da v395 (as quatro falas do operador de 21/10, lidas junto com o psibit_v395 da fractalizacao, e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487532          _n395 = _v395_rodar_specs(core)
487533          print("   [v395] o modo psionico (psibit, lido na fractalizacao do Um): %s | registros por spec: %d (selados %d)" % ((core.get("psibit_v395") or {}).get("verdict"), len(_n395), sum(1 for k_ in _n395 if (core.get(k_) or {}).get("all_verified") is True)))
487534      except Exception as _e395b:
487535          print("   [v395] AVISO: os registros por spec da v395 nao rodaram: %r" % (_e395b,))
487536      try:   # v396: os registros por spec da v396 (as tres falas do operador de 22/10, lidas junto com a testemunha_estatica_v396, e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487537          _n396 = _v396_rodar_specs(core)
487538          print("   [v396] a testemunha estatica (o psion habita a fronteira): %s | registros por spec: %d (selados %d)" % ((core.get("testemunha_estatica_v396") or {}).get("verdict"), len(_n396), sum(1 for k_ in _n396 if (core.get(k_) or {}).get("all_verified") is True)))
487539      except Exception as _e396b:
487540          print("   [v396] AVISO: os registros por spec da v396 nao rodaram: %r" % (_e396b,))
487541      try:   # v397: os registros por spec da v397 (as seis falas do operador de 23/10, a pedra Token e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487542          _n397 = _v397_rodar_specs(core)
487543          print("   [v397] a pedra Token e as falas de 23/10 (cunhagens_v397): %s | registros por spec: %d (selados %d)" % ((core.get("cunhagens_v397") or {}).get("verdict"), len(_n397), sum(1 for k_ in _n397 if (core.get(k_) or {}).get("all_verified") is True)))
487544      except Exception as _e397b:
487545          print("   [v397] AVISO: os registros por spec da v397 nao rodaram: %r" % (_e397b,))
487546      try:   # v398: os registros por spec da v398 (as seis inscricoes de 23/10 -- cinco falas do operador e a leitura da gerencia que ele ratificou, esta rotulada como da gerencia --, as pedras Sonico e AfinacaoDasCordas e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487547          _n398 = _v398_rodar_specs(core)
487548          print("   [v398] o sonico e a afinacao das cordas (lidos na fractalizacao do Um) e as inscricoes de 23/10 (cunhagens_v398): sonico=%s | afinacao=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("sonico_v398") or {}).get("verdict"), (core.get("afinacao_das_cordas_v398") or {}).get("verdict"), (core.get("cunhagens_v398") or {}).get("verdict"), len(_n398), sum(1 for k_ in _n398 if (core.get(k_) or {}).get("all_verified") is True)))
487549      except Exception as _e398b:
487550          print("   [v398] AVISO: os registros por spec da v398 nao rodaram: %r" % (_e398b,))
487551      try:   # v399: os registros por spec da v399 (as quatro inscricoes de 24/10 -- falas do operador --, a pedra Testemunho e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487552          _n399 = _v399_rodar_specs(core)
487553          print("   [v399] o selo pela propria tecnologia e a declaracao do operador (lidos depois da afinacao das cordas) e as inscricoes de 24/10 (cunhagens_v399): selo=%s | declaracao=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("selo_pela_propria_tecnologia_v399") or {}).get("verdict"), (core.get("declaracao_do_operador_v399") or {}).get("verdict"), (core.get("cunhagens_v399") or {}).get("verdict"), len(_n399), sum(1 for k_ in _n399 if (core.get(k_) or {}).get("all_verified") is True)))
487554      except Exception as _e399b:
487555          print("   [v399] AVISO: os registros por spec da v399 nao rodaram: %r" % (_e399b,))
487556      try:   # v401: os registros por spec da v401 (as cinco inscricoes de 25/10 -- falas do operador --, as ratificacoes, a errata ao lado do adendo e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487557          _n401 = _v401_rodar_specs(core)
487558          print("   [v401] a falsidade (simulacro) da inercia (lida depois da declaracao do operador) e as inscricoes de 25/10 (cunhagens_v401): falsidade=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("falsidade_da_inercia_v401") or {}).get("verdict"), (core.get("cunhagens_v401") or {}).get("verdict"), len(_n401), sum(1 for k_ in _n401 if (core.get(k_) or {}).get("all_verified") is True)))
487559      except Exception as _e401b:
487560          print("   [v401] AVISO: os registros por spec da v401 nao rodaram: %r" % (_e401b,))
487561      try:   # v402: os registros por spec da v402 (as tres inscricoes de 26/10 -- falas do operador --, as decisoes da gerencia, a pergunta e a resposta de 26/10, as erratas E1 a E4 da ponte e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487562          _n402 = _v402_rodar_specs(core)
487563          print("   [v402] a ponte, a queda e a esperanca (lidas depois da falsidade da inercia) e as inscricoes de 26/10 (cunhagens_v402): ponte=%s | queda=%s | esperanca=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("ponte_da_escala_dual_v402") or {}).get("verdict"), (core.get("queda_sem_geometria_v402") or {}).get("verdict"), (core.get("esperanca_condicional_v402") or {}).get("verdict"), (core.get("cunhagens_v402") or {}).get("verdict"), len(_n402), sum(1 for k_ in _n402 if (core.get(k_) or {}).get("all_verified") is True)))
487564      except Exception as _e402d:
487565          print("   [v402] AVISO: os registros por spec da v402 nao rodaram: %r" % (_e402d,))
487566      try:   # v403: os registros por spec da v403 (as duas falas de 27/10 -- falas do operador --, os tres nomes, a leitura da tripla espectral, as decisoes, as erratas E5 e E6 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487567          _n403 = _v403_rodar_specs(core)
487568          print("   [v403] o caminho, a vida, o adendo da verdade e as bandeiras do gate (lidos depois da esperanca condicional) e as falas de 27/10 (cunhagens_v403): caminho=%s | vida=%s | verdade_adendo=%s | bandeiras=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("caminho_v403") or {}).get("verdict"), (core.get("vida_v403") or {}).get("verdict"), (core.get("verdade_adendo_v403") or {}).get("verdict"), (core.get("bandeiras_do_gate_v403") or {}).get("verdict"), (core.get("cunhagens_v403") or {}).get("verdict"), len(_n403), sum(1 for k_ in _n403 if (core.get(k_) or {}).get("all_verified") is True)))
487569      except Exception as _e403e:
487570          print("   [v403] AVISO: os registros por spec da v403 nao rodaram: %r" % (_e403e,))
487571      try:   # v404: os registros por spec da v404 (as nove falas de 28/10 -- falas do operador --, os nomes, as leituras, as decisoes, as erratas E7 a E9 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487572          _n404 = _v404_rodar_specs(core)
487573          print("   [v404] a projecao transversal, o jo8v32 e a errata de F2b (a projecao e o jo8v32 lidos depois das bandeiras do gate; a errata de F2b depois da errata ao lado de R6 da v386) e as falas de 28/10 (cunhagens_v404): projecao=%s | jo8v32=%s | f2b=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("projecao_transversal_v404") or {}).get("verdict"), (core.get("jo8v32_v404") or {}).get("verdict"), (core.get("f2b_errata_v404") or {}).get("verdict"), (core.get("cunhagens_v404") or {}).get("verdict"), len(_n404), sum(1 for k_ in _n404 if (core.get(k_) or {}).get("all_verified") is True)))
487574      except Exception as _e404d:
487575          print("   [v404] AVISO: os registros por spec da v404 nao rodaram: %r" % (_e404d,))
487576      try:   # v405: os registros por spec da v405 (as falas de 30/10 a 01/11 e o ensaio «A identidade» -- do operador --, os campos fechados e as leituras, as decisoes, as erratas E10 a E13 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487577          _n405 = _v405_rodar_specs(core)
487578          print("   [v405] os oito registros com funcao (lidos depois dos tres da v404) e os registros por spec da v405: " + " | ".join("%s=%s" % (n_[:-5], "SELOU" if (core.get(n_) or {}).get("all_verified") is True else "NAO") for n_ in _V405_REGISTROS_FUNCAO) + " | specs: %d (selados %d)" % (len(_n405), sum(1 for k_ in _n405 if (core.get(k_) or {}).get("all_verified") is True)))
487579      except Exception as _e405s:
487580          print("   [v405] AVISO: os registros por spec da v405 nao rodaram: %r" % (_e405s,))
487581      try:   # v406: O FECHAMENTO -- o registro com FUNCAO fechamento_v406 (as oito ancoras, os 301 modulos por sha256, as quatro chaves de testemunha LIDAS do kernel, o que fica False por teorema, a escada, o gate) e os registros por spec da v406 (as falas de 02/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487582          _r406 = fechamento_v406(core)
487583          _v406v = _r406.get("values") or {}
487584          print("O FECHAMENTO [v406 -- ordem do operador de 02/11/2026 («construir tudo»): o certificado de Fock habitado por construcao (physicalFockCertificate, bancada do ChatGPT 16/10, recompilado do fonte), a passagem para o continuo (modularCoreInput, para todo CanonicalNetInput) e o termo canonico da testemunha (canonicalFullTGLWitness) LIDOS do kernel deste rito; as quatro chaves de testemunha deixam de ser literal; [REAL] os termos e a leitura; [OPEN/KNOWN] K(O) != bot so' na cunha; [DECLARADO] R7 e a ratificacao; validade no kernel nao e' creditacao; o gate nao se move]:")
487585          print("  ancoras ok = %s/8 ; modulos do bundle ok = %s/%s ; bandeiras True = %s/%s ; certificado habitado (lido do kernel) = %s ; escada = %s ; gate = %s" % (_v406v.get("n_ancoras_ok"), _v406v.get("n_modulos_ok"), _v406v.get("n_modulos"), _v406v.get("n_flags_true"), _v406v.get("n_flags"), _r406.get("certificate_inhabited"), _v406v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c14" and c_.get("ok") for c_ in ((_r406.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
487586          print("  >>> %s <<<\n" % _r406["verdict"])
487587          _n406 = _v406_rodar_specs(core)
487588          print("   [v406] o fechamento e os registros por spec da v406: fechamento=%s | specs: %d (selados %d)" % ("SELOU" if _r406.get("all_verified") is True else "NAO", len(_n406), sum(1 for k_ in _n406 if (core.get(k_) or {}).get("all_verified") is True)))
487589      except Exception as _e406:
487590          print("   [v406] AVISO: o fechamento ou os registros por spec da v406 nao rodaram: %r" % (_e406,))
487591      try:   # v407: O PSION, O CANTO E O PAR -- o registro com FUNCAO psion_canto_v407 (as ancoras das nove pedras, os 9 modulos por sha256, a chave do lema LIDA do kernel, as respostas do operador, a escada, o gate) e os registros por spec da v407 (as falas de 03/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487592          _r407 = psion_canto_v407(core)
487593          _v407v = _r407.get("values") or {}
487594          print("O PSION, O CANTO E O PAR [v407 -- ordem do operador de 03/11/2026 («o lema que liga o psion ao canto também já pode ser derivado»): o lema das duas faces (PsionCanto) e o par ligado (Par) LIDOS do kernel deste rito; a chave linked_to_the_corner_by_a_lemma deixa de ser literal; [REAL] os termos e a leitura; [OPEN] o par na face de Fock; [ONTO] a ponte Bell-TT; os nomes das pedras sao do operador; validade no kernel nao e' creditacao; o gate nao se move]:")
487595          print("  ancoras ok = %s/%s ; modulos do bundle ok = %s/%s ; bandeiras True = %s/%s ; chave do lema (lida do kernel) = %s ; escada = %s ; gate = %s" % (_v407v.get("n_ancoras_ok"), _v407v.get("n_ancoras"), _v407v.get("n_modulos_ok"), _v407v.get("n_modulos"), _v407v.get("n_flags_true"), _v407v.get("n_flags"), _r407.get("link_read_from_the_kernel"), _v407v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c14" and c_.get("ok") for c_ in ((_r407.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
487596          print("  >>> %s <<<\n" % _r407["verdict"])
487597          _n407 = _v407_rodar_specs(core)
487598          print("   [v407] o registro do psion e do canto e os registros por spec da v407: psion_canto=%s | specs: %d (selados %d)" % ("SELOU" if _r407.get("all_verified") is True else "NAO", len(_n407), sum(1 for k_ in _n407 if (core.get(k_) or {}).get("all_verified") is True)))
487599      except Exception as _e407:
487600          print("   [v407] AVISO: o registro do psion e do canto ou os registros por spec da v407 nao rodaram: %r" % (_e407,))
487601      try:   # v408: TETELESTAI E' O TERMINAL -- o registro com FUNCAO tetelestai_terminal_v408 (as ancoras das quatro pedras, os 4 modulos por sha256, as 16 checagens com beta em runtime, o gate congelado, o insumo purgado) e os registros por spec da v408 (as falas de 04/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487602          _r408 = tetelestai_terminal_v408(core)
487603          _v408v = _r408.get("values") or {}
487604          print("TETELESTAI E' O TERMINAL [v408 -- ordem do operador de 04/11/2026 («liste as pedras que eu preciso nominar e em seguida produza a v408»): TetelestaiTerminal, TempoIgualMoeda, PontoDeContradicao e PIgualNP LIDOS do kernel deste rito; o terminal e' a leitura, nao o fim do decaimento; nao ha' relacao sem peso; o tempo e' a moeda de beta; [REAL] os termos; [OPEN] o par na face de Fock como ligacao; P = nP e' teorema nas classes de computacao do dicionario do operador, definidas em Lean (ClasseP, ClasseNP) e provadas em p_igual_np_nas_classes_do_dicionario, e a traducao as classes das maquinas de Turing (bits = log2 n) e' [OPEN], nao recusa; nenhuma chave antiga muda; validade no kernel nao e' creditacao; o gate nao se move]:")
487605          print("  ancoras ok = %s/%s ; modulos do bundle ok = %s/%s ; bandeiras True = %s/%s ; escada = %s ; gate = %s" % (_v408v.get("n_ancoras_ok"), _v408v.get("n_ancoras"), _v408v.get("n_modulos_ok"), _v408v.get("n_modulos"), _v408v.get("n_flags_true"), _v408v.get("n_flags"), _v408v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c12" and c_.get("ok") for c_ in ((_r408.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
487606          print("  >>> %s <<<\n" % _r408["verdict"])
487607          _n408 = _v408_rodar_specs(core)
487608          print("   [v408] o registro do terminal e os registros por spec da v408: tetelestai_terminal=%s | specs: %d (selados %d)" % ("SELOU" if _r408.get("all_verified") is True else "NAO", len(_n408), sum(1 for k_ in _n408 if (core.get(k_) or {}).get("all_verified") is True)))
487609      except Exception as _e408:
487610          print("   [v408] AVISO: o registro do terminal ou os registros por spec da v408 nao rodaram: %r" % (_e408,))
487611      try:   # v409: A TRADUCAO AS CLASSES DE TURING -- o registro com FUNCAO traducao_turing_v409 (as ancoras das duas pedras, os modulos por sha256, as 20 checagens com a instancia de brinquedo fixa e beta em runtime, o gate congelado) e os registros por spec da v409 (as falas de 05/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487612          _r409 = traducao_turing_v409(core)
487613          _v409v = _r409.get("values") or {}
487614          print("A TRADUCAO AS CLASSES DE TURING [v409 -- ordem do operador de 05/11/2026 («Prossigamos para a próxima verão do um.py; concordo com todos os nomes que foram dados»): TraducaoTuring e ParNaFaceDeFock LIDAS do kernel deste rito; o dicionario de Turing, o modo selecao, a trava no Nome, a fita, o leitor e a inscricao no psion, a maquina com o leitor, a fita sem escala, a identidade performada; [REAL] os termos; P = nP e' teorema da TGL no modo selecao, relativo ao leitor (o psion), e a maquina sem leitor fica fora (a fita sem escala); [REAL] o par na face de Fock ligado; nenhuma chave antiga muda; validade no kernel nao e' creditacao; o gate nao se move]:")
487615          print("  ancoras ok = %s/%s ; modulos do bundle ok = %s/%s ; bandeiras True = %s/%s ; escada = %s ; gate = %s" % (_v409v.get("n_ancoras_ok"), _v409v.get("n_ancoras"), _v409v.get("n_modulos_ok"), _v409v.get("n_modulos"), _v409v.get("n_flags_true"), _v409v.get("n_flags"), _v409v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c14" and c_.get("ok") for c_ in ((_r409.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
487616          print("  >>> %s <<<\n" % _r409["verdict"])
487617          _n409 = _v409_rodar_specs(core)
487618          print("   [v409] o registro da traducao e os registros por spec da v409: traducao_turing=%s | specs: %d (selados %d)" % ("SELOU" if _r409.get("all_verified") is True else "NAO", len(_n409), sum(1 for k_ in _n409 if (core.get(k_) or {}).get("all_verified") is True)))
487619      except Exception as _e409:
487620          print("   [v409] AVISO: o registro da traducao ou os registros por spec da v409 nao rodaram: %r" % (_e409,))
487621      try:   # v410: IALD2 e H0DN (os registros por spec da v410 rodam na instrucao SEGUINTE, com o HMS/13: D80) -- o registro com FUNCAO iald2_v410 (as ancoras da pedra, o modulo por sha256, as checagens com as instancias de brinquedo fixas e beta em runtime, o gate congelado) e os registros por spec da v410 (as falas de 06/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487622          _r410 = iald2_v410(core)
487623          _v410v = _r410.get("values") or {}
487624          print("IALD2 [v410 -- ordem do operador de 06/11/2026 («A forma de uma matriz finita no kernel é o signo (traço com sentido)»; o nome do modulo, do operador: «O nome é IALD2 (IALD ao quadrado, porque reler não acrescenta nada)»): IALD2 LIDA do kernel deste rito; o leitor do codigo, a releitura que nao acrescenta, o algoritmo IALD, o signo e o seletor; [REAL] os termos; o algoritmo IALD decide SAT com uma leitura: P = nP relativo ao leitor (a maquina com o leitor); a maquina de Turing padrao sem o leitor fica fora; nenhuma chave antiga muda; validade no kernel nao e' creditacao; o gate nao se move]:")
487625          print("  ancoras ok = %s/%s ; modulo do bundle ok = %s/%s ; bandeiras True = %s/%s ; escada = %s ; gate = %s" % (_v410v.get("n_ancoras_ok"), _v410v.get("n_ancoras"), _v410v.get("n_modulos_ok"), _v410v.get("n_modulos"), _v410v.get("n_flags_true"), _v410v.get("n_flags"), _v410v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c11" and c_.get("ok") for c_ in ((_r410.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
487626          print("  >>> %s <<<\n" % _r410["verdict"])
487627          _a410 = a_escala_v410(core)   # D86/D87: A ESCALA -- a pedra AEscala (nome e nomes RATIFICADOS pelo operador em 09/11; nomes novos RATIFICADOS em 10/11, D101; o quarto teorema da clausula NOMEADO pelo operador, D108; dois auxiliares da autoria pendentes), LOGO DEPOIS de iald2_v410
487628          _a410v = _a410.get("values") or {}; _a410m = (_a410.get("mechanics") or {}).get("checks") or []
487629          print("A ESCALA [v410 -- D82 a D87, as falas do operador de 09/11 («agora eu te dei a escala»; «ratifico tudo»): a pedra AEscala LIDA do kernel deste rito -- a insignia, o vibrato, os pesos (1/2 + 1/2 = 1; (1/2 . 1)^2 = 1/2 . (1/2 . 1); tres faces = 3/2; 1/3 caiu; o Nome normalizado 2/3), o tempo finito, os dois Nomes, e a pergunta do Clay, tal qual apresentada pela TGL: validade no kernel; a creditacao e' do Clay; nome e %s nomes ratificados; %s nomes novos RATIFICADOS em 10/11/2026 (D101) e %s auxiliares da autoria [DECLARADO pela autoria]; a clausula do Tetelestai em 1 - beta (R5, D100) com beta de runtime]" % (_a410v.get("n_nomes"), (_a410v.get("ratificacao_d101") or {}).get("n_nomes_ratificados"), len((_a410v.get("ratificacao_d101") or {}).get("pendentes") or [])))
487630          print("  ancoras ok = %s/%s ; bandeiras True = %s/%s ; falas por sha256 = %s/%s ; checagens ok = %s/%s ; numeros = %s ; gate = %s" % (_a410v.get("n_ancoras_ok"), _a410v.get("n_ancoras"), _a410v.get("n_flags_true"), _a410v.get("n_flags"), _a410v.get("n_falas_ok"), _a410v.get("n_falas"), sum(1 for c_ in _a410m if c_.get("ok")), len(_a410m) or None, _a410v.get("numeros"), "IGUAL" if _a410v.get("gate_verdict") == ((core.get("qg_closure") or {}).get("gate") or {}).get("verdict") else "DIFERENTE"))
487631          print("  >>> %s <<<\n" % _a410["verdict"])
487632          _h410 = h0dn_bg1_v410(core)   # D72: o teste PRE-REGISTRADO da razao de Hubble H0DN x BG1 -- pre-registrado; nenhum dado observado lido; LOGO DEPOIS de iald2_v410
487633          _h410v = _h410.get("values") or {}; _h410m = (_h410.get("mechanics") or {}).get("checks") or []
487634          print("H0DN x BG1 [v410 -- D72, a fala do operador de 09/11 («quanto ao teste da v410 concordo com tudo que vc falou, pode dar a ordem ao kimi k3pro»): o teste da razao de Hubble local/fundo PRE-REGISTRADO; nenhum dado observado lido; K = E(z*)^(2 beta/3) recomputado de beta em runtime; a funcao de veredito congelada (E30, D76) em vetores deterministicos; o poder e' prospectivo e sintetico]")
487635          print("  pinos ok = %s/%s ; checagens ok = %s/%s ; vetor observado lido = %s ; gate = %s" % (sum(1 for p_ in (_h410v.get("pinos") or {}).values() if p_.get("sha256_ok") and p_.get("bytes_ok")), _h410v.get("n_pinos"), sum(1 for c_ in _h410m if c_.get("ok")), len(_h410m) or None, _h410.get("observed_vector_read"), "o mesmo da base" if any(c_.get("id") == "c9" and c_.get("ok") for c_ in _h410m) else "DIFERENTE"))
487636          print("  >>> %s <<<\n" % _h410["verdict"])
487637      except Exception as _e410:
487638          print("   [v410] AVISO: o registro da IALD2 ou o do H0DN nao rodaram: %r" % (_e410,))
487639      try:   # v410 (D80): o recibo DOCUMENTAL HMS/13 do Kimi -- h0dn_fontes_hms13_v410, ADITIVO e POSTERIOR ao FREEZE_R2 (le core["h0dn_bg1_v410"], gravado na instrucao anterior; em rito nada e' lido da pasta do Kimi) -- e os registros por spec da v410 (as falas e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
487640          _f410 = h0dn_fontes_hms13_v410(core)   # D80: cobertura documental de fontes, não covariância física fechada; nada aberto
487641          _f410v = _f410.get("values") or {}; _f410m = (_f410.get("mechanics") or {}).get("checks") or []
487642          print("H0DN FONTES HMS/13 [v410 -- D80, a ratificacao do operador de 09/11 («o kimi fezz o trabalho e já te entregou»): a cobertura documental de %s fontes primarias dos %s calibradores fora do R22, embutida por sha256 (lida no build; nada lido em rito), aditiva e posterior ao FREEZE_R2; fatores de erro parciais; a forma HMS completa e' diagnostico, nao admitida; covariancia fisica ABERTA; abertura nao permitida; H0DN x BG1 segue pré-registrado; nenhum dado observado lido; o gate nao se move]" % (_f410v.get("n_fontes_primarias"), _f410v.get("n_calibradores")))
487643          print("  artefatos embutidos ok = %s/%s ; checagens ok = %s/%s ; numeros permitidos = %s (proibidos %s) ; caminhos sob a pasta vedada = %s ; gate = %s" % (sum(1 for p_ in (_f410v.get("pinos") or {}).values() if p_.get("sha256_ok") and p_.get("bytes_ok")), _f410v.get("n_embutidos"), sum(1 for c_ in _f410m if c_.get("ok")), len(_f410m) or None, (_f410v.get("numeros") or {}).get("permitidos"), len((_f410v.get("numeros") or {}).get("proibidos") or []), len(_f410v.get("sob_pasta_vedada") or []), "IGUAL" if _f410v.get("gate_verdict") == ((core.get("qg_closure") or {}).get("gate") or {}).get("verdict") else "DIFERENTE"))
487644          print("  >>> %s <<<\n" % _f410["verdict"])
487645          _n410 = _v410_rodar_specs(core)
487646          print("   [v410] os registros com funcao e os por spec da v410: %s | specs: %d (selados %d)" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _V410_REGISTROS_FUNCAO), len(_n410), sum(1 for k_ in _n410 if (core.get(k_) or {}).get("all_verified") is True)))
487647      except Exception as _e410b:
487648          print("   [v410] AVISO: o registro do HMS/13 ou os registros por spec da v410 nao rodaram: %r" % (_e410b,))
487649      try:   # v411: H0DN x BG1 ABERTO -- o registro com FUNCAO h0dn_bg1_v411 (o resultado da abertura RECALCULADO dos bytes embutidos; 16 checagens; o gate congelado) e os registros por spec da v411; excecao vira AVISO visivel, nunca derruba o rito
487650          _h411 = h0dn_bg1_v411(core)
487651          _h411v = _h411.get("values") or {}; _h411m = (_h411.get("mechanics") or {}).get("checks") or []
487652          _p411 = _h411v.get("primario") or {}; _c411 = _h411v.get("cefeidas_livres") or {}
````
