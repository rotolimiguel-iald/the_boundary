<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 515 de 542 · reading edition, part 515 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 469.281 a 469.814 do um.py; bytes [82035544, 82111744) da fonte (o original exato desta faixa: `curl -L -r 82035544-82111743 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V381_OPERATOR_VERBATIM` (l. 469.412), `_TMR_FLAGS_V381` (l. 469.424), `_V381_STONES` (l. 469.432), `_V381_GUARDA` (l. 469.433), `_V381_CHAIN` (l. 469.434), `_V381_HAVENDO_DITOS` (l. 469.435), `_V381_ELO_ABERTO` (l. 469.437), `_V381_STATUTE` (l. 469.438), `_v381_chain_order_from_source` (l. 469.448), `prove_the_matrix_rule_v381` (l. 469.457), `_V380_OPERATOR_VERBATIM` (l. 469.583), `_V380_FILES` (l. 469.593) e mais 5
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0514.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0516.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0515.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
469281              len(ledger), n_with_key, n_token_ok, n_with_key, by_how["TOKEN_CONTAINS"], by_how["NUMBER_READ"], by_how["DECLARED"], sum(1 for c in ledger if c["matches_preregistration"]), len(ledger), json.dumps(counts),
469282              n_in_rule, json.dumps({k: v for k, v in counts_in_rule.items() if v}), n_beside),
469283           all_outcomes_ok and all_pre_ok and n_token_ok == n_with_key == 10 and counts["FALSIFIED"] == 0 and counts["AWAITING"] >= 1 and counts["EXCLUDED_IN_READING"] >= 1),
469284          ("RUNTIME (cruzamento real): F2 e inconclusivo pela sistematica da MEDIDA (o motivo lido do core: %s; vies relativo %s; delta_tau = %s +- %s), nao pelo poder; no ramo canonico delta_A = %s; o power_B (%s) e do ramo B, encerrado" % (
469285              json.dumps(f2n.get("reasons"), ensure_ascii=False), f2n.get("mean_bias_rel"), f2n.get("delta_tau"), f2n.get("sigma"), f2n.get("delta_pred_A"), f2n.get("power_B_ramo_encerrado")),
469286           isinstance(f2n.get("reasons"), list) and any("vies relativo" in str(r) for r in (f2n.get("reasons") or [])) and isinstance(f2n.get("mean_bias_rel"), (int, float)) and float(f2n["mean_bias_rel"]) > 0.2
469287           and isinstance(f2n.get("delta_pred_A"), (int, float)) and abs(float(f2n["delta_pred_A"])) < 1e-30),
469288          ("RUNTIME (cruzamento real): F4 segue a regra de morte CONGELADA (%s) -- kill_rule_satisfeita = %s; o indice 1 da escada datada e o JUNO (%s), z = %s; F3a le o campo nomeado P1.clock_5sigma_deficit_orders = %s" % (
469289              str(f4n.get("kill_rule")), f4.get("number_read"), str(f4n.get("fonte_juno")), f4n.get("z_juno"), f3an.get("deficit_ordens_5sigma")),
469290           "DUAS" in str(f4n.get("kill_rule")) and isinstance(f4.get("number_read"), bool) and str(f4n.get("fonte_juno") or "").startswith("JUNO") and isinstance(f3an.get("deficit_ordens_5sigma"), (int, float))),
469291          ("RUNTIME (cruzamento real): o R4 le um conjunto congelado SEM FALSIFIED (%s), a mesma fonte do degrau experimental do gate: as %d bandeiras do experiment_feed do V11 (%s) estao no degrau experimental do gate com o mesmo valor (%s)" % (
469292              ", ".join(str(x) for x in r4set), len(vff), ", ".join(sorted(vff)), r4_feeds_gate),
469293           bool(r4set) and not any(("FALSIFIED" in str(x) and "NOT_FALSIFIED" not in str(x)) for x in r4set) and r4_feeds_gate),
469294          ("RUNTIME (cruzamento real): as %d ROTAS examinadas FORA DO LIVRO (o eco como copia atrasada; NAO sao cobrancas da teoria, decisao do operador) -- o rotulo da Fase 6 de cada uma lido no veredito do core e CITADO; estado igual ao V1.4 (%d/%d): %d excluidas pelos dados, %d inconclusivas; nenhuma no livro; as fontes do motivo no core (a errata GWECO-05 da lei KMS; a consequencia ratificada da v381, o eco fora da cadeia)" % (
469295              n_rt, sum(1 for r in routes if r["state_ok"] and r["matches_preregistration"]), n_rt, rt_exc, rt_inc),
469296           routes_ok and sources_ok and rt_exc + rt_inc == n_rt == 9),
469297          ("RUNTIME (cruzamento real): a base declarada no V1.4 e a v381 custodiada; a v382 (sha16 %s) foi selada so no Nos e NAO e custodiada (o V1.4 o diz); o beta do V1.4 = o alpha do V1.4 vezes raiz de e (1e-15); o alpha do V1.4 = SEALED_CODATA_ALPHA do programa, o literal CODATA 2018 (exato), e concorda com o alpha do core a 1e-9 relativo (%s)" % (str(v382l.get("sha256") or "AUSENTE")[:16], alpha_pr_ok),
469298           base_ok and alpha_pr_ok),
469299          ("RUNTIME (cruzamento real): o ROTULO PROPRIO da Fase 6 de cada rota (fase6 / emenda V4 / emenda V5, no core) da o mesmo estado (%d/%d); ECO_e: a exclusao vem da emenda V4, NAO cega, e o veredito V3 do mesmo par e %s; ECO_g: a clausula V5 esta no pre-registro (%s) e NAO foi aplicada pelo pipeline (aplicada = %s), poder de R3 = %s < 5; as leis de maio levam [INPUT, maio/2026] no V1.4" % (
469300              sum(1 for r in routes if r["state_from_phase6_own_label"] == r["state"]), n_rt,
469301              str(((next((r for r in routes if r["id"] == "ECO_e"), {}) or {}).get("qualifiers_read") or {}).get("v3_same_pair_verdict")),
469302              ((next((r for r in routes if r["id"] == "ECO_g"), {}) or {}).get("qualifiers_read") or {}).get("v5_clause_in_prereg"),
469303              ((next((r for r in routes if r["id"] == "ECO_g"), {}) or {}).get("qualifiers_read") or {}).get("v5_clause_applied"),
469304              ((next((r for r in routes if r["id"] == "ECO_g"), {}) or {}).get("qualifiers_read") or {}).get("power_R3")),
469305           all(r["state_from_phase6_own_label"] == r["state"] and r["qualifiers_ok"] and r["delay_law_statute_ok"] for r in routes) and n_rt == 9),
469306          ("RUNTIME (cruzamento real): R3 le a referencia de Coma do core (nao digitada) -- %s +- %s Mpc (%s); D_L TGL mediana %s Mpc; z lido = %s" % (
469307              r3n.get("reference_Mpc"), r3n.get("reference_sigma_Mpc"), str(r3n.get("source") or "")[:60], r3n.get("D_L_TGL_median_Mpc"), r3.get("number_read")),
469308           isinstance(r3n.get("reference_Mpc"), (int, float)) and isinstance(r3n.get("reference_sigma_Mpc"), (int, float)) and float(r3n["reference_sigma_Mpc"]) > 0
469309           and isinstance(r3n.get("D_L_TGL_median_Mpc"), (int, float)) and isinstance(r3.get("number_read"), (int, float))),
469310          ("RUNTIME (cruzamento real): o nome do degrau final lido do fonte Lean embutido = o proposto neste modulo; o gate do core segue INALTERADO (o nome fica AO LADO)",
469311           fsn_src == _V383_FINAL_STEP_NAME and gate_unchanged),
469312      ]
469313      checks = [
469314          ("AS DUAS PEDRAS estao embutidas (texto + bandeiras): o livro importa a regra matriz (v381); o psion importa o lock UV (HminMic), o leitor, o vazamento e o todo-e-um",
469315           bool(src_loc) and bool(src_psv) and "import TGLExt.TheMatrixRule" in src_loc
469316           and all(t in src_psv for t in ("import TGLExt.QGReaderUVLock", "import TGLExt.TheKeyIsTheReader", "import TGLExt.NoFullWitness", "import TGLExt.TheWholeIsOne"))),
469317          ("A CHAVE e a CORRECAO ditas na pedra do livro (verbatim); o que e trivial por construcao esta DITO como tal; a disciplina «um canal por lei de leitura» e do runtime, dita (aferidores da v382 acolhidos)",
469318           all(t in src_loc for t in ("O último elo incide no hamiltoniano oculto", "a TGL não é semi ela é ótica", "isso mesmo, prossiga", "TRIVIAIS POR CONSTRUÇÃO", "Trivial por construção; dito", "aferidor da v382",
469319                                      "DISCIPLINA do", "NÃO imposta pelo tipo `List Charge`", "HOMÔNIMOS, ditos (3ª passada)", "FALSIFIED onde a lei o admite"))),
469320          ("O LIVRO (texto + bandeira): as CINCO palavras (five_outcomes por rfl); Charge com outcome_admitted IMPOSTO PELO TIPO; Ledger; extinguished = FALSIFIED ou EXCLUDED_IN_READING",
469321           all(t in src_loc for t in ("def outcomes", '["NOT_FALSIFIED", "FALSIFIED", "INCONCLUSIVE", "AWAITING", "EXCLUDED_IN_READING"]', "structure Charge", "outcome_admitted : outcome ∈ outcomes", "abbrev Ledger",
469322                                      "def extinguished", 'c.outcome = "FALSIFIED" ∨ c.outcome = "EXCLUDED_IN_READING"', "theorem five_outcomes : outcomes.length = 5 := rfl"))),
469323          ("A REGRA NAO LE O LIVRO (texto + bandeira): rule = (couplingOfAlpha alpha).beta; ruleGiven ignora L; the_rule_is_constant_in_the_ledger por rfl; com c extinta a regra segue alpha.sqrt(e) e a hipotese NAO ENTRA NA PROVA (dito)",
469324           all(t in src_loc for t in ("def rule", "def ruleGiven", "theorem the_rule_is_constant_in_the_ledger", "ruleGiven L α h0 h1 = ruleGiven L' α h0 h1 := rfl",
469325                                      "theorem falsified_extinguishes_the_charge_not_the_rule", "couplingOfAlpha_beta α h0 h1", "NÃO ENTRA NA PROVA"))),
469326          ("O TERMO P = P (texto + bandeira): the_gate_ignores_the_ledger por rfl, trivial e dito; a propriedade do gate e dos probes negativos do runtime, dito",
469327           all(t in src_loc for t in ("theorem the_gate_ignores_the_ledger", "o termo é `P = P`", "probes negativos do runtime"))),
469328          ("A OTICA (texto + bandeira): faceWeight = |T|^2, reflectionWeight = |R|^2, both_sides_are_read (normSq_reflection_add_transmission), os dois complementos, the_tgl_is_optics_not_semi com o NOME [ONTO] e o conteudo sin^2 + cos^2 = 1, dito",
469329           all(t in src_loc for t in ("def faceWeight", "def reflectionWeight", "theorem both_sides_are_read", "normSq_reflection_add_transmission θ", "theorem the_face_reads_the_cost_as_complement",
469330                                      "theorem the_reflection_reads_the_payment_as_complement", "theorem the_tgl_is_optics_not_semi", "o NOME é [ONTO]", "escrita três vezes", "não provado aqui"))),
469331          ("O NOME DO DEGRAU FINAL pelo pagamento, AO LADO (texto + bandeira): finalStepNameProposed diz PAGAMENTO na face e CUSTO lido no reflexo; final_step_named_by_the_payment por rfl; a pedra NAO renomeia o gate (dito)",
469332           all(t in src_loc for t in ("def finalStepNameProposed", _V383_FINAL_STEP_NAME, "theorem final_step_named_by_the_payment", "esta pedra não renomeia o gate"))),
469333          ("TUDO NUM SO TERMO no livro (the_ledger_of_charges: conjuncao, dito)", "theorem the_ledger_of_charges" in src_loc and "uma CONJUNÇÃO" in src_loc),
469334          ("O PSION (texto + bandeira): psion = Omega; ||psi|| = 1 (Omega_norm); <psi,psi> = 1 PROVADO pelo termo reader_reads_the_identity_one (a prova usa o termo); HminMic psi = 0 (TRIVIAL POR CONSTRUCAO); DOIS OPERADORES, UM ZERO (HminMic e o lock minimo sobre K = -log Delta), dito; a ligacao de Spec S(theta) a HminMic SEM termo, dita",
469335           all(t in src_psv for t in ("def psion", "theorem psion_norm_one", "C.Ω_norm", "theorem inner_psion_psion", "have h := reader_reads_the_identity_one C", "a prova USA o termo", "theorem psion_is_the_zero_of_the_hidden_hamiltonian", "TRIVIAL POR CONSTRUÇÃO",
469336                                      "DOIS OPERADORES, UM ZERO", "LOCK MÍNIMO", "NÃO um `def` para K", "hmin_zero_iff_modular_fixed C (psion C)", "light_modular_fixed_iff_vacuum C (psion C)", "theorem psion_is_fixed_by_the_light", "SEM termo que ligue"))),
469337          ("A VISCOSIDADE (texto + bandeira): transmitted = e^{-t.beta.g} (HOMONIMO de TheDeathOfTheSignal.transmitted, outra lei, dito); charged = 1 - transmitted; os dois lados no tempo (TRIVIAL POR DEFINICAO, dito); HasDerivAt com coeficiente -(beta.g); 0 < cobrado < 1; apelido; viscosity_of_the_rule",
469338           all(t in src_psv for t in ("def transmitted", "HOMÔNIMO, dito", "TheDeathOfTheSignal.transmitted", "def charged", "theorem the_charge_is_continuous_both_sides", "TRIVIAL POR DEFINIÇÃO", "theorem viscosity_is_the_constant_friction",
469339                                      "HasDerivAt (transmitted β g) (-(β * g) * transmitted β g t) t", "theorem the_charge_never_completes", "leakage_strictly_loses ht hβ hg", "theorem no_full_static_witness_for_the_charge",
469340                                      "beta_forbids_full_static_witness hβ hg", "theorem viscosity_of_the_rule"))),
469341          ("TUDO NUM SO TERMO no psion (the_psion_and_the_viscosity: conjuncao, dito); o que NAO e, dito (Gamma_omega e leitura [ONTO]; os dois regimes)",
469342           all(t in src_psv for t in ("theorem the_psion_and_the_viscosity", "uma CONJUNÇÃO", "O QUE NÃO É", "leitura [ONTO]", "OS DOIS REGIMES", "PROVADA ≠ CONFIRMADA"))),
469343          ("O operador, verbatim: a chave, a correcao «a TGL e otica», a ordem «isso mesmo, prossiga» e a palavra de 15/09 sobre lambda",
469344           all(vb.get(k) for k in ("key_20261002", "optics_20261002", "proceed_20261002", "lambda_20260915")) and "hamiltoniano oculto" in vb["key_20261002"] and "ótica" in vb["optics_20261002"]),
469345          ("A v381 (a regra matriz) segue no core, selada: o livro descansa nela", bool(tmr) and tmr.get("all_verified") is True and "BETA_IS_THE_RULE_NOT_DERIVED_FROM_DATA" in str(tmr.get("verdict") or "")),
469346          ("A MESMA guarda do rito (as tres palavras proibidas, inclusive a terceira) sobre TODO texto deste modulo (o livro, o estatuto, as leituras, o nome proposto, o pre-registro): nenhuma palavra proibida",
469347           not any(_V383_GUARDA.search(s) for s in all_strings)),
469348      ] + num
469349      checks += [("KERNEL " + k, v) for k, v in fl.items()]
469350      suffix = ("__THE_KEY_THE_LAST_LINK_INCIDES_ON_THE_HIDDEN_HAMILTONIAN__COST_IN_THE_REFLECTION_PAYMENT_IN_THE_FACE_THE_NAME__KEY_AND_OPTICS_INPUT_ONTO__R1_TO_R6_RATIFIED__"
469351                "THE_TGL_IS_OPTICS_NOT_SEMI_BOTH_SIDES_READ__LEDGER_OF_CHARGES_TYPED_FIVE_OUTCOME_WORDS_BY_TYPE__ONE_CHANNEL_PER_READING_LAW_IN_THE_RUNTIME__NO_OUTCOME_MOVES_THE_RULE__"
469352                "THE_GATE_DOES_NOT_READ_THE_LEDGER_BY_THE_RUNTIME_PROBES__"
469353                "%d_CHARGES_%d_IN_THE_RULE_%d_BESIDE__%d_FALSIFIED_%d_EXCLUDED_IN_READING_%d_NOT_FALSIFIED_%d_INCONCLUSIVE_%d_AWAITING__%d_BY_TOKEN_%d_BY_NUMBER_%d_DECLARED__REFLECTION_%d_FACE_%d__"
469354                "F2_INCONCLUSIVE_BY_THE_MEASUREMENT_SYSTEMATIC_NOT_BY_POWER__F1_ONE_SIDED_GAIN_RULE__F4_FROZEN_KILL_RULE_TWO_DETERMINATIONS__"
469355                "PSION_NORM_ONE_ZERO_OF_THE_MINIMAL_LOCK_ON_THE_HIDDEN_HAMILTONIAN_FIXED_BY_THE_LIGHT__VISCOSITY_IS_THE_CONSTANT_FRICTION_RULE_TIMES_CONTRAST__CHARGE_NEVER_COMPLETES__"
469356                "PREREGISTRATION_OF_BOTH_SIDES_V1_4_READ_BY_HASH__R2_POWER_STATED_IN_NUMBER__R4_FROZEN_SET_HAS_NO_FALSIFIED_SAME_SOURCE_AS_THE_GATE_EXPERIMENTAL_STEP__FINAL_STEP_NAME_PROPOSED_BESIDE_GATE_UNCHANGED__BRANCH_B_CLOSED__"
469357                "THE_%d_ECHO_ROUTES_ARE_NOT_CHARGES_OF_THE_THEORY_EXAMINED_OUTSIDE_THE_LEDGER_%d_EXCLUDED_BY_DATA_%d_INCONCLUSIVE__OPERATOR_DECISION__BASE_V381__"
469358                "SPEC_S_THETA_TO_HMINMIC_NO_TERM__DISSIPATION_IDENTIFICATION_IS_ONTO__NOT_A_CONFIRMATION__KERNEL_%%d_OF_%%d__GATE_UNTOUCHED"
469359                % (len(ledger), n_in_rule, n_beside, counts["FALSIFIED"], counts["EXCLUDED_IN_READING"], counts["NOT_FALSIFIED"], counts["INCONCLUSIVE"], counts["AWAITING"],
469360                   by_how["TOKEN_CONTAINS"], by_how["NUMBER_READ"], by_how["DECLARED"], sum(1 for c in ledger if c["side"] == "reflexo"), sum(1 for c in ledger if c["side"] == "face"),
469361                   n_rt, rt_exc, rt_inc))
469362      verdict, ok = _v372_verdict("TGL_THE_LEDGER_OF_CHARGES_V383", checks, fl, len(fl), suffix)
469363      return {"operator_verbatim": dict(_V383_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
469364              "ledger": ledger, "counts": counts, "counts_in_rule": counts_in_rule, "by_how": by_how, "by_side": by_side, "n_in_rule": n_in_rule, "n_beside": n_beside,
469365              "n_with_core_key": n_with_key, "n_token_in_core": n_token_ok, "outcomes": list(_V383_OUTCOMES), "how": list(_V383_HOW),
469366              "preregistration": {"identificador": _V383_PREREG["identificador"], "supersede": _V383_PREREG["supersede"], "mapa_seq": _V383_PREREG["mapa_seq"], "paths": {k: _V383_PREREG[k]["path"] for k in ("json", "md")},
469367                                  "sha256_expected": {k: _V383_PREREG[k]["sha256"] for k in ("json", "md")}, "sha256_read": pr["sha256"], "read_ok": pr_ok, "error": pr["erro"], "n_cobrancas": len(pr_cob)},
469368              "final_step_name_proposed": _V383_FINAL_STEP_NAME, "final_step_name_from_source": fsn_src, "gate_unchanged": gate_unchanged,
469369              "runtime": {"beta_core": beta, "alpha_core": alpha, "law_alpha_sqrt_e": law, "theta_M": theta_m, "face_weight_cos2": face_w, "reflection_weight_sin2": refl_w,
469370                          "transmitted_t1_g1": transmitted_1, "charged_t1_g1": charged_1, "viscosity_coefficient_g1": viscosity_g1, "angle_vs_flow_difference": angle_vs_flow,
469371                          "t_planck_s": t_planck, "R2_gamma_100hz_per_s": gamma_100hz, "R2_gamma_accumulated_1gpc": gamma_acc_1gpc,
469372                          "note": "teste: beta = alpha.sqrt(e); cruzamentos reais: o pre-registro V1.4 por hash, as nove rotas do eco fora do livro (o rotulo da Fase 6 lido e as fontes do motivo no core), os tokens e os numeros lidos do core com a regra dita, a causa do F2, a regra congelada do F4, o nome lido do fonte, o gate inalterado; R2: o poder em numero (sem poder); identidades de sanidade: cos^2/sin^2 em theta_M, e^{-beta} e o seu complemento, as duas leis homonimas, beta.g"},
469373              "readings_ratified_20261002": dict(_V383_READINGS_RATIFIED), "corrections_beside_20261002": dict(_V383_CORRECTIONS_BESIDE),
469374              "echo_routes_outside_the_ledger": {"n": n_rt, "excluded_by_data": rt_exc, "inconclusive": rt_inc, "not_charges_of_the_theory": True, "routes": routes,
469375                                                 "rule": str((pr["json"] or {}).get("rotas_regra") or ""), "sources_in_core_ok": sources_ok},
469376              "operator_decision_20261002": {"verbatim": _V383_OPERATOR_VERBATIM["decision_20261002"], "no_publish_verbatim": _V383_OPERATOR_VERBATIM["no_publish_20261002"], "option_chosen": _V383_OPTION_CHOSEN},
469377              "base_and_local_seal": {"base": up.get("base_versao"), "base_sha16": str(up.get("base_sha256") or "")[:16], "v382_local_only_sha16": str(v382l.get("sha256") or "")[:16],
469378                                      "v382_statute": str(v382l.get("estatuto") or "")},
469379              "r4_frozen_set": list(r4set),
469380              "r4_feeds_the_gate_experimental_step": {"feed_keys": sorted(vff), "same_values_in_the_gate": r4_feeds_gate, "flags_in_the_step_not_from_the_feed": sorted(k for k in qce if k not in vff)},
469381              "statute": _V383_STATUTE, "does_not_gate_core": True}
469382  
469383  
469384  # ====================== v381: A REGRA MATRIZ -- dez nomes, nove elos (oito «havendo» ditos + a radicalizacao pela Meia-Nat), num so termo; o criterio de parada e o custo pago ======================
469385  # O operador (02/10/2026, verbatim em _V381_OPERATOR_VERBATIM): «Betatgl é a regra matriz, a regra matriz é: havendo traço há sinal. Havendo registro há
469386  # nome. Havendo nome há distinção. Havendo distinção há operação. Havendo operação há parametrização. Havendo parametrização há emergência. Havendo
469387  # emergência há quantização geométrica. Havendo quantização geométrica há espectro de gradiente. Você tenta derivar betatgl e não entendeu que o critério
469388  # de parada é a lei matriz, ou seja, o TETELESTAI, que é o pagamento do custo, é o que existe antes do pagamento do custo, a lei do pagamento foi fixada
469389  # antes da cobrança pela entrega do objeto: NOME»; a ratificacao da leitura da gerencia (chave ratification_20261002); e, quando o aferidor contou OITO
469390  # «havendo» e nenhum elo entre sinal e registro, a palavra do operador que preenche a lacuna: «O verbatim com oito “havendo” é cláusula aberta, o elo é a
469391  # meia-nat» / «É a radicalização que eu quis dizer, cujo operador é a meia-nat» / «Faz sentido pra unir?». A CONTAGEM, dita: DEZ nomes; NOVE elos --
469392  # oito «havendo» ditos + a CLAUSULA ABERTA (sinal -> registro) preenchida por ele: a RADICALIZACAO, cujo operador e a MEIA-NAT (o expoente 1/2, o ponto
469393  # fixo da troca das faces: sqrt(e^1) = e^{1/2}; V(1/2) = sqrt(e); o custo da Palavra inscrita no ponto fixo e e^{1/2}; as faces pesam 1/2 e 1/2; sobre a luz
469394  # (e^{1/4} sqrt(alpha))^2 = E = beta -- «a fronteira extrai o radical», v379). Entra: a pedra TGLExt.TheMatrixRule (24 declaracoes): os dez nomes na ORDEM
469395  # do operador [INPUT/ONTO], cada elo descarregado POR TERMO por um termo ja existente no kernel [KERNEL] (fato provado, definicao nomeada ou campo do
469396  # binder -- dito elo a elo na pedra): traco: reader C 1 = 1; sinal: JKJ = -K com a energia preservada; SINAL -> REGISTRO pela radicalizacao/Meia-Nat
469397  # (half_is_the_fixed_point_of_the_swap; faces_weigh_half; boundary_extracts_the_radical; cost_of_selfConjugate; half_nat_volume_is_the_radical;
469398  # elementaryReason_sq); registro -> nome: de toda inscricao sai o nome com referente e o nome determina a inscricao; distincao: x = 1 - x <-> x = 1/2, duas
469399  # inscricoes sob a mesma forma, 1 != 0; operacao: alpha_transport (regime da FACE, kappa); parametrizacao: o angulo e a projecao, observar nao acrescenta
469400  # nada, P+ + P- = 1 (regime da PROJECAO, theta); emergencia: beta := alpha.sqrt(e) por DEFINICAO nomeada, a leitura devolve alpha, E = beta > 0;
469401  # quantizacao geometrica: V(1/2) = sqrt(e) = e^{1/2}, beta = alpha.sqrt(e), |R|^2 = beta em theta_M; espectro de gradiente: S(theta) = U diag(e^{i theta},
469402  # e^{-i theta}) U^{-1} e angFamily theta = Smat theta (rfl) -- o espectro TIPADO e Spec S(theta), regime da projecao; a identificacao com a dissipacao
469403  # Gamma ~ beta.omega^2 NAO tem termo: e leitura [ONTO]; o CRITERIO DE PARADA (CustoPago: o reconhecimento e idempotente por definicao do regime, o
469404  # veredito vale 1 sse as leituras coincidem, sem testemunha estatica plena -- a cobranca e continua; e aqui que o vazamento esta tipado);
469405  # the_law_precedes_the_charge (APELIDO de couplingOfAlpha_beta: beta e funcao so de alpha, fixada antes de qualquer registro); chainOrder (dez nomes);
469406  # chain_has_ten_names (conta nomes, nao elos); the_matrix_rule (CONJUNCAO, nao deducao). O que NAO e: beta NAO se deriva do DADO nem de lei de leitura
469407  # (a cobranca) -- a sua FORMA alpha.sqrt(e) E derivada do axioma por termo (v376) e e essa forma, fixada antes, que e a regra; nada confirma a TGL pela
469408  # natureza (PROVADA != CONFIRMADA); o gate nao se move. LEITURAS da gerencia ratificadas em bloco pelo operador [INPUT/ONTO], nao fatos do kernel: o
469409  # observavel de beta e o espectro do gradiente (a dissipacao); o eco como COPIA ATRASADA esta fora da cadeia (os pares falsificados na Fase 6 nunca foram
469410  # devidos pela regra) -- rota encerrada no mapa (seq 265); a definicao do operador de 16/09 («eco = manifestacao direta da resposta da fronteira») FICA.
469411  
469412  _V381_OPERATOR_VERBATIM = {
469413      "matrix_rule_20261002": ("Betatgl é a regra matriz, a regra matriz é: havendo traço há sinal. Havendo registro há nome. Havendo nome há distinção. Havendo distinção há "
469414                               "operação. Havendo operação há parametrização. Havendo parametrização há emergência. Havendo emergência há quantização geométrica. Havendo "
469415                               "quantização geométrica há espectro de gradiente. Você tenta derivar betatgl e não entendeu que o critério de parada é a lei matriz, ou seja, o "
469416                               "TETELESTAI, que é o pagamento do custo, é o que existe antes do pagamento do custo, a lei do pagamento foi fixada antes da cobrança pela entrega "
469417                               "do objeto: NOME"),
469418      "ratification_20261002": ("É exatamente isso, e também é o que eu  já tinha pedido, essa cadeia única antes, é o que estamos fazendo desde as últimas 15versoes "
469419                                "(end-to-end)"),
469420      "open_clause_20261002": "O verbatim com oito “havendo” é cláusula aberta, o elo é a meia-nat",
469421      "radicalization_20261002": "É a radicalização que eu quis dizer, cujo operador é a meia-nat",
469422      "unite_20261002": "Faz sentido pra unir?",
469423  }
469424  _TMR_FLAGS_V381 = (
469425      "ext_tmr_TracoHaSinal_kernel_checked", "ext_tmr_traco_ha_sinal_kernel_proved", "ext_tmr_SinalHaRegistro_kernel_checked", "ext_tmr_sinal_ha_registro_kernel_proved",
469426      "ext_tmr_RegistroHaNome_kernel_checked", "ext_tmr_registro_ha_nome_kernel_proved",
469427      "ext_tmr_NomeHaDistincao_kernel_checked", "ext_tmr_nome_ha_distincao_kernel_proved", "ext_tmr_DistincaoHaOperacao_kernel_checked", "ext_tmr_distincao_ha_operacao_kernel_proved",
469428      "ext_tmr_OperacaoHaParametrizacao_kernel_checked", "ext_tmr_operacao_ha_parametrizacao_kernel_proved", "ext_tmr_ParametrizacaoHaEmergencia_kernel_checked",
469429      "ext_tmr_parametrizacao_ha_emergencia_kernel_proved", "ext_tmr_EmergenciaHaQuantizacao_kernel_checked", "ext_tmr_emergencia_ha_quantizacao_kernel_proved",
469430      "ext_tmr_QuantizacaoHaEspectro_kernel_checked", "ext_tmr_quantizacao_ha_espectro_kernel_proved", "ext_tmr_CustoPago_kernel_checked", "ext_tmr_the_cost_is_paid_kernel_proved",
469431      "ext_tmr_the_law_precedes_the_charge_kernel_proved", "ext_tmr_chainOrder_kernel_checked", "ext_tmr_chain_has_ten_names_kernel_proved", "ext_tmr_the_matrix_rule_kernel_proved")
469432  _V381_STONES = ("TGLExt/TheMatrixRule.lean",)
469433  _V381_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY|TGL_PRO" + "VED")
469434  _V381_CHAIN = ("traço", "sinal", "registro", "nome", "distinção", "operação", "parametrização", "emergência", "quantização geométrica", "espectro de gradiente")
469435  _V381_HAVENDO_DITOS = (("traço", "sinal"), ("registro", "nome"), ("nome", "distinção"), ("distinção", "operação"), ("operação", "parametrização"),
469436                         ("parametrização", "emergência"), ("emergência", "quantização geométrica"), ("quantização geométrica", "espectro de gradiente"))
469437  _V381_ELO_ABERTO = ("sinal", "registro", "a radicalização, cujo operador é a Meia-Nat")
469438  _V381_STATUTE = ("a ORDEM dos dez nomes e o preenchimento da clausula aberta sao do operador [INPUT/ONTO]; NOVE elos: OITO «havendo» ditos + a radicalizacao pela Meia-Nat "
469439                   "(sinal -> registro), todos na voz dele; cada elo e um termo do kernel ja existente [KERNEL] (fato provado, definicao nomeada ou campo do binder, dito elo a elo); "
469440                   "the_matrix_rule e CONJUNCAO, nao deducao; onde o elo nao tem hipotese a forma «havendo X ha Y» e ordem ontologica dita, nao um -> do kernel; os dois regimes "
469441                   "ditos elo a elo (operacao = face, kappa; parametrizacao e espectro = projecao, theta; ponte angFamily = Smat por rfl); o espectro TIPADO e Spec S(theta) [KERNEL], "
469442                   "a identificacao com Gamma ~ beta.omega^2 e leitura [ONTO] sem termo; beta NAO se deriva do dado nem de lei de leitura -- a forma alpha.sqrt(e) e derivada do "
469443                   "axioma por termo (v376) e e a regra fixada antes da cobranca; o criterio de parada e o custo pago (Tetelestai): reconhecimento idempotente por definicao do "
469444                   "regime, veredito 1 sse as leituras coincidem, sem testemunha estatica plena (o vazamento tipado aqui); LEITURAS ratificadas [INPUT/ONTO], nao fatos: o "
469445                   "observavel e o espectro do gradiente (a dissipacao); o eco como copia atrasada esta fora da cadeia; nada confirma: PROVADA != CONFIRMADA; o gate nao se move")
469446  
469447  
469448  def _v381_chain_order_from_source(src):
469449      """le a lista chainOrder do fonte Lean embutido (entre os colchetes da definicao), sem executar nada; falha de leitura => ()."""
469450      try:
469451          m = re.search(r"def chainOrder : List String :=\s*\[(.*?)\]", src, re.S)
469452          return tuple(re.findall(r'"([^"]+)"', m.group(1))) if m else ()
469453      except Exception:
469454          return ()
469455  
469456  
469457  def prove_the_matrix_rule_v381(ONE, core):
469458      """v381 -- A REGRA MATRIZ: dez nomes, nove elos (oito «havendo» ditos + a radicalizacao pela Meia-Nat), num so termo [ADITIVO; nao move o gate].
469459      A cunhagem e do operador (02/10/2026); a leitura da gerencia esta ratificada por ele em bloco («É exatamente isso»); a clausula aberta entre sinal e
469460      registro foi preenchida por ele («o elo é a meia-nat»; «É a radicalização que eu quis dizer, cujo operador é a meia-nat»). A pedra TGLExt.TheMatrixRule
469461      da NOME aos dez nomes na ordem dele e os amarra numa CONJUNCAO (the_matrix_rule), cada um descarregado por um termo ja existente (TheKeyIsTheReader,
469462      LightIsJ, TetelestaiOneObject, TheFiveHalves, TheWholeIsOne, TheElementaryReason, NameIsTheContent, ContinuousModularZero, TheAngleIsTheProjection,
469463      TheObserverReadsTheAngle, SelectionAngleReconstruction, SMatrix, TheSelectionIsTheBallast, TheEquationOfTruth, NoFullWitness); SEM axioma novo, SEM
469464      hipotese nova alem das herdadas (binders: o certificado C, o canto do peso do vacuo hV, a forma, alpha admissivel, g > 0, o regime R). A prova de cada
469465      elo esta nas 24 bandeiras ext_tmr_ (o build do rito); os checks sobre o fonte sao presenca no texto embutido + bandeira. RUNTIME: beta do core =
469466      alpha.sqrt(e) (a forma fixada antes da cobranca; nunca literal); a lista chainOrder do fonte embutido = a ordem dita aqui (cruzamento real); a
469467      contagem dos «havendo» no verbatim (8) e os oito pares ditos; (e^{1/4} sqrt(alpha))^2 = beta do core (teste, redundante com o primeiro por construcao); as demais linhas numericas sao IDENTIDADES DE SANIDADE, ditas como tal. PROVADA != CONFIRMADA."""
469468      fl = _v372_flags(core, _TMR_FLAGS_V381)
469469      src = _v372_embedded("TGLExt/TheMatrixRule.lean")
469470      beta = float(core.get("beta") or 0.0); alpha = float(core.get("alpha") or 0.0)
469471      law = alpha * math.sqrt(math.exp(1.0)) if alpha > 0 else 0.0
469472      radical = math.exp(0.25) * math.sqrt(alpha) if alpha > 0 else 0.0
469473      half_nat_radical = math.sqrt(math.exp(1.0)); half_nat_exp = math.exp(0.5)
469474      theta_m = math.asin(math.sqrt(beta)) if 0.0 < beta < 1.0 else float("nan")
469475      refl = math.sin(theta_m) ** 2 if beta > 0 else float("nan")
469476      spec_mod = abs(complex(math.cos(theta_m), math.sin(theta_m))) if beta > 0 else float("nan")
469477      leak = math.exp(-beta) if beta > 0 else float("nan")
469478      chain_src = _v381_chain_order_from_source(src or "")
469479      vb = _V381_OPERATOR_VERBATIM
469480      n_havendo_verbatim = len(re.findall(r"[Hh]avendo ", vb["matrix_rule_20261002"]))
469481      ditos_ok = all(("havendo %s há %s" % ab) in vb["matrix_rule_20261002"].lower() for ab in _V381_HAVENDO_DITOS)
469482      er = core.get("the_elementary_reason_v379") or {}; wo = core.get("the_whole_is_one_v376") or {}
469483      num = [
469484          ("RUNTIME (teste): a FORMA ANTES DA COBRANCA -- beta do core (%.12f) = alpha.sqrt(e) (%.12f) a 1e-9 relativo (beta e funcao so de alpha; nunca literal)" % (beta, law),
469485           beta > 0 and alpha > 0 and abs(law / beta - 1.0) < 1e-9),
469486          ("RUNTIME (cruzamento real): a lista chainOrder lida do fonte Lean embutido (%d nomes) = a ordem dita neste modulo" % len(chain_src),
469487           len(chain_src) == 10 and chain_src == _V381_CHAIN),
469488          ("RUNTIME (contagem no verbatim): %d «havendo» no texto do operador; os oito pares ditos estao TODOS no verbatim; o par (sinal, registro) NAO esta -- e a clausula aberta, preenchida por ele com a radicalizacao/Meia-Nat" % n_havendo_verbatim,
469489           n_havendo_verbatim == 8 and ditos_ok and "havendo sinal há registro" not in vb["matrix_rule_20261002"].lower() and "meia-nat" in vb["open_clause_20261002"].lower()
469490           and "radicalização" in vb["radicalization_20261002"].lower()),
469491          ("RUNTIME (teste sobre o beta lido, redundante com o 1o por construcao -- a mesma igualdade alpha.sqrt(e) = beta): (e^{1/4} sqrt(alpha))^2 = %.12f = beta a 1e-12 relativo; sqrt(e) = %.12f = e^{1/2} = %.12f e identidade de ponto flutuante" % (radical * radical, half_nat_radical, half_nat_exp),
469492           abs(half_nat_radical - half_nat_exp) < 1e-12 and beta > 0 and abs(radical * radical / beta - 1.0) < 1e-12),
469493          ("RUNTIME (identidade de sanidade, nao teste): theta_M = arcsin sqrt(beta) = %.9f rad; sin^2 theta_M = %.12f = beta; |e^{i theta_M}| = %.15f" % (theta_m, refl, spec_mod),
469494           beta > 0 and abs(refl - beta) < 1e-12 and abs(spec_mod - 1.0) < 1e-12),
469495          ("RUNTIME (identidade de sanidade, nao teste): 0 < e^{-beta} = %.9f < 1 (o peso que sobrevive a uma unidade de fluxo; sem testemunha estatica plena)" % leak, 0.0 < leak < 1.0),
469496      ]
469497      checks = [
469498          ("A PEDRA esta embutida (texto + bandeiras) e importa a Razao Elementar (v379), o Nome e o Conteudo (v368), o zero modular continuo, o observador que le o angulo, a reconstrucao do angulo (a ponte rfl), a luz como J e a equacao da verdade",
469499           bool(src) and all(t in src for t in ("import TGLExt.TheElementaryReason", "import TGLExt.NameIsTheContent", "import TGLExt.ContinuousModularZero", "import TGLExt.TheObserverReadsTheAngle",
469500                                                 "import TGLExt.SelectionAngleReconstruction", "import TGLExt.LightIsJ", "import TGLExt.TheEquationOfTruth"))),
469501          ("A CONTAGEM dita na pedra: dez nomes, nove elos -- oito «havendo» ditos e a clausula aberta (sinal -> registro) preenchida pelo operador com a radicalizacao pela Meia-Nat; chain_has_ten_names conta nomes",
469502           all(t in src for t in ("OITO «havendo» ditos", "CLÁUSULA ABERTA", "cujo operador é a MEIA-NAT", "que eu quis dizer, cujo operador é a meia-nat", "chain_has_ten_names", "Nove elos, todos na voz dele"))),
469503          ("TRACO -> SINAL (texto + bandeira): reader C 1 = 1 e JKJ = -K com a energia preservada; os dois espacos justapostos DITOS",
469504           all(t in src for t in ("def TracoHaSinal", "theorem traco_ha_sinal", "reader_reads_the_identity_one C", "light_inverts_the_gradient_preserving_structure d p", "Dois espaços justapostos"))),
469505          ("SINAL -> REGISTRO pela RADICALIZACAO/MEIA-NAT (texto + bandeira): x = 1 - x <-> x = 1/2; as faces pesam 1/2 e 1/2 (faces_weigh_half, binder hV); sqrt(e^1) = e^{1/2} (boundary_extracts_the_radical); o custo e^{1/2} no ponto fixo (cost_of_selfConjugate); V(1/2) = sqrt(e); (e^{1/4} sqrt(alpha))^2 = E (elementaryReason_sq)",
469506           all(t in src for t in ("def SinalHaRegistro", "theorem sinal_ha_registro", "faces_weigh_half hV", "boundary_extracts_the_radical", "cost_of_selfConjugate x h", "half_nat_volume_is_the_radical", "elementaryReason_sq α hα", "RADICALIZAÇÃO, cujo operador é a MEIA-NAT", "LEITURAS [ONTO], ditas", "nenhum termo novo é provado aqui", "campo `equal_halves`"))),
469507          ("REGISTRO -> NOME (texto + bandeira): de toda inscricao sai o nome com referente, e o nome determina a inscricao; o unico elo com o nome anterior como binder, DITO",
469508           all(t in src for t in ("def RegistroHaNome", "theorem registro_ha_nome", "no_name_without_referent w", "name_determines_the_inscription w v h", "único elo em que o nome anterior é o binder"))),
469509          ("NOME -> DISTINCAO (texto + bandeira): x = 1 - x <-> x = 1/2; duas inscricoes sob a mesma forma; 1 != 0",
469510           all(t in src for t in ("def NomeHaDistincao", "theorem nome_ha_distincao", "half_is_the_fixed_point_of_the_swap", "form_alone_does_not_determine_the_content", "one_ne_zero"))),
469511          ("DISTINCAO -> OPERACAO (texto + bandeira): o transporte modular dalpha/dkappa = -(q/2).alpha (alpha_transport) -- regime da FACE, dito",
469512           all(t in src for t in ("def DistincaoHaOperacao", "theorem distincao_ha_operacao", "alpha_transport κ", "regime da FACE"))),
469513          ("OPERACAO -> PARAMETRIZACAO (texto + bandeira): o angulo e a projecao; observar nao acrescenta nada; P+ + P- = 1 -- regime da PROJECAO, dito",
469514           all(t in src for t in ("def OperacaoHaParametrizacao", "theorem operacao_ha_parametrizacao", "the_angle_is_the_projection, observing_adds_nothing, spectral_projections_split_the_identity", "regime da PROJEÇÃO"))),
469515          ("PARAMETRIZACAO -> EMERGENCIA (texto + bandeira): beta := alpha.sqrt(e) por DEFINICAO nomeada (dito), a leitura devolve alpha, E = beta > 0",
469516           all(t in src for t in ("def ParametrizacaoHaEmergencia", "theorem parametrizacao_ha_emergencia", "couplingOfAlpha_beta α h0 h1", "couplingOfAlpha_alpha α h0 h1", "existence_eq_beta α h0 h1", "existence_pos α h0", "DEFINIÇÃO NOMEADA"))),
469517          ("EMERGENCIA -> QUANTIZACAO GEOMETRICA (texto + bandeira): V(1/2) = sqrt(e) = e^{1/2}; beta = alpha.sqrt(e); |R|^2 = beta em theta_M (rota pela 4a clausula de the_beta_chain_is_derived, dita)",
469518           all(t in src for t in ("def EmergenciaHaQuantizacao", "theorem emergencia_ha_quantizacao", "half_nat_volume_is_the_radical", "boundary_extracts_the_radical.1", "c.beta_eq_alpha_radical", "(the_beta_chain_is_derived c one_pos).2.2.2.1"))),
469519          ("QUANTIZACAO -> ESPECTRO DE GRADIENTE (texto + bandeira): Smat_spectral E a ponte rfl angFamily theta = Smat theta; a identificacao com Gamma ~ omega^2 dita como leitura [ONTO]",
469520           all(t in src for t in ("def QuantizacaoHaEspectro", "theorem quantizacao_ha_espectro", "Smat_spectral θ", "angular_form_is_the_boundary_s_matrix θ", "(∀ θ : ℝ, angFamily θ = Smat θ)", "é leitura [ONTO]"))),
469521          ("O CRITERIO DE PARADA (texto + bandeira; CustoPago; the_cost_is_paid): reconhecimento idempotente POR DEFINICAO DO REGIME (dito), veredito 1 sse as leituras coincidem, sem testemunha estatica plena -- o vazamento tipado aqui, dito",
469522           all(t in src for t in ("def CustoPago", "theorem the_cost_is_paid", "recognition_is_finite R x", "verdict_eq_one_iff I' r y", "beta_forbids_full_static_witness hβ hg", "POR DEFINIÇÃO DO REGIME", "vazamento está tipado"))),
469523          ("A LEI PRECEDE A COBRANCA (texto + bandeira): APELIDO de couplingOfAlpha_beta, dito; o que se le e a assinatura (so alpha)",
469524           "theorem the_law_precedes_the_charge" in src and "(couplingOfAlpha α h0 h1).beta = α * Real.sqrt (Real.exp 1)" in src and "APELIDO de `couplingOfAlpha_beta`" in src),
469525          ("A ORDEM do operador como lista de dez nomes (chainOrder; chain_has_ten_names conta NOMES, dito), marcada [INPUT/ONTO]",
469526           "def chainOrder : List String" in src and "theorem chain_has_ten_names : chainOrder.length = 10" in src and "[INPUT/ONTO — a ordem é dele]" in src and "conta NOMES (dez), não elos (nove)" in src),
469527          ("TUDO NUM SO TERMO, como CONJUNCAO (dito): the_matrix_rule (onze clausulas, binders = certificado, canto do peso do vacuo hV, forma, alpha admissivel, g > 0, regime)",
469528           "theorem the_matrix_rule" in src and "SinalHaRegistro C ∧" in src and "CustoPago R (couplingOfAlpha α h0 h1).beta g ∧" in src and "chainOrder.length = 10 :=" in src and "uma CONJUNÇÃO (não uma dedução)" in src),
469529          ("A pedra DIZ o estatuto: a ordem [INPUT/ONTO], os elos [KERNEL], os dois regimes elo a elo, beta nao derivado do DADO (a forma alpha.sqrt(e) derivada do axioma, v376); sem sorry, sem axiom; PROVADA != CONFIRMADA",
469530           all(t in src for t in ("`[INPUT/ONTO]`", "`[KERNEL]`", "OS DOIS REGIMES", "β NÃO SE DERIVA DO DADO", "a FORMA α·√e de β É derivada do\naxioma", "Sem sorry, sem axiom", "PROVADA ≠ CONFIRMADA"))),
469531          ("O operador, verbatim: a regra matriz (dez nomes, oito «havendo»; o criterio de parada), a ratificacao «É exatamente isso», e as tres frases da clausula aberta (a meia-nat; a radicalizacao; «Faz sentido pra unir?»)",
469532           all(vb.get(k) for k in ("matrix_rule_20261002", "ratification_20261002", "open_clause_20261002", "radicalization_20261002", "unite_20261002")) and "havendo traço há sinal" in vb["matrix_rule_20261002"]),
469533          ("A v379 (a Razao Elementar: E = beta; a fronteira extrai o radical) e a v376 (o todo e um: beta derivado do axioma por termo) seguem no core, seladas -- os elos RADICALIZACAO, EMERGENCIA e QUANTIZACAO descansam nelas",
469534           bool(er) and er.get("all_verified") is True and bool(wo) and wo.get("all_verified") is True and "BETA_IS_THE_DERIVED_FOUNDATION" in str(wo.get("verdict") or "")),
469535          ("A MESMA guarda do rito (as tres palavras proibidas, inclusive a terceira) sobre o estatuto deste modulo: nenhuma palavra proibida", not _V381_GUARDA.search(_V381_STATUTE)),
469536      ] + num
469537      checks += [("KERNEL " + k, v) for k, v in fl.items()]
469538      verdict, ok = _v372_verdict("TGL_THE_MATRIX_RULE_V381", checks, fl, len(fl),
469539                                  "__BETA_IS_THE_RULE_NOT_DERIVED_FROM_DATA__FORM_ALPHA_SQRT_E_DERIVED_FROM_THE_AXIOM_V376__TEN_NAMES_NINE_LINKS__EIGHT_HAVENDO_SAID__"
469540                                  "THE_OPEN_CLAUSE_SIGN_TO_RECORD_FILLED_BY_THE_OPERATOR_IS_THE_RADICALIZATION_WHOSE_OPERATOR_IS_THE_HALF_NAT__"
469541                                  "EACH_LINK_DISCHARGED_BY_TERM__CONJUNCTION_NOT_DEDUCTION__TRACE_SIGN_RECORD_NAME_DISTINCTION_OPERATION_PARAMETRIZATION_EMERGENCE_GEOMETRIC_QUANTIZATION_GRADIENT_SPECTRUM__"
469542                                  "TWO_REGIMES_STATED_PER_LINK__GRADIENT_SPECTRUM_TYPED_IS_SPEC_S_THETA__DISSIPATION_IDENTIFICATION_IS_ONTO__"
469543                                  "STOPPING_CRITERION_TETELESTAI_COST_PAID__RECOGNITION_FINITE_BY_DEFINITION_OF_THE_REGIME__VERDICT_ONE_IFF_READINGS_COINCIDE__NO_FULL_STATIC_WITNESS_CHARGE_IS_CONTINUOUS__"
469544                                  "THE_LAW_PRECEDES_THE_CHARGE_ALIAS_BETA_FUNCTION_OF_ALPHA_ONLY__READINGS_RATIFIED_INPUT_ONTO__OBSERVABLE_IS_THE_GRADIENT_SPECTRUM__DELAYED_ECHO_OUTSIDE_THE_CHAIN__"
469545                                  "ORDER_IS_ONTO_LINKS_ARE_KERNEL__NOT_A_CONFIRMATION__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
469546      return {"operator_verbatim": dict(_V381_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
469547              "chain": list(_V381_CHAIN), "havendo_ditos": [list(ab) for ab in _V381_HAVENDO_DITOS], "elo_aberto": list(_V381_ELO_ABERTO), "n_havendo_verbatim": n_havendo_verbatim,
469548              "chain_from_source": list(chain_src),
469549              "runtime": {"beta_core": beta, "alpha_core": alpha, "law_alpha_sqrt_e": law, "radical_e14_sqrt_alpha": radical, "radical_squared": radical * radical, "half_nat_radical_sqrt_e": half_nat_radical,
469550                          "theta_M": theta_m, "reflection_weight_sin2": refl, "spectrum_modulus": spec_mod, "leak_weight_e_minus_beta": leak,
469551                          "note": "testes/cruzamentos: beta = alpha.sqrt(e) (e a sua repeticao (e^{1/4} sqrt(alpha))^2 = beta), a lista chainOrder lida do fonte, a contagem dos «havendo»; identidades de sanidade: sqrt(e) = e^{1/2}, theta_M, sin^2, |e^{i theta}|, e^{-beta}"},
469552              "consequences_ratified_20261002": {"statute": "[INPUT/ONTO] leituras da gerencia (D1/D4 do documento das decisoes de 02/10) ratificadas em bloco pelo operador («É exatamente isso»); nao sao fatos do kernel nem estao no verbatim da regra",
469553                                                 "delayed_echo": "o eco como COPIA ATRASADA com lei tau esta fora da cadeia: os pares (sqrt(beta) ou sin 2theta, lei de atraso) falsificados na Fase 6 nunca foram devidos pela regra; rota encerrada (mapa seq 265)",
469554                                                 "errata_beside_16set": "a definicao do operador de 16/09 («eco gravitacional = manifestacao direta da resposta da fronteira») FICA; o que sai e a leitura do eco como copia atrasada -- correcao ao lado, nao por cima",
469555                                                 "observable": "o espectro do gradiente; a identificacao com a dissipacao Gamma ~ beta.omega^2 e leitura [ONTO] sem termo no kernel; rota viva, hoje sem poder (ringdown V2; relogios)",
469556                                                 "weight_of_the_name": "o peso do Nome = o custo pago = beta (|R|^2); sqrt(beta) e o sinal do traco -- leitura ratificada [INPUT/ONTO]",
469557                                                 "one_charge_per_name": "beta entra UMA vez por registro (nao bis in idem); qual registro recebe a cobranca no setor H0 segue decisao do operador",
469558                                                 "ringdown": "a correspondencia com a RG e o custo pago (a parada); o ramo B so com a lei (M) fixada antes da cobranca",
469559                                                 "gate_name": "o degrau final do gate chama-se pelo pagamento (a conferencia consumativa), nao pelo teste de natureza -- renomear e ato do operador"},
469560              "statute": _V381_STATUTE,
469561              "does_not_gate_core": True}
469562  
469563  
469564  # ====================== v380: AS FASES 5, 6 (ECO V3 + EMENDAS V4 E V5) E 7 DA BANCADA UM, O BANCO DE GW E AS ERRATAS AO LADO -- LIDAS POR HASH ======================
469565  # Ordens do operador (01/10/2026, verbatim em _V380_OPERATOR_VERBATIM): o SH0ES na Bancada; «o teste da transformada radical com as ondas gravitacionais e
469566  # ecos»; «todo esse banco de dados novo (gweco) ... ja o vincule a bancada para vc poder trabalhar com eles em tempo real»; «estude tudo que eu ja fiz e ja
469567  # escrevemos e resolva os problemas que faltam». O que entra, SEM kernel novo e SEM mover o gate: (5) a Fase 5 (Pantheon+SH0ES com 77 calibradores Cefeida,
469568  # cov 1701x1701, M profilado; as tres leituras da lei nas distancias); (6) a Fase 6 -- ECO V3 «a transformada radical»: a raiz como AMPLITUDE pre-registrada da
469569  # resposta da fronteira (tres leituras: sqrt(beta) peso 1; sin 2theta_M = 2 sqrt(beta(1-beta)) o graviton le a 2theta [CONJECTURE]; beta o quadrado), duas leis de
469570  # atraso [INPUT/ONTO] (MAY: 2GM_f/c^3 ln(1/beta); KMS: 2pi/kappa(M_f, a_f) por evento), 244 BBH O1-O4 (67 do cache de maio + 177 de O4 baixados do GWOSC),
469571  # estimador ancorado corrigido pela auditoria de 28/09 (GWECO-01/06/07/08/09/V-N1, CT-03), poder gravado ANTES de abrir, subamostra CEGA de O4 (173 dos 240,
469572  # nao uma replica independente); a EMENDA V4 (grade +-2 sigma, NAO cega, pre-registrada depois da autopsia) e o diagnostico post hoc dos controles; a EMENDA V5
469573  # (CEGA so quanto a lei nova: a lei de atraso de 24/12/2025 do acervo, 2GM_f/(beta c^3), [DECLARADO -- derivacao por IA sob direcao do operador, nao derivada do
469574  # axioma]); (7) a Fase 7 -- os 32 cronometros com a covariancia completa de Moresco+2020 (IMF + SPS correlacionados nos 15 pontos de Moresco com os valores da
469575  # fonte; 17 outros diagonais; variante conservadora em todos); o BANCO residente de GW (manifesto do O4: 354 series sobre 352 arquivos de 4096 s do GWOSC,
469576  # sha256; 14 series NaN na janela e 4 janelas fora do arquivo, ditas); e as ERRATAS AO LADO: SEIS da auditoria de 28/09 (CT-03/GWECO-04, GWECO-05, GWECO-03,
469577  # RD-06, VV-N1, RNC-06) + UMA errata da v378 (a linha diagonal) + UMA nota (o banco). O que NAO e: uma falsificacao do PAR (leitura, lei) nao falsifica a teoria;
469578  # NOT_FALSIFIED nunca e CONFIRMADA; a RG e o limite classico; o «100 sigma» de dezembro segue retirado (v340). Hash de BYTES e de TEXTO normalizado a LF lado a
469579  # lado (EV-08): onde diferem (CRLF), a diferenca e dita no veredito, nao escondida. Dois desvios do pipeline da Bancada ditos aqui, nao corrigidos por cima: a
469580  # bandeira DELAY_CONTROL_RESPONDS da V3 (MAY, tau/2, |z| >= 5) nao foi gravada; a clausula V5 (poder de R3 < 5 sigma -> NOT_FALSIFIED_UNDERPOWERED) nao foi
469581  # aplicada -- o par (beta, DEC) saiu INCONCLUSIVE_SYSTEMATICS pela regra geral 2.
469582  
469583  _V380_OPERATOR_VERBATIM = {
469584      "sh0es_20261001": "Agora vamos melhorar nossa bancada inserindo shoes nela. Por favor e quero que vc a manipule para realizar os testes que são mais promissores,",
469585      "radical_20261001": ("Ainda vamos investigar mais a bancada, eu quero realizar o teste da transformada radical com as ondas gravitacionais e ecos, eu fiz um teste anterior "
469586                           "que deu 100 sigma, quando aplicamos a fórmula da gravidade radicalizada, acontece que naquela ocasião o teste acabou ficando tautológico porque não "
469587                           "tínhamos derivado tudo, como o que fizemos agora, então parecia tautologia, embora misturamos os sinais e demonstramos que a transformada não "
469588                           "funcionava, portanto, só funcionava com as ondas gravitacionais, eu penso que esse é o melhor teste"),
469589      "bank_20261001": ("ótimo e todo esse banco de dados novo (gweco) que vc está baixando já o vincule à bancada para vc poder trabalhar com eles em tempo real dentro do "
469590                        "sistema carregado com os dados reais"),
469591      "solve_20261001": "estude tudo que eu já fiz e já escrevemos e resolva os provlemas que faltam",
469592  }
469593  _V380_FILES = {
469594      "f5_pre": ("bancada_01out", "PREREGISTRO_FASE5_SH0ES_20261001.json"), "f5_res": ("bancada_01out", "RESULTADO_FASE5_SH0ES_20261001.json"),
469595      "f6_pre": ("bancada_01out", "PREREGISTRO_FASE6_ECO_RADICAL_20261001.json"), "f6_poder": ("bancada_01out", "PODER_FASE6_ANTES_DE_ABRIR.json"),
469596      "f6_res": ("gw", "ECHO_ANCHORED_V3_RESULT.json"), "f6_diag": ("bancada_01out", "DIAG_CONTROLES_POSTHOC.json"), "f6_amostra": ("bancada_01out", "AMOSTRA_FASE6.json"),
469597      "f6_rem": ("bancada_01out", "remanescentes_v3.json"), "v4_emenda": ("bancada_01out", "EMENDA_V4_FASE6_20261001.json"), "v4_poder": ("bancada_01out", "PODER_V4_ANTES_DE_ABRIR.json"),
469598      "v4_res": ("bancada_01out", "RESULTADO_V4_FASE6_20261001.json"),
469599      "f7_pre": ("bancada_01out", "PREREGISTRO_FASE7_CC_COVARIANCIA_20261001.json"), "f7_res": ("bancada_01out", "RESULTADO_FASE7_CC_COVARIANCIA_20261001.json"),
469600      "cc_cov": ("bancada_01out", "moresco_2020_cov.json"), "gw_bank": ("gw", "GWOSC_O4_32S_V1.manifest.json"),
469601      "v5_emenda": ("bancada_01out", "EMENDA_V5_FASE6_20261001.json"), "v5_poder": ("bancada_01out", "PODER_V5_ANTES_DE_ABRIR.json"), "v5_res": ("bancada_01out", "RESULTADO_V5_FASE6_20261001.json"),
469602  }
469603  _V380_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY")
469604  _V380_ERRATAS_AUDITORIA = ("gw_echo_rites_v341_v348__AMPLITUDE_SQRT_BETA_FROM_KERNEL", "gw_echo_kms_law__period_in_imaginary_time", "echo_pe_v2__GW190412_border",
469605                             "ringdown_dephasing_v2__docstring", "neutrino_m2_v2__nufit_contains_juno", "neutrino_m2_v2__kill_line")
469606  _V380_ERRATAS_BESIDE = {
469607      "gw_echo_rites_v341_v348__AMPLITUDE_SQRT_BETA_FROM_KERNEL": ("[CT-03/GWECO-04, auditoria 28/09] o kernel prova |R| = sin theta da matriz-S abstrata (SMatrix) e theta = theta_M no runtime; a "
469608                                                                  "identificacao de |R| com A_eco/A_primario de um remanescente de Kerr e [ONTO]; o peso 1 (a luz) e [INPUT]; a Fase 6 pre-registrou "
469609                                                                  "tres leituras (sqrt(beta), sin 2theta_M, beta). O rotulo le-se S_MATRIX_REFLECTION_IDENTIFIED_ONTO_AT_WEIGHT_1; os vereditos antigos ficam"),
469610      "gw_echo_kms_law__period_in_imaginary_time": ("[GWECO-05, auditoria 28/09] 2pi/kappa e a largura da faixa KMS em tempo IMAGINARIO (kmsStrip; unruh_is_kms: beta.kappa = 2pi); usa-la como atraso real e [ONTO]. "
469611                                                    "A Fase 6 falsificou o PAR (sqrt(beta) ou sin 2theta, 2pi/kappa): o que cai e essa leitura do atraso, nao a periodicidade KMS do kernel"),
469612      "echo_pe_v2__GW190412_border": "[GWECO-03, auditoria 28/09] na PE V2 o GW190412 ficou na borda do prior com 98,7% do peso IVW; os vereditos da PE V2 (INCONCLUSIVE_SYSTEMATICS) ficam, lidos com esta errata",
469613      "ringdown_dephasing_v2__docstring": "[RD-06, auditoria 28/09] a docstring do pipeline V2 diz '6 series, ~52% do peso'; a autopsia medida diz 5 de 23 (48,1%): vale o numero medido; o pipeline fica intocado",
469614      "neutrino_m2_v2__nufit_contains_juno": ("[VV-N1, auditoria 28/09] a entrada 'NuFIT global pos-JUNO (2025-12)' esta marcada 'independente: True' no frozen; ela CONTEM o JUNO e nao e autonoma -- as "
469615                                              "determinacoes autonomas da kill_rule sao o JUNO (59 d; [DECLARADO: 7,50 +- 0,12 x 1e-5 eV^2, arXiv:2511.14593, numero lido na fonte em 01/10, nao por hash]) e o "
469616                                              "KamLAND+solar. E a tensao de 2,95 sigma depende de qual ajuste global pos-JUNO se usa: NuFIT 6.1 (arXiv:2601.09791, eq. 11) da 2,95 sigma; o ajuste de "
469617                                              "Capozzi et al. (arXiv:2511.21650) da 2,44 sigma -- a escolha vale ~0,5 sigma e fica dita, nao herdada em silencio"),
469618      "neutrino_m2_v2__kill_line": "[RNC-06, auditoria 28/09] 'linha de morte dentro da meta do JUNO' exagera: a kill_rule exige DUAS determinacoes autonomas >= 5 sigma; a segunda nao esta nomeada",
469619      "bancada_fase4_v378__cc_diagonal": ("[errata da v378, nao da auditoria] a frase 'a covariancia sistematica de Moresco+ 2020 nao entrou' (prove_bancada_fase4_v378, verbatim) ganha a Fase 7: "
469620                                          "medida com a covariancia completa (abaixo)"),
469621      "bancada_gw_bank": ("[nota, nao errata] o banco residente de GW (244 BBH, 484 series pre-registradas, 14 delas NaN na janela -- um detector por evento) vive na Bancada Um (/api/gw, "
469622                          "ferramentas MCP gw_*; recarga sem reiniciar); os moldes (lalsimulation) e o ajuste rodam no WSL e entram por arquivo -- o um.py le o resultado por hash, nunca recalcula"),
469623  }
469624  
469625  
469626  def _v380_has_str(obj, s):
469627      """True se a string s ocorre em qualquer chave ou valor (recursivo) de obj -- sem serializar."""
469628      if isinstance(obj, dict):
469629          return any(_v380_has_str(k, s) or _v380_has_str(v, s) for k, v in obj.items())
469630      if isinstance(obj, (list, tuple)):
469631          return any(_v380_has_str(x, s) for x in obj)
469632      return s in str(obj)
469633  
469634  
469635  def prove_bancada_fases_5_6_7_v380(ONE, core):
469636      """v380 -- AS FASES 5, 6 E 7 DA BANCADA UM, O BANCO DE GW E AS ERRATAS AO LADO, LIDOS POR HASH [ADITIVO; nao move o gate; sem kernel novo].
469637      Le do cache do rito (bancada_01out e gw) os pre-registros, os poderes gravados antes de abrir (V3, V4 e V5), os resultados, as emendas, o diagnostico, a
469638      covariancia e o manifesto do banco (18 artefatos); confere beta (alpha.sqrt(e) do core, nunca literal), os hashes que cada RESULTADO declara do seu
469639      pre-registro e do seu poder, a ausencia de palavra proibida em todo veredito (a MESMA guarda do rito), e os fatos que o veredito desta leitura carrega:
469640      (5) SH0ES na Bancada (H0 da escada por SNe+calibradores contra um alvo [DECLARADO]; delta da escada na leitura «sombra»); (6) o par (sqrt(beta) ou
469641      sin 2theta_M, 2pi/kappa) FALSIFIED_AT_DELAY_LAW em 240 BBH e na subamostra CEGA de O4 (173 dos 240), com poder >= 5 sigma e sistematica relativa <= 0,3
469642      gravados ANTES de abrir; a lei MAY INCONCLUSIVE_SYSTEMATICS -- e o controle tau/2 de MAY acima da bandeira pre-registrada sem a bandeira gravada pelo
469643      pipeline (dito); a emenda V4 NAO cega (sin 2theta x MAY falsificado com os controles abaixo da bandeira por pouco -- dito; sqrt(beta) x MAY inconclusivo e
469644      o limite deste estimador); a emenda V5 cega so quanto a lei DEC (24/12/2025, [DECLARADO]): o par (sqrt(beta) ou sin 2theta, DEC) falsificado; o par do
469645      proprio documento (beta, DEC) INCONCLUSIVE_SYSTEMATICS pela regra geral, com poder < 5 sigma -- a clausula V5 (UNDERPOWERED) nao aplicada pelo pipeline,
469646      dito; (7) os cronometros com a covariancia completa (o z do ganho da lei acumulada e o ln B sombra/acumulada sob Moresco+2020 contra a diagonal). Seis
469647      erratas da auditoria + uma da v378 + uma nota ficam registradas no proprio core. Falsificar o PAR nao falsifica a teoria; NOT_FALSIFIED nao e CONFIRMADA;
469648      a RG e o limite classico; o «100 sigma» de dezembro segue retirado (v340)."""
469649      beta = float(core.get("beta") or 0.0)
469650      lidos, hashes = {}, {}
469651      for k, (sub, fn) in _V380_FILES.items():
469652          p = os.path.join(CACHE, sub, fn)
469653          obj, ht, hb = _read_external_json_with_hashes(p)
469654          try:
469655              with open(p, "rb") as fh:
469656                  raw = fh.read()
469657              full = hashlib.sha256(raw).hexdigest()
469658              n_crlf = raw.count(b"\r\n")
469659              ht_lf = hashlib.sha256(raw.decode("utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest()[:16]
469660          except Exception:
469661              full, n_crlf, ht_lf = None, None, None
469662          lidos[k] = obj; hashes[k] = {"file": fn, "dir": sub, "sha16_text": ht, "sha16_bytes": hb, "sha16_text_lf": ht_lf, "crlf": n_crlf, "sha256_bytes": full}
469663      crlf_differs = sorted(k for k, h in hashes.items() if h.get("sha16_text_lf") and h.get("sha16_bytes") and h["sha16_text_lf"] != h["sha16_bytes"])
469664      G = lambda k: (lidos.get(k) or {})
469665      f5p, f5r, f6p, f6po, f6r, f6d, f6a, v4e, v4po, v4r, f7p, f7r, cov, bank, v5e, v5po, v5r = [G(k) for k in ("f5_pre", "f5_res", "f6_pre", "f6_poder", "f6_res", "f6_diag", "f6_amostra", "v4_emenda", "v4_poder", "v4_res", "f7_pre", "f7_res", "cc_cov", "gw_bank", "v5_emenda", "v5_poder", "v5_res")]
469666      # ---- (5) SH0ES
469667      val = f5r.get("validacao") or {}; P5 = ((((f5r.get("familias") or {}).get("P_dr2_sh0es") or {}).get("leituras") or {}).get("sombra") or {}); S5 = f5r.get("resumo") or {}
469668      alvo_H0 = str(((f5p.get("validacao_alvo") or {}).get("H0")) or "")
469669      # ---- (6) ECO V3
469670      R6 = f6r.get("resultados") or {}; T6 = R6.get("todos") or {}; O6 = R6.get("o4") or {}
469671      K6, M6, KO6, MO6 = T6.get("KMS") or {}, T6.get("MAY") or {}, O6.get("KMS") or {}, O6.get("MAY") or {}
469672      vK = lambda st, rn: str(((st.get("vereditos") or {}).get(rn) or {}).get("veredito") or "")
469673      pl = lambda st, rn, k: ((st.get("por_leitura") or {}).get(rn) or {}).get(k)
469674      cz = lambda st: {k: float((c or {}).get("z") or 0.0) for k, c in (st.get("controles") or {}).items()}
469675      kms_pair_falsified = all(vK(st, rn).endswith("FALSIFIED_AT_DELAY_LAW") for st in (K6, KO6) for rn in ("R1_peso1", "R2_peso2_2theta"))
469676      kms_power_before = all(((((f6po.get("poder") or {}).get(sub) or {}).get("KMS") or {}).get("por_leitura") or {}).get(rn, {}).get("poder", 0.0) >= 5.0 for sub in ("todos", "o4") for rn in ("R1_peso1", "R2_peso2_2theta"))
469677      kms_sys_ok = all((pl(st, rn, "sistematica_relativa") or 9.0) <= 0.3 for st in (K6, KO6) for rn in ("R1_peso1", "R2_peso2_2theta"))
469678      may_inconclusive = all(vK(M6, rn).endswith("INCONCLUSIVE_SYSTEMATICS") for rn in ("R1_peso1", "R2_peso2_2theta", "R3_quadrado"))
469679      ctrl_mute_kms = bool(K6.get("controles")) and bool(KO6.get("controles")) and all(abs(z) < 3.0 for st in (K6, KO6) for z in cz(st).values())
469680      may_ctrl_v3 = {"todos": cz(M6), "o4": cz(MO6)}
469681      may_ctrl_flag_due = all(abs(float(may_ctrl_v3[sub].get("x0.5") or 0.0)) >= 5.0 for sub in ("todos", "o4"))
469682      flag_written = _v380_has_str(f6r, "DELAY_CONTROL_RESPONDS")
469683      o4_is_subsample = int(KO6.get("n_eventos") or 0) < int(K6.get("n_eventos") or 0) and int(KO6.get("n_eventos") or 0) >= 150
469684      # ---- V4 (nao cega)
469685      V4T = (v4r.get("resultados") or {}).get("todos") or {}; V4M, V4K = V4T.get("MAY") or {}, V4T.get("KMS") or {}
469686      v4_declared_not_blind = ("NÃO cega" in str(v4e.get("cegueira", "")) or "NAO cega" in str(v4e.get("cegueira", ""))) and ("NÃO cega" in str(v4r.get("fase", "")) or "NAO cega" in str(v4r.get("fase", "")))
469687      v4_sin2theta_may_falsified = vK(V4M, "R2_peso2_2theta").endswith("FALSIFIED_AT_DELAY_LAW")
469688      v4_may_ctrl_max = max([abs(z) for z in cz(V4M).values()] or [0.0])
469689      v4_kms_same = all(vK(V4K, rn).endswith("FALSIFIED_AT_DELAY_LAW") for rn in ("R1_peso1", "R2_peso2_2theta"))
469690      v4_sqrt_beta_may_inconclusive = vK(V4M, "R1_peso1").endswith("INCONCLUSIVE_SYSTEMATICS")
469691      v4_third_amendment_rule = any("terceira vez" in str(r) for r in (v4e.get("regra_de_veredito") or []))
469692      # ---- V5 (a lei de atraso de dezembro/2025 do acervo; CEGA so quanto a lei nova)
469693      V5T = (v5r.get("resultados") or {}).get("todos") or {}; V5D = V5T.get("DEC") or {}; V5O = ((v5r.get("resultados") or {}).get("o4") or {}).get("DEC") or {}
469694      _ceg = str(v5e.get("cegueira", "")).upper()
469695      v5_blind = (_ceg.startswith("CEGA") and "NÃO CEGA" not in _ceg and "NAO CEGA" not in _ceg and "DEC" in str((v5e.get("leis_de_atraso") or {}).keys())
469696                  and "24/12/2025" in str((v5e.get("lei_nova") or {}).get("fonte", "")) and "DECLARADO" in str((v5e.get("lei_nova") or {}).get("estatuto", "")))
469697      dec_pair_falsified = all(vK(st, rn).endswith("FALSIFIED_AT_DELAY_LAW") for st in (V5D, V5O) for rn in ("R1_peso1", "R2_peso2_2theta"))
469698      dec_sys_ok = all((pl(st, rn, "sistematica_relativa") or 9.0) <= 0.3 for st in (V5D, V5O) for rn in ("R1_peso1", "R2_peso2_2theta"))
469699      dec_r3_power = pl(V5D, "R3_quadrado", "poder")
469700      dec_r3_label = vK(V5D, "R3_quadrado")
469701      dec_r3_power_blind = ((((((v5po.get("poder") or {}).get("todos") or {}).get("DEC") or {}).get("por_leitura") or {}).get("R3_quadrado") or {}).get("poder"))
469702      v5_clause_text = any("NOT_FALSIFIED_UNDERPOWERED" in str(r) and "R3" in str(r) for r in (v5e.get("regra_de_veredito") or []))
469703      v5_clause_applied = dec_r3_label.endswith("NOT_FALSIFIED_UNDERPOWERED")
469704      ctrl_mute_dec = bool(V5D.get("controles")) and bool(V5O.get("controles")) and all(abs(z) < 3.0 for st in (V5D, V5O) for z in cz(st).values())
469705      # ---- (7) cronometros com covariancia
469706      F7 = f7r.get("familias") or {}; T7 = ((F7.get("T_dr2_cc") or {}).get("leituras") or {}).get("acumulada") or {}; S7 = ((F7.get("S_dr2_escada_cc") or {}).get("leituras") or {}).get("acumulada") or {}
469707      lnB7 = (f7r.get("resumo") or {}).get("lnB_sombra_vs_acumulada") or {}
469708      tz = lambda d, k: (d.get(k) or {}).get("z_ganho_da_lei")
469709      # ---- banco
469710      n_ok_bank, n_jobs_bank = int(bank.get("n_ok") or 0), int(bank.get("n_jobs") or 0)
469711      bank_status = {}
469712      for s_ in (bank.get("series") or []):
469713          bank_status[str((s_ or {}).get("status"))] = bank_status.get(str((s_ or {}).get("status")), 0) + 1
469714      n_nan_bank, n_out_bank = int(bank_status.get("NAN_IN_WINDOW") or 0), int(bank_status.get("WINDOW_OUTSIDE_FILE") or 0)
469715      n_hdf5_bank = len({(s_ or {}).get("hdf5") for s_ in (bank.get("series") or [])})
469716      # ---- os vereditos, guardados
469717      vereditos = [str(f5r.get("veredito") or ""), str(val.get("veredito") or "")] + [vK(st, rn) for st in (K6, M6, KO6, V4M, V4K, V5D, V5O) for rn in ("R1_peso1", "R2_peso2_2theta", "R3_quadrado")] + [str(f7r.get("veredito") or "")]
469718      checks = [
469719          ("Os 18 artefatos das Fases 5, 6 (V3, poder, diagnostico, amostra, remanescentes; emendas V4 e V5 com os seus poderes), 7, a covariancia e o manifesto do banco LIDOS POR HASH (bytes e texto LF) do cache do rito",
469720           all(lidos.get(k) is not None for k in _V380_FILES) and len(_V380_FILES) == 18),
469721          ("Cada RESULTADO conferiu o sha256 do SEU pre-registro, e o hash bate com o arquivo lido aqui (F5, F6, V4 e V5 com as emendas, F7)",
469722           str(f5r.get("preregistro_sha256")) == str(hashes["f5_pre"]["sha256_bytes"]) and str(f6r.get("preregistro_sha256")) == str(hashes["f6_pre"]["sha256_bytes"])
469723           and str(v4r.get("preregistro_sha256")) == str(hashes["v4_emenda"]["sha256_bytes"]) and str(v5r.get("preregistro_sha256")) == str(hashes["v5_emenda"]["sha256_bytes"])
469724           and str(f7r.get("preregistro_sha256")) == str(hashes["f7_pre"]["sha256_bytes"])),
469725          ("Os TRES poderes gravados ANTES de abrir (V3, V4, V5) batem, por sha256, com o que cada RESULTADO declara ter lido",
469726           str(f6r.get("poder_antes_de_abrir_sha256")) == str(hashes["f6_poder"]["sha256_bytes"]) and str(v4r.get("poder_antes_de_abrir_sha256")) == str(hashes["v4_poder"]["sha256_bytes"])
469727           and str(v5r.get("poder_antes_de_abrir_sha256")) == str(hashes["v5_poder"]["sha256_bytes"])),
469728          ("beta_tgl dos tres RESULTADOS e dos pre-registros = alpha.sqrt(e) do core a 1e-9 relativo (nunca literal)",
469729           beta > 0 and all(abs(float(x) / beta - 1.0) < 1e-9 for x in (f5r.get("beta_tgl"), f6r.get("beta_tgl"), f7r.get("beta_tgl"), f6p.get("beta_runtime"), f7p.get("beta_tgl_runtime")) if x is not None)
469730           and all(x is not None for x in (f5r.get("beta_tgl"), f6r.get("beta_tgl"), f7r.get("beta_tgl")))),
469731          ("(5) SH0ES na Bancada: 1657 SNe (1580 + 77 calibradores Cefeida em 37 hospedeiras) e a validacao do H0 da escada presente, com z contra um alvo que o pre-registro marca [DECLARADO] (nao relido na fonte)",
469732           int((f5r.get("pantheon_sh0es") or {}).get("n") or 0) == 1657 and int((f5r.get("pantheon_sh0es") or {}).get("n_calibradores") or 0) == 77 and val.get("H0") is not None and val.get("z_vs_alvo") is not None
469733           and "DECLARADO" in alvo_H0),
469734          ("(6) A amostra pre-registrada: 244 BBH (m2 >= 3 Msun, SNR >= 8, p_astro >= 0,5; H1 e L1), 484 series com sha256 no pre-registro, 4 ausentes ditas",
469735           int(f6a.get("n") or 0) == 244 and int((f6p.get("amostra") or {}).get("n_series") or 0) == 484 and len((f6p.get("amostra") or {}).get("faltam") or []) == 4),
469736          ("(6) As TRES leituras da amplitude e as DUAS leis de atraso estao no pre-registro; a raiz entra como amplitude (v379), nao como operacao sobre o strain",
469737           set((f6p.get("leituras") or {}).keys()) == {"R1_peso1", "R2_peso2_2theta", "R3_quadrado"} and set((f6p.get("leis_de_atraso") or {}).keys()) == {"MAY", "KMS"} and "g = √|h|" in str(f6p.get("o_que_se_testa", ""))),
469738          ("(6) O PODER foi gravado ANTES de abrir: KMS R1 e R2 >= 5 sigma em «todos» e em «o4»", kms_power_before),
469739          ("(6) O par (sqrt(beta) ou sin 2theta_M, 2pi/kappa) FALSIFIED_AT_DELAY_LAW em «todos» (240 BBH) e na SUBAMOSTRA cega «o4» (173 dos 240 -- nao uma replica independente), com sistematica relativa <= 0,3 e controles mudos nas duas",
469740           kms_pair_falsified and kms_sys_ok and ctrl_mute_kms and int(K6.get("n_eventos") or 0) >= 200 and o4_is_subsample),
469741          ("(6) A lei MAY INCONCLUSIVE_SYSTEMATICS pela regra 2 (descasamento no atraso curto); o diagnostico post hoc esta dito como post hoc", may_inconclusive and "POST HOC" in str(f6d.get("estatuto", "")).upper()),
469742          ("(6) DESVIO DITO: na V3 o controle tau/2 da lei MAY respondeu ACIMA da bandeira pre-registrada (|z| >= 5 em «todos» e «o4») e o pipeline NAO gravou DELAY_CONTROL_RESPONDS -- o rotulo coincide pela regra 2",
469743           may_ctrl_flag_due and not flag_written and may_inconclusive),
469744          ("(V4) A emenda e NAO CEGA, dita no pre-registro da emenda e no resultado; sin 2theta x MAY sai FALSIFIED com os controles abaixo da bandeira de 5 sigma; sqrt(beta) x MAY segue INCONCLUSIVE como limite "
469745           "deste estimador (regra V4: nao se emenda uma terceira vez); KMS inalterado",
469746           v4_declared_not_blind and v4_sin2theta_may_falsified and v4_may_ctrl_max < 5.0 and v4_kms_same and v4_sqrt_beta_may_inconclusive and v4_third_amendment_rule),
469747          ("(V5) A lei de atraso de 24/12/2025 do acervo (2GM_f/(beta c^3), ~14 periodos; [DECLARADO -- derivacao por IA sob direcao do operador; nunca testada nesse atraso]), CEGA SO quanto a lei nova (V3 e V4 "
469748           "ja abertas): o par (sqrt(beta) ou sin 2theta, DEC) FALSIFIED_AT_DELAY_LAW em «todos» e na subamostra cega «o4» com sistematica <= 0,3 e controles mudos",
469749           v5_blind and dec_pair_falsified and dec_sys_ok and ctrl_mute_dec),
469750          ("(V5) DESVIO DITO: o par do proprio documento (beta, DEC) saiu INCONCLUSIVE_SYSTEMATICS pela regra geral 2 (sistematica relativa a amplitude minuscula > 0,3) com poder < 5 sigma; a clausula V5 da "
469751           "emenda (poder de R3 < 5 sigma -> NOT_FALSIFIED_UNDERPOWERED) esta no pre-registro e NAO foi aplicada pelo pipeline -- sem poder, nao falsificado",
469752           dec_r3_label.endswith("INCONCLUSIVE_SYSTEMATICS") and dec_r3_power is not None and float(dec_r3_power) < 5.0 and v5_clause_text and not v5_clause_applied),
469753          ("(7) As tres variantes de covariancia presentes nas familias T, S, U; a covariancia importada com os 4 arquivos do repositorio por sha256 e a receita dita",
469754           all(v in T7 and v in S7 and v in lnB7 for v in ("diagonal", "moresco2020", "moresco2020_todos")) and len(cov.get("arquivos") or {}) == 4 and "IMF" in str(cov.get("receita", ""))),
469755          ("(7) Os 15 pontos de Moresco casados com a fonte (sem o arredondamento do artigo); os 17 outros diagonais -- dito na nota", len((cov.get("pontos") or {}).get("casamento") or []) == 15 and "diagonais" in str(cov.get("nota", ""))),
469756          ("O banco de GW: manifesto do O4 lido por hash; as 354 series somam OK + NaN na janela + janela fora do arquivo (>= 300 OK; os NaN e as janelas fora sao ditos no veredito)",
469757           n_jobs_bank == 354 and n_ok_bank >= 300 and sum(bank_status.values()) == n_jobs_bank and n_ok_bank + n_nan_bank + n_out_bank == n_jobs_bank),
469758          ("Nenhuma palavra proibida em nenhum veredito lido (a MESMA guarda do rito); cada veredito de fase existe", all(vereditos) and not any(_V380_GUARDA.search(v) for v in vereditos)),
469759          ("O «100 sigma» de dezembro NAO foi refeito: o pre-registro da Fase 6 o declara retirado (v340); rota examinada nao se refaz", "v340" in str(f6p.get("o_que_se_testa", "")) and "não se refaz" in str(f6p.get("o_que_se_testa", ""))),
469760          ("As erratas ao lado deste modulo: SEIS da auditoria de 28/09 + UMA da v378 + UMA nota (8 entradas), sem palavra proibida",
469761           len(_V380_ERRATAS_BESIDE) == 8 and all(k in _V380_ERRATAS_BESIDE for k in _V380_ERRATAS_AUDITORIA) and len(_V380_ERRATAS_AUDITORIA) == 6
469762           and not any(_V380_GUARDA.search(s_) for s_ in _V380_ERRATAS_BESIDE.values())),
469763          ("O operador, verbatim: as quatro ordens de 01/10/2026", all(_V380_OPERATOR_VERBATIM.get(k) for k in ("sh0es_20261001", "radical_20261001", "bank_20261001", "solve_20261001"))),
469764          ("Hash de BYTES e de TEXTO normalizado a LF lado a lado em cada artefato (EV-08): os artefatos onde diferem sao exatamente os que tem CRLF, e a diferenca e dita no veredito",
469765           all(h["sha16_text_lf"] and h["sha16_bytes"] for h in hashes.values()) and all((hashes[k]["crlf"] or 0) > 0 for k in crlf_differs) and all((h["crlf"] or 0) == 0 for k, h in hashes.items() if k not in crlf_differs)),
469766      ]
469767      ok = all(v for _, v in checks)
469768      if ok:
469769          verdict = ("TGL_BANCADA_FASES_5_6_7_V380__READ_BY_HASH_BYTES_AND_LF_TEXT__TEXT_VS_BYTES_DIFFER_%d_CRLF__SH0ES_IN_THE_BENCH_H0_LADDER_%s_PM_%s_Z_%s_VS_DECLARED_TARGET__"
469770                     "ECHO_V3_244_BBH_O1_O4_THREE_READINGS_TWO_DELAY_LAWS__KMS_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_AT_DELAY_LAW_Z_EXCL_%s_AND_%s__BLIND_O4_SUBSAMPLE_%d_OF_%d_Z_EXCL_%s_AND_%s__"
469771                     "POWER_RECORDED_BEFORE_OPENING__MAY_INCONCLUSIVE_SYSTEMATICS__MAY_TAU_HALF_CONTROL_RESPONDS_Z_%s_O4_%s_FLAG_NOT_WRITTEN_BY_PIPELINE_STATED__"
469772                     "AMENDMENT_V4_NOT_BLIND_SIN2THETA_MAY_FALSIFIED_Z_%s_CONTROLS_MAX_Z_%s__SQRT_BETA_MAY_INCONCLUSIVE_IS_THE_ESTIMATOR_LIMIT__"
469773                     "CC_COVARIANCE_MORESCO2020_T_LAW_GAIN_Z_%s_VS_DIAG_%s__U_LNB_SHADOW_VS_ACCUMULATED_%s_VS_DIAG_%s__"
469774                     "DEC2025_LAW_FROM_THE_ARCHIVE_DECLARED_BLIND_TO_THE_NEW_DELAY_ONLY_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_Z_EXCL_%s_AND_%s_O4_%s_AND_%s__"
469775                     "DOC_PAIR_BETA_DEC_INCONCLUSIVE_SYSTEMATICS_BY_RULE_2_POWER_%s_BLIND_POWER_%s__V5_CLAUSE_UNDERPOWERED_NOT_APPLIED_STATED__FOURTH_ARCHIVE_LAW_ALPHA_SQUARED_NOT_TESTED_OUTSIDE_SEGMENT__"
469776                     "GW_BANK_%d_OF_%d_SERIES_OK_%d_NAN_%d_OUTSIDE__PAIR_FALSIFIED_NOT_THE_THEORY__DECEMBER_100SIGMA_STAYS_RETIRED__ERRATA_BESIDE_6_PLUS_V378_1_PLUS_NOTE_1__NOT_A_CONFIRMATION__GATE_UNTOUCHED"
469777                     % (len(crlf_differs), _v378_tag(val.get("H0", 0.0)), _v378_tag(val.get("sigma_H0", 0.0)), _v378_tag(val.get("z_vs_alvo", 0.0)),
469778                        _v378_tag(pl(K6, "R1_peso1", "z_excl") or 0.0), _v378_tag(pl(K6, "R2_peso2_2theta", "z_excl") or 0.0), int(KO6.get("n_eventos") or 0), int(K6.get("n_eventos") or 0),
469779                        _v378_tag(pl(KO6, "R1_peso1", "z_excl") or 0.0), _v378_tag(pl(KO6, "R2_peso2_2theta", "z_excl") or 0.0),
469780                        _v378_tag(may_ctrl_v3["todos"].get("x0.5") or 0.0), _v378_tag(may_ctrl_v3["o4"].get("x0.5") or 0.0),
469781                        _v378_tag(pl(V4M, "R2_peso2_2theta", "z_excl") or 0.0), _v378_tag(v4_may_ctrl_max), _v378_tag(tz(T7, "moresco2020") or 0.0), _v378_tag(tz(T7, "diagonal") or 0.0),
469782                        _v378_tag(lnB7.get("moresco2020", 0.0)), _v378_tag(lnB7.get("diagonal", 0.0)),
469783                        _v378_tag(pl(V5D, "R1_peso1", "z_excl") or 0.0), _v378_tag(pl(V5D, "R2_peso2_2theta", "z_excl") or 0.0), _v378_tag(pl(V5O, "R1_peso1", "z_excl") or 0.0), _v378_tag(pl(V5O, "R2_peso2_2theta", "z_excl") or 0.0),
469784                        _v378_tag(dec_r3_power or 0.0), _v378_tag(dec_r3_power_blind or 0.0),
469785                        n_ok_bank, n_jobs_bank, n_nan_bank, n_out_bank))
469786      else:
469787          verdict = "TGL_BANCADA_FASES_5_6_7_V380__NOT_READ_THIS_RUN__%s__GATE_UNTOUCHED" % ("ARTIFACTS_ABSENT" if any(lidos.get(k) is None for k in _V380_FILES) else "CHECKS_FAILED")
469788      num = lambda x, n=5: _v378_num(x, n)
469789      return {"operator_verbatim": dict(_V380_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "hashes": hashes, "crlf_differs": crlf_differs,
469790              "fase5": {"veredito": str(f5r.get("veredito") or ""), "validacao": {k: num(val.get(k)) for k in ("H0", "sigma_H0", "Omega_m", "z_vs_alvo")}, "validacao_veredito": str(val.get("veredito") or ""),
469791                        "alvo_H0": alvo_H0, "P_sombra": {"delta": num(P5.get("delta")), "sigma_delta": num(P5.get("sigma_delta")), "z_delta": num(P5.get("z_delta")), "z_tensao": num(P5.get("z_tensao"))},
469792                        "lnB_sombra_vs_acumulada_S": num(S5.get("lnB_sombra_vs_acumulada_S")), "n": (f5r.get("pantheon_sh0es") or {}).get("n")},
469793              "fase6": {"veredito_principal": f6r.get("veredito_principal"), "n_series_cego": f6r.get("n_series_cego"), "faltam": f6r.get("faltam"),
469794                        "todos_KMS": {"n_eventos": K6.get("n_eventos"), "a": num(K6.get("a")), "sigma_usado": num(K6.get("sigma_usado")), "z_det": num(K6.get("z_det")), "sistematica_abs": num(K6.get("sistematica_abs")),
469795                                      "z_excl_R1": num(pl(K6, "R1_peso1", "z_excl")), "z_excl_R2": num(pl(K6, "R2_peso2_2theta", "z_excl")), "poder_R1": num(pl(K6, "R1_peso1", "poder")), "poder_R2": num(pl(K6, "R2_peso2_2theta", "poder")),
469796                                      "sist_rel_R1": num(pl(K6, "R1_peso1", "sistematica_relativa")), "sist_rel_R2": num(pl(K6, "R2_peso2_2theta", "sistematica_relativa")),
469797                                      "controles_z": {k: num(z) for k, z in cz(K6).items()}},
469798                        "o4_KMS_cego": {"n_eventos": KO6.get("n_eventos"), "subamostra_de_todos": o4_is_subsample, "a": num(KO6.get("a")), "sigma_usado": num(KO6.get("sigma_usado")),
469799                                        "z_excl_R1": num(pl(KO6, "R1_peso1", "z_excl")), "z_excl_R2": num(pl(KO6, "R2_peso2_2theta", "z_excl")), "controles_z": {k: num(z) for k, z in cz(KO6).items()}},
469800                        "maio_KMS_nao_cego": {rn: vK((R6.get("maio") or {}).get("KMS") or {}, rn) for rn in ("R1_peso1", "R2_peso2_2theta")},
469801                        "todos_MAY": {"a": num(M6.get("a")), "sigma_usado": num(M6.get("sigma_usado")), "sistematica_abs": num(M6.get("sistematica_abs")), "controles_z": {k: num(z) for k, z in cz(M6).items()}},
469802                        "controles_MAY_v3_z": {sub: {k: num(z) for k, z in d.items()} for sub, d in may_ctrl_v3.items()}, "flag_delay_control_written_by_pipeline": flag_written,
469803                        "leituras": f6p.get("leituras"), "visto_antes": f6p.get("visto_antes"), "diag_post_hoc": {"estatuto": f6d.get("estatuto"), "MAY_x05": ((f6d.get("stacks") or {}).get("MAY") or {}).get("x0.5")}},
469804              "emenda_v4": {"cegueira": v4e.get("cegueira"), "o_que_muda": v4e.get("o_que_muda"), "todos_MAY": {"a": num(V4M.get("a")), "sigma_usado": num(V4M.get("sigma_usado")), "sistematica_abs": num(V4M.get("sistematica_abs")),
469805                            "z_excl_R2": num(pl(V4M, "R2_peso2_2theta", "z_excl")), "sist_rel_R1": num(pl(V4M, "R1_peso1", "sistematica_relativa")), "controles_max_z": num(v4_may_ctrl_max)},
469806                            "vereditos_todos": {law: {rn: vK(V4T.get(law) or {}, rn) for rn in ("R1_peso1", "R2_peso2_2theta", "R3_quadrado")} for law in ("MAY", "KMS")},
469807                            "regra_terceira_emenda": v4_third_amendment_rule},
469808              "emenda_v5": {"cegueira": v5e.get("cegueira"), "lei_nova": (v5e.get("lei_nova") or {}).get("formula"), "fonte": (v5e.get("lei_nova") or {}).get("fonte"), "estatuto": (v5e.get("lei_nova") or {}).get("estatuto"),
469809                            "todos_DEC": {"n_eventos": V5D.get("n_eventos"), "a": num(V5D.get("a")), "sigma_usado": num(V5D.get("sigma_usado")), "z_det": num(V5D.get("z_det")), "sistematica_abs": num(V5D.get("sistematica_abs")),
469810                                          "z_excl_R1": num(pl(V5D, "R1_peso1", "z_excl")), "z_excl_R2": num(pl(V5D, "R2_peso2_2theta", "z_excl")), "poder_R3": num(dec_r3_power), "sist_rel_R3": num(pl(V5D, "R3_quadrado", "sistematica_relativa")),
469811                                          "controles_z": {k: num(z) for k, z in cz(V5D).items()}},
469812                            "o4_DEC_cego": {"n_eventos": V5O.get("n_eventos"), "a": num(V5O.get("a")), "z_excl_R1": num(pl(V5O, "R1_peso1", "z_excl")), "z_excl_R2": num(pl(V5O, "R2_peso2_2theta", "z_excl")), "controles_z": {k: num(z) for k, z in cz(V5O).items()}},
469813                            "vereditos_todos_DEC": {rn: vK(V5D, rn) for rn in ("R1_peso1", "R2_peso2_2theta", "R3_quadrado")},
469814                            "R3_rotulo_emitido": dec_r3_label, "poder_R3_cego": num(dec_r3_power_blind), "clausula_v5_no_preregistro": v5_clause_text, "clausula_v5_aplicada_pelo_pipeline": v5_clause_applied,
````
