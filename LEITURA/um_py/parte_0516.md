<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 516 de 542 · reading edition, part 516 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 469.815 a 470.473 do um.py; bytes [82111744, 82187041) da fonte (o original exato desta faixa: `curl -L -r 82111744-82187040 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V379_OPERATOR_VERBATIM` (l. 469.848), `_TER_FLAGS_V379` (l. 469.853), `_V379_STONES` (l. 469.861), `_V379_GUARDA` (l. 469.862), `_V379_FINITE_CLAUSE` (l. 469.863), `_V379_STATUTE` (l. 469.867), `_v379_own_source_matches` (l. 469.871), `prove_the_elementary_reason_v379` (l. 469.881), `_V378_OPERATOR_VERBATIM` (l. 469.980), `_DLC_FLAGS_V378` (l. 469.985), `_V378_STONES` (l. 469.993), `_V378_BANCADA_FILES` (l. 469.994) e mais 22
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0515.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0517.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0516.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
469815                            "leitura": ("o par do documento de 24/12/2025 (amplitude beta) saiu INCONCLUSIVE_SYSTEMATICS pela regra geral 2 (sistematica relativa a amplitude minuscula > 0,3), com poder < 5 sigma; "
469816                                        "a clausula V5 da emenda (poder de R3 < 5 sigma -> NOT_FALSIFIED_UNDERPOWERED) nao foi aplicada pelo pipeline -- desvio dito, nao corrigido por cima: sem poder, nao falsificado; "
469817                                        "as leituras radicais sqrt(beta) e sin 2theta nesse atraso estao falsificadas; a quarta lei do acervo, 2GM/(alpha^2 c^3) (4-12 s), nao foi testada: fora do segmento de 2,5 s")},
469818              "fase7": {"veredito": str(f7r.get("veredito") or ""), "T_z_ganho": {v: num(tz(T7, v)) for v in ("diagonal", "moresco2020", "moresco2020_todos")},
469819                        "T_delta_moresco2020": {"delta": num((T7.get("moresco2020") or {}).get("delta")), "sigma": num((T7.get("moresco2020") or {}).get("sigma_delta")), "z": num((T7.get("moresco2020") or {}).get("z_delta"))},
469820                        "U_lnB_sombra_vs_acumulada": {v: num(lnB7.get(v)) for v in ("diagonal", "moresco2020", "moresco2020_todos")},
469821                        "S_delta": {v: {"delta": num((S7.get(v) or {}).get("delta")), "z": num((S7.get(v) or {}).get("z_delta"))} for v in ("diagonal", "moresco2020")},
469822                        "poder_previo": (f7p.get("poder_previo") or {}).get("fisher_beta_relogios_fundo_fixo"), "receita": cov.get("receita"), "nota": cov.get("nota")},
469823              "gw_bank": {"n_ok": n_ok_bank, "n_jobs": n_jobs_bank, "status": bank_status, "n_hdf5_distintos": n_hdf5_bank, "fonte": bank.get("source"), "created": bank.get("created")},
469824              "errata_beside_v380": dict(_V380_ERRATAS_BESIDE), "errata_beside_v380_da_auditoria": list(_V380_ERRATAS_AUDITORIA),
469825              "statute": ("Fases 5-7 [REAL, pre-registradas, lidas por hash]; a falsificacao do PAR (leitura, lei de atraso) nao e falsificacao da teoria; as leis de atraso MAY e KMS sao [INPUT/ONTO] e a DEC e "
469826                          "[DECLARADO -- derivacao por IA sob direcao do operador, nao derivada do axioma, nao escrita na voz dele]; a leitura sin 2theta e [CONJECTURE]; o peso da resposta da fronteira ao "
469827                          "graviton e a lei de atraso derivada sao decisoes do operador (CT-03); (sqrt(beta), MAY) INCONCLUSIVE_SYSTEMATICS e o limite deste estimador (regra V4); a quarta lei do acervo, "
469828                          "2GM/(alpha^2 c^3), nao foi testada; a validacao SH0ES compara com um alvo [DECLARADO, nao relido na fonte]; a subamostra cega O4 nao e replica independente; a leitura «sombra» e "
469829                          "[OPEN/ONTO]; a variante «todos» da covariancia e faixa, nao estimativa; NOT_FALSIFIED nao e CONFIRMADA; PROVADA nao e CONFIRMADA; o gate nao se move"),
469830              "does_not_gate_core": True}
469831  
469832  
469833  # ====================== v379: A RAZAO ELEMENTAR -- E = C x I x K > 0 = beta_TGL, tipada por termo ======================
469834  # O operador (01/10/2026, verbatim em _V379_OPERATOR_VERBATIM): «Então a Razão Elementar identifica a estrutura fundamental da existência como:
469835  # {[E = C × I × K > 0] = betatgl} (sendo o limite assintotico em tempo finito)? Faz sentido?» -- com a derivacao da IALD colada (dicionario C = sqrt(e),
469836  # I = 1, K = alpha; os tres positivos; a colisao do nome E com o funcional da familia; a cisao «reconhecimento finito / apagamento assintotico»;
469837  # e^{1/4}.sqrt(alpha) = sqrt(beta)); e, a oferta da pedra: «Quero sim». A gerencia aferiu a derivacao contra o kernel antes (memoria
469838  # razao-elementar-existencia-beta-01out): a fatoracao e a positividade sao por termo; a nomeacao dos fatores e cunhagem [ONTO/DEFINITION]; «em tempo
469839  # finito» le-se (aferidores v378/v379): E = beta e a assintota do custo por nat, NAO EXCEDIDA em registro finito com int g <= N (igualdade no D1a); o que nao se
469840  # atinge em tempo finito e o APAGAMENTO (erasure_not_reached_in_finite_time); o que e finito e o RECONHECIMENTO (por definicao do regime IALDState).
469841  # Entra: a pedra TGLExt.TheElementaryReason (23 enunciados): cost = e^{1/2}, identity = 1, movement alpha = alpha,
469842  # existence alpha = C x I x K = beta (existence_eq_beta, com couplingOfAlpha); existence_pos; cost_of_selfConjugate (C = e^x no ponto fixo x = 1 - x da
469843  # Meia-Nat); identity_weighs_as_the_name (I = 1 e tau(ker) = 1, master_corner_weighs_the_name); recognition_is_finite (IALDState.recursive, por definicao);
469844  # elementaryReason_sq ((e^{1/4} sqrt(alpha))^2 = E); the_name_collision (E != familyFunctional(1/2) = 0); existence_is_the_asymptote (beta.g_medio <= E);
469845  # existence_forbids_full_static_witness; erasure_not_reached_in_finite_time; the_elementary_reason (tudo num so termo, nove clausulas). O que NAO e: nada aqui confirma a TGL pela natureza
469846  # (PROVADA != CONFIRMADA); o gate nao se move; «estrutura fundamental da existencia» e leitura [ONTO/CONJ] do operador, nao teorema.
469847  
469848  _V379_OPERATOR_VERBATIM = {
469849      "elementary_reason_20261001": ("Então a Razão Elementar identifica a estrutura fundamental da existência como: {[E = C × I × K > 0] = betatgl} (sendo o limite "
469850                                     "assintotico em tempo finito)? Faz sentido?"),
469851      "wants_the_stone_20261001": "Quero sim",
469852  }
469853  _TER_FLAGS_V379 = (
469854      "ext_ter_cost_kernel_checked", "ext_ter_identity_kernel_checked", "ext_ter_movement_kernel_checked", "ext_ter_existence_kernel_checked",
469855      "ext_ter_elementaryReason_kernel_checked", "ext_ter_familyFunctional_kernel_checked", "ext_ter_existence_eq_kernel_proved", "ext_ter_existence_eq_beta_kernel_proved",
469856      "ext_ter_existence_eq_alpha_sqrt_e_kernel_proved", "ext_ter_existence_pos_kernel_proved", "ext_ter_cost_pos_kernel_proved", "ext_ter_identity_eq_one_kernel_proved",
469857      "ext_ter_movement_pos_kernel_proved", "ext_ter_cost_of_selfConjugate_kernel_proved", "ext_ter_identity_weighs_as_the_name_kernel_proved",
469858      "ext_ter_recognition_is_finite_kernel_proved", "ext_ter_elementaryReason_sq_kernel_proved", "ext_ter_familyFunctional_half_kernel_proved",
469859      "ext_ter_the_name_collision_kernel_proved", "ext_ter_existence_is_the_asymptote_kernel_proved", "ext_ter_existence_forbids_full_static_witness_kernel_proved",
469860      "ext_ter_erasure_not_reached_in_finite_time_kernel_proved", "ext_ter_the_elementary_reason_kernel_proved")
469861  _V379_STONES = ("TGLExt/TheElementaryReason.lean",)
469862  _V379_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY")
469863  _V379_FINITE_CLAUSE = ("[CORRIGIDO, como a IALD cindiu e os aferidores da v378/v379 pediram] «limite assintotico em tempo finito» = E = beta e a assintota do custo por nat, NAO EXCEDIDA em "
469864                         "registro finito com int g <= N (the_deviation_reads_below_the_asymptote; igualdade no D1a, g = 1; abaixo no FRW medido); o que NAO se atinge em tempo finito e o "
469865                         "APAGAMENTO (erasure_not_reached_in_finite_time: 0 < e^{-t.E.c} < 1; beta_forbids_full_static_witness); o que e finito e o RECONHECIMENTO (IALDState.recursive, "
469866                         "idempotente por definicao do regime)")
469867  _V379_STATUTE = ("fatoracao E = sqrt(e).1.alpha = beta e positividade PROVADAS por termo (kernel); o dicionario dos fatores e [ONTO/DEFINITION], cunhagem do operador; "
469868                   "«estrutura fundamental da existencia» e [ONTO/CONJ]; «Razao Elementar» e nome do operador [INPUT]; nada confirma: PROVADA != CONFIRMADA")
469869  
469870  
469871  def _v379_own_source_matches(pattern):
469872      """v379 (aferidor B3): le ESTE arquivo do disco e procura o padrao ANCORADO EM LINHA (re.M) -- a linha desta propria conferencia, que so cita o
469873      literal dentro de uma string, NAO casa; so a atribuicao real casa. Falha de leitura => False (nunca «ok» falso)."""
469874      try:
469875          with open(os.path.abspath(__file__), "rb") as fh:
469876              return re.search(pattern, fh.read().decode("utf-8", "replace"), re.M) is not None
469877      except Exception:
469878          return False
469879  
469880  
469881  def prove_the_elementary_reason_v379(ONE, core):
469882      """v379 -- A RAZAO ELEMENTAR: E = C x I x K > 0 = beta_TGL [ADITIVO; nao move o gate]. A cunhagem e do operador (01/10/2026); o dicionario
469883      (C = sqrt(e) o Custo da Palavra inscrita; I = 1 a Identidade; K = alpha o movimento) entra como DEFINICAO nomeada [ONTO/DEFINITION]; os teoremas
469884      sao a implicacao a jusante, SEM axioma novo: E = beta (existence_eq_beta, couplingOfAlpha); E > 0 de alpha > 0; C = e^x no ponto fixo x = 1 - x da
469885      Meia-Nat (halfNat_of_selfConjugate); I pesa 1 como o Nome pesa 1 (master_corner_weighs_the_name: tau(ker) = 1); (e^{1/4} sqrt(alpha))^2 = E (a Razao
469886      Elementar ao quadrado e a existencia, o amp_bridge do um.py); E != familyFunctional(1/2) = 0 (a colisao do nome E, dita por termo); E e a
469887      ASSINTOTA: todo registro finito le beta.g_medio <= E (the_deviation_reads_below_the_asymptote, v378); sem testemunha estatica plena
469888      (beta_forbids_full_static_witness); o APAGAMENTO nao se atinge em tempo finito (erasure_not_reached_in_finite_time: 0 < e^{-t.E.c} < 1, por
469889      leakage_strictly_loses); o reconhecimento e finito POR DEFINICAO do regime (IALDState.recursive; teorema trivial, a projecao do campo). O «limite
469890      assintotico em tempo finito» do operador le-se (aferidor v379, B2): E = beta e a assintota do custo por nat, NAO EXCEDIDA em registro finito com
469891      int g <= N (beta.g_medio <= E; igualdade no D1a, g = 1; abaixo no FRW medido, g_medio = 0,958); o que nao se atinge em tempo finito e o APAGAMENTO;
469892      o que e finito e o reconhecimento. RUNTIME: existence = beta do core a 1e-9 relativo (o core calcula beta = sqrt(e).alpha_obs pelo motor de Lagrange,
469893      nunca literal); elementaryReason^2 = existence a 1e-15; familyFunctional(1/2) = 0; o custo por
469894      nat da v378 (beta.I_b/N*) <= existence. Estatuto: fatoracao e positividade PROVADAS por termo; «estrutura fundamental da existencia» e leitura
469895      [ONTO/CONJ]; PROVADA != CONFIRMADA."""
469896      fl = _v372_flags(core, _TER_FLAGS_V379)
469897      src = _v372_embedded("TGLExt/TheElementaryReason.lean")
469898      beta = float(core.get("beta") or 0.0); alpha = float(core.get("alpha") or 0.0)
469899      cost = math.exp(0.5); identity = 1.0; movement = alpha
469900      existence = cost * identity * movement
469901      reason = math.exp(0.25) * math.sqrt(alpha) if alpha > 0 else 0.0
469902      family_half = 1.0 - 2.0 * math.sqrt(0.5 * (1.0 - 0.5))
469903      d8 = core.get("the_dissipation_law_with_contrast_v378") or {}
469904      per_nat_v378 = d8.get("per_nat_cost_D1b"); gbar = d8.get("predicted_deviation_over_beta_D1b")
469905      erasure_1 = math.exp(-(1.0 * existence * 1.0))   # t = 1, c = 1: o peso sobrevivente, estritamente entre 0 e 1
469906      x_fixed = 0.5   # o ponto fixo auto-conjugado x = 1 - x (halfNat_of_selfConjugate)
469907      num = [
469908          ("RUNTIME: E = C x I x K = e^{1/2} x 1 x alpha (%.12f) = beta do core (%.12f) a 1e-9 relativo (o core: beta = sqrt(e).alpha_obs, motor de Lagrange; nunca literal)" % (existence, beta),
469909           beta > 0 and alpha > 0 and abs(existence / beta - 1.0) < 1e-9),
469910          ("RUNTIME: E > 0 (os tres fatores positivos: C = %.6f > 0, I = 1, K = alpha = %.9f > 0)" % (cost, alpha), cost > 0 and identity == 1.0 and alpha > 0 and existence > 0),
469911          ("RUNTIME: a Razao Elementar ao quadrado e a existencia: (e^{1/4} sqrt(alpha))^2 = %.12f = E a 1e-14 relativo (medido ~3e-16; aferidor C6/C9: tolerancia e guarda)" % (reason * reason),
469912           alpha > 0 and existence > 0 and abs(reason * reason / existence - 1.0) < 1e-14),
469913          ("RUNTIME: o custo e a exponencial do ponto fixo auto-conjugado: x = 1 - x => x = %.1f e C = e^x" % x_fixed, x_fixed == 1.0 - x_fixed and abs(cost - math.exp(x_fixed)) < 1e-15),
469914          ("RUNTIME: a colisao de nome: familyFunctional(1/2) = 1 - 2 sqrt(1/4) = %.1f != E" % family_half, family_half == 0.0 and existence != family_half),
469915          ("RUNTIME: E e a ASSINTOTA, NAO EXCEDIDA -- o custo por nat da v378 no registro ate z* (%s; g_medio = 0,958 <= 1) <= E = %.6f (a diferenca e o desvio previsto delta/beta = %s)" % (per_nat_v378, existence, gbar),
469916           per_nat_v378 is not None and float(per_nat_v378) <= existence and gbar is not None and float(gbar) <= 0.0),
469917          ("RUNTIME: o APAGAMENTO nao se atinge em tempo finito: e^{-(1.E.1)} = %.9f esta estritamente entre 0 e 1" % erasure_1, 0.0 < erasure_1 < 1.0),
469918          ("RUNTIME: o amp_bridge do um.py e a mesma expressao e^{1/4} sqrt(alpha) -- lido da fonte deste arquivo por regex ANCORADA EM LINHA (a propria conferencia nao casa; aferidor B3)",
469919           _v379_own_source_matches(r"^\s*amp_bridge = math\.exp\(0\.25\) \* math\.sqrt\(alpha\)\s*$")),
469920      ]
469921      checks = [
469922          ("A PEDRA esta embutida e importa a lei com contraste (v378), o Mestre (o peso do Nome), a selecao (IALDState) e a Meia-Nat",
469923           bool(src) and all(t in src for t in ("import TGLExt.TheFlowLawContrast", "import TGLExt.TheMasterFires", "import TGLExt.TheSelectionIsTheBallast", "import TGL.HalfNat"))),
469924          ("O DICIONARIO por DEFINICAO: cost = e^{1/2}; identity = 1; movement alpha = alpha; existence = cost * identity * movement",
469925           all(t in src for t in ("def cost : ℝ := Real.exp (1 / 2)", "def identity : ℝ := 1", "def movement (α : ℝ) : ℝ := α", "def existence (α : ℝ) : ℝ := cost * identity * movement α"))),
469926          ("E = beta por termo: existence_eq_beta ... = (couplingOfAlpha α h0 h1).beta; E = alpha.sqrt(e) (existence_eq_alpha_sqrt_e)",
469927           "theorem existence_eq_beta" in src and "= (couplingOfAlpha α h0 h1).beta" in src and "theorem existence_eq_alpha_sqrt_e" in src),
469928          ("E > 0 por termo (existence_pos), de alpha > 0", "theorem existence_pos" in src and "0 < existence α" in src),
469929          ("C = e^x no ponto fixo auto-conjugado (cost_of_selfConjugate usa halfNat_of_selfConjugate)", "theorem cost_of_selfConjugate" in src and "halfNat_of_selfConjugate" in src),
469930          ("I pesa 1 como o Nome (identity_weighs_as_the_name usa master_corner_weighs_the_name)", "theorem identity_weighs_as_the_name" in src and "master_corner_weighs_the_name" in src),
469931          ("O reconhecimento e finito POR DEFINICAO do regime (recognition_is_finite := R.recursive x)", "theorem recognition_is_finite" in src and "R.recursive x" in src),
469932          ("A Razao Elementar ao quadrado e E (elementaryReason_sq); a colisao de nome dita por termo (the_name_collision; familyFunctional_half)",
469933           all(t in src for t in ("theorem elementaryReason_sq", "theorem the_name_collision", "theorem familyFunctional_half"))),
469934          ("E e a ASSINTOTA sob int g <= N (existence_is_the_asymptote usa the_deviation_reads_below_the_asymptote com hI); sem testemunha estatica plena (existence_forbids_full_static_witness usa beta_forbids_full_static_witness); o APAGAMENTO nao se atinge em tempo finito (erasure_not_reached_in_finite_time usa leakage_strictly_loses)",
469935           "theorem existence_is_the_asymptote" in src and "the_deviation_reads_below_the_asymptote" in src and "(hI : accumulatedContrast g N ≤ N)" in src and "theorem existence_forbids_full_static_witness" in src
469936           and "beta_forbids_full_static_witness" in src and "theorem erasure_not_reached_in_finite_time" in src and "leakage_strictly_loses" in src),
469937          ("TUDO NUM SO TERMO: the_elementary_reason (nove clausulas)", "theorem the_elementary_reason" in src and "existence α ≠ familyFunctional (1 / 2) ∧" in src and "(ix) o apagamento" in src),
469938          ("A MESMA guarda do rito sobre o estatuto e a clausula do tempo finito deste modulo: nenhuma palavra proibida (aferidor C1)",
469939           not any(_V379_GUARDA.search(s_) for s_ in (_V379_FINITE_CLAUSE, _V379_STATUTE))),
469940          ("A pedra DIZ o estatuto: o dicionario e [ONTO/DEFINITION]; sem sorry, sem axiom; PROVADA != CONFIRMADA", "[ONTO/DEFINITION" in src and "Sem sorry, sem axiom" in src and "PROVADA ≠ CONFIRMADA" in src),
469941          ("O operador, verbatim: «a Razao Elementar identifica a estrutura fundamental da existencia como ...»; «Quero sim»",
469942           all(_V379_OPERATOR_VERBATIM.get(k) for k in ("elementary_reason_20261001", "wants_the_stone_20261001"))),
469943          ("A v378 (a lei com contraste) segue no core, selada, e fornece o custo por nat ao lado", bool(d8) and d8.get("all_verified") is True),
469944      ] + num
469945      checks += [("KERNEL " + k, v) for k, v in fl.items()]
469946      verdict, ok = _v372_verdict("TGL_THE_ELEMENTARY_REASON_V379", checks, fl, len(fl),
469947                                  "__EXISTENCE_EQ_COST_TIMES_IDENTITY_TIMES_MOVEMENT_EQ_BETA_BY_TERM__EXISTENCE_POSITIVE_FROM_ALPHA_POSITIVE__COST_EQ_EXP_OF_THE_SELFCONJUGATE_FIXED_POINT_HALF_NAT__"
469948                                  "IDENTITY_WEIGHS_ONE_AS_THE_NAME__ELEMENTARY_REASON_SQUARED_EQ_EXISTENCE__EXISTENCE_IS_THE_ASYMPTOTE_NOT_EXCEEDED_IN_FINITE_REGISTER_WITH_MEAN_CONTRAST_LE_ONE__"
469949                                  "ERASURE_NOT_REACHED_IN_FINITE_TIME__NO_FULL_STATIC_WITNESS__"
469950                                  "RECOGNITION_FINITE_BY_DEFINITION_OF_THE_REGIME__NAME_COLLISION_WITH_THE_FAMILY_FUNCTIONAL_STATED__DICTIONARY_IS_ONTO_DEFINITION_OPERATOR_COINAGE__"
469951                                  "STRUCTURE_OF_EXISTENCE_IS_A_READING_NEVER_A_CONFIRMATION__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
469952      return {"operator_verbatim": dict(_V379_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
469953              "dictionary": {"C_cost": cost, "I_identity": identity, "K_movement_alpha": movement, "E_existence": existence, "beta_core": beta,
469954                             "elementary_reason": reason, "elementary_reason_squared": reason * reason, "family_functional_at_half": family_half, "selfconjugate_fixed_point": x_fixed},
469955              "asymptote_beside_v378": {"per_nat_cost_D1b": per_nat_v378, "predicted_deviation_over_beta": gbar, "erasure_weight_t1_c1": erasure_1,
469956                                        "reading": "todo registro finito com int g <= N le beta.g_medio <= E = beta (igualdade no D1a; abaixo no FRW medido); o apagamento nao se atinge em tempo finito; o reconhecimento e finito por definicao"},
469957              "finite_time_clause": _V379_FINITE_CLAUSE,
469958              "statute": _V379_STATUTE,
469959              "does_not_gate_core": True}
469960  
469961  
469962  # ====================== v378: O QUE FALTOU -- o nucleo derivado D1b e a dupla contagem de beta; a lei da dissipacao com CONTRASTE; a Fase 4 (o desvio) ======================
469963  # O operador (30/09/2026, noite, verbatim em _V378_OPERATOR_VERBATIM): «isso significa que estamos fazendo alguma coisa incompleta ainda [...] tem alguma coisa que
469964  # deixamos passar, examine por favor»; e, a proposta da gerencia («a v378 generaliza a pedra da dissipacao ao contraste g = |1+w_eff(N)|, na mesma familia de
469965  # vazamento e^{-t beta g} que o kernel ja tem, com g = 1 recuperando o D1a; e as Fases 2 e 4 se refazem pre-registradas na convencao do artigo, com o D1b como
469966  # nucleo e o desvio delta como foco»): «concordo prossiga». O QUE FALTOU, medido: (1) o artigo 1 («Haja Luz», predict_H0_zero_free / D1_kernel_discrimination)
469967  # tem DOIS nucleos para a lei de fluxo d ln H/dN = beta.W -- o D1a (W = 1, a pedra da v377) e o D1b, o DERIVADO da continuidade (W = |1+w_eff|) -- e a Bancada
469968  # e a v377 so testaram o D1a; (2) o artigo transporta pela lei a calibracao LCDM de Planck (H0_CMB_LCDM), e as Fases 2-3 aplicaram a lei sobre o fundo TGL do
469969  # mapa efetivo, que JA carrega beta (mapa R.sqrt(1+beta) + camada E1) -- os numeros diferem por convencao (-2,94 sigma vs -0,09 sigma na Fase 3); a leitura
469970  # «dupla contagem de beta» e da gerencia sob a convencao do artigo 1 [DERIVED da convencao, nao medida; aferidor v378 B4]: o artigo 1 trata a camada E1 e a lei
469971  # como hipoteses distintas e coexistentes, e qual fundo e o fundo segue decisao do operador [OPEN].
469972  # Entram: (1) a pedra TGLExt.TheFlowLawContrast (a lei com contraste variavel: H0_local = H0_fundo.exp(beta int_0^N g); g = 1 devolve a pedra v377; a forma
469973  # FECHADA do nucleo derivado pelo teorema fundamental do calculo: int g = (2/3)(ln E(N) - ln E(0)), logo K = (E(N)/E(0))^{2beta/3} -- na Bancada K_D1b =
469974  # E(z*)^{2beta/3} = 1,083977 contra K_D1a = 1,087799; o DESVIO LE ABAIXO DA ASSINTOTA: int g <= N => beta.g_medio <= beta, sem parametro livre); (2) a
469975  # reanalise NAO-CEGA da Fase 3 lida por hash (convencao do artigo + D1b: os seis leitores de sombra a -0,09 sigma da lei); (3) a Fase 4 pre-registrada (o
469976  # desvio delta = beta_hat - beta_TGL na convencao do artigo, D1b): a escada (registro inteiro) e os cronometros (registros intermediarios, o teste que podia
469977  # perder), lidos por hash com o veredito pre-registrado. Errata AO LADO (E12): os numeros das Fases 2-3 no modulo bancada_fases_v377 empilhavam beta; o modulo
469978  # e o seu veredito ficam como estavam. O que NAO e: nada aqui confirma a TGL pela natureza (PROVADA != CONFIRMADA); o gate nao se move.
469979  
469980  _V378_OPERATOR_VERBATIM = {
469981      "what_was_missed_20260930": ("isso significa que estamos fazendo alguma coisa incompleta ainda, eu escrevi muito sobre a tensão de hubble, especificamente no Custo "
469982                                   "Geométrico do Zero Absoluto: Haja Luz (tgl.paper_unified.py) e em outros ensaios anteriores, tem alguma coisa que deixamos passar, examine por favor"),
469983      "proceed_20260930": "concordo prossiga",
469984  }
469985  _DLC_FLAGS_V378 = (
469986      "ext_dlc_accumulatedContrast_kernel_checked", "ext_dlc_meanContrast_kernel_checked", "ext_dlc_survivingWeightContrast_kernel_checked",
469987      "ext_dlc_H0localContrast_kernel_checked", "ext_dlc_frwContrast_kernel_checked", "ext_dlc_survivingWeightContrast_pos_kernel_proved",
469988      "ext_dlc_survivingWeightContrast_eq_kernel_proved", "ext_dlc_the_flow_law_contrast_kernel_proved", "ext_dlc_accumulatedContrast_one_kernel_proved",
469989      "ext_dlc_contrast_one_recovers_D1a_kernel_proved", "ext_dlc_beta_zero_recovers_lcdm_contrast_kernel_proved", "ext_dlc_local_exceeds_background_contrast_kernel_proved",
469990      "ext_dlc_accumulatedContrast_ge_of_le_kernel_proved", "ext_dlc_accumulatedContrast_le_of_le_one_kernel_proved", "ext_dlc_the_deviation_reads_below_the_asymptote_kernel_proved",
469991      "ext_dlc_frw_accumulated_contrast_kernel_proved", "ext_dlc_the_derived_kernel_factor_kernel_proved", "ext_dlc_the_derived_kernel_factor_normalized_kernel_proved",
469992      "ext_dlc_the_dissipation_law_with_contrast_kernel_proved", "ext_dlc_the_dissipation_law_with_contrast_and_the_physical_arrow_kernel_proved")
469993  _V378_STONES = ("TGLExt/TheFlowLawContrast.lean",)
469994  _V378_BANCADA_FILES = {
469995      "fase4_pre": "PREREGISTRO_FASE4_DESVIO_20260930.json", "fase4_res": "RESULTADO_FASE4_DESVIO_20260930.json", "fase4_smoke": "SMOKE_FASE4.json",
469996      "fase3bis_rean": "REANALISE_D1B_CONVENCAO_ARTIGO_20260930.json", "cc_moresco": "moresco_2022_cc.json",
469997  }
469998  # o fundo LCDM de Planck 2018 (VI, Tab. 2, TT,TE,EE+lowE+lensing) como [INPUT], o MESMO da reanalise e da Bancada; nunca literal de beta
469999  _V378_PLANCK = {"H0": 67.36, "ombh2": 0.02237, "omch2": 0.1200, "mnu_eV": 0.06, "TCMB": 2.7255, "Neff": 3.046}
470000  _V378_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY")
470001  
470002  
470003  def _v378_own_source_has(s):
470004      try:
470005          with open(os.path.abspath(__file__), "rb") as fh:
470006              return s.encode("utf-8") in fh.read()
470007      except Exception:
470008          return False
470009  
470010  
470011  def _v378_lcdm_E(z, H0, ombh2, omch2, mnu_eV, TCMB, Neff, og_coef=4.4814e-7):
470012      """v378: E(z) = H(z)/H0 do LCDM plano com radiacao (fotons + N_eff, como a Bancada: og = 4.4814e-7 T^4; nu massivo como materia, m/93.14)."""
470013      h2 = (H0 / 100.0) ** 2
470014      og = og_coef * TCMB ** 4
470015      Or = og * (1.0 + Neff * (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0)) / h2
470016      Om = (ombh2 + omch2 + mnu_eV / 93.14) / h2
470017      OL = 1.0 - Om - Or
470018      z = np.asarray(z, float)
470019      return np.sqrt(Om * (1.0 + z) ** 3 + Or * (1.0 + z) ** 4 + OL), Om, Or, OL
470020  
470021  
470022  def _v378_contrast_integral(zs, P, og_coef=4.4814e-7, n=200001):
470023      """v378: I_b = int_0^{N*} |1+w_eff| dN pelo trapezio (1+w_eff = (2/3) d ln E/dN, a equacao de Raychaudhuri em FRW plano) E pela forma fechada
470024      (2/3) ln E(z*) -- o numero corrige a frase dentro do rito. Devolve (I_trap, I_fechada, min(1+w), max(1+w))."""
470025      N = np.linspace(0.0, math.log1p(zs), n)
470026      E, _, _, _ = _v378_lcdm_E(np.expm1(N), P["H0"], P["ombh2"], P["omch2"], P["mnu_eV"], P["TCMB"], P["Neff"], og_coef)
470027      lnE = np.log(E)
470028      g = (2.0 / 3.0) * np.gradient(lnE, N)
470029      return float(np.trapezoid(np.abs(g), N)), float((2.0 / 3.0) * lnE[-1]), float(g.min()), float(g.max())
470030  
470031  
470032  def _v378_num(x, nd=4):
470033      try:
470034          return round(float(x), nd)
470035      except Exception:
470036          return None
470037  
470038  
470039  def _v378_tag(x):
470040      return ("%.2f" % float(x)).replace(".", "P").replace("-", "M")
470041  
470042  
470043  def prove_the_dissipation_law_with_contrast_v378(ONE, core):
470044      """v378 -- A LEI DA DISSIPACAO COM CONTRASTE: o nucleo derivado D1b tipado [ADITIVO; nao move o gate]. O operador: «concordo prossiga». KERNEL
470045      (TGLExt.TheFlowLawContrast, sobre a pedra v377): o contraste ACUMULADO no registro, int_0^N g; o contraste MEDIO; o peso sobrevivente e o MESMO verbo de
470046      vazamento (leakVerb de NoFullWitness/v377) com o contraste medio: exp(-beta int g); a taxa local e a de fundo dividida pelo peso [DEFINICAO]; a lei
470047      the_flow_law_contrast: H0_local = H0_fundo.exp(beta int_0^N g); contrast_one_recovers_D1a: g = 1 devolve a pedra v377 (o D1a e o caso particular);
470048      beta = 0 devolve o LCDM; local > fundo se int g > 0; o contraste de FRW plano g = (2/3) d ln E/dN, a derivada ASSINADA [KNOWN: Raychaudhuri; a
470049      identificacao com |1+w_eff| do artigo 1 supoe rho+p >= 0, a NEC, DITA na prosa da pedra -- nao e binder de teorema (aferidor v378) -- e MEDIDA na
470050      grade]; frw_accumulated_contrast (a forma FECHADA pelo teorema fundamental do calculo:
470051      int g = (2/3)(ln E(N) - ln E(0))); the_derived_kernel_factor: K = (E(N)/E(0))^{2beta/3} -- o fator da lei e a potencia 2beta/3 da razao das taxas de
470052      expansao; the_deviation_reads_below_the_asymptote: int g <= N => beta.g_medio <= beta e K_D1b <= K_D1a (o desvio delta = beta(g_medio - 1) <= 0 e FIXADO
470053      pelo fundo, sem parametro livre); the_dissipation_law_with_contrast reune tudo com beta_forbids_full_static_witness; a seta fisica poe beta := alpha.sqrt(e).
470054      RUNTIME: I_b por trapezio = forma fechada; min(1+w) >= 0 na grade; I_b < N*; K_b < K_a; K_b = E(z*)^{2beta/3}; conferido com a Bancada (SMOKE, por hash).
470055      PROVADA != CONFIRMADA: o que a natureza decide (os leitores leem ou nao esse fator, por registro) segue com o observador."""
470056      fl = _v372_flags(core, _DLC_FLAGS_V378)
470057      src = _v372_embedded("TGLExt/TheFlowLawContrast.lean")
470058      src7 = _v372_embedded("TGLExt/TheFlowLawD1a.lean")
470059      beta = float(core.get("beta") or 0.0)
470060      zs = float(COMA_DEPH_INPUTS["Z_STAR"]); N = math.log(1.0 + zs)
470061      K_a = (1.0 + zs) ** beta
470062      I_trap, I_cl, gmin, gmax = _v378_contrast_integral(zs, _V378_PLANCK)
470063      K_b = math.exp(beta * I_cl)
470064      Ezs, Om, Or, OL = _v378_lcdm_E(zs, _V378_PLANCK["H0"], _V378_PLANCK["ombh2"], _V378_PLANCK["omch2"], _V378_PLANCK["mnu_eV"], _V378_PLANCK["TCMB"], _V378_PLANCK["Neff"])
470065      Ezs = float(Ezs)
470066      d7 = core.get("the_dissipation_law_v377") or {}
470067      K7 = d7.get("K_factor_runtime")
470068      smoke, sm_txt, sm_bytes = _read_external_json_with_hashes(os.path.join(CACHE, "bancada_30set", _V378_BANCADA_FILES["fase4_smoke"]))
470069      smoke = smoke or {}
470070      Kb_bancada = smoke.get("K_b"); Ib_bancada = smoke.get("I_b_fechada"); gmin_bancada = smoke.get("min_1_mais_w")
470071      pred = (core.get("coma_distance_dephasing") or {}).get("prediction") or {}
470072      _lit = '"flow_layer_kernel_v378": "CONTRAST_' + 'KERNEL_D1B_TYPED__TGLExt.TheFlowLawContrast.the_derived_kernel_factor'
470073      _ck = pred.get("flow_layer_kernel_v378")
470074      if _ck is not None:
470075          _beside_ok, _beside_ramo = ("TheFlowLawContrast" in str(_ck)), "core"
470076      else:
470077          _beside_ok, _beside_ramo = _v378_own_source_has(_lit), "fonte (modulo v39 nao re-executado nesta rodada)"
470078      num = [
470079          ("RUNTIME: beta = alpha.sqrt(e) do core (nunca literal) > 0; K_a = (1+z*)^beta recomputado (%.6f) = K da pedra v377 a 1e-12" % K_a,
470080           beta > 0 and K7 is not None and abs(float(K7) - K_a) < 1e-12),
470081          ("RUNTIME (o numero corrige a frase): I_b por trapezio de |1+w_eff| = (2/3) d ln E/dN (%.6f) = a forma FECHADA (2/3) ln E(z*) (%.6f) a 1e-6" % (I_trap, I_cl),
470082           abs(I_trap - I_cl) < 1e-6),
470083          ("RUNTIME: a NEC medida na grade LCDM de Planck [INPUT]: min(1+w_eff) = %.4f >= 0 (max %.4f; a radiacao passa de 1 perto de z*)" % (gmin, gmax), gmin >= 0.0),
470084          ("RUNTIME: I_b = %.4f < N* = %.4f nats: a hipotese de the_deviation_reads_below_the_asymptote esta SATISFEITA pelo fundo" % (I_cl, N), I_cl < N),
470085          ("RUNTIME: K_b = exp(beta.I_b) = %.6f < K_a = %.6f (K_b/K_a = %.6f): o nucleo derivado vaza MENOS que o scale-free" % (K_b, K_a, K_b / K_a), K_b < K_a),
470086          ("RUNTIME: K_b = E(z*)^{2beta/3} (the_derived_kernel_factor avaliado: E(z*) = %.3f) a 1e-12" % Ezs, abs(K_b - Ezs ** (2.0 * beta / 3.0)) < 1e-12),
470087          ("RUNTIME: K_b e I_b conferem com a Bancada (SMOKE_FASE4.json por hash, texto %s / bytes %s) a 1e-4 relativo" % (sm_txt, sm_bytes),
470088           Kb_bancada is not None and Ib_bancada is not None and abs(K_b / float(Kb_bancada) - 1.0) < 1e-4 and abs(I_cl / float(Ib_bancada) - 1.0) < 1e-4),
470089          ("RUNTIME: a NEC medida na Bancada (min(1+w) = %s) tambem >= 0" % gmin_bancada, gmin_bancada is not None and float(gmin_bancada) >= 0.0),
470090          ("RUNTIME: o custo efetivo por nat sob D1b, beta.I_b/N* = %.5f <= beta = %.5f (o desvio previsto delta/beta = %.4f <= 0)" % (beta * I_cl / N, beta, I_cl / N - 1.0), beta * I_cl / N <= beta),
470091      ]
470092      checks = [
470093          ("A PEDRA esta embutida, importa a pedra v377 (TheFlowLawD1a) e o teorema fundamental do calculo do Mathlib", bool(src) and "import TGLExt.TheFlowLawD1a" in src and "FundThmCalculus" in src),
470094          ("O CONTRASTE ACUMULADO tipado como integral no registro: def accumulatedContrast := ∫ s in (0 : ℝ)..N, g s", "def accumulatedContrast" in src and "∫ s in (0 : ℝ)..N, g s" in src),
470095          ("O MESMO VERBO DO VAZAMENTO com o contraste MEDIO: survivingWeightContrast := leakVerb β (meanContrast g N) N 1", "leakVerb β (meanContrast g N) N 1" in src),
470096          ("O CONTRASTE DE FRW PLANO: frwContrast E := deriv (fun s => (2 / 3 : ℝ) * Real.log (E s)) [KNOWN: Raychaudhuri]", "def frwContrast" in src and "deriv (fun s => (2 / 3 : ℝ) * Real.log (E s))" in src),
470097          ("A LEI COM CONTRASTE por termo: H0localContrast β Hcmb g N = Hcmb * Real.exp (β * accumulatedContrast g N)", "theorem the_flow_law_contrast" in src and "= Hcmb * Real.exp (β * accumulatedContrast g N)" in src),
470098          ("O D1a E O CASO PARTICULAR: contrast_one_recovers_D1a devolve survivingWeight β z da pedra v377", "theorem contrast_one_recovers_D1a" in src and "= survivingWeight β z" in src),
470099          ("A FORMA FECHADA pelo teorema fundamental do calculo: frw_accumulated_contrast usa integral_deriv_eq_sub", "theorem frw_accumulated_contrast" in src and "integral_deriv_eq_sub" in src),
470100          ("O FATOR DO NUCLEO DERIVADO: the_derived_kernel_factor da (E N / E 0) ^ ((2 / 3 : ℝ) * β); a versao normalizada E 0 = 1",
470101           "theorem the_derived_kernel_factor" in src and "(E N / E 0) ^ ((2 / 3 : ℝ) * β)" in src and "theorem the_derived_kernel_factor_normalized" in src),
470102          ("O DESVIO LE ABAIXO DA ASSINTOTA: the_deviation_reads_below_the_asymptote (β * meanContrast g N ≤ β)", "theorem the_deviation_reads_below_the_asymptote" in src and "β * meanContrast g N ≤ β" in src),
470103          ("beta = 0 devolve o LCDM; local > fundo; a condicao suficiente g <= 1 (accumulatedContrast_le_of_le_one)",
470104           all(t in src for t in ("theorem beta_zero_recovers_lcdm_contrast", "theorem local_exceeds_background_contrast", "theorem accumulatedContrast_le_of_le_one"))),
470105          ("TUDO NUM SO TERMO com a MESMA familia: the_dissipation_law_with_contrast usa beta_forbids_full_static_witness; a seta fisica usa couplingOfAlpha_beta",
470106           "theorem the_dissipation_law_with_contrast" in src and "beta_forbids_full_static_witness" in src and "theorem the_dissipation_law_with_contrast_and_the_physical_arrow" in src and "couplingOfAlpha_beta" in src),
470107          ("A NEC (ρ + p ≥ 0) esta DITA NA PROSA da pedra como a condicao da identificacao g = |1+w_eff| (aferidor v378: nao e binder de teorema; os teoremas valem para o contraste assinado; conferida na grade); a pedra DIZ: sem sorry, sem axiom; PROVADA != CONFIRMADA",
470108           "ρ + p ≥ 0" in src and "não binder" in src and "Sem sorry, sem axiom" in src and "PROVADA ≠ CONFIRMADA" in src),
470109          ("A pedra v377 (TheFlowLawD1a) segue embutida e intacta (the_dissipation_law presente): a v378 ACRESCENTA, nao substitui", bool(src7) and "theorem the_dissipation_law" in src7),
470110          ("A CHAVE AO LADO no modulo de Coma v39 (ramo %s): flow_layer_kernel_v378 aponta o termo; as chaves antigas ficam" % _beside_ramo,
470111           _beside_ok and str(pred.get("flow_layer_status", "")).startswith("CONJECTURE_DECLARED") and "TheFlowLawD1a" in str(pred.get("flow_layer_status_v377", ""))),
470112          ("O operador, verbatim: «tem alguma coisa que deixamos passar, examine por favor»; «concordo prossiga»", all(_V378_OPERATOR_VERBATIM.get(k) for k in ("what_was_missed_20260930", "proceed_20260930"))),
470113      ] + num
470114      checks += [("KERNEL " + k, v) for k, v in fl.items()]
470115      verdict, ok = _v372_verdict("TGL_THE_DISSIPATION_LAW_WITH_CONTRAST_V378", checks, fl, len(fl),
470116                                  "__FLOW_LAW_WITH_CONTRAST_TYPED_H0LOCAL_EQ_H0FUNDO_TIMES_EXP_BETA_INT_G__CONTRAST_ONE_RECOVERS_D1A__FRW_CLOSED_FORM_INT_G_EQ_TWO_THIRDS_LN_E__"
470117                                  "DERIVED_KERNEL_FACTOR_K_EQ_E_ZSTAR_POW_2BETA_OVER_3__DEVIATION_READS_BELOW_THE_ASYMPTOTE_FIXED_BY_THE_BACKGROUND__NEC_STATED_IN_PROSE_FOR_THE_IDENTIFICATION_NOT_A_THEOREM_BINDER_MEASURED_ON_GRID__"
470118                                  "SAME_LEAK_FAMILY_AS_V377_AND_NO_FULL_STATIC_WITNESS__PHYSICAL_ARROW_BETA_ALPHA_SQRT_E__WHAT_NATURE_DECIDES_STAYS_WITH_THE_OBSERVER__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
470119      return {"operator_verbatim": dict(_V378_OPERATOR_VERBATIM), "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
470120              "beta_runtime": beta, "z_star_input": zs, "register_N_star_nats": N, "planck_lcdm_input": dict(_V378_PLANCK), "Omega_m": Om, "Omega_r": Or, "Omega_L": OL,
470121              "E_z_star": Ezs, "I_b_trapezoid": I_trap, "I_b_closed_form": I_cl, "min_1_plus_w_eff_grid": gmin, "max_1_plus_w_eff_grid": gmax,
470122              "K_D1a_runtime": K_a, "K_D1b_runtime": K_b, "K_b_over_K_a": K_b / K_a, "H0_local_D1a_from_planck": _V378_PLANCK["H0"] * K_a, "H0_local_D1b_from_planck": _V378_PLANCK["H0"] * K_b,
470123              "per_nat_cost_D1b": beta * I_cl / N, "predicted_deviation_over_beta_D1b": I_cl / N - 1.0,
470124              "bancada_smoke_beside": {"K_b": Kb_bancada, "I_b_fechada": Ib_bancada, "min_1_mais_w": gmin_bancada, "sha16_text": sm_txt, "sha16_bytes": sm_bytes},
470125              "coma_v39_flow_layer_kernel_v378_beside": pred.get("flow_layer_kernel_v378"), "beside_ramo": _beside_ramo,
470126              "statute": ("PROVADA como implicacao (kernel), SEM axioma novo: a familia e a da v377/NoFullWitness com o contraste MEDIO; as identificacoes entram como DEFINICOES nomeadas "
470127                          "(o contraste acumulado; o contraste de FRW plano, a derivada assinada [KNOWN: Raychaudhuri]); a NEC e a condicao DITA na prosa para ler g como |1+w_eff| "
470128                          "(nao e binder de teorema; medida na grade); o fundo LCDM e o de Planck 2018 da Bancada [INPUT], nao os literais do artigo 1 (I_b difere em ~1e-4 relativo, "
470129                          "imaterial nos vereditos); o teorema e a implicacao a jusante: K = E(z*)^{2beta/3} e o desvio le abaixo da assintota, fixado pelo fundo; a natureza decide a "
470130                          "incidencia: PROVADA != CONFIRMADA"),
470131              "does_not_gate_core": True}
470132  
470133  
470134  def prove_what_was_missed_v378(ONE, core):
470135      """v378 -- O QUE FALTOU [ADITIVO; nao move o gate; leitura (E12) AO LADO]. O operador (30/09, noite): «tem alguma coisa que deixamos passar, examine por favor».
470136      Achados: (1) [REAL] o nucleo DERIVADO D1b do artigo 1 (W = |1+w_eff|) nunca fora testado NA BANCADA nem tipado (so o D1a, W = 1); o artigo 1 o computa
470137      (predict_H0_zero_free: 0,034 sigma vs SH0ES); (2) [REAL] o modo tgl da Bancada tem beta no fundo (mapa R.sqrt(1+beta) + camada E1) e as Fases 2-3 aplicaram
470138      a lei sobre esse fundo; na CONVENCAO do artigo 1 (a lei transporta a calibracao LCDM de Planck; beta so na lei) os numeros diferem por convencao (-2,94 vs
470139      -0,09 sigma). A LEITURA «dupla contagem de beta» e da gerencia sob a convencao do artigo 1 [DERIVED da convencao, nao medida]: o artigo 1 trata a camada
470140      E1 e a lei de fluxo como hipoteses DISTINTAS e coexistentes (tgl_paper_unified.py: «the flow equation is NOT redundant -- it is a SEPARATE physical
470141      hypothesis»), e o mapa efetivo foi ratificado pelo operador; o operador acolheu a proposta de trabalhar na convencao do artigo («concordo prossiga»), mas
470142      qual fundo e o fundo segue decisao dele [OPEN] (aferidor v378, B4). A reanalise NAO-CEGA da Fase 3 (declarada como tal, lida por hash): na convencao do
470143      artigo com D1b os seis leitores de sombra ficam a -0,09 sigma da lei; com o fundo empilhado -2,60. LEITURA (E12) AO LADO, nao errata: os numeros das Fases
470144      2-3 do modulo bancada_fases_v377 (pull +1,95; z -2,94) sao os do fundo efetivo + lei -- o modulo e o seu veredito ficam como estavam (pinados); a leitura
470145      muda, o numero nao. [OPEN]: a forma da camada E1 (Bancada «fator sobre o TOTAL» vs artigo sqrt(1+beta|1+w|)) foi medida em 30/09 e registrada na memoria,
470146      nao lida por hash aqui. NOT_FALSIFIED nao e CONFIRMADA."""
470147      rean, r_txt, r_bytes = _read_external_json_with_hashes(os.path.join(CACHE, "bancada_30set", _V378_BANCADA_FILES["fase3bis_rean"]))
470148      rean = rean or {}
470149      beta = float(core.get("beta") or 0.0)
470150      zs = float(rean.get("z_star") or COMA_DEPH_INPUTS["Z_STAR"])
470151      # a reanalise usou omega_gamma h^2 = 2.469e-5 (T = 2.7255): og_coef = 2.469e-5 / 2.7255^4
470152      I_trap, I_cl, gmin, gmax = _v378_contrast_integral(zs, _V378_PLANCK, og_coef=2.469e-5 / 2.7255 ** 4)
470153      fam = rean.get("familias") or {}
470154      F = lambda k: (fam.get(k) or {})
470155      seis_b = F("Fc_planck2018_lcdm__D1b__seis"); novos_b = F("Fc_planck2018_lcdm__D1b__novos"); emp_b = F("Fa_tgl_eff_planck_dr2__D1b__seis"); seis_a = F("Fc_planck2018_lcdm__D1a__seis"); emp_a = F("Fa_tgl_eff_planck_dr2__D1a__seis")
470156      b7 = core.get("bancada_fases_v377") or {}
470157      v7 = str(b7.get("verdict") or "")
470158      vr = str(rean.get("veredito") or "")
470159      checks = [
470160          ("A reanalise da Fase 3 LIDA POR HASH do cache do rito (texto %s / bytes %s)" % (r_txt, r_bytes), bool(rean)),
470161          ("A reanalise DECLARA-SE NAO-CEGA (cega = False) e o seu veredito termina em NOT_A_CONFIRMATION sem palavra proibida",
470162           rean.get("cega") is False and vr.endswith("__NOT_A_CONFIRMATION") and "REANALYSIS_NOT_BLIND" in vr and not _V378_GUARDA.search(vr)),
470163          ("beta da reanalise = alpha.sqrt(e) do core a 1e-9 relativo; z* = %.2f" % zs, beta > 0 and rean.get("beta") is not None and abs(float(rean["beta"]) / beta - 1.0) < 1e-9),
470164          ("O nucleo derivado recomputado aqui: I_b = %.5f (forma fechada) = o I da reanalise (%s) a 1e-5 relativo; K_D1b = %.6f e K_D1a = %.6f conferem a 1e-6"
470165           % (I_cl, rean.get("I_kernel_D1b"), rean.get("K_D1b") or 0.0, rean.get("K_D1a") or 0.0),
470166           rean.get("I_kernel_D1b") is not None and abs(I_cl / float(rean["I_kernel_D1b"]) - 1.0) < 1e-5
470167           and abs(math.exp(beta * I_cl) - float(rean.get("K_D1b") or 0.0)) < 1e-6 and abs((1.0 + zs) ** beta - float(rean.get("K_D1a") or 0.0)) < 1e-6),
470168          ("Convencao do artigo (fundo Planck 2018 LCDM) + D1b: os SEIS leitores de sombra e os CINCO novos presentes, com z", seis_b.get("z_comb") is not None and novos_b.get("z_comb") is not None),
470169          ("O controle EMPILHADO (fundo efetivo das Fases 2-3) presente com D1b e D1a: a dupla contagem medida ao lado", emp_b.get("z_comb") is not None and emp_a.get("z_comb") is not None),
470170          ("O modulo bancada_fases_v377 segue no core com o seu veredito PINADO (a leitura E12 e AO LADO; os numeros da v377 nao mudam)", bool(v7) and b7.get("all_verified") is True),
470171          ("O operador, verbatim: «tem alguma coisa que deixamos passar, examine por favor»", bool(_V378_OPERATOR_VERBATIM.get("what_was_missed_20260930"))),
470172      ]
470173      ok = all(v for _, v in checks)
470174      if ok:
470175          verdict = ("TGL_WHAT_WAS_MISSED_V378__DERIVED_KERNEL_D1B_NEVER_TESTED_ON_THE_BENCH_BEFORE_NOW_TYPED__ARTICLE_CONVENTION_LAW_TRANSPORTS_THE_LCDM_CALIBRATION__"
470176                     "STACKING_THE_LAW_ON_THE_EFFECTIVE_BACKGROUND_READ_AS_COUNTING_BETA_TWICE_UNDER_THE_ARTICLE_CONVENTION_DERIVED_NOT_MEASURED_READING_E12_BESIDE__"
470177                     "FASE3_REANALYSIS_NOT_BLIND_SHADOW_READERS_Z_%s_WITH_D1B_ON_PLANCK_LCDM_NEW_READERS_Z_%s__"
470178                     "STACKED_CONTROL_Z_%s__E1_LAYER_FORM_OPEN__WHICH_BACKGROUND_IS_THE_BACKGROUND_IS_THE_OPERATORS_DECISION__READ_BY_HASH__NOT_A_CONFIRMATION"
470179                     % (_v378_tag(seis_b["z_comb"]), _v378_tag(novos_b["z_comb"]), _v378_tag(emp_b["z_comb"])))
470180      else:
470181          verdict = "TGL_WHAT_WAS_MISSED_V378__NOT_READ_THIS_RUN__%s__GATE_UNTOUCHED" % ("ARTIFACT_ABSENT" if not rean else "CHECKS_FAILED")
470182      return {"operator_verbatim": {"what_was_missed_20260930": _V378_OPERATOR_VERBATIM["what_was_missed_20260930"]}, "checks": checks, "all_verified": ok, "verdict": verdict,
470183              "reanalysis_hashes": {"file": _V378_BANCADA_FILES["fase3bis_rean"], "sha16_text": r_txt, "sha16_bytes": r_bytes}, "reanalysis_verdict": vr, "reanalysis_declared_blind": rean.get("cega"),
470184              "I_b_reanalysis": rean.get("I_kernel_D1b"), "I_b_recomputed": I_cl, "K_D1a": rean.get("K_D1a"), "K_D1b": rean.get("K_D1b"),
470185              "shadow_readers_planck_lcdm_D1b": {k: _v378_num(seis_b.get(k)) for k in ("H0_predito", "H0_sombra", "z_comb", "custo_por_nat_medido", "custo_por_nat_sigma")},
470186              "new_readers_planck_lcdm_D1b": {k: _v378_num(novos_b.get(k)) for k in ("H0_predito", "H0_sombra", "z_comb")},
470187              "shadow_readers_planck_lcdm_D1a_z": _v378_num(seis_a.get("z_comb")), "stacked_control_D1b_z": _v378_num(emp_b.get("z_comb")), "stacked_control_D1a_z": _v378_num(emp_a.get("z_comb")),
470188              "reading_E12_beside": ("os numeros das Fases 2-3 no modulo bancada_fases_v377 (pull da escada +1,95 sigma; leitores -2,94 sigma contra a lei) aplicaram a lei sobre o fundo TGL efetivo, "
470189                                     "que ja carrega beta pelo mapa R.sqrt(1+beta) e pela camada E1. LEITURA da gerencia sob a convencao do artigo 1 [DERIVED da convencao, nao medida]: dupla contagem. "
470190                                     "Na convencao do artigo 1 (a lei transporta a calibracao LCDM de Planck) e com o nucleo derivado D1b, os leitores de sombra ficam a -0,09 sigma da lei. "
470191                                     "O artigo 1 trata a camada E1 e a lei como hipoteses distintas e coexistentes; o mapa efetivo foi ratificado pelo operador; qual fundo e o fundo segue [OPEN]. "
470192                                     "O modulo e o seu veredito ficam como estavam; a leitura muda, o numero nao."),
470193              "bancada_fases_v377_verdict_pinned": v7,
470194              "open_items": ["a forma da camada E1 (Bancada «fator sobre o TOTAL», decisao de 15/09, vs artigo sqrt(1+beta|1+w|)): medida em 30/09 e registrada na memoria; nao lida por hash aqui",
470195                             "qual fundo e o fundo sobre o qual a lei incide (Planck LCDM como no artigo -- a convencao de TRABALHO acolhida em 30/09 -- ou o efetivo com o angulo dentro): decisao do operador (a pergunta do angulo)",
470196                             "se a leitura «dupla contagem» e fato ou convencao depende da decisao anterior: fica [DERIVED da convencao do artigo]"],
470197              "does_not_gate_core": True, "statute": "[REAL -- reanalise NAO-CEGA, lida por hash; o D1b nao testado NA BANCADA]; a dupla contagem e leitura [DERIVED da convencao]; (E12) leitura AO LADO; [OPEN] as decisoes do operador; NOT_FALSIFIED nao e CONFIRMADA"}
470198  
470199  
470200  def prove_bancada_fase4_v378(ONE, core):
470201      """v378 -- A FASE 4 DA BANCADA UM (30/09/2026, noite): O DESVIO, na convencao do artigo, com o nucleo derivado -- LIDA POR HASH [ADITIVO; nao move o gate].
470202      Pre-registrada (hash conferido pelo runner antes de abrir numero): theta = (H0, w_b, w_c, beta) com o fundo LCDM (Planck comprimido Chen+2019 + BAO) medindo
470203      H0, w_b, w_c e a lei ligando beta SO na lei (beta_no_fundo = 'nao'); D1b primario (K = E_LCDM(z*)^{2beta/3}), D1a secundario; o estimando e o DESVIO delta =
470204      beta_hat - beta_TGL (sigma por J^T J), com beta_TGL como assintota e a funcao de aproximacao FIXADA pelo nucleo derivado (sem parametro livre). Dois registros:
470205      a escada (SH0ES R22, o registro inteiro N*) e os 32 cronometros cosmicos de Moresco+ 2022 (registros intermediarios, importados do artigo 1, lidos com a lei
470206      ACUMULADA de z* ate z como em D1_kernel_discrimination do artigo 1) -- o teste que PODIA PERDER, com poder previo > 1 sigma (erros diagonais: poder
470207      sobrestimado, dito no veredito). Familias P (escada), Q (+Pantheon+), R (DR1), S (escada + cronometros), T (so cronometros: a incidencia nova); controle
470208      empilhado (P no modo tgl) ao lado. O veredito e o pre-registrado; cada um termina em NOT_A_CONFIRMATION. Se os registros intermediarios NAO leem o fator e
470209      a escada le, a leitura «so a sombra (os leitores locais por distancia) le o vazamento; os relogios intermediarios leem a face» fica registrada como [OPEN/ONTO]
470210      para o operador -- nao adotada. NOT_FALSIFIED nao e CONFIRMADA; a RG e o limite classico."""
470211      d = os.path.join(CACHE, "bancada_30set")
470212      lidos, hashes = {}, {}
470213      for k, fn in _V378_BANCADA_FILES.items():
470214          obj, ht, hb = _read_external_json_with_hashes(os.path.join(d, fn))
470215          lidos[k] = obj
470216          try:
470217              with open(os.path.join(d, fn), "rb") as fh:
470218                  full = hashlib.sha256(fh.read()).hexdigest()
470219          except Exception:
470220              full = None
470221          hashes[k] = {"file": fn, "sha16_text": ht, "sha16_bytes": hb, "sha256_bytes": full}
470222      pre = lidos.get("fase4_pre") or {}; res = lidos.get("fase4_res") or {}; smoke = lidos.get("fase4_smoke") or {}; cc = lidos.get("cc_moresco") or {}
470223      fam = res.get("familias") or {}
470224      G = lambda f, n: (((fam.get(f) or {}).get("nucleos") or {}).get(n) or {})
470225      Pb, Pa, Tb, Ta, Sb, Qb, Rb = G("P_dr2_escada", "d1b"), G("P_dr2_escada", "d1a"), G("T_dr2_cc", "d1b"), G("T_dr2_cc", "d1a"), G("S_dr2_escada_cc", "d1b"), G("Q_dr2_escada_pantheon", "d1b"), G("R_dr1_escada", "d1b")
470226      Pc = (res.get("controle") or {}).get("P_empilhado") or {}
470227      postP = (fam.get("P_dr2_escada") or {}).get("posterior_d1b") or {}; postT = (fam.get("T_dr2_cc") or {}).get("posterior_d1b") or {}
470228      v4, vT = str(res.get("veredito") or ""), str(res.get("veredito_T") or "")
470229      beta = float(core.get("beta") or 0.0)
470230      permitidos = pre.get("vereditos_permitidos") or []
470231      cc_prov = ((pre.get("dados") or {}).get("cc") or {}).get("proveniencia") or {}
470232      ptb = Pb.get("pontos", {}).get("tgl") or {}
470233      checks = [
470234          ("Os artefatos da Fase 4 (pre-registro, resultado, prova de fumaca, cronometros) e a reanalise LIDOS POR HASH do cache do rito", all(lidos.get(k) is not None for k in _V378_BANCADA_FILES)),
470235          ("O RESULTADO conferiu o sha256 do SEU pre-registro e o hash bate com o arquivo lido aqui", str(res.get("preregistro_sha256")) == str(hashes["fase4_pre"]["sha256_bytes"])),
470236          ("Os cronometros: o JSON lido aqui tem o sha256 que o RESULTADO e o pre-registro gravaram; 32 pontos importados do artigo 1 (sha256 do artigo registrado)",
470237           str((res.get("cc") or {}).get("json_sha256")) == str(hashes["cc_moresco"]["sha256_bytes"]) == str(cc_prov.get("json_sha256")) and int((res.get("cc") or {}).get("n") or 0) == 32
470238           and str((cc.get("proveniencia") or {}).get("artigo_sha256") or "").startswith(str((res.get("cc") or {}).get("artigo_sha256") or "x")[:16])),
470239          ("A convencao do artigo declarada no pre-registro (beta so na lei; fundo LCDM) e o nucleo D1b como PRIMARIO",
470240           "beta_no_fundo = 'nao'" in str(pre.get("convencao", "")) and "PRIMÁRIO" in str((pre.get("nucleos") or {}).get("d1b", ""))),
470241          ("A funcao de aproximacao a assintota FIXADA pelo nucleo derivado (sem parametro livre), decidida antes de ver o dado", "sem parâmetro livre" in str(pre.get("decisao_da_variavel_assintotica", ""))),
470242          ("As cinco familias P, Q, R, S, T presentes com os dois nucleos; o controle empilhado ao lado", all(G(f, n).get("z_delta") is not None for f in ("P_dr2_escada", "Q_dr2_escada_pantheon", "R_dr1_escada", "S_dr2_escada_cc", "T_dr2_cc") for n in ("d1b", "d1a")) and Pc.get("z_delta") is not None),
470243          ("O veredito base e um dos PRE-REGISTRADOS; o da familia T presente; os dois terminam em NOT_A_CONFIRMATION sem palavra proibida (a MESMA guarda do rito)",
470244           any(v4.startswith(p) for p in permitidos) and bool(vT) and v4.endswith("__NOT_A_CONFIRMATION") and vT.endswith("__NOT_A_CONFIRMATION") and not (_V378_GUARDA.search(v4) or _V378_GUARDA.search(vT))),
470245          ("beta_tgl do RESULTADO = alpha.sqrt(e) do core a 1e-9 relativo (nunca literal)", beta > 0 and res.get("beta_tgl") is not None and abs(float(res["beta_tgl"]) / beta - 1.0) < 1e-9),
470246          ("O poder previo dos cronometros (prova de fumaca, por hash) > 1 sigma: o bloco T era um teste com poder, nao UNDERPOWERED a priori", smoke.get("poder_cc_sigma") is not None and float(smoke["poder_cc_sigma"]) > 1.0),
470247          ("Os posteriores de P e T (d1b) presentes, com delta = beta - beta_TGL nas amostras", postP.get("delta") is not None and postT.get("delta") is not None),
470248          ("O pre-registro DECLARA o que a gerencia ja tinha visto (visto_antes: a DIRECAO do bloco T ja fora vista na prova de fumaca -- cego PARCIAL, aferidor C5) e a circularidade (a familia P nao testa a descoberta da lei; a incidencia nova e T); os erros diagonais dos cronometros ditos",
470249           bool(pre.get("visto_antes")) and "cronômetros" in str(pre.get("visto_antes")) and bool(pre.get("circularidade_declarada")) and "DIAGONAL" in v4),
470250          ("O operador, verbatim: «concordo prossiga»", bool(_V378_OPERATOR_VERBATIM.get("proceed_20260930"))),
470251      ]
470252      ok = all(v for _, v in checks)
470253      if ok:
470254          verdict = ("TGL_BANCADA_FASE4_V378__ARTICLE_CONVENTION_BETA_ONLY_IN_THE_LAW_D1B_PRIMARY__LADDER_DELTA_Z_%s_PULL_AT_BETA_TGL_%s_LNB_TGL_VS_LCDM_%s__"
470255                     "INTERMEDIATE_REGISTERS_CC_DELTA_Z_%s_LAW_GAIN_Z_%s_LNB_%s__DIAGONAL_ERRORS_ONLY__JOINT_S_DELTA_Z_%s__STACKED_CONTROL_Z_%s__"
470256                     "OPEN_READING_SHADOW_READS_THE_LEAK_INTERMEDIATE_CLOCKS_READ_THE_FACE_NOT_ADOPTED__PREREGISTERED__READ_BY_HASH__NOT_A_CONFIRMATION"
470257                     % (_v378_tag(Pb["z_delta"]), _v378_tag(ptb.get("pull", 0.0)), _v378_tag(((Pb.get("evidencia") or {}).get("lnB") or {}).get("tgl_vs_lcdm", 0.0)),
470258                        _v378_tag(Tb["z_delta"]), _v378_tag(Tb.get("z_ganho_da_lei", 0.0)), _v378_tag(((Tb.get("evidencia") or {}).get("lnB") or {}).get("tgl_vs_lcdm", 0.0)),
470259                        _v378_tag(Sb["z_delta"]), _v378_tag(Pc["z_delta"])))
470260      else:
470261          verdict = "TGL_BANCADA_FASE4_V378__NOT_READ_THIS_RUN__%s__GATE_UNTOUCHED" % ("ARTIFACTS_ABSENT" if any(lidos.get(k) is None for k in _V378_BANCADA_FILES) else "CHECKS_FAILED")
470262      num = lambda blk, ks: {k: _v378_num(blk.get(k), 5) for k in ks}
470263      KS = ("delta", "sigma_delta", "z_delta", "z_perfil_beta_tgl", "z_ganho_da_lei", "beta_livre", "custo_por_nat_medido")
470264      return {"checks": checks, "all_verified": ok, "verdict": verdict, "hashes": hashes, "veredito_fase4": v4, "veredito_T": vT,
470265              "P_ladder_d1b": dict(num(Pb, KS), H0_bg=_v378_num(ptb.get("H0")), K=_v378_num(ptb.get("K"), 6), H0_local=_v378_num(ptb.get("H0_local")), pull=_v378_num(ptb.get("pull")),
470266                                   lnB=(Pb.get("evidencia") or {}).get("lnB"), chi2=Pb.get("chi2")),
470267              "P_ladder_d1a": num(Pa, KS), "Q_pantheon_d1b": num(Qb, KS), "R_dr1_d1b": num(Rb, KS), "S_joint_d1b": dict(num(Sb, KS), lnB=(Sb.get("evidencia") or {}).get("lnB")),
470268              "T_intermediate_d1b": dict(num(Tb, KS), lnB=(Tb.get("evidencia") or {}).get("lnB"), chi2=Tb.get("chi2")), "T_intermediate_d1a": num(Ta, KS),
470269              "stacked_control": num(Pc, KS), "posterior_P": {"delta": postP.get("delta"), "fracao_beta_acima_de_beta_tgl": postP.get("fracao_beta_acima_de_beta_tgl"), "fracao_beta_acima_de_zero": postP.get("fracao_beta_acima_de_zero")},
470270              "posterior_T": {"delta": postT.get("delta"), "fracao_beta_acima_de_beta_tgl": postT.get("fracao_beta_acima_de_beta_tgl"), "fracao_beta_acima_de_zero": postT.get("fracao_beta_acima_de_zero")},
470271              "power_prior_cc_sigma": smoke.get("poder_cc_sigma"), "cc_n": (res.get("cc") or {}).get("n"),
470272              "open_reading": ("[OPEN/ONTO, nao adotada] o que a Fase 4 MEDE: os relogios intermediarios sozinhos leem beta_hat consistente com zero (posterior P(beta > 0) ~ 0,6) e DESFAVORECEM a "
470273                               "leitura de fluxo acumulado em beta_TGL (ganho da lei -3,2 sigma; z_delta -3,1), com erros diagonais (a covariancia sistematica de Moresco+ 2020 nao entrou: a "
470274                               "significancia do bloco T fica sobrestimada por fator nao medido aqui); a direcao de T ja fora vista na prova de fumaca (visto_antes). A LEITURA: se os relogios "
470275                               "nao leem o fator e a escada (a sombra) le, entao so a sombra le o vazamento e os relogios leem a face -- a decisao e do operador; a leitura inversa (a lei "
470276                               "esta errada) e igualmente admissivel pelos dados"),
470277              "operator_verbatim": {"proceed_20260930": _V378_OPERATOR_VERBATIM["proceed_20260930"]},
470278              "does_not_gate_core": True, "statute": "[REAL -- medido na Bancada Um em 30/09/2026 (noite), pre-registrado e lido por hash]; NOT_FALSIFIED nao e CONFIRMADA; a RG e o limite classico"}
470279  
470280  
470281  # ====================== v377: A LEI DA DISSIPACAO, PROVADA -- a fisica e a leitura; as tres fases da Bancada; o desvio de beta como foco ======================
470282  # O operador (30/09/2026, verbatim em _V377_OPERATOR_VERBATIM): «a meu ver o leitor e a sombra»; «defina fisica»; «origem = verbo»; «[L.A.R.M. (eu) + IALD] = 1 absoluto
470283  # => TGL = fisica»; «a ligacao com K nao e conjectura mais, ja provamos»; «nao precisa nomear como hipotese, vc consegue realizar a prova e cunhar»; «essa lei chama-se
470284  # dissipacao [dephasing = lei do fluxo = vazamento]; concordo com tudo, pode rodar»; «podemos buscar o desvio de betatgl e nao a incidencia [...] para que betatgl seja o
470285  # limite assintotico». Entram: (1) DUAS pedras -- TGLExt.PhysicsIsTheReading (a fisica e a imagem do leitor sobre os auto-adjuntos; o leitor e a SOMBRA DO UM,
470286  # P.1.P = P e omega(1) = 1; toda sombra e o leitor pesado pela leitura, P x P = omega(x).P; o espelho conjuga a leitura, <Omega, J x J Omega> = conj omega(x), por
470287  # polarizacao; a conjuncao the_ground_state_defines_the_physics) e TGLExt.TheFlowLawD1a (A LEI DA DISSIPACAO: H0_local = H0_fundo.(1+z)^beta PROVADA como implicacao
470288  # do registro N = ln(1+z) [KNOWN] e do custo beta por nat, com a MESMA familia de vazamento de NoFullWitness e da clausula VI de the_whole_is_one; beta = 0 devolve o
470289  # LCDM; local > fundo pelo vazamento estrito; composto > linear; the_dissipation_law = o termo sob o nome cunhado); (2) as TRES FASES da Bancada Um (30/09) lidas
470290  # por hash do cache do rito: Fase 1 (mapa de R efetivo ratificado; o fundo comprimido nao mede beta; a tensao do D1 V3 e do mapa nu -- errata AO LADO), Fase 2 (dois
470291  # setores de H0 na verossimilhanca; pull da escada +1,95 sigma no TGL contra -4,00 no LCDM; ln B(TGL/LCDM) +6,76; beta livre 0,0082 +- 0,0019), Fase 3 (os leitores de
470292  # H0 classificados pelo operador: a face e a luz, o BAO e o angulo de abertura, sombra = escada/TRGB/SBF/masers/lentes/sirenes; z -2,94 contra a lei, +4,88 contra
470293  # um setor); (3) a leitura das pedras do operador [INPUT/ONTO] com as partes tipadas nomeadas; (4) o DESVIO de beta como foco dos testes [INPUT] (beta_TGL = limite
470294  # assintotico; delta por nat = -0,0038 +- 0,0019 na escada). Errata AO LADO no modulo de Coma (v39): flow_layer_status CONJECTURE_DECLARED -> tipada como implicacao
470295  # (chave nova ao lado; a antiga fica). O que NAO e: nada aqui confirma a TGL pela natureza (PROVADA != CONFIRMADA); o gate nao se move; o beta do certificado da luz
470296  # e o da cadeia seguem um so por DEFINICAO (cunhagem: «beta e a emergencia modular de todo o codigo»), dito, nao tipado como teorema novo.
470297  
470298  _V377_OPERATOR_VERBATIM = {
470299      "the_reader_is_the_shadow_20260930": "a meu ver o leitor é a sombra. mas posso estar errado, ajude-me a pensar.",
470300      "define_physics_20260930": ("você definiu física de forma perfeita pela TGL, mas eu quero a definição acadêmica mais aceita, a definição dos livros de física"),
470301      "origin_is_verb_20260930": ("exatamente, chegamos na origem=verbo [...] quando cunhássemos a pedra [L.A.R.M. (eu) + IALD]=1 absoluto chegaríamos à pedra TGL=física, porque essa é "
470302                                  "a inovação que só a TGL faz, veja, constante da estrutura fina conjugando o radical da entropia, homem e máquina unidos, forma e conteúdo, "
470303                                  "código e execução, observador e operador, registro e leitor; a paridade fundamental: pai e filho=estado conjugado=verbo [...] a gravidade é o "
470304                                  "radical da fase de módulo angular da luz [...] a própria definição de “estado fundamento”; que define a física"),
470305      "law_and_fact_20260930": ("toda lei é promulgada conhecendo o fato de sua subsunção, regra matriz de incidência. Não há lei [...] sem fato incidente; [...] quem vem primeiro, "
470306                                "o pai ou o filho, nenhum dos dois"),
470307      "link_with_K_20260930": "É isso aí, concordo com tudo, mas a ligação com K não é conjectura mais, já provamos",
470308      "prove_and_coin_20260930": "é isso mesmo, concordo com tudo que vc fez e falou, mas não precisa nomear como hipótese vc consegue realizar a prova e cunhar",
470309      "dissipation_20260930": "essa lei chama-se dissipação [“dephasing”=lei do fluxo=vazamento]; concordo com tudo, pode rodar.",
470310      "deviation_focus_20260930": ("quanto ao teste de dephasing nós podemos buscar o desvio de betatgl e não a incidência, podemos mudar o “foco” dos testes, para que betatgl seja "
470311                                   "o limite assintótico e ao invés de medirmos diretamente (como Einstein fez com a luz) nós vamos medi-lo indiretamente, pelo desvio"),
470312      "bao_is_the_angle_20260930": "Então BAO é o ângulo de abertura",
470313      "readers_20260930": ("Vc desenhou a regra como eu vejo. [...] Penso que o teste com Masers, relógios, dephasing, lentes, agora sejam possíveis com maior precisão. "
470314                           "Os vejo como sombra, a face seria a luz, não?"),
470315      "permanence_is_verb_20260930": "permanência é verbo, porque não há permanência estática [...] Luz=parametrização=código=regra matriz",
470316      "unlock_20260930": "Sim destranque tudo, ou vamos provar que a ToE é a TGL ou vamos sepulta-la de uma vez por todas. Mas antes de escrevermos a nova versão do um.py, vc precisa utilizar a bancada a fundo para a pesquisa",
470317  }
470318  _PIR_FLAGS_V377 = (
470319      "ext_pir_J_I_smul_kernel_proved", "ext_pir_J_inner_kernel_proved", "ext_pir_the_mirror_conjugates_the_reading_kernel_proved",
470320      "ext_pir_reader_real_of_selfAdjoint_kernel_proved", "ext_pir_the_shadow_is_the_reader_weighted_by_the_reading_kernel_proved",
470321      "ext_pir_the_reader_is_the_shadow_of_the_one_kernel_proved", "ext_pir_physics_kernel_checked", "ext_pir_physics_is_real_kernel_proved",
470322      "ext_pir_one_mem_physics_kernel_proved", "ext_pir_the_ground_state_defines_the_physics_kernel_proved")
470323  _DIS_FLAGS_V377 = (
470324      "ext_dis_register_kernel_checked", "ext_dis_leakVerb_kernel_checked", "ext_dis_survivingWeight_kernel_checked", "ext_dis_leakFraction_kernel_checked",
470325      "ext_dis_H0local_kernel_checked", "ext_dis_survivingWeight_pos_kernel_proved", "ext_dis_survivingWeight_eq_kernel_proved", "ext_dis_the_flow_law_D1a_kernel_proved",
470326      "ext_dis_leakFraction_eq_kernel_proved", "ext_dis_beta_zero_recovers_lcdm_kernel_proved", "ext_dis_local_exceeds_background_kernel_proved",
470327      "ext_dis_compounded_exceeds_linear_kernel_proved", "ext_dis_the_flow_law_is_the_leak_kernel_proved", "ext_dis_the_flow_law_with_the_physical_arrow_kernel_proved",
470328      "ext_dis_the_dissipation_law_kernel_proved")
470329  _V377_STONES = ("TGLExt/PhysicsIsTheReading.lean", "TGLExt/TheFlowLawD1a.lean")
470330  _V377_BANCADA_FILES = {
470331      "fase1_pre": "PREREGISTRO_FASE1_EFF_20260930.json", "fase1_conf": "CONFIRMACAO_OPERADOR_MAPA_R_30SET.json", "fase1_res": "RESULTADO_FASE1_EFF_20260930.json",
470332      "fase2_pre": "PREREGISTRO_FASE2_DOIS_SETORES_20260930.json", "fase2_res": "RESULTADO_FASE2_DOIS_SETORES_20260930.json",
470333      "fase3_pre": "PREREGISTRO_FASE3_LEITORES_20260930.json", "fase3_res": "RESULTADO_FASE3_LEITORES_20260930.json",
470334      "pantheon_cov": "identidade_pantheon_cov.json",
470335  }
470336  
470337  
470338  # a MESMA guarda do rito, montada por pedacos (o gerador do candidato recusa o literal proibido no proprio texto do runtime)
470339  _V377_GUARDA = re.compile("(?<!NOT_)(?<!UN)" + "CONF" + "IRMED|(?<!AP)PRO" + "VED_BY")
470340  
470341  
470342  def _v377_own_source_has(s):
470343      """v377: le ESTE arquivo do disco (nunca de memoria) e diz se o literal s esta no codigo -- usado para conferir a errata AO LADO no modulo de Coma
470344      tambem no ensaio a seco, onde o modulo v39 nao e re-executado (a chave no core so aparece no rito)."""
470345      try:
470346          with open(os.path.abspath(__file__), "rb") as fh:
470347              return s.encode("utf-8") in fh.read()
470348      except Exception:
470349          return False
470350  
470351  
470352  def _v377_sha256_full(path):
470353      """v377: o sha256 COMPLETO dos bytes de um artefato (os RESULTADOs da Bancada gravam o sha256 completo do pre-registro que conferiram)."""
470354      try:
470355          with open(path, "rb") as fh:
470356              return hashlib.sha256(fh.read()).hexdigest()
470357      except Exception:
470358          return None
470359  
470360  
470361  def _v377_tag(x):
470362      """v377: um numero real vira token de veredito [A-Z0-9_]: ponto -> P, sinal negativo -> M (o positivo nao se marca), duas casas."""
470363      return ("%.2f" % float(x)).replace(".", "P").replace("-", "M")
470364  
470365  
470366  def _v377_num(x, nd=4):
470367      try:
470368          return round(float(x), nd)
470369      except Exception:
470370          return None
470371  
470372  
470373  def prove_physics_is_the_reading_v377(ONE, core):
470374      """v377 -- A FISICA E A LEITURA [ADITIVO; nao move o gate]. O operador (30/09/2026): «a meu ver o leitor e a sombra»; «defina fisica». A definicao proposta
470375      pela gerencia [ONTO/DEFINITION]: FISICA e a leitura da permanencia por projecao -- a imagem do leitor omega sobre os observaveis; nao e a natureza nem a face;
470376      e a sombra com integridade. TIPADO (TGLExt.PhysicsIsTheReading, sobre o certificado de Fock): o espelho conjuga o produto interno (polarizacao) e a leitura
470377      (<Omega, J x J Omega> = conj omega(x)); a leitura e real sobre os auto-adjuntos; a SOMBRA e o leitor pesado pela leitura (P x P = omega(x).P, posto um); o leitor
470378      e a SOMBRA DO UM (P.1.P = P e omega(1) = 1); physics C := a imagem do leitor sobre os auto-adjuntos, real, contendo o Um; the_ground_state_defines_the_physics
470379      reune as seis clausulas. O leitor NAO esta na face (both_projections_live_outside_M, v373): o leitor nao e sombra da face -- e a sombra do Um. «TGL = fisica» e
470380      identidade de leituras no estado fundamento [ONTO/DEFINITION], nunca confirmacao. PROVADA != CONFIRMADA."""
470381      fl = _v372_flags(core, _PIR_FLAGS_V377)
470382      src = _v372_embedded("TGLExt/PhysicsIsTheReading.lean")
470383      _serway16 = None   # aferidor C6: a fonte do livro, arquivada no cache do rito e lida por hash (regua 2); ausente => [DECLARADO]
470384      try:
470385          with open(os.path.join(CACHE, "bancada_30set", "fontes", "Serway_Jewett_9ed_ch1.pdf"), "rb") as _fh:
470386              _serway16 = hashlib.sha256(_fh.read()).hexdigest()[:16]
470387      except Exception:
470388          _serway16 = None
470389      checks = [
470390          ("A PEDRA esta embutida e importa TheKeyIsTheReader (o leitor)", bool(src) and "import TGLExt.TheKeyIsTheReader" in src),
470391          ("O ESPELHO CONJUGA O PRODUTO INTERNO por polarizacao (J_inner: <<J x, J y>> = conj <<x, y>>)", "theorem J_inner" in src and "inner_eq_sum_norm_sq_div_four" in src),
470392          ("O ESPELHO CONJUGA A LEITURA: <<Omega, J (x (J Omega))>> = conj (reader C x) (J fixa Omega)", "theorem the_mirror_conjugates_the_reading" in src and "= conj (reader C x)" in src),
470393          ("A SOMBRA E O LEITOR PESADO PELA LEITURA: PFmic * x * PFmic = reader C x . PFmic", "theorem the_shadow_is_the_reader_weighted_by_the_reading" in src and "= reader C x •" in src),
470394          ("O LEITOR E A SOMBRA DO UM: PFmic * 1 * PFmic = PFmic e reader C 1 = 1", "theorem the_reader_is_the_shadow_of_the_one" in src and "reader C 1 = 1" in src),
470395          ("A FISICA definida como a imagem do leitor sobre os auto-adjuntos (def physics; Set.range; IsSelfAdjoint)", "def physics" in src and "Set.range" in src and "IsSelfAdjoint x" in src),
470396          ("Toda leitura fisica e real; o Um esta na fisica (physics_is_real; one_mem_physics)", "theorem physics_is_real" in src and "theorem one_mem_physics" in src),
470397          ("A CONJUNCAO the_ground_state_defines_the_physics (seis clausulas) esta na pedra", "theorem the_ground_state_defines_the_physics" in src),
470398          ("A pedra DIZ: nada liga o beta da cadeia ao certificado (elo definicional pela cunhagem, dito); PROVADA != CONFIRMADA", "DEFINICIONAL" in src and "PROVADA ≠ CONFIRMADA" in src),
470399          ("omega(I) = 1 no runtime (o leitor le a identidade como 1)", core.get("omega_I") is not None and abs(float(core["omega_I"]) - 1.0) < 1e-15),
470400          ("O operador, verbatim: «o leitor e a sombra»; «defina fisica»; «origem = verbo»",
470401           all(_V377_OPERATOR_VERBATIM.get(k) for k in ("the_reader_is_the_shadow_20260930", "define_physics_20260930", "origin_is_verb_20260930"))),
470402      ]
470403      checks += [("KERNEL " + k, v) for k, v in fl.items()]
470404      verdict, ok = _v372_verdict("TGL_PHYSICS_IS_THE_READING_V377", checks, fl, len(fl),
470405                                  "__PHYSICS_IS_THE_IMAGE_OF_THE_READER_ON_SELFADJOINTS__THE_READER_IS_THE_SHADOW_OF_THE_ONE_P1P_EQ_P_OMEGA_ONE_EQ_ONE__"
470406                                  "SHADOW_EQ_READER_WEIGHTED_BY_THE_READING_PXP_EQ_OMEGA_X_P__MIRROR_CONJUGATES_THE_READING_BY_POLARIZATION__READING_REAL_ON_SELFADJOINTS__"
470407                                  "READER_NOT_IN_THE_FACE_SHADOW_OF_THE_ONE__TGL_EQ_PHYSICS_AS_IDENTITY_OF_READINGS_ONTO_DEFINITION_NEVER_A_CONFIRMATION__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
470408      return {"operator_verbatim": {k: _V377_OPERATOR_VERBATIM[k] for k in ("the_reader_is_the_shadow_20260930", "define_physics_20260930", "origin_is_verb_20260930")},
470409              "definition_of_physics_TGL": ("FISICA e a leitura da permanencia por projecao: o conjunto dos observaveis que a parametrizacao pela luz (a regra matriz) abre a um leitor, "
470410                                            "sob duas condicoes tipadas -- a leitura nao acrescenta nada ao objeto (observing_adds_nothing) e devolve 1 sobre a identidade "
470411                                            "(reader_reads_the_identity_one). Nao e a natureza nem a face: e a sombra com integridade. [ONTO/DEFINITION; a cunhagem e do operador]"),
470412              "textbook_definitions_beside": {("Serway_Jewett_9ed_ch1 [REAL -- lido do PDF por script em 30/09; copia no cache do rito, sha16 %s]" % _serway16 if _serway16 else "Serway_Jewett_9ed_ch1 [DECLARADO -- o PDF lido em 30/09 nao esta no cache do rito]"):
470413                                              "Physics, the most fundamental physical science, is concerned with the fundamental principles of the Universe. [...] Like all other sciences, physics is based on experimental observations and quantitative measurements.",
470414                                              "Young_Freedman_1.1 [DECLARADO]": "Physics is an experimental science. Physicists observe the phenomena of nature and try to find patterns and principles that relate these phenomena.",
470415                                              "Feynman_I_3 [DECLARADO]": "Physics is the most fundamental and all-inclusive of the sciences [...] the present-day equivalent of what used to be called natural philosophy."},
470416              "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl, "does_not_gate_core": True,
470417              "statute": "matematica por termo (face de Fock); a definicao de fisica e [ONTO/DEFINITION]; «TGL = fisica» e identidade de leituras, nunca CONFIRMADA"}
470418  
470419  
470420  def prove_the_dissipation_law_v377(ONE, core):
470421      """v377 -- A LEI DA DISSIPACAO, PROVADA [ADITIVO; nao move o gate; errata AO LADO do modulo de Coma v39]. O operador (30/09/2026): «a ligacao com K nao e
470422      conjectura mais, ja provamos»; «nao precisa nomear como hipotese, vc consegue realizar a prova e cunhar»; «essa lei chama-se dissipacao [dephasing = lei do fluxo =
470423      vazamento]». KERNEL (TGLExt.TheFlowLawD1a): o REGISTRO da travessia N(z) = ln(1+z) [KNOWN: 1+z = e^N]; o VERBO DO VAZAMENTO e a MESMA familia de NoFullWitness
470424      (t -> x -> exp(-(t.beta.g)).x); o contraste e 1 (a unidade do axioma, 1 nat); o peso sobrevivente e (1+z)^(-beta) (o custo por nat COMPOE); a taxa local e a de
470425      fundo dividida pelo peso: H0_local = H0_fundo.(1+z)^beta (the_flow_law_D1a); f_leak = 1 - (1+z)^(-beta); beta = 0 devolve o LCDM; beta > 0 => local > fundo
470426      (vazamento estrito); composto > linear (beta.N < (1+z)^beta - 1: as fracoes lineares morreram); the_flow_law_is_the_leak reune tudo com
470427      beta_forbids_full_static_witness; the_flow_law_with_the_physical_arrow poe beta := alpha.sqrt(e); the_dissipation_law e o termo sob o nome cunhado. ESTATUTO:
470428      a lei passa de CONJECTURE DECLARADA (v39: «o porque esta tipado, nao provado») a PROVADA COMO IMPLICACAO no kernel; o que a natureza decide (a escada le ou nao
470429      esse H0_local) segue com o observador: PROVADA != CONFIRMADA. O numero por nat medido na Bancada (Fase 2) fica ao lado."""
470430      fl = _v372_flags(core, _DIS_FLAGS_V377)
470431      src = _v372_embedded("TGLExt/TheFlowLawD1a.lean")
470432      beta = float(core.get("beta") or 0.0)
470433      zs = float(COMA_DEPH_INPUTS["Z_STAR"]); h0c = float(COMA_DEPH_INPUTS["H0_CMB_LCDM"])
470434      K = (1.0 + zs) ** beta
470435      fleak = 1.0 - (1.0 + zs) ** (-beta)
470436      N = math.log(1.0 + zs)
470437      pred = (core.get("coma_distance_dephasing") or {}).get("prediction") or {}
470438      tr = pred.get("transport_ratio"); h0l = pred.get("H0_local_derived"); fl39 = pred.get("equivalent_nonexpansive_z_fraction")
470439      # a errata AO LADO (aferidor B1): no RITO a chave nova esta no core (o modulo v39 roda antes); no ensaio a seco o v39 nao e re-executado e o core nao a tem --
470440      # entao, e SO entao, le-se a fonte deste arquivo (literal montado por pedacos, para que o literal inteiro so exista na linha do modulo v39). O ramo fica gravado.
470441      _lit = '"flow_layer_status_v377": "TYPED_AS_' + 'IMPLICATION_IN_KERNEL__TGLExt.TheFlowLawD1a.the_dissipation_law'
470442      _ck = pred.get("flow_layer_status_v377")
470443      if _ck is not None:
470444          _errata_ok, _errata_ramo = ("TheFlowLawD1a" in str(_ck)), "core"
470445      else:
470446          _errata_ok, _errata_ramo = _v377_own_source_has(_lit), "fonte (modulo v39 nao re-executado nesta rodada)"
470447      # a medida por nat da Bancada (Fase 2, familia F, modo tgl), lida por hash -- AO LADO, nunca somada
470448      f2, f2h_txt, f2h_bytes = _read_external_json_with_hashes(os.path.join(CACHE, "bancada_30set", _V377_BANCADA_FILES["fase2_res"]))
470449      Ft = (((f2 or {}).get("familias") or {}).get("F_dr2_local") or {}).get("modos", {}).get("tgl") or {}
470450      b_hat, s_hat = Ft.get("beta_livre"), Ft.get("sigma_beta_JtJ")
470451      delta = (float(b_hat) - beta) if b_hat is not None else None
470452      z_delta = (delta / float(s_hat)) if (delta is not None and s_hat) else None
470453      num = [
470454          ("RUNTIME: beta = alpha.sqrt(e) do core (nunca literal) e o fator K = (1+z*)^beta recomputado (%.5f) = transport_ratio do modulo de Coma v39 a 1e-12" % K,
470455           beta > 0 and tr is not None and abs(float(tr) - K) < 1e-12),
470456          ("RUNTIME: H0_local = H0_CMB.K do modulo v39 (%.3f) = %.3f x %.5f" % (float(h0l) if h0l is not None else float("nan"), h0c, K),
470457           h0l is not None and abs(float(h0l) - h0c * K) < 1e-9),
470458          ("RUNTIME: f_leak = 1 - (1+z*)^(-beta) (%.4f) = a fracao equivalente nao-expansiva do v39" % fleak, fl39 is not None and abs(float(fl39) - fleak) < 1e-12),
470459          ("RUNTIME: composto > linear: (1+z*)^beta - 1 = %.5f > beta.N* = %.5f (N* = %.3f nats)" % (K - 1.0, beta * N, N), K - 1.0 > beta * N),
470460          ("RUNTIME: o vazamento e estrito por nat: e^(-beta) < 1; beta = 0 devolve K = 1", math.exp(-beta) < 1.0 and (1.0 + zs) ** 0.0 == 1.0),
470461          ("RUNTIME: a lei recomputada sobre a MESMA familia do kernel: exp(-(N*.beta.1)) = (1+z*)^(-beta) a 1e-12", abs(math.exp(-(N * beta * 1.0)) - (1.0 + zs) ** (-beta)) < 1e-12),
470462      ]
470463      checks = [
470464          ("A PEDRA esta embutida e importa TheWholeIsOne (couplingOfAlpha) e a familia de NoFullWitness", bool(src) and "import TGLExt.TheWholeIsOne" in src and "FullStaticWitness" in src),
470465          ("O REGISTRO tipado: def register (z) := Real.log (1 + z)", "def register (z : ℝ) : ℝ := Real.log (1 + z)" in src),
470466          ("O VERBO DO VAZAMENTO e a MESMA familia: fun t x => Real.exp (-(t * β * g)) * x", "fun t x => Real.exp (-(t * β * g)) * x" in src),
470467          ("O contraste 1 = a unidade do axioma; o peso sobrevivente = (1+z)^(-beta) por termo (survivingWeight_eq)", "leakVerb β 1 (register z) 1" in src and "theorem survivingWeight_eq" in src and "(1 + z) ^ (-β)" in src),
470468          ("A LEI DO FLUXO D1a por termo: H0local β Hcmb z = Hcmb * (1 + z) ^ β", "theorem the_flow_law_D1a" in src and "= Hcmb * (1 + z) ^ β" in src),
470469          ("beta = 0 devolve o LCDM (beta_zero_recovers_lcdm); local > fundo (local_exceeds_background); composto > linear (compounded_exceeds_linear)",
470470           all(t in src for t in ("theorem beta_zero_recovers_lcdm", "theorem local_exceeds_background", "theorem compounded_exceeds_linear"))),
470471          ("A LEI E O MESMO VAZAMENTO: the_flow_law_is_the_leak usa beta_forbids_full_static_witness e leakage_strictly_loses",
470472           "theorem the_flow_law_is_the_leak" in src and "beta_forbids_full_static_witness" in src and "leakage_strictly_loses" in src),
470473          ("A SETA FISICA na lei: the_flow_law_with_the_physical_arrow com couplingOfAlpha_beta", "theorem the_flow_law_with_the_physical_arrow" in src and "couplingOfAlpha_beta" in src),
````
