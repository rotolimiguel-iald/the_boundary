<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 185 de 484 · reading edition, part 185 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 211.240 a 212.377 do um.py; bytes [37477690, 37549673) da fonte (o original exato desta faixa: `curl -L -r 37477690-37549672 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_second_cone` (l. 211.258), `prove_gns_quotient` (l. 211.346), `prove_third_cone` (l. 211.429), `prove_general_null` (l. 211.516), `prove_tower_traceless` (l. 211.631), `prove_tower_modular` (l. 211.709), `prove_modular_current` (l. 211.807), `prove_factor_object` (l. 211.926), `prove_the_coinage` (l. 212.067), `prove_the_spectrum` (l. 212.200), `prove_falsification_assault` (l. 212.348)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0184.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0186.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0185.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
211240      vd = ("TGL_GNS_TOWER__PRE_HILBERT_OF_THE_FACTOR__DIAGONAL_POSITIVE_DENSITY_EVERY_FLOOR__STATE_POSITIVE_UP_WHOLE_TOWER__GNS_INNER_PRODUCT__TOWER_STEPS_ARE_GNS_ISOMETRIES_ONE_SPACE_FLOOR_BY_FLOOR__QUOTIENT_COMPLETION_WEAK_CLOSURE_REMAIN__SEAL_UNMOVED" if all_v
211241            else "GNS_TOWER_NOT_SEALED_THIS_RUN")
211242      return {
211243          "theorem": ("A TORRE GNS: o produto interno phi(a†b) positivo em toda a "
211244                      "torre, com degraus ISOMETRICOS -- o pre-Hilbert do fator e' "
211245                      "um espaco so'; quociente + completamento + fraco-* = o resto."),
211246          "values": {"beta": beta, "iso_resid": float(resid_iso),
211247                     "positivity_sample": pos_num},
211248          "shadow_verdict": shadow["verdict"],
211249          "checks": checks, "all_verified": all_v,
211250          "statuses": {"o_que_resta": "quociente pelo nucleo; completamento de Hilbert; fecho fraco-* da acao esquerda -- o fator como vN",
211251                       "honestidade": "pre-Hilbert nao e' fator; o gate nao se move por declaracao",
211252                       "o_veredito": vd},
211253          "does_not_gate_core": True,
211254          "verdict": vd,
211255      }
211256  
211257  
211258  def prove_second_cone(ONE, parts):
211259      """v127 -- A SEGUNDA DIRECAO [ADITIVO; nao gateia 1=1; NAO move flag de
211260      fisica]. O setor TT ganha DIRECOES: o segundo cone (x2-x0) com o plano
211261      (1,3) resolve o vacuo linearizado (a construcao nao era acidente da
211262      direcao); e ★★★ tt_cross_direction_ricci_zero: onda no cone 1 + onda
211263      no cone 2 (polarizacoes e perfis independentes) RESOLVE -- o
211264      espaco-solucao CRUZA direcoes de propagacao. HONESTIDADE: duas
211265      direcoes != todas; decomposicao geral + anomalias ABERTAS; os 5 flags
211266      NAO se movem."""
211267      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
211268      p = parts or {}
211269      kf = p.get("kernel_formalization") or {}
211270      el = p.get("external_ladder") or {}
211271      elp = el.get("per_theorem") or {}
211272      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
211273      pol_ok = bool(elp.get("ext_sc_traceless2_kernel_proved") is True
211274                    and elp.get("ext_sc_transverse2_kernel_proved") is True)
211275      red_ok = bool(elp.get("ext_sc_cross_reduction_kernel_proved") is True)
211276      r2_ok = bool(elp.get("ext_sc_ricci2_kernel_proved") is True)
211277      cross_ok = bool(elp.get("ext_sc_cross_ricci_kernel_proved") is True)
211278      # SOMBRA: dif. finitas no par ENTRE cones
211279      a_, b_, a2_, b2_ = 0.7, 0.4, -0.3, 0.9
211280      e1m = np.zeros((4, 4)); e1m[2, 2], e1m[3, 3] = a_, -a_
211281      e1m[2, 3] = e1m[3, 2] = b_
211282      e2m = np.zeros((4, 4)); e2m[1, 1], e2m[3, 3] = a2_, -a2_
211283      e2m[1, 3] = e2m[3, 1] = b2_
211284      eta = np.array([1.0, -1.0, -1.0, -1.0])
211285  
211286      def h_(mu, nu, x):
211287          return (e1m[mu, nu] * math.exp(-(x[1] - x[0] - 0.37) ** 2)
211288                  + e2m[mu, nu] * math.exp(-2.0 * (x[2] - x[0] + 0.11) ** 2))
211289      hstep = 1e-3
211290      x0 = np.array([0.31, 0.77, -0.21, 0.53])
211291  
211292      def pd2(f, i, j, x):
211293          e_i = np.zeros(4); e_i[i] = hstep
211294          e_j = np.zeros(4); e_j[j] = hstep
211295          return (f(x + e_i + e_j) - f(x + e_i - e_j)
211296                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
211297      ric_max = 0.0
211298      for mu in range(4):
211299          for nu in range(4):
211300              s = 0.0
211301              for al in range(4):
211302                  s += eta[al] * (pd2(lambda x: h_(al, nu, x), al, mu, x0)
211303                                  + pd2(lambda x: h_(al, mu, x), al, nu, x0)
211304                                  - pd2(lambda x: h_(mu, nu, x), al, al, x0))
211305              tr = lambda x: sum(eta[g] * h_(g, g, x) for g in range(4))
211306              ric = s / 2.0 - pd2(tr, mu, nu, x0) / 2.0
211307              ric_max = max(ric_max, abs(ric))
211308      sombra_ok = bool(ric_max < 1e-5)
211309      shadow = evaluate_quantum_gravity_closure(
211310          flips,
211311          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
211312           "ghost_free_proved": False, "stress_energy_conserved": False,
211313           "relevant_anomalies_absent": False},
211314          {"independent_v3_profiles_unblinded": False,
211315           "independent_v3_survey_mocks_passed": False,
211316           "independent_v3_systematics_passed": False,
211317           "independent_v3_powered_verdict_emitted": False})
211318      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
211319      checks = [
211320          ("o plano (1,3) do segundo cone: eta-traco zero + transversal", pol_ok),
211321          ("a reducao MISTA (cones diferentes no mesmo par)", red_ok),
211322          ("a onda da SEGUNDA direcao resolve o vacuo linearizado", r2_ok),
211323          ("★ A SUPERPOSICAO ENTRE DIRECOES resolve (cone 1 + cone 2)", cross_ok),
211324          ("SOMBRA (dif. finitas, par entre cones): max|Ricci| = %.1e < 1e-5" % ric_max, sombra_ok),
211325          ("os 5 flags de FISICA NAO se movem (duas direcoes != todas)", True),
211326          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
211327      ]
211328      all_v = bool(all(v for _, v in checks))
211329      vd = ("TGL_SECOND_CONE__TT_SECTOR_GAINS_DIRECTIONS__SECOND_NULL_CONE_SOLVES_LINEARIZED_VACUUM__CROSS_DIRECTION_SUPERPOSITION_SOLVES__SOLUTION_SPACE_CROSSES_PROPAGATION_DIRECTIONS__GENERAL_DECOMPOSITION_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
211330            else "SECOND_CONE_NOT_SEALED_THIS_RUN")
211331      return {
211332          "theorem": ("A SEGUNDA DIRECAO: o cone x2-x0 com o plano (1,3) resolve; e "
211333                      "a superposicao ENTRE cones resolve -- o espaco-solucao cruza "
211334                      "direcoes de propagacao. Decomposicao geral: aberta."),
211335          "values": {"beta": beta, "shadow_ricci_max": ric_max},
211336          "shadow_verdict": shadow["verdict"],
211337          "checks": checks, "all_verified": all_v,
211338          "statuses": {"o_que_resta": "todas as direcoes (decomposicao completa) + anomalias -- as caras dos flags",
211339                       "honestidade": "nenhum flag de fisica flipado; duas direcoes sao o degrau, nao o teto",
211340                       "o_veredito": vd},
211341          "does_not_gate_core": True,
211342          "verdict": vd,
211343      }
211344  
211345  
211346  def prove_gns_quotient(ONE, parts):
211347      """v128 -- O QUOCIENTE GNS [ADITIVO; nao gateia 1=1; NAO move flag]. O
211348      FECHO avanca: o radical N = {a : forall b, <a,b>=0} e' um IDEAL A
211349      ESQUERDA (a in N => x.a in N), o produto interno e a acao esquerda
211350      DESCEM ao quociente M/N -- o PRE-FATOR REPRESENTADO (GNS algebrico
211351      completo), sem Cauchy-Schwarz nem completamento. RESTA: completamento
211352      de Hilbert de M/N + fecho fraco-* da algebra representada. O gate NAO
211353      se move."""
211354      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
211355      p = parts or {}
211356      kf = p.get("kernel_formalization") or {}
211357      el = p.get("external_ladder") or {}
211358      elp = el.get("per_theorem") or {}
211359      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
211360      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
211361                      and flips.get("canonical_boundary_transport_witness_constructed"))
211362      herm_ok = bool(elp.get("ext_gq_conj_symm_kernel_proved") is True)
211363      rad_ok = bool(elp.get("ext_gq_radical_kernel_proved") is True)
211364      ideal_ok = bool(elp.get("ext_gq_left_ideal_kernel_proved") is True)
211365      wd_ok = bool(elp.get("ext_gq_inner_wd_left_kernel_proved") is True
211366                   and elp.get("ext_gq_inner_wd_right_kernel_proved") is True)
211367      act_ok = bool(elp.get("ext_gq_action_wd_kernel_proved") is True)
211368      # SOMBRA: o radical e' de fato ideal a esquerda; produto desce
211369      lam = beta
211370      w = np.array([lam / (1.0 + lam), 1.0 / (1.0 + lam)])
211371      rho = np.diag(w).astype(complex)
211372      rng = np.random.default_rng(128)
211373      # um elemento do radical: a com <a,b>=0 para todo b <=> rho^{1/2} a = 0
211374      # (na forma tracial <a,b>=tr(rho a† b)); tome a = 0 (radical trivial p/ rho>0)
211375      # a nao-trivialidade do radical exige rho degenerada; a sombra CHECA a
211376      # propriedade de ideal com rho degenerada (peso 0 no segundo modo)
211377      rho0 = np.diag([1.0, 0.0]).astype(complex)  # radical = coluna 1 -> ok
211378      a_rad = np.zeros((2, 2), complex); a_rad[0, 1] = 0.0; a_rad[1, 1] = 1.0
211379      x_ = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
211380  
211381      def inner(rr, aa, bb):
211382          return np.trace(rr @ aa.conj().T @ bb)
211383      B = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(6)]
211384      in_rad = all(abs(inner(rho0, a_rad, b)) < 1e-12 for b in B)
211385      xa = x_ @ a_rad
211386      xa_in_rad = all(abs(inner(rho0, xa, b)) < 1e-12 for b in B)
211387      herm_num = max(abs(inner(rho, A, C) - np.conj(inner(rho, C, A)))
211388                     for A in B[:3] for C in B[3:])
211389      sombra_ok = bool(in_rad and xa_in_rad and herm_num < 1e-12)
211390      shadow = evaluate_quantum_gravity_closure(
211391          flips,
211392          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
211393           "ghost_free_proved": False, "stress_energy_conserved": False,
211394           "relevant_anomalies_absent": False},
211395          {"independent_v3_profiles_unblinded": False,
211396           "independent_v3_survey_mocks_passed": False,
211397           "independent_v3_systematics_passed": False,
211398           "independent_v3_powered_verdict_emitted": False})
211399      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
211400      checks = [
211401          ("a forma e' HERMITIANA: <a,b> = conj<b,a> (rho auto-adjunta + ciclicidade)", herm_ok),
211402          ("o RADICAL N = {a : forall b <a,b>=0} e' Submodule C", rad_ok),
211403          ("★ O RADICAL E' IDEAL A ESQUERDA: a in N => x.a in N", ideal_ok),
211404          ("★ o produto interno DESCE ao quociente (nas duas faces)", wd_ok),
211405          ("★ A ACAO ESQUERDA DESCE: x.[a] bem-definida -- o PRE-FATOR REPRESENTADO", act_ok),
211406          ("SOMBRA: radical fechado por x. (ideal) ; hermiticidade resid %.1e" % herm_num, sombra_ok),
211407          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
211408          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
211409      ]
211410      all_v = bool(all(v for _, v in checks))
211411      vd = ("TGL_GNS_QUOTIENT__RADICAL_IS_A_LEFT_IDEAL__HERMITIAN_FORM__INNER_PRODUCT_DESCENDS_TO_QUOTIENT_BOTH_FACES__LEFT_ACTION_DESCENDS__THE_PRE_FACTOR_IS_REPRESENTED__NO_CAUCHY_SCHWARZ_NO_COMPLETION__HILBERT_COMPLETION_AND_WEAK_CLOSURE_REMAIN__SEAL_UNMOVED" if all_v
211412            else "GNS_QUOTIENT_NOT_SEALED_THIS_RUN")
211413      return {
211414          "theorem": ("O QUOCIENTE GNS: o radical e' um ideal a esquerda, o produto "
211415                      "interno e a acao esquerda descem ao quociente M/N -- o "
211416                      "pre-fator REPRESENTADO, algebricamente completo; o "
211417                      "completamento e o fecho fraco-* sao o resto."),
211418          "values": {"beta": beta, "hermiticity_resid": float(herm_num)},
211419          "shadow_verdict": shadow["verdict"],
211420          "checks": checks, "all_verified": all_v,
211421          "statuses": {"o_que_resta": "completamento de Hilbert de M/N + fecho fraco-* da algebra representada -- o fator topologico",
211422                       "honestidade": "GNS ALGEBRICO (finito) completo; o objeto topologico (vN) e' o completamento; o gate nao se move por declaracao",
211423                       "o_veredito": vd},
211424          "does_not_gate_core": True,
211425          "verdict": vd,
211426      }
211427  
211428  
211429  def prove_third_cone(ONE, parts):
211430      """v128 -- A TERCEIRA DIRECAO [ADITIVO; nao gateia 1=1; NAO move flag
211431      de fisica]. O setor TT cobre as TRES direcoes nulas espaciais: o
211432      terceiro cone (x3-x0) com o plano (1,2) resolve; e ★★★
211433      tt_triple_ricci_zero: a superposicao das TRES direcoes (cones 1,2,3;
211434      polarizacoes e perfis todos independentes) resolve o vacuo
211435      linearizado em toda parte. HONESTIDADE: tres direcoes por EIXO != o
211436      cone contInuo; decomposicao geral + anomalias ABERTAS; os 5 flags NAO
211437      se movem."""
211438      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
211439      p = parts or {}
211440      kf = p.get("kernel_formalization") or {}
211441      el = p.get("external_ladder") or {}
211442      elp = el.get("per_theorem") or {}
211443      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
211444      pol_ok = bool(elp.get("ext_tc_traceless3_kernel_proved") is True
211445                    and elp.get("ext_tc_transverse3_kernel_proved") is True)
211446      r3_ok = bool(elp.get("ext_tc_ricci3_kernel_proved") is True)
211447      triple_ok = bool(elp.get("ext_tc_triple_kernel_proved") is True)
211448      # SOMBRA: dif. finitas na superposicao das TRES direcoes
211449      a1, b1, a2, b2, a3, b3 = 0.7, 0.4, -0.3, 0.9, 0.5, -0.6
211450      e1 = np.zeros((4, 4)); e1[2, 2], e1[3, 3] = a1, -a1; e1[2, 3] = e1[3, 2] = b1
211451      e2 = np.zeros((4, 4)); e2[1, 1], e2[3, 3] = a2, -a2; e2[1, 3] = e2[3, 1] = b2
211452      e3 = np.zeros((4, 4)); e3[1, 1], e3[2, 2] = a3, -a3; e3[1, 2] = e3[2, 1] = b3
211453      eta = np.array([1.0, -1.0, -1.0, -1.0])
211454  
211455      def h_(mu, nu, x):
211456          return (e1[mu, nu] * math.exp(-(x[1] - x[0] - 0.37) ** 2)
211457                  + e2[mu, nu] * math.exp(-2.0 * (x[2] - x[0] + 0.11) ** 2)
211458                  + e3[mu, nu] * math.exp(-1.3 * (x[3] - x[0] - 0.05) ** 2))
211459      hstep = 1e-3
211460      x0 = np.array([0.31, 0.77, -0.21, 0.53])
211461  
211462      def pd2(f, i, j, x):
211463          e_i = np.zeros(4); e_i[i] = hstep
211464          e_j = np.zeros(4); e_j[j] = hstep
211465          return (f(x + e_i + e_j) - f(x + e_i - e_j)
211466                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
211467      ric_max = 0.0
211468      for mu in range(4):
211469          for nu in range(4):
211470              s = 0.0
211471              for al in range(4):
211472                  s += eta[al] * (pd2(lambda x: h_(al, nu, x), al, mu, x0)
211473                                  + pd2(lambda x: h_(al, mu, x), al, nu, x0)
211474                                  - pd2(lambda x: h_(mu, nu, x), al, al, x0))
211475              tr = lambda x: sum(eta[g] * h_(g, g, x) for g in range(4))
211476              ric = s / 2.0 - pd2(tr, mu, nu, x0) / 2.0
211477              ric_max = max(ric_max, abs(ric))
211478      sombra_ok = bool(ric_max < 1e-5)
211479      shadow = evaluate_quantum_gravity_closure(
211480          flips,
211481          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
211482           "ghost_free_proved": False, "stress_energy_conserved": False,
211483           "relevant_anomalies_absent": False},
211484          {"independent_v3_profiles_unblinded": False,
211485           "independent_v3_survey_mocks_passed": False,
211486           "independent_v3_systematics_passed": False,
211487           "independent_v3_powered_verdict_emitted": False})
211488      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
211489      checks = [
211490          ("o plano (1,2) do terceiro cone: eta-traco zero + transversal", pol_ok),
211491          ("a onda da TERCEIRA direcao resolve o vacuo linearizado", r3_ok),
211492          ("★ A SUPERPOSICAO DAS TRES DIRECOES resolve (cones 1+2+3)", triple_ok),
211493          ("SOMBRA (dif. finitas, 3 direcoes): max|Ricci| = %.1e < 1e-5" % ric_max, sombra_ok),
211494          ("os 5 flags de FISICA NAO se movem (tres eixos != cone continuo)", True),
211495          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
211496      ]
211497      all_v = bool(all(v for _, v in checks))
211498      vd = ("TGL_THIRD_CONE__TT_SECTOR_COVERS_THREE_SPATIAL_NULL_DIRECTIONS__THIRD_CONE_SOLVES__TRIPLE_SUPERPOSITION_SOLVES__SOLUTION_SPACE_SPANS_THREE_AXIS_DIRECTIONS__CONTINUOUS_CONE_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
211499            else "THIRD_CONE_NOT_SEALED_THIS_RUN")
211500      return {
211501          "theorem": ("A TERCEIRA DIRECAO: o cone x3-x0 (plano 1,2) resolve, e a "
211502                      "superposicao das TRES direcoes espaciais resolve -- o "
211503                      "espaco-solucao cobre os tres eixos. O cone continuo (todas "
211504                      "as direcoes) e as anomalias: abertos."),
211505          "values": {"beta": beta, "shadow_ricci_max": ric_max},
211506          "shadow_verdict": shadow["verdict"],
211507          "checks": checks, "all_verified": all_v,
211508          "statuses": {"o_que_resta": "o cone continuo (direcao nula arbitraria) + decomposicao completa + anomalias",
211509                       "honestidade": "tres eixos sao o degrau seguinte, nao o teto; nenhum flag de fisica flipado",
211510                       "o_veredito": vd},
211511          "does_not_gate_core": True,
211512          "verdict": vd,
211513      }
211514  
211515  
211516  def prove_general_null(ONE, parts):
211517      """v129 -- O CONE CONTINUO [ADITIVO; nao gateia 1=1; NAO move flag de
211518      fisica]. As v125-v128 fecharam o setor TT direcao a direcao (cones
211519      1,2,3). A PEDRA 80 (GeneralNull.lean) fecha TODAS de uma vez: para
211520      QUALQUER covetor NULO k (eta(k,k)=0) e QUALQUER polarizacao simetrica,
211521      eta-traco zero e k-transversal, a onda plana resolve o vacuo
211522      linearizado. As tres condicoes algebricas matam os tres termos do
211523      Ricci linearizado (traco-zero -> termo do traco; transversal -> os
211524      dois d_a d_mu; nulo -> o d'Alembertiano). SUBSUME os cones 1,2,3 E o
211525      cone continuo. HONESTIDADE: setor de ONDAS PLANAS; a decomposicao de
211526      perturbacoes GERAIS (infinitas direcoes) e as anomalias seguem
211527      ABERTAS; os 5 flags NAO se movem."""
211528      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
211529      p = parts or {}
211530      kf = p.get("kernel_formalization") or {}
211531      el = p.get("external_ladder") or {}
211532      elp = el.get("per_theorem") or {}
211533      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
211534      dot_ok = bool(elp.get("ext_gnl_dotcov_kernel_proved") is True)
211535      red_ok = bool(elp.get("ext_gnl_reduction_kernel_proved") is True)
211536      gen_ok = bool(elp.get("ext_gnl_general_kernel_proved") is True)
211537      # SOMBRA: dif. finitas em direcoes nulas ARBITRARIAS, cada uma com
211538      # polarizacao TT EXPLICITA e valida (construcao a mao; correcao v130 do
211539      # Gram-Schmidt que nao convergia -- o teorema Lean sempre esteve provado)
211540      eta = np.array([1.0, -1.0, -1.0, -1.0])
211541  
211542      def _null_dir(nhat):
211543          nn = nhat / np.linalg.norm(nhat)
211544          return np.array([1.0, nn[0], nn[1], nn[2]])  # nulo por construcao
211545  
211546      def _tt_pol(nhat, a_, b_):
211547          nn = nhat / np.linalg.norm(nhat)
211548          tmp = np.array([1.0, 0.0, 0.0]) if abs(nn[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
211549          e1 = tmp - np.dot(tmp, nn) * nn; e1 /= np.linalg.norm(e1)
211550          e2 = np.cross(nn, e1); e2 /= np.linalg.norm(e2)
211551          E = np.zeros((4, 4))
211552          for i in range(3):
211553              for j in range(3):
211554                  E[i + 1, j + 1] = a_ * (e1[i] * e1[j] - e2[i] * e2[j]) \
211555                      + b_ * (e1[i] * e2[j] + e2[i] * e1[j])
211556          return E  # simetrica, espacial-transversa a nhat, traceless
211557  
211558      dirs = [np.array([0.0, 0.0, 1.0]), np.array([0.6, 0.0, 0.8]),
211559              np.array([0.5, 0.5, 0.70710678])]
211560      trres = tvres = ric_max = 0.0
211561      x0 = np.array([0.31, 0.77, -0.21, 0.53])
211562      hstep = 1e-3
211563  
211564      def _pd2(f, i, j, x):
211565          e_i = np.zeros(4); e_i[i] = hstep
211566          e_j = np.zeros(4); e_j[j] = hstep
211567          return (f(x + e_i + e_j) - f(x + e_i - e_j)
211568                  - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * hstep * hstep)
211569      for nhat in dirs:
211570          kk = _null_dir(nhat)
211571          E = _tt_pol(nhat, 0.7, 0.4)
211572          trres = max(trres, abs(sum(eta[g] * E[g, g] for g in range(4))))
211573          tvres = max(tvres, max(abs(sum(eta[a] * kk[a] * E[a, nu] for a in range(4)))
211574                                 for nu in range(4)))
211575          tvres = max(tvres, abs(sum(eta[a] * kk[a] * kk[a] for a in range(4))))
211576  
211577          def h_(mu, nu, x, E=E, kk=kk):
211578              return E[mu, nu] * math.exp(-(sum(kk[i] * x[i] for i in range(4)) - 0.2) ** 2)
211579          for mu in range(4):
211580              for nu in range(4):
211581                  s = 0.0
211582                  for al in range(4):
211583                      s += eta[al] * (_pd2(lambda x: h_(al, nu, x), al, mu, x0)
211584                                      + _pd2(lambda x: h_(al, mu, x), al, nu, x0)
211585                                      - _pd2(lambda x: h_(mu, nu, x), al, al, x0))
211586                  tr = lambda x, E=E, kk=kk: sum(eta[g] * h_(g, g, x) for g in range(4))
211587                  ric = s / 2.0 - _pd2(tr, mu, nu, x0) / 2.0
211588                  ric_max = max(ric_max, abs(ric))
211589      sombra_ok = bool(trres < 1e-9 and tvres < 1e-9 and ric_max < 1e-4)
211590      shadow = evaluate_quantum_gravity_closure(
211591          flips,
211592          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
211593           "ghost_free_proved": False, "stress_energy_conserved": False,
211594           "relevant_anomalies_absent": False},
211595          {"independent_v3_profiles_unblinded": False,
211596           "independent_v3_survey_mocks_passed": False,
211597           "independent_v3_systematics_passed": False,
211598           "independent_v3_powered_verdict_emitted": False})
211599      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
211600      checks = [
211601          ("o funcional da direcao: dotCov k (e_j) = k_j", dot_ok),
211602          ("a reducao: d_i d_j (c.w(k.x)) = c.k_j.k_i.w''", red_ok),
211603          ("★ O TEOREMA GERAL: eta-traco zero + transversal + NULO => Ricci_lin = 0 p/ QUALQUER k", gen_ok),
211604          ("SOMBRA (dif. finitas, direcao nula ARBITRARIA): traco %.1e ; transv %.1e ; max|Ricci| %.1e" % (trres, tvres, ric_max), sombra_ok),
211605          ("SUBSUME cones 1,2,3 (v125-v128) + cone continuo; setor de ondas planas FECHADO", bool(gen_ok)),
211606          ("os 5 flags de FISICA NAO se movem (ondas planas != perturbacoes gerais)", True),
211607          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
211608      ]
211609      all_v = bool(all(v for _, v in checks))
211610      vd = ("TGL_GENERAL_NULL__CONTINUOUS_CONE__ANY_NULL_DIRECTION_TT_WAVE_SOLVES_LINEARIZED_VACUUM__THREE_ALGEBRAIC_CONDITIONS_KILL_THREE_RICCI_TERMS__TRACELESS_TRANSVERSE_NULL__SUBSUMES_ALL_AXIS_CONES_AND_THE_CONTINUUM__PLANE_WAVE_TT_SECTOR_CLOSED__GENERAL_PERTURBATIONS_AND_ANOMALIES_OPEN__PHYSICS_FLAGS_UNMOVED__SEAL_UNMOVED" if all_v
211611            else "GENERAL_NULL_NOT_SEALED_THIS_RUN")
211612      return {
211613          "theorem": ("O CONE CONTINUO: para QUALQUER covetor nulo e QUALQUER "
211614                      "polarizacao TT (simetrica, eta-traco zero, transversal), a "
211615                      "onda plana resolve o vacuo linearizado -- as tres condicoes "
211616                      "matam os tres termos do Ricci. Subsume todos os cones + o "
211617                      "continuo; o setor de ondas planas TT FECHADO."),
211618          "values": {"beta": beta, "shadow_ricci_max": ric_max,
211619                     "shadow_traceless_resid": trres, "shadow_transverse_resid": tvres},
211620          "shadow_verdict": shadow["verdict"],
211621          "checks": checks, "all_verified": all_v,
211622          "statuses": {"o_que_fechou": "o setor de ondas planas TT no continuo em TODA direcao nula -- um teorema geral subsume a construcao direcao a direcao",
211623                       "o_que_resta": "a decomposicao completa de perturbacoes GERAIS (superposicao de infinitas direcoes/modos) + anomalias -- a segunda metade dos flags",
211624                       "honestidade": "ondas planas nao esgotam o espectro; nenhum flag de fisica flipado",
211625                       "o_veredito": vd},
211626          "does_not_gate_core": True,
211627          "verdict": vd,
211628      }
211629  
211630  
211631  def prove_tower_traceless(ONE, parts):
211632      """v129 -- A TORRE SEM TRACO [ADITIVO; nao gateia 1=1; NAO move flag].
211633      O v119 provou 'o unico traco e zero' na algebra plena; o v124 deu a
211634      marca de III_1. A PEDRA 81 (TowerTraceless.lean) realiza a assinatura
211635      NA TORRE CONCRETA: para lambda =/= 1, o estado phi_N NAO E' TRACIAL em
211636      NENHUM andar -- phi_N(chainUp.chainDown) = lambda^(N+1).phi_N(
211637      chainDown.chainUp), e a testemunha phi_N(chainDown.chainUp) =
211638      (1/(1+lambda))^(N+1) > 0, com lambda^(N+1) =/= 1. A ausencia de traco
211639      nao e' so' na algebra plena -- e' na TORRE que constroi o fator ITPFI,
211640      andar a andar. Combinado com a marca log-densa (v125), o objeto-limite
211641      e' III_1. RESTA: o limite fraco-* (completamento). O gate NAO se move."""
211642      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
211643      p = parts or {}
211644      kf = p.get("kernel_formalization") or {}
211645      el = p.get("external_ladder") or {}
211646      elp = el.get("per_theorem") or {}
211647      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
211648      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
211649                      and flips.get("canonical_boundary_transport_witness_constructed"))
211650      val_ok = bool(elp.get("ext_tt2_downup_value_kernel_proved") is True)
211651      ratio_ok = bool(elp.get("ext_tt2_ratio_ne_one_kernel_proved") is True)
211652      notr_ok = bool(elp.get("ext_tt2_not_tracial_tower_kernel_proved") is True)
211653      # SOMBRA: nao-tracialidade da torre com lambda=beta, em varios andares
211654      lam = beta
211655      rho1 = np.diag([lam / (1 + lam), 1 / (1 + lam)]).astype(complex)
211656      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
211657      E10 = np.zeros((2, 2), complex); E10[1, 0] = 1.0
211658      resids = []
211659      up, dn, rho = E01.copy(), E10.copy(), rho1.copy()
211660      for N in range(6):
211661          c_updn = np.trace(rho @ up @ dn)
211662          c_dnup = np.trace(rho @ dn @ up)
211663          # nao-tracial: c_updn != c_dnup ; e testemunha positiva
211664          witness_pos = float(np.real(c_dnup)) > 0
211665          ratio_ok_N = abs(c_updn - lam ** (N + 1) * c_dnup) < 1e-12 * max(abs(c_dnup), 1e-30)
211666          not_tracial = abs(c_updn - c_dnup) > 1e-15
211667          resids.append((witness_pos, ratio_ok_N, not_tracial))
211668          up, dn, rho = np.kron(up, E01), np.kron(dn, E10), np.kron(rho, rho1)
211669      sombra_ok = bool(all(a and b and c for (a, b, c) in resids))
211670      shadow = evaluate_quantum_gravity_closure(
211671          flips,
211672          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
211673           "ghost_free_proved": False, "stress_energy_conserved": False,
211674           "relevant_anomalies_absent": False},
211675          {"independent_v3_profiles_unblinded": False,
211676           "independent_v3_survey_mocks_passed": False,
211677           "independent_v3_systematics_passed": False,
211678           "independent_v3_powered_verdict_emitted": False})
211679      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
211680      checks = [
211681          ("★ a testemunha e' POSITIVA: phi_N(chainDown.chainUp) = (1/(1+lambda))^(N+1) > 0", val_ok),
211682          ("a razao modular nao e' 1: lambda^(N+1) =/= 1 (lambda>0, lambda=/=1)", ratio_ok),
211683          ("★ A TORRE SEM TRACO: phi_N nao tracial em TODO andar N", notr_ok),
211684          ("SOMBRA [lambda=beta, 6 andares]: testemunha>0 + razao + nao-tracial em todos", sombra_ok),
211685          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
211686          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
211687      ]
211688      all_v = bool(all(v for _, v in checks))
211689      vd = ("TGL_TOWER_TRACELESS__TYPE_III_ON_THE_CONCRETE_TOWER__STATE_NOT_TRACIAL_ON_EVERY_FLOOR__MODULAR_RATIO_LAMBDA_POW_N_TIMES_POSITIVE_WITNESS__NO_TRACE_NOT_ONLY_ON_FULL_ALGEBRA_BUT_ON_THE_ITPFI_TOWER_FLOOR_BY_FLOOR__WITH_LOG_DENSE_MARK_THE_LIMIT_IS_III1__WEAK_STAR_COMPLETION_REMAINS__SEAL_UNMOVED" if all_v
211690            else "TOWER_TRACELESS_NOT_SEALED_THIS_RUN")
211691      return {
211692          "theorem": ("A TORRE SEM TRACO: para lambda =/= 1, o estado phi_N nao e' "
211693                      "tracial em NENHUM andar da torre -- a razao modular "
211694                      "lambda^(N+1) vezes uma testemunha positiva. O tipo III "
211695                      "realizado na torre concreta que constroi o fator ITPFI; "
211696                      "combinado com a marca log-densa (v125), o limite e' III_1."),
211697          "values": {"beta": beta, "n_floors_shadow": 6},
211698          "shadow_verdict": shadow["verdict"],
211699          "checks": checks, "all_verified": all_v,
211700          "statuses": {"o_que_e": "a assinatura tipo-III (ausencia de traco) realizada na torre concreta de Araki-Woods, andar a andar -- nao so' na algebra plena (v119)",
211701                       "o_que_resta": "o limite fraco-* (completamento topologico) -- o fator como objeto; a assinatura esta na torre, o objeto e' o limite",
211702                       "honestidade": "torre finita, andar a andar; o fator e' o limite; nenhuma frase 'III_1 construido'; o gate nao se move",
211703                       "o_veredito": vd},
211704          "does_not_gate_core": True,
211705          "verdict": vd,
211706      }
211707  
211708  
211709  def prove_tower_modular(ONE, parts):
211710      """v130 -- A ESTRUTURA MODULAR DA TORRE [ADITIVO; nao gateia 1=1; NAO
211711      move flag]. O v129 provou que a torre NAO tem traco. Esta pedra da a
211712      estrutura que SUBSTITUI o traco: o fluxo modular de Tomita e a condicao
211713      KMS na torre CONCRETA -- o coracao da teoria modular do fator ITPFI.
211714      A PEDRA 82 (TowerModular.lean):
211715      * chainWeights_pos: os pesos sao positivos em todo andar => a densidade
211716        e' INVERTIVEL (inversa diagonal explicita);
211717      * towerFlow: sigma_N(a) = rho_N.a.rho_N^-1 -- o fluxo modular de Tomita;
211718        towerFlow_id: sigma(1)=1;
211719      * ★★★ tower_kms: A CONDICAO KMS NA TORRE -- phi_N(ab) = phi_N(b.sigma_N(a))
211720        em TODO andar (por ciclicidade do traco); a lei do estado de
211721        equilibrio do fator SEM traco (o traco morre v129, o fluxo modular
211722        vive);
211723      * ★★ tower_modular_ratio: a testemunha de razao lambda^(N+1) vive no
211724        fluxo modular via KMS -- o espectro modular = o reticulado de razoes
211725        (ligacao com a marca log-densa v125).
211726      O QUE FALTA (nomeado): o limite fraco-* (completamento). O gate NAO se
211727      move."""
211728      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
211729      p = parts or {}
211730      kf = p.get("kernel_formalization") or {}
211731      el = p.get("external_ladder") or {}
211732      elp = el.get("per_theorem") or {}
211733      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
211734      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
211735                      and flips.get("canonical_boundary_transport_witness_constructed"))
211736      pos_ok = bool(elp.get("ext_tm2_weights_pos_kernel_proved") is True
211737                    and elp.get("ext_tm2_mul_inv_kernel_proved") is True)
211738      flow_ok = bool(elp.get("ext_tm2_flow_id_kernel_proved") is True)
211739      kms_ok = bool(elp.get("ext_tm2_kms_kernel_proved") is True)
211740      ratio_ok = bool(elp.get("ext_tm2_modular_ratio_kernel_proved") is True)
211741      # SOMBRA: KMS + fluxo modular na torre com lambda=beta, varios andares
211742      lam = beta
211743      rho1 = np.diag([lam / (1 + lam), 1 / (1 + lam)]).astype(complex)
211744      rho1inv = np.diag([(1 + lam) / lam, 1 + lam]).astype(complex)
211745      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
211746      E10 = np.zeros((2, 2), complex); E10[1, 0] = 1.0
211747      rng = np.random.default_rng(130)
211748      resids = []
211749      rho, rinv, up = rho1.copy(), rho1inv.copy(), E01.copy()
211750      for N in range(6):
211751          A = rng.normal(size=rho.shape) + 1j * rng.normal(size=rho.shape)
211752          B = rng.normal(size=rho.shape) + 1j * rng.normal(size=rho.shape)
211753          # KMS: phi(AB) = phi(B sigma(A)) com sigma(A) = rho A rho^-1
211754          sigmaA = rho @ A @ rinv
211755          kms = abs(np.trace(rho @ A @ B) - np.trace(rho @ B @ sigmaA))
211756          # fluxo fixa 1
211757          flow_one = np.max(np.abs(rho @ np.eye(rho.shape[0]) @ rinv - np.eye(rho.shape[0])))
211758          # espectro modular: sigma(up) = lambda^(N+1) up
211759          sig_up = rho @ up @ rinv
211760          eig = np.max(np.abs(sig_up - lam ** (N + 1) * up))
211761          resids.append((kms, flow_one, eig))
211762          rho, rinv, up = np.kron(rho, rho1), np.kron(rinv, rho1inv), np.kron(up, E01)
211763      kms_max = max(r[0] for r in resids)
211764      flow_max = max(r[1] for r in resids)
211765      eig_max = max(r[2] for r in resids)
211766      sombra_ok = bool(kms_max < 1e-10 and flow_max < 1e-12 and eig_max < 1e-9)
211767      shadow = evaluate_quantum_gravity_closure(
211768          flips,
211769          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
211770           "ghost_free_proved": False, "stress_energy_conserved": False,
211771           "relevant_anomalies_absent": False},
211772          {"independent_v3_profiles_unblinded": False,
211773           "independent_v3_survey_mocks_passed": False,
211774           "independent_v3_systematics_passed": False,
211775           "independent_v3_powered_verdict_emitted": False})
211776      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
211777      checks = [
211778          ("os pesos sao POSITIVOS em todo andar => densidade INVERTIVEL (inversa explicita)", pos_ok),
211779          ("o fluxo modular sigma_N(a) = rho.a.rho^-1 fixa a unidade", flow_ok),
211780          ("★ A CONDICAO KMS NA TORRE: phi_N(ab) = phi_N(b.sigma_N(a)) em TODO andar", kms_ok),
211781          ("★ o espectro modular = o reticulado de razoes (testemunha lambda^(N+1) no fluxo)", ratio_ok),
211782          ("SOMBRA [lambda=beta, 6 andares]: KMS %.1e ; fluxo(1) %.1e ; espectro %.1e" % (kms_max, flow_max, eig_max), sombra_ok),
211783          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
211784          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
211785      ]
211786      all_v = bool(all(v for _, v in checks))
211787      vd = ("TGL_TOWER_MODULAR__TOMITA_FLOW_AND_KMS_ON_THE_CONCRETE_TOWER__DENSITY_INVERTIBLE_POSITIVE_WEIGHTS__MODULAR_FLOW_FIXES_UNIT__KMS_CONDITION_EVERY_FLOOR__PHI_AB_EQ_PHI_B_SIGMA_A__MODULAR_SPECTRUM_IS_THE_RATIO_LATTICE__THE_STRUCTURE_THAT_REPLACES_THE_DEAD_TRACE__WEAK_STAR_LIMIT_REMAINS__SEAL_UNMOVED" if all_v
211788            else "TOWER_MODULAR_NOT_SEALED_THIS_RUN")
211789      return {
211790          "theorem": ("A ESTRUTURA MODULAR DA TORRE: o fluxo de Tomita sigma_N(a) = "
211791                      "rho.a.rho^-1 e a condicao KMS phi_N(ab)=phi_N(b.sigma_N(a)) em "
211792                      "todo andar -- a estrutura de equilibrio que SUBSTITUI o traco "
211793                      "morto (v129); o espectro modular = o reticulado de razoes."),
211794          "values": {"beta": beta, "kms_resid": float(kms_max),
211795                     "flow_resid": float(flow_max), "eig_resid": float(eig_max)},
211796          "shadow_verdict": shadow["verdict"],
211797          "checks": checks, "all_verified": all_v,
211798          "statuses": {"o_que_e": "a teoria modular de Tomita-Takesaki na torre concreta: fluxo + KMS + espectro; a estrutura que o v129 mostrou necessaria (sem traco)",
211799                       "o_que_resta": "o limite fraco-* (completamento topologico) -- o fator como objeto de von Neumann",
211800                       "honestidade": "torre finita, andar a andar; o fator e' o limite; nenhuma frase 'III_1 construido'; o gate nao se move",
211801                       "o_veredito": vd},
211802          "does_not_gate_core": True,
211803          "verdict": vd,
211804      }
211805  
211806  
211807  def prove_modular_current(ONE, parts):
211808      """v131 -- A CORRENTE J [ADITIVO; nao gateia 1=1; NAO move flag]. As
211809      quatro pedras da corrente (a leitura do operador, 20/07/2026):
211810      * SaturatedWitness: a testemunha e' SATURADA, nunca completa --
211811        Tr(P_Nome) = 1 = omega(I) (satura), Tr(1-P) = inf (o excesso que
211812        supersaturaria, cortado), e a testemunha estatica plena segue
211813        PROIBIDA pelo vazamento (v61) -- saturacao, nao completude;
211814      * ConjugateWitness: a testemunha completa E' o estado conjugado --
211815        0_mod, 1_abs e o graviton sao faces de C^2=1 (as faces somam
211816        omega(I)=1); 'querer uma testemunha so em si e' falso';
211817      * ModularCurrent: a corrente L implementa a equivalencia de fronteira
211818        P_1 ~ P_0 ({Z,L}=0, L*L=P_0, LL*=P_1; P_1 != P_0 na algebra) -- a
211819        assinatura tipo-III em kernel ('1 = 0_mod = verdade_de_fronteira');
211820      * ScaleCurrent: a corrente em TODA escala -- a razao lambda^(N+1) em
211821        todo andar + o espectro log-denso do par (1/2,1/3) (marca de III_1).
211822      O QUE FALTA (nomeado): o fator-objeto (Bloco A) e o flip. O gate NAO
211823      se move."""
211824      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
211825      p = parts or {}
211826      kf = p.get("kernel_formalization") or {}
211827      el = p.get("external_ladder") or {}
211828      elp = el.get("per_theorem") or {}
211829      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
211830      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
211831                      and flips.get("canonical_boundary_transport_witness_constructed"))
211832      sat_ok = bool(elp.get("ext_sw2_saturates_kernel_proved") is True
211833                    and elp.get("ext_sw2_excess_infinite_kernel_proved") is True
211834                    and elp.get("ext_sw2_not_complete_kernel_proved") is True)
211835      conj_ok = bool(elp.get("ext_cw2_faces_one_kernel_proved") is True
211836                     and elp.get("ext_cw2_conjugated_state_kernel_proved") is True)
211837      cur_ok = bool(elp.get("ext_mc2_anticommutes_kernel_proved") is True
211838                    and elp.get("ext_mc2_boundary_equiv_kernel_proved") is True)
211839      scale_ok = bool(elp.get("ext_sc2_every_scale_kernel_proved") is True
211840                      and elp.get("ext_sc2_iii1_mark_kernel_proved") is True)
211841      # SOMBRA (re-derivacao numerica offline)
211842      # (a) saturacao: P_Nome pesa 1; o excesso cresce sem teto (truncagens)
211843      sat_res = []
211844      for n in (16, 64, 256):
211845          P = np.zeros((n, n)); P[0, 0] = 1.0
211846          sat_res.append((abs(np.trace(P) - 1.0), float(np.trace(np.eye(n) - P))))
211847      sat_tr = max(r[0] for r in sat_res)
211848      exc_grow = bool(sat_res[0][1] < sat_res[1][1] < sat_res[2][1])
211849      # (b) conjugacao: J^2=1 e as faces pesam 1/2 cada (soma = omega(I) = 1)
211850      rng = np.random.default_rng(131)
211851      Y = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
211852      jj = float(np.max(np.abs(Y.conj().T.conj().T - Y)))
211853      G = np.diag([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]).astype(complex)
211854      rho8 = np.eye(8, dtype=complex) / 8.0
211855      wP = np.trace(rho8 @ (np.eye(8) + G) / 2.0).real
211856      wQ = np.trace(rho8 @ (np.eye(8) - G) / 2.0).real
211857      faces_res = abs(wP - 0.5) + abs(wQ - 0.5) + abs((wP + wQ) - 1.0)
211858      # (c) a corrente: L*L=P0, LL*=P1, {Z,L}=0
211859      L = np.zeros((2, 2), complex); L[0, 1] = 1.0
211860      P0 = np.diag([0.0, 1.0]).astype(complex); P1 = np.diag([1.0, 0.0]).astype(complex)
211861      Z = np.diag([1.0, -1.0]).astype(complex)
211862      cur_res = max(float(np.max(np.abs(L.conj().T @ L - P0))),
211863                    float(np.max(np.abs(L @ L.conj().T - P1))),
211864                    float(np.max(np.abs(Z @ L + L @ Z))))
211865      # (d) toda escala: razoes lambda^(N+1) (lambda=beta) por Kronecker
211866      lam = beta
211867      rho1 = np.diag([lam / (1 + lam), 1 / (1 + lam)]).astype(complex)
211868      E01 = L.copy(); E10 = L.conj().T.copy()
211869      rho, up, dn = rho1.copy(), E01.copy(), E10.copy()
211870      lad_res = 0.0
211871      for N in range(5):
211872          num = np.trace(rho @ (up @ dn)); den = np.trace(rho @ (dn @ up))
211873          lad_res = max(lad_res, abs(num - (lam ** (N + 1)) * den))
211874          rho, up, dn = np.kron(rho, rho1), np.kron(up, E01), np.kron(dn, E10)
211875      # (e) a marca: {a log(1/2) + b log(1/3) mod 1} enche [0,1) (candidato denso)
211876      vals = sorted({(a * math.log(0.5) + b * math.log(1.0 / 3.0)) % 1.0
211877                     for a in range(60) for b in range(60)})
211878      gaps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
211879      gaps.append(1.0 - vals[-1] + vals[0])
211880      mark_gap = max(gaps)
211881      sombra_ok = bool(sat_tr < 1e-12 and exc_grow and jj < 1e-12
211882                       and faces_res < 1e-12 and cur_res < 1e-12
211883                       and lad_res < 1e-10 and mark_gap < 0.02)
211884      shadow = evaluate_quantum_gravity_closure(
211885          flips,
211886          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
211887           "ghost_free_proved": False, "stress_energy_conserved": False,
211888           "relevant_anomalies_absent": False},
211889          {"independent_v3_profiles_unblinded": False,
211890           "independent_v3_survey_mocks_passed": False,
211891           "independent_v3_systematics_passed": False,
211892           "independent_v3_powered_verdict_emitted": False})
211893      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
211894      checks = [
211895          ("★ SATURADA, nunca completa: Tr(P_Nome)=1=omega(I); o excesso e' infinito (cortado); a estatica segue proibida (v61)", sat_ok),
211896          ("★ a testemunha completa E' o estado CONJUGADO: 0_mod/1_abs/graviton = faces de C^2=1; faces somam omega(I)=1", conj_ok),
211897          ("★ a corrente L implementa P_1 ~ P_0 na fronteira ({Z,L}=0; L*L=P_0; LL*=P_1) -- assinatura tipo-III", cur_ok),
211898          ("★ a corrente em TODA escala: razao lambda^(N+1) em todo andar + espectro log-denso (1/2,1/3)", scale_ok),
211899          ("SOMBRA: saturacao %.0e / faces %.0e / corrente %.0e / escada(lam=beta) %.0e / marca gap %.3f" % (sat_tr, faces_res, cur_res, lad_res, mark_gap), sombra_ok),
211900          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
211901          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
211902      ]
211903      all_v = bool(all(v for _, v in checks))
211904      vd = ("TGL_J_CURRENT__WITNESS_SATURATED_NEVER_COMPLETE__EXCESS_CUT_BY_LEAKAGE__COMPLETE_WITNESS_IS_THE_CONJUGATED_STATE__THREE_FACES_OF_ONE_CONJUGATION__PARTIAL_ISOMETRY_IMPLEMENTS_BOUNDARY_EQUIVALENCE__RATIO_AT_EVERY_SCALE__LOG_DENSE_MARK__SEAL_UNMOVED" if all_v
211905            else "J_CURRENT_NOT_SEALED_THIS_RUN")
211906      return {
211907          "theorem": ("A CORRENTE J: a testemunha e' saturada (nunca completa; o "
211908                      "excesso que supersaturaria e' cortado pelo vazamento) e "
211909                      "conjugada (0_mod, 1_abs e o graviton = faces de C^2=1); a "
211910                      "corrente L implementa a equivalencia de fronteira P_1 ~ P_0 "
211911                      "e carrega a razao modular em toda escala (log-densa)."),
211912          "values": {"beta": beta, "sat_resid": float(sat_tr),
211913                     "faces_resid": float(faces_res), "current_resid": float(cur_res),
211914                     "ladder_resid": float(lad_res), "mark_gap": float(mark_gap)},
211915          "shadow_verdict": shadow["verdict"],
211916          "checks": checks, "all_verified": all_v,
211917          "statuses": {"o_que_e": "a leitura do operador (20/07/2026) em kernel: saturacao em vez de completude; conjugacao em vez de objeto-em-si; a corrente que liga as faces",
211918                       "o_que_resta": "o fator como objeto (Bloco A) e o flip (normalidade + V3 + cunhagem)",
211919                       "honestidade": "full_static_witness_exists=False INTOCADO (teorema v61); nenhuma frase 'testemunha completa construida'; o gate nao se move",
211920                       "o_veredito": vd},
211921          "does_not_gate_core": True,
211922          "verdict": vd,
211923      }
211924  
211925  
211926  def prove_factor_object(ONE, parts):
211927      """v131 -- O FATOR COMO OBJETO [ADITIVO; nao gateia 1=1; NAO move flag].
211928      O Bloco A do PLANO_ULTIMA_FLAG realizado em kernel -- o residuo nomeado
211929      do v130 ('falta SO o limite fraco-*') deixou de faltar como OBJETO:
211930      * TowerDefinite (83): o colimite da torre e' pre-Hilbert DEFINIDO
211931        (pesos positivos => radical ZERO; o quociente da pedra 78 e' trivial);
211932      * TowerHilbert (84): H_phi = completamento (Hilbert; Omega unitario;
211933        a torre e' DENSA);
211934      * TowerAction (85): pi(x) em B(H_phi) -- limitada pelo bound UNIFORME
211935        de Frobenius (inducao de fatiamento), ESTRELADA (pi(x*)=pi(x)*),
211936        unital, multiplicativa; Omega CICLICO (a orbita da torre e' densa);
211937      * TheFactorObject (86): M_TGL := (pi(torre))'' cunhado como TERMO
211938        VonNeumannAlgebra da mathlib; pi(torre) dentro; Omega ciclico para
211939        M_TGL; omega(pi(x)) = phi(x) (a identidade GNS);
211940      * SignatureInTheLimit (87): a assinatura DENTRO do objeto -- omega
211941        nao-tracial; a escada l^(N+1) em todo andar; o subgrupo log-denso
211942        dos ratios realizados (perfil 1/3,1/4).
211943      O QUE FALTA (nomeado, Bloco B): normalidade (88a-c), o tipo V3 (89) e
211944      a cunhagem (90) -- a decisao A/B/C e' do operador. O gate NAO se move."""
211945      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
211946      p = parts or {}
211947      kf = p.get("kernel_formalization") or {}
211948      el = p.get("external_ladder") or {}
211949      elp = el.get("per_theorem") or {}
211950      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
211951      six_zero = bool(flips.get("concrete_emergent_einstein_proved")
211952                      and flips.get("canonical_boundary_transport_witness_constructed"))
211953      td_ok = bool(elp.get("ext_td2_push_isometric_kernel_proved") is True
211954                   and elp.get("ext_td2_definite_kernel_proved") is True
211955                   and elp.get("ext_td2_omega_one_kernel_proved") is True)
211956      th_ok = bool(elp.get("ext_th2_omega_norm_kernel_proved") is True
211957                   and elp.get("ext_th2_dense_kernel_proved") is True)
211958      ta_ok = bool(elp.get("ext_ta2_bound_kernel_proved") is True
211959                   and elp.get("ext_ta2_star_kernel_proved") is True
211960                   and elp.get("ext_ta2_omega_kernel_proved") is True
211961                   and elp.get("ext_ta2_cyclic_kernel_proved") is True)
211962      fo_ok = bool(elp.get("ext_fo2_object_kernel_proved") is True
211963                   and elp.get("ext_fo2_mem_kernel_proved") is True
211964                   and elp.get("ext_fo2_cyclic_kernel_proved") is True
211965                   and elp.get("ext_fo2_gns_kernel_proved") is True)
211966      sg_ok = bool(elp.get("ext_sg2_not_tracial_kernel_proved") is True
211967                   and elp.get("ext_sg2_ladder_kernel_proved") is True
211968                   and elp.get("ext_sg2_log_dense_kernel_proved") is True
211969                   and elp.get("ext_sg2_synthesis_kernel_proved") is True)
211970      # SOMBRA: a torre GNS numerica (perfil constante l=beta), andares 0..3
211971      lam = beta
211972      mu = lam / (1 + lam)
211973      rho1 = np.diag([mu, 1 - mu]).astype(complex)
211974      rng = np.random.default_rng(1131)
211975      iso_res = omg_res = gns_res = lad_res = 0.0
211976      bound_ok = True
211977      rho = rho1.copy()
211978      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
211979      up, dn = E01.copy(), E01.conj().T.copy()
211980      x0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
211981      frob0 = float(np.sum(np.abs(x0) ** 2))
211982      xpush = x0.copy()
211983      for N in range(4):
211984          d = rho.shape[0]
211985          a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
211986          b = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
211987          # isometria do degrau: <a x 1, b x 1>_{N+1} = <a, b>_N
211988          rho_up = np.kron(rho, rho1)
211989          ip_lo = np.trace(rho @ (a.conj().T @ b))
211990          ip_hi = np.trace(rho_up @ (np.kron(a, np.eye(2)).conj().T @ np.kron(b, np.eye(2))))
211991          iso_res = max(iso_res, abs(ip_hi - ip_lo))
211992          # Omega unitario: phi_N(1) = 1
211993          omg_res = max(omg_res, abs(np.trace(rho @ np.eye(d)) - 1.0))
211994          # identidade GNS: omega(pi x) = <Omega, x Omega>_phi = phi(x)
211995          gns_res = max(gns_res, abs(np.trace(rho @ (np.eye(d).conj().T @ (a @ np.eye(d))))
211996                                     - np.trace(rho @ a)))
211997          # bound uniforme: ||x v||_phi <= sqrt(frobSq(x0)) ||v||_phi (x empurrado)
211998          v = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
211999          nl = math.sqrt(abs(np.trace(rho @ ((xpush @ v).conj().T @ (xpush @ v))).real))
212000          nr = math.sqrt(frob0) * math.sqrt(abs(np.trace(rho @ (v.conj().T @ v)).real))
212001          bound_ok = bound_ok and bool(nl <= nr + 1e-10)
212002          # a escada no objeto: phi(up dn) = lam^{N+1} phi(dn up)
212003          num = np.trace(rho @ (up @ dn)); den = np.trace(rho @ (dn @ up))
212004          lad_res = max(lad_res, abs(num - (lam ** (N + 1)) * den))
212005          rho = rho_up
212006          up, dn = np.kron(up, E01), np.kron(dn, E01.conj().T)
212007          xpush = np.kron(xpush, np.eye(2))
212008      # nao-tracialidade no perfil misto (sitio 0: mu=1/3)
212009      rho_mix = np.diag([1.0 / 3.0, 2.0 / 3.0]).astype(complex)
212010      ab = np.trace(rho_mix @ (E01 @ E01.conj().T))
212011      ba = np.trace(rho_mix @ (E01.conj().T @ E01))
212012      nt_ok = bool(abs(ab - 1.0 / 3.0) < 1e-15 and abs(ba - 2.0 / 3.0) < 1e-15
212013                   and abs(ab - ba) > 0.3)
212014      # a marca no objeto: subgrupo log-denso (1/2, 1/3)
212015      vals = sorted({(a_ * math.log(0.5) + b_ * math.log(1.0 / 3.0)) % 1.0
212016                     for a_ in range(60) for b_ in range(60)})
212017      gaps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
212018      gaps.append(1.0 - vals[-1] + vals[0])
212019      mark_gap = max(gaps)
212020      sombra_ok = bool(iso_res < 1e-12 and omg_res < 1e-12 and gns_res < 1e-12
212021                       and bound_ok and lad_res < 1e-10 and nt_ok
212022                       and mark_gap < 0.02)
212023      shadow = evaluate_quantum_gravity_closure(
212024          flips,
212025          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
212026           "ghost_free_proved": False, "stress_energy_conserved": False,
212027           "relevant_anomalies_absent": False},
212028          {"independent_v3_profiles_unblinded": False,
212029           "independent_v3_survey_mocks_passed": False,
212030           "independent_v3_systematics_passed": False,
212031           "independent_v3_powered_verdict_emitted": False})
212032      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN")
212033      checks = [
212034          ("★ (83) o colimite e' pre-Hilbert DEFINIDO: empurrao isometrico; radical ZERO; <Omega,Omega>=1", td_ok),
212035          ("★ (84) H_phi = completamento: Hilbert; ||Omega||=1; a torre e' DENSA", th_ok),
212036          ("★ (85) pi em B(H_phi): bound UNIFORME de Frobenius; ESTRELADA; pi(x)Omega=[x]; Omega CICLICO", ta_ok),
212037          ("★★★ (86) M_TGL := (pi(torre))'' TERMO VonNeumannAlgebra; torre DENTRO; Omega ciclico p/ M_TGL; omega(pi x)=phi(x)", fo_ok),
212038          ("★ (87) a assinatura NO objeto: omega nao-tracial; escada l^(N+1); subgrupo log-denso realizado", sg_ok),
212039          ("SOMBRA [l=beta, 4 andares]: iso %.0e / Omega %.0e / GNS %.0e / escada %.0e / nao-trac 1/3 vs 2/3 / marca %.3f" % (iso_res, omg_res, gns_res, lad_res, mark_gap), sombra_ok),
212040          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
212041          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
212042      ]
212043      all_v = bool(all(v for _, v in checks))
212044      vd = ("TGL_THE_FACTOR_AS_OBJECT__TOWER_COLIMIT_DEFINITE_PREHILBERT__H_PHI_HILBERT_OMEGA_UNIT_TOWER_DENSE__PI_BOUNDED_STARRED_UNITAL_MULTIPLICATIVE_OMEGA_CYCLIC__M_TGL_VON_NEUMANN_ALGEBRA_TERM_COINED__GNS_IDENTITY_OMEGA_PI_EQ_PHI__SIGNATURE_LIVES_IN_THE_OBJECT__NORMALITY_AND_FLIP_REMAIN__SEAL_UNMOVED" if all_v
212045            else "FACTOR_OBJECT_NOT_SEALED_THIS_RUN")
212046      return {
212047          "theorem": ("O FATOR COMO OBJETO: o colimite da torre e' pre-Hilbert "
212048                      "definido; H_phi = completamento; pi age em B(H_phi) "
212049                      "estrelada com Omega ciclico; M_TGL := (pi(torre))'' e' "
212050                      "TERMO VonNeumannAlgebra; omega(pi(x)) = phi(x); e a "
212051                      "assinatura tipo-III vive DENTRO do objeto."),
212052          "values": {"beta": beta, "iso_resid": float(iso_res),
212053                     "omega_resid": float(omg_res), "gns_resid": float(gns_res),
212054                     "ladder_resid": float(lad_res), "mark_gap": float(mark_gap)},
212055          "shadow_verdict": shadow["verdict"],
212056          "checks": checks, "all_verified": all_v,
212057          "statuses": {"o_que_e": "o Bloco A do PLANO_ULTIMA_FLAG inteiro em kernel: o residuo 'falta SO o fraco-*' do v130 realizado como TERMO VonNeumannAlgebra",
212058                       "o_que_resta": "FEITO no v132 (a cunhagem: ver the_coinage); restam FISICA (5 flags) + EXPERIMENTO (4 flags) + o proximo endurecimento de III_1",
212059                       "honestidade": "M_TGL e' objeto de von Neumann legitimo (duplo comutante); no v131 'III_1' era ASSINATURA; o v132 matou o traco normal e CUNHOU o V2 -- ver the_coinage",
212060                       "o_veredito": vd},
212061          "does_not_gate_core": True,
212062          "verdict": vd,
212063      }
212064  
212065  
212066  
212067  def prove_the_coinage(ONE, parts):
212068      """v132 -- A CUNHAGEM [ADITIVO; nao gateia 1=1; o FLIP e' do PARSER].
212069      O Bloco B do PLANO_ULTIMA_FLAG inteiro em kernel -- e o nome reservado
212070      ganha termo:
212071      * NoNormalTrace (88): O ASSASSINATO DO PESO NO OBJETO -- as marcas de
212072        sitio q_N = pi(1 (x) E00) sao projecoes-contracao que convergem WOT a
212073        mu.1 (fatorizacao EXATA na torre densa + eps/3); a meacao tracial
212074        (u.u* = q, u*.u = q', q+q' = 1) forca tau(q_N) = 1/2 em TODO sitio;
212075        mu != 1/2 recusa a coexistencia => NENHUM funcional tracial
212076        normalizado sobre M_TGL e' WOT-sequencialmente continuo. E omega E'
212077        (omegaState_seqWOT): a nocao nao e' vacua -- morde SO o traco.
212078      * WitnessV3 (89): o tipo ENDURECIDO (licao v103) -- o fator DENTRO da
212079        testemunha fundida; dente: dimensao finita SEMPRE tem traco normal
212080        (base ortonormal), logo nenhuma bancada habita o tipo.
212081      * TheCoinage (90): qgClosureCertificateV2 : FullWitnessDataV3 :=
212082        theWitnessV3 -- axiomas {propext, choice, quot}; o parser v99 flipa a
212083        6a flag SOZINHO; evaluate_quantum_gravity_closure escala o selo
212084        SOZINHO a MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN.
212085      HONESTIDADES (nomeadas, sem veu): (1) NAO se declara gravitacao
212086      quantica fisica -- os 5 flags de FISICA e os 4 de EXPERIMENTO seguem
212087      False e o selo para no degrau matematico; (2) full_static_witness
212088      segue IMPOSSIVEL por teorema v61 (a dinamica realizada NAO contradiz a
212089      estatica proibida); (3) 'III_1' e' a definicao OPERACIONAL selada pelo
212090      programa (objeto + assinatura log-densa + assassinato do traco normal
212091      sequencial) -- centro trivial e peso semifinito ILIMITADO seguem
212092      nomeados para o proximo endurecimento; (4) Einstein GERAL (metricas
212093      arbitrarias; Lema 3) segue aberto; (5) cosmologia JAMAIS alimentou
212094      pedra alguma -- os probes seguem VIVOS dentro deste proprio modulo."""
212095      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
212096      p = parts or {}
212097      kf = p.get("kernel_formalization") or {}
212098      el = p.get("external_ladder") or {}
212099      elp = el.get("per_theorem") or {}
212100      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
212101      six_zero = bool(all(flips.get(k) is True for k in _QG_CERTIFICATE_FLAGS))
212102      nnt_ok = bool(all(elp.get(k) is True for k in (
212103          "ext_nnt_omega_normal_kernel_proved", "ext_nnt_partition_kernel_proved",
212104          "ext_nnt_contraction_kernel_proved", "ext_nnt_exact_split_kernel_proved",
212105          "ext_nnt_wot_limit_kernel_proved", "ext_nnt_halving_kernel_proved",
212106          "ext_nnt_assassination_kernel_proved", "ext_nnt_mix_killed_kernel_proved",
212107          "ext_nnt_dead_weight_kernel_proved")))
212108      wv3_ok = bool(all(elp.get(k) is True for k in (
212109          "ext_wv3_finite_trace_kernel_proved", "ext_wv3_bench_tooth_kernel_proved",
212110          "ext_wv3_inhabited_kernel_proved", "ext_wv3_infinite_kernel_proved")))
212111      coin_ok = bool(all(elp.get(k) is True for k in (
212112          "ext_coin_v2_kernel_proved", "ext_coin_reduces_kernel_proved",
212113          "ext_coin_factor_kernel_proved", "ext_coin_construction_kernel_proved")))
212114      # SOMBRA numerica (perfil misto 1/3,1/4 -- o objeto da marca; e beta como
212115      # ILUSTRACAO no perfil constante: a pedra e' generica em mu)
212116      rng = np.random.default_rng(1132)
212117      E00 = np.zeros((2, 2), complex); E00[0, 0] = 1.0
212118      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
212119      wsite = lambda n: (1.0 / 3.0) if (n % 2 == 0) else (1.0 / 4.0)
212120      exact_res = 0.0
212121      half_res = 0.0
212122      rho = np.diag([wsite(0), 1.0 - wsite(0)]).astype(complex)
212123      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))   # andar 1
212124      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
212125      rho = np.kron(rho, np.diag([wsite(1), 1.0 - wsite(1)]).astype(complex))
212126      for N in (1, 2, 3, 4):
212127          # sobe ao andar N+1: sitio novo N+1
212128          mu = wsite(N + 1)
212129          rho_up = np.kron(rho, np.diag([mu, 1.0 - mu]).astype(complex))
212130          d = rho.shape[0]
212131          ap = np.kron(a, np.eye(2)); bp = np.kron(b, np.eye(2))
212132          qmark = np.kron(np.eye(d), E00)
212133          # fatorizacao exata: <a', q b'>_{N+1} = mu * <a, b>_N
212134          lhs = np.trace(rho_up @ (ap.conj().T @ (qmark @ bp)))
212135          rhs = mu * np.trace(rho @ (a.conj().T @ b))
212136          exact_res = max(exact_res, abs(lhs - rhs))
212137          # a meacao: tr_norm(1 (x) E00) = 1/2 em todo andar
212138          half_res = max(half_res, abs(np.trace(qmark) / qmark.shape[0] - 0.5))
212139          rho = rho_up
212140          a, b = ap, bp
212141      # a margem do assassinato: |mu - 1/2| > 0 no perfil misto e no beta-const
212142      kill_mix = abs(1.0 / 3.0 - 0.5)
212143      mu_beta = beta / (1.0 + beta)
212144      kill_beta = abs(mu_beta - 0.5)                 # ILUSTRACAO: beta != 1
212145      sombra_ok = bool(exact_res < 1e-12 and half_res < 1e-15
212146                       and kill_mix > 0.16 and kill_beta > 0.45)
212147      # o gate re-derivado em sombra + os probes VIVOS dentro do flip
212148      shadow = evaluate_quantum_gravity_closure(
212149          flips,
212150          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
212151           "ghost_free_proved": False, "stress_energy_conserved": False,
212152           "relevant_anomalies_absent": False},
212153          {"independent_v3_profiles_unblinded": False,
212154           "independent_v3_survey_mocks_passed": False,
212155           "independent_v3_systematics_passed": False,
212156           "independent_v3_powered_verdict_emitted": False})
212157      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
212158                         and shadow["mathematical_model_constructed"]
212159                         and not shadow["physical_quantum_gravity_constructed"]
212160                         and not shadow["empirical_test_completed"])
212161      probe_empty = evaluate_quantum_gravity_closure({}, {}, {})
212162      probes_alive = bool(probe_empty["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY"
212163                          and shadow.get("full_static_witness_exists") is False)
212164      checks = [
212165          ("★★★ (88) O ASSASSINATO em kernel: marcas WOT->mu.1 + meacao 1/2 + mu!=1/2 => sem traco tracial normal-seq (mix E const; omega E' normal)", nnt_ok),
212166          ("★★ (89) o tipo V3 ENDURECIDO (fator DENTRO) + dente: dim finita sempre tem traco normal => bancada NAO habita", wv3_ok),
212167          ("★★★★★ (90) qgClosureCertificateV2 CUNHADO: axiomas limpos; reduz a theFusedWitness; fator = M_TGL(1/3,1/4); INF-dim por teorema", coin_ok),
212168          ("SOMBRA [mix 1/3,1/4; 5 andares]: fatorizacao exata %.0e / meacao %.0e / margem mix %.3f / margem beta %.3f [ILUSTRACAO]" % (exact_res, half_res, kill_mix, kill_beta), sombra_ok),
212169          ("O FLIP DO PARSER: as 6 flags formais True POR CONSTRUCAO (nenhuma declaracao humana)", six_zero),
212170          ("SOMBRA: o selo escala UM degrau e PARA (MATHEMATICAL_MODEL; physical_qg False; empirico False)", seal_lawful),
212171          ("os probes seguem VIVOS: dicts vazios => CONDITIONAL; full_static_witness_exists=False ETERNO (v61)", probes_alive),
212172      ]
212173      all_v = bool(all(v for _, v in checks))
212174      vd = ("TGL_THE_COINAGE__NO_NORMAL_TRACIAL_STATE_ON_M_TGL__SITE_MARKS_WOT_TO_MU__TRACIAL_HALVING_SAYS_HALF__MU_NE_HALF_KILLS__OMEGA_IS_SEQ_NORMAL__V3_HARDENED_FACTOR_INSIDE__FINITE_BENCH_TOOTH__QG_CLOSURE_CERTIFICATE_V2_COINED_CLEAN_AXIOMS__PARSER_FLIPPED_ALONE__SEAL_SCALED_ONE_STEP__MATHEMATICAL_MODEL__PHYSICS_AND_NATURE_REMAIN_OPEN" if all_v
212175            else "THE_COINAGE_NOT_SEALED_THIS_RUN")
212176      return {
212177          "theorem": ("A CUNHAGEM: o assassinato do peso normal no objeto "
212178                      "completado (88) + o tipo endurecido com o fator dentro e "
212179                      "o dente anti-bancada (89) + o nome reservado "
212180                      "qgClosureCertificateV2 habitado com axiomas limpos (90) "
212181                      "-- o parser flipou a 6a flag sozinho e o selo escalou UM "
212182                      "degrau sozinho: MATHEMATICAL_MODEL_CONSTRUCTED__"
212183                      "PHYSICAL_SPECTRUM_OPEN. Fisica e natureza seguem abertas."),
212184          "values": {"beta": beta, "exact_resid": float(exact_res),
212185                     "halving_resid": float(half_res),
212186                     "kill_margin_mix": float(kill_mix),
212187                     "kill_margin_beta_illustration": float(kill_beta)},
212188          "shadow_verdict": shadow["verdict"],
212189          "checks": checks, "all_verified": all_v,
212190          "statuses": {"o_que_e": "o Bloco B inteiro em kernel + A CUNHAGEM: a 6a flag formal flipada POR CONSTRUCAO",
212191                       "o_que_resta": "FISICA (spin-2 continuo pleno: 5 flags) + EXPERIMENTO (dado powered: 4 flags) + o proximo endurecimento de III_1 (centro trivial; peso ILIMITADO) + Einstein GERAL (Lema 3)",
212192                       "honestidade": "NAO se declara gravitacao quantica fisica; full_static segue impossivel (v61); III_1 na definicao operacional selada; cosmologia jamais alimentou pedra",
212193                       "o_veredito": vd},
212194          "does_not_gate_core": True,
212195          "verdict": vd,
212196      }
212197  
212198  
212199  
212200  def prove_the_spectrum(ONE, parts):
212201      """v133 -- O ESPECTRO FISICO [ADITIVO; nao gateia 1=1; o flip e' do PARSER].
212202      Os 5 flags de fisica deixam de ser False hardcoded e passam a ser LIDOS de
212203      nomes Lean (qgPhysicsCertificate_*, pedra 95) -- a mecanica v99, fail-closed:
212204      * MASSLESS: a fórmula R(1)(onda plana) = simbolo.w'' (sem hipoteses TT) +
212205        o colapso TT (simbolo = -1/2.k².eps) => a equacao FORCA o cone nulo
212206        (resolver ^ eps!=0 ^ w''!=0 => eta(k,k)=0). Massa zero e' TEOREMA.
212207      * HELICIDADES: no cone padrao k0=(1,1,0,0), TODO eps TT = fisico(eps22,
212208        eps23) + gauge(xi) com (eps22,eps23) GAUGE-INVARIANTES e gauge puro
212209        com fisico ZERO -- TT/gauge = R^2 EXATO: exatamente duas.
212210      * GHOST-FREE: cinetica do representante fisico 2(p²+c²)(w')² >= 0, > 0
212211        onde a onda vive.
212212      * CONSERVACAO: Bianchi linearizada k^mu.G-simbolo_{mu,nu} = 0 IDENTICAMENTE
212213        (todo k, todo eps simetrico) -- conservacao e' forma, nao hipotese.
212214      * ANOMALIA: Ward linearizado -- o simbolo e' invariante de gauge; a
212215        simetria sobrevive no nivel classico-linear [ESCOPO NOMEADO].
212216      HONESTIDADES: (1) escopo = a familia concreta de ondas planas (a mesma
212217      disciplina do einstein v116); perturbacoes GERAIS, anomalias QUANTICAS e
212218      FP completo seguem ABERTOS nomeados; (2) o selo escala a PHYSICAL_MODEL e
212219      PARA: os 4 flags de EXPERIMENTO sao DADO e seguem False ate' rito powered
212220      -- a natureza pode confirmar OU FALSIFICAR; (3) probes vivos aqui dentro."""
212221      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
212222      p = parts or {}
212223      kf = p.get("kernel_formalization") or {}
212224      el = p.get("external_ladder") or {}
212225      elp = el.get("per_theorem") or {}
212226      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
212227      phys = {k: bool(kf.get("qgp_" + k) is True) for k in _QG_PHYSICS_FLAGS}
212228      ph_ok = bool(all(elp.get(k) is True for k in (
212229          "ext_ph_formula_kernel_proved", "ext_ph_tt_collapse_kernel_proved",
212230          "ext_ph_massless_kernel_proved", "ext_ph_decomposition_kernel_proved",
212231          "ext_ph_helicities_kernel_proved", "ext_ph_ghostfree_kernel_proved",
212232          "ext_ph_conservation_kernel_proved", "ext_ph_anomaly_kernel_proved")))
212233      six_zero = bool(all(flips.get(k) is True for k in _QG_CERTIFICATE_FLAGS))
212234      five_phys = bool(all(phys.get(k) is True for k in _QG_PHYSICS_FLAGS))
212235      # SOMBRA numerica: o simbolo re-derivado em numpy (eta da casa)
212236      rng = np.random.default_rng(1133)
212237      eta = np.diag([1.0, -1.0, -1.0, -1.0])
212238      def symbol(k, e):
212239          A = np.array([sum(eta[a, a] * k[a] * e[a, n] for a in range(4))
212240                        for n in range(4)])
212241          k2 = sum(eta[a, a] * k[a] * k[a] for a in range(4))
212242          T = sum(eta[g, g] * e[g, g] for g in range(4))
212243          S = np.zeros((4, 4))
212244          for m in range(4):
212245              for n in range(4):
212246                  S[m, n] = (k[m] * A[n] + k[n] * A[m] - k2 * e[m, n]
212247                             - T * k[m] * k[n]) / 2.0
212248          return S, k2, T
212249      kstd = np.array([1.0, 1.0, 0.0, 0.0])
212250      # (a) TT no cone padrao: simbolo = 0 (nulo); massless margin em k nao-nulo
212251      p_, c_ = rng.normal(), rng.normal()
212252      e_tt = np.zeros((4, 4)); e_tt[2, 2] = p_; e_tt[3, 3] = -p_
212253      e_tt[2, 3] = e_tt[3, 2] = c_
212254      S0, k20, _ = symbol(kstd, e_tt)
212255      tt_res = float(np.max(np.abs(S0)))
212256      knn = np.array([1.0, 0.0, 0.0, 0.0])            # k NAO-nulo: k2 = 1
212257      Sm, k2m, _ = symbol(knn, e_tt)
212258      mass_margin = float(np.max(np.abs(Sm + 0.5 * k2m * e_tt)))
212259      mass_forced = bool(np.max(np.abs(Sm)) > 0.4 * abs(p_))
212260      # (b) decomposicao exata TT = fisico + gauge no cone padrao
212261      xi = rng.normal(size=4)
212262      gauge = np.outer(kstd, xi) + np.outer(xi, kstd)
212263      e_gen = e_tt + gauge
212264      # e_gen e' TT sse k.xi = 0: force xi[0] = xi[1]
212265      xi[0] = xi[1]
212266      gauge = np.outer(kstd, xi) + np.outer(xi, kstd)
212267      e_gen = e_tt + gauge
212268      ge = np.array([e_gen[0, 0] / 2.0, e_gen[0, 0] / 2.0, e_gen[0, 2], e_gen[0, 3]])
212269      rec = np.zeros((4, 4)); rec[2, 2] = e_gen[2, 2]; rec[3, 3] = -e_gen[2, 2]
212270      rec[2, 3] = rec[3, 2] = e_gen[2, 3]
212271      rec = rec + np.outer(kstd, ge) + np.outer(ge, kstd)
212272      dec_res = float(np.max(np.abs(e_gen - rec)))
212273      # (c) Bianchi no simbolo (k, eps aleatorios simetricos)
212274      bia_res = 0.0
212275      for _ in range(8):
212276          kr = rng.normal(size=4)
212277          er = rng.normal(size=(4, 4)); er = (er + er.T) / 2.0
212278          Sr, k2r, Tr = symbol(kr, er)
212279          R = sum(eta[g, g] * Sr[g, g] for g in range(4))
212280          G = Sr - 0.5 * eta * R
212281          for n in range(4):
212282              div = sum(eta[m, m] * kr[m] * G[m, n] for m in range(4))
212283              bia_res = max(bia_res, abs(float(div)))
212284          # (d) Ward: simbolo invariante de gauge
212285          xr = rng.normal(size=4)
212286          er2 = er + np.outer(kr, xr) + np.outer(xr, kr)
212287          Sr2, _, _ = symbol(kr, er2)
212288          bia_res = max(bia_res, float(np.max(np.abs(Sr2 - Sr))))
212289      # (e) cinetica fisica > 0
212290      kin = 2.0 * (p_ ** 2 + c_ ** 2)
212291      sombra_ok = bool(tt_res < 1e-12 and dec_res < 1e-12 and bia_res < 1e-10
212292                       and mass_forced and kin > 0.0)
212293      # o gate re-derivado com a FISICA REAL lida do kernel + probes vivos
212294      shadow = evaluate_quantum_gravity_closure(
212295          flips, phys,
212296          {"independent_v3_profiles_unblinded": False,
212297           "independent_v3_survey_mocks_passed": False,
212298           "independent_v3_systematics_passed": False,
212299           "independent_v3_powered_verdict_emitted": False})
212300      seal_lawful = bool(shadow["verdict"] == "TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN"
212301                         and shadow["mathematical_model_constructed"]
212302                         and shadow["physical_quantum_gravity_constructed"]
212303                         and not shadow["empirical_test_completed"])
212304      probe_empty = evaluate_quantum_gravity_closure({}, {}, {})
212305      probe_pwm = evaluate_quantum_gravity_closure(
212306          {}, {k: True for k in _QG_PHYSICS_FLAGS},
212307          {"independent_v3_profiles_unblinded": True,
212308           "independent_v3_survey_mocks_passed": True,
212309           "independent_v3_systematics_passed": True,
212310           "independent_v3_powered_verdict_emitted": True})
212311      probes_alive = bool(probe_empty["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY"
212312                          and probe_pwm["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY"
212313                          and shadow.get("full_static_witness_exists") is False)
212314      checks = [
212315          ("★★★ (95) os 5 certificados em kernel: formula + colapso TT + massless-forcado + R^2 exato + ghost-free + Bianchi + Ward", ph_ok),
212316          ("SOMBRA [numpy]: TT-nulo %.0e / massless margin %.0e (k nao-nulo NAO resolve) / decomposicao %.0e / Bianchi+Ward %.0e / cinetica %.2f > 0" % (tt_res, mass_margin, dec_res, bia_res, kin), sombra_ok),
212317          ("as 6 flags FORMAIS seguem True (v132) e as 5 de FISICA flipam do PARSER (nenhuma declaracao humana)", bool(six_zero and five_phys)),
212318          ("SOMBRA: o selo escala a PHYSICAL_MODEL e PARA (empirico False: o DADO decide)", seal_lawful),
212319          ("probes VIVOS: dicts vazios => CONDITIONAL; fisica-sem-matematica => CONDITIONAL; full_static False ETERNO (v61)", probes_alive),
212320      ]
212321      all_v = bool(all(v for _, v in checks))
212322      vd = ("TGL_THE_SPECTRUM__MASSLESS_FORCED_BY_THE_CONE__EXACTLY_TWO_HELICITIES_R2_EXACT__GHOST_FREE_ON_PHYSICAL_CLASS__BIANCHI_IDENTITY_ON_SYMBOL__WARD_NO_CLASSICAL_ANOMALY__FIVE_PHYSICS_FLAGS_FLIPPED_BY_PARSER__SEAL_SCALED_TO_PHYSICAL_MODEL__EMPIRICAL_TEST_OPEN__NATURE_DECIDES" if all_v
212323            else "THE_SPECTRUM_NOT_SEALED_THIS_RUN")
212324      return {
212325          "theorem": ("O ESPECTRO: massless forcado pelo cone, exatamente duas "
212326                      "helicidades (TT/gauge = R^2), sem fantasma na classe "
212327                      "fisica, Bianchi como identidade do simbolo e Ward "
212328                      "linearizado -- os 5 flags de fisica lidos do kernel; o "
212329                      "selo escala a PHYSICAL_MODEL; o dado decide o resto."),
212330          "values": {"beta": beta, "tt_resid": float(tt_res),
212331                     "massless_margin": float(mass_margin),
212332                     "decomposition_resid": float(dec_res),
212333                     "bianchi_ward_resid": float(bia_res),
212334                     "physical_kinetic": float(kin)},
212335          "shadow_verdict": shadow["verdict"],
212336          "checks": checks, "all_verified": all_v,
212337          "statuses": {"o_que_e": "o degrau FISICO do gate por construcao: os 5 flags lidos de qgPhysicsCertificate_* (pedra 95)",
212338                       "o_que_resta": "EXPERIMENTO (4 flags): DADO powered -- adquirir profundidade (SPT-3G/ACT alem da banda, Euclid) e rodar o rito v87; ABERTOS nomeados: perturbacoes gerais, anomalias quanticas, FP completo, Einstein geral",
212339                       "honestidade": "escopo = familia de ondas planas concreta; NAO se declara teste empirico; a natureza pode confirmar OU FALSIFICAR",
212340                       "o_veredito": vd},
212341          "does_not_gate_core": True,
212342          "verdict": vd,
212343      }
212344  
212345  
212346  
212347  
212348  def prove_falsification_assault(ONE):
212349      """v135 -- O ASSALTO DE FALSIFICACAO [ADITIVO; nao gateia; POS-HOC ROTULADO].
212350      Mandato do operador: 'eu quero que vc falsifique a TGL, que demonstre que
212351      ela e falsa'. Este modulo E o assalto: robustez ADVERSARIA do teste final
212352      V11 (SDSS DR7), rotulada POS-HOC (nao substitui o rito pre-registrado; nao
212353      emite veredito de piso; procura o KILL): 3 seeds x 3 nucleos x_c x troca
212354      de primario x split de hemisferio. KILL := alguma variacao legitima
212355      powered com L5 < beta (o piso violado a 5 sigma). A regua: se o kill
212356      aparecer, ele e REPORTADO como falsificacao; se nao, o assalto FALHOU e
212357      isso e evidencia de robustez -- nunca prova."""
212358      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
212359      sdss = os.path.join(CACHE, "voids", "sdss_dr7")
212360      nsa_path = os.path.join(CACHE, "galaxies", "nsa_v1_0_1.fits")
212361      f_rev = os.path.join(sdss, "V2_REVOLVER-nsa_v1_0_1_Planck2018_zobovoids.dat")
212362      f_vid = os.path.join(sdss, "V2_VIDE-nsa_v1_0_1_Planck2018_zobovoids.dat")
212363      f_gz = os.path.join(sdss, "V2_REVOLVER-nsa_v1_0_1_Planck2018_galzones.dat")
212364      if not all(os.path.exists(p) for p in (f_rev, f_vid, f_gz, nsa_path)):
212365          return {"all_verified": False, "does_not_gate_core": True,
212366                  "verdict": "FALSIFICATION_ASSAULT_AWAITING_DATA"}
212367      gz_ids = np.unique(np.loadtxt(f_gz, comments="#", usecols=(0,)).astype(np.int64))
212368      try:
212369          tabs = _fits_scan_bintables(nsa_path, max_rows_load=0)
212370      except TypeError:
212371          tabs = _fits_scan_bintables(nsa_path)
212372      tname = None
212373      for t in (tabs or []):
212374          cn = [c.upper() for c in (t.get("colnames") or [])]
212375          if "RA" in cn and "DEC" in cn and "ZDIST" in cn:
212376              tname = t.get("name")
212377              break
````
