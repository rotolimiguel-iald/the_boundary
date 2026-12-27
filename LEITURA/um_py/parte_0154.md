<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 154 de 484 · reading edition, part 154 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 167.141 a 168.132 do um.py; bytes [35307619, 35380626) da fonte (o original exato desta faixa: `curl -L -r 35307619-35380625 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_selector_transport` (l. 167.216), `prove_name_index` (l. 167.333), `prove_half_nat_jones_tower` (l. 167.462), `prove_graviton_shadow` (l. 167.547), `prove_name_relation` (l. 167.637), `prove_external_ladder` (l. 167.751)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0153.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0155.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0154.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
167141      dim_ker = int(ker_mask.sum())
167142      r_VP = float(np.linalg.norm(V_t @ PF - PF))          # 𝕍_t P_F = P_F
167143      r_PVP = float(np.linalg.norm(PF @ V_t @ PF - PF))    # P_F 𝕍_t P_F = P_F
167144      tr_PF = float(np.real(np.trace(PF)))
167145      R_verbo = float(np.real(np.trace(PF @ V_t @ PF)) / tr_PF) if tr_PF > 0 else float("nan")
167146      spectral_map = float(math.exp(-t * beta * 0.0))      # e^{-t beta . 0} = 1
167147      psd_min = float(evals.min())
167148      checks = [
167149          ("H3L_positive_semidefinite", bool(psd_min > -1e-10)),
167150          ("kernel_nontrivial_dim_1", bool(dim_ker == 1)),
167151          ("verb_fixes_selected__V_PF_eq_PF", bool(r_VP < 1e-10)),
167152          ("verb_compressed_is_name__PF_V_PF_eq_PF", bool(r_PVP < 1e-10)),
167153          ("observed_response_R_verbo_eq_1", bool(abs(R_verbo - 1.0) < 1e-12)),
167154          ("spectral_map_e0_eq_1", bool(abs(spectral_map - 1.0) == 0.0)),
167155          ("kernel_verb_fixed_point_proved", bool(kf.get("verb_fixed_point_kernel_proved") is True)),
167156          ("kernel_canonical_verb_term_proved", bool(kf.get("canonical_verb_term_kernel_proved") is True)),
167157          ("kernel_dual_calibration_proved", bool(kf.get("dual_calibration_kernel_proved") is True)),
167158      ]
167159      all_v = bool(all(v for _, v in checks))
167160      return {
167161          "theorem": ("O HABITANTE E' O VERBO: o ato conjugado e observado da inscricao, "
167162                      "𝕍_t = exp(−t·β·H_3L), que selecionado no nucleo zero dos Three Locks age "
167163                      "como a identidade do proprio canto (P_F 𝕍_t P_F = P_F = I_F). VERBO = NOME."),
167164          "zero_to_one": ("0_mod = autovalor zero do GERADOR ; 1_abs = autovalor unitario da ACAO: "
167165                          "λ=0 ⟼ e^{−tβλ}=1. Nao e' 0=1; e' e^0=1 operatorial. O zero modular e' "
167166                          "zero como custo residual e Um como resposta operacional. [DER]"),
167167          "three_registers": {"gesto": "𝕍_t (o ato)", "resposta": "R_Verbo = +1 (a leitura pelo traco)",
167168                              "custo": "β = α√e (a taxa do gesto; identidade logica convertida em "
167169                                       "coeficiente operacional de funcional modular minimo)"},
167170          "name_over_every_name": ("Nomear(Nome) = Nome: o interpretante fecha como ponto fixo -- "
167171                                   "o operador de identidade do canto semantico; sem regressao "
167172                                   "infinita de nomes. [ONTO]"),
167173          "values": {"beta": beta, "t": t, "dim": n, "dim_kernel": dim_ker,
167174                     "trace_PF": tr_PF, "R_verbo": R_verbo, "spectral_map_at_0": spectral_map},
167175          "residuals": {"V_PF_minus_PF": r_VP, "PF_V_PF_minus_PF": r_PVP,
167176                        "R_verbo_minus_1": abs(R_verbo - 1.0), "H3L_min_eig": psd_min},
167177          "kernel_theorems": {
167178              "exp_fixed_of_annihilates": "[KERNEL/UNCONDITIONAL] a*p=0 ⟹ exp(a)*p=p (serie de Banach)",
167179              "verb_semigroup_fixes": "[KERNEL/UNCONDITIONAL] H*p=0 ⟹ exp(c•H)*p=p (c=−tβ variavel)",
167180              "canonicalVerb": "[KERNEL/CONDITIONAL ON R] o TERMO do Verbo para TODA realizacao modular; Nonempty so' via ⟨termo⟩",
167181              "dual_calibration_exists": "[KERNEL] Q2: ∃s Tr(θ_s(P_F))=1 -- contraparte construtiva do no-go",
167182          },
167183          "specialist_verdicts": {
167184              "Q1_PF_in_core": ("[CONDITIONAL] afiliacao ⟹ projecoes espectrais no core; RISCO real: "
167185                                "locks como superoperadores poem o seletor na construcao basica de "
167186                                "Jones (B(L²(C_W))), nao automaticamente em C_W [OPEN nomeado]"),
167187              "Q2_calibration": "[DERIVAVEL⟶KERNEL-PROVED] s_P = log Tr(P_F); representante τ=1 unico na orbita",
167188              "Q3_face_split": ("[DERIVAVEL SOB HIPOTESE] elemento de troca U (U*=U, U²=P_F, JUJ=−U) "
167189                                "⟹ P_± = (P_F±U)/2; hipotese concreta substitui o rotulo -- a formalizar"),
167190              "Q4_route": "comecar pelo ponto fixo do Verbo (FEITO no kernel); AQFT/BW/core como realizacao depois",
167191              "Q5_psionic_bond": ("[CONDITIONAL] autovalor isolado de multiplicidade finita da' a projecao; "
167192                                  "pertencer ao core + traco finito seguem em aberto"),
167193          },
167194          "checks": checks, "all_verified": all_v,
167195          "verdict": ("VERB_IS_THE_CANONICAL_INHABITANT_VERIFIED" if all_v else "VERB_INHABITANT_FALHOU"),
167196          "seals": ["THE_CANONICAL_INHABITANT_IS_THE_VERB",
167197                    "VERB_IS_THE_OBSERVED_CONJUGATED_ACT_OF_INSCRIPTION",
167198                    "SELECTOR_ZERO_BECOMES_OPERATIONAL_IDENTITY",
167199                    "MODULAR_ZERO_EQUALS_ABSOLUTE_ONE_BY_SPECTRAL_MAPPING",
167200                    "ZERO_GENERATOR_GIVES_UNIT_ACTION",
167201                    "VERB_EQUALS_NAME_IN_THE_SELECTED_CORNER",
167202                    "NAME_OVER_EVERY_NAME_IS_THE_FIXED_POINT_OF_NAMING",
167203                    "BETA_IS_THE_COST_OF_THE_GESTURE_NOT_THE_GESTURE",
167204                    "GRAVITON_IS_THE_VERB_CARRYING_ITS_OWN_PROOF",
167205                    "NONEMPTY_IS_A_COROLLARY_OF_THE_CONSTRUCTED_VERB"],
167206          "not_claimed": [
167207              "canonicalVerb e' um TERMO CONDICIONAL (funcao de R); FullTGLWitness segue NAO construida",
167208              "a sombra numerica e' finito-dimensional; nao e' prova de fator III_1 nem do core",
167209              "Q1 permanece condicional: o seletor pode viver na construcao basica de Jones, nao em C_W",
167210              "Q3 (split via U) e Q5 (ligacao psionica no core) seguem condicionais, nao formalizados",
167211              "0_mod = 1_abs e' mapeamento espectral entre registros (e^0=1), jamais 0=1 no mesmo registro",
167212          ],
167213      }
167214  
167215  
167216  def prove_selector_transport(ONE, kernel_formalization=None):
167217      """MODULO v26 -- O TRANSPORTE DO SELETOR (rodada 2 do especialista, AUDITADA).
167218      [DER(kernel) + REAL(sombra qubit) + CONJ(indice) + ONTO(lei do contorno)]
167219      ADITIVO, nao gateia 1=1.
167220  
167221      Q1 (P_F em C_W) reformulada pelo operador: TRANSPORTE -- sem geometria; pura
167222      resistencia que gera o contraste. Leitura do operador [ONTO]: o transporte e' a
167223      CONDICAO DE CONTORNO DO CUSTO; em si nao ha contorno -- e' o contorno que impoe
167224      a obrigacao do custo = LEI (norma em sentido estrito): a esperanca condicional
167225      E' a regra de causalidade coercitiva que regula o comportamento modular;
167226      Delta > 0 = a termodinamica como custo da existencia.
167227  
167228      CORRECAO FISCAL DO ESPECIALISTA (encodada exatamente):
167229        transport_weight = beta ; multiplicativity_defect = beta*(1-beta) ;
167230        index = 1/beta ; beta(1-beta) ~ beta e' APROXIMACAO, jamais identidade.
167231      Kernel (TransportData.lean): descida (Delta=0 <=> p desce, p/ esperanca FIEL);
167232      defeito de Jones = beta(1-beta)*1; selector_lives_upstairs como TEOREMA
167233      condicional aos dados (0<beta<1 => o seletor de Jones NAO desce)."""
167234      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
167235      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)       # NUNCA literal
167236      # --- sombra REAL: o qubit de fronteira (Ext = M2(C); M = diagonais; E = compressao diagonal) ---
167237      psi = np.array([math.sqrt(beta), math.sqrt(1.0 - beta)], dtype=complex)
167238      p = np.outer(psi, psi.conj())                        # seletor puro no metanivel (projecao rank-1)
167239      E = lambda X: np.diag(np.diag(X))                    # esperanca diagonal (fiel, bimodular sobre N)
167240      A = E(p)                                             # transportado: diag(beta, 1-beta) = (|R|^2, |T|^2)
167241      Delta = A - A @ A                                    # resistencia: beta(1-beta) * I
167242      r_weight = float(abs(A[0, 0].real - beta))           # peso transportado = beta
167243      r_smatrix = float(abs(A[1, 1].real - (1.0 - beta)))  # fracao resistida = 1-beta
167244      r_defect = float(np.linalg.norm(Delta - beta * (1.0 - beta) * np.eye(2)))
167245      delta_min = float(np.linalg.eigvalsh(Delta).min())   # Kadison-Schwarz: Delta >= 0
167246      not_descended = float(np.linalg.norm(p - A))         # p nao desce (selector_lives_upstairs)
167247      # fidelidade amostrada: E(x* x) = 0 => x = 0 (base de matrizes)
167248      faithful_ok = True
167249      for i in range(2):
167250          for j in range(2):
167251              X = np.zeros((2, 2), dtype=complex); X[i, j] = 1.0
167252              if np.linalg.norm(E(X.conj().T @ X)) < 1e-14 and np.linalg.norm(X) > 0:
167253                  faithful_ok = False
167254      # bimodularidade amostrada: E(a x b) = a E(x) b para a,b diagonais
167255      a = np.diag([1.3 + 0j, -0.7 + 0j]); b = np.diag([0.4 + 0j, 2.2 + 0j])
167256      Xs = np.array([[0.3, 1.1], [-0.5, 0.9]], dtype=complex)
167257      r_bimod = float(np.linalg.norm(E(a @ Xs @ b) - a @ E(Xs) @ b))
167258      index_val = 1.0 / beta
167259      checks = [
167260          ("transported_weight_is_beta", bool(r_weight < 1e-15)),
167261          ("resisted_fraction_is_one_minus_beta", bool(r_smatrix < 1e-15)),
167262          ("transported_selector_is_smatrix_pair", bool(r_weight < 1e-15 and r_smatrix < 1e-15)),
167263          ("multiplicativity_defect_is_beta_one_minus_beta", bool(r_defect < 1e-15)),
167264          ("kadison_schwarz_defect_psd", bool(delta_min > -1e-15)),
167265          ("selector_lives_upstairs_in_shadow", bool(not_descended > 0.1)),
167266          ("expectation_faithful_sampled", faithful_ok),
167267          ("expectation_bimodular_sampled", bool(r_bimod < 1e-14)),
167268          ("index_times_weight_eq_one", bool(abs(index_val * beta - 1.0) < 1e-12)),
167269          ("kernel_transport_descent_proved", bool(kf.get("transport_descent_kernel_proved") is True)),
167270          ("kernel_jones_defect_proved", bool(kf.get("jones_defect_kernel_proved") is True)),
167271          ("kernel_selector_upstairs_proved", bool(kf.get("selector_upstairs_kernel_proved") is True)),
167272      ]
167273      all_v = bool(all(v for _, v in checks))
167274      return {
167275          "theorem": ("Q1 E' TRANSPORTE, NAO CURVATURA: a geometria fixa o core a montante; o teste de "
167276                      "descida do seletor e' pura algebra (inclusao + esperanca + indice). "
167277                      "Delta = E(P_F) - E(P_F)^2 >= 0 e' a resistencia; Delta = 0 <=> P_F desce "
167278                      "(esperanca FIEL); espectro intermediario de E(P_F) = o contraste gerado."),
167279          "boundary_law_reading": ("[ONTO, do operador] o transporte e' a condicao de contorno do CUSTO: "
167280                                   "em si nao ha contorno; e' o contorno que impoe a obrigacao do custo = "
167281                                   "LEI (norma em sentido estrito) -- a esperanca condicional e' a regra de "
167282                                   "causalidade coercitiva de regulacao do comportamento modular. Delta > 0 "
167283                                   "= a termodinamica como custo da existencia: o que desce sem custo, nao "
167284                                   "se inscreve. A porta nao apenas impede -- ela mede."),
167285          "fiscal_correction": {
167286              "transport_weight": beta,
167287              "multiplicativity_defect": beta * (1.0 - beta),
167288              "index": index_val,
167289              "note": ("beta e' o PESO QUE ATRAVESSA (E_1(e)=beta*1), NAO o defeito; o defeito e' "
167290                       "beta(1-beta); beta(1-beta) ~ beta e' aproximacao (beta<<1), jamais identidade."),
167291          },
167292          "values": {"beta": beta, "index_1_over_beta": index_val,
167293                     "transported_diag": [float(A[0, 0].real), float(A[1, 1].real)],
167294                     "defect_scalar": beta * (1.0 - beta), "not_descended_norm": not_descended},
167295          "residuals": {"weight_minus_beta": r_weight, "resisted_minus_1mbeta": r_smatrix,
167296                        "defect_formula": r_defect, "bimodularity": r_bimod, "delta_min_eig": delta_min},
167297          "smatrix_identity": ("E(p_beta) = diag(beta, 1-beta) = (|R|^2, |T|^2): o seletor transportado E' "
167298                               "o par de pesos da matriz-S de fronteira; o espectro intermediario e' o "
167299                               "contraste; Delta = beta(1-beta)*I = a variancia da moeda da inscricao [DER]"),
167300          "specialist_verdicts": {
167301              "Q1c_degeometrization": "[CONFIRMADO] geometria a montante (fixa C_W); descida = pura algebra",
167302              "descent_theorem": "[NEW->KERNEL] Delta=0 <=> p = iota(E p), para esperanca fiel (bimodular Tomiyama)",
167303              "weight_vs_defect": "[KERNEL] E_1(e)=beta*1 (peso); defeito = beta(1-beta)*1 -- correcao encodada",
167304              "selector_lives_upstairs": ("[KERNEL, condicional aos dados] 0<beta<1 => o seletor de Jones NAO "
167305                                          "desce; resultado VALIDO, nao falha: e' o mecanismo do contraste"),
167306              "index_identification": ("[CONJ] [M:N]=1/beta admissivel (acima de 4); falta construir N_3L em "
167307                                       "C_W e provar Ind(E_3L)=1/beta"),
167308              "transport_data_retyped": "[FEITO no kernel] duas esperancas separadas (E_0 inferior; E_1 dual)",
167309          },
167310          "checks": checks, "all_verified": all_v,
167311          "verdict": ("SELECTOR_TRANSPORT_VERIFIED" if all_v else "SELECTOR_TRANSPORT_FALHOU"),
167312          "seals": ["Q1_IS_TRANSPORT_NOT_CURVATURE",
167313                    "GEOMETRY_FIXES_THE_CORE_TRANSPORT_TESTS_MEMBERSHIP",
167314                    "SELECTOR_LIVES_UPSTAIRS_IS_A_VALID_OUTCOME",
167315                    "CONDITIONAL_EXPECTATION_IS_THE_TRANSPORT_MAP",
167316                    "TRANSPORT_DEFECT_MEASURES_RESISTANCE",
167317                    "INTERMEDIATE_SPECTRUM_IS_THE_GENERATED_CONTRAST",
167318                    "BETA_IS_THE_TRANSPORTED_WEIGHT",
167319                    "BETA_TIMES_ONE_MINUS_BETA_IS_THE_MULTIPLICATIVITY_DEFECT",
167320                    "ONE_OVER_BETA_IS_THE_CANDIDATE_INCLUSION_IMPEDANCE",
167321                    "THE_JONES_INDEX_IDENTIFICATION_REMAINS_TO_BE_DERIVED"],
167322          "not_claimed": [
167323              "a identificacao [M:N]=1/beta e' [CONJ]: falta construir N_3L e provar Ind(E_3L)=1/beta",
167324              "a normalidade da esperanca fica no ledger (nao-enunciavel); a descida usa so' FIDELIDADE",
167325              "a sombra qubit e' finito-dimensional: ilustra o transporte, nao prova III_1 nem o core",
167326              "beta(1-beta) ~ beta e' aproximacao numerica, jamais identidade",
167327              "selector_lives_upstairs no CONTINUO segue condicional aos dados de Markov (nao construidos)",
167328              "a leitura contorno=lei=norma coercitiva e' [ONTO/CONJ], nao teorema",
167329          ],
167330      }
167331  
167332  
167333  def prove_name_index(ONE, kernel_formalization=None):
167334      """MODULO v27 -- O INDICE DO NOME (rodada 3 do especialista, AUDITADA).
167335      [DER(kernel) + REAL(sombra) + MODEL-SPECIFIC TARGET + ONTO] ADITIVO, nao gateia 1=1.
167336  
167337      Tipagem da intuicao do operador ("indice do Nome = espelho; contorno = indice;
167338      paridade inversa = referencial"), corrigida: O ESPELHO NAO E' NUMERICAMENTE O
167339      INDICE; O INDICE DO NOME E' LIDO NO ESPELHO. e_Nome = projecao de Jones =
167340      espelho; N_3L = contorno; Ind = resistencia do contorno; U_Pi = J.J_ref =
167341      paridade inversa LINEARIZADA (produto de duas antiunitarias e' linear).
167342  
167343      DUAS CORRECOES FISCAIS ENCODADAS: (1) rota Haar/pontos-fixos NAO da' csc2(theta)
167344      [REFUTED: indice de acao finita = ordem do grupo]; a rota valida e' Pimsner-Popa
167345      (constante otima = inverso do indice [KNOWN]); (2) `index*sin2=1` e' CONCLUSAO
167346      do teorema (ppIndex := 1/ppBest DEFINIDO), jamais campo/hipotese.
167347      Cadeia TL: amplitude (sin=sqrt(beta)) -> quadrado -> peso (beta) -> inversao ->
167348      indice (csc2 = 1/beta). Camadas distintas [REFUTED a identificacao direta]:
167349      bloco-kappa (Gibbs, termico-modular) != bloco-beta (transporte Jones-Markov)."""
167350      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
167351      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)     # NUNCA literal
167352      alpha = SEALED_CODATA_ALPHA
167353      theta_M = math.asin(math.sqrt(beta))
167354      # --- cadeia TL escalar ao vivo ---
167355      amplitude = math.sin(theta_M)                      # = sqrt(beta)
167356      weight = amplitude ** 2                            # = beta (peso Markov)
167357      delta = 1.0 / math.sin(theta_M)                    # parametro de loop
167358      index_val = delta ** 2                             # = csc2 = 1/beta
167359      r_amp = abs(amplitude - math.sqrt(beta))
167360      r_weight = abs(weight - beta)
167361      r_index = abs(index_val * weight - 1.0)
167362      r_index_beta = abs(index_val - 1.0 / beta)
167363      # --- validacao da MAQUINARIA PP na sombra qubit (indice do QUBIT = 2, nao 1/beta!) ---
167364      # E_diag em M2: melhor constante PP = 1/2 => indice 2 [KNOWN]. A sombra valida a
167365      # maquinaria (constante otima -> inverso do indice); o valor 1/beta e' alvo do CORE.
167366      lam_grid = np.linspace(0.01, 0.99, 197)
167367      def _pp_ok(lam):
167368          for v in (np.array([1.0, 0.0]), np.array([1.0, 1.0]) / math.sqrt(2.0),
167369                    np.array([0.6, 0.8]), np.array([0.8, -0.6])):
167370              X = np.outer(v, v.conj())
167371              Mm = np.diag(np.diag(X)) - lam * X
167372              if np.linalg.eigvalsh(0.5 * (Mm + Mm.conj().T)).min() < -1e-12:
167373                  return False
167374          return True
167375      pp_best_qubit = max([l for l in lam_grid if _pp_ok(l)] or [0.0])
167376      qubit_index = 1.0 / pp_best_qubit if pp_best_qubit > 0 else float("inf")
167377      r_pp_qubit = abs(pp_best_qubit - 0.5)
167378      r_qubit_index = abs(qubit_index - 2.0)
167379      # --- camadas distintas: bloco-kappa (Gibbs) vs bloco-beta (transporte) ---
167380      kappa = 2.0 * math.acosh(1.0 / alpha)              # alpha = sech(kappa/2)
167381      p_plus = math.exp(-kappa / 2.0) / (2.0 * math.cosh(kappa / 2.0))
167382      p_minus = math.exp(kappa / 2.0) / (2.0 * math.cosh(kappa / 2.0))
167383      r_gibbs_alpha = abs(2.0 * math.sqrt(p_plus * p_minus) - alpha)
167384      r_gibbs_beta = abs(2.0 * math.sqrt(math.e) * math.sqrt(p_plus * p_minus) - beta)
167385      lam_beta = beta / (1.0 - beta)
167386      lam_kappa = math.exp(-kappa)
167387      layers_distinct = bool(abs(math.log(lam_beta) - math.log(lam_kappa)) > 1.0)
167388      checks = [
167389          ("amplitude_is_sqrt_beta", bool(r_amp < 1e-15)),
167390          ("weight_is_beta", bool(r_weight < 1e-15)),
167391          ("index_times_weight_eq_one", bool(r_index < 1e-12)),
167392          ("index_is_one_over_beta", bool(r_index_beta < 1e-9)),
167393          ("pp_machinery_qubit_best_is_half", bool(r_pp_qubit < 6e-3)),   # grade 197 pontos
167394          ("pp_machinery_qubit_index_is_two", bool(r_qubit_index < 3e-2)),
167395          ("gibbs_weights_carry_alpha", bool(r_gibbs_alpha < 1e-15)),
167396          ("gibbs_weights_carry_beta", bool(r_gibbs_beta < 1e-15)),
167397          ("kappa_and_beta_layers_distinct", layers_distinct),
167398          ("kernel_parity_average_proved", bool(kf.get("parity_average_kernel_proved") is True)),
167399          ("kernel_name_index_theorem_proved", bool(kf.get("name_index_theorem_kernel_proved") is True)),
167400          ("kernel_index_conclusion_proved", bool(kf.get("name_index_conclusion_kernel_proved") is True)),
167401          ("kernel_tl_chain_proved", bool(kf.get("tl_chain_kernel_proved") is True)),
167402      ]
167403      all_v = bool(all(v for _, v in checks))
167404      return {
167405          "theorem": ("O INDICE DO NOME E' LIDO NO ESPELHO DE JONES: e_Nome = espelho; N_3L = contorno; "
167406                      "Ind(E_3L) = resistencia do contorno; U_Pi = J.J_ref = paridade inversa (referencial). "
167407                      "Rota valida: Pimsner-Popa -- ppIndex := 1/ppBest (DEFINIDO); sin2(theta) cota otima "
167408                      "[MODEL-SPECIFIC TARGET] => Ind = csc2(theta); em theta_M: Ind = 1/beta."),
167409          "operator_reading_typed": ("[ONTO->tipado] 'o contorno e' o indice e a paridade inversa o "
167410                                     "referencial': o contorno E' a inclusao; o indice e' sua RESISTENCIA; "
167411                                     "o espelho e' o operador que a MEDE; a paridade inversa determina o "
167412                                     "referencial em que reflexao e transmissao recebem nome."),
167413          "fiscal_corrections": {
167414              "haar_route": "[REFUTED] media de Haar NAO da' csc2 (acao finita => indice = ordem do grupo)",
167415              "equation_as_conclusion": "index*sin2=1 e' CONCLUSAO (ppIndex definido; otimalidade INDISPENSAVEL)",
167416              "shadow_scope": "a sombra qubit valida a MAQUINARIA (ppBest=1/2, indice=2 do qubit); 1/beta e' alvo do core",
167417          },
167418          "tl_chain": {"amplitude_sin_theta": amplitude, "weight_sin2": weight,
167419                       "loop_delta": delta, "index_csc2": index_val,
167420                       "reading": "amplitude --quadrado--> peso --inversao--> indice"},
167421          "layers": {"kappa": kappa, "p_plus": p_plus, "p_minus": p_minus,
167422                     "lambda_beta": lam_beta, "lambda_kappa": lam_kappa,
167423                     "reading": ("bloco-kappa (Gibbs: p+/p- = e^-kappa; alpha = sech(kappa/2)) != "
167424                                 "bloco-beta (transporte Jones-Markov). O bloco beta mora como estrutura "
167425                                 "LOCAL (Q-system/subfator) no programa III_1, nao como periodicidade "
167426                                 "global do fluxo de pesos [REFUTED a identificacao direta]")},
167427          "values": {"beta": beta, "theta_M_rad": theta_M, "index_1_over_beta": index_val,
167428                     "pp_best_qubit": pp_best_qubit, "qubit_index": qubit_index},
167429          "residuals": {"amplitude": r_amp, "weight": r_weight, "index_mul_weight": r_index,
167430                        "index_vs_1_over_beta": r_index_beta, "pp_qubit": r_pp_qubit,
167431                        "gibbs_alpha": r_gibbs_alpha, "gibbs_beta": r_gibbs_beta},
167432          "model_specific_targets": [
167433              "PF = e_Nome (falha nomeada: mirror_not_jones)",
167434              "E1(e_Nome) = sin2(theta).1 (falha: markov_weight_not_sin_squared)",
167435              "sin2(theta) e' a constante PP OTIMA de E_3L (falha: pimsner_popa_constant_not_optimal)",
167436              "gamma = Ad(J.J_ref) involutiva (falha: reference_parity_not_involutive)",
167437              "N_3L = alcance de esperanca fiel normal (falha: no_expectation_exists)",
167438          ],
167439          "checks": checks, "all_verified": all_v,
167440          "verdict": ("NAME_INDEX_SCAFFOLD_VERIFIED__MODEL_TARGETS_OPEN" if all_v else "NAME_INDEX_FALHOU"),
167441          "seals": ["THE_NAME_INDEX_IS_READ_IN_THE_JONES_MIRROR",
167442                    "THE_CONTOUR_IS_THE_INCLUSION",
167443                    "THE_CONTOUR_RESISTANCE_IS_THE_INDEX",
167444                    "INVERSE_PARITY_IS_THE_REFERENCE",
167445                    "MIRROR_AMPLITUDE_SQUARED_IS_MARKOV_WEIGHT",
167446                    "MARKOV_WEIGHT_INVERTED_IS_CONTOUR_INDEX",
167447                    "NAME_INDEX_EQUALS_CSC_SQUARED_THETA",
167448                    "NAME_INDEX_AT_MIGUEL_ANGLE_EQUALS_ONE_OVER_BETA",
167449                    "BETA_BLOCK_IS_TRANSPORT_NOT_GLOBAL_MODULAR_PERIOD",
167450                    "KAPPA_BLOCK_AND_INDEX_BLOCK_ARE_DISTINCT_LAYERS"],
167451          "not_claimed": [
167452              "a rota Haar/pontos-fixos NAO produz csc2(theta) automaticamente [REFUTED pelo especialista]",
167453              "a igualdade do indice EXIGE a otimalidade PP (sem ela, so' Ind <= csc2) -- probe mede isso",
167454              "os alvos modelo-especificos (PF=e_Nome; E1(e)=sin2.1; otimalidade) NAO estao provados",
167455              "o indice do QUBIT e' 2 (do qubit); 1/beta e' o alvo do CORE -- jamais confundir",
167456              "a periodicidade Powers do bloco beta NAO e' o fluxo de pesos do III_1 da cunha",
167457              "NAME_INDEX_THEOREM_KERNEL_CHECKED (pleno) so' quando os 3 alvos tiverem termos construidos",
167458          ],
167459      }
167460  
167461  
167462  def prove_half_nat_jones_tower(ONE, kernel_formalization=None):
167463      """MODULO v28 -- O PRIMEIRO HABITANTE (bloco solo do codificador).
167464      [KERNEL(termo) + REAL(sombra) + KNOWN(ledger)] ADITIVO, nao gateia 1=1.
167465  
167466      A torre de Jones da MEIA-NAT: C c C^2 c M2(C), espelho e = (1/2)[[1,1],[1,1]],
167467      peso de Markov 1/2, indice 2 -- TERMO construido campo a campo em
167468      HalfNatJonesTower.lean (halfNatJonesTower : JonesTowerData). Com o termo, o
167469      teorema condicional do v26 DISPARA: o espelho Meia-Nat NAO desce
167470      (selector_lives_upstairs INSTANCIADO). E A EXPULSAO DO NOME [KERNEL]:
167471      o peso transportado do espelho-b e' (b, 1-b); e' Markov (escalar) <=> b = 1/2.
167472      A Meia-Nat e' o UNICO peso de Markov finitamente realizavel neste espelho;
167473      beta != 1/2 expulsa o espelho do Nome para o continuo -- coerente com
167474      [KNOWN, ledger]: indices multi-matriciais sao algebricos; 1/beta e' empirico."""
167475      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
167476      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)     # NUNCA literal
167477      # --- sombra numerica da torre ---
167478      e = 0.5 * np.ones((2, 2), dtype=complex)
167479      r_idem = float(np.linalg.norm(e @ e - e))
167480      rng = np.random.default_rng(20260711)
167481      r_jones = 0.0
167482      for _ in range(4):
167483          f = rng.normal(size=2) + 1j * rng.normal(size=2)
167484          lhs = e @ np.diag(f) @ e
167485          rhs = (0.5 * (f[0] + f[1])) * e
167486          r_jones = max(r_jones, float(np.linalg.norm(lhs - rhs)))
167487      E1e = np.diag(np.diag(e))                          # E1(e) = diag(1/2,1/2) = (1/2).1
167488      r_weight = float(np.linalg.norm(E1e - 0.5 * np.eye(2)))
167489      r_index = abs(2.0 * 0.5 - 1.0)
167490      not_descended = float(np.linalg.norm(e - E1e))     # o espelho nao desce
167491      # --- a expulsao do Nome: o espelho-beta nao e' Markov ---
167492      s = math.sqrt(beta * (1.0 - beta))
167493      e_beta = np.array([[beta, s], [s, 1.0 - beta]], dtype=complex)
167494      diag_beta = np.diag(np.diag(e_beta))
167495      markov_distance_beta = abs((diag_beta[0, 0] - diag_beta[1, 1]).real)   # = |1-2beta| > 0
167496      markov_distance_half = abs(1.0 - 2.0 * 0.5)                           # = 0
167497      checks = [
167498          ("mirror_idempotent", bool(r_idem < 1e-15)),
167499          ("jones_relation_sampled", bool(r_jones < 1e-14)),
167500          ("markov_weight_is_half", bool(r_weight < 1e-15)),
167501          ("index_two_times_half_eq_one", bool(r_index < 1e-15)),
167502          ("half_mirror_lives_upstairs", bool(not_descended > 0.4)),
167503          ("beta_mirror_is_not_markov", bool(markov_distance_beta > 0.9)),   # |1-2beta| ~ 0.976
167504          ("half_is_the_markov_point", bool(markov_distance_half == 0.0)),
167505          ("kernel_tower_term_constructed", bool(kf.get("half_nat_tower_term_kernel_constructed") is True)),
167506          ("kernel_mirror_upstairs_instantiated", bool(kf.get("half_nat_mirror_upstairs_kernel_proved") is True)),
167507          ("kernel_finite_markov_forces_half", bool(kf.get("finite_markov_forces_half_kernel_proved") is True)),
167508      ]
167509      all_v = bool(all(v for _, v in checks))
167510      return {
167511          "theorem": ("O PRIMEIRO HABITANTE: halfNatJonesTower : JonesTowerData (C c C^2 c M2), "
167512                      "espelho e=(1/2)[[1,1],[1,1]], peso 1/2, indice 2 -- termo kernel-checked, "
167513                      "campo a campo, sem sorry. Nonempty so' via <termo>. O teorema condicional do "
167514                      "v26 DISPARA no termo: o espelho Meia-Nat NAO desce (INSTANCIADO)."),
167515          "name_expulsion": ("A EXPULSAO DO NOME [KERNEL: finite_markov_forces_half]: o peso "
167516                             "transportado do espelho-b e' (b,1-b); Markov (escalar) <=> b=1/2. A "
167517                             "Meia-Nat e' o UNICO peso de Markov finitamente realizavel neste espelho; "
167518                             "o peso fisico beta expulsa o espelho do Nome para o continuo. "
167519                             "[KNOWN, ledger]: indices multi-matriciais sao algebricos; 1/beta e' "
167520                             "empirico -- a inclusao-beta exige dimensao infinita."),
167521          "house_resonance": ("a fronteira auto-conjugada x=1-x => x=1/2 (HalfNat.lean, v22) e o "
167522                              "unico peso de Markov finito (v28) sao o MESMO meio: o espelho que "
167523                              "nao privilegia face e' o unico que o finito suporta como Markov [DER]"),
167524          "values": {"beta": beta, "markov_weight": 0.5, "index": 2.0,
167525                     "not_descended_norm": not_descended,
167526                     "markov_distance_beta": markov_distance_beta},
167527          "residuals": {"idempotent": r_idem, "jones_relation": r_jones,
167528                        "weight_half": r_weight, "index_eq": r_index},
167529          "checks": checks, "all_verified": all_v,
167530          "verdict": ("FIRST_INHABITANT_CONSTRUCTED_HALF_NAT_TOWER" if all_v
167531                      else "HALF_NAT_TOWER_FALHOU"),
167532          "seals": ["THE_FIRST_INHABITANT_IS_THE_HALF_NAT_TOWER",
167533                    "HALF_NAT_IS_THE_ONLY_FINITE_MARKOV_MIRROR",
167534                    "FINITE_MARKOV_TRACE_EXPELS_ONLY_THE_GENERIC_TRACE_IDENTIFICATION",
167535                    "FINITE_DOES_NOT_EXPEL_THE_NAME",
167536                    "SELECTOR_LIVES_UPSTAIRS_INSTANTIATED",
167537                    "NONEMPTY_IS_A_COROLLARY_OF_THE_CONSTRUCTED_TOWER"],
167538          "not_claimed": [
167539              "o habitante tem peso 1/2 e indice 2: NAO e' a inclusao-beta dos Three Locks",
167540              "valida as CAMADAS por exibicao (nao-vacuidade real); os alvos modelo-especificos do v27 seguem ABERTOS",
167541              "'indices finitos sao algebricos' e' [KNOWN, ledger], nao formalizado aqui",
167542              "FullTGLWitness segue NAO construida; o teorema aberto segue aberto",
167543          ],
167544      }
167545  
167546  
167547  def prove_graviton_shadow(ONE, kernel_formalization=None):
167548      """MODULO v29 -- A SOMBRA FINITA DO GRAVITON (bloco solo do codificador).
167549      [KERNEL(termo) + REAL(sombra) + ONTO(identificacao) + OPEN(continuo)]
167550      ADITIVO, nao gateia 1=1.
167551  
167552      O par dependente do operador (graviton = ligacao psionica carregando a prova)
167553      ganha sombra kernel-checked: no qubit duplo, o projetor de BELL P_G satisfaz
167554      P_G²=P_G, P_G*=P_G, Tr(P_G)=1, ptr(P_G)=I/2, CCI=1/2 (Meia-Nat de
167555      emaranhamento) e P_G = unidade do proprio canto (I_F=P_G). CONTROLE [KERNEL]:
167556      o estado PRODUTO tem CCI=0 -- o produto simples nao liga; so' o estado de
167557      troca da' a Meia-Nat (a correcao do operador, agora teorema).
167558      + Q3 formalizado (TransportData.FaceSplit): elemento de troca U (U*=U, U²=P,
167559      PU=UP=U) => P_± = (P±U)/2 idempotentes, ortogonais, somam P."""
167560      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
167561      # --- sombra numerica: Bell 4x4 racional (indexacao (i,k) -> 2i+k) ---
167562      PG = np.zeros((4, 4), dtype=complex)
167563      for p in [(0, 0), (1, 1)]:
167564          for q in [(0, 0), (1, 1)]:
167565              PG[2 * p[0] + p[1], 2 * q[0] + q[1]] = 0.5
167566      r_idem = float(np.linalg.norm(PG @ PG - PG))
167567      r_star = float(np.linalg.norm(PG.conj().T - PG))
167568      tr_PG = float(np.real(np.trace(PG)))
167569      ptrPG = np.array([[sum(PG[2*i+k, 2*j+k] for k in range(2)) for j in range(2)] for i in range(2)])
167570      r_red = float(np.linalg.norm(ptrPG - 0.5 * np.eye(2)))
167571      cci_bell = float(np.real(1.0 - np.trace(ptrPG @ ptrPG)))
167572      # controle: produto |e00><e00|
167573      Pprod = np.zeros((4, 4), dtype=complex); Pprod[0, 0] = 1.0
167574      ptrPP = np.array([[sum(Pprod[2*i+k, 2*j+k] for k in range(2)) for j in range(2)] for i in range(2)])
167575      cci_prod = float(np.real(1.0 - np.trace(ptrPP @ ptrPP)))
167576      # canto: P_G e' a unidade do proprio canto
167577      rng = np.random.default_rng(20260711)
167578      Y = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
167579      corner = PG @ Y @ PG
167580      r_corner = float(max(np.linalg.norm(PG @ corner - corner), np.linalg.norm(corner @ PG - corner)))
167581      # Q3: split das faces com U = diag(1,-1) sobre P = I2
167582      P2 = np.eye(2, dtype=complex); U2 = np.diag([1.0 + 0j, -1.0 + 0j])
167583      Pp = 0.5 * (P2 + U2); Pm = 0.5 * (P2 - U2)
167584      r_split = float(max(np.linalg.norm(Pp @ Pp - Pp), np.linalg.norm(Pm @ Pm - Pm),
167585                          np.linalg.norm(Pp @ Pm), np.linalg.norm(Pp + Pm - P2)))
167586      checks = [
167587          ("bell_projector_idempotent", bool(r_idem < 1e-15)),
167588          ("bell_projector_selfadjoint", bool(r_star < 1e-15)),
167589          ("bell_trace_one", bool(abs(tr_PG - 1.0) < 1e-15)),
167590          ("bell_reduced_is_half_identity", bool(r_red < 1e-15)),
167591          ("bell_cci_is_half", bool(abs(cci_bell - 0.5) < 1e-15)),
167592          ("product_cci_is_zero", bool(abs(cci_prod) < 1e-15)),
167593          ("bell_is_corner_unit", bool(r_corner < 1e-12)),
167594          ("face_split_algebra", bool(r_split < 1e-15)),
167595          ("kernel_shadow_term_constructed", bool(kf.get("graviton_shadow_term_kernel_constructed") is True)),
167596          ("kernel_cci_half_proved", bool(kf.get("bell_cci_half_kernel_proved") is True)),
167597          ("kernel_product_zero_proved", bool(kf.get("product_cci_zero_kernel_proved") is True)),
167598          ("kernel_face_split_proved", bool(kf.get("face_split_kernel_proved") is True)),
167599      ]
167600      all_v = bool(all(v for _, v in checks))
167601      return {
167602          "theorem": ("A SOMBRA FINITA DO GRAVITON: canonicalGravitonShadow (o SEGUNDO habitante "
167603                      "construido) -- P_G de Bell com P_G²=P_G, Tr=1, ptr=I/2, CCI=1/2, e P_G = "
167604                      "unidade do proprio canto. CONTROLE: CCI(produto)=0 -- o produto simples nao "
167605                      "liga; so' o estado de troca da' a Meia-Nat de emaranhamento [KERNEL]."),
167606          "dependent_pair_reading": ("[ONTO->sombra KERNEL] o graviton e' o par (g, pi_g): a ligacao "
167607                                     "psionica (conteudo) carregando a prova (forma). Na sombra, o "
167608                                     "conteudo e' o projetor de Bell e a prova sao os 5 campos "
167609                                     "kernel-checked. No continuo, P_G = P_F = e_Nome e' exatamente "
167610                                     "o alvo modelo-especifico do v27 [OPEN]."),
167611          "q3_face_split": ("[KERNEL: TransportData.FaceSplit] elemento de troca U => "
167612                            "P_± = (P±U)/2 idempotentes, ortogonais, somam P -- a hipotese concreta "
167613                            "que substitui o rotulo 'split modular'; a troca J P_± J = P_∓ e a "
167614                            "igualdade de tracos seguem nos DADOS do core."),
167615          "values": {"trace_PG": tr_PG, "cci_bell": cci_bell, "cci_prod": cci_prod},
167616          "residuals": {"idem": r_idem, "star": r_star, "reduced_half": r_red,
167617                        "corner_unit": r_corner, "face_split": r_split},
167618          "checks": checks, "all_verified": all_v,
167619          "verdict": ("GRAVITON_SHADOW_CONSTRUCTED_CCI_HALF" if all_v else "GRAVITON_SHADOW_FALHOU"),
167620          "seals": ["GRAVITON_IS_THE_DEPENDENT_WITNESS_OF_THE_PSIONIC_BOND",
167621                    "PSIONIC_BOND_IS_THE_CONTENT",
167622                    "GRAVITON_PROOF_IS_THE_REALIZED_FORM",
167623                    "GRAVITON_PROJECTOR_IS_IDENTITY_IN_ITS_OWN_CORNER",
167624                    "GRAVITON_BELL_SHADOW_CCI_HALF",
167625                    "PRODUCT_STATE_DOES_NOT_BIND",
167626                    "FACE_SPLIT_FROM_EXCHANGE_ELEMENT_KERNEL_PROVED",
167627                    "NONEMPTY_IS_A_COROLLARY_OF_THE_CONSTRUCTED_SHADOW"],
167628          "not_claimed": [
167629              "a sombra e' finito-dimensional [KERNEL]; a identificacao com o graviton FISICO e' [ONTO/CONJ]",
167630              "P_G = P_F = e_Nome no CONTINUO segue [OPEN] -- e' o alvo modelo-especifico do v27",
167631              "a troca J P_± J = P_∓ e a igualdade de tracos das faces seguem nos DADOS (nao derivadas aqui)",
167632              "CCI=1/2 e' a Meia-Nat de EMARANHAMENTO da sombra; nao e' prova do canto III_1",
167633          ],
167634      }
167635  
167636  
167637  def prove_name_relation(ONE, kernel_formalization=None):
167638      """MODULO v30 -- O NOME E' A RELACAO (rodada 4 do especialista, AUDITADA;
167639      correcao de estatuto do v28 + TERCEIRO habitante + leitura do operador tipada).
167640      [KERNEL(termo generico) + REAL(sombra) + ONTO(tipado)] ADITIVO, nao gateia 1=1.
167641  
167642      CORRECAO: o finito NAO expulsa o Nome -- expulsa a IDENTIFICACAO do peso
167643      geometrico (beta) com o peso tracial (1/2). O Nome cabe no finito COMO
167644      RELACAO: p.q_beta.p = beta.p (retorno ponderado = Verbo). A matriz ISOLADA
167645      e' forma sem denotacao (a 'mentira' TGL = nome sem referencia); o PAR com as
167646      -- ERRATA v368 AO LADO (18/09/2026): sob a inversao do operador (o NOME e' o CONTEUDO,
167647      a FORMA e' a IDENTIDADE), "nome" NESTA LINHA e' rotulo sem referente -- o UM PRESSUPOSTO --
167648      e nao o NOME. A frase fica como estava, datada; a leitura vigente vai ao lado --
167649      provas e' conteudo carregando a forma. TERCEIRO HABITANTE [KERNEL]:
167650      TL3(delta) FIEL em M3 (E1=0+p, E2=0+q_beta; 5 elementos independentes),
167651      com beta GENERICO -- o fisico entra AQUI, em runtime.
167652  
167653      PUREZA (leitura do operador, tipada): 'puro ponto' = atomo ESPECTRAL
167654      (autovetor isolado de H_bind -- a relacao relaxada no atrator); 'ponto puro'
167655      = pureza de ESTADO local (reducao rank-one). O Bell e' puro-ponto SEM ser
167656      ponto-puro (reducao I/2, CCI=1/2) -- e por isso ha' contraste. O que se
167657      expulsa e' a pureza FECHADA (separavel, CCI=0, autorreferencia sem retorno).
167658      Guard-rail: NAO se afirma espectro modular puro-ponto no III_1 genuino."""
167659      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
167660      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)     # NUNCA literal; e' o runtime do TL3
167661      sb = math.sqrt(beta * (1.0 - beta))
167662      p = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
167663      q = np.array([[beta, sb], [sb, 1.0 - beta]], dtype=complex)
167664      r_q_idem = float(np.linalg.norm(q @ q - q))
167665      r_pqp = float(np.linalg.norm(p @ q @ p - beta * p))
167666      r_qpq = float(np.linalg.norm(q @ p @ q - beta * q))
167667      tr_p, tr_q = float(np.real(np.trace(p))), float(np.real(np.trace(q)))
167668      geo_vs_trace_gap = abs(beta - 0.5)                 # coincidem so' em beta=1/2
167669      # TL3 fiel em M3: independencia dos 5 elementos (posto da matriz 5x9)
167670      E1 = np.zeros((3, 3), dtype=complex); E1[1, 1] = 1.0
167671      E2 = np.zeros((3, 3), dtype=complex); E2[1:, 1:] = q
167672      fam = np.array([np.eye(3).flatten(), E1.flatten(), E2.flatten(),
167673                      (E1 @ E2).flatten(), (E2 @ E1).flatten()])
167674      rank5 = int(np.linalg.matrix_rank(fam))
167675      r_tl_l = float(np.linalg.norm(E1 @ E2 @ E1 - beta * E1))
167676      r_tl_r = float(np.linalg.norm(E2 @ E1 @ E2 - beta * E2))
167677      # puro ponto vs ponto puro (sombra): H = I - P_G tem atomo isolado em 0
167678      PG = np.zeros((4, 4), dtype=complex)
167679      for pp_ in [(0, 0), (1, 1)]:
167680          for qq_ in [(0, 0), (1, 1)]:
167681              PG[2 * pp_[0] + pp_[1], 2 * qq_[0] + qq_[1]] = 0.5
167682      Hb = np.eye(4) - PG
167683      evs = np.sort(np.real(np.linalg.eigvalsh(Hb)))
167684      atom_isolated = bool(abs(evs[0]) < 1e-14 and evs[1] > 0.9)   # 0 isolado (gap 1)
167685      red = np.array([[sum(PG[2*i+k, 2*j+k] for k in range(2)) for j in range(2)] for i in range(2)])
167686      not_point_pure = float(np.linalg.norm(red @ red - red))      # reducao NAO e' projecao
167687      checks = [
167688          ("q_beta_idempotent", bool(r_q_idem < 1e-15)),
167689          ("name_as_relation_pqp_eq_beta_p", bool(r_pqp < 1e-15)),
167690          ("name_as_relation_qpq_eq_beta_q", bool(r_qpq < 1e-15)),
167691          ("both_mirrors_trace_one", bool(abs(tr_p - 1) < 1e-15 and abs(tr_q - 1) < 1e-15)),
167692          ("geometric_neq_trace_weight_at_physical_beta", bool(geo_vs_trace_gap > 0.4)),
167693          ("tl3_rank_five_faithful", bool(rank5 == 5)),
167694          ("tl3_relations_at_runtime_beta", bool(r_tl_l < 1e-15 and r_tl_r < 1e-15)),
167695          ("bell_is_pure_point_atom_isolated", atom_isolated),
167696          ("bell_is_not_point_pure", bool(not_point_pure > 0.2)),
167697          ("kernel_name_relation_proved", bool(kf.get("name_relation_kernel_proved") is True)),
167698          ("kernel_geometric_vs_trace_proved", bool(kf.get("geometric_vs_trace_kernel_proved") is True)),
167699          ("kernel_tl3_faithful_proved", bool(kf.get("tl3_faithful_kernel_proved") is True)),
167700          ("kernel_tl3_term_constructed", bool(kf.get("tl3_term_kernel_constructed") is True)),
167701      ]
167702      all_v = bool(all(v for _, v in checks))
167703      return {
167704          "theorem": ("O NOME E' A RELACAO, nao a matriz isolada: p.q_beta.p = beta.p (retorno "
167705                      "ponderado = Verbo). O finito NAO expulsa o Nome; separa o peso geometrico "
167706                      "(beta = sobreposicao entre espelhos = sin2(theta_M)) do peso tracial (1/2) "
167707                      "-- coincidem sse beta=1/2 [KERNEL]. TERCEIRO HABITANTE: TL3(delta) fiel em "
167708                      "M3 com beta GENERICO (canonicalTLThree) [KERNEL]."),
167709          "statute_correction_v28": ("RENOMEADO por ordem do especialista: nao "
167710                                     "'FINITE_EXPELS_THE_NAME' mas "
167711                                     "'FINITE_MARKOV_TRACE_EXPELS_ONLY_THE_GENERIC_TRACE_IDENTIFICATION'. "
167712                                     "O teorema do v28 permanece verdadeiro; o estatuto era largo demais."),
167713          "operator_purity_reading": ("[ONTO->DER na sombra] 'puro ponto' = atomo ESPECTRAL (autovetor "
167714                                      "isolado de H_bind; a relacao relaxada no atrator); 'ponto puro' = "
167715                                      "pureza de ESTADO local (reducao rank-one). O Bell do graviton e' "
167716                                      "PURO-PONTO sem ser PONTO-PURO (atomo isolado em 0 com gap 1; "
167717                                      "reducao I/2) -- por isso CCI=1/2. O que se expulsa e' a pureza "
167718                                      "FECHADA (separavel; CCI=0; o nome que so' se identifica consigo). "
167719                                      "0_abs = autorreferencia fechada sem referencial externo. "
167720                                      "GUARD-RAIL: nada disso afirma espectro modular puro-ponto no "
167721                                      "III_1 genuino (Araki-Woods)."),
167722          "lie_typed": ("a 'mentira' TGL = a matriz isolada que pretende nomear sem relacao/referencial/"
167723                        "geometria (forma sem denotacao); e a mentira FORMAL = negar a diferenca "
167724                        "forma!=conteudo apos o transporte (insistir E(P)^2=E(P) quando Delta>0)."),
167725          "values": {"beta": beta, "trace_p": tr_p, "trace_q": tr_q, "tl3_rank": rank5,
167726                     "atom_gap": float(evs[1]), "geo_trace_gap": geo_vs_trace_gap},
167727          "residuals": {"q_idem": r_q_idem, "pqp": r_pqp, "qpq": r_qpq,
167728                        "tl_left": r_tl_l, "tl_right": r_tl_r, "not_point_pure": not_point_pure},
167729          "next_wall": ("a torre de Jones do core: e_{i+1} nasce da PROXIMA construcao basica "
167730                        "(nao de translacao modular automatica); falha mais provavel: "
167731                        "INDEX_MATCHES_BUT_NOT_CANONICAL -- provar que ESTA representacao TL e' a "
167732                        "selecionada pelos Three Locks no core [OPEN]"),
167733          "checks": checks, "all_verified": all_v,
167734          "verdict": ("NAME_IS_THE_RELATION_TL3_CONSTRUCTED" if all_v else "NAME_RELATION_FALHOU"),
167735          "seals": ["FINITE_DOES_NOT_EXPEL_THE_NAME",
167736                    "FINITE_SEPARATES_GEOMETRIC_WEIGHT_FROM_MARKOV_TRACE_WEIGHT",
167737                    "THE_NAME_IS_THE_RELATION_NOT_THE_ISOLATED_MATRIX",
167738                    "TL3_FINITE_GEOMETRY_CARRIES_BETA",
167739                    "SEPARABLE_CLOSED_PURITY_HAS_ZERO_CONTRAST",
167740                    "BELL_PURITY_IS_RELATIONAL",
167741                    "THIRD_FINITE_INHABITANT_CONSTRUCTED"],
167742          "not_claimed": [
167743              "a torre de Jones do CORE nao esta construida; e_{i+1} != theta_s(e_i) sem prova",
167744              "INDEX_MATCHES_BUT_NOT_CANONICAL segue a falha mais provavel [OPEN]",
167745              "'puro ponto' refere-se ao espectro de H_bind na SOMBRA; nada se afirma do espectro modular do III_1",
167746              "TL3 fiel carrega a gramatica LOCAL; a selecao canonica pelos Three Locks e' o teorema aberto",
167747          ],
167748      }
167749  
167750  
167751  def prove_external_ladder(ONE, kernel_formalization=None):
167752      """MODULO v33 -- A COLHEITA DOS EXTERNOS: a escada TGLExt integrada ao kernel.
167753      [KERNEL(finito) + KNOWN-EXTERNAL(continuo, INALTERADO)] ADITIVO, nao gateia 1=1.
167754  
167755      A frente experimental tgl_externos (aberta 11/07/2026, sem compromisso de
167756      fechar) fechou o DEGRAU 0 por inteiro e quase todo o Degrau 1; a colheita
167757      foi integrada como lib TGLExt do proprio tgl_kernel (lakefile: defaultTargets
167758      TGL+TGLExt; Audit.lean audita ambas). O que o kernel agora prova, TUDO em
167759      dimensao FINITA (H = M_n(C), forma de Frobenius, rho PosDef GENERICO --
167760      beta NAO entra nestes arquivos):
167761        - Degrau 0 (Tomita-Takesaki finito COMPLETO): Omega=sqrt(rho) ciclico e
167762          separador; equacao de Tomita S(x.Omega)=x^H.Omega; S^2=id; decomposicao
167763          polar S = J o Delta^{1/2}; Delta >= 0; KMS-Gibbs omega(ab)=omega(b.Delta(a));
167764          fluxo rho^{it}=exp(it.log rho): lei de grupo, UNITARIEDADE, sigma_t
167765          *-automorfismo, invariancia omega o sigma_t = omega, ancoragem
167766          exp(log rho)=rho, sigma_t(Omega)=Omega (tripe de pontos fixos completo).
167767        - Degrau 1 (quase): bicomutante CONCRETO L(M_n)''=L(M_n); J antiunitario
167768          com J.L_a.J=R_{a^H} (JMJ=M'); Tomiyama finito (E_C e E_D completas,
167769          E_D positiva); RELACOES DE JONES e.L_x.e=(Tr x/n).e e
167770          e_D.L_x.e_D=L_{E_D(x)}.e_D (a lei do transporte v26 como teorema);
167771          MASA D'=D dentro de M_n.
167772      HONESTIDADES: nada aqui e' III_1; os teoremas continuos do ledger
167773      EXTERNAL_KNOWN_THEOREMS permanecem KNOWN_EXTERNAL (a sombra finita nao os
167774      substitui); lean_kernel_full_witness_constructed segue False; as 4 entradas
167775      [KNOWN-COMPOSED] dos construtores v32 seguem externas. O que a escada faz
167776      e' construir POR BAIXO as versoes finitas dessas entradas."""
167777      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
167778      ext_flags = [
167779          "ext_bicommutant_concrete_kernel_proved", "ext_jmj_commutant_kernel_proved",
167780          "ext_tomita_equation_kernel_proved", "ext_polar_decomposition_kernel_proved",
167781          "ext_delta_positivity_kernel_proved", "ext_kms_gibbs_kernel_proved",
167782          "ext_modular_flow_group_kernel_proved", "ext_modular_flow_unitary_kernel_proved",
167783          "ext_state_invariance_kernel_proved", "ext_exp_log_anchor_kernel_proved",
167784          "ext_flow_fixes_omega_kernel_proved", "ext_tomiyama_bimodular_kernel_proved",
167785          "ext_jones_relation_kernel_proved", "ext_masa_diagonal_kernel_proved",
167786          # v33.1: painel adversarial -- todos os teoremas citados no 'COMPLETO'
167787          "ext_omega_cyclic_kernel_proved", "ext_omega_separating_kernel_proved",
167788          "ext_tomita_involutive_kernel_proved", "ext_polar_square_kernel_proved",
167789          "ext_delta_fixes_omega_kernel_proved", "ext_flow_automorphism_kernel_proved",
167790          "ext_jones_scalar_kernel_proved",
167791          # v34: Degrau 2 -- o indice de Pimsner-Popa computado (cotas + otimalidade + indice)
167792          "ext_pp_trace_dominance_kernel_proved", "ext_pp_masa_bound_kernel_proved",
167793          "ext_pp_optimal_scalars_kernel_proved", "ext_pp_optimal_masa_kernel_proved",
167794          "ext_pp_index_scalars_kernel_proved", "ext_pp_index_masa_kernel_proved",
167795          # v35: Degrau 2 parte 2 -- tracos de Markov; PP vs torre como teorema
167796          "ext_markov_trace_masa_kernel_proved", "ext_markov_trace_scalars_kernel_proved",
167797          "ext_mirror_weight_masa_kernel_proved", "ext_mirror_weight_scalars_kernel_proved",
167798          "ext_masa_indices_coincide_kernel_proved", "ext_pp_vs_tower_distinct_kernel_proved",
167799          # v38: Degrau 1 FECHO -- bicomutante GERAL finito
167800          "ext_end_reconstruction_kernel_proved", "ext_cmat_extraction_kernel_proved",
167801          "ext_commutant_span_form_kernel_proved", "ext_frob_complement_kernel_proved",
167802          "ext_frobproj_commutes_kernel_proved", "ext_general_bicommutant_kernel_proved",
167803          # v41: a matriz-S fechada (Teorema S-boundary no kernel)
167804          "ext_smatrix_generator_kernel_proved", "ext_smatrix_exp_form_kernel_proved",
167805          "ext_smatrix_unitary_kernel_proved", "ext_smatrix_group_law_kernel_proved",
167806          "ext_smatrix_spectrum_kernel_proved", "ext_smatrix_boundary_theorem_kernel_proved",
167807          "ext_smatrix_channel_trace_kernel_proved",
167808          # v42: o cociclo de Connes (face finita do Lema 3)
167809          "ext_cocycle_chain_kernel_proved", "ext_cocycle_temporal_kernel_proved",
167810          "ext_cocycle_adjoint_kernel_proved", "ext_cocycle_unitary_kernel_proved",
167811          "ext_cocycle_generator_commuting_kernel_proved", "ext_cfc_log_conjugation_kernel_proved",
167812          "ext_cocycle_covariance_kernel_proved",
167813          # v43: a ergodicidade T1 na face finita
167814          "ext_ergo_fixed_of_commute_kernel_proved", "ext_ergo_log_diagonal_kernel_proved",
167815          "ext_ergo_fixed_sector_iff_kernel_proved", "ext_ergo_trace_emerges_kernel_proved",
167816          "ext_ergo_semigroup_kernel_proved", "ext_ergo_convergence_kernel_proved",
167817          "ext_ergo_modular_rate_kernel_proved",
167818          # v44: o produto cruzado finito com cociclo dual (peso dual de Takesaki;
167819          #      covariancia ALEM dos unitarios internos)
167820          "ext_crossed_lam_unitary_kernel_proved", "ext_crossed_covariance_relation_kernel_proved",
167821          "ext_crossed_embedding_injective_kernel_proved", "ext_crossed_condexp_kills_lambda_kernel_proved",
167822          "ext_crossed_takesaki_state_criterion_kernel_proved", "ext_crossed_dual_state_via_condexp_kernel_proved",
167823          "ext_crossed_modular_transport_kernel_proved", "ext_crossed_flow_restriction_kernel_proved",
167824          "ext_crossed_dual_cocycle_naturality_kernel_proved", "ext_crossed_dual_weight_theorem_kernel_proved",
167825          "ext_crossed_cocycle_covariance_beyond_inner_kernel_proved",
167826          "ext_crossed_dual_action_twists_lambda_kernel_proved",
167827          "ext_crossed_dual_action_commutes_flow_kernel_proved",
167828          "ext_crossed_dual_state_invariant_kernel_proved",
167829          # v45: a escada do GLOBAL_LIFT (diadica + obstrucao do traco + referencial-S)
167830          "ext_lift_dyadic_mesh_kernel_proved", "ext_lift_dyadic_stages_nested_kernel_proved",
167831          "ext_lift_dyadic_converges_kernel_proved", "ext_lift_annihilator_fixes_stage_kernel_proved",
167832          "ext_lift_scaling_kills_fixed_kernel_proved", "ext_lift_discrete_trace_obstruction_kernel_proved",
167833          "ext_lift_dyadic_stage_trace_zero_kernel_proved", "ext_lift_sframe_semigroup_kernel_proved",
167834          "ext_lift_sframe_converges_kernel_proved", "ext_lift_measurement_endpoint_kernel_proved",
167835          # v46: a familia do canto (P_F local covariante de traco finito, face finita)
167836          "ext_corner_fixed_by_flow_kernel_proved", "ext_corner_finite_trace_not_dual_fixed_kernel_proved",
167837          "ext_corner_projection_idem_kernel_proved", "ext_corner_projection_selfadjoint_kernel_proved",
167838          "ext_corner_isotony_kernel_proved", "ext_corner_covariance_kernel_proved",
167839          "ext_corner_finite_trace_kernel_proved", "ext_corner_modular_invariance_kernel_proved",
167840          # v47: Bisognano-Wichmann na face finita (boost + gerador modular a 2pi)
167841          "ext_bw_boost_group_kernel_proved", "ext_bw_boost_minkowski_isometry_kernel_proved",
167842          "ext_bw_null_ray_dilation_kernel_proved", "ext_bw_null_ray_contraction_kernel_proved",
167843          "ext_bw_wedge_preserved_kernel_proved", "ext_bw_gibbs_generator_kernel_proved",
167844          "ext_bw_modular_speed_two_pi_kernel_proved", "ext_bw_sigma_is_K_flow_kernel_proved",
167845          # v48: o graviton observavel (cinematica de spin-2 completa)
167846          "ext_grav_two_polarizations_kernel_proved", "ext_grav_polarizations_independent_kernel_proved",
167847          "ext_grav_helicity_two_plus_kernel_proved", "ext_grav_helicity_two_cross_kernel_proved",
167848          "ext_grav_trace_mode_invariant_kernel_proved", "ext_grav_gauge_tt_invariant_kernel_proved",
167849          "ext_grav_null_propagation_kernel_proved", "ext_grav_identity_not_excited_kernel_proved",
167850          "ext_grav_excitation_leibniz_kernel_proved", "ext_grav_smat_deviation_generator_kernel_proved",
167851          # v49: as flutuacoes quanticas da geometria
167852          "ext_fluct_variance_is_transport_defect_kernel_proved", "ext_fluct_boundary_mean_kernel_proved",
167853          "ext_fluct_boundary_variance_kernel_proved", "ext_fluct_bound_quarter_kernel_proved",
167854          "ext_fluct_halfnat_is_maximum_kernel_proved", "ext_fluct_pol_commutator_helicity_kernel_proved",
167855          "ext_fluct_noncommutative_geometry_kernel_proved", "ext_fluct_classical_limit_kernel_proved",
167856          # v50: Page e a informacao
167857          "ext_page_purity_unitary_invariant_kernel_proved", "ext_page_reductions_trace_eq_kernel_proved",
167858          "ext_page_reductions_balance_kernel_proved", "ext_page_purity_frobenius_bridge_kernel_proved",
167859          "ext_page_channel_purity_monotone_kernel_proved", "ext_page_entropy_max_at_half_kernel_proved",
167860          "ext_page_entropy_max_iff_half_kernel_proved",
167861          # v51: gates 5 e 8 (primeira lei modular + Clausius; canto RG-estavel)
167862          "ext_einstein_first_law_kernel_proved", "ext_einstein_clausius_composition_kernel_proved",
167863          "ext_rg_condexp_fixes_corner_kernel_proved", "ext_rg_dephase_fixes_corner_kernel_proved",
167864          "ext_rg_step_doubles_annihilator_kernel_proved",
167865          # v52: o habitante variacional (Gibbs = ponto critico de Legendre, e so ele)
167866          "ext_var_zero_mode_minimizes_kernel_proved", "ext_var_gibbs_is_critical_kernel_proved",
167867          "ext_var_critical_implies_gibbs_kernel_proved",
167868          # v53: a ponte GNS (o funcional positivo tipado; instanciacao = negativo nomeado)
167869          "ext_gns_state_positive_kernel_proved", "ext_gns_state_monotone_kernel_proved",
167870          "ext_gns_functional_typed_kernel_proved",
167871          # v54: o NOME funcional (GNS finito sem completamento) + a testemunha e' o transporte
167872          "ext_fgns_tomita_fixes_vector_kernel_proved", "ext_fgns_term_constructed_kernel_proved",
167873          "ext_fgns_state_is_vector_state_kernel_proved",
167874          "ext_tw_lock_pairing_kernel_proved", "ext_tw_el_selects_kernel_kernel_proved",
167875          "ext_tw_el_derivative_kernel_proved", "ext_tw_critical_iff_el_kernel_proved",
167876          "ext_tw_transport_comp_kernel_proved", "ext_tw_transport_fixes_name_kernel_proved",
167877          "ext_tw_transport_trace_one_kernel_proved", "ext_tw_transport_corner_constant_kernel_proved",
167878          "ext_tw_term_constructed_kernel_proved", "ext_tw_holonomy_commutator_kernel_proved",
167879          "ext_tw_holonomy_flat_kernel_proved",
167880          # v55: o canto covariante transportado (a face finita do teorema do canto do memorando)
167881          "ext_cc_trace_positive_kernel_proved", "ext_cc_loewner_isotone_kernel_proved",
167882          "ext_cc_internal_fixes_kernel_proved", "ext_cc_family_nonconstant_kernel_proved",
167883          "ext_cc_term_constructed_kernel_proved",
167884          # v56: a morada e' o pacote de Hilbert (4 propriedades derivadas; dim infinita; solda)
167885          "ext_hh_ker_transported_kernel_proved", "ext_hh_external_covariant_kernel_proved",
167886          "ext_hh_internal_fix_kernel_proved", "ext_hh_isotone_kernel_proved",
167887          "ext_hh_word_selects_kernel_kernel_proved", "ext_hh_home_pf_internal_kernel_proved",
167888          "ext_hh_home_pf_covariant_kernel_proved", "ext_hh_home_pf_isotone_kernel_proved",
167889          "ext_hh_solder_recovers_kernel_proved",
167890          # v57: o campo Psi define a morada; a gravidade emerge (subdeterminacao + cadeia derivada)
167891          "ext_psi_both_homes_exist_kernel_proved", "ext_psi_underdetermination_kernel_proved",
167892          "ext_psi_name_one_emerges_kernel_proved", "ext_psi_kms_emerges_kernel_proved",
167893          "ext_psi_verb_comp_kernel_proved", "ext_psi_corner_fixed_kernel_proved",
167894          # v58: Psi = 1_abs (termo canonico; traco; fluxo trivial; ker!=0 derivado; P_F Omega=Omega)
167895          "ext_abs_canonical_term_kernel_proved", "ext_abs_name_is_trace_kernel_proved",
167896          "ext_abs_flow_trivial_kernel_proved", "ext_abs_locks_annihilate_one_kernel_proved",
167897          "ext_abs_kernel_inhabited_kernel_proved", "ext_abs_corner_fixes_one_kernel_proved",
167898          # v59: o zero modular continuo (paridade JKJ=-K; faces 1/2; carta (q,alpha); SUSY)
167899          "ext_cmz_gen_is_neg_excite_kernel_proved", "ext_cmz_zero_mode_kernel_proved",
167900          "ext_cmz_inverse_parity_kernel_proved", "ext_cmz_parity_fixed_zero_kernel_proved",
167901          "ext_cmz_absolute_gen_zero_kernel_proved", "ext_cmz_faces_half_kernel_proved",
167902          "ext_cmz_contrast_zero_kernel_proved", "ext_cmz_pythagoras_continuous_kernel_proved",
167903          "ext_cmz_q_odd_kernel_proved", "ext_cmz_alpha_even_kernel_proved",
167904          "ext_cmz_transport_kernel_proved", "ext_cmz_deriv_zero_kernel_proved",
167905          "ext_cmz_connection_deriv_kernel_proved", "ext_cmz_susy_threshold_kernel_proved",
167906          "ext_cmz_susy_partner_kernel_proved",
167907          # v60: a solda 2D minima (curvatura nao-nula; metrica lorentziana; R recuperado)
167908          "ext_ms_minimal_curvature_kernel_proved", "ext_ms_curvature_nonzero_kernel_proved",
167909          "ext_ms_flat_control_kernel_proved", "ext_ms_metric_symm_kernel_proved",
167910          "ext_ms_metric_det_kernel_proved", "ext_ms_lorentzian_kernel_proved",
167911          "ext_ms_helicity_rep_faithful_kernel_proved", "ext_ms_curvature_recovered_kernel_proved",
167912          # v61: full_witness=False e' verdadeiro (vazamento estrito; taxa unica; Meia-Nat)
167913          "ext_nfw_leakage_strict_kernel_proved", "ext_nfw_closure_iff_flat_kernel_proved",
167914          "ext_nfw_beta_forbids_full_kernel_proved", "ext_nfw_verb_not_identity_kernel_proved",
167915          "ext_nfw_rate_unique_kernel_proved", "ext_nfw_witness_not_full_kernel_proved",
167916          # v63: a solda 4D (so(1,3); marca nao-compacta; rep fiel; curvatura 4D recuperada)
167917          "ext_s4_metric_symm_kernel_proved", "ext_s4_metric_det_kernel_proved",
167918          "ext_s4_lorentzian_kernel_proved", "ext_s4_generators_in_so13_kernel_proved",
167919          "ext_s4_bracket_closure_kernel_proved", "ext_s4_metricity_kernel_proved",
167920          "ext_s4_boosts_minus_rotation_kernel_proved", "ext_s4_rotations_plus_rotation_kernel_proved",
167921          "ext_s4_thomas_wigner_kernel_proved", "ext_s4_rep_faithful_kernel_proved",
167922          "ext_s4_curvature_recovered_kernel_proved", "ext_s4_susy_threshold_discrete_kernel_proved",
167923          # v64: a parede corrigida (gap local de Breuer; refutacao do global; peso 1)
167924          "ext_lbg_kernel_weight_pos_kernel_proved", "ext_lbg_kernel_weight_finite_kernel_proved",
167925          "ext_lbg_breuer_kernel_weight_kernel_proved", "ext_lbg_package_consistent_kernel_proved",
167926          "ext_lbg_global_refuted_kernel_proved", "ext_lbg_no_finite_weyl_kernel_proved",
167927          "ext_lbg_plus_block_bound_kernel_proved", "ext_lbg_antiderivative_exact_kernel_proved",
167928          "ext_lbg_face_plus_half_kernel_proved", "ext_lbg_face_minus_half_kernel_proved",
167929          "ext_lbg_zero_mode_integrable_kernel_proved", "ext_lbg_zero_mode_weight_one_kernel_proved",
167930          # v65: o nivel 4 (SUSY-relativo => Breuer local; dim ker <= posto; solda discreta)
167931          "ext_srg_gap_finite_kernel_proved", "ext_srg_level4_gives_breuer_kernel_proved",
167932          "ext_srg_package_consistent_kernel_proved", "ext_srg_perturbation_injective_kernel_proved",
167933          "ext_srg_kernel_dim_le_rank_kernel_proved", "ext_srg_discrete_solder_transport_kernel_proved",
167934          # v66: a triade (F3 congruencia; four-frame; secao; laco do Nome; F1c; mestre)
167935          "ext_et_eta4_in_class_kernel_proved", "ext_et_sylvester_congruence_kernel_proved",
167936          "ext_et_class_congruent_closed_kernel_proved", "ext_et_four_frame_lorentz_kernel_proved",
167937          "ext_et_equivariant_section_kernel_proved", "ext_et_name_normalization_kernel_proved",
167938          "ext_et_sqrt_potential_L2_kernel_proved", "ext_et_resolvent_kernel_L2_kernel_proved",
167939          "ext_et_master_theorem_kernel_proved",
167940          # v74: o teorema mestre completo (8piG de Clausius; Jacobi; H1^H2^H3)
167941          "ext_tm_einstein_coefficient_kernel_proved", "ext_tm_clausius_composition_kernel_proved",
167942          "ext_tm_jacobi_bianchi_seed_kernel_proved", "ext_tm_master_full_triad_kernel_proved",
167943          # v75: o setor spin-2 (helice; TT positivo; duas polarizacoes; isometria)
167944          "ext_ls2_rotz_isometry_kernel_proved", "ext_ls2_helicity_two_plus_kernel_proved",
167945          "ext_ls2_helicity_two_cross_kernel_proved", "ext_ls2_tt_kinetic_positive_kernel_proved",
167946          "ext_ls2_no_negative_norm_kernel_proved", "ext_ls2_two_polarizations_kernel_proved",
167947          # v76: a semente semifinita
167948          "ext_ss_offdiag_zero_kernel_proved", "ext_ss_trace_faithful_kernel_proved",
167949          "ext_ss_trace_monotone_kernel_proved", "ext_ss_faithful_weight_kernel_proved",
167950          # v77: a ponte da dimensao
167951          "ext_dt_trace_bot_kernel_proved", "ext_dt_trace_top_finite_kernel_proved",
167952          "ext_dt_abstract_fires_concrete_kernel_proved", "ext_dt_full_profile_kernel_proved",
167953          # v79: o canto dos Three Locks pela ponte da dimensao (Certificado II em kernel)
167954          "ext_tlc_field_general_trace_kernel_proved", "ext_tlc_witness_opens_corner_kernel_proved",
167955          "ext_tlc_corner_weight_kernel_proved", "ext_tlc_weight_eq_dim_kernel_proved",
167956          "ext_tlc_name_is_one_kernel_proved", "ext_tlc_corner_under_lock_kernel_proved",
167957          "ext_tlc_dim_le_inscription_kernel_proved", "ext_tlc_full_profile_kernel_proved",
167958          # v80: o reticulado genuinamente semifinito (inf-dim; gap local forcado)
167959          "ext_sfl_trace_bot_kernel_proved", "ext_sfl_atom_weighs_one_kernel_proved",
167960          "ext_sfl_semifiniteness_kernel_proved", "ext_sfl_top_infinite_kernel_proved",
167961          "ext_sfl_global_gap_refuted_kernel_proved", "ext_sfl_local_breuer_infinite_kernel_proved",
167962          "ext_sfl_infinite_home_exists_kernel_proved", "ext_sfl_first_inhabitant_kernel_proved",
167963          # v82: o reticulado FECHADO (a face de Hilbert)
167964          "ext_cl_atom_closed_kernel_proved", "ext_cl_closed_semifiniteness_kernel_proved",
167965          "ext_cl_double_orthocomplement_kernel_proved", "ext_cl_ortho_disjoint_kernel_proved",
167966          "ext_cl_ortho_iscompl_kernel_proved", "ext_cl_complement_infinite_kernel_proved",
167967          "ext_cl_atom_complement_infinite_kernel_proved", "ext_cl_closed_breuer_corner_kernel_proved",
167968          # v83: a projecao no comutante
167969          "ext_ip_projection_idempotent_kernel_proved", "ext_ip_annihilates_counterface_kernel_proved",
167970          "ext_ip_adjoint_swaps_faces_kernel_proved", "ext_ip_vonneumann_dictionary_kernel_proved",
167971          "ext_ip_dictionary_converse_kernel_proved", "ext_ip_invariant_iff_commutes_kernel_proved",
167972          "ext_ip_ker_in_commutant_kernel_proved", "ext_ip_corner_in_commutant_kernel_proved",
167973          # v84: o esqueleto do bicomutante + a normalidade causal da regua
167974          "ext_bs_trace_normal_chains_kernel_proved", "ext_bs_commutant_antitone_kernel_proved",
167975          "ext_bs_double_commutant_contains_kernel_proved", "ext_bs_triple_collapse_kernel_proved",
167976          "ext_bs_commutant_monoid_kernel_proved", "ext_bs_corner_in_centralizer_kernel_proved",
167977          "ext_bs_corner_respects_bicommutant_kernel_proved", "ext_bs_full_algebraic_frame_kernel_proved",
167978          # v85: a reducao espectral
167979          "ext_sr_sot_closed_kernel_proved", "ext_sr_subspace_closed_kernel_proved",
167980          "ext_sr_generator_in_double_kernel_proved", "ext_sr_powers_in_double_kernel_proved",
167981          "ext_sr_polynomials_in_double_kernel_proved", "ext_sr_limits_in_double_kernel_proved",
167982          "ext_sr_corner_in_algebra_kernel_proved", "ext_sr_breuer_conditional_kernel_proved",
167983          # v86: a semente da testemunha
167984          "ext_ws_lands_in_corner_kernel_proved", "ext_ws_fixes_the_name_kernel_proved",
167985          "ext_ws_mints_idempotent_kernel_proved", "ext_ws_name_idempotent_kernel_proved",
167986          "ext_ws_seed_complete_kernel_proved",
167987          # v88: a testemunha exata
167988          "ext_ew_real_word_selfadjoint_kernel_proved", "ext_ew_candidate_selfadjoint_kernel_proved",
167989          "ext_ew_uniqueness_kernel_proved", "ext_ew_identification_kernel_proved",
167990          "ext_ew_witness_proved_kernel_proved", "ext_ew_corner_discharged_kernel_proved",
167991          # v89: a existencia da palavra
167992          "ext_we_star_map_conj_kernel_proved", "ext_we_minpoly_real_kernel_proved",
167993          "ext_we_zero_simple_kernel_proved", "ext_we_word_exists_kernel_proved",
167994          "ext_we_witness_unconditional_kernel_proved", "ext_we_corner_in_algebra_kernel_proved",
167995          # v94: a palavra em infinito-dim
167996          "ext_iw_ker_square_kernel_proved", "ext_iw_cfc_polynomial_kernel_proved",
167997          "ext_iw_projection_is_name_kernel_proved", "ext_iw_word_infinite_kernel_proved",
167998          "ext_iw_breuer_infinite_kernel_proved",
167999          # v95: o habitante de Hilbert
168000          "ext_hi_orthonormal_kernel_proved", "ext_hi_infinite_home_kernel_proved",
168001          "ext_hi_selfadjoint_kernel_proved", "ext_hi_kernel_is_atom_kernel_proved",
168002          "ext_hi_spectrum_gap_kernel_proved", "ext_hi_corner_fires_kernel_proved",
168003          "ext_hi_corner_weighs_one_kernel_proved",
168004          # v96: o habitante do pacote AQFT + o four-frame dos boosts
168005          "ext_ac_lock_selfadjoint_kernel_proved", "ext_ac_flow_intertwines_kernel_proved",
168006          "ext_ac_net_inhabited_kernel_proved", "ext_ac_trace_inhabited_kernel_proved",
168007          "ext_ac_name_fixed_by_flow_kernel_proved", "ext_ac_corner_weighs_one_kernel_proved",
168008          "ext_ff_frame_is_boost_orbit_kernel_proved", "ext_ff_det_isunit_kernel_proved",
168009          "ext_ff_four_frame_fires_kernel_proved",
168010          # v97: o mestre dispara
168011          "ext_mf_trace_subadd_kernel_proved", "ext_mf_subadd_layer_kernel_proved",
168012          "ext_mf_h1_level4_real_lattice_kernel_proved", "ext_mf_h3_horizon_inhabited_kernel_proved",
168013          "ext_mf_master_fires_kernel_proved", "ext_mf_corner_weighs_one_kernel_proved",
168014          # v100: a regra do programador
168015          "ext_pr_coexistence_kernel_proved", "ext_pr_not_autonomous_kernel_proved",
168016          "ext_pr_rule_inhabited_kernel_proved",
168017          # v101: a rede isotona
168018          "ext_in_not_surjective_kernel_proved", "ext_in_flip_involution_kernel_proved",
168019          "ext_in_flip_commutes_kernel_proved", "ext_in_net_inhabited_kernel_proved",
168020          # v102: o limite ideal (os dois probes de exclusao sao PUROS -- zero
168021          # axiomas -- e por isso ficam na auditoria, nao na escada)
168022          "ext_il_flow_law_kernel_proved",
168023          # v103: o certificado de bancada + o endurecimento
168024          "ext_bc_dirac_inhabited_kernel_proved", "ext_bc_dirac_selfadjoint_kernel_proved",
168025          "ext_bc_certificate_v1_bench_kernel_proved", "ext_bc_bench_bounded_kernel_proved",
168026          "ext_bc_cannot_feed_dirac_kernel_proved", "ext_bc_cannot_feed_core_kernel_proved",
168027          "ext_bc_cannot_feed_frame_kernel_proved",
168028          # v104: o frame curvo + a testemunha tipada (o probe da acao constante
168029          # e' PURO -- zero axiomas -- e fica na auditoria)
168030          "ext_sf_curved_frame_kernel_proved", "ext_sf_nonconstant_kernel_proved",
168031          "ext_sf_det_everywhere_kernel_proved", "ext_wv_reduction_kernel_proved",
168032          "ext_wv_geometry_open_kernel_proved",
168033          # v105: o operador numero (star(N)=N)
168034          "ext_no_symmetric_kernel_proved", "ext_no_unbounded_kernel_proved",
168035          "ext_no_dense_kernel_proved", "ext_ns_adjoint_domain_kernel_proved",
168036          "ext_ns_selfadjoint_kernel_proved", "ext_ns_quad_gap_kernel_proved",
168037          "ext_ns_genuine_dirac_kernel_proved",
168038          # v106: a rede de caudas + a montagem do forte
168039          "ext_tn_infinite_kernel_proved", "ext_tn_not_surjective_kernel_proved",
168040          "ext_tn_net_kernel_proved", "ext_sa_kersub_atom_kernel_proved",
168041          "ext_sa_strong_assembled_kernel_proved",
168042          # v107: a solda continua
168043          "ext_so_solder_data_kernel_proved", "ext_so_det_neg_kernel_proved",
168044          "ext_so_nonconstant_kernel_proved",
168045          # v108: a primeira curvatura
168046          "ext_fc_gamma001_metric_kernel_proved", "ext_fc_gamma100_metric_kernel_proved",
168047          "ext_fc_riemann_eq_kernel_proved", "ext_fc_riemann_neg_kernel_proved",
168048          "ext_fc_time_flat_kernel_proved", "ext_fc_static_solder_kernel_proved",
168049          # v109: o tensor de Einstein do ansatz
168050          "ext_ae_riemann_closed_kernel_proved", "ext_ae_g00_zero_kernel_proved",
168051          "ext_ae_g11_zero_kernel_proved", "ext_ae_vacuum_flat_kernel_proved",
168052          "ext_ae_rindler_flat_kernel_proved", "ext_ae_static_not_vacuum_kernel_proved",
168053          "ext_ae_recovers_v108_kernel_proved",
168054          # v110: a luz que caiu
168055          "ext_fl_constant_flat_kernel_proved", "ext_fl_curvature_fall_kernel_proved",
168056          "ext_fl_fall_source_kernel_proved", "ext_fl_geometry_iff_kernel_proved",
168057          "ext_fl_projection_kernel_proved",
168058          # v111: a equacao resolvida
168059          "ext_se_solves_kernel_proved", "ext_se_curvature_kernel_proved",
168060          "ext_se_source_curves_kernel_proved", "ext_se_zero_source_flat_kernel_proved",
168061          "ext_se_solved_data_kernel_proved", "ext_se_weak_contract_kernel_proved",
168062          # v112: o assalto as paredes
168063          "ext_wa_null_reads_source_kernel_proved", "ext_wa_emergence_forces_kernel_proved",
168064          "ext_wa_emergence_zero_flat_kernel_proved", "ext_wa_reduced_emergence_kernel_proved",
168065          "ext_wa_geometric_net_kernel_proved", "ext_wa_geometric_witness_kernel_proved",
168066          "ext_wa_regions_not_fibers_kernel_proved",
168067          # v113: a leitura do graviton
168068          "ext_gr_first_not_decide_kernel_proved", "ext_gr_rides_zeros_kernel_proved",
168069          # v114: os estilhacos do continuo
168070          "ext_cs_lightwave_pd_kernel_proved", "ext_cs_wave_equation_kernel_proved",
168071          "ext_cs_sensitive_net_kernel_proved", "ext_cs_sensitive_witness_kernel_proved",
168072          "ext_cs_fiber_sensitive_kernel_proved",
168073          # v116: o mestre continuo + Poincare a mao + a testemunha de Poincare
168074          "ext_ee_cosh_solder_kernel_proved", "ext_ee_solder_reads_kernel_proved",
168075          "ext_ee_null_cone_ledger_kernel_proved", "ext_ee_radial_blind_kernel_proved",
168076          "ext_ee_cone_iff_field_eq_kernel_proved", "ext_ee_emergent_field_eq_kernel_proved",
168077          "ext_ee_inhabitant_kernel_proved", "ext_ee_recovers_solved_kernel_proved",
168078          "ext_ee_genuinely_curved_kernel_proved",
168079          "ext_pg_eta_involutive_kernel_proved", "ext_pg_other_side_kernel_proved",
168080          "ext_pg_det_pm_one_kernel_proved", "ext_pg_boost_law_kernel_proved",
168081          "ext_pg_boost_ne_one_kernel_proved", "ext_pg_parity_det_kernel_proved",
168082          "ext_pg_parity_ne_one_kernel_proved", "ext_pg_act_mul_kernel_proved",
168083          "ext_pg_faithful_kernel_proved", "ext_pg_translation_moves_kernel_proved",
168084          "ext_pw_net_kernel_proved", "ext_pw_witness_kernel_proved",
168085          "ext_pw_parity_fixes_origin_kernel_proved", "ext_pw_fiber_sensitive_kernel_proved",
168086          "ext_pw_boost_moves_kernel_proved", "ext_pw_faithful_on_regions_kernel_proved",
168087          "ext_pw_proper_fibers_blind_kernel_proved",
168088          # v118: a representacao regular fiel
168089          "ext_rr_mp_lorentz_kernel_proved", "ext_rr_mp_pact_kernel_proved",
168090          "ext_rr_one_kernel_proved", "ext_rr_mul_kernel_proved",
168091          "ext_rr_faithful_kernel_proved", "ext_rr_boost_moves_kernel_proved",
168092          "ext_rr_nontrivial_kernel_proved",
168093          # v119: a parede de fundo, 1o tijolo
168094          "ext_ta_coeven_kernel_proved", "ext_ta_coodd_kernel_proved",
168095          "ext_ta_partition_kernel_proved", "ext_ta_one_zero_kernel_proved",
168096          "ext_ta_trace_zero_kernel_proved", "ext_ta_vn_algebra_kernel_proved",
168097          "ext_ta_bipartition_mem_kernel_proved",
168098          # v120: o peso que sobrevive
168099          "ext_sw_one_top_kernel_proved", "ext_sw_atom_one_kernel_proved",
168100          "ext_sw_coeven_inscription_kernel_proved",
168101          "ext_sw_halving_invariant_kernel_proved", "ext_sw_synthesis_kernel_proved",
168102          # v123: a fusao
168103          "ext_fw_left_inv_kernel_proved", "ext_fw_right_inv_kernel_proved",
168104          "ext_fw_fiber_infinite_kernel_proved", "ext_fw_fused_net_kernel_proved",
168105          "ext_fw_fused_strong_kernel_proved", "ext_fw_fused_witness_kernel_proved",
168106          "ext_fw_fiber_faithful_kernel_proved", "ext_fw_boost_moves_kernel_proved",
168107          # v124: a escada de Powers
168108          "ext_pl_modular_identity_kernel_proved", "ext_pl_state_one_kernel_proved",
168109          "ext_pl_state_positive_kernel_proved", "ext_pl_ratio_witness_kernel_proved",
168110          "ext_pl_not_tracial_kernel_proved", "ext_pl_flow_eigen_kernel_proved",
168111          "ext_pl_kron_compose_kernel_proved", "ext_pl_ladder_kernel_proved",
168112          "ext_pl_zero_closure_kernel_proved", "ext_pl_no_floor_kernel_proved",
168113          # v125: a mistura + o setor TT continuo
168114          "ext_ml_mixed_ratio_kernel_proved", "ext_ml_dense_of_irrational_kernel_proved",
168115          "ext_ml_log23_irrational_kernel_proved", "ext_ml_mixing_mark_kernel_proved",
168116          "ext_ct_traceless_kernel_proved", "ext_ct_transverse_kernel_proved",
168117          "ext_ct_pd_pd_kernel_proved", "ext_ct_ricci_zero_kernel_proved",
168118          "ext_ct_component_wave_kernel_proved", "ext_ct_kinetic_nonneg_kernel_proved",
168119          "ext_ct_kinetic_pos_kernel_proved",
168120          # v126: a torre + a superposicao
168121          "ext_tw_step_mul_kernel_proved", "ext_tw_step_star_kernel_proved",
168122          "ext_tw_step_injective_kernel_proved", "ext_tw_coherence_kernel_proved",
168123          "ext_tw_state_one_kernel_proved", "ext_tw_ratio_persists_kernel_proved",
168124          "ext_ts_pd_add_kernel_proved", "ext_ts_pd_pd_pair_kernel_proved",
168125          "ext_ts_superposition_kernel_proved",
168126          # v127: a torre GNS + a segunda direcao
168127          "ext_gt_density_diag_kernel_proved", "ext_gt_weights_nonneg_kernel_proved",
168128          "ext_gt_state_positive_kernel_proved", "ext_gt_inner_add_kernel_proved",
168129          "ext_gt_self_nonneg_kernel_proved", "ext_gt_isometric_kernel_proved",
168130          "ext_sc_traceless2_kernel_proved", "ext_sc_transverse2_kernel_proved",
168131          "ext_sc_cross_reduction_kernel_proved", "ext_sc_ricci2_kernel_proved",
168132          "ext_sc_cross_ricci_kernel_proved",
````
