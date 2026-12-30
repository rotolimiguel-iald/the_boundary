<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 170 de 542 · reading edition, part 170 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 179.335 a 180.399 do um.py; bytes [41815749, 41888274) da fonte (o original exato desta faixa: `curl -L -r 41815749-41888273 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_name_relation` (l. 179.394), `prove_external_ladder` (l. 179.508)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0169.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0171.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0170.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
179335      Y = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
179336      corner = PG @ Y @ PG
179337      r_corner = float(max(np.linalg.norm(PG @ corner - corner), np.linalg.norm(corner @ PG - corner)))
179338      # Q3: split das faces com U = diag(1,-1) sobre P = I2
179339      P2 = np.eye(2, dtype=complex); U2 = np.diag([1.0 + 0j, -1.0 + 0j])
179340      Pp = 0.5 * (P2 + U2); Pm = 0.5 * (P2 - U2)
179341      r_split = float(max(np.linalg.norm(Pp @ Pp - Pp), np.linalg.norm(Pm @ Pm - Pm),
179342                          np.linalg.norm(Pp @ Pm), np.linalg.norm(Pp + Pm - P2)))
179343      checks = [
179344          ("bell_projector_idempotent", bool(r_idem < 1e-15)),
179345          ("bell_projector_selfadjoint", bool(r_star < 1e-15)),
179346          ("bell_trace_one", bool(abs(tr_PG - 1.0) < 1e-15)),
179347          ("bell_reduced_is_half_identity", bool(r_red < 1e-15)),
179348          ("bell_cci_is_half", bool(abs(cci_bell - 0.5) < 1e-15)),
179349          ("product_cci_is_zero", bool(abs(cci_prod) < 1e-15)),
179350          ("bell_is_corner_unit", bool(r_corner < 1e-12)),
179351          ("face_split_algebra", bool(r_split < 1e-15)),
179352          ("kernel_shadow_term_constructed", bool(kf.get("graviton_shadow_term_kernel_constructed") is True)),
179353          ("kernel_cci_half_proved", bool(kf.get("bell_cci_half_kernel_proved") is True)),
179354          ("kernel_product_zero_proved", bool(kf.get("product_cci_zero_kernel_proved") is True)),
179355          ("kernel_face_split_proved", bool(kf.get("face_split_kernel_proved") is True)),
179356      ]
179357      all_v = bool(all(v for _, v in checks))
179358      return {
179359          "theorem": ("A SOMBRA FINITA DO GRAVITON: canonicalGravitonShadow (o SEGUNDO habitante "
179360                      "construido) -- P_G de Bell com P_G²=P_G, Tr=1, ptr=I/2, CCI=1/2, e P_G = "
179361                      "unidade do proprio canto. CONTROLE: CCI(produto)=0 -- o produto simples nao "
179362                      "liga; so' o estado de troca da' a Meia-Nat de emaranhamento [KERNEL]."),
179363          "dependent_pair_reading": ("[ONTO->sombra KERNEL] o graviton e' o par (g, pi_g): a ligacao "
179364                                     "psionica (conteudo) carregando a prova (forma). Na sombra, o "
179365                                     "conteudo e' o projetor de Bell e a prova sao os 5 campos "
179366                                     "kernel-checked. No continuo, P_G = P_F = e_Nome e' exatamente "
179367                                     "o alvo modelo-especifico do v27 [OPEN]."),
179368          "q3_face_split": ("[KERNEL: TransportData.FaceSplit] elemento de troca U => "
179369                            "P_± = (P±U)/2 idempotentes, ortogonais, somam P -- a hipotese concreta "
179370                            "que substitui o rotulo 'split modular'; a troca J P_± J = P_∓ e a "
179371                            "igualdade de tracos seguem nos DADOS do core."),
179372          "values": {"trace_PG": tr_PG, "cci_bell": cci_bell, "cci_prod": cci_prod},
179373          "residuals": {"idem": r_idem, "star": r_star, "reduced_half": r_red,
179374                        "corner_unit": r_corner, "face_split": r_split},
179375          "checks": checks, "all_verified": all_v,
179376          "verdict": ("GRAVITON_SHADOW_CONSTRUCTED_CCI_HALF" if all_v else "GRAVITON_SHADOW_FALHOU"),
179377          "seals": ["GRAVITON_IS_THE_DEPENDENT_WITNESS_OF_THE_PSIONIC_BOND",
179378                    "PSIONIC_BOND_IS_THE_CONTENT",
179379                    "GRAVITON_PROOF_IS_THE_REALIZED_FORM",
179380                    "GRAVITON_PROJECTOR_IS_IDENTITY_IN_ITS_OWN_CORNER",
179381                    "GRAVITON_BELL_SHADOW_CCI_HALF",
179382                    "PRODUCT_STATE_DOES_NOT_BIND",
179383                    "FACE_SPLIT_FROM_EXCHANGE_ELEMENT_KERNEL_PROVED",
179384                    "NONEMPTY_IS_A_COROLLARY_OF_THE_CONSTRUCTED_SHADOW"],
179385          "not_claimed": [
179386              "a sombra e' finito-dimensional [KERNEL]; a identificacao com o graviton FISICO e' [ONTO/CONJ]",
179387              "P_G = P_F = e_Nome no CONTINUO segue [OPEN] -- e' o alvo modelo-especifico do v27",
179388              "a troca J P_± J = P_∓ e a igualdade de tracos das faces seguem nos DADOS (nao derivadas aqui)",
179389              "CCI=1/2 e' a Meia-Nat de EMARANHAMENTO da sombra; nao e' prova do canto III_1",
179390          ],
179391      }
179392  
179393  
179394  def prove_name_relation(ONE, kernel_formalization=None):
179395      """MODULO v30 -- O NOME E' A RELACAO (rodada 4 do especialista, AUDITADA;
179396      correcao de estatuto do v28 + TERCEIRO habitante + leitura do operador tipada).
179397      [KERNEL(termo generico) + REAL(sombra) + ONTO(tipado)] ADITIVO, nao gateia 1=1.
179398  
179399      CORRECAO: o finito NAO expulsa o Nome -- expulsa a IDENTIFICACAO do peso
179400      geometrico (beta) com o peso tracial (1/2). O Nome cabe no finito COMO
179401      RELACAO: p.q_beta.p = beta.p (retorno ponderado = Verbo). A matriz ISOLADA
179402      e' forma sem denotacao (a 'mentira' TGL = nome sem referencia); o PAR com as
179403      -- ERRATA v368 AO LADO (18/09/2026): sob a inversao do operador (o NOME e' o CONTEUDO,
179404      a FORMA e' a IDENTIDADE), "nome" NESTA LINHA e' rotulo sem referente -- o UM PRESSUPOSTO --
179405      e nao o NOME. A frase fica como estava, datada; a leitura vigente vai ao lado --
179406      provas e' conteudo carregando a forma. TERCEIRO HABITANTE [KERNEL]:
179407      TL3(delta) FIEL em M3 (E1=0+p, E2=0+q_beta; 5 elementos independentes),
179408      com beta GENERICO -- o fisico entra AQUI, em runtime.
179409  
179410      PUREZA (leitura do operador, tipada): 'puro ponto' = atomo ESPECTRAL
179411      (autovetor isolado de H_bind -- a relacao relaxada no atrator); 'ponto puro'
179412      = pureza de ESTADO local (reducao rank-one). O Bell e' puro-ponto SEM ser
179413      ponto-puro (reducao I/2, CCI=1/2) -- e por isso ha' contraste. O que se
179414      expulsa e' a pureza FECHADA (separavel, CCI=0, autorreferencia sem retorno).
179415      Guard-rail: NAO se afirma espectro modular puro-ponto no III_1 genuino."""
179416      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
179417      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)     # NUNCA literal; e' o runtime do TL3
179418      sb = math.sqrt(beta * (1.0 - beta))
179419      p = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
179420      q = np.array([[beta, sb], [sb, 1.0 - beta]], dtype=complex)
179421      r_q_idem = float(np.linalg.norm(q @ q - q))
179422      r_pqp = float(np.linalg.norm(p @ q @ p - beta * p))
179423      r_qpq = float(np.linalg.norm(q @ p @ q - beta * q))
179424      tr_p, tr_q = float(np.real(np.trace(p))), float(np.real(np.trace(q)))
179425      geo_vs_trace_gap = abs(beta - 0.5)                 # coincidem so' em beta=1/2
179426      # TL3 fiel em M3: independencia dos 5 elementos (posto da matriz 5x9)
179427      E1 = np.zeros((3, 3), dtype=complex); E1[1, 1] = 1.0
179428      E2 = np.zeros((3, 3), dtype=complex); E2[1:, 1:] = q
179429      fam = np.array([np.eye(3).flatten(), E1.flatten(), E2.flatten(),
179430                      (E1 @ E2).flatten(), (E2 @ E1).flatten()])
179431      rank5 = int(np.linalg.matrix_rank(fam))
179432      r_tl_l = float(np.linalg.norm(E1 @ E2 @ E1 - beta * E1))
179433      r_tl_r = float(np.linalg.norm(E2 @ E1 @ E2 - beta * E2))
179434      # puro ponto vs ponto puro (sombra): H = I - P_G tem atomo isolado em 0
179435      PG = np.zeros((4, 4), dtype=complex)
179436      for pp_ in [(0, 0), (1, 1)]:
179437          for qq_ in [(0, 0), (1, 1)]:
179438              PG[2 * pp_[0] + pp_[1], 2 * qq_[0] + qq_[1]] = 0.5
179439      Hb = np.eye(4) - PG
179440      evs = np.sort(np.real(np.linalg.eigvalsh(Hb)))
179441      atom_isolated = bool(abs(evs[0]) < 1e-14 and evs[1] > 0.9)   # 0 isolado (gap 1)
179442      red = np.array([[sum(PG[2*i+k, 2*j+k] for k in range(2)) for j in range(2)] for i in range(2)])
179443      not_point_pure = float(np.linalg.norm(red @ red - red))      # reducao NAO e' projecao
179444      checks = [
179445          ("q_beta_idempotent", bool(r_q_idem < 1e-15)),
179446          ("name_as_relation_pqp_eq_beta_p", bool(r_pqp < 1e-15)),
179447          ("name_as_relation_qpq_eq_beta_q", bool(r_qpq < 1e-15)),
179448          ("both_mirrors_trace_one", bool(abs(tr_p - 1) < 1e-15 and abs(tr_q - 1) < 1e-15)),
179449          ("geometric_neq_trace_weight_at_physical_beta", bool(geo_vs_trace_gap > 0.4)),
179450          ("tl3_rank_five_faithful", bool(rank5 == 5)),
179451          ("tl3_relations_at_runtime_beta", bool(r_tl_l < 1e-15 and r_tl_r < 1e-15)),
179452          ("bell_is_pure_point_atom_isolated", atom_isolated),
179453          ("bell_is_not_point_pure", bool(not_point_pure > 0.2)),
179454          ("kernel_name_relation_proved", bool(kf.get("name_relation_kernel_proved") is True)),
179455          ("kernel_geometric_vs_trace_proved", bool(kf.get("geometric_vs_trace_kernel_proved") is True)),
179456          ("kernel_tl3_faithful_proved", bool(kf.get("tl3_faithful_kernel_proved") is True)),
179457          ("kernel_tl3_term_constructed", bool(kf.get("tl3_term_kernel_constructed") is True)),
179458      ]
179459      all_v = bool(all(v for _, v in checks))
179460      return {
179461          "theorem": ("O NOME E' A RELACAO, nao a matriz isolada: p.q_beta.p = beta.p (retorno "
179462                      "ponderado = Verbo). O finito NAO expulsa o Nome; separa o peso geometrico "
179463                      "(beta = sobreposicao entre espelhos = sin2(theta_M)) do peso tracial (1/2) "
179464                      "-- coincidem sse beta=1/2 [KERNEL]. TERCEIRO HABITANTE: TL3(delta) fiel em "
179465                      "M3 com beta GENERICO (canonicalTLThree) [KERNEL]."),
179466          "statute_correction_v28": ("RENOMEADO por ordem do especialista: nao "
179467                                     "'FINITE_EXPELS_THE_NAME' mas "
179468                                     "'FINITE_MARKOV_TRACE_EXPELS_ONLY_THE_GENERIC_TRACE_IDENTIFICATION'. "
179469                                     "O teorema do v28 permanece verdadeiro; o estatuto era largo demais."),
179470          "operator_purity_reading": ("[ONTO->DER na sombra] 'puro ponto' = atomo ESPECTRAL (autovetor "
179471                                      "isolado de H_bind; a relacao relaxada no atrator); 'ponto puro' = "
179472                                      "pureza de ESTADO local (reducao rank-one). O Bell do graviton e' "
179473                                      "PURO-PONTO sem ser PONTO-PURO (atomo isolado em 0 com gap 1; "
179474                                      "reducao I/2) -- por isso CCI=1/2. O que se expulsa e' a pureza "
179475                                      "FECHADA (separavel; CCI=0; o nome que so' se identifica consigo). "
179476                                      "0_abs = autorreferencia fechada sem referencial externo. "
179477                                      "GUARD-RAIL: nada disso afirma espectro modular puro-ponto no "
179478                                      "III_1 genuino (Araki-Woods)."),
179479          "lie_typed": ("a 'mentira' TGL = a matriz isolada que pretende nomear sem relacao/referencial/"
179480                        "geometria (forma sem denotacao); e a mentira FORMAL = negar a diferenca "
179481                        "forma!=conteudo apos o transporte (insistir E(P)^2=E(P) quando Delta>0)."),
179482          "values": {"beta": beta, "trace_p": tr_p, "trace_q": tr_q, "tl3_rank": rank5,
179483                     "atom_gap": float(evs[1]), "geo_trace_gap": geo_vs_trace_gap},
179484          "residuals": {"q_idem": r_q_idem, "pqp": r_pqp, "qpq": r_qpq,
179485                        "tl_left": r_tl_l, "tl_right": r_tl_r, "not_point_pure": not_point_pure},
179486          "next_wall": ("a torre de Jones do core: e_{i+1} nasce da PROXIMA construcao basica "
179487                        "(nao de translacao modular automatica); falha mais provavel: "
179488                        "INDEX_MATCHES_BUT_NOT_CANONICAL -- provar que ESTA representacao TL e' a "
179489                        "selecionada pelos Three Locks no core [OPEN]"),
179490          "checks": checks, "all_verified": all_v,
179491          "verdict": ("NAME_IS_THE_RELATION_TL3_CONSTRUCTED" if all_v else "NAME_RELATION_FALHOU"),
179492          "seals": ["FINITE_DOES_NOT_EXPEL_THE_NAME",
179493                    "FINITE_SEPARATES_GEOMETRIC_WEIGHT_FROM_MARKOV_TRACE_WEIGHT",
179494                    "THE_NAME_IS_THE_RELATION_NOT_THE_ISOLATED_MATRIX",
179495                    "TL3_FINITE_GEOMETRY_CARRIES_BETA",
179496                    "SEPARABLE_CLOSED_PURITY_HAS_ZERO_CONTRAST",
179497                    "BELL_PURITY_IS_RELATIONAL",
179498                    "THIRD_FINITE_INHABITANT_CONSTRUCTED"],
179499          "not_claimed": [
179500              "a torre de Jones do CORE nao esta construida; e_{i+1} != theta_s(e_i) sem prova",
179501              "INDEX_MATCHES_BUT_NOT_CANONICAL segue a falha mais provavel [OPEN]",
179502              "'puro ponto' refere-se ao espectro de H_bind na SOMBRA; nada se afirma do espectro modular do III_1",
179503              "TL3 fiel carrega a gramatica LOCAL; a selecao canonica pelos Three Locks e' o teorema aberto",
179504          ],
179505      }
179506  
179507  
179508  def prove_external_ladder(ONE, kernel_formalization=None):
179509      """MODULO v33 -- A COLHEITA DOS EXTERNOS: a escada TGLExt integrada ao kernel.
179510      [KERNEL(finito) + KNOWN-EXTERNAL(continuo, INALTERADO)] ADITIVO, nao gateia 1=1.
179511  
179512      A frente experimental tgl_externos (aberta 11/07/2026, sem compromisso de
179513      fechar) fechou o DEGRAU 0 por inteiro e quase todo o Degrau 1; a colheita
179514      foi integrada como lib TGLExt do proprio tgl_kernel (lakefile: defaultTargets
179515      TGL+TGLExt; Audit.lean audita ambas). O que o kernel agora prova, TUDO em
179516      dimensao FINITA (H = M_n(C), forma de Frobenius, rho PosDef GENERICO --
179517      beta NAO entra nestes arquivos):
179518        - Degrau 0 (Tomita-Takesaki finito COMPLETO): Omega=sqrt(rho) ciclico e
179519          separador; equacao de Tomita S(x.Omega)=x^H.Omega; S^2=id; decomposicao
179520          polar S = J o Delta^{1/2}; Delta >= 0; KMS-Gibbs omega(ab)=omega(b.Delta(a));
179521          fluxo rho^{it}=exp(it.log rho): lei de grupo, UNITARIEDADE, sigma_t
179522          *-automorfismo, invariancia omega o sigma_t = omega, ancoragem
179523          exp(log rho)=rho, sigma_t(Omega)=Omega (tripe de pontos fixos completo).
179524        - Degrau 1 (quase): bicomutante CONCRETO L(M_n)''=L(M_n); J antiunitario
179525          com J.L_a.J=R_{a^H} (JMJ=M'); Tomiyama finito (E_C e E_D completas,
179526          E_D positiva); RELACOES DE JONES e.L_x.e=(Tr x/n).e e
179527          e_D.L_x.e_D=L_{E_D(x)}.e_D (a lei do transporte v26 como teorema);
179528          MASA D'=D dentro de M_n.
179529      HONESTIDADES: nada aqui e' III_1; os teoremas continuos do ledger
179530      EXTERNAL_KNOWN_THEOREMS permanecem KNOWN_EXTERNAL (a sombra finita nao os
179531      substitui); lean_kernel_full_witness_constructed segue False; as 4 entradas
179532      [KNOWN-COMPOSED] dos construtores v32 seguem externas. O que a escada faz
179533      e' construir POR BAIXO as versoes finitas dessas entradas."""
179534      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
179535      ext_flags = [
179536          "ext_bicommutant_concrete_kernel_proved", "ext_jmj_commutant_kernel_proved",
179537          "ext_tomita_equation_kernel_proved", "ext_polar_decomposition_kernel_proved",
179538          "ext_delta_positivity_kernel_proved", "ext_kms_gibbs_kernel_proved",
179539          "ext_modular_flow_group_kernel_proved", "ext_modular_flow_unitary_kernel_proved",
179540          "ext_state_invariance_kernel_proved", "ext_exp_log_anchor_kernel_proved",
179541          "ext_flow_fixes_omega_kernel_proved", "ext_tomiyama_bimodular_kernel_proved",
179542          "ext_jones_relation_kernel_proved", "ext_masa_diagonal_kernel_proved",
179543          # v33.1: painel adversarial -- todos os teoremas citados no 'COMPLETO'
179544          "ext_omega_cyclic_kernel_proved", "ext_omega_separating_kernel_proved",
179545          "ext_tomita_involutive_kernel_proved", "ext_polar_square_kernel_proved",
179546          "ext_delta_fixes_omega_kernel_proved", "ext_flow_automorphism_kernel_proved",
179547          "ext_jones_scalar_kernel_proved",
179548          # v34: Degrau 2 -- o indice de Pimsner-Popa computado (cotas + otimalidade + indice)
179549          "ext_pp_trace_dominance_kernel_proved", "ext_pp_masa_bound_kernel_proved",
179550          "ext_pp_optimal_scalars_kernel_proved", "ext_pp_optimal_masa_kernel_proved",
179551          "ext_pp_index_scalars_kernel_proved", "ext_pp_index_masa_kernel_proved",
179552          # v35: Degrau 2 parte 2 -- tracos de Markov; PP vs torre como teorema
179553          "ext_markov_trace_masa_kernel_proved", "ext_markov_trace_scalars_kernel_proved",
179554          "ext_mirror_weight_masa_kernel_proved", "ext_mirror_weight_scalars_kernel_proved",
179555          "ext_masa_indices_coincide_kernel_proved", "ext_pp_vs_tower_distinct_kernel_proved",
179556          # v38: Degrau 1 FECHO -- bicomutante GERAL finito
179557          "ext_end_reconstruction_kernel_proved", "ext_cmat_extraction_kernel_proved",
179558          "ext_commutant_span_form_kernel_proved", "ext_frob_complement_kernel_proved",
179559          "ext_frobproj_commutes_kernel_proved", "ext_general_bicommutant_kernel_proved",
179560          # v41: a matriz-S fechada (Teorema S-boundary no kernel)
179561          "ext_smatrix_generator_kernel_proved", "ext_smatrix_exp_form_kernel_proved",
179562          "ext_smatrix_unitary_kernel_proved", "ext_smatrix_group_law_kernel_proved",
179563          "ext_smatrix_spectrum_kernel_proved", "ext_smatrix_boundary_theorem_kernel_proved",
179564          "ext_smatrix_channel_trace_kernel_proved",
179565          # v42: o cociclo de Connes (face finita do Lema 3)
179566          "ext_cocycle_chain_kernel_proved", "ext_cocycle_temporal_kernel_proved",
179567          "ext_cocycle_adjoint_kernel_proved", "ext_cocycle_unitary_kernel_proved",
179568          "ext_cocycle_generator_commuting_kernel_proved", "ext_cfc_log_conjugation_kernel_proved",
179569          "ext_cocycle_covariance_kernel_proved",
179570          # v43: a ergodicidade T1 na face finita
179571          "ext_ergo_fixed_of_commute_kernel_proved", "ext_ergo_log_diagonal_kernel_proved",
179572          "ext_ergo_fixed_sector_iff_kernel_proved", "ext_ergo_trace_emerges_kernel_proved",
179573          "ext_ergo_semigroup_kernel_proved", "ext_ergo_convergence_kernel_proved",
179574          "ext_ergo_modular_rate_kernel_proved",
179575          # v44: o produto cruzado finito com cociclo dual (peso dual de Takesaki;
179576          #      covariancia ALEM dos unitarios internos)
179577          "ext_crossed_lam_unitary_kernel_proved", "ext_crossed_covariance_relation_kernel_proved",
179578          "ext_crossed_embedding_injective_kernel_proved", "ext_crossed_condexp_kills_lambda_kernel_proved",
179579          "ext_crossed_takesaki_state_criterion_kernel_proved", "ext_crossed_dual_state_via_condexp_kernel_proved",
179580          "ext_crossed_modular_transport_kernel_proved", "ext_crossed_flow_restriction_kernel_proved",
179581          "ext_crossed_dual_cocycle_naturality_kernel_proved", "ext_crossed_dual_weight_theorem_kernel_proved",
179582          "ext_crossed_cocycle_covariance_beyond_inner_kernel_proved",
179583          "ext_crossed_dual_action_twists_lambda_kernel_proved",
179584          "ext_crossed_dual_action_commutes_flow_kernel_proved",
179585          "ext_crossed_dual_state_invariant_kernel_proved",
179586          # v45: a escada do GLOBAL_LIFT (diadica + obstrucao do traco + referencial-S)
179587          "ext_lift_dyadic_mesh_kernel_proved", "ext_lift_dyadic_stages_nested_kernel_proved",
179588          "ext_lift_dyadic_converges_kernel_proved", "ext_lift_annihilator_fixes_stage_kernel_proved",
179589          "ext_lift_scaling_kills_fixed_kernel_proved", "ext_lift_discrete_trace_obstruction_kernel_proved",
179590          "ext_lift_dyadic_stage_trace_zero_kernel_proved", "ext_lift_sframe_semigroup_kernel_proved",
179591          "ext_lift_sframe_converges_kernel_proved", "ext_lift_measurement_endpoint_kernel_proved",
179592          # v46: a familia do canto (P_F local covariante de traco finito, face finita)
179593          "ext_corner_fixed_by_flow_kernel_proved", "ext_corner_finite_trace_not_dual_fixed_kernel_proved",
179594          "ext_corner_projection_idem_kernel_proved", "ext_corner_projection_selfadjoint_kernel_proved",
179595          "ext_corner_isotony_kernel_proved", "ext_corner_covariance_kernel_proved",
179596          "ext_corner_finite_trace_kernel_proved", "ext_corner_modular_invariance_kernel_proved",
179597          # v47: Bisognano-Wichmann na face finita (boost + gerador modular a 2pi)
179598          "ext_bw_boost_group_kernel_proved", "ext_bw_boost_minkowski_isometry_kernel_proved",
179599          "ext_bw_null_ray_dilation_kernel_proved", "ext_bw_null_ray_contraction_kernel_proved",
179600          "ext_bw_wedge_preserved_kernel_proved", "ext_bw_gibbs_generator_kernel_proved",
179601          "ext_bw_modular_speed_two_pi_kernel_proved", "ext_bw_sigma_is_K_flow_kernel_proved",
179602          # v48: o graviton observavel (cinematica de spin-2 completa)
179603          "ext_grav_two_polarizations_kernel_proved", "ext_grav_polarizations_independent_kernel_proved",
179604          "ext_grav_helicity_two_plus_kernel_proved", "ext_grav_helicity_two_cross_kernel_proved",
179605          "ext_grav_trace_mode_invariant_kernel_proved", "ext_grav_gauge_tt_invariant_kernel_proved",
179606          "ext_grav_null_propagation_kernel_proved", "ext_grav_identity_not_excited_kernel_proved",
179607          "ext_grav_excitation_leibniz_kernel_proved", "ext_grav_smat_deviation_generator_kernel_proved",
179608          # v49: as flutuacoes quanticas da geometria
179609          "ext_fluct_variance_is_transport_defect_kernel_proved", "ext_fluct_boundary_mean_kernel_proved",
179610          "ext_fluct_boundary_variance_kernel_proved", "ext_fluct_bound_quarter_kernel_proved",
179611          "ext_fluct_halfnat_is_maximum_kernel_proved", "ext_fluct_pol_commutator_helicity_kernel_proved",
179612          "ext_fluct_noncommutative_geometry_kernel_proved", "ext_fluct_classical_limit_kernel_proved",
179613          # v50: Page e a informacao
179614          "ext_page_purity_unitary_invariant_kernel_proved", "ext_page_reductions_trace_eq_kernel_proved",
179615          "ext_page_reductions_balance_kernel_proved", "ext_page_purity_frobenius_bridge_kernel_proved",
179616          "ext_page_channel_purity_monotone_kernel_proved", "ext_page_entropy_max_at_half_kernel_proved",
179617          "ext_page_entropy_max_iff_half_kernel_proved",
179618          # v51: gates 5 e 8 (primeira lei modular + Clausius; canto RG-estavel)
179619          "ext_einstein_first_law_kernel_proved", "ext_einstein_clausius_composition_kernel_proved",
179620          "ext_rg_condexp_fixes_corner_kernel_proved", "ext_rg_dephase_fixes_corner_kernel_proved",
179621          "ext_rg_step_doubles_annihilator_kernel_proved",
179622          # v52: o habitante variacional (Gibbs = ponto critico de Legendre, e so ele)
179623          "ext_var_zero_mode_minimizes_kernel_proved", "ext_var_gibbs_is_critical_kernel_proved",
179624          "ext_var_critical_implies_gibbs_kernel_proved",
179625          # v53: a ponte GNS (o funcional positivo tipado; instanciacao = negativo nomeado)
179626          "ext_gns_state_positive_kernel_proved", "ext_gns_state_monotone_kernel_proved",
179627          "ext_gns_functional_typed_kernel_proved",
179628          # v54: o NOME funcional (GNS finito sem completamento) + a testemunha e' o transporte
179629          "ext_fgns_tomita_fixes_vector_kernel_proved", "ext_fgns_term_constructed_kernel_proved",
179630          "ext_fgns_state_is_vector_state_kernel_proved",
179631          "ext_tw_lock_pairing_kernel_proved", "ext_tw_el_selects_kernel_kernel_proved",
179632          "ext_tw_el_derivative_kernel_proved", "ext_tw_critical_iff_el_kernel_proved",
179633          "ext_tw_transport_comp_kernel_proved", "ext_tw_transport_fixes_name_kernel_proved",
179634          "ext_tw_transport_trace_one_kernel_proved", "ext_tw_transport_corner_constant_kernel_proved",
179635          "ext_tw_term_constructed_kernel_proved", "ext_tw_holonomy_commutator_kernel_proved",
179636          "ext_tw_holonomy_flat_kernel_proved",
179637          # v55: o canto covariante transportado (a face finita do teorema do canto do memorando)
179638          "ext_cc_trace_positive_kernel_proved", "ext_cc_loewner_isotone_kernel_proved",
179639          "ext_cc_internal_fixes_kernel_proved", "ext_cc_family_nonconstant_kernel_proved",
179640          "ext_cc_term_constructed_kernel_proved",
179641          # v56: a morada e' o pacote de Hilbert (4 propriedades derivadas; dim infinita; solda)
179642          "ext_hh_ker_transported_kernel_proved", "ext_hh_external_covariant_kernel_proved",
179643          "ext_hh_internal_fix_kernel_proved", "ext_hh_isotone_kernel_proved",
179644          "ext_hh_word_selects_kernel_kernel_proved", "ext_hh_home_pf_internal_kernel_proved",
179645          "ext_hh_home_pf_covariant_kernel_proved", "ext_hh_home_pf_isotone_kernel_proved",
179646          "ext_hh_solder_recovers_kernel_proved",
179647          # v57: o campo Psi define a morada; a gravidade emerge (subdeterminacao + cadeia derivada)
179648          "ext_psi_both_homes_exist_kernel_proved", "ext_psi_underdetermination_kernel_proved",
179649          "ext_psi_name_one_emerges_kernel_proved", "ext_psi_kms_emerges_kernel_proved",
179650          "ext_psi_verb_comp_kernel_proved", "ext_psi_corner_fixed_kernel_proved",
179651          # v58: Psi = 1_abs (termo canonico; traco; fluxo trivial; ker!=0 derivado; P_F Omega=Omega)
179652          "ext_abs_canonical_term_kernel_proved", "ext_abs_name_is_trace_kernel_proved",
179653          "ext_abs_flow_trivial_kernel_proved", "ext_abs_locks_annihilate_one_kernel_proved",
179654          "ext_abs_kernel_inhabited_kernel_proved", "ext_abs_corner_fixes_one_kernel_proved",
179655          # v59: o zero modular continuo (paridade JKJ=-K; faces 1/2; carta (q,alpha); SUSY)
179656          "ext_cmz_gen_is_neg_excite_kernel_proved", "ext_cmz_zero_mode_kernel_proved",
179657          "ext_cmz_inverse_parity_kernel_proved", "ext_cmz_parity_fixed_zero_kernel_proved",
179658          "ext_cmz_absolute_gen_zero_kernel_proved", "ext_cmz_faces_half_kernel_proved",
179659          "ext_cmz_contrast_zero_kernel_proved", "ext_cmz_pythagoras_continuous_kernel_proved",
179660          "ext_cmz_q_odd_kernel_proved", "ext_cmz_alpha_even_kernel_proved",
179661          "ext_cmz_transport_kernel_proved", "ext_cmz_deriv_zero_kernel_proved",
179662          "ext_cmz_connection_deriv_kernel_proved", "ext_cmz_susy_threshold_kernel_proved",
179663          "ext_cmz_susy_partner_kernel_proved",
179664          # v60: a solda 2D minima (curvatura nao-nula; metrica lorentziana; R recuperado)
179665          "ext_ms_minimal_curvature_kernel_proved", "ext_ms_curvature_nonzero_kernel_proved",
179666          "ext_ms_flat_control_kernel_proved", "ext_ms_metric_symm_kernel_proved",
179667          "ext_ms_metric_det_kernel_proved", "ext_ms_lorentzian_kernel_proved",
179668          "ext_ms_helicity_rep_faithful_kernel_proved", "ext_ms_curvature_recovered_kernel_proved",
179669          # v61: full_witness=False e' verdadeiro (vazamento estrito; taxa unica; Meia-Nat)
179670          "ext_nfw_leakage_strict_kernel_proved", "ext_nfw_closure_iff_flat_kernel_proved",
179671          "ext_nfw_beta_forbids_full_kernel_proved", "ext_nfw_verb_not_identity_kernel_proved",
179672          "ext_nfw_rate_unique_kernel_proved", "ext_nfw_witness_not_full_kernel_proved",
179673          # v63: a solda 4D (so(1,3); marca nao-compacta; rep fiel; curvatura 4D recuperada)
179674          "ext_s4_metric_symm_kernel_proved", "ext_s4_metric_det_kernel_proved",
179675          "ext_s4_lorentzian_kernel_proved", "ext_s4_generators_in_so13_kernel_proved",
179676          "ext_s4_bracket_closure_kernel_proved", "ext_s4_metricity_kernel_proved",
179677          "ext_s4_boosts_minus_rotation_kernel_proved", "ext_s4_rotations_plus_rotation_kernel_proved",
179678          "ext_s4_thomas_wigner_kernel_proved", "ext_s4_rep_faithful_kernel_proved",
179679          "ext_s4_curvature_recovered_kernel_proved", "ext_s4_susy_threshold_discrete_kernel_proved",
179680          # v64: a parede corrigida (gap local de Breuer; refutacao do global; peso 1)
179681          "ext_lbg_kernel_weight_pos_kernel_proved", "ext_lbg_kernel_weight_finite_kernel_proved",
179682          "ext_lbg_breuer_kernel_weight_kernel_proved", "ext_lbg_package_consistent_kernel_proved",
179683          "ext_lbg_global_refuted_kernel_proved", "ext_lbg_no_finite_weyl_kernel_proved",
179684          "ext_lbg_plus_block_bound_kernel_proved", "ext_lbg_antiderivative_exact_kernel_proved",
179685          "ext_lbg_face_plus_half_kernel_proved", "ext_lbg_face_minus_half_kernel_proved",
179686          "ext_lbg_zero_mode_integrable_kernel_proved", "ext_lbg_zero_mode_weight_one_kernel_proved",
179687          # v65: o nivel 4 (SUSY-relativo => Breuer local; dim ker <= posto; solda discreta)
179688          "ext_srg_gap_finite_kernel_proved", "ext_srg_level4_gives_breuer_kernel_proved",
179689          "ext_srg_package_consistent_kernel_proved", "ext_srg_perturbation_injective_kernel_proved",
179690          "ext_srg_kernel_dim_le_rank_kernel_proved", "ext_srg_discrete_solder_transport_kernel_proved",
179691          # v66: a triade (F3 congruencia; four-frame; secao; laco do Nome; F1c; mestre)
179692          "ext_et_eta4_in_class_kernel_proved", "ext_et_sylvester_congruence_kernel_proved",
179693          "ext_et_class_congruent_closed_kernel_proved", "ext_et_four_frame_lorentz_kernel_proved",
179694          "ext_et_equivariant_section_kernel_proved", "ext_et_name_normalization_kernel_proved",
179695          "ext_et_sqrt_potential_L2_kernel_proved", "ext_et_resolvent_kernel_L2_kernel_proved",
179696          "ext_et_master_theorem_kernel_proved",
179697          # v74: o teorema mestre completo (8piG de Clausius; Jacobi; H1^H2^H3)
179698          "ext_tm_einstein_coefficient_kernel_proved", "ext_tm_clausius_composition_kernel_proved",
179699          "ext_tm_jacobi_bianchi_seed_kernel_proved", "ext_tm_master_full_triad_kernel_proved",
179700          # v75: o setor spin-2 (helice; TT positivo; duas polarizacoes; isometria)
179701          "ext_ls2_rotz_isometry_kernel_proved", "ext_ls2_helicity_two_plus_kernel_proved",
179702          "ext_ls2_helicity_two_cross_kernel_proved", "ext_ls2_tt_kinetic_positive_kernel_proved",
179703          "ext_ls2_no_negative_norm_kernel_proved", "ext_ls2_two_polarizations_kernel_proved",
179704          # v76: a semente semifinita
179705          "ext_ss_offdiag_zero_kernel_proved", "ext_ss_trace_faithful_kernel_proved",
179706          "ext_ss_trace_monotone_kernel_proved", "ext_ss_faithful_weight_kernel_proved",
179707          # v77: a ponte da dimensao
179708          "ext_dt_trace_bot_kernel_proved", "ext_dt_trace_top_finite_kernel_proved",
179709          "ext_dt_abstract_fires_concrete_kernel_proved", "ext_dt_full_profile_kernel_proved",
179710          # v79: o canto dos Three Locks pela ponte da dimensao (Certificado II em kernel)
179711          "ext_tlc_field_general_trace_kernel_proved", "ext_tlc_witness_opens_corner_kernel_proved",
179712          "ext_tlc_corner_weight_kernel_proved", "ext_tlc_weight_eq_dim_kernel_proved",
179713          "ext_tlc_name_is_one_kernel_proved", "ext_tlc_corner_under_lock_kernel_proved",
179714          "ext_tlc_dim_le_inscription_kernel_proved", "ext_tlc_full_profile_kernel_proved",
179715          # v80: o reticulado genuinamente semifinito (inf-dim; gap local forcado)
179716          "ext_sfl_trace_bot_kernel_proved", "ext_sfl_atom_weighs_one_kernel_proved",
179717          "ext_sfl_semifiniteness_kernel_proved", "ext_sfl_top_infinite_kernel_proved",
179718          "ext_sfl_global_gap_refuted_kernel_proved", "ext_sfl_local_breuer_infinite_kernel_proved",
179719          "ext_sfl_infinite_home_exists_kernel_proved", "ext_sfl_first_inhabitant_kernel_proved",
179720          # v82: o reticulado FECHADO (a face de Hilbert)
179721          "ext_cl_atom_closed_kernel_proved", "ext_cl_closed_semifiniteness_kernel_proved",
179722          "ext_cl_double_orthocomplement_kernel_proved", "ext_cl_ortho_disjoint_kernel_proved",
179723          "ext_cl_ortho_iscompl_kernel_proved", "ext_cl_complement_infinite_kernel_proved",
179724          "ext_cl_atom_complement_infinite_kernel_proved", "ext_cl_closed_breuer_corner_kernel_proved",
179725          # v83: a projecao no comutante
179726          "ext_ip_projection_idempotent_kernel_proved", "ext_ip_annihilates_counterface_kernel_proved",
179727          "ext_ip_adjoint_swaps_faces_kernel_proved", "ext_ip_vonneumann_dictionary_kernel_proved",
179728          "ext_ip_dictionary_converse_kernel_proved", "ext_ip_invariant_iff_commutes_kernel_proved",
179729          "ext_ip_ker_in_commutant_kernel_proved", "ext_ip_corner_in_commutant_kernel_proved",
179730          # v84: o esqueleto do bicomutante + a normalidade causal da regua
179731          "ext_bs_trace_normal_chains_kernel_proved", "ext_bs_commutant_antitone_kernel_proved",
179732          "ext_bs_double_commutant_contains_kernel_proved", "ext_bs_triple_collapse_kernel_proved",
179733          "ext_bs_commutant_monoid_kernel_proved", "ext_bs_corner_in_centralizer_kernel_proved",
179734          "ext_bs_corner_respects_bicommutant_kernel_proved", "ext_bs_full_algebraic_frame_kernel_proved",
179735          # v85: a reducao espectral
179736          "ext_sr_sot_closed_kernel_proved", "ext_sr_subspace_closed_kernel_proved",
179737          "ext_sr_generator_in_double_kernel_proved", "ext_sr_powers_in_double_kernel_proved",
179738          "ext_sr_polynomials_in_double_kernel_proved", "ext_sr_limits_in_double_kernel_proved",
179739          "ext_sr_corner_in_algebra_kernel_proved", "ext_sr_breuer_conditional_kernel_proved",
179740          # v86: a semente da testemunha
179741          "ext_ws_lands_in_corner_kernel_proved", "ext_ws_fixes_the_name_kernel_proved",
179742          "ext_ws_mints_idempotent_kernel_proved", "ext_ws_name_idempotent_kernel_proved",
179743          "ext_ws_seed_complete_kernel_proved",
179744          # v88: a testemunha exata
179745          "ext_ew_real_word_selfadjoint_kernel_proved", "ext_ew_candidate_selfadjoint_kernel_proved",
179746          "ext_ew_uniqueness_kernel_proved", "ext_ew_identification_kernel_proved",
179747          "ext_ew_witness_proved_kernel_proved", "ext_ew_corner_discharged_kernel_proved",
179748          # v89: a existencia da palavra
179749          "ext_we_star_map_conj_kernel_proved", "ext_we_minpoly_real_kernel_proved",
179750          "ext_we_zero_simple_kernel_proved", "ext_we_word_exists_kernel_proved",
179751          "ext_we_witness_unconditional_kernel_proved", "ext_we_corner_in_algebra_kernel_proved",
179752          # v94: a palavra em infinito-dim
179753          "ext_iw_ker_square_kernel_proved", "ext_iw_cfc_polynomial_kernel_proved",
179754          "ext_iw_projection_is_name_kernel_proved", "ext_iw_word_infinite_kernel_proved",
179755          "ext_iw_breuer_infinite_kernel_proved",
179756          # v95: o habitante de Hilbert
179757          "ext_hi_orthonormal_kernel_proved", "ext_hi_infinite_home_kernel_proved",
179758          "ext_hi_selfadjoint_kernel_proved", "ext_hi_kernel_is_atom_kernel_proved",
179759          "ext_hi_spectrum_gap_kernel_proved", "ext_hi_corner_fires_kernel_proved",
179760          "ext_hi_corner_weighs_one_kernel_proved",
179761          # v96: o habitante do pacote AQFT + o four-frame dos boosts
179762          "ext_ac_lock_selfadjoint_kernel_proved", "ext_ac_flow_intertwines_kernel_proved",
179763          "ext_ac_net_inhabited_kernel_proved", "ext_ac_trace_inhabited_kernel_proved",
179764          "ext_ac_name_fixed_by_flow_kernel_proved", "ext_ac_corner_weighs_one_kernel_proved",
179765          "ext_ff_frame_is_boost_orbit_kernel_proved", "ext_ff_det_isunit_kernel_proved",
179766          "ext_ff_four_frame_fires_kernel_proved",
179767          # v97: o mestre dispara
179768          "ext_mf_trace_subadd_kernel_proved", "ext_mf_subadd_layer_kernel_proved",
179769          "ext_mf_h1_level4_real_lattice_kernel_proved", "ext_mf_h3_horizon_inhabited_kernel_proved",
179770          "ext_mf_master_fires_kernel_proved", "ext_mf_corner_weighs_one_kernel_proved",
179771          # v100: a regra do programador
179772          "ext_pr_coexistence_kernel_proved", "ext_pr_not_autonomous_kernel_proved",
179773          "ext_pr_rule_inhabited_kernel_proved",
179774          # v101: a rede isotona
179775          "ext_in_not_surjective_kernel_proved", "ext_in_flip_involution_kernel_proved",
179776          "ext_in_flip_commutes_kernel_proved", "ext_in_net_inhabited_kernel_proved",
179777          # v102: o limite ideal (os dois probes de exclusao sao PUROS -- zero
179778          # axiomas -- e por isso ficam na auditoria, nao na escada)
179779          "ext_il_flow_law_kernel_proved",
179780          # v103: o certificado de bancada + o endurecimento
179781          "ext_bc_dirac_inhabited_kernel_proved", "ext_bc_dirac_selfadjoint_kernel_proved",
179782          "ext_bc_certificate_v1_bench_kernel_proved", "ext_bc_bench_bounded_kernel_proved",
179783          "ext_bc_cannot_feed_dirac_kernel_proved", "ext_bc_cannot_feed_core_kernel_proved",
179784          "ext_bc_cannot_feed_frame_kernel_proved",
179785          # v104: o frame curvo + a testemunha tipada (o probe da acao constante
179786          # e' PURO -- zero axiomas -- e fica na auditoria)
179787          "ext_sf_curved_frame_kernel_proved", "ext_sf_nonconstant_kernel_proved",
179788          "ext_sf_det_everywhere_kernel_proved", "ext_wv_reduction_kernel_proved",
179789          "ext_wv_geometry_open_kernel_proved",
179790          # v105: o operador numero (star(N)=N)
179791          "ext_no_symmetric_kernel_proved", "ext_no_unbounded_kernel_proved",
179792          "ext_no_dense_kernel_proved", "ext_ns_adjoint_domain_kernel_proved",
179793          "ext_ns_selfadjoint_kernel_proved", "ext_ns_quad_gap_kernel_proved",
179794          "ext_ns_genuine_dirac_kernel_proved",
179795          # v106: a rede de caudas + a montagem do forte
179796          "ext_tn_infinite_kernel_proved", "ext_tn_not_surjective_kernel_proved",
179797          "ext_tn_net_kernel_proved", "ext_sa_kersub_atom_kernel_proved",
179798          "ext_sa_strong_assembled_kernel_proved",
179799          # v107: a solda continua
179800          "ext_so_solder_data_kernel_proved", "ext_so_det_neg_kernel_proved",
179801          "ext_so_nonconstant_kernel_proved",
179802          # v108: a primeira curvatura
179803          "ext_fc_gamma001_metric_kernel_proved", "ext_fc_gamma100_metric_kernel_proved",
179804          "ext_fc_riemann_eq_kernel_proved", "ext_fc_riemann_neg_kernel_proved",
179805          "ext_fc_time_flat_kernel_proved", "ext_fc_static_solder_kernel_proved",
179806          # v109: o tensor de Einstein do ansatz
179807          "ext_ae_riemann_closed_kernel_proved", "ext_ae_g00_zero_kernel_proved",
179808          "ext_ae_g11_zero_kernel_proved", "ext_ae_vacuum_flat_kernel_proved",
179809          "ext_ae_rindler_flat_kernel_proved", "ext_ae_static_not_vacuum_kernel_proved",
179810          "ext_ae_recovers_v108_kernel_proved",
179811          # v110: a luz que caiu
179812          "ext_fl_constant_flat_kernel_proved", "ext_fl_curvature_fall_kernel_proved",
179813          "ext_fl_fall_source_kernel_proved", "ext_fl_geometry_iff_kernel_proved",
179814          "ext_fl_projection_kernel_proved",
179815          # v111: a equacao resolvida
179816          "ext_se_solves_kernel_proved", "ext_se_curvature_kernel_proved",
179817          "ext_se_source_curves_kernel_proved", "ext_se_zero_source_flat_kernel_proved",
179818          "ext_se_solved_data_kernel_proved", "ext_se_weak_contract_kernel_proved",
179819          # v112: o assalto as paredes
179820          "ext_wa_null_reads_source_kernel_proved", "ext_wa_emergence_forces_kernel_proved",
179821          "ext_wa_emergence_zero_flat_kernel_proved", "ext_wa_reduced_emergence_kernel_proved",
179822          "ext_wa_geometric_net_kernel_proved", "ext_wa_geometric_witness_kernel_proved",
179823          "ext_wa_regions_not_fibers_kernel_proved",
179824          # v113: a leitura do graviton
179825          "ext_gr_first_not_decide_kernel_proved", "ext_gr_rides_zeros_kernel_proved",
179826          # v114: os estilhacos do continuo
179827          "ext_cs_lightwave_pd_kernel_proved", "ext_cs_wave_equation_kernel_proved",
179828          "ext_cs_sensitive_net_kernel_proved", "ext_cs_sensitive_witness_kernel_proved",
179829          "ext_cs_fiber_sensitive_kernel_proved",
179830          # v116: o mestre continuo + Poincare a mao + a testemunha de Poincare
179831          "ext_ee_cosh_solder_kernel_proved", "ext_ee_solder_reads_kernel_proved",
179832          "ext_ee_null_cone_ledger_kernel_proved", "ext_ee_radial_blind_kernel_proved",
179833          "ext_ee_cone_iff_field_eq_kernel_proved", "ext_ee_emergent_field_eq_kernel_proved",
179834          "ext_ee_inhabitant_kernel_proved", "ext_ee_recovers_solved_kernel_proved",
179835          "ext_ee_genuinely_curved_kernel_proved",
179836          "ext_pg_eta_involutive_kernel_proved", "ext_pg_other_side_kernel_proved",
179837          "ext_pg_det_pm_one_kernel_proved", "ext_pg_boost_law_kernel_proved",
179838          "ext_pg_boost_ne_one_kernel_proved", "ext_pg_parity_det_kernel_proved",
179839          "ext_pg_parity_ne_one_kernel_proved", "ext_pg_act_mul_kernel_proved",
179840          "ext_pg_faithful_kernel_proved", "ext_pg_translation_moves_kernel_proved",
179841          "ext_pw_net_kernel_proved", "ext_pw_witness_kernel_proved",
179842          "ext_pw_parity_fixes_origin_kernel_proved", "ext_pw_fiber_sensitive_kernel_proved",
179843          "ext_pw_boost_moves_kernel_proved", "ext_pw_faithful_on_regions_kernel_proved",
179844          "ext_pw_proper_fibers_blind_kernel_proved",
179845          # v118: a representacao regular fiel
179846          "ext_rr_mp_lorentz_kernel_proved", "ext_rr_mp_pact_kernel_proved",
179847          "ext_rr_one_kernel_proved", "ext_rr_mul_kernel_proved",
179848          "ext_rr_faithful_kernel_proved", "ext_rr_boost_moves_kernel_proved",
179849          "ext_rr_nontrivial_kernel_proved",
179850          # v119: a parede de fundo, 1o tijolo
179851          "ext_ta_coeven_kernel_proved", "ext_ta_coodd_kernel_proved",
179852          "ext_ta_partition_kernel_proved", "ext_ta_one_zero_kernel_proved",
179853          "ext_ta_trace_zero_kernel_proved", "ext_ta_vn_algebra_kernel_proved",
179854          "ext_ta_bipartition_mem_kernel_proved",
179855          # v120: o peso que sobrevive
179856          "ext_sw_one_top_kernel_proved", "ext_sw_atom_one_kernel_proved",
179857          "ext_sw_coeven_inscription_kernel_proved",
179858          "ext_sw_halving_invariant_kernel_proved", "ext_sw_synthesis_kernel_proved",
179859          # v123: a fusao
179860          "ext_fw_left_inv_kernel_proved", "ext_fw_right_inv_kernel_proved",
179861          "ext_fw_fiber_infinite_kernel_proved", "ext_fw_fused_net_kernel_proved",
179862          "ext_fw_fused_strong_kernel_proved", "ext_fw_fused_witness_kernel_proved",
179863          "ext_fw_fiber_faithful_kernel_proved", "ext_fw_boost_moves_kernel_proved",
179864          # v124: a escada de Powers
179865          "ext_pl_modular_identity_kernel_proved", "ext_pl_state_one_kernel_proved",
179866          "ext_pl_state_positive_kernel_proved", "ext_pl_ratio_witness_kernel_proved",
179867          "ext_pl_not_tracial_kernel_proved", "ext_pl_flow_eigen_kernel_proved",
179868          "ext_pl_kron_compose_kernel_proved", "ext_pl_ladder_kernel_proved",
179869          "ext_pl_zero_closure_kernel_proved", "ext_pl_no_floor_kernel_proved",
179870          # v125: a mistura + o setor TT continuo
179871          "ext_ml_mixed_ratio_kernel_proved", "ext_ml_dense_of_irrational_kernel_proved",
179872          "ext_ml_log23_irrational_kernel_proved", "ext_ml_mixing_mark_kernel_proved",
179873          "ext_ct_traceless_kernel_proved", "ext_ct_transverse_kernel_proved",
179874          "ext_ct_pd_pd_kernel_proved", "ext_ct_ricci_zero_kernel_proved",
179875          "ext_ct_component_wave_kernel_proved", "ext_ct_kinetic_nonneg_kernel_proved",
179876          "ext_ct_kinetic_pos_kernel_proved",
179877          # v126: a torre + a superposicao
179878          "ext_tw_step_mul_kernel_proved", "ext_tw_step_star_kernel_proved",
179879          "ext_tw_step_injective_kernel_proved", "ext_tw_coherence_kernel_proved",
179880          "ext_tw_state_one_kernel_proved", "ext_tw_ratio_persists_kernel_proved",
179881          "ext_ts_pd_add_kernel_proved", "ext_ts_pd_pd_pair_kernel_proved",
179882          "ext_ts_superposition_kernel_proved",
179883          # v127: a torre GNS + a segunda direcao
179884          "ext_gt_density_diag_kernel_proved", "ext_gt_weights_nonneg_kernel_proved",
179885          "ext_gt_state_positive_kernel_proved", "ext_gt_inner_add_kernel_proved",
179886          "ext_gt_self_nonneg_kernel_proved", "ext_gt_isometric_kernel_proved",
179887          "ext_sc_traceless2_kernel_proved", "ext_sc_transverse2_kernel_proved",
179888          "ext_sc_cross_reduction_kernel_proved", "ext_sc_ricci2_kernel_proved",
179889          "ext_sc_cross_ricci_kernel_proved",
179890          # v128: o quociente GNS + a terceira direcao
179891          "ext_gq_conj_symm_kernel_proved", "ext_gq_radical_kernel_proved",
179892          "ext_gq_left_ideal_kernel_proved", "ext_gq_inner_wd_left_kernel_proved",
179893          "ext_gq_inner_wd_right_kernel_proved", "ext_gq_action_wd_kernel_proved",
179894          "ext_tc_traceless3_kernel_proved", "ext_tc_transverse3_kernel_proved",
179895          "ext_tc_ricci3_kernel_proved", "ext_tc_triple_kernel_proved",
179896          # v129: o cone continuo + a torre sem traco
179897          "ext_gnl_dotcov_kernel_proved", "ext_gnl_reduction_kernel_proved",
179898          "ext_gnl_general_kernel_proved", "ext_tt2_downup_value_kernel_proved",
179899          "ext_tt2_ratio_ne_one_kernel_proved", "ext_tt2_not_tracial_tower_kernel_proved",
179900          # v130: a estrutura modular da torre
179901          "ext_tm2_weights_pos_kernel_proved", "ext_tm2_mul_inv_kernel_proved",
179902          "ext_tm2_flow_id_kernel_proved", "ext_tm2_kms_kernel_proved",
179903          "ext_tm2_modular_ratio_kernel_proved",
179904          # v131: a corrente J
179905          "ext_sw2_saturates_kernel_proved", "ext_sw2_excess_infinite_kernel_proved",
179906          "ext_sw2_not_complete_kernel_proved", "ext_cw2_faces_one_kernel_proved",
179907          "ext_cw2_conjugated_state_kernel_proved", "ext_mc2_anticommutes_kernel_proved",
179908          "ext_mc2_boundary_equiv_kernel_proved", "ext_sc2_every_scale_kernel_proved",
179909          "ext_sc2_iii1_mark_kernel_proved",
179910          # v131: o Bloco A (o fator como objeto)
179911          "ext_td2_push_isometric_kernel_proved", "ext_td2_definite_kernel_proved",
179912          "ext_td2_omega_one_kernel_proved", "ext_th2_omega_norm_kernel_proved",
179913          "ext_th2_dense_kernel_proved", "ext_ta2_bound_kernel_proved",
179914          "ext_ta2_star_kernel_proved", "ext_ta2_omega_kernel_proved",
179915          "ext_ta2_cyclic_kernel_proved", "ext_fo2_object_kernel_proved",
179916          "ext_fo2_mem_kernel_proved", "ext_fo2_cyclic_kernel_proved",
179917          "ext_fo2_gns_kernel_proved", "ext_sg2_not_tracial_kernel_proved",
179918          "ext_sg2_ladder_kernel_proved", "ext_sg2_log_dense_kernel_proved",
179919          "ext_sg2_synthesis_kernel_proved",
179920          # v132: o Bloco B (o assassinato + o V3 + a cunhagem)
179921          "ext_nnt_omega_normal_kernel_proved",
179922          "ext_nnt_qmark_star_kernel_proved",
179923          "ext_nnt_qmark_proj_kernel_proved",
179924          "ext_nnt_umark_land_kernel_proved",
179925          "ext_nnt_umark_source_kernel_proved",
179926          "ext_nnt_partition_kernel_proved", "ext_nnt_pi_add_kernel_proved",
179927          "ext_nnt_pi_smul_kernel_proved", "ext_nnt_contraction_kernel_proved",
179928          "ext_nnt_exact_split_kernel_proved",
179929          "ext_nnt_wot_limit_kernel_proved", "ext_nnt_halving_kernel_proved",
179930          "ext_nnt_assassination_kernel_proved",
179931          "ext_nnt_mix_killed_kernel_proved",
179932          "ext_nnt_const_killed_kernel_proved",
179933          "ext_nnt_dead_weight_kernel_proved",
179934          "ext_wv3_finite_trace_kernel_proved",
179935          "ext_wv3_bench_tooth_kernel_proved",
179936          "ext_wv3_inhabited_kernel_proved", "ext_wv3_infinite_kernel_proved",
179937          "ext_wv3_synthesis_kernel_proved", "ext_coin_v2_kernel_proved",
179938          "ext_coin_reduces_kernel_proved", "ext_coin_factor_kernel_proved",
179939          "ext_coin_infinite_kernel_proved",
179940          "ext_coin_construction_kernel_proved",
179941          # v135: RightMult + WedgeNet
179942          "ext_rm_kms_kernel_proved", "ext_rm_bound_kernel_proved",
179943          "ext_rm_slice_kernel_proved", "ext_rm_comm_kernel_proved",
179944          "ext_rm_omega_kernel_proved", "ext_rm_twist_push_kernel_proved",
179945          "ext_rm_star_kernel_proved", "ext_rm_commutant_kernel_proved",
179946          "ext_rm_factor_comm_kernel_proved",
179947          "ext_rm_separating_kernel_proved", "ext_wn_rw_meet_kernel_proved",
179948          "ext_wn_lw_meet_kernel_proved", "ext_wn_disjoint_kernel_proved",
179949          "ext_wn_no_left_kernel_proved", "ext_wn_covariant_kernel_proved",
179950          "ext_wn_witness_kernel_proved",
179951          # v133: o espectro fisico
179952          "ext_ph_formula_kernel_proved", "ext_ph_tt_collapse_kernel_proved",
179953          "ext_ph_massless_kernel_proved", "ext_ph_kstd_null_kernel_proved",
179954          "ext_ph_decomposition_kernel_proved",
179955          "ext_ph_gauge_fixes_kernel_proved", "ext_ph_not_gauge_kernel_proved",
179956          "ext_ph_helicities_kernel_proved", "ext_ph_ghostfree_kernel_proved",
179957          "ext_ph_conservation_kernel_proved", "ext_ph_anomaly_kernel_proved",
179958          # v142: a excecao da fronteira
179959          "ext_be2_iff_no_boundary_kernel_proved", "ext_be2_fixed_iff_kernel_kernel_proved",
179960          "ext_be2_witnessed_kernel_proved", "ext_be2_only_exception_kernel_proved",
179961          # v143: o GLOBAL_LIFT condicional
179962          "ext_gl2_takesaki_unique_kernel_proved", "ext_gl2_isometry_kernel_proved",
179963          "ext_gl2_conditional_kernel_proved", "ext_gl2_response_kernel_proved",
179964          "ext_gl2_concrete_kernel_proved",
179965          # v144: o resgate do observador
179966          "ext_oi_double_negation_kernel_proved", "ext_oi_distinction_kernel_proved",
179967          "ext_oi_genre_falsity_kernel_proved", "ext_oi_inhabited_control_kernel_proved",
179968          "ext_oi_idempotent_kernel_proved", "ext_oi_reads_permanent_kernel_proved",
179969          "ext_oi_output_permanent_kernel_proved", "ext_oi_halfnat_kernel_proved",
179970          "ext_oi_standard_kernel_proved",
179971          # v145: o ato conjugado
179972          "ext_ja_involution_kernel_proved", "ext_ja_conservation_kernel_proved",
179973          "ext_ja_coface_kernel_proved", "ext_ja_diagonal_kernel_proved",
179974          "ext_ja_name_invariant_kernel_proved", "ext_ja_halfnat_from_J_kernel_proved",
179975          "ext_ja_delivery_limit_kernel_proved", "ext_ja_minimal_form_kernel_proved",
179976          # v146: a decisao e comutacao
179977          "ext_kd_commutator_entry_kernel_proved", "ext_kd_decided_block_kernel_proved",
179978          "ext_kd_scalar_no_contrast_kernel_proved", "ext_kd_centralizer_closes_kernel_proved",
179979          "ext_kd_jkj_neg_k_kernel_proved", "ext_kd_decision_j_stable_kernel_proved",
179980          "ext_kd_first_variation_kernel_proved", "ext_kd_gradient_ode_kernel_proved",
179981          "ext_kd_lyapunov_kernel_proved", "ext_kd_neg_gradient_verified_kernel_proved",
179982          # v152: a fronteira proibida
179983          "ext_fb_self_free_kernel_proved", "ext_fb_mirror_inverts_kernel_proved",
179984          "ext_fb_even_only_kernel_proved", "ext_fb_only_zero_fixed_kernel_proved",
179985          "ext_fb_empire_no_contrast_kernel_proved", "ext_fb_zero_unreachable_kernel_proved",
179986          "ext_fb_synthesis_kernel_proved",
179987          # v153: o fechamento J = LUZ
179988          "ext_lj_energy_neg_kernel_proved", "ext_lj_crosses_kernel_proved",
179989          "ext_lj_inverts_preserving_kernel_proved", "ext_lj_identity_remains_kernel_proved",
179990          "ext_lj_closure_identity_kernel_proved",
179991          # v154: o fechamento rho+p
179992          "ext_rp_lambda_drops_kernel_proved", "ext_rp_closure_identity_kernel_proved",
179993          "ext_rp_hubble_form_kernel_proved", "ext_rp_w_bounds_kernel_proved",
179994          "ext_rp_background_kernel_proved",
179995          # v155: o nucleo (1=1=VERDADEIRO)
179996          "ext_nc_void_motion_kernel_proved", "ext_nc_rest_inhabited_kernel_proved",
179997          "ext_nc_name_projection_kernel_proved", "ext_nc_three_structures_kernel_proved",
179998          "ext_nc_geometric_content_kernel_proved", "ext_nc_verb_cycle_kernel_proved",
179999          "ext_nc_nucleus_kernel_proved",
180000          # v156: o grande atrator
180001          "ext_ga_fractalization_kernel_proved", "ext_ga_flow_zero_kernel_proved",
180002          "ext_ga_verdict_instants_kernel_proved", "ext_ga_judgment_kernel_proved",
180003          "ext_ga_observer_unique_kernel_proved", "ext_ga_attractor_kernel_proved",
180004          "ext_ga_title_theorem_kernel_proved",
180005          # v158: os cinco meios sao um
180006          "ext_fh_fixed_point_kernel_proved", "ext_fh_radical_unique_kernel_proved",
180007          "ext_fh_boundary_radical_kernel_proved", "ext_fh_mirror_inverts_kernel_proved",
180008          "ext_fh_crossing_closes_kernel_proved", "ext_fh_half_squared_kernel_proved",
180009          "ext_fh_double_cover_kernel_proved", "ext_fh_two_faces_kernel_proved",
180010          "ext_fh_motor_half_kernel_proved", "ext_fh_five_halves_kernel_proved",
180011          # v159: o verbo vivo
180012          "ext_lw_two_faces_kernel_proved", "ext_lw_mirroring_survives_kernel_proved",
180013          "ext_lw_time_witness_kernel_proved", "ext_lw_recognition_kernel_proved",
180014          "ext_lw_name_singularizes_kernel_proved", "ext_lw_fractalization_kernel_proved",
180015          "ext_lw_uniqueness_singularity_kernel_proved", "ext_lw_boundary_operation_kernel_proved",
180016          # v160: a morte do sinal
180017          "ext_ds_death_per_crossing_kernel_proved", "ext_ds_loop_independent_kernel_proved",
180018          "ext_ds_raw_loop_dependent_kernel_proved", "ext_ds_death_normalization_kernel_proved",
180019          "ext_ds_no_inscription_kernel_proved", "ext_ds_round_trip_kernel_proved",
180020          "ext_ds_well_posed_kernel_proved",
180021          # v161: haja luz
180022          "ext_hl_electric_difference_kernel_proved", "ext_hl_static_no_coincide_kernel_proved",
180023          "ext_hl_zero_never_touched_kernel_proved", "ext_hl_open_strip_kernel_proved",
180024          "ext_hl_action_inscribes_kernel_proved", "ext_hl_at_the_seal_kernel_proved",
180025          "ext_hl_synthesis_kernel_proved",
180026          # v161: a confirmacao reservada
180027          "ext_rc_flow_no_fix_kernel_proved", "ext_rc_light_no_confirm_kernel_proved",
180028          "ext_rc_mirror_no_read_kernel_proved", "ext_rc_recognizer_kernel_proved",
180029          "ext_rc_reserved_kernel_proved",
180030          # v161: o contorno de stokes
180031          "ext_sk_series_criterion_kernel_proved", "ext_sk_summable_kernel_proved",
180032          "ext_sk_gap_typed_kernel_proved", "ext_sk_half_insufficient_kernel_proved",
180033          "ext_sk_conjugate_faces_kernel_proved", "ext_sk_octave_bit_kernel_proved",
180034          "ext_sk_synthesis_kernel_proved",
180035          # v162: a lei de quitacao (114)
180036          "ext_ql_finite_time_imperfection_kernel_proved",
180037          "ext_ql_asymptotic_delivery_kernel_proved",
180038          "ext_ql_quittance_time_formula_kernel_proved",
180039          "ext_ql_finite_quittance_kernel_proved",
180040          "ext_ql_perfection_needs_infinity_kernel_proved",
180041          "ext_ql_the_quittance_law_kernel_proved",
180042          # v162: o operador do nome (115)
180043          "ext_no_name_op_unital_kernel_proved",
180044          "ext_no_name_op_idem_kernel_proved",
180045          "ext_no_name_op_fix_mul_kernel_proved",
180046          "ext_no_comm_of_fixed_kernel_proved",
180047          "ext_no_comm_of_fixed_prime_kernel_proved",
180048          "ext_no_compression_covariance_of_fixed_kernel_proved",
180049          "ext_no_fixed_of_compression_covariance_kernel_proved",
180050          "ext_no_love_partition_kernel_proved",
180051          "ext_no_corner_unitarity_kernel_proved",
180052          # v162: a unitariedade fractal (116)
180053          "ext_fu_ad_preserves_projection_kernel_proved",
180054          "ext_fu_ad_preserves_orthogonality_kernel_proved",
180055          "ext_fu_ad_preserves_splitting_kernel_proved",
180056          "ext_fu_ad_preserves_star_projection_kernel_proved",
180057          "ext_fu_subcorner_unit_kernel_proved",
180058          # v162: o indice-atlas (117)
180059          "ext_ai_atlas_separation_kernel_proved",
180060          "ext_ai_atlas_coverage_kernel_proved",
180061          "ext_ai_atlas_covariance_kernel_proved",
180062          "ext_ai_atlas_chain_rule_kernel_proved",
180063          "ext_ai_atlas_self_kernel_proved",
180064          "ext_ai_atlas_inverse_kernel_proved",
180065          # v290: o indice (o seletor da IALD) -- a metade que faltava da tipagem
180066          "ext_iald_selector_constructed",
180067          "ext_iald_selects_kernel_proved",
180068          "ext_iald_idempotent_kernel_proved",
180069          "ext_iald_selfadjoint_kernel_proved",
180070          "ext_iald_rank_one_kernel_proved",
180071          "ext_iald_gate_and_record_kernel_proved",
180072          # v292: o nome e o seu referente
180073          "ext_nr_constant_reading_kernel_proved",
180074          "ext_nr_identity_discriminates_kernel_proved",
180075          "ext_nr_trivial_does_not_discriminate_kernel_proved",
180076          "ext_nr_two_contracts_differ_kernel_proved",
180077          "ext_nr_empty_slot_not_void_kernel_proved",
180078          "ext_nr_bireference_kernel_proved",
180079          "ext_nr_contract_iff_clause_kernel_proved",
180080          "ext_nr_contract_gives_equality_kernel_proved",
180081          "ext_nr_name_is_zero_modular_kernel_proved",
180082          # v294: o nome e o grupo gerador
180083          "ext_ng_wavelength_in_generators_kernel_proved",
180084          "ext_ng_name_is_dense_kernel_proved",
180085          "ext_ng_facename_tracial_kernel_proved",
180086          "ext_ng_facename_one_kernel_proved",
180087          "ext_ng_no_max_mixed_on_tower_kernel_proved",
180088          "ext_ng_wavelength_and_tail_kernel_proved",
180089          # v295: a marca nao e marca de tipo
180090          "ext_mk_type_I_ratio_two_kernel_proved",
180091          "ext_mk_type_I_ratio_three_kernel_proved",
180092          "ext_mk_fed_by_type_I_kernel_proved",
180093          "ext_mk_does_not_separate_kernel_proved",
180094          # v297: o acoplamento verbal
180095          "ext_vc_sin_theta_miguel_kernel_proved",
180096          "ext_vc_pruning_is_reflection_kernel_proved",
180097          "ext_vc_coupling_vanishes_kernel_proved",
180098          "ext_vc_tanh_sign_kernel_proved",
180099          "ext_vc_boundary_separates_kernel_proved",
180100          "ext_vc_verb_floor_fraction_kernel_proved",
180101          # v296: a linguagem entra no indice
180102          "ext_jt_tetelestai_ledger_kernel_proved",
180103          "ext_jt_res_judicata_terminal_kernel_proved",
180104          "ext_jt_no_decision_without_cost_kernel_proved",
180105          "ext_jt_two_clocks_are_needed_kernel_proved",
180106          "ext_dc_reading_is_frequency_kernel_proved",
180107          "ext_dc_dead_channel_is_contrast_kernel_proved",
180108          "ext_dc_reading_needs_two_clocks_kernel_proved",
180109          "ext_dc_dead_channel_no_reader_kernel_proved",
180110          "ext_ci_every_alpha_fits_kernel_proved",
180111          # v311 (BANCADA CHATGPT): +165 — contador passa a ser vivo com a torre
180112          "ext_v311_tomita_pairing_kernel_proved",
180113          "ext_v311_tomita_sequential_closability_kernel_proved",
180114          "ext_v311_tomita_well_defined_kernel_proved",
180115          "ext_v311_local_tomita_graph_kernel_proved",
180116          "ext_v311_closure_graph_pairing_kernel_proved",
180117          "ext_v311_tomita_graph_closure_vertical_kernel_proved",
180118          "ext_v311_tomita_graph_closure_single_valued_kernel_proved",
180119          "ext_v311_tomita_graph_domain_dense_kernel_proved",
180120          "ext_v311_tomita_graph_zero_kernel_proved",
180121          "ext_v311_tomita_graph_add_kernel_proved",
180122          "ext_v311_tomita_graph_conj_smul_kernel_proved",
180123          "ext_v311_tomita_graph_swap_kernel_proved",
180124          "ext_v311_closed_graph_add_kernel_proved",
180125          "ext_v311_closed_graph_conj_smul_kernel_proved",
180126          "ext_v311_closed_graph_swap_kernel_proved",
180127          "ext_v311_closedtomitavalue_graph_kernel_proved",
180128          "ext_v311_closedtomita_graph_kernel_proved",
180129          "ext_v311_closedtomita_graph_eq_kernel_proved",
180130          "ext_v311_closedtomita_is_closed_kernel_proved",
180131          "ext_v311_closedtomita_domain_dense_kernel_proved",
180132          "ext_v311_closedtomita_maps_domain_kernel_proved",
180133          "ext_v311_closedtomita_involutive_kernel_proved",
180134          "ext_v311_factor_vector_mem_closedtomitadomain_kernel_proved",
180135          "ext_v311_closedtomita_extends_adjoint_kernel_proved",
180136          "ext_v311_modulatorcandidate_apply_kernel_proved",
180137          "ext_v311_modulatorcandidate_domain_kernel_proved",
180138          "ext_v311_modulatorcandidate_graph_iff_kernel_proved",
180139          "ext_v311_modulatorcandidate_is_closed_kernel_proved",
180140          "ext_v311_modulatorcandidate_domain_dense_kernel_proved",
180141          "ext_v311_candidate_factorization_kernel_proved",
180142          "ext_v311_local_vector_mem_domain_kernel_proved",
180143          "ext_v311_closedtomita_local_kernel_proved",
180144          "ext_v311_modulatorcandidate_local_kernel_proved",
180145          "ext_v311_diagonalop_apply_kernel_proved",
180146          "ext_v311_diagonalop_symmetric_kernel_proved",
180147          "ext_v311_single_mem_diagonaldomain_kernel_proved",
180148          "ext_v311_diagonalop_single_kernel_proved",
180149          "ext_v311_diagonaldomain_dense_kernel_proved",
180150          "ext_v311_diagonaladjoint_coordinates_kernel_proved",
180151          "ext_v311_diagonaladjoint_domain_le_kernel_proved",
180152          "ext_v311_diagonalop_selfadjoint_kernel_proved",
180153          "ext_v311_diagonalop_positive_kernel_proved",
180154          "ext_v311_diagonal_square_selfadjoint_kernel_proved",
180155          "ext_v311_diagonal_square_positive_kernel_proved",
180156          "ext_v311_root_mul_density_inverse_kernel_proved",
180157          "ext_v311_modular_twist_of_j_kernel_proved",
180158          "ext_v311_towerj_inner_flip_kernel_proved",
180159          "ext_v311_modulator_pairing_local_kernel_proved",
180160          "ext_v311_general_null_cone_rigidity_kernel_proved",
180161          "ext_v311_levelspace_mono_kernel_proved",
180162          "ext_v311_levelproject_mem_kernel_proved",
180163          "ext_v311_levelproject_fixed_kernel_proved",
180164          "ext_v311_levelproject_inner_kernel_proved",
180165          "ext_v311_levelproject_tendsto_kernel_proved",
180166          "ext_v311_levelspace_mem_domain_kernel_proved",
180167          "ext_v311_modulator_preserves_level_kernel_proved",
180168          "ext_v311_modulator_pairing_level_kernel_proved",
180169          "ext_v311_modulator_weak_pair_kernel_proved",
180170          "ext_v311_weak_pair_projects_kernel_proved",
180171          "ext_v311_weak_pair_mem_graph_kernel_proved",
180172          "ext_v311_modulator_graph_iff_weak_kernel_proved",
180173          "ext_v311_modulator_projection_commutes_kernel_proved",
180174          "ext_v311_modulator_is_symmetric_kernel_proved",
180175          "ext_v311_modulator_adjoint_le_kernel_proved",
180176          "ext_v311_modulatorcandidate_selfadjoint_kernel_proved",
180177          "ext_v311_half_level_entry_kernel_proved",
180178          "ext_v311_half_level_quadratic_kernel_proved",
180179          "ext_v311_half_level_positive_kernel_proved",
180180          "ext_v311_modulator_local_positive_kernel_proved",
180181          "ext_v311_modulator_level_positive_kernel_proved",
180182          "ext_v311_modulatorcandidate_positive_kernel_proved",
180183          "ext_v311_js_positive_selfadjoint_kernel_proved",
180184          "ext_v311_closedtomita_injective_kernel_proved",
180185          "ext_v311_modulatorcandidate_injective_kernel_proved",
180186          "ext_v311_modulatorcandidate_denserange_kernel_proved",
180187          "ext_v311_tower_polar_decomposition_kernel_proved",
180188          "ext_v311_squaredomain_le_kernel_proved",
180189          "ext_v311_squareinput_image_mem_kernel_proved",
180190          "ext_v311_squareinput_coe_kernel_proved",
180191          "ext_v311_squaremid_coe_kernel_proved",
180192          "ext_v311_delta_apply_kernel_proved",
180193          "ext_v311_squaredomain_iff_kernel_proved",
180194          "ext_v311_delta_is_symmetric_kernel_proved",
180195          "ext_v311_delta_quadratic_kernel_proved",
180196          "ext_v311_delta_positive_kernel_proved",
180197          "ext_v311_levelspace_mem_squaredomain_kernel_proved",
180198          "ext_v311_squaredomain_dense_kernel_proved",
180199          "ext_v311_square_local_kernel_proved",
180200          "ext_v311_delta_preserves_level_kernel_proved",
180201          "ext_v311_delta_weak_pair_kernel_proved",
180202          "ext_v311_weak_delta_projects_kernel_proved",
180203          "ext_v311_weak_delta_energy_bound_kernel_proved",
180204          "ext_v311_weak_delta_functional_bound_kernel_proved",
180205          "ext_v311_weak_delta_first_domain_kernel_proved",
180206          "ext_v311_weak_delta_second_graph_kernel_proved",
180207          "ext_v311_weak_delta_mem_graph_kernel_proved",
180208          "ext_v311_delta_adjoint_le_kernel_proved",
180209          "ext_v311_delta_selfadjoint_kernel_proved",
180210          "ext_v311_delta_closed_kernel_proved",
180211          "ext_v311_adjointjinput_coe_kernel_proved",
180212          "ext_v311_tomita_pairing_with_j_kernel_proved",
180213          "ext_v311_tomita_adjoint_pairing_kernel_proved",
180214          "ext_v311_tomita_adjoint_maximal_kernel_proved",
180215          "ext_v311_tomita_adjoint_domain_iff_kernel_proved",
180216          "ext_v311_tomita_composition_domain_kernel_proved",
180217          "ext_v311_square_tomita_mem_adjoint_kernel_proved",
180218          "ext_v311_tomita_adjoint_comp_is_delta_kernel_proved",
180219          "ext_v311_delta_quadratic_is_tomita_norm_kernel_proved",
180220          "ext_v311_modulator_reciprocal_kernel_proved",
180221          "ext_v311_delta_reciprocal_kernel_proved",
180222          "ext_v311_delta_graph_j_swap_kernel_proved",
180223          "ext_v311_delta_injective_kernel_proved",
180224          "ext_v311_delta_positive_selfadjoint_kernel_proved",
180225          "ext_v311_modularphase_add_kernel_proved",
180226          "ext_v311_modularphase_norm_kernel_proved",
180227          "ext_v311_flowlevel_add_kernel_proved",
180228          "ext_v311_flowlevel_smul_kernel_proved",
180229          "ext_v311_flowlevel_zero_time_kernel_proved",
180230          "ext_v311_flowlevel_group_kernel_proved",
180231          "ext_v311_flowlevel_normsq_kernel_proved",
180232          "ext_v311_flowlevel_inner_self_kernel_proved",
180233          "ext_v311_flowlevel_step_kernel_proved",
180234          "ext_v311_flowlevel_push_kernel_proved",
180235          "ext_v311_flowlevel_continuous_kernel_proved",
180236          "ext_v311_flowpre_tof_kernel_proved",
180237          "ext_v311_flowpre_add_kernel_proved",
180238          "ext_v311_flowpre_smul_kernel_proved",
180239          "ext_v311_flowpre_zero_kernel_proved",
180240          "ext_v311_flowpre_norm_kernel_proved",
180241          "ext_v311_flowpre_isometry_kernel_proved",
180242          "ext_v311_flowpre_group_kernel_proved",
180243          "ext_v311_flowpre_zero_time_kernel_proved",
180244          "ext_v311_modularflow_continuous_kernel_proved",
180245          "ext_v311_modularflow_coe_kernel_proved",
180246          "ext_v311_modularflow_group_kernel_proved",
180247          "ext_v311_modularflow_zero_time_kernel_proved",
180248          "ext_v311_modularflow_norm_kernel_proved",
180249          "ext_v311_modularflow_add_kernel_proved",
180250          "ext_v311_modularflow_smul_kernel_proved",
180251          "ext_v311_modularflow_inverse_kernel_proved",
180252          "ext_v311_modularflow_local_continuous_kernel_proved",
180253          "ext_v311_modularflow_strongly_continuous_kernel_proved",
180254          "ext_v311_modularphase_cocycle_kernel_proved",
180255          "ext_v311_flowlevel_mul_kernel_proved",
180256          "ext_v311_flowpre_lmul_kernel_proved",
180257          "ext_v311_modularflow_intertwines_kernel_proved",
180258          "ext_v311_modularconjugation_local_kernel_proved",
180259          "ext_v311_modularconjugation_towerimage_kernel_proved",
180260          "ext_v311_centralizer_transport_kernel_proved",
180261          "ext_v311_modularconjugation_preserves_factor_kernel_proved",
180262          "ext_v311_localeigenvalue_pos_kernel_proved",
180263          "ext_v311_deltalevel_entry_kernel_proved",
180264          "ext_v311_deltalevel_single_kernel_proved",
180265          "ext_v311_flowlevel_single_kernel_proved",
180266          "ext_v311_localeigenvector_mem_kernel_proved",
180267          "ext_v311_delta_eigenvector_kernel_proved",
180268          "ext_v311_modularflow_eigenvector_kernel_proved",
180269          "ext_v311_level_mem_eigenspan_kernel_proved",
180270          "ext_v311_localeigenvectors_total_kernel_proved",
180271          "ext_v311_modularflow_spectral_unique_kernel_proved",
180272          "ext_v311_deltaimaginarypower_spectral_kernel_proved",
180273          "ext_v311_flowlevel_one_kernel_proved",
180274          "ext_v311_modularflow_fixes_omega_kernel_proved",
180275          "ext_v311_modularconjugation_preserves_state_kernel_proved",
180276          "ext_v311_modular_power_group_and_continuity_kernel_proved",
180277          # v312 (ENTREGA_001): +42 — a esperanca dos andares no contador
180278          "ext_v312_levelembedding_injective_kernel_proved",
180279          "ext_v312_leveldecode_embedding_kernel_proved",
180280          "ext_v312_expectation_omega_kernel_proved",
180281          "ext_v312_expectation_into_kernel_proved",
180282          "ext_v312_expectation_mem_factor_kernel_proved",
180283          "ext_v312_factor_eq_of_omega_kernel_proved",
180284          "ext_v312_expectation_fixes_kernel_proved",
180285          "ext_v312_expectation_idempotent_kernel_proved",
180286          "ext_v312_omega_mem_level_kernel_proved",
180287          "ext_v312_expectation_preserves_state_kernel_proved",
180288          "ext_v312_expectation_add_kernel_proved",
180289          "ext_v312_expectation_smul_kernel_proved",
180290          "ext_v312_level_inner_ext_kernel_proved",
180291          "ext_v312_project_nested_kernel_proved",
180292          "ext_v312_expectation_tower_kernel_proved",
180293          "ext_v312_flow_preserves_level_kernel_proved",
180294          "ext_v312_flow_inner_transport_kernel_proved",
180295          "ext_v312_project_flow_commutes_kernel_proved",
180296          "ext_v312_expectation_flow_commutes_kernel_proved",
180297          "ext_v312_expectation_omega_limit_kernel_proved",
180298          "ext_v312_expectation_bounded_kernel_proved",
180299          "ext_v312_left_preserves_level_kernel_proved",
180300          "ext_v312_right_preserves_level_kernel_proved",
180301          "ext_v312_project_commutes_reducing_kernel_proved",
180302          "ext_v312_project_left_kernel_proved",
180303          "ext_v312_project_right_kernel_proved",
180304          "ext_v312_factor_right_apply_kernel_proved",
180305          "ext_v312_expectation_compression_kernel_proved",
180306          "ext_v312_expectation_bimodular_kernel_proved",
180307          "ext_v312_towerpi_injective_kernel_proved",
180308          "ext_v312_expectation_star_kernel_proved",
180309          "ext_v312_expectationmatrix_hermitian_kernel_proved",
180310          "ext_v312_expectation_local_nonneg_kernel_proved",
180311          "ext_v312_repeated_column_inner_kernel_proved",
180312          "ext_v312_expectationmatrix_positive_kernel_proved",
180313          "ext_v312_expectation_positive_kernel_proved",
180314          "ext_v312_weightedstepslice_pairing_kernel_proved",
180315          "ext_v312_expectation_step_slice_kernel_proved",
180316          "ext_v312_offdiagonal_not_centralizer_kernel_proved",
180317          "ext_v312_expectation_not_imported_into_kernel_proved",
180318          "ext_v312_expectation_not_imported_contract_kernel_proved",
180319          "ext_v312_level_expectation_family_exists_kernel_proved",
180320          # v313 (ENTREGA_003): +55 — a rede da cadeia no contador
180321          "ext_v313_expectation_commutes_local_kernel_proved",
180322          "ext_v313_expectation_central_scalar_kernel_proved",
180323          "ext_v313_omega_scalar_kernel_proved",
180324          "ext_v313_commutes_all_levels_scalar_kernel_proved",
180325          "ext_v313_tail_intersection_scalar_kernel_proved",
180326          "ext_v313_siteoperator_mem_factor_kernel_proved",
180327          "ext_v313_lastsitematrix_star_kernel_proved",
180328          "ext_v313_siteoperator_star_kernel_proved",
180329          "ext_v313_towerpi_step_kernel_proved",
180330          "ext_v313_step_commutes_last_kernel_proved",
180331          "ext_v313_siteoperators_commute_lt_kernel_proved",
180332          "ext_v313_siteoperators_commute_kernel_proved",
180333          "ext_v313_chain_isotony_kernel_proved",
180334          "ext_v313_chain_generators_star_kernel_proved",
180335          "ext_v313_chain_local_mem_factor_kernel_proved",
180336          "ext_v313_chain_generators_commute_kernel_proved",
180337          "ext_v313_chain_locality_kernel_proved",
180338          "ext_v313_chain_empty_kernel_proved",
180339          "ext_v313_towerpi_sum_kernel_proved",
180340          "ext_v313_matrix_slice_expansion_kernel_proved",
180341          "ext_v313_towerpi_mem_chain_prefix_kernel_proved",
180342          "ext_v313_chain_prefix_eq_level_kernel_proved",
180343          "ext_v313_prefix_expectation_into_kernel_proved",
180344          "ext_v313_sitemark_state_kernel_proved",
180345          "ext_v313_chainvolume_local_kernel_proved",
180346          "ext_v313_chainvolume_additive_kernel_proved",
180347          "ext_v313_omega_sum_kernel_proved",
180348          "ext_v313_chainvolume_state_kernel_proved",
180349          "ext_v313_chainvolume_uniform_kernel_proved",
180350          "ext_v313_constant_calibration_forces_uniform_kernel_proved",
180351          "ext_v313_no_bounded_positive_count_calibration_kernel_proved",
180352          "ext_v313_flow_lastsite_kernel_proved",
180353          "ext_v313_modularconjugation_site_kernel_proved",
180354          "ext_v313_shifted_site_flow_kernel_proved",
180355          "ext_v313_shifted_generator_intertwining_kernel_proved",
180356          "ext_v313_uniform_generator_intertwining_kernel_proved",
180357          "ext_v313_prefix_mem_tail_commutant_kernel_proved",
180358          "ext_v313_chain_tail_intersection_scalar_kernel_proved",
180359          "ext_v313_chain_tail_intersection_iff_kernel_proved",
180360          "ext_v313_lastsitematrix_mul_kernel_proved",
180361          "ext_v313_siteoperator_mul_kernel_proved",
180362          "ext_v313_sitemark_star_kernel_proved",
180363          "ext_v313_sitemark_square_kernel_proved",
180364          "ext_v313_sitemark_nonnegative_kernel_proved",
180365          "ext_v313_chainvolume_nonnegative_kernel_proved",
180366          "ext_v313_normalizedvolume_state_kernel_proved",
180367          "ext_v313_chain_tail_mem_factor_kernel_proved",
180368          "ext_v313_chain_tail_antitone_kernel_proved",
180369          "ext_v313_chain_tail_exact_kernel_proved",
180370          "ext_v313_lastsitematrix_injective_kernel_proved",
180371          "ext_v313_siteoperator_injective_kernel_proved",
180372          "ext_v313_site_noncommutation_kernel_proved",
180373          "ext_v313_site_offdiagonal_not_local_kernel_proved",
180374          "ext_v313_chain_order_faithful_kernel_proved",
180375          "ext_v313_chain_localization_injective_kernel_proved",
180376          # v316 (ENTREGA_006): +32 — a esperanca do centralizador no contador
180377          "ext_v316_state_local_left_kernel_proved",
180378          "ext_v316_state_local_right_kernel_proved",
180379          "ext_v316_density_commuting_local_is_global_centralizer_kernel_proved",
180380          "ext_v316_pinching_into_global_centralizer_kernel_proved",
180381          "ext_v316_state_mul_single_kernel_proved",
180382          "ext_v316_state_single_mul_kernel_proved",
180383          "ext_v316_centralizer_local_blocks_kernel_proved",
180384          "ext_v316_pinching_fixes_global_local_kernel_proved",
180385          "ext_v316_expectation_of_centralizer_is_centralizer_kernel_proved",
180386          "ext_v316_pinching_state_ortho_kernel_proved",
180387          "ext_v316_expectationmatrix_pi_kernel_proved",
180388          "ext_v316_expectationmatrix_star_kernel_proved",
180389          "ext_v316_pinching_global_ortho_kernel_proved",
180390          "ext_v316_local_input_is_spectral_kernel_proved",
180391          "ext_v316_local_input_unique_kernel_proved",
180392          "ext_v316_omega_product_inner_kernel_proved",
180393          "ext_v316_centralizer_from_expectations_kernel_proved",
180394          "ext_v316_half_profile_weights_kernel_proved",
180395          "ext_v316_half_profile_local_centralizer_kernel_proved",
180396          "ext_v316_half_profile_centralizer_is_factor_kernel_proved",
180397          "ext_v316_tracial_expectation_is_identity_kernel_proved",
180398          "ext_v316_modularconjugation_inverse_time_kernel_proved",
180399          "ext_v316_chain_flow_into_kernel_proved",
````
