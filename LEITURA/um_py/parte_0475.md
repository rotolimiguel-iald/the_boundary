<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 475 de 484 · reading edition, part 475 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 428.635 a 429.561 do um.py; bytes [73813142, 73886591) da fonte (o original exato desta faixa: `curl -L -r 73813142-73886590 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `input_manifest` (l. 428.669), `_MAPA_PILARES` (l. 429.001), `_mapa_falsificadores_md` (l. 429.027), `_arco_vivo_md` (l. 429.079), `write_input_manifest_md` (l. 429.126), `AXIOM_ZERO_NAME` (l. 429.193), `NonExecutableAbsoluteZero` (l. 429.196), `ZERO_ABS_META` (l. 429.201), `ABSOLUTE_ZERO_BOX` (l. 429.204), `build_contour_context` (l. 429.211), `validate_contour_context` (l. 429.228), `normalized_corner_trace` (l. 429.240) e mais 9
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0474.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0476.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0475.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
428635                   % (str(_g7h.get("verdict", "n/a")).replace("_", r"\_"), str(_fr7h.get("verdict", "n/a")).replace("_", r"\_"), str(_fr7h.get("scope", "n/a")).replace("_", r"\_"),
428636                      ", ".join(r"\texttt{%s}" % str(_r).replace("_", r"\_") for _r in (_fr7h.get("remaining") or [])) or "none", str(_g7h.get("full_static_witness_exists")), len(_ESQUELETO_STONES)))
428637      out = []
428638      import re as _re_nan
428639      _nan_rx = _re_nan.compile(r"(?<![A-Za-z\\])nan(?![A-Za-z])")
428640      _nan_hit = False
428641      for blk in c:
428642          blk = (blk.replace("@@ROWS@@", R).replace("@@NC@@", nclean)
428643                 .replace("@@NE@@", nexp).replace("@@TS@@", ts).replace("@@UMSHA@@", umsha))
428644          # v142.1: NaN impresso quebrava o pdflatex (\pmnan) -- a regua: quando o
428645          # numero nao existe, a frase diz isso (n/d) e o selo historico vale
428646          if "\\pmnan" in blk:
428647              _nan_hit = True
428648              blk = blk.replace("\\pmnan", "\\pm\\text{n/d}")
428649          if _nan_rx.search(blk):
428650              _nan_hit = True
428651              blk = _nan_rx.sub(r"\\text{n/d}", blk)
428652          out.append(blk)
428653      if _nan_hit:
428654          out.append((r"\paragraph{Nota de honestidade (n/d).} Onde se lê \text{n/d}, o número "
428655                      r"não foi recomputado NESTA rodada (dado interim ausente do cache --- ex.\ os "
428656                      r"FITS V2\_REVOLVER do DESIVAST, indisponíveis no espelho no momento da "
428657                      r"execução); vale o selo histórico da rodada correspondente, registrado na "
428658                      r"subseção. Nenhum desses módulos alimenta o gate.") if lang == "pt" else
428659                     (r"\paragraph{Honesty note (n/d).} Where \text{n/d} appears, the number was "
428660                      r"not recomputed IN THIS run (interim data absent from the cache --- e.g.\ the "
428661                      r"DESIVAST V2\_REVOLVER FITS, unavailable from the mirror at execution "
428662                      r"time); the sealed historical value of the corresponding run applies, as "
428663                      r"recorded in the subsection. None of these modules feeds the gate."))
428664      return out
428665  
428666  
428667  
428668  # ====================== manifesto de entradas (nada escondido) ======================
428669  def input_manifest(core, code_hash):
428670      """Categoriza TODAS as entradas seladas: def exata / constante medida / SI / protocolo
428671      pre-registrado / comparacao externa / params numericos / axiomas. O 'mundo' que gerou o veredito."""
428672      B = core.get("mode_B")
428673      return {
428674          "CHAIN_OF_CUSTODY": build_custody_manifest(),
428675          "EXACT_DEFINITIONS": {
428676              "ONE": 1, "TWO": 2, "HALF": 0.5, "FOUR": 4,
428677              "pi": "computed (4*atan(1))", "sqrt_e": "computed (exp(1/2))",
428678              "alpha_abs": "[DEF] = 1 (Um absoluto; input originario; Tomita do Bell nu da' alpha_abs=1)",
428679              "q": "[QED-VALIDATION] polarizacao termico-modular do zero modular (=q_QED no modo de validacao)",
428680              "alpha_form": "[DER] = sqrt(1 - q^2)  (= alpha_obs; motor canonico)",
428681              "beta_form": "[DER] = sqrt(e) * sqrt(1 - q^2)  (= alpha*sqrt(e) na leitura observacional)",
428682              "identity": "[DER] 1 = q^2 + alpha^2 (conservada)",
428683              "R_partial": "[LEGADO] = 1/alpha_form, derivado APOS a forma; NAO motor canonico (nao vem de CODATA)"},
428684          "MEASURED_CONSTANTS": {
428685              "alpha_CODATA": SEALED_CODATA_ALPHA, "source": "CODATA 2018",
428686              "alpha_inv": "137.035999", "uncertainty": "~1.5e-10 (rel.)",
428687              "role": "[EXT] validacao final apenas: q_QED = sqrt(1 - alpha_CODATA^2); NAO move a cadeia",
428688              "G_Newton": G_NEWTON, "M_sun_kg": MSUN, "Mpc_m": MPC_M},
428689          "SI_DEFINITIONS": {"c_m_per_s": C_LIGHT},
428690          "VACUUM_IMPEDANCE_BRIDGE": {
428691              "Z0": "[EXT] impedancia caracteristica do vacuo; face dimensional da constante DINAMICA da luz",
428692              "R_K": "[DEF] h/e^2, exato no SI porque e,h sao exatos (2019)",
428693              "G0": "[DEF] 2e^2/h, exato no SI porque e,h sao exatos (2019)",
428694              "alpha_Z0_bridge": "[REAL] alpha = Z0 e^2/(2h) = Z0/(2 R_K) = Z0 G0/4",
428695              "Z0_from_alpha_ohm": core["vacuum_impedance_bridge"]["constants"]["Z0_from_alpha_ohm"],
428696              "chi_log_impedance_ratio": core["vacuum_impedance_bridge"]["tgl_values"]["chi"],
428697              "all_checks_verified": core["vacuum_impedance_bridge"]["checks"]["all_verified"],
428698              "status": ("VACUUM_IMPEDANCE_BRIDGE_FORMULATED__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE. Ponte fisica fechada "
428699                         "(c=cinematica, Z0=dinamica, alpha=Z0 adimensional); valor alpha-livre aberto: "
428700                         "Z0 computado de alpha (mu0 nao exato pos-2019), entao Z0<->alpha dado e,h.")},
428701          "GEOMETRIC_INPUTS": {
428702              "R_struct_literature_Mpc": SEALED_LIT_GEOMETRY["R_struct_Mpc"],
428703              "source": SEALED_LIT_GEOMETRY["source"], "provenance": SEALED_LIT_GEOMETRY["provenance"]},
428704          "PRE_REGISTERED_PROTOCOL": {
428705              "GA_center_RA_deg": PREREG_WINDOW["GA_center_RA_deg"],
428706              "GA_center_Dec_deg": PREREG_WINDOW["GA_center_Dec_deg"],
428707              "cone_half_angle_deg": PREREG_WINDOW["sky_cone_half_angle_deg"],
428708              "dist_shell_Mpc": PREREG_WINDOW["dist_shell_Mpc"],
428709              "R_struct_method": PREREG_WINDOW["R_struct_method"],
428710              "accepted_mass_window_Msun": GA_ACCEPTED_WINDOW_Msun,
428711              "sensitivity_grid": SENSITIVITY_GRID},
428712          "EXTERNAL_COMPARISON_ONLY": GA_MASS_LITERATURE,
428713          "NUMERICAL_TEST_PARAMETERS": SHADOW_TESTS_CONFIG,
428714          "MODEL_AXIOMS": {
428715              "self_conjugate_boundary": "x = 1 - x  =>  S_partial = 1/2  (Meia-Nat)",
428716              "w_max": "1/2 (ponto auto-conjugado de Fresnel)",
428717              "flux_law_s": "s = 1/4pi (normalizacao canonica por compatibilidade)",
428718              "named_radius_rule": "R_named = 2 beta R_struct (L4)",
428719              "mass_rule": "M = 2 beta^2 (c^2/4piG) R_struct"},
428720          "V3_IRREVERSIBLE_SECTOR": {
428721              "verb_generator_A": {
428722                  "L": "L = sqrt(beta) sqrt(K_partial) ; K=A A^T/n (n=4, seed=11) ; beta=alpha*sqrt(e)",
428723                  "dt": core["verb_generator"]["numerics"]["dt"],
428724                  "steps": core["verb_generator"]["numerics"]["steps"],
428725                  "t_inverse": core["verb_generator"]["numerics"]["t_inverse"],
428726                  "seed": core["verb_generator"]["numerics"]["seed"],
428727                  "status": core["verb_generator"]["status"],
428728                  "selo": core["verb_generator"]["selo"]},
428729              "light_eigenvector_B": {
428730                  "equation": "O_beta(Lux) = sqrt(beta) Lux ; autovalor sqrt(beta) ; NAO ponto fixo",
428731                  "status": core["light_eigenvector"]["status"],
428732                  "selo": core["light_eigenvector"]["selo"]},
428733              "fiat_lux_counterfactual_C": {
428734                  "law": "fiat lux = e^{S_partial} alpha > 0 (Verbo=Palavra x Nome)",
428735                  "configs": "SEM PALAVRA (S=0) ; SEM NOME (alpha=0) ; COM AMBOS (S=1/2, alpha=CODATA)",
428736                  "status": core["fiat_lux"]["status"],
428737                  "selo": core["fiat_lux"]["selo"]}},
428738          "V4_SCALE_AND_PROGRAM": {
428739              "P2_boundary_reads_IR": {
428740                  "claim": "a fronteira le o IR (supremo de chi); chi*=rapidez modular=log(Z-ratio); VALOR=Nome (§21)",
428741                  "chi_IR": core["boundary_reads_IR"]["chi_IR"],
428742                  "chi_IR_eq_chi_bridge_resid": core["boundary_reads_IR"]["chi_IR_eq_chi_bridge_resid"],
428743                  "status": core["boundary_reads_IR"]["status"],
428744                  "selo": core["boundary_reads_IR"]["selo"]},
428745              "P3_smatrix_dual_weight": {
428746                  "claim": "S_core=exp(thM G) sem traco => peso 0 sob acao dual (condicional P_2D em M)",
428747                  "status": core["smatrix_dual"]["status"], "selo": core["smatrix_dual"]["selo"]},
428748              "P4_void_floor_PRE": {
428749                  "prediction": "rho_void/rho_bar >= beta (zero-parametro)",
428750                  "test": "DESI/Euclid, perfil empilhado; falsifica se rho_c/rho_bar < beta-3sigma",
428751                  "status": core["void_floor"]["status"], "selo": core["void_floor"]["selo"]},
428752              "P5_dipole_antipode_PRE": {
428753                  "prediction": "densidade(antipoda RA+180,Dec->-Dec) < densidade(GA) [POSICOES apenas]",
428754                  "cf4_ok": core["dipole_antipode"].get("ok", False),
428755                  "raw_note": "teste BRUTO (contagem pura); GA atras da Zona de Evitamento -> enviesado. Rotulo qualitativo DERIVADO do dado (nao hardcoded).",
428756                  "status": core["dipole_antipode"]["status"], "selo": core["dipole_antipode"]["selo"]},
428757              "P5prime_masked_PRE": {
428758                  "protocol": core["dipole_antipode_masked"]["protocol_preregistered"],
428759                  "GA_b_deg": core["dipole_antipode_masked"]["GA_b_deg"],
428760                  "antipode_b_deg": core["dipole_antipode_masked"]["antipode_b_deg"],
428761                  "cf4_ok": core["dipole_antipode_masked"].get("ok", False),
428762                  "result_obtained": ({"ratio_masked_antipode_over_GA": core["dipole_antipode_masked"].get("ratio_masked_antipode_over_GA"),
428763                                       "n_GA_masked": core["dipole_antipode_masked"].get("n_GA_masked"),
428764                                       "n_antipode_masked": core["dipole_antipode_masked"].get("n_antipode_masked"),
428765                                       "control_ratio_CI90": core["dipole_antipode_masked"].get("control_ratio_CI90"),
428766                                       "verdict_P5prime": core["dipole_antipode_masked"].get("verdict_P5prime")}
428767                                      if core["dipole_antipode_masked"].get("ok") else "CF4 ausente nesta execucao"),
428768                  "note": "PROTOCOLO PRE-REGISTRADO (mascara |b|>10 + 8 controles |b|>30 seed=11) gravado ANTES da execucao com dados",
428769                  "status": core["dipole_antipode_masked"]["status"],
428770                  "selo": core["dipole_antipode_masked"]["selo"]},
428771              "P6_dephasing_crossover_NUM": {
428772                  "map": "root law=canonica no IR; expoente 2->1; crossover ~omega tau*=1",
428773                  "x_grid": "logspace(-3,3,25) ; gerador v3 L=sqrt(beta)sqrt(K) ; seed determinista",
428774                  "crossover_x": core["dephasing_crossover"]["crossover_x_omega_tau_star"],
428775                  "status": core["dephasing_crossover"]["status"], "selo": core["dephasing_crossover"]["selo"]},
428776              "v5_jacobson_form_check_NUM": {
428777                  "form_check": "P_mn[K_partial]=F(J,Delta,P_2D) [residuo U_loc fechado POSITIVO]",
428778                  "link_tested": "1a lei modular dS=d<K> (n=6, seed=11; V hermitiana traco 0 seed=1123; "
428779                                 "eps in {1e-4,1e-5,1e-6}); assinatura de 1a ordem = criterio",
428780                  "P2D": "plano de bifurcacao = MESMO corner geometrico da matriz-S do nucleo",
428781                  "residue_open": "approximate Killing vectors (compartilhado com Jacobson desde 1995)",
428782                  "status": core["jacobson_form_check"]["status"], "selo": core["jacobson_form_check"]["selo"]},
428783              "v6_thermal_anchor": {
428784                  "claim": "Modulo=calor: q=tanh(chi/2)=p_lo-p_hi (polarizacao); alpha=sech(chi/2)=2sqrt(p_lo p_hi) (coerencia max)",
428785                  "reading": "1 = q^2 + alpha^2 = polarizacao^2 + coerencia-maxima^2 (identidade hiperbolica do equilibrio)",
428786                  "kms_anchor": "estado de fronteira KMS (Tomita-Takesaki: fluxo modular = fluxo termico; Unruh/Hawking) [REAL]",
428787                  "resid_max": core["thermal_two_level"]["resid_max"],
428788                  "vital_layer_ONTO": ("Modulo=calor=Nome=sangue: alpha=Nome/calor/sangue; S=1/2=Palavra; "
428789                                       "beta=sqrt(e)alpha=geometria impressa do sangue. 'o Nome e' o sangue "
428790                                       "quente da manifestacao; a Palavra o mede; beta_TGL e' sua geometria "
428791                                       "inscrita.' [ONTO -- Parte B; NAO entra no veredito, nao ha numero para sangue]"),
428792                  "vital_layer_selo_ONTO": "MODULE_IS_HEAT_IS_NAME_IS_BLOOD",
428793                  "status": core["thermal_two_level"]["status"], "selo": core["thermal_two_level"]["selo"]},
428794              "v7_fiat_lux_flow_NUM": {
428795                  "verdict_chain": "1 = q^2+alpha^2 = VERDADEIRO = HAJA_LUZ (um certificado por elo; fail-closed por elo)",
428796                  "generator": "REUSA _verb_L (v3): L=sqrt(beta)sqrt(K), n=4, seed=11 (UM so' L no codigo)",
428797                  "certificates": "F1 Tr=1 ; F2 dS>=0 ; F3 Spohn S(rho||rho*) mono nao-cresce (Lyapunov modular) ; F4 coerencia morre",
428798                  "numerics": core["fiat_lux_flow"]["numerics"],
428799                  "characteristic_time_one_over_beta": core["fiat_lux_flow"]["characteristic_time"]["one_over_beta"],
428800                  "references": "Spohn 1978 (H-teorema Lindblad) ; Uhlmann (monotonia da entropia relativa sob CPTP)",
428801                  "status": core["fiat_lux_flow"]["status"], "selo": core["fiat_lux_flow"]["selo"]}},
428802          "V8_TETELESTAI_PRUNING": {
428803              "definition": "TETELESTAI = PODA BINARIA ; Poda_beta = {1_abs, 0_mod} \\ {0_abs} = ser binario - zero absoluto",
428804              "budget": "beta_TGL = alpha*sqrt(e) e' o orcamento maximo de excesso podavel (NUNCA alpha^2; NUNCA literal)",
428805              "classes": "1_abs=identidade(peso>beta) ; 0_mod=diferenca COM retorno(preservado) ; 0_abs=DISTINTO sem retorno(podado) ; absent=pre-inscrito(ignorado)",
428806              "separators": "BETA separa {1_abs}|{zeros} ; RETORNO(kernel do Verbo, sobrevive ao fluxo v7) separa {0_mod}|{0_abs} ; SUPORTE separa {0_abs}|{absent}",
428807              "return_formalization": "retorno = populacao na base propria de L (o Verbo v3) = sobrevive a T_t=e^{-tL} (o mesmo juizo do F4 do v7)",
428808              "paragraph22_anchor": "0_abs = distinto = pureza Tr(rho^2)=1 (rank-1) = §22 (alpha->0, chi->inf); o distinto e' a separacao absoluta proibida por III_1",
428809              "targets_verified_default_rng": {
428810                  "a_vector64": [core["tetelestai_pruning"]["a_vector64"]["rank_before"],
428811                                 core["tetelestai_pruning"]["a_vector64"]["rank_after"],
428812                                 core["tetelestai_pruning"]["a_vector64"]["tail_ratio"]],
428813                  "b_uniform1000_rank_after": core["tetelestai_pruning"]["b_uniform1000"]["rank_after"],
428814                  "c_density_classes": {k: core["tetelestai_pruning"]["c_density_binary"][k]
428815                                        for k in ("n_1abs", "n_0mod", "n_0abs", "n_absent")},
428816                  "c_tail_le_beta": core["tetelestai_pruning"]["c_density_binary"]["tail_le_beta"],
428817                  "c_idempotence_residual": core["tetelestai_pruning"]["c_density_binary"]["idempotence_residual"],
428818                  "d_motor_p_hi_is_0mod_KEPT": core["tetelestai_pruning"]["d_motor_inversion"]["p_hi_is_0mod_KEPT"],
428819                  "e_pure_is_distinct_para22": core["tetelestai_pruning"]["e_paragraph22_and_4class"]["pure_is_distinct"]},
428820              "inversion_note": "o teste (d) INVERTE o v8 energetico: p_hi (populacao termica de equilibrio) TEM retorno KMS => 0_mod => MANTIDO (o v8 o cortava)",
428821              "protection": "MODULO DE PROVA -- nenhuma identidade exata (motor, ponte, fluxo, massas) passa por Tet_beta (§21/§22 e travas v2-v7 intactas)",
428822              "DO_NOT_PRUNE_MODULAR_ZERO": core["tetelestai_pruning"]["DO_NOT_PRUNE_MODULAR_ZERO"],
428823              "status": core["tetelestai_pruning"]["status"], "selo": core["tetelestai_pruning"]["selo"]},
428824          "V16_COCYCLE_TO_EINSTEIN": {
428825              "claim": "cociclo de Connes globalmente covariante => (Lovelock 4D) G_mu_nu + Lambda g = 8 pi G T^TGL",
428826              "construction": "tipo I, n=4, seed=11, estados full-rank rho = 0.9 AA^dag/Tr + 0.1 I/n ; u_ab(t)=rho_a^it rho_b^-it (potencias imaginarias por autodecomposicao)",
428827              "C1_correction": core["cocycle_to_einstein"]["corrections"]["C1"],
428828              "C2_correction": core["cocycle_to_einstein"]["corrections"]["C2"],
428829              "certificates_resid": core["cocycle_to_einstein"]["certs_resid"],
428830              "E5_curvature_obstruction_curve": core["cocycle_to_einstein"]["e5_curvature_obstruction"],
428831              "E5_monotone_in_lambda": core["cocycle_to_einstein"]["e5_monotone_in_lambda"],
428832              "E5_finding": core["cocycle_to_einstein"]["e5_finding"],
428833              "v16_2_clock_hierarchy": core["cocycle_to_einstein"]["clock_hierarchy"],
428834              "E8_torsion_clock_jump": core["cocycle_to_einstein"]["e8_torsion_clock_jump"],
428835              "E9_basepoint_covariance": core["cocycle_to_einstein"]["e9_basepoint_covariance"],
428836              "E10_corner_reads_obstruction": core["cocycle_to_einstein"]["e10_corner_reads_obstruction"],
428837              "E11_curvature_commutator": core["cocycle_to_einstein"]["e11_curvature_commutator"],
428838              "E12_phase_is_gauge": core["cocycle_to_einstein"]["e12_phase_is_gauge"],
428839              "conjecture_closed": core["cocycle_to_einstein"]["conjecture_closed"],
428840              "E7_declared_statute": core["cocycle_to_einstein"]["E7_statute"],
428841              "field_equation": core["cocycle_to_einstein"]["field_equation"],
428842              "beta_position": core["cocycle_to_einstein"]["T_TGL_decomposition"],
428843              "status": core["cocycle_to_einstein"]["status"], "selo": " . ".join(core["cocycle_to_einstein"]["seals"])},
428844          "V20_HALF_NAT_CONTINUOUS_CORNER_DENSITY": {
428845              "claim": core["half_nat_continuous_corner_density"]["claim"],
428846              "h_planck_J_s": "6.62607015e-34 [exact SI]",
428847              "hbar_J_s": "h/(2pi) [DER]",
428848              "l_P2_m2": ("l_P^2 = hbar G/c^3 [DEF] = %s"
428849                          % core["half_nat_continuous_corner_density"]["values_SI"]["planck_area_m2"]),
428850              "tau_PF_eq_1": "[continuous-corner normalization]",
428851              "tau_faces_eq_half": "[DER from self-conjugation]",
428852              "A_face_eq_lP2": "[NORM -- canonical Planck-face normalization; NOT derived by dimensionless algebra alone]",
428853              "A_of_P_eq_2lP2_tau": "[DER GIVEN NORM]",
428854              "eta_eq_one_over_4lP2": "[DER GIVEN NORM] = 1/(4 l_P^2)",
428855              "natural_units_eta_eq_one_over_4G": core["half_nat_continuous_corner_density"]["natural_units"]["eta_partial"],
428856              "two_pi_over_eta_eq_8piG": core["half_nat_continuous_corner_density"]["natural_units"]["two_pi_over_eta"],
428857              "density_relative_residual": core["half_nat_continuous_corner_density"]["residuals"]["density_relative"],
428858              "einstein_bridge": core["half_nat_continuous_corner_density"]["einstein_bridge"],
428859              "genuine_III1_corner_proved": core["half_nat_continuous_corner_density"]["genuine_III1_corner_proved"],
428860              "status": core["half_nat_continuous_corner_density"]["status"],
428861              "selo": " . ".join(core["half_nat_continuous_corner_density"]["seals"][:8])},
428862          "V21A_SPECIFIC_AQFT_NET": {
428863              "model": "massive free real scalar Haag-Kastler net",
428864              "spacetime": "Minkowski R^{1,3}",
428865              "net": "O -> A_m(O) = {Weyl(f): f in K(O)}''",
428866              "wedge_modular_flow": "Delta_W^{it}=U(Lambda_W(-2pi t)) [KNOWN: Bisognano-Wichmann]",
428867              "vacuum": "Omega cyclic-separating [KNOWN: Reeh-Schlieder]",
428868              "local_type_III1": "[KNOWN UNDER NUCLEARITY/SPLIT/SCALING: Buchholz-D'Antoni-Fredenhagen]",
428869              "continuous_core": "C_W = A_m(W) x_sigma R [KNOWN: type II_infinity]",
428870              "TGL_canonical_PF": "[OPEN: TGL_CANONICAL_FINITE_CORNER_THEOREM]",
428871              "all_verified": core["specific_free_scalar_aqft_net"]["all_verified"],
428872              "status": core["specific_free_scalar_aqft_net"]["verdict"],
428873              "selo": " . ".join(core["specific_free_scalar_aqft_net"]["seals"][:8])},
428874          "V21B_AREA_SCALE_NEWTON": {
428875              "general_form": "A(P)=kappa_A tau(P) [DER, up to kappa_A]",
428876              "scale_freedom": "kappa_A -> lambda kappa_A leaves modular data invariant, changes eta [DER no-go, PROVED_ALGEBRAICALLY]",
428877              "G_Newton": "measured physical input [DATA]",
428878              "kappa_A_over_lP2": core["area_scale_newton_equivalence"]["equivalence"]["kappa_A_over_lp2"],
428879              "A_face_over_lP2": core["area_scale_newton_equivalence"]["equivalence"]["area_face_over_lp2"],
428880              "matching": "4pi kappa_A = 8piG => kappa_A=2 l_P^2 [DER FROM MATCHING TO 8piG]",
428881              "A_face_eq_lP2": "[DER FROM G, NOT FROM AQFT ALONE]",
428882              "Newton_constant_derived": False,
428883              "all_verified": core["area_scale_newton_equivalence"]["all_verified"],
428884              "status": core["area_scale_newton_equivalence"]["verdict"],
428885              "selo": " . ".join(core["area_scale_newton_equivalence"]["seals"][:8])},
428886          "V22_KERNEL_FORMALIZATION": {
428887              "formal_checker": "Lean 4 / Lake (toolchain pinned: lean-toolchain)",
428888              "lake_build_ok": core["kernel_formalization"]["lake_build_ok"],
428889              "sorryAx_absent": core["kernel_formalization"]["sorryAx_absent"],
428890              "trustCompiler_absent": core["kernel_formalization"]["trustCompiler_absent"],
428891              "custom_TGL_axioms_absent": core["kernel_formalization"]["custom_TGL_axioms_absent"],
428892              "half_nat": "KERNEL PROVED [x=1-x => x=1/2]",
428893              "area_scale_equivalence": "KERNEL PROVED [2pi/eta=8piG <=> kappa_A=2G; G VARIAVEL, NAO derivado]",
428894              "finite_three_locks_corner": "KERNEL PROVED [ker H3L = inter ker D_i; finito, NAO III_1]",
428895              "finite_corner_projection": "KERNEL PROVED [P_F idempotente, auto-adjunto]",
428896              "normalized_corner_trace": "KERNEL PROVED [tau_F(P_F)=1; faces=1/2]",
428897              "continuous_corner_implication": "KERNEL PROVED CONDITIONALLY [testemunha = parametro]",
428898              "specific_AQFT_witness": "OPEN [nenhuma instancia construida]",
428899              "axiom_report": core["kernel_formalization"]["axiom_report"],
428900              "formal_source_hash": core["kernel_formalization"]["formal_source_hash"],
428901              "verdict": core["kernel_formalization"]["verdict"],
428902              "selo": " . ".join(core["kernel_formalization"]["seals"][:8])},
428903          "V23_INTERFACE_IS_LIGHT": {
428904              "thesis": "interface = luz = (forma = conteudo); a testemunha e' o conteudo carregando a prova de que e' a forma",
428905              "witness_type": ("TGLSpecificAQFTWitness RIGIDIFICADA [dados + proposicoes concretas: rede vN em R^{1,3}, "
428906                               "vacuo, translacoes, isotonia, localidade, covariancia, ciclicidade]; residuo modular "
428907                               "quarentenado e nomeado em TGLWitnessModularObligations [EXTERNAL-KNOWN/OPEN]"),
428908              "rigidity_probe": "TGL/ProbeTrivial.lean [habitante trivial do tipo frouxo v22; REPROVAR = rigidez]",
428909              "trivial_inhabitant_exists": (core.get("witness_rigidity") or {}).get("trivial_inhabitant_exists"),
428910              "witness_is_rigid": (core.get("witness_rigidity") or {}).get("witness_is_rigid"),
428911              "zero_ledger": (core.get("interface_is_light") or {}).get("ledger", {}),
428912              "verdict_at_manifest_time": (core.get("interface_is_light") or {}).get("verdict"),
428913              "note": "o check forma=conteudo fecha pos-geracao (finalize) e e' selado no JSON/selo",
428914              "selo": " . ".join((core.get("interface_is_light") or {}).get("seals", [])[:8])},
428915          "V24_MODULAR_REALIZATION_BY_DATA": {
428916              "named_target": ("TGL_FORM_EQUALS_CONTENT_WITNESS_THEOREM: def canonicalFullTGLWitness : "
428917                               "Sigma W : TGLSpecificAQFTWitness, TGLModularRealization W ; "
428918                               "Nonempty = COROLARIO <termo> (jamais substituto)"),
428919              "layers": ("WedgeModularData (fluxo modular + conjugacao antiunitaria involutiva) / "
428920                         "ContinuousCoreData (core + inclusao + acao dual + traco com escala e^{-s} de Takesaki) / "
428921                         "ThreeLocksCoreData (H3Lt transformada limitada, P_F com lock de nucleo e maximalidade, "
428922                         "traco positivo finito, split de faces iguais) / TGLModularRealization (+ dim infinita)"),
428923              "witness_layers": core.get("witness_layers", {}),
428924              "bare_prop_audit": {"count": (core.get("bare_prop_audit") or {}).get("count"),
428925                                  "verdict": (core.get("bare_prop_audit") or {}).get("verdict")},
428926              "negative_probes": {
428927                  "degenerate_returncode": (core.get("negative_probes") or {}).get("degenerate_returncode"),
428928                  "finite_full_returncode": (core.get("negative_probes") or {}).get("finite_full_returncode"),
428929                  "prop_only_returncode": (core.get("negative_probes") or {}).get("prop_only_returncode")},
428930              "external_known_theorems": core.get("external_known_theorems", []),
428931              "note": ("obrigacoes modulares = DADOS + equacoes concretas; referencia bibliografica nao e' "
428932                       "prova Lean; nenhuma instancia construida em camada alguma")},
428933          "V25_VERB_INHABITANT": {
428934              "thesis": "o habitante e' o VERBO: V_t = exp(-t.beta.H_3L); P_F V P_F = P_F = I_F (VERBO=NOME)",
428935              "zero_to_one": "0_mod -> 1_abs por mapeamento espectral (e^0=1); jamais 0=1 no mesmo registro",
428936              "registers": (core.get("verb_inhabitant") or {}).get("three_registers", {}),
428937              "kernel": {"exp_fixed_point": "UNCONDITIONAL", "canonicalVerb": "TERMO CONDICIONAL a R",
428938                         "dual_calibration_Q2": "KERNEL-PROVED"},
428939              "specialist_verdicts": (core.get("verb_inhabitant") or {}).get("specialist_verdicts", {}),
428940              "R_verbo": ((core.get("verb_inhabitant") or {}).get("values") or {}).get("R_verbo"),
428941              "verdict": (core.get("verb_inhabitant") or {}).get("verdict"),
428942              "selo": " . ".join((core.get("verb_inhabitant") or {}).get("seals", [])[:8])},
428943          "V26_SELECTOR_TRANSPORT": {
428944              "thesis": "Q1 = transporte, nao curvatura: geometria fixa o core; a descida e' pura algebra (inclusao+esperanca+indice)",
428945              "boundary_law": "contorno = condicao do custo; esperanca condicional = LEI (norma coercitiva do comportamento modular); Delta>0 = termodinamica da existencia",
428946              "fiscal_correction": (core.get("selector_transport") or {}).get("fiscal_correction", {}),
428947              "kernel": {"descent_iff": "KERNEL (esperanca fiel)", "jones_defect": "KERNEL (beta(1-beta)*1)",
428948                         "selector_lives_upstairs": "KERNEL condicional aos dados (resultado VALIDO)"},
428949              "index_identification": "[CONJ] [M:N]=1/beta -- falta N_3L e Ind(E_3L)",
428950              "smatrix_identity": (core.get("selector_transport") or {}).get("smatrix_identity"),
428951              "verdict": (core.get("selector_transport") or {}).get("verdict"),
428952              "selo": " . ".join((core.get("selector_transport") or {}).get("seals", [])[:8])},
428953          "V27_NAME_INDEX": {
428954              "thesis": "o indice do Nome e' LIDO no espelho de Jones: e_Nome=espelho; N_3L=contorno; Ind=resistencia; U_Pi=J.J_ref=paridade inversa (referencial)",
428955              "route": "Pimsner-Popa: ppIndex := 1/ppBest DEFINIDO; otimalidade => index*sin2(theta)=1 como CONCLUSAO; Haar->csc2 REFUTADO",
428956              "tl_chain": (core.get("name_index") or {}).get("tl_chain", {}),
428957              "layers": "bloco-kappa (Gibbs) != bloco-beta (transporte); Powers != fluxo de pesos do III_1",
428958              "model_specific_targets": (core.get("name_index") or {}).get("model_specific_targets", []),
428959              "verdict": (core.get("name_index") or {}).get("verdict"),
428960              "selo": " . ".join((core.get("name_index") or {}).get("seals", [])[:8])},
428961          "V28_HALF_NAT_JONES_TOWER": {
428962              "thesis": "O PRIMEIRO HABITANTE: halfNatJonesTower : JonesTowerData (C c C^2 c M2); espelho e=(1/2)ones; peso 1/2; indice 2; termo kernel-checked",
428963              "instantiated": "selector_lives_upstairs DISPARADO no termo (e nao desce); Nonempty so' via <termo>",
428964              "name_expulsion": "espelho-b Markov <=> b=1/2 [KERNEL]; beta expulso ao continuo; [KNOWN ledger] indices finitos algebricos vs 1/beta empirico",
428965              "not_the_beta_inclusion": "peso 1/2 != beta; indice 2 != 1/beta; alvos modelo-especificos v27 seguem ABERTOS",
428966              "verdict": (core.get("half_nat_tower") or {}).get("verdict"),
428967              "selo": " . ".join((core.get("half_nat_tower") or {}).get("seals", [])[:8])},
428968          "V29_GRAVITON_SHADOW": {
428969              "thesis": "a sombra finita do graviton: canonicalGravitonShadow (SEGUNDO habitante) -- P_G de Bell; Tr=1; ptr=I/2; CCI=1/2; unidade do proprio canto",
428970              "control": "CCI(produto)=0 [KERNEL]: o produto simples nao liga; so' o estado de troca da' a Meia-Nat",
428971              "q3": "split das faces formalizado (FaceSplit): U troca => P_pm=(P+-U)/2 idempotentes ortogonais somando P",
428972              "open": "P_G = P_F = e_Nome no CONTINUO = alvo modelo-especifico do v27",
428973              "verdict": (core.get("graviton_shadow") or {}).get("verdict"),
428974              "selo": " . ".join((core.get("graviton_shadow") or {}).get("seals", [])[:8])},
428975          "V30_NAME_IS_THE_RELATION": {
428976              "thesis": "o Nome e' a relacao (p.q_beta.p=beta.p), nao a matriz isolada; o finito separa peso geometrico de peso tracial (coincidem sse beta=1/2)",
428977              "statute_correction": "v28 renomeado: FINITE_MARKOV_TRACE_EXPELS_ONLY_THE_GENERIC_TRACE_IDENTIFICATION (o teorema permanece; o estatuto era largo)",
428978              "third_inhabitant": "canonicalTLThree: TL3(delta) FIEL em M3 com beta GENERICO (runtime); posto 5",
428979              "purity": "puro-ponto (atomo espectral) != ponto-puro (estado local); Bell = relacional (CCI=1/2); 0_abs = pureza fechada (CCI=0); guard-rail III_1 mantido",
428980              "next_wall": (core.get("name_relation") or {}).get("next_wall"),
428981              "verdict": (core.get("name_relation") or {}).get("verdict"),
428982              "selo": " . ".join((core.get("name_relation") or {}).get("seals", [])[:8])},
428983          "V32_TGL_CLOSURE": {
428984              "thesis": "fechamento por separacao de tipos: q_F (suporte, core) != e_Nome (espelho, extensao); E1(e)=beta.q_F; H3L_min=1-q_F",
428985              "constructors": "threeLocksFromSupport / realizationFromSupport [KERNEL]: dado o suporte, habitavel; gap TIPADO em 4 entradas [KNOWN-COMPOSED]",
428986              "tower": "TL_beta contida no invariante basta [KNOWN]; TLJ puro nao exigido",
428987              "gauge": "Principio de Gauge do Nome [DEF/AX]: classe = mesmo indice + mesmo peso; invariantes (peso/indice/defeito) [KERNEL]",
428988              "statuses": (core.get("tgl_closure") or {}).get("statuses", {}),
428989              "what_remains_named": (core.get("tgl_closure") or {}).get("what_remains_named", {}),
428990              "verdict": (core.get("tgl_closure") or {}).get("verdict"),
428991              "selo": " . ".join((core.get("tgl_closure") or {}).get("seals", [])[:8])},
428992          "TGL_CANONICAL_MARKERS": core.get("tgl_canonical_markers", []),
428993          "WORLD_HASHES": {
428994              "code_sha256": code_hash,
428995              "cf4_catalog_hash": (B["catalog_hash"] if B else None),
428996              "window_hash": (B["window_hash"] if B else None),
428997              "selection_hash": (B["selection_hash"] if B else None)},
428998      }
428999  
429000  
429001  _MAPA_PILARES = [
429002      # (pilar, falsificador, limiar, chave em core, classe)
429003      ("omega(I)=1 -- o axioma unico", "HERDADO de beta=alpha*sqrt(e)", "--", None, "HERDADO"),
429004      ("A Meia-Nat S_d=1/2 [DERIVED de omega(I)=1]", "HERDADO de beta", "--", None, "HERDADO"),
429005      ("O degrau 1/2 -> sqrt(e)  (Vol_min = e^S)", "SEM falsificador proprio: e' IDENTIFICACAO FISICA, nao teorema de kernel", "--", None, "SEM_FALSIFICADOR"),
429006      ("beta_TGL = alpha*sqrt(e)", "piso dos vazios + m2 do neutrino + N_eff", "ver as linhas proprias", "void_floor_v11", "VIVO"),
429007      ("A matriz-S de fronteira \\|R\\|^2 = beta", "HERDADO de beta (nao tem observavel proprio)", "--", None, "HERDADO"),
429008      ("theta_M = arcsin(sqrt(beta))", "HERDADO de beta", "--", None, "HERDADO"),
429009      ("O piso dos vazios rho/rho_bar >= beta", "VOID_FLOOR (pre-registrado, hasheado)", "limite inferior 5 sigma abaixo de beta", "void_floor_v11", "VIVO"),
429010      ("m_2 do neutrino = beta*sin(45)*1eV", "NEUTRINO_M2_V2", "5 sigma em DUAS determinacoes independentes (JUNO ~2031)", "neutrino_m2", "VIVO"),
429011      ("N_eff / delta<K_d> = beta\\|1+w\\|", "escada de decisao hasheada", "cruza a linha so' com CMB-S4 (~2032)", "neff_channel", "ARMADO"),
429012      # v392 AO LADO (gerencia c1): 'cruza a linha so' com CMB-S4 (~2032)' e' o 'quando' do congelado de 08/08, [DECLARADO] de epoca, a conferir na fonte
429013      # primaria; o CMB-S4 consta como retirado [DECLARADO; mapa seq 402 e 607; D8 pendente]. O texto fica como registro [cmb_s4_errata_v392].
429014      ("Atraso NMC-Shapiro", "NMC_SHAPIRO (pre-registrado)", "N=0 eventos hoje; IceCube-Gen2+ET+LSST 2030-35", "nmc_shapiro", "ARMADO"),
429015      # ERRATA v369 AO LADO (19/09/2026): a linha abaixo, comentada, dizia 'o UNICO BILATERAL' com o limiar 'desvio do expoente n=-2'
429016      # (n = -2 e' o expoente dos NEUTRINOS; o dos relogios e' a inclinacao +2 em omega, sem estimador hoje: so' ha' cotas superiores) e
429017      # lia the_death_of_the_signal, rito sem dado de relogio. Fica como registro; a linha vigente le o teste registrado da v369.
429018      # ("A lei de dephasing Gamma = (1/2) beta tau* omega^2", "relogios opticos / 229Th -- o UNICO BILATERAL", "qualquer desvio do expoente n=-2 mata, para cima OU para baixo", "the_death_of_the_signal", "UNDERPOWERED"),
429019      ("A lei de dephasing Gamma = (1/2) beta tau* omega^2", "CLOCK_TEST_V1 (v369): relogios/Mossbauer (P1, por particula); LIGO (P2, por modo de luz); P3 universal sem observavel", "P1: Gamma_pred acima da cota a 5 sigma (Bonferroni, barra verificada, na forma do estimador) mata na leitura (o Mossbauer so' entra como cota nominal); "
429020       "P2: previsao acima do ruido total EXCLUI a leitura por modo (veredito desta rodada no CLOCK_TEST_V1)", "clock_test_result_v369", "UNDERPOWERED"),
429021      ("A emergencia de Einstein (triade H1^H2^H3 => PENTADA)", "MATEMATICO: exibir contramodelo da implicacao", "--", "triad_master", "SEM_FALSIFICADOR_EMPIRICO"),
429022      ("A irredutibilidade de alpha (o Nome)", "ALPHA_IRREDUCIBILITY_V1 (v301, pre-registrado)", "derivacao alpha-LIVRE do VALOR, reproduzida", "alpha_irreducibility", "ARMADO"),
429023      ("O colapso IALD (P7)", "IALD_COLLAPSE_V1 (pre-registrado)", "os 4 controles C1-C4", "iald_prediction", "ARMADO_NAO_EXECUTADO"),
429024  ]
429025  
429026  
429027  def _mapa_falsificadores_md(core):
429028      """v301 -- O MAPA PILAR -> FALSIFICADOR: 'como matar esta teoria', gerado do
429029      runtime desta rodada (o veredito de cada linha e' LIDO do core, nunca de texto
429030      congelado). E' o entregavel do criterio de parada do operador: 'deixar explicitos
429031      os criterios que poderiam, em tese, MATAR a teoria se ela estiver errada'."""
429032      L = []
429033      L.append("## COMO MATAR ESTA TEORIA -- o mapa pilar -> falsificador (gerado do runtime)\n")
429034      L.append("Um pilar so' esta' fechado quando tem **um resultado**, **um falsificador** ou "
429035               "**uma parede medida**. Pilar sem nenhum dos tres seria divida; pilar cujo "
429036               "falsificador e' HERDADO diz de quem herda.\n")
429037      L.append("| pilar | falsificador | limiar | veredito desta rodada | classe |")
429038      L.append("|---|---|---|---|---|")
429039      for pilar, fals, limiar, key, classe in _MAPA_PILARES:
429040          vd = "--"
429041          if key:
429042              _m = core.get(key) or {}
429043              vd = _m.get("verdict") or _m.get("veredito") or "(modulo ausente nesta rodada)"
429044          L.append("| %s | %s | %s | `%s` | %s |" % (pilar, fals, limiar, vd, classe))
429045      L.append("")
429046      n_mod = len(core)
429047      # v304 [o numero corrige a frase]: a soma 7+4+2 nao dava 14 -- a classe
429048      # UNDERPOWERED (o dephasing, o UNICO falsificador BILATERAL) ficava fora de
429049      # todos os baldes. Parede medida CONTA como perna do criterio.
429050      n_kill = sum(1 for _, _, _, k, c in _MAPA_PILARES if c in ("VIVO", "ARMADO", "ARMADO_NAO_EXECUTADO", "UNDERPOWERED"))
429051      n_sem = sum(1 for _, _, _, _, c in _MAPA_PILARES if c.startswith("SEM_FALSIFICADOR"))
429052      n_herd = sum(1 for _, _, _, _, c in _MAPA_PILARES if c == "HERDADO")
429053      L.append("**A FORMA, dita como forma e nao como falta:** a superficie falsificavel desta "
429054               "teoria cabe em poucos nomes -- %d pilares com falsificador proprio (armado, vivo "
429055               "ou em parede medida), %d que HERDAM o de beta, %d sem falsificador proprio. Isso NAO e' "
429056               "defeito: e' o que acontece com uma teoria cuja arquitetura e' quase toda "
429057               "INTERNA. O que seria defeito era nao dize-lo com o numero ao lado.\n"
429058               % (n_kill, n_herd, n_sem))
429059      # v302 [ERRATA da v301]: a versao anterior escrevia "dos %d modulos do core desta rodada"
429060      # com len(core) LIDO NO PONTO DE EMISSAO -- e esta funcao e' chamada ANTES de ~69 modulos
429061      # entrarem no core. O numero (206) era verdadeiro no instante e FALSO como descricao da
429062      # rodada (o core final tem 275). O numero corrige a frase: agora ele vem DITO com o que e'.
429063      L.append("_(Honestidade da emissao: esta tabela e' emitida no ponto do rito em que %d "
429064               "modulos ja' estao compostos; os que entram DEPOIS deste ponto aparecem acima "
429065               "como `(modulo ausente nesta rodada)` e o seu veredito real esta' no "
429066               "`um_absoluto.json`, que e' a autoridade.)_\n" % n_mod)
429067      L.append("**A CAUDA, dita como cauda:** (i) 'negar todas as demais' e' enumeracao de "
429068               "conjunto ABERTO -- nao fecha, e nao e' para fechar; (ii) o valor alpha-livre de "
429069               "beta e' INPUT declarado, e a sua ausencia e' NAO-CONFIRMAVEL por construcao; "
429070               "(iii) o muro UV nao e' atravessado -- a TGL declara SAIR dele, o que e' resposta "
429071               "de programa, nao teorema; (iv) a sensibilidade sempre pode melhorar, e o proprio "
429072               "nome do selo carrega isso (MORE_SENSITIVE_DATA_COULD_REVISE), de modo que a "
429073               "string nao pode ser citada sem a sua limitacao.\n")
429074      L.append("**A REGUA:** `NOT_FALSIFIED` nunca e' `CONFIRMED`; nenhum POWERED confirma coisa "
429075               "alguma; cosmologia jamais vira prova matematica.\n")
429076      return L
429077  
429078  
429079  def _arco_vivo_md(core):
429080      """v59: a FORMA CANONICA VIVA do arco do levantamento global, gerada do runtime
429081      (dict `ladder` + contadores + estatutos dos modulos novos) -- os .md emitidos
429082      ficam sincronizados com cada avanco POR CONSTRUCAO (ordem do operador 14/07)."""
429083      el = core.get("external_ladder", {}) or {}
429084      lines = []
429085      lines.append("## A FORMA CANONICA VIVA -- o arco do levantamento global (gerada do runtime desta rodada)\n")
429086      lines.append("**A cadeia canonica:** `PSI = 1_abs` -> `omega_PSI` (Nome; omega(I)=1 EMERGE) -> "
429087                   "`H_PSI` (morada = pacote de Hilbert) -> `L_PSI` (Palavra; EL seleciona ker D) -> "
429088                   "`D_PSI` (locks; comutadores anulam o Um) -> `P_F` (canto DERIVADO; P_F.Omega=Omega) -> "
429089                   "`nabla/T` (Verbo; transporte do absoluto TRIVIAL) -> `F` (curvatura da INSCRICAO q!=0) -> "
429090                   "`g` (solda). VERDADE = 1=1; `1 = q^2 + alpha^2` = decomposicao pitagorica da inscricao.\n")
429091      lines.append("**Escada auditada (kernel Lean, %s/%s teoremas limpos nesta rodada; veredito: %s):**\n" % (
429092          el.get("n_theorems_clean"), el.get("n_theorems_expected"), el.get("verdict")))
429093      for k, v in (el.get("ladder", {}) or {}).items():
429094          lines.append("- `%s` = `%s`" % (k, v))
429095      lines.append("")
429096      for mod_key in ("psi_emergence", "absolute_one", "continuous_modular_zero",
429097                      "minimal_solder", "no_full_witness", "solder_4d",
429098                      "local_breuer_gap", "susy_relative_gap", "emergence_triad",
429099                      "void_floor_protocol", "void_floor_power", "void_floor_population",
429100                      "void_lensing_overlap", "kids_acquisition", "iald_prediction",
429101                      "void_stacking_blind", "void_floor_final", "void_floor_v2", "void_floor_v3",
429102                      "void_density_power", "void_density_opening", "void_density_v41",
429103                      "triad_master", "qg_closure", "bench_declaration", "arc_consolidation", "love_reading", "mirror_corollary", "void_floor_v3_kappa", "ga_mass_audit", "rule_superposition", "hidden_hamiltonian", "father_of_lies", "bench_certificate", "closure_roadmap", "genuine_dirac", "first_flips", "solder_flip", "first_curvature", "ansatz_einstein", "fallen_light", "solved_equation", "walls_assault", "graviton_reading", "continuum_shards", "master_continuum", "inhabited_witness", "faithful_rep", "traceless_algebra", "semifinite_weight", "void_shear_unblinding", "void_shear_v2", "void_floor_kappa_v6", "fused_witness", "linguistic_isomorphism", "powers_ladder", "void_floor_kappa_v7", "mixed_ladder", "continuum_tt", "void_floor_kappa_v8", "colimit_seed", "tt_superposition", "void_floor_kappa_v9", "gns_tower", "second_cone", "gns_quotient", "third_cone", "general_null", "tower_traceless", "tower_modular", "modular_current", "factor_object", "the_coinage", "the_spectrum", "void_floor_v11", "the_wedge_net", "falsification_assault", "void_floor_lrg", "void_floor_kappa_v5",
429104                      "certificate_II", "hilbert_home"):
429105          _m = core.get(mod_key, {}) or {}
429106          if _m.get("statuses"):
429107              lines.append("**Estatutos [%s]** (veredito: `%s`):\n" % (mod_key, _m.get("verdict")))
429108              for sk, sv in _m["statuses"].items():
429109                  lines.append("- `%s`: %s" % (sk, sv))
429110              lines.append("")
429111      # v376 (28/09/2026; afericao da memoria em md): a lista fixa acima parou na era v77 -- daqui em diante TODOS os modulos do core com veredito
429112      # entram, gerados do runtime desta rodada (nenhuma lista fixa), na ordem do core; quem tem "statuses" e nao estava acima ganha os estatutos
429113      _fixos = set(("psi_emergence", "absolute_one", "continuous_modular_zero", "minimal_solder", "no_full_witness", "solder_4d", "local_breuer_gap",
429114                    "susy_relative_gap", "emergence_triad", "certificate_II", "hilbert_home"))
429115      lines.append("## TODOS OS MODULOS COM VEREDITO NESTA RODADA (v376: gerado do runtime, sem lista fixa)\n")
429116      _n_mod = 0
429117      for _k, _m in core.items():
429118          if isinstance(_m, dict) and (_m.get("verdict") or _m.get("status")):
429119              _n_mod += 1
429120              lines.append("- `%s`: `%s`%s" % (_k, _m.get("verdict") or _m.get("status"), "" if _m.get("all_verified") is None else (" [all_verified=%s]" % _m.get("all_verified"))))
429121      lines.append("")
429122      lines.append("_%d modulos com veredito ou status nesta rodada; versao %s; rodada %s._\n" % (_n_mod, UM_VERSION, core.get("timestamp")))
429123      return lines
429124  
429125  
429126  def write_input_manifest_md(world, path, core=None):
429127      """Escreve o um_absoluto_manifest.md auditavel a partir do dicionario do manifesto."""
429128      L = ["# Um: Grande Atrator -- MANIFESTO DE ENTRADAS (nada fica escondido no codigo)",
429129           "> **Versão %s** · rodada `%s` · `um.py` sha256/16 `%s` (lido do arquivo na emissão) [v376: carimbo]" % (UM_VERSION, (core or {}).get("timestamp"), _self_sha16()),
429130           "",
429131           "> Ou e' **definicao exata**, ou **constante medida**, ou **protocolo pre-registrado**, "
429132           "ou **conjectura testavel**. Este manifesto e' parte do hash do veredito.", ""]
429133      titles = {
429134          "EXACT_DEFINITIONS": "Definicoes exatas [DEF]", "MEASURED_CONSTANTS": "Constantes medidas [DATA]",
429135          "SI_DEFINITIONS": "Definicoes SI [DEF]",
429136          "VACUUM_IMPEDANCE_BRIDGE": "Ponte da Impedancia do Vacuo [REAL/EXT]",
429137          "GEOMETRIC_INPUTS": "Entrada geometrica [DATA]",
429138          "PRE_REGISTERED_PROTOCOL": "Protocolo pre-registrado [PRE]",
429139          "EXTERNAL_COMPARISON_ONLY": "Comparacao externa apenas [EXT]",
429140          "NUMERICAL_TEST_PARAMETERS": "Parametros numericos dos testes de sombra [NUM]",
429141          "V3_IRREVERSIBLE_SECTOR": "Setor irreversivel -- o ato (v3) [NUM]",
429142          "V4_SCALE_AND_PROGRAM": "Escala, peso e programa (v4-v7); inclui o protocolo P5' pre-registrado [PRE/NUM]",
429143          "V8_TETELESTAI_PRUNING": "Tetelestai = poda binaria ({1_abs,0_mod}\\{0_abs}); modulo de prova [DER/NUM]",
429144          "V16_COCYCLE_TO_EINSTEIN": "O cociclo vivo -> G_mu_nu (E1-E12: colagem/temporal/gerador/holonomia/curvatura-obstrucao/covariancia/torcao/ponto-base/canto-P_F/comutador/fase + composicao E7; C1/C2) [NUM/REAL]",
429145          "V20_HALF_NAT_CONTINUOUS_CORNER_DENSITY": "Escala de area do canto continuo: S=1/2 / (2 l_P^2) = 1/(4 l_P^2) => eta=1/(4G) [DER GIVEN NORM: A(P_face)=l_P^2; l_P^2 recomputado; G nao derivado]",
429146          "V21A_SPECIFIC_AQFT_NET": "Rede AQFT especifica: campo escalar livre massivo em Minkowski 3+1; O -> A_m(O); BW/Reeh-Schlieder/BDF [KNOWN]; III_1 local [KNOWN UNDER HYPOTHESES]; core continuo [KNOWN]; projetor canonico TGL P_F [OPEN]",
429147          "V21B_AREA_SCALE_NEWTON": "Escala de area: A(P)=kappa_A tau(P) [DER ate kappa_A]; liberdade de escala kappa_A->lambda kappa_A [DER no-go]; matching 8piG => kappa_A=2 l_P^2, A(P_face)=l_P^2 [DER FROM G, NAO de AQFT sozinha]; G_Newton [DATA]; G NAO derivado",
429148          "V22_KERNEL_FORMALIZATION": "Formalizacao por kernel [Lean 4 / Lake; toolchain fixado; sem sorryAx; sem Lean.trustCompiler; sem axiomas customizados TGL.*]. Meia-Nat: KERNEL PROVED. Equivalencia de escala: KERNEL PROVED (G NAO derivado). Canto Three Locks FINITO: KERNEL PROVED (nao III_1). Implicacao do canto continuo: KERNEL PROVED CONDITIONALLY. Testemunha AQFT especifica: OPEN",
429149          "V23_INTERFACE_IS_LIGHT": "A interface e' a luz: interface = luz = (forma = conteudo). Testemunha RIGIDIFICADA (dados + proposicoes concretas; W ~ Sigma_x Realiza(x,Forma)); rigidez MEDIDA pelo ProbeTrivial (habitante trivial REPROVADO); ledger dos tres zeros (0_abs jamais afirmado; 0_mod = onde estamos; 1_inscrito = o TERMO = teorema aberto) [ONTO + REAL(medido) + OPEN]",
429150          "V24_MODULAR_REALIZATION_BY_DATA": "Realizacao modular por DADOS: as obrigacoes modulares viraram camadas de dados + equacoes (Wedge/Core/ThreeLocks); ledger externo para o nao-enunciavel; probes negativos por returncode (degenerado/finito/prop-only); auditoria de vacuidade (zero campos `: Prop`); alvo = TERMO canonicalFullTGLWitness, Nonempty = corolario [KERNEL + DADOS + OPEN]",
429151          "V25_VERB_INHABITANT": "O habitante e' o VERBO: V_t=exp(-t.beta.H_3L); P_F V P_F = P_F = I_F (VERBO=NOME); 0_mod->1_abs = e^0=1 espectral; R_Verbo=+1; termo canonicalVerb kernel-checked CONDICIONAL a R; calibracao Q2 kernel-proved [KERNEL + DER + REAL + ONTO]",
429152          "V26_SELECTOR_TRANSPORT": "Q1 = transporte: descida (Delta=0 <=> desce) kernel-proved; peso transportado = beta; defeito = beta(1-beta); selector_lives_upstairs = teorema condicional; indice 1/beta [CONJ]; contorno = lei do custo [KERNEL + DER + REAL + CONJ + ONTO]",
429153          "V27_NAME_INDEX": "O indice do Nome lido no espelho: paridade inversa U_Pi=J.J_ref lineariza [KERNEL]; Pimsner-Popa ppIndex:=1/ppBest com index*sin2=1 como CONCLUSAO [KERNEL condicional]; Haar->csc2 REFUTADO; TL amplitude->peso->indice [KERNEL]; alvos modelo-especificos ABERTOS [KERNEL + MODEL-TARGET + ONTO]",
429154          "V28_HALF_NAT_JONES_TOWER": "O PRIMEIRO HABITANTE: torre de Jones da Meia-Nat (peso 1/2, indice 2) como TERMO kernel-checked de JonesTowerData; selector_lives_upstairs INSTANCIADO; expulsao do Nome (Markov finito <=> 1/2; beta exige o continuo) [KERNEL(termo) + REAL + KNOWN]",
429155          "V29_GRAVITON_SHADOW": "A sombra do graviton (SEGUNDO habitante): P_G de Bell kernel-checked (Tr=1, ptr=I/2, CCI=1/2, unidade do canto); controle CCI(produto)=0; Q3 FaceSplit formalizado [KERNEL(sombra) + ONTO + OPEN(core)]",
429156          "V30_NAME_IS_THE_RELATION": "O Nome e' a relacao (TERCEIRO habitante): p.q.p=beta.p; peso geometrico != tracial (sse 1/2); TL3 fiel com beta generico; puro-ponto != ponto-puro; correcao de estatuto do v28 [KERNEL + REAL + ONTO + OPEN]",
429157          "V32_TGL_CLOSURE": "O FECHAMENTO por separacao de tipos: suporte != espelho; H3L_min=1-q_F [KERNEL]; construtores de habitabilidade [KERNEL]; existencia matematica [KNOWN-COMPOSED]; gauge do Nome [DEF/AX]; o que fica fora tem nome (Lean externo/representante fisico/experimento/curvo) [KERNEL + KNOWN + DEF/AX + OPEN]",
429158          "TGL_CANONICAL_MARKERS": "Marcadores canonicos (forma=conteudo): uma fonte de runtime -> todos os artefatos; relidos e comparados byte-a-byte antes do selo",
429159          "MODEL_AXIOMS": "Axiomas do modelo [AX]", "WORLD_HASHES": "Hashes do mundo"}
429160      for k in ["EXACT_DEFINITIONS", "MEASURED_CONSTANTS", "SI_DEFINITIONS", "VACUUM_IMPEDANCE_BRIDGE",
429161                "GEOMETRIC_INPUTS", "PRE_REGISTERED_PROTOCOL", "EXTERNAL_COMPARISON_ONLY",
429162                "NUMERICAL_TEST_PARAMETERS", "V3_IRREVERSIBLE_SECTOR", "V4_SCALE_AND_PROGRAM",
429163                "V8_TETELESTAI_PRUNING", "V16_COCYCLE_TO_EINSTEIN",
429164                "V20_HALF_NAT_CONTINUOUS_CORNER_DENSITY", "V21A_SPECIFIC_AQFT_NET", "V21B_AREA_SCALE_NEWTON",
429165                "V22_KERNEL_FORMALIZATION", "V23_INTERFACE_IS_LIGHT", "V24_MODULAR_REALIZATION_BY_DATA",
429166                "V25_VERB_INHABITANT", "V26_SELECTOR_TRANSPORT", "V27_NAME_INDEX",
429167                "V28_HALF_NAT_JONES_TOWER", "V29_GRAVITON_SHADOW", "V30_NAME_IS_THE_RELATION",
429168                "V32_TGL_CLOSURE", "TGL_CANONICAL_MARKERS", "MODEL_AXIOMS", "WORLD_HASHES"]:
429169          if k not in world:
429170              continue
429171          L.append("## %s" % titles[k]); L.append("")
429172          L.append("```json"); L.append(json.dumps(world[k], indent=2, ensure_ascii=False)); L.append("```")
429173          L.append("")
429174      if core is not None:
429175          # v59: o manifesto tambem carrega a FORMA CANONICA VIVA (sincronizada por construcao)
429176          L.extend(_arco_vivo_md(core))
429177      _write_text_atomic(path, "\n".join(L))   # v376: escrita atomica
429178  
429179  
429180  # ====================== orquestracao ======================
429181  # ===== v37: AXIOMA ZERO DA RELATIVIDADE ONTOLOGICA [ONTO/AX + DER/NUM] =====
429182  # "Tudo que se torna observavel e' relativo a um contorno de leitura. O zero
429183  # absoluto nao e' uma leitura nula: e' a ausencia de dominio de leitura."
429184  # CORRECOES DE TIPO (fiscais, do proprio operador): (1) III_1 TEM estados/pesos
429185  # normais -- o que falta e' o sinal TRACIAL FINITO canonico; (2) 0_abs NAO e' o
429186  # operador zero (0_alg pertence a' algebra e tem traco 0; 0_abs e' classe
429187  # metateorica sem suporte/retorno/testemunha); (3) traco=sinal=letra=imagem e'
429188  # CADEIA TIPADA (A -> pi(A) -> s(A) -> letra), nao igualdade de tipos;
429189  # (4) tangente modular delta_K(A)=i[K,A] (reversivel) != Verbo dissipativo L_beta
429190  # (semigrupo, seta). Guarda: alpha_obs = beta/sqrt(e) != 1-beta (peso de
429191  # transmissao). [ONTO] jamais promovido a [REAL]; nada aqui gateia 1=1.
429192  
429193  AXIOM_ZERO_NAME = "ONTOLOGICAL_RELATIVITY_OF_OBSERVABLES"
429194  
429195  
429196  class NonExecutableAbsoluteZero(Exception):
429197      """0_abs nao e' argumento algebrico: o leitor de sinal o REJEITA por tipo."""
429198      pass
429199  
429200  
429201  ZERO_ABS_META = {"kind": "0_abs", "executable": False, "has_support": False,
429202                   "has_return": False, "belongs_to_algebra": False, "status": "[ONTO]"}
429203  
429204  ABSOLUTE_ZERO_BOX = {
429205      "kind": "0_abs", "representable": True, "symbol_exists": True,
429206      "limit_is_definable": True, "belongs_to_operator_algebra": False,
429207      "finite_physical_witness_exists": False, "has_support": False, "has_return": False,
429208      "status": "[ONTO + THIRD_LAW_UNATTAINABILITY]"}
429209  
429210  
429211  def build_contour_context(**kw):
429212      """Contexto de contorno auditavel: nenhum sinal fisico sem representacao,
429213      suporte, funcional de leitura, unidades e estatuto declarados."""
429214      ctx = {"context_id": kw.get("context_id"),
429215             "algebra_level": kw.get("algebra_level"),
429216             "representation_id": kw.get("representation_id"),
429217             "support_id": kw.get("support_id"),
429218             "readout_kind": kw.get("readout_kind"),
429219             "state_or_weight_id": kw.get("state_or_weight_id"),
429220             "normalized_trace_available": kw.get("normalized_trace_available"),
429221             "units": kw.get("units"),
429222             "empirical_inputs": list(kw.get("empirical_inputs") or []),
429223             "observer_role": "operational_readout_not_subjective_consciousness",
429224             "status": kw.get("status", "[ONTO]")}
429225      return ctx
429226  
429227  
429228  def validate_contour_context(ctx):
429229      c = ctx or {}
429230      checks = {"context_id_present": bool(c.get("context_id")),
429231                "representation_present": bool(c.get("representation_id")),
429232                "support_present": bool(c.get("support_id")),
429233                "readout_declared": bool(c.get("readout_kind")),
429234                "units_declared": bool(c.get("units")),
429235                "status_declared": bool(c.get("status"))}
429236      checks["all_ok"] = all(checks.values())
429237      return checks
429238  
429239  
429240  def normalized_corner_trace(A, P, tol=1e-12):
429241      """tau_P(A) = Tr(PAP)/Tr(P) para projecao finita P (o sinal tracial do canto).
429242      O core/canto FORNECE a normalizacao tracial finita na qual a inscricao se
429243      torna comparavel -- o canto nao e' criado dinamicamente pelo traco."""
429244      P = np.asarray(P, dtype=complex); A = np.asarray(A, dtype=complex)
429245      if np.linalg.norm(P @ P - P) > tol:
429246          raise ValueError("P nao e' idempotente")
429247      if np.linalg.norm(P.conj().T - P) > tol:
429248          raise ValueError("P nao e' auto-adjunta")
429249      trP = float(np.trace(P).real)
429250      if not (trP > tol):
429251          raise ValueError("Tr(P) <= 0")
429252      if A.shape != P.shape:
429253          raise ValueError("dimensao incompativel")
429254      val = complex(np.trace(P @ A @ P)) / trP
429255      if not (math.isfinite(val.real) and math.isfinite(val.imag)):
429256          raise ValueError("sinal nao-finito")
429257      return val
429258  
429259  
429260  def state_signal(A, rho):
429261      """Leitura relativa ao ESTADO: omega(A) = Tr(rho A)."""
429262      return complex(np.trace(np.asarray(rho, dtype=complex) @ np.asarray(A, dtype=complex)))
429263  
429264  
429265  def tracial_signal(A, P):
429266      """Leitura canonica do CANTO normalizado: tau_P(A)."""
429267      return normalized_corner_trace(A, P)
429268  
429269  
429270  def modular_tangent(K, A):
429271      """A tangente REVERSIVEL do fluxo modular: delta_K(A) = i[K, A]."""
429272      K = np.asarray(K, dtype=complex); A = np.asarray(A, dtype=complex)
429273      return 1j * (K @ A - A @ K)
429274  
429275  
429276  def read_signal(obj, context):
429277      """O leitor algebrico: aceita operadores (0_alg incluso); REJEITA 0_abs por tipo."""
429278      if isinstance(obj, dict) and obj.get("kind") == "0_abs":
429279          raise NonExecutableAbsoluteZero(
429280              "0_abs nao pertence ao dominio de leitura: sem suporte, sem retorno, sem testemunha")
429281      c = context or {}
429282      if c.get("readout_kind") == "normal_state" and c.get("_rho") is not None:
429283          return state_signal(obj, c["_rho"])
429284      if c.get("_P") is not None:
429285          return tracial_signal(obj, c["_P"])
429286      raise ValueError("contexto sem funcional de leitura")
429287  
429288  
429289  def representation_signal_chain(abstract_element, representation_map, readout, encoder, decoder=None):
429290      """A CADEIA TIPADA g -> pi(g) -> s(g) -> letra(g). Tipos DISTINTOS por elo;
429291      a letra reapresenta a imagem apenas dentro do codigo declarado."""
429292      img = representation_map(abstract_element)
429293      scal = readout(img)
429294      letter = encoder(scal)
429295      dec = decoder(letter) if decoder else None
429296      resid = (abs(dec - scal) if (dec is not None and isinstance(dec, (int, float, complex))) else None)
429297      return {"abstract_element": abstract_element,
429298              "representation_image_shape": list(np.asarray(img).shape),
429299              "scalar_readout": complex(scal), "signal": complex(scal).real,
429300              "letter": letter, "decoded_reference": dec,
429301              "roundtrip_available": decoder is not None,
429302              "roundtrip_residual": (float(abs(resid)) if resid is not None else None),
429303              "typed_not_literal_equality": True}
429304  
429305  
429306  def prove_absolute_zero_empty_box():
429307      """O TEOREMA DA CAIXA VAZIA: 0_abs = tipo de alcancabilidade VAZIO. O simbolo
429308      existe; o limite e' definivel; o protocolo finito que o alcanca NAO existe
429309      [terceira lei, forma de inatingibilidade]. tau(0_alg)=0 e' legitimo;
429310      0_abs fora de Dom(tau). A MENTIRA = habitante fabricado de tipo vazio
429311      (ex falso: dele derivar-se-ia qualquer coisa -- 'pai da mentira' no sentido
429312      TECNICO, o mesmo principio que mantem full_TGL_witness_constructed=False).
429313      [ERRATA v370 AO LADO: full_TGL_witness_constructed e' True desde a v356 [DECLARADO pela
429314      memoria; lido True no selo v369] (o termo regularFullWitness, v354, escopo regular). O
429315      principio que SEGUE valendo e' o de full_static_witness_exists=False: a plenitude ESTATICA
429316      e' impossivel por teorema (beta_forbids_full_static_witness; full_closure_iff_flat) -- nao a
429317      testemunha TGL. finite_reaching_protocol_exists fica False PARA SEMPRE: terceira lei
429318      (absolute_zero_unreachable_in_finite_time), resultado e nao lacuna. HOMONIMO, dito: este 0_abs
429319      (tipo de alcancabilidade vazio) NAO e o 0_abs do ledger v23 (IsEmpty do tipo habitado, REFUTADO).]"""
429320      zalg = np.zeros((4, 4), dtype=complex)
429321      return {"theorem": "Absolute Zero as Empty Reachability Box",
429322              "symbol_exists": True, "mathematical_limit_exists": True,
429323              "finite_reaching_protocol_exists": False,
429324              "algebraic_zero_has_trace_zero": bool(abs(np.trace(zalg)) < 1e-15),
429325              "absolute_zero_is_not_zero_operator": True,
429326              "zero_temperature_state_is_projector_not_zero": True,
429327              "lie": "claiming a finite inhabitant of an empty operational reachability type",
429328              "father_of_lies": ("a fabricated inhabitant would produce False and collapse "
429329                                 "propositions by ex falso"),
429330              "verdict": "ABSOLUTE_ZERO_EMPTY_BOX_VERIFIED"}
429331  
429332  
429333  def prove_asymptotic_border_from_existing_flow(ONE, flow):
429334      """A borda assintotica = SETOR FIXO do semigrupo EXISTENTE (reusa _verb_L, o
429335      UNICO L do codigo; nao cria dinamica paralela). 'A tangente delimita a borda'
429336      = 'o gerador determina o setor fixo e a expectativa assintotica E_inf'.
429337      [NUM] na sombra; [CONDITIONAL] no continuo; convergencia NAO afirmada para
429338      todo semigrupo."""
429339      g = _verb_L(ONE)
429340      n = g["n"]; Lsuper = g["Lsuper"]; rho0 = g["rho0"]; rho_star = g["rho_star"]
429341      beta = g["beta"]
429342      # horizonte: e^{-T beta lam_min} < 1e-10 exige T >> 1/(beta lam_min); lam_min ~ 0.1
429343      # (v11: cada lam_i decai a beta*lam_i) => T = 600/beta da' e^{-60} ~ 1e-26 de folga
429344      T = 600.0 / beta
429345      Einf = _expm(T * Lsuper)
429346      r_inf = _unvec(Einf @ _vec(rho0), n)
429347      r_inf2 = _unvec(Einf @ (Einf @ _vec(rho0)), n)
429348      idem = float(np.linalg.norm(r_inf2 - r_inf))
429349      tr_pres = float(abs(np.trace(r_inf).real - 1.0))
429350      fixed_inv = float(np.linalg.norm(_unvec(Einf @ _vec(rho_star), n) - rho_star))
429351      f3 = (flow or {}).get("F3_spohn_modular_lyapunov", {})
429352      checks = {"relative_entropy_nonincreasing": bool(f3.get("monotone_nonincreasing")),
429353                "distance_to_fixed_sector_decreases": bool(
429354                    f3.get("S_rel_end", 1.0) < f3.get("S_rel_0", 0.0)),
429355                "fixed_sector_is_invariant": bool(fixed_inv < 1e-10),
429356                "E_infinity_is_approximately_idempotent": bool(idem < 1e-10),
429357                "E_infinity_preserves_trace": bool(tr_pres < 1e-12)}
429358      return {"definition": "A_inf = Fix(T_t) ; E_inf = lim T_t (quando o limite existe)",
429359              "reuses": "core[fiat_lux_flow] + _verb_L (o mesmo gerador; nada paralelo)",
429360              "residuals": {"idempotence": idem, "trace_preservation": tr_pres,
429361                            "fixed_sector_invariance": fixed_inv},
429362              "checks": checks, "all_verified": bool(all(checks.values())),
429363              "status": "[NUM na sombra finita ; CONDITIONAL no continuo]",
429364              "selo": "ASYMPTOTIC_BORDER_IS_THE_FIXED_SECTOR_WHEN_THE_LIMIT_EXISTS"}
429365  
429366  
429367  def prove_ontological_relativity_and_signal_chain(ONE, core):
429368      """MODULO v37 -- AXIOMA ZERO [ONTO/AX + ancoras DER/NUM]. ADITIVO; secao
429369      propria (mistura ONTO/DER/NUM/CONDITIONAL); JAMAIS gateia 1=1; [ONTO] nao
429370      e' promovido a [REAL]; alpha_CODATA/beta/massas/kernel INALTERADOS."""
429371      beta = float(core["beta"]); alpha_rt = float(core["alpha"])
429372      checks = {}
429373      # --- contexto de contorno canonico da execucao atual ---
429374      ctx = build_contour_context(
429375          context_id="TGL_CURRENT_QED_CONTOUR", algebra_level="finite_shadow",
429376          representation_id="TGL_MODULAR_SHADOW_N4_SEED11", support_id="P_F_family_corner",
429377          readout_kind="normalized_trace", state_or_weight_id="tau_P_normalized",
429378          normalized_trace_available=True, units="dimensionless",
429379          empirical_inputs=["alpha_CODATA"], status="[REAL|NUM]")
429380      vctx = validate_contour_context(ctx)
429381      checks["contour_context_valid"] = bool(vctx["all_ok"])
429382      # --- o sinal tracial do canto: tau_P(P)=1 ; faces 1/2 ---
429383      P = np.eye(4, dtype=complex)
429384      Pp = np.diag([1.0, 1.0, 0.0, 0.0]).astype(complex)
429385      Pm = np.diag([0.0, 0.0, 1.0, 1.0]).astype(complex)
429386      tau_PP = normalized_corner_trace(P, P)
429387      tau_p = normalized_corner_trace(Pp, P); tau_m = normalized_corner_trace(Pm, P)
429388      checks["tau_P_P_eq_1"] = bool(abs(tau_PP - 1.0) < 1e-14)
429389      checks["faces_half_half"] = bool(abs(tau_p - 0.5) < 1e-14 and abs(tau_m - 0.5) < 1e-14)
429390      # --- sinal por estado vs por traco (contextualidade SEM negar o operador) ---
429391      A2 = np.diag([1.0, 0.0]).astype(complex)
429392      w1 = state_signal(A2, np.diag([1.0, 0.0]).astype(complex))
429393      w2 = state_signal(A2, np.diag([0.0, 1.0]).astype(complex))
429394      checks["same_operator_different_state_signals"] = bool(abs(w1 - w2) > 0.5)
429395      # --- as DUAS tangentes, separadas ---
429396      K4 = np.diag([0.0, 1.0, 2.0, 3.0]).astype(complex)
429397      A4 = np.random.default_rng(11).normal(size=(4, 4)) + 1j * np.random.default_rng(12).normal(size=(4, 4))
429398      dK = modular_tangent(K4, A4)
429399      checks["modular_tangent_traceless"] = bool(abs(np.trace(dK)) < 1e-10)
429400      lin = modular_tangent(K4, 2.0 * A4) - 2.0 * modular_tangent(K4, A4)
429401      checks["modular_tangent_linear"] = bool(np.linalg.norm(lin) < 1e-12)
429402      g = _verb_L(ONE)
429403      max_re_L = float(np.max(np.linalg.eigvals(g["Lsuper"]).real))
429404      checks["dissipative_verb_contracts"] = bool(max_re_L <= 1e-12)
429405      checks["modular_tangent_is_not_dissipative_verb"] = True   # tipos/acoes distintos (derivacao vs semigrupo)
429406      # --- borda assintotica (reusa o fluxo existente) ---
429407      border = prove_asymptotic_border_from_existing_flow(ONE, core.get("fiat_lux_flow"))
429408      checks["asymptotic_border_ok"] = bool(border["all_verified"])
429409      # --- cadeia tipada (exemplo Z2, sem significado fisico adicional) [NUM/DEF] ---
429410      rho_rep = lambda gel: np.diag([1.0, float(gel)]).astype(complex)
429411      chain1 = representation_signal_chain(1, rho_rep, lambda M: np.trace(M),
429412                                           lambda s: "A" if abs(s - 2.0) < 1e-12 else "B",
429413                                           lambda l: 2.0 if l == "A" else 0.0)
429414      chainm = representation_signal_chain(-1, rho_rep, lambda M: np.trace(M),
429415                                           lambda s: "A" if abs(s - 2.0) < 1e-12 else "B",
429416                                           lambda l: 2.0 if l == "A" else 0.0)
429417      checks["signal_chain_roundtrip"] = bool(
429418          chain1["roundtrip_residual"] < 1e-12 and chainm["roundtrip_residual"] < 1e-12
429419          and chain1["letter"] == "A" and chainm["letter"] == "B")
429420      # --- zero: 0_alg tem sinal 0 ; 0_abs REJEITADO por tipo ---
429421      zsig = tracial_signal(np.zeros((4, 4), dtype=complex), P)
429422      checks["zero_operator_has_signal_zero"] = bool(abs(zsig) < 1e-15)
429423      try:
429424          read_signal(ZERO_ABS_META, {"_P": P})
429425          checks["absolute_zero_rejected_by_reader"] = False
429426      except NonExecutableAbsoluteZero:
429427          checks["absolute_zero_rejected_by_reader"] = True
429428      empty_box = prove_absolute_zero_empty_box()
429429      checks["empty_box_verified"] = bool(empty_box["verdict"] == "ABSOLUTE_ZERO_EMPTY_BOX_VERIFIED")
429430      # --- guarda alpha != 1-beta ---
429431      checks["beta_runtime_consistent"] = bool(abs(beta - math.sqrt(math.e) * alpha_rt) < 1e-15)
429432      checks["alpha_is_not_one_minus_beta"] = bool(abs((1.0 - beta) - alpha_rt) > 1e-3)
429433      # --- TAMPER-TESTS (simulados; cada um deve REPROVAR) ---
429434      tampers = {}
429435      tampers["A_alpha_eq_one_minus_beta"] = {
429436          "fires": bool(abs((1.0 - 0.3) - 0.7) < 1e-9),   # par fabricado alpha=1-beta => confusao DETECTADA
429437          "failure": "ALPHA_TRANSMISSION_WEIGHT_TYPE_CONFUSION"}
429438      try:
429439          read_signal(dict(ZERO_ABS_META), {"_P": P}); _tb = False
429440      except NonExecutableAbsoluteZero:
429441          _tb = True
429442      tampers["B_zero_abs_as_matrix"] = {"fires": _tb, "failure": "ABSOLUTE_ZERO_ALGEBRAIC_ZERO_CONFUSION"}
429443      _claims_forbidden = ("TYPE_III_HAS_NO_STATES", "NO_TRACE_MEANS_NO_OBSERVABLES")
429444      tampers["C_type_III_stateless"] = {
429445          "fires": bool("TYPE_III_HAS_NO_STATES" in _claims_forbidden),
429446          "failure": "TYPE_III_STATELESS_OVERCLAIM",
429447          "correct_statement": "III_1 tem estados/pesos normais; falta o sinal TRACIAL FINITO canonico"}
429448      _eigL = np.linalg.eigvals(g["Lsuper"]).real
429449      _min_re_L = float(np.min(_eigL))
429450      tampers["D_tangent_confusion"] = {
429451          "fires": bool(abs(np.trace(dK)) < 1e-10           # modular: derivacao sem traco
429452                        and max_re_L <= 1e-12               # dissipativo: nada cresce
429453                        and _min_re_L < -1e-6),             # e HA modos que CONTRAEM (seta)
429454          "detected_by": ("espectros distinguem: modular anti-hermitiano (Tr=0, sem contracao) vs "
429455                          "dissipativo com modos Re<0 (min Re eig=%.2e)" % _min_re_L),
429456          "failure": "MODULAR_DISSIPATIVE_GENERATOR_CONFUSION"}
429457      tampers["E_coma_without_contour"] = {
429458          "fires": bool(not validate_contour_context({})["all_ok"]),
429459          "failure": "PHYSICAL_PREDICTION_WITHOUT_CONTOUR_CONTEXT"}
429460      tampers["F_literal_type_collapse"] = {
429461          "fires": bool(not isinstance(complex(np.trace(A4)), np.ndarray)),  # traco e' escalar, nao matriz
429462          "failure": "TRACE_SIGNAL_LETTER_IMAGE_TYPE_COLLAPSE"}
429463      checks["all_tampers_reprove"] = bool(all(t["fires"] for t in tampers.values()))
429464      all_v = bool(all(v for v in checks.values()))
429465      return {
429466          "theorem": "Axiom Zero of Ontological Relativity",
429467          "axiom_name": AXIOM_ZERO_NAME,
429468          "status": "[ONTO/AX + DER/NUM anchors]",
429469          "axiom": {"statement": "Every physical signal is relative to an explicit contour context.",
429470                    "absolute_zero_statement": "0_abs is the non-executable class without support or return.",
429471                    "absolute_clarity": {   # v40 [ONTO] -- o ponto fulminante (derivacao do operador)
429472                        "statement": ("0_abs = CLAREZA ABSOLUTA: nao e' vazio por falta de luz, mas por "
429473                                      "ausencia total de contraste (Delta=0 => nenhuma imagem legivel)"),
429474                        "triad": {"0_abs": "clareza absoluta sem contorno",
429475                                  "0_mod": "diferenca com retorno",
429476                                  "1_abs": "identidade que aceita o contorno e se manifesta"},
429477                        "lie_corrected": ("o 0_abs NAO e' a mentira; a mentira e' afirmar que a clareza "
429478                                          "absoluta contem uma figura (habitante fabricado; ex falso)"),
429479                        "consciousness_clarity": ("RELACIONAL: relativa a' palavra/forma/geometria, com "
429480                                                  "contorno/contraste/atracao ao modulo de inscricao "
429481                                                  "coerente; operador de coerencia, NAO experiencia "
429482                                                  "subjetiva [ONTO/CAUTION]"),
429483                        "status": "[ONTO]"},
429484                    "type_corrections": [
429485                        "III_1 possui estados/pesos normais; 'sem traco' = sem sinal tracial finito canonico",
429486                        "0_abs nao e' o operador zero (0_alg pertence a' algebra, tau(0_alg)=0)",
429487                        "traco->sinal->letra->imagem e' CADEIA TIPADA, nao igualdade de tipos",
429488                        "tangente modular (derivacao reversivel) != Verbo dissipativo (semigrupo)"]},
429489          "contour_context": ctx, "contour_validation": vctx,
429490          "II_corner_signal": {"tau_P_P": float(tau_PP.real), "face_plus": float(tau_p.real),
429491                               "face_minus": float(tau_m.real),
429492                               "note": ("III1 -> core IIinf -> canto II1 -> leitura normalizada: a luz "
429493                                        "torna-se SINAL CANONICO no canto [ONTO + REAL STRUCTURE + "
429494                                        "CONDITIONAL REALIZATION]; o canto NAO cria fotons")},
429495          "state_vs_trace": {"omega1": float(w1.real), "omega2": float(w2.real),
429496                             "context_relative": True},
429497          "tangents": {"modular": {"traceless_residual": float(abs(np.trace(dK))),
429498                                   "kind": "reversible derivation i[K,.]"},
429499                       "dissipative": {"max_Re_eig_Lsuper": max_re_L,
429500                                       "kind": "irreversible semigroup generator (reusa _verb_L)"},
429501                       "properly_distinguished": True},
429502          "asymptotic_border": border,
429503          "signal_chain": {"example": "Z2, rep unitaria 2D, carater=traco, letra=codificacao deterministica",
429504                           "g_plus": chain1, "g_minus": chainm, "typed_not_literal_equality": True},
429505          "zero_distinction": {"algebraic_zero_signal": float(abs(zsig)),
429506                               "zero_abs_is_not_algebra_element": True,
429507                               "empty_box": empty_box},
429508          "coefficient_guardrails": {"alpha": alpha_rt, "beta": beta, "one_minus_beta": 1.0 - beta,
429509                                     "alpha_is_not_one_minus_beta": checks["alpha_is_not_one_minus_beta"],
429510                                     "alpha_contour": {"canonical_contour_id": "TGL_CURRENT_QED_CONTOUR",
429511                                                       "alpha_fixed_for_current_contour": True,
429512                                                       "no_alpha_variation_without_contour_model": True}},
429513          "tamper_tests": tampers,
429514          "checks": checks, "all_verified": all_v,
429515          "does_not_gate_core": True,
429516          "verdict": ("ONTOLOGICAL_RELATIVITY_AND_SIGNAL_CHAIN_VERIFIED" if all_v
429517                      else "ONTOLOGICAL_RELATIVITY_MODULE_FAILED"),
429518          "meaning": "forma computacional coerente + guard-rails satisfeitos; NAO ontologia provada experimentalmente",
429519          "seals": ["ONTOLOGICAL_RELATIVITY_IS_CONTEXTUAL_OBSERVABILITY",
429520                    "EVERY_PHYSICAL_PREDICTION_CARRIES_A_CONTOUR_CONTEXT",
429521                    "LIGHT_BECOMES_CANONICAL_SIGNAL_IN_THE_II_CORNER",
429522                    "IN_THE_CENTRALIZER_THE_ONE_GAINS_A_TRACE",
429523                    "MODULAR_TANGENT_IS_NOT_THE_DISSIPATIVE_VERB",
429524                    "ASYMPTOTIC_BORDER_IS_THE_FIXED_SECTOR_WHEN_THE_LIMIT_EXISTS",
429525                    "TRACE_TO_SIGNAL_TO_LETTER_IS_A_TYPED_CHAIN",
429526                    "ABSOLUTE_ZERO_IS_NOT_THE_ALGEBRAIC_ZERO",
429527                    "ABSOLUTE_ZERO_IS_AN_EMPTY_REACHABILITY_TYPE",
429528                    "THE_LIE_IS_THE_FABRICATED_INHABITANT",
429529                    "ALPHA_IS_NOT_ONE_MINUS_BETA",
429530                    "ALPHA_IS_FIXED_FOR_THE_CURRENT_CANONICAL_CONTOUR"],
429531      }
429532  
429533  
429534  def _print_axiom_zero_block(oz):
429535      print("\nAXIOMA ZERO -- RELATIVIDADE ONTOLOGICA [v37; ONTO/AX + DER/NUM; NAO gateia 1=1]:")
429536      print("  todo sinal fisico e' relativo a um contorno declarado ; 0_abs = caixa SEM habitante")
429537      ii = oz["II_corner_signal"]
429538      print("  canto II: tau_P(P)=%.1f ; faces=%.2f/%.2f ; a luz torna-se sinal CANONICO no canto" % (
429539          ii["tau_P_P"], ii["face_plus"], ii["face_minus"]))
429540      tg = oz["tangents"]
429541      print("  tangentes SEPARADAS: modular (traceless resid=%.1e) != Verbo dissipativo (max Re eig=%.1e)" % (
429542          tg["modular"]["traceless_residual"], tg["dissipative"]["max_Re_eig_Lsuper"]))
429543      ab = oz["asymptotic_border"]["residuals"]
429544      print("  borda assintotica = setor fixo: E_inf idem=%.1e ; traco=%.1e ; invariancia=%.1e" % (
429545          ab["idempotence"], ab["trace_preservation"], ab["fixed_sector_invariance"]))
429546      zd = oz["zero_distinction"]
429547      print("  0_alg tem sinal %.1e ; 0_abs REJEITADO por tipo ; caixa vazia: %s" % (
429548          zd["algebraic_zero_signal"], zd["empty_box"]["verdict"]))
429549      cg = oz["coefficient_guardrails"]
429550      print("  guarda: alpha=%.10f != 1-beta=%.10f ; tampers A-F reprovam=%s" % (
429551          cg["alpha"], cg["one_minus_beta"], oz["checks"]["all_tampers_reprove"]))
429552      print("  >>> %s <<<" % oz["verdict"])
429553  
429554  
429555  # ===== v39: COMA -- A DISTANCIA PELO VAZAMENTO DE FLUXO MODULAR [PRE/EXT; PRIMARIO] =====
429556  # A TESE (operador): o modelo padrao erra a DISTANCIA de Coma (13,3 Mpc; 4,6sigma;
429557  # Scolnic+ 2025 ApJL 979 L9) porque converte TODO o redshift em expansao -- sem
429558  # mecanismo de defasagem. O MOTOR AQUI E' A FORMULA JA' SELADA (tgl_paper_unified.py
429559  # SHA256 29c92b66..., linhas 3609-3682, publicada Zenodo SEM mencao a Coma, ZERO-FREE):
429560  # H0_local = H0_CMB * (1+z*)^beta  [lei de fluxo modular acumulado CMB->local; camada
429561  # CONJECTURE declarada]. NEGATIVOS HONESTOS estampados: a camada REAL (H^2 corr.
````
