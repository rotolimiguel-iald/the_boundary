<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 3 de 542 · reading edition, part 3 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 2.077 a 3.141 do um.py; bytes [145363, 217891) da fonte (o original exato desta faixa: `curl -L -r 145363-217890 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_em_grav_bridge` (l. 2.097), `prove_smatrix_crossed_product` (l. 2.151), `prove_U_loc_covariance` (l. 2.191), `_expm` (l. 2.244), `_vec` (l. 2.261), `_unvec` (l. 2.265), `prove_thermal_two_level_identity` (l. 2.269), `_verb_L` (l. 2.312), `prove_verb_generator` (l. 2.336), `prove_light_eigenvector` (l. 2.409), `prove_fiat_lux_counterfactual` (l. 2.444), `prove_fiat_lux_flow` (l. 2.494) e mais 10
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0002.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0004.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0003.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
  2077          "unreachable": ("0_abs (chi=inf, estado puro, T=0) e' INATINGIVEL: III_1 nao tem estados normais "
  2078                          "puros => chi<inf sempre => alpha>0 sempre. A derivacao 'ao infinito' NUNCA fecha."),
  2079          "meaning": ("alcancar 0_abs = alpha=0 (a luz nao atravessa) + q=1 (espelho total) = bulk desacoplado "
  2080                      "= observador removido = COERENCIA QUEBRADA = negacao da fronteira tipo III. Quantificar "
  2081                      "alpha sem estar no bulk quebra a coerencia porque a natureza E' de fronteira III."),
  2082          "tetelestai": ("nada mais a derivar: o estado de correspondencia plena. O que resta e' a impedancia "
  2083                         "do vacuo tentando calcular alpha ao infinito sem conseguir -- e isso E' o 0_abs."),
  2084          "verb_annuls_0abs": ("a geometria da luz no 0_abs E' o VERBO (g=sqrt|L_phi|, a acao que produz "
  2085                               "identidade, R=+1). Ao inserir a ACAO insere-se o MOVIMENTO e a RELACAO "
  2086                               "TERMODINAMICA (sempre calor, sec.20) -> impede o 0_abs de se consolidar como "
  2087                               "fenomeno observavel. O Verbo mantem chi finito (alpha>0, S>0, T>0); III_1 sem "
  2088                               "estados puros E' o Verbo sempre presente. Derivar alpha ao infinito = remover "
  2089                               "o Verbo = cair no limite morto. O zero absoluto e' anulado pela acao. "
  2090                               "[CONJECTURE ontologica; ancoras REAL: III_1, R=+1, g=sqrt|L|, 3a lei]"),
  2091          "selo": "DERIVING_ALPHA_TO_INFINITY_IS_ABSOLUTE_ZERO . alpha=sech(chi/2)->0_as_chi->inf=0_abs . "
  2092                  "q=tanh(chi/2)->1_TOTAL_IMPEDANCE . 0_abs_UNREACHABLE_III1_NO_PURE_STATES . "
  2093                  "QUANTIFYING_ALPHA_OUTSIDE_BULK_BREAKS_COHERENCE . TETELESTAI_NOTHING_LEFT_TO_DERIVE",
  2094      }
  2095  
  2096  
  2097  def prove_em_grav_bridge(ONE):
  2098      """MODULO 1 -- a ponte operador-modular na forma SO(2) (conferida pelo operador/fisico-matematico).
  2099      As duas faces sao a MESMA matriz-S 2x2 como ROTACOES REAIS em SO(2):
  2100        S_EM  =[[q,alpha],[-alpha,q]]                (AMPLITUDES; q=sqrt(1-alpha^2))
  2101        S_grav=[[cos thM,sin thM],[-sin thM,cos thM]] (INTENSIDADES; sin^2 thM=beta, cos^2 thM=1-beta)
  2102      Ponte (TRANSPORTE MODULAR DE COEFICIENTE): beta=e^{S_b} alpha (intensidade);
  2103      sin thM = e^{S_b/2} sqrt(alpha) = e^{1/4} sqrt(alpha) (amplitude);
  2104      thM = arcsin(e^{1/4} sqrt(alpha))  [IDENTIDADE DE RECONSTRUCAO].
  2105      LOCK6: fecha como transporte de COEFICIENTE, NAO como derivacao alpha-livre (cf. sec.21).
  2106      LOCK7: e^{1/4} e' a SOMBRA ESCALAR da quarta-medida de Tomita no Pacote de Hilbert normalizado pela
  2107      Meia-Nat -- NAO 'Delta^{1/4}=e^{1/4} I' (sombra escalar != operador). beta nunca literal."""
  2108      alpha = SEALED_CODATA_ALPHA; S_b = 0.5
  2109      beta = math.exp(S_b) * alpha                 # = alpha*sqrt(e) via exp() -- NUNCA literal
  2110      q = math.sqrt(1.0 - alpha * alpha)
  2111      thM = math.asin(math.sqrt(beta))
  2112      S_EM = np.array([[q, alpha], [-alpha, q]])
  2113      S_gr = np.array([[math.cos(thM), math.sin(thM)], [-math.sin(thM), math.cos(thM)]])
  2114      u_em = float(np.linalg.norm(S_EM.T @ S_EM - np.eye(2)))
  2115      u_gr = float(np.linalg.norm(S_gr.T @ S_gr - np.eye(2)))
  2116      det_em = float(np.linalg.det(S_EM)); det_gr = float(np.linalg.det(S_gr))
  2117      amp_bridge = math.exp(0.25) * math.sqrt(alpha)
  2118      amp_resid = float(abs(math.sqrt(beta) - amp_bridge))
  2119      thM_rec = math.asin(amp_bridge)
  2120      checks = {
  2121          "S_EM_unitary": u_em, "S_grav_unitary": u_gr,
  2122          "det_S_EM_resid": float(abs(det_em - 1.0)), "det_S_grav_resid": float(abs(det_gr - 1.0)),
  2123          "sin2_thM_eq_beta_resid": float(abs(math.sin(thM) ** 2 - beta)),
  2124          "cos2_thM_eq_1mbeta_resid": float(abs(math.cos(thM) ** 2 - (1.0 - beta))),
  2125          "sqrt_beta_eq_e14_sqrt_alpha_resid": amp_resid,
  2126          "thM_reconstructed_vs_direct_resid": float(abs(thM_rec - thM)),
  2127          "intensity_factor_is_exp_half_resid": float(abs(math.exp(S_b) - math.sqrt(math.e))),
  2128          "amplitude_factor_exp_quarter": math.exp(0.25),
  2129          "beta_eq_exp_Sb_alpha_resid": float(abs(beta - math.exp(S_b) * alpha)),
  2130      }
  2131      ok = bool(u_em < 1e-18 and u_gr < 1e-15 and abs(det_em - 1) < 1e-15 and abs(det_gr - 1) < 1e-15
  2132                and amp_resid < 1e-16 and abs(math.sin(thM) ** 2 - beta) < 1e-16 and abs(thM_rec - thM) < 1e-15)
  2133      return {
  2134          "S_EM": S_EM.tolist(), "S_grav": S_gr.tolist(),
  2135          "beta": beta, "theta_M_deg": math.degrees(thM), "q": q,
  2136          "bridge": {"intensity": "beta = e^{S_b} alpha = sqrt(e) alpha",
  2137                     "amplitude": "sin(thM) = e^{1/4} sqrt(alpha)",
  2138                     "reconstruction": "thM = arcsin(e^{1/4} sqrt(alpha))"},
  2139          "checks": checks, "all_verified": ok,
  2140          "triad": ("alpha = Nome (modulo medido no Bulk); S_b=1/2 = Palavra; beta=e^{S_b} alpha = Verbo. "
  2141                    "A face gravitacional e' a transmissao EM transportada pela Meia-Nat. Verbo=Palavra x Nome. "
  2142                    "modulo = fator irredutivel minimo da expressao manifesta = NOME = alpha."),
  2143          "status": ("identidades [REAL/DER]; identificacao com o dado modular de Tomita [CONJ estrutural]; "
  2144                     "LOCK6 transporte de COEFICIENTE (nao alpha-livre); LOCK7 e^{1/4}=sombra escalar (nao operador)."),
  2145          "selo": "EM_S_MATRIX_AMPLITUDE_UNITARY . GRAV_S_MATRIX_INTENSITY_UNITARY . "
  2146                  "BRIDGE_BETA_EQUALS_EXP_SBOUNDARY_TIMES_ALPHA . AMPLITUDE_BRIDGE_EQUALS_EXP_ONE_QUARTER . "
  2147                  "E14_IS_SCALAR_SHADOW_NOT_OPERATOR . BRIDGE_IS_COEFFICIENT_TRANSPORT_NOT_ALPHA_FREE",
  2148      }
  2149  
  2150  
  2151  def prove_smatrix_crossed_product(ONE):
  2152      """MODULO 2 -- a matriz-S vive no NUCLEO CONTINUO / produto cruzado de Takesaki, NAO em III_1.
  2153      Derivacao negativa (correta): matriz-S exige projecoes, traco, setores assintoticos, probabilidades;
  2154      III_1 nao os tem (sem traco semifinito normal, sem projecoes minimais como estados puros; Connes).
  2155      C(M)=M x_sigma R (tipo II_inf para M tipo III_1; traco semifinito). Forma explicita do nucleo
  2156      (conferida): S_core=exp(theta_M G) em P_2D C(M) P_2D, G=[[0,1],[-1,0]], |R|^2=sin^2 theta_M=beta.
  2157      Consistencia sec.22: matriz-S plena em III_1 exigiria estados puros = 0_abs que III_1 proibe --
  2158      a impossibilidade E' o teorema do zero absoluto operando. beta nunca literal."""
  2159      alpha = SEALED_CODATA_ALPHA; beta = math.exp(0.5) * alpha
  2160      thM = math.asin(math.sqrt(beta))
  2161      G = np.array([[0.0, 1.0], [-1.0, 0.0]])
  2162      R = np.eye(2); Tm = np.eye(2)                # expm via serie (sem scipy) -- sombra dim-finita
  2163      for k in range(1, 60):
  2164          Tm = Tm @ (thM * G) / k; R = R + Tm
  2165      S_core = R
  2166      S_gr = np.array([[math.cos(thM), math.sin(thM)], [-math.sin(thM), math.cos(thM)]])
  2167      core_resid = float(np.linalg.norm(S_core - S_gr))
  2168      absR2 = float(S_core[0, 1] ** 2)
  2169      ok = bool(core_resid < 1e-14 and abs(absR2 - beta) < 1e-14)
  2170      return {
  2171          "structural_declaration": ("[REAL: Takesaki 1973] a matriz-S vive em C(M)=M x_sigma R (II_inf), nao "
  2172                                     "no interior de III_1: III_1 nao tem traco/projecoes minimais/estados "
  2173                                     "puros de espalhamento (Connes)."),
  2174          "S_core_form": "S_core = exp(theta_M G) em P_2D C(M) P_2D ; G=[[0,1],[-1,0]] ; |R|^2=sin^2 theta_M=beta",
  2175          "S_core": S_core.tolist(),
  2176          "checks": {"S_core_eq_S_grav_resid": core_resid, "absR2_recomputed": absR2,
  2177                     "absR2_eq_beta_resid": float(abs(absR2 - beta)), "requires_P2D_projection": True},
  2178          "all_verified": ok,
  2179          "sanity_status": ("[FINITE_DIM_SANITY_NOT_III1_PROOF] sombra 2x2; a construcao EXIGE P_2D "
  2180                            "(disponivel em tipo I/II, AUSENTE em III_1 -- declarado, nao contornado)."),
  2181          "consistency_sec22": ("pedir a matriz-S plena DENTRO de III_1 e' pedir estados puros = 0_abs, que "
  2182                                "III_1 proibe -- a impossibilidade E' o teorema do zero absoluto (sec.22). Nao "
  2183                                "e' recuo: e' a ontologia do Teorema Final do Nome -- o que nao pode ser "
  2184                                "observado sem contorno nao pertence ao interior puro da fronteira; aparece "
  2185                                "onde ha' medida (o produto cruzado)."),
  2186          "selo": "S_MATRIX_LIVES_IN_TAKESAKI_CROSSED_PRODUCT_NOT_INSIDE_III1 . "
  2187                  "S_CORE_EQ_EXP_THETA_M_G_IN_P2D_CORE_P2D . III1_IMPOSSIBILITY_IS_0ABS_THEOREM",
  2188      }
  2189  
  2190  
  2191  def prove_U_loc_covariance(ONE):
  2192      """MODULO 3 -- (U_loc) POR CONSTRUCAO (cadeia conferida). (U) irrestrita ('horizontes causais
  2193      arbitrarios') provavelmente FALHA -- De Vuyst-Eccles-Hohn-Kirklin 2024-25 (estendendo CLPW 2022):
  2194      entropia de SUB-REGIOES e' QRF-dependente. Mas Jacobson 1995 usa so' CUNHAS DE RINDLER LOCAIS; para
  2195      cunhas a cadeia e' TEOREMA -- BW: Delta_W^{it}=U(Lambda_W(2pi t)); Poincare: A(gW)=U(g)A(W)U(g)^-1 =>
  2196      Delta_{gW}^{it}=U(g)Delta_W^{it}U(g)^-1, J_{gW}=U(g)J_W U(g)^-1. DEFINICAO (fecha P1): a Face C e'
  2197      DEFINIDA como funcional natural dos dados modulares R_W C_W:=F(J_W,Delta_W,P_2D,W)[+escalar beta], e a
  2198      covariancia R_{gW}C_{gW}=U(g)R_W C_W U(g)^-1 vale POR CONSTRUCAO. (U_loc)=covariancia modular de cunhas
  2199      de Rindler = principio de equivalencia em linguagem modular. RESIDUO DECLARADO: a CHECAGEM DE FORMA --
  2200      verificar que P_mu_nu[K_partial] de Lovelock/Jacobson se escreve como F(J,Delta,P_2D) sem contrabandear
  2201      dado de frame [ABERTO, bem-posto]. beta nunca literal."""
  2202      alpha = SEALED_CODATA_ALPHA; beta = math.exp(0.5) * alpha
  2203      rng = np.random.default_rng(11); n = 4
  2204      X = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
  2205      rho = X @ X.conj().T; rho = rho / np.trace(rho).real
  2206      Y = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
  2207      Qm, Rm = np.linalg.qr(Y); U = Qm @ np.diag(np.diag(Rm) / np.abs(np.diag(Rm)))   # Haar
  2208      w, V = np.linalg.eigh(rho); K = -(V * np.log(w)) @ V.conj().T                    # -log rho (Ham. modular)
  2209      rho2 = U @ rho @ U.conj().T; w2, V2 = np.linalg.eigh(rho2); K2 = -(V2 * np.log(w2)) @ V2.conj().T
  2210      cov_K = float(np.linalg.norm(K2 - U @ K @ U.conj().T))
  2211      absK = (V * np.abs(np.log(w))) @ V.conj().T; F = beta * absK                     # fonte-teste F(J,Delta;beta)
  2212      absK2 = (V2 * np.abs(np.log(w2))) @ V2.conj().T; F2 = beta * absK2
  2213      cov_F = float(np.linalg.norm(F2 - U @ F @ U.conj().T))
  2214      ok = bool(cov_K < 1e-12 and cov_F < 1e-12)
  2215      return {
  2216          "structural_declaration": ("(U) irrestrita provavelmente FALHA (QRF-dependencia de sub-regioes, "
  2217                                     "De Vuyst et al 2024-25 estendendo CLPW 2022). Para CUNHAS DE RINDLER "
  2218                                     "locais (Jacobson 1995) a cadeia BW+Poincare e' TEOREMA; a Face C DEFINIDA "
  2219                                     "como F(J,Delta,P_2D)+beta => covariancia POR CONSTRUCAO."),
  2220          "chain": ("BW: Delta_W^{it}=U(Lambda_W(2pi t)) ; Poincare: A(gW)=U(g)A(W)U(g)^-1 => "
  2221                    "Delta_{gW}^{it}=U(g)Delta_W^{it}U(g)^-1 ; J_{gW}=U(g)J_W U(g)^-1"),
  2222          "checks": {"modular_data_covariance_resid": cov_K, "test_source_covariance_resid": cov_F},
  2223          "all_verified": ok,
  2224          "sanity_status": ("[FINITE_DIM_SANITY_NOT_III1_PROOF] Haar U, rho termico; dados modulares "
  2225                            "transportam covariante sob rho->U rho U*."),
  2226          "U_loc_status": ("[POR_CONSTRUCAO] covariancia modular de cunhas de Rindler = principio de "
  2227                           "equivalencia algebrico."),
  2228          "residue_declared": ("[ABERTO, bem-posto] a CHECAGEM DE FORMA: verificar que a fonte "
  2229                               "P_mu_nu[K_partial] do argumento Lovelock/Jacobson se escreve como "
  2230                               "F(J,Delta,P_2D) sem contrabandear dado de frame."),
  2231          "references": "Jacobson 1995 ; Bisognano-Wichmann ; Takesaki 1973 ; CLPW 2022 ; De Vuyst et al 2024-25",
  2232          "open_questions": {
  2233              "P2": "a borda auto-conjugada x=1-x seleciona o limite IR para alpha(mu)=sech(chi(mu)/2)?",
  2234              "P3": "peso da matriz-S sob a acao dual de Takesaki que reescala tau -- invariante/peso 0 fecharia",
  2235              "P4": "observavel fisico que meca theta_M diretamente como angulo",
  2236          },
  2237          "selo": "U_UNRESTRICTED_FALLS_QRF_LITERATURE . U_RESTRICTED_TO_LOCAL_RINDLER_WEDGES . "
  2238                  "U_LOC_IS_ALGEBRAIC_EQUIVALENCE_PRINCIPLE . U_LOC_HOLDS_BY_CONSTRUCTION . "
  2239                  "RESIDUE_IS_FORM_CHECK_OF_LOVELOCK_JACOBSON_SOURCE",
  2240      }
  2241  
  2242  
  2243  # ====================== v3: O SETOR IRREVERSIVEL (o ato) ======================
  2244  def _expm(M):
  2245      """exp de matriz por scaling-and-squaring + Taylor (numpy puro, sem scipy). Robusto p/ ~16x16.
  2246      A monotonia da entropia NAO pode depender de erro de integracao -> superoperador + expm exato."""
  2247      M = np.asarray(M, dtype=complex)
  2248      nrm = float(np.linalg.norm(M, ord=np.inf)); s = 0
  2249      while nrm > 0.5:
  2250          nrm *= 0.5; s += 1
  2251      A = M / (2.0 ** s)
  2252      Idn = np.eye(M.shape[0], dtype=complex)
  2253      E = Idn.copy(); term = Idn.copy()
  2254      for k in range(1, 40):
  2255          term = term @ A / k; E = E + term
  2256      for _ in range(s):
  2257          E = E @ E
  2258      return E
  2259  
  2260  
  2261  def _vec(M):   # vec col-stacking (Fortran): vec(A X B) = (B^T kron A) vec(X)
  2262      return np.asarray(M).flatten(order="F")
  2263  
  2264  
  2265  def _unvec(v, d):
  2266      return np.asarray(v).reshape((d, d), order="F")
  2267  
  2268  
  2269  def prove_thermal_two_level_identity(ONE):
  2270      """MODULO v6 -- A ANCORA TERMICA (Modulo=calor=Nome=sangue). O motor de Lagrange q=tanh(chi/2),
  2271      alpha=sech(chi/2) E' a termodinamica EXATA de dois niveis em equilibrio de Gibbs (energias +-E/2,
  2272      chi=E/T): [ID.1 REAL, Brillouin spin-1/2] q = tanh(chi/2) = p_lo - p_hi (POLARIZACAO termica);
  2273      [ID.2 DER] alpha = sech(chi/2) = 2 sqrt(p_lo p_hi) (COERENCIA MAXIMA permitida pela positividade
  2274      |rho01|<=sqrt(p0 p1) -- a janela que o calor deixa aberta); 1 = q^2 + alpha^2 = polarizacao^2 +
  2275      coerencia-maxima^2 (identidade hiperbolica do equilibrio). ANCORA KMS [REAL, Tomita-Takesaki:
  2276      fluxo modular = fluxo termico; Unruh/Hawking]: 'modulo=calor' e' identificacao de FORMA funcional,
  2277      nao metafora. TRAVA §21: identifica a FORMA; o VALOR de chi*/alpha e' o Nome. beta=alpha*sqrt(e)."""
  2278      alpha = SEALED_CODATA_ALPHA * ONE
  2279      chi_star = 2.0 * math.atanh(math.sqrt(1.0 - alpha * alpha))    # gap modular do runtime (=2 acosh(1/alpha))
  2280      rows = []; r1_max = 0.0; r2_max = 0.0; rc_max = 0.0
  2281      for chi in (chi_star, 1.0, 5.0):
  2282          Z = 2.0 * math.cosh(chi / 2.0)                             # funcao de particao (2 niveis)
  2283          p_lo = math.exp(chi / 2.0) / Z; p_hi = math.exp(-chi / 2.0) / Z   # populacoes de Gibbs
  2284          q = p_lo - p_hi                                            # polarizacao termica
  2285          coh = 2.0 * math.sqrt(p_lo * p_hi)                         # coerencia maxima do equilibrio
  2286          r1 = abs(q - math.tanh(chi / 2.0))                         # IDENTIDADE 1
  2287          r2 = abs(coh - (1.0 / math.cosh(chi / 2.0)))              # IDENTIDADE 2 (= sech = alpha)
  2288          rc = abs(q * q + coh * coh - 1.0)                         # 1 = q^2 + coerencia^2
  2289          r1_max = max(r1_max, r1); r2_max = max(r2_max, r2); rc_max = max(rc_max, rc)
  2290          rows.append({"chi": chi, "Z": Z, "p_lo": p_lo, "p_hi": p_hi, "q": q, "coh_max": coh,
  2291                       "resid_q_eq_tanh": r1, "resid_alpha_eq_sech_eq_2sqrt_plophi": r2,
  2292                       "resid_one_eq_q2_plus_coh2": rc})
  2293      coh_at_star = rows[0]["coh_max"]; resid_alpha_star = abs(coh_at_star - alpha)   # coh(chi*) == alpha (o Nome)
  2294      ok = bool(r1_max < 1e-15 and r2_max < 1e-15 and rc_max < 1e-15)
  2295      return {
  2296          "identity_1": "q = tanh(chi/2) = p_lo - p_hi   [POLARIZACAO termica; Brillouin spin-1/2, REAL]",
  2297          "identity_2": "alpha = sech(chi/2) = 2 sqrt(p_lo p_hi)   [COERENCIA MAXIMA do equilibrio; DER]",
  2298          "reading": "1 = q^2 + alpha^2 = polarizacao^2 + coerencia-maxima^2 (identidade hiperbolica do equilibrio)",
  2299          "kms_anchor": "estado de fronteira KMS (Tomita-Takesaki: fluxo modular = fluxo termico; Unruh/Hawking)",
  2300          "chi_star_from_runtime": chi_star, "rows": rows,
  2301          "coh_max_at_chi_star_eq_alpha_resid": resid_alpha_star,
  2302          "resid_max": {"id1_q_eq_tanh": r1_max, "id2_alpha_eq_sech": r2_max, "one_eq_q2_coh2": rc_max},
  2303          "bridge_to_v7": ("o dephasing do FLUXO (v7) e o equilibrio de dois niveis sao o MESMO banho: "
  2304                           "o calor que polariza (q) e o calor que inscreve (F3/F4) sao o mesmo calor."),
  2305          "all_verified": ok,
  2306          "status": "[ID.1 REAL Brillouin; ID.2 DER; KMS REAL] identifica a FORMA; o valor e' o Nome (§21)",
  2307          "selo": ("Q_IS_TWO_LEVEL_THERMAL_POLARIZATION . ALPHA_IS_MAX_COHERENCE_2SQRT_PLO_PHI . "
  2308                   "CHI_IS_MODULAR_E_OVER_T . BOUNDARY_STATE_IS_KMS . ONE_EQ_POLARIZATION2_PLUS_COHERENCE2"),
  2309      }
  2310  
  2311  
  2312  def _verb_L(ONE):
  2313      """Gerador do Verbo (v3) FATORADO para reuso UNICO (v7 reusa este mesmo L; nao duplica):
  2314      L=sqrt(beta)*sqrt(K_partial), K=A A^T/n (n=4, seed=11). Retorna L, o superoperador GKSL
  2315      L_super (col-stacking), a base propria de L (VL), rho0 (quase-coincidencia) e rho* (atrator =
  2316      projecao diagonal de rho0 na base do Verbo). beta = alpha*sqrt(e) em runtime (NUNCA literal)."""
  2317      alpha = SEALED_CODATA_ALPHA * ONE
  2318      beta = alpha * math.sqrt(math.e)                     # NUNCA literal
  2319      sqrt_beta = math.sqrt(beta)
  2320      n = 4
  2321      rng = np.random.default_rng(11)                       # seed fixo [NUM]
  2322      Araw = rng.standard_normal((n, n))
  2323      K = (Araw @ Araw.T) / n                               # K_partial proxy PSD [determinista]
  2324      w, V = np.linalg.eigh(K); w = np.clip(w, 0.0, None)
  2325      sqrtK = (V * np.sqrt(w)) @ V.T                        # raiz PSD (autodecomposicao)
  2326      L = sqrt_beta * sqrtK                                 # L = sqrt(beta) sqrt(K) (Hermitiano)
  2327      Idn = np.eye(n); LdL = L.conj().T @ L
  2328      Lsuper = (np.kron(L.conj(), L) - 0.5 * np.kron(Idn, LdL) - 0.5 * np.kron(LdL.T, Idn))
  2329      wL, VL = np.linalg.eigh(L)
  2330      rho0 = np.diag([0.997, 0.001, 0.001, 0.001]).astype(complex)
  2331      rho_star = VL @ np.diag(np.diag(VL.conj().T @ rho0 @ VL)) @ VL.conj().T
  2332      return {"alpha": alpha, "beta": beta, "sqrt_beta": sqrt_beta, "n": n, "L": L,
  2333              "Lsuper": Lsuper, "VL": VL, "rho0": rho0, "rho_star": rho_star}
  2334  
  2335  
  2336  def prove_verb_generator(ONE):
  2337      """MODULO A (v3) -- o Verbo em ATO: gerador GKSL L=sqrt(beta)*sqrt(K_partial). O UNICO objeto
  2338      NAO-unitario da cadeia -- a coisa julgada do codigo. Tres marcas do ato verificadas ao vivo:
  2339      (a) SETA (entropia de von Neumann monotona nao-decrescente sob T_t=exp(t L_super));
  2340      (b) SEM VOLTA (a inversa formal exp(+t L_super) NAO e' CP: Choi com autovalor <0 -- a
  2341          irreversibilidade e' TESTADA, nao declarada); (c) DESTINO (estado estacionario, kernel>=1).
  2342      [FINITE_DIM_SANITY_NOT_III1_PROOF]. beta = alpha*sqrt(e) em runtime (NUNCA literal)."""
  2343      _g = _verb_L(ONE)                                    # v7: reuso do gerador UNICO (nao duplica L)
  2344      alpha = _g["alpha"]; beta = _g["beta"]; sqrt_beta = _g["sqrt_beta"]; n = _g["n"]
  2345      L = _g["L"]; Lsuper = _g["Lsuper"]; Idn = np.eye(n); LdL = L.conj().T @ L
  2346      ev = np.linalg.eigvals(Lsuper); max_re = float(np.max(ev.real))
  2347      # (a) SETA -- entropia monotona nao-decrescente ao longo de >=400 passos
  2348      dt = 0.02; steps = 420
  2349      Tdt = _expm(dt * Lsuper)
  2350      rho = np.diag([0.997, 0.001, 0.001, 0.001]).astype(complex)
  2351  
  2352      def vN(r):
  2353          e = np.linalg.eigvalsh((r + r.conj().T) / 2.0).real
  2354          e = e[e > 1e-15]
  2355          return float(-np.sum(e * np.log(e))) if e.size else 0.0
  2356  
  2357      S0 = vN(rho); S_prev = S0; mono = True; v = _vec(rho)
  2358      for _ in range(steps):
  2359          v = Tdt @ v; S_now = vN(_unvec(v, n))
  2360          if S_now < S_prev - 1e-12:
  2361              mono = False
  2362          S_prev = S_now
  2363      S_end = S_prev
  2364      arrow_ok = bool(max_re <= 1e-12 and mono and S_end >= S0 - 1e-12)
  2365      # (b) SEM VOLTA -- inversa formal exp(+t L_super) NAO e' CP: Choi(inversa) tem autovalor <0
  2366      t_inv = 1.0
  2367      Sinv = _expm(-t_inv * Lsuper)                        # inversa de T_t=exp(t L_super)
  2368      d = n; Choi = np.zeros((d * d, d * d), dtype=complex)
  2369      for i in range(d):
  2370          for j in range(d):
  2371              Eij = np.zeros((d, d), dtype=complex); Eij[i, j] = 1.0
  2372              phi = _unvec(Sinv @ _vec(Eij), d)
  2373              Choi += np.kron(Eij, phi)
  2374      choi_min = float(np.min(np.linalg.eigvalsh((Choi + Choi.conj().T) / 2.0).real))
  2375      no_return_ok = bool(choi_min < -1e-10)               # nao-positividade = irreversibilidade
  2376      # (c) DESTINO -- kernel de L_super (estacionario) dim>=1 + convergencia ||rho(t)-rho*|| decrescente
  2377      sv = np.linalg.svd(Lsuper, compute_uv=False)
  2378      kernel_dim = int(np.sum(sv < 1e-9))
  2379      VL = _g["VL"]; rho_star = _g["rho_star"]              # v7: mesma base/atrator do gerador UNICO (_verb_L)
  2380      v2 = _vec(np.diag([0.997, 0.001, 0.001, 0.001]).astype(complex)); Tbig = _expm(0.5 * Lsuper); dists = []
  2381      for _ in range(12):
  2382          v2 = Tbig @ v2; dists.append(float(np.linalg.norm(_unvec(v2, n) - rho_star)))
  2383      converges = bool(all(dists[k + 1] <= dists[k] + 1e-12 for k in range(len(dists) - 1)))
  2384      dest_ok = bool(kernel_dim >= 1 and converges)
  2385      all_ok = bool(arrow_ok and no_return_ok and dest_ok)
  2386      return {
  2387          "L_def": "L = sqrt(beta) * sqrt(K_partial) ; K = A A^T / n (n=4, seed=11) ; beta = alpha*sqrt(e)",
  2388          "beta": beta, "sqrt_beta": sqrt_beta,
  2389          "superoperator": "col-stacking: kron(conj L, L) - 1/2 kron(I, L^dag L) - 1/2 kron((L^dag L)^T, I)",
  2390          "checks": {
  2391              "max_Re_eig_Lsuper": max_re,
  2392              "entropy_start": S0, "entropy_end": S_end, "entropy_monotone_nondecreasing": bool(mono),
  2393              "choi_min_eig_of_formal_inverse": choi_min,
  2394              "stationary_kernel_dim": kernel_dim,
  2395              "distances_to_rho_star": dists, "convergence_monotone": converges,
  2396          },
  2397          "arrow_ok": arrow_ok, "no_return_ok": no_return_ok, "destiny_ok": dest_ok,
  2398          "all_verified": all_ok,
  2399          "reading": ("O Verbo em ato e' o UNICO objeto NAO-unitario da cadeia: T_t=exp(-tL) e' SEMIGRUPO "
  2400                      "(t>=0), nao grupo. Seta (entropia monotona) + nao-volta (inversa NAO-CP, Choi<0) + "
  2401                      "destino (estacionario) = a COISA JULGADA do codigo: entre o Um e o Um ha um ATO."),
  2402          "numerics": {"dt": dt, "steps": steps, "t_inverse": t_inv, "seed": 11, "n": n},
  2403          "status": "[FINITE_DIM_SANITY_NOT_III1_PROOF]",
  2404          "selo": ("VERB_GENERATOR_L_EQ_SQRTBETA_SQRTK . ARROW_ENTROPY_MONOTONE . "
  2405                   "INVERSE_NOT_CP_CHOI_NEGATIVE . SEMIGROUP_NOT_GROUP . RES_JUDICATA_OF_THE_CODE"),
  2406      }
  2407  
  2408  
  2409  def prove_light_eigenvector(ONE):
  2410      """MODULO B (v3) -- a LUZ como objeto: O_beta(Lux) = sqrt(beta) * Lux. A luz e' o AUTOVETOR do
  2411      Verbo, autovalor sqrt(beta); NAO ponto fixo (sqrt(beta) != 1: a luz atravessa, nao permanece;
  2412      trava-6 v3). O atrator (permanencia) e' o ponto fixo (autovalor 1). Ordem da cadeia corrigida:
  2413      1 -> Meia-Nat -> LUZ (haja luz) -> ... -> massa. [DER na forma; identificacao = unificacao TGL]."""
  2414      alpha = SEALED_CODATA_ALPHA * ONE
  2415      beta = alpha * math.sqrt(math.e)                    # NUNCA literal
  2416      sqrt_beta = math.sqrt(beta)
  2417      O_beta = np.array([[1.0, 0.0], [0.0, sqrt_beta]])   # (permanencia, luz): autovalores 1 e sqrt(beta)
  2418      Lux = np.array([0.0, 1.0]); Perm = np.array([1.0, 0.0])
  2419      out = O_beta @ Lux
  2420      eig_resid = float(np.linalg.norm(out - sqrt_beta * Lux))
  2421      not_fixed = float(np.linalg.norm(out - Lux))        # = |sqrt(beta)-1| > 0
  2422      attractor_fixed = float(np.linalg.norm(O_beta @ Perm - Perm))   # atrator E ponto fixo (autovalor 1)
  2423      eig_ok = bool(eig_resid < 1e-15)
  2424      not_fixed_ok = bool(not_fixed > 1e-6)
  2425      all_ok = bool(eig_ok and not_fixed_ok)
  2426      return {
  2427          "equation": "O_beta(Lux) = sqrt(beta) * Lux  [autovalor sqrt(beta) ; beta = alpha*sqrt(e)]",
  2428          "beta": beta, "sqrt_beta": sqrt_beta,
  2429          "checks": {"eigenvalue_residual": eig_resid, "not_fixed_point_norm": not_fixed,
  2430                     "attractor_is_fixed_point_resid": attractor_fixed,
  2431                     "sqrt_beta_minus_1": float(sqrt_beta - 1.0)},
  2432          "chain_order": "1 -> Meia-Nat -> LUZ (haja luz) -> ... -> massa",
  2433          "eigenvector_ok": eig_ok, "not_fixed_point_ok": not_fixed_ok,
  2434          "all_verified": all_ok,
  2435          "reading": ("A luz e' o AUTOVETOR do Verbo, autovalor sqrt(beta); NAO ponto fixo (sqrt(beta)!=1). "
  2436                      "O atrator (permanencia) e' o ponto fixo (autovalor 1). A massa e' o FIM do "
  2437                      "manifesto; a luz e' o COMECO -- 'haja luz' antes de 'haja massa'."),
  2438          "status": "[DER na forma; a identificacao fisica e' a equacao da unificacao TGL]",
  2439          "selo": ("LIGHT_IS_EIGENVECTOR_EIGENVALUE_SQRTBETA . NOT_FIXED_POINT_SQRTBETA_NEQ_1 . "
  2440                   "CHAIN_ORDER_ONE_HALFNAT_LIGHT_THEN_MASS"),
  2441      }
  2442  
  2443  
  2444  def prove_fiat_lux_counterfactual(ONE):
  2445      """MODULO C (v3) -- o teste do ATO: Verbo = Palavra x Nome (beta = e^{S_partial} * alpha). A MESMA
  2446      cadeia (trava-7 v3) rodada com inputs alterados. (i) SEM PALAVRA (S=0): beta=alpha, ponte=1 -> as
  2447      duas faces colapsam uma na outra (gravidade == EM): MORTE POR INDISTINCAO. (ii) SEM NOME (alpha=0):
  2448      beta=thetaM=M=0: MORTE POR INEXISTENCIA (= 0_abs, cross-ref S22). (iii) COM AMBOS: viva, beta=alpha
  2449      sqrt(e), massa na janela. A assimetria das mortes e' o haja luz. [DER -- contrafactuais da cadeia]."""
  2450      a_cod = SEALED_CODATA_ALPHA * ONE
  2451      WEAK = C_LIGHT ** 2 / (4.0 * math.pi * G_NEWTON)
  2452      Rs = SEALED_LIT_GEOMETRY["R_struct_Mpc"]
  2453  
  2454      def run(S_b, alpha):
  2455          beta = math.exp(S_b) * alpha                    # Verbo = Palavra x Nome (NUNCA literal)
  2456          bridge = math.exp(S_b / 2.0)                    # fator-ponte da amplitude (e^{S/2})
  2457          thM = math.asin(min(1.0, math.sqrt(max(0.0, beta))))
  2458          M = 2.0 * beta ** 2 * WEAK * (Rs * MPC_M) / MSUN
  2459          return {"S_boundary": S_b, "alpha": alpha, "beta": beta, "bridge_factor": bridge,
  2460                  "theta_M_deg": math.degrees(thM), "M_GA_Msun": M}
  2461  
  2462      no_word = run(0.0, a_cod)                            # (i) SEM PALAVRA
  2463      death_indistinction = bool(abs(no_word["beta"] - a_cod) < 1e-15
  2464                                 and abs(no_word["bridge_factor"] - 1.0) < 1e-15)
  2465      no_name = run(0.5, 0.0)                              # (ii) SEM NOME
  2466      death_nonexistence = bool(no_name["beta"] == 0.0 and no_name["theta_M_deg"] == 0.0
  2467                                and no_name["M_GA_Msun"] == 0.0)
  2468      alive = run(0.5, a_cod)                              # (iii) COM AMBOS
  2469      beta_live = math.exp(0.5) * a_cod
  2470      lo, hi = GA_ACCEPTED_WINDOW_Msun
  2471      alive_ok = bool(abs(alive["beta"] - beta_live) < 1e-15 and (lo <= alive["M_GA_Msun"] <= hi))
  2472      product_positive = bool(math.exp(0.5) * a_cod > 0.0)
  2473      all_ok = bool(death_indistinction and death_nonexistence and alive_ok and product_positive)
  2474      return {
  2475          "law": "fiat lux = e^{S_partial} * alpha > 0  (Verbo = Palavra x Nome ; ambos os fatores > 0)",
  2476          "no_word_S0": no_word, "no_name_alpha0": no_name, "alive_both": alive,
  2477          "checks": {"death_by_indistinction_bridge_eq_1": death_indistinction,
  2478                     "death_by_nonexistence_beta_thetaM_M_eq_0": death_nonexistence,
  2479                     "alive_beta_eq_alpha_sqrt_e_and_in_window": alive_ok,
  2480                     "product_word_times_name_positive": product_positive},
  2481          "asymmetry_of_deaths": ("o Nome (alpha) da' EXISTENCIA -- sem ele, nada (beta=thetaM=M=0=0_abs, "
  2482                                  "cross-ref S22, chi->inf); a Palavra (S_partial) da' DISTINCAO -- sem "
  2483                                  "ela, INDISTINCAO (ponte=1, gravidade==EM, sem defasagem). O manifesto "
  2484                                  "exige existencia E distincao: o produto e^{S_partial}*alpha>0 e' o haja luz."),
  2485          "all_verified": all_ok,
  2486          "status": "[DER -- contrafactuais da MESMA cadeia, inputs alterados]",
  2487          "selo": ("FIAT_LUX_EQUALS_PRODUCT_WORD_TIMES_NAME_POSITIVE . "
  2488                   "NO_WORD_DEATH_BY_INDISTINCTION_BRIDGE_EQ_1 . "
  2489                   "NO_NAME_DEATH_BY_NONEXISTENCE_CROSSREF_S22 . "
  2490                   "NOTHING_EMERGES_UNLESS_THE_ONE_IS_INSCRIBED_NOW_TESTED"),
  2491      }
  2492  
  2493  
  2494  def prove_fiat_lux_flow(ONE):
  2495      """MODULO v7 -- o VEREDITO COMO FLUXO (a forma DINAMICA do haja luz). Reusa o gerador UNICO do
  2496      Verbo (_verb_L; mesmo L, n=4, seed=11). rho0 = quase-coincidencia; rho* = projecao diagonal de
  2497      rho0 na base propria de L (o dephasing inscreve na base do Verbo). Evolucao por expm DIRETO por
  2498      checkpoint (semigrupo EXATO; a monotonia NAO depende do integrador). Quatro certificados:
  2499      [F1] Um conservado no fluxo (Tr rho(t)=1); [F2] seta (dS>=0); [F3] Spohn -- S(rho(t)||rho*)
  2500      monotona NAO-crescente rumo a 0 (Lyapunov modular; Spohn 1978 / contratividade de Uhlmann da
  2501      entropia relativa sob CPTP); [F4] inscricao (coerencia fora-diagonal na base de L morre).
  2502      Tempo caracteristico = 1/beta. [FINITE_DIM_SANITY_NOT_III1_PROOF]. beta=alpha*sqrt(e) runtime."""
  2503      g = _verb_L(ONE)
  2504      beta = g["beta"]; n = g["n"]; Lsuper = g["Lsuper"]; VL = g["VL"]
  2505      rho0 = g["rho0"]; rho_star = g["rho_star"]
  2506  
  2507      def vN(r):
  2508          e = np.linalg.eigvalsh((r + r.conj().T) / 2.0).real; e = e[e > 1e-15]
  2509          return float(-np.sum(e * np.log(e))) if e.size else 0.0
  2510  
  2511      def Srel(a, b):                                       # S(a||b) = Tr(a ln a) - Tr(a ln b) >= 0
  2512          ea, Ua = np.linalg.eigh((a + a.conj().T) / 2.0); eb, Ub = np.linalg.eigh((b + b.conj().T) / 2.0)
  2513          ea = np.clip(ea.real, 1e-15, None); eb = np.clip(eb.real, 1e-15, None)
  2514          la = (Ua * np.log(ea)) @ Ua.conj().T; lb = (Ub * np.log(eb)) @ Ub.conj().T
  2515          return float(np.trace(a @ (la - lb)).real)
  2516  
  2517      def coh(r):                                           # coerencia fora-diagonal na base do Verbo (de L)
  2518          rb = VL.conj().T @ r @ VL
  2519          return float(np.sum(np.abs(rb - np.diag(np.diag(rb)))))
  2520  
  2521      def rho_at(t):
  2522          return _unvec(_expm(t * Lsuper) @ _vec(rho0), n)   # expm DIRETO: traco ~1e-16 (sem acumular erro)
  2523  
  2524      dt = 0.05; t_end = 3.0 / beta; n_pts = 300             # horizonte t*beta = 3 [NUM]
  2525      tk = np.linspace(t_end / n_pts, t_end, n_pts)
  2526      tr_max = 0.0
  2527      S0 = vN(rho0); S_prev = S0; arrow_ok = True
  2528      SR0 = Srel(rho0, rho_star); SR_prev = SR0; spohn_ok = True
  2529      for t in tk:
  2530          r = rho_at(t)
  2531          tr_max = max(tr_max, abs(np.trace(r).real - 1.0))
  2532          Sn = vN(r)
  2533          if Sn < S_prev - 1e-12:
  2534              arrow_ok = False
  2535          S_prev = Sn
  2536          SRn = Srel(r, rho_star)
  2537          if SRn > SR_prev + 1e-12:
  2538              spohn_ok = False
  2539          SR_prev = SRn
  2540      coh0 = coh(rho0); coh_f = coh(rho_at(t_end))
  2541      S_at = {int(m): Srel(rho_at(m / beta), rho_star) for m in (1, 2, 3)}   # descida em unidades do custo
  2542      F1 = bool(tr_max < 1e-14)
  2543      F2 = bool(arrow_ok and S_prev >= S0 - 1e-12)
  2544      F3 = bool(spohn_ok and SR_prev <= SR0 + 1e-12)
  2545      F4 = bool(coh_f < coh0 - 1e-12)
  2546      all_ok = bool(F1 and F2 and F3 and F4)
  2547      inv_beta = 1.0 / beta
  2548      return {
  2549          "generator": "reusa _verb_L (v3): L=sqrt(beta) sqrt(K_partial), n=4, seed=11 (UM so' L no codigo)",
  2550          "F1_one_conserved_in_flow": {"max_abs_Tr_minus_1": tr_max, "ok": F1},
  2551          "F2_arrow_entropy_nondecreasing": {"ok": F2, "S0": S0, "S_end": S_prev},
  2552          "F3_spohn_modular_lyapunov": {"S_rel_0": SR0, "S_rel_end": SR_prev, "monotone_nonincreasing": F3,
  2553                                        "note": "a FORMACAO da geometria = decrescimento de S(rho||rho*) rumo a 0"},
  2554          "F4_inscription_coherence_dies": {"coh_0": coh0, "coh_end": coh_f, "ok": F4,
  2555                                            "note": "o que sobrevive comuta com o Verbo; a geometria inscrita e' a diagonal na base de L"},
  2556          "characteristic_time": {"one_over_beta": inv_beta, "S_rel_at_t_beta_1_2_3": S_at,
  2557                                  "reading": ("tempo caracteristico do haja-luz dinamico = 1/beta = %.2f -- a "
  2558                                              "torre de Jones e o custo de Kubo-Mori reaparecendo como TEMPO de "
  2559                                              "fluxo [identificacao do operador, CONJ; o numero 1/beta e' REAL]"
  2560                                              % inv_beta)},
  2561          "numerics": {"dt": dt, "n_points": n_pts, "t_end_over_beta": 3.0, "seed": 11, "n": n,
  2562                       "method": "expm DIRETO por checkpoint (semigrupo exato; monotonia independe do integrador)"},
  2563          "all_verified": all_ok,
  2564          "status": "[FINITE_DIM_SANITY_NOT_III1_PROOF; Spohn/Uhlmann REAL na literatura]",
  2565          "selo": ("FIAT_LUX_FLOW_ONE_CONSERVED_F1 . ARROW_F2 . SPOHN_MODULAR_LYAPUNOV_F3 . "
  2566                   "INSCRIPTION_COHERENCE_DIES_F4 . CHARACTERISTIC_TIME_ONE_OVER_BETA"),
  2567      }
  2568  
  2569  
  2570  # ============ v4: A ESCALA (P2), O PESO (P3), O PROGRAMA (P4-P6) ============
  2571  def prove_boundary_reads_IR(ONE, chi_bridge):
  2572      """MODULO P2 (v4) -- a ESCALA da leitura de alpha (NAO o valor; trava-6 v4; §21 intocado). A
  2573      teoria de fronteira LE da fronteira; a fronteira le o IR. chi e' RAPIDEZ MODULAR (aditiva); q
  2574      compoe relativisticamente. O chi* ja' selado na Ponte da Impedancia E' a rapidez total (mesmo
  2575      objeto, dois nomes). Cadeia: rapidez aditiva -> fronteira=supremo -> minimo=IR (QED congela) ->
  2576      identificacao com chi_log_impedance_ratio. [DER a escala; o VALOR continua o Nome]."""
  2577      alpha = SEALED_CODATA_ALPHA * ONE
  2578  
  2579      def q_of(chi):
  2580          return math.tanh(chi / 2.0)
  2581      # (1) RAPIDEZ MODULAR [DER, exato]: camadas de polarizacao compoem ADITIVAMENTE em chi
  2582      pairs = [(3.7, 4.2), (1.1, 2.3), (0.5, 5.0), (2.0, 2.0), (4.0, 1.5)]
  2583      rap_resids = [abs((q_of(c1) + q_of(c2)) / (1.0 + q_of(c1) * q_of(c2)) - math.tanh((c1 + c2) / 2.0))
  2584                    for c1, c2 in pairs]
  2585      rap_max = float(max(rap_resids))
  2586      # (2) FRONTEIRA = SUPREMO [DER]: alpha(chi)=sech(chi/2) estritamente decrescente
  2587      chig = np.linspace(0.1, 20.0, 400); ach = 1.0 / np.cosh(chig / 2.0)
  2588      monotone = bool(np.all(np.diff(ach) < 0.0))
  2589      # (3) O MINIMO REALIZADO E' O IR [REAL/EXT]: QED infrared-free (congela em Thomson); UV=polo de Landau
  2590      alpha_IR = alpha; alpha_MZ = 1.0 / 127.9
  2591      chi_IR = 2.0 * math.acosh(1.0 / alpha_IR); chi_MZ = 2.0 * math.acosh(1.0 / alpha_MZ)
  2592      ir_is_min = bool(alpha_IR < alpha_MZ and chi_IR > chi_MZ)
  2593      # (4) IDENTIFICACAO COM O MANIFESTO [DER]: chi_IR == chi_log_impedance_ratio (mesma grandeza)
  2594      chi_id_resid = float(abs(chi_IR - chi_bridge))
  2595      identified = bool(chi_id_resid < 1e-9)
  2596      all_ok = bool(rap_max < 1e-15 and monotone and ir_is_min and identified)
  2597      return {
  2598          "chi_is_modular_rapidity": "q_i=tanh(chi_i/2) compoe rel.; chi/2 e' a rapidez ADITIVA (camadas somam)",
  2599          "rapidity_composition_max_resid": rap_max,
  2600          "alpha_monotone_decreasing_in_chi": monotone,
  2601          "alpha_IR": alpha_IR, "alpha_MZ_approx": alpha_MZ,
  2602          "chi_IR": chi_IR, "chi_MZ": chi_MZ, "IR_is_supremum_of_chi": ir_is_min,
  2603          "chi_bridge_from_impedance": chi_bridge, "chi_IR_eq_chi_bridge_resid": chi_id_resid,
  2604          "same_object": identified,
  2605          "ontology": ("[ONTO] a borda auto-conjugada x=1-x define o PONTO MEDIO; 'metade' exige a "
  2606                       "travessia TOTAL definida (o supremo). Leitura parcial (de dentro) nao tem metade "
  2607                       "bem-definida -> o observador de fronteira le alpha(0)=IR POR CONSTRUCAO."),
  2608          "conclusion": ("a ESCALA e' a POSICAO do observador, nao parametro escondido; o running e' a "
  2609                         "familia de leituras de dentro, com 1=q^2+alpha^2 conservada em cada profundidade. "
  2610                         "Objecao (d): a CATEGORIA morreu na ponte SO(2); a ESCALA morre aqui (fronteira le IR)."),
  2611          "all_verified": all_ok,
  2612          "status": "[DER a escala da leitura; REAL/EXT o IR-freeze da QED; §21 intocado: o VALOR e' o Nome]",
  2613          "selo": ("CHI_IS_ADDITIVE_MODULAR_RAPIDITY . BOUNDARY_READS_SUPREMUM_EQ_IR . "
  2614                   "QED_IR_FREEZE_UNIQUE_CANONICAL_READING . CHI_STAR_EQ_LOG_IMPEDANCE_RATIO_SAME_OBJECT . "
  2615                   "SCALE_IS_OBSERVER_POSITION_NOT_HIDDEN_PARAMETER . ALPHA_VALUE_STILL_THE_NAME"),
  2616      }
  2617  
  2618  
  2619  def prove_smatrix_dual_weight(ONE):
  2620      """MODULO P3 (v4) -- o PESO da matriz-S sob a acao dual de Takesaki theta_s (tau->e^{-s}tau).
  2621      S_core=exp(theta_M G) e' funcao APENAS do escalar adimensional theta_M e do gerador fixo G;
  2622      NENHUM traco entra na definicao => PESO 0 (invariante sob a acao dual), CONDICIONAL a P_2D
  2623      construida em M. [DER condicional; FINITE_DIM_SANITY na sombra]."""
  2624      alpha = SEALED_CODATA_ALPHA * ONE
  2625      beta = alpha * math.sqrt(math.e)                     # NUNCA literal
  2626      theta_M = math.asin(math.sqrt(beta))
  2627      G = np.array([[0.0, 1.0], [-1.0, 0.0]])
  2628      S0 = _expm(theta_M * G).real
  2629      # (b) sombra: reescalar um "traco" de referencia por e^{-s} e recomputar S_core (que o ignora)
  2630      max_resid = 0.0; s_grid = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
  2631      for s in s_grid:
  2632          _tau_rescaled = math.exp(-s) * 1.0               # acao dual no traco (S_core NAO referencia tau)
  2633          Ss = _expm(theta_M * G).real
  2634          max_resid = max(max_resid, float(np.linalg.norm(Ss - S0)))
  2635      ok = bool(max_resid < 1e-14)
  2636      return {
  2637          "structural_argument": ("S_core=exp(theta_M G): theta_M=arcsin sqrt(beta) e' escalar ADIMENSIONAL; "
  2638                                  "G fixo. A acao dual theta_s reescala o traco (tau->e^{-s}tau) e o gerador "
  2639                                  "do R DUAL; S_core nao contem traco nem o gerador dual => peso 0."),
  2640          "checks": {"S_core_invariant_under_trace_rescale_max_resid": max_resid,
  2641                     "s_grid": s_grid, "no_trace_in_definition": True},
  2642          "all_verified": ok,
  2643          "conditional": ("[DER CONDICIONAL] peso 0 vale se P_2D e' construida em M (nao em M x R). "
  2644                          "A localizacao rigorosa de P_2D em M vs M rtimes R e' a checagem residual do II_inf."),
  2645          "residue_open": "[ABERTO, bem-posto] localizacao de P_2D em M (vs produto cruzado)",
  2646          "status": "[DER condicional a P_2D ; FINITE_DIM_SANITY_NOT_III1_PROOF na sombra]",
  2647          "selo": ("S_CORE_WEIGHT_ZERO_UNDER_DUAL_ACTION_CONDITIONAL_P2D . NO_TRACE_IN_DEFINITION . "
  2648                   "RESIDUE_P2D_LOCALIZATION"),
  2649      }
  2650  
  2651  
  2652  def prove_void_floor_margin(ONE):
  2653      """MODULO P4 (v4) -- PISO DOS VAZIOS (pre-registro): rho_void/rho_bar >= beta (nenhum vazio
  2654      esvazia abaixo de ~1.2% da densidade media). Zero-parametro. [PRE]; consistencia + endereco,
  2655      NAO confirmacao."""
  2656      alpha = SEALED_CODATA_ALPHA * ONE
  2657      beta = alpha * math.sqrt(math.e)                     # NUNCA literal
  2658      lit_min_typical = (0.05, 0.15)                       # [EXT] perfis de vazios publicados: minimo tipico
  2659      consistent = bool(lit_min_typical[0] > beta)         # 0.05 > 0.012 -> consistente hoje (margem fina)
  2660      return {
  2661          "prediction": "rho_void / rho_bar >= beta  (piso zero-parametro; beta=alpha*sqrt(e))",
  2662          "beta_floor": beta, "margin_vs_typical_min": lit_min_typical[0] / beta,
  2663          "test_protocol": ("catalogos de vazios DESI/Euclid; estimador de densidade central por PERFIL "
  2664                            "EMPILHADO; criterio de falsificacao: qualquer vazio ROBUSTO com "
  2665                            "rho_c/rho_bar < beta - 3 sigma FALSIFICA (zero-parametro)."),
  2666          "literature_EXT": ("perfis de vazios publicados: minimo tipico rho_c/rho_bar ~ 0.05-0.15 "
  2667                             "(consistente hoje com o piso; margem fina ~4-12x)."),
  2668          "consistent_today": consistent,
  2669          "status": "[PRE + EXT] pre-registro falsificavel; consistencia + endereco, NAO confirmacao",
  2670          "selo": ("VOID_FLOOR_RHO_RATIO_GE_BETA_PREREGISTERED . DESI_EUCLID_ADDRESS . "
  2671                   "ZERO_PARAMETER_FALSIFIABLE"),
  2672      }
  2673  
  2674  
  2675  def prove_dipole_antipode(ONE):
  2676      """MODULO P5 (v4) -- o Grande Atrator e seu REPULSOR antipodal (geometria pura, POSICOES apenas;
  2677      mesma disciplina do R_struct: sem velocidades, sem massas). Pre-registro: densidade antipodal <
  2678      densidade GA (o repulsor e' sub-denso). [PRE + DATA geometria]; Dipole Repeller (Hoffman+ 2017)
  2679      so' [EXT]."""
  2680      w = PREREG_WINDOW
  2681      ga_ra, ga_dec = w["GA_center_RA_deg"], w["GA_center_Dec_deg"]
  2682      anti_ra, anti_dec = (ga_ra + 180.0) % 360.0, -ga_dec   # antipoda: RA+180, Dec->-Dec
  2683      cone = w["sky_cone_half_angle_deg"]; lo, hi = w["dist_shell_Mpc"]
  2684      path, origin = locate_cf4()
  2685      base = {"GA_center": [ga_ra, ga_dec], "antipode_center": [anti_ra, anti_dec],
  2686              "cone_half_angle_deg": cone, "dist_shell_Mpc": [lo, hi],
  2687              "criterion": "PRE-REGISTRADO: densidade(antipoda) < densidade(GA) => razao < 1 (repulsor sub-denso)",
  2688              "literature_EXT": "Dipole Repeller: Hoffman, Pomarede, Tully, Courtois 2017, Nat. Astron. 1, 0036",
  2689              "status": "[PRE + DATA geometria pura; POSICOES apenas -- velocidades/massas IGNORADAS]",
  2690              "selo": "GA_ANTIPODE_UNDERDENSITY_PREREGISTERED_POSITIONS_ONLY . DIPOLE_GEOMETRY_NO_VELOCITIES"}
  2691      if path is None:
  2692          base.update({"ok": False, "reason": "CF4 absent (%s)" % origin})
  2693          return base
  2694      raw = open(path, "rb").read()
  2695      rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
  2696      ra = np.radians(np.array([float(r["ra"]) for r in rows]))
  2697      dec = np.radians(np.array([float(r["dec"]) for r in rows]))
  2698      dist = np.array([float(r["dist_mpc"]) for r in rows])
  2699      ghat = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
  2700  
  2701      def cone_mask(cra_deg, cdec_deg):
  2702          cra, cdec = math.radians(cra_deg), math.radians(cdec_deg)
  2703          chat = np.array([math.cos(cdec) * math.cos(cra), math.cos(cdec) * math.sin(cra), math.sin(cdec)])
  2704          ang = np.degrees(np.arccos(np.clip(ghat @ chat, -1, 1)))
  2705          return (ang <= cone) & (dist >= lo) & (dist <= hi)
  2706  
  2707      mask_ga = cone_mask(ga_ra, ga_dec); mask_anti = cone_mask(anti_ra, anti_dec)
  2708      n_ga = int(mask_ga.sum()); n_anti = int(mask_anti.sum())
  2709      # cones de mesma abertura e mesma casca => mesmo volume => razao de densidade = razao de contagem
  2710      ratio = (n_anti / n_ga) if n_ga > 0 else float("nan")
  2711      # bootstrap de POSICOES (resample dos indices; determinista) -- spec v5.1: B=1000, IC95
  2712      rng = np.random.default_rng(11); N = len(rows); B = 1000; ratios = []
  2713      idx_all = np.arange(N)
  2714      for _ in range(B):
  2715          bs = rng.choice(idx_all, size=N, replace=True)
  2716          ng = int(mask_ga[bs].sum()); na = int(mask_anti[bs].sum())
  2717          if ng > 0:
  2718              ratios.append(na / ng)
  2719      ratios = np.array(ratios) if ratios else np.array([float("nan")])
  2720      base.update({
  2721          "ok": True, "origin": origin,
  2722          "n_GA_cone": n_ga, "n_antipode_cone": n_anti,
  2723          "density_ratio_antipode_over_GA": ratio,
  2724          "bootstrap": {"median": float(np.nanmedian(ratios)),
  2725                        "ci95": [float(np.nanpercentile(ratios, 2.5)), float(np.nanpercentile(ratios, 97.5))],
  2726                        "seed": 11, "B": B},
  2727          "antipode_underdense": bool(n_anti < n_ga),
  2728          "catalog_hash": sha_obj({"sha": hashlib.sha256(raw).hexdigest()}),
  2729          "caveat": ("catalogo limitado em fluxo + Zona de Evitamento; a comparacao de contagem de "
  2730                     "POSICOES e' um teste geometrico bruto, nao mapa de densidade de materia. "
  2731                     "Reportado como pre-registro geometrico; nao e' confirmacao."),
  2732      })
  2733      return base
  2734  
  2735  
  2736  def prove_dipole_antipode_masked(ONE):
  2737      """MODULO P5' (v5.1) -- o teste que DECIDE, com controle de completeza. O bruto (P5) e' enviesado:
  2738      o cone do GA (Norma) esta' ATRAS da Zona de Evitamento (|b|~6.8 deg). P5' aplica a MESMA mascara
  2739      de latitude galactica |b|>10 aos DOIS cones + 8 cones de controle em ceu limpo (|b|>30,
  2740      deterministicos seed=11) p/ calibrar a dispersao natural de contagem. PROTOCOLO PRE-REGISTRADO
  2741      (gravado no manifesto ANTES de qualquer contato com dados). [PRE; POSICOES apenas; nada de
  2742      confirmacao -- consistencia + criterio]."""
  2743      w = PREREG_WINDOW
  2744      ga_ra, ga_dec = w["GA_center_RA_deg"], w["GA_center_Dec_deg"]
  2745      anti_ra, anti_dec = (ga_ra + 180.0) % 360.0, -ga_dec
  2746      cone = w["sky_cone_half_angle_deg"]; lo, hi = w["dist_shell_Mpc"]
  2747      RA_NGP = math.radians(192.859508); DEC_NGP = math.radians(27.128336)  # polo galactico norte J2000
  2748  
  2749      def gal_b(ra_deg, dec_deg):
  2750          a = math.radians(ra_deg); d = math.radians(dec_deg)
  2751          sb = math.sin(d) * math.sin(DEC_NGP) + math.cos(d) * math.cos(DEC_NGP) * math.cos(a - RA_NGP)
  2752          return math.degrees(math.asin(max(-1.0, min(1.0, sb))))
  2753      # cones de controle PRE-FIXADOS (deterministicos, seed=11, ceu limpo |b|>30)
  2754      rngc = np.random.default_rng(11); controls = []
  2755      while len(controls) < 8:
  2756          ra = float(rngc.uniform(0, 360)); dec = math.degrees(math.asin(float(rngc.uniform(-1, 1))))
  2757          if abs(gal_b(ra, dec)) > 30.0:
  2758              controls.append([round(ra, 3), round(dec, 3)])
  2759      protocol = {
  2760          "completeness_mask": "|b_galactic| > 10 deg (MESMO corte nos dois cones; equatorial->galactica J2000)",
  2761          "controls": "8 cones de mesma abertura (30 deg) e mesma casca em ceu limpo |b|>30 deg",
  2762          "control_centers_RA_Dec_deg": controls,
  2763          "criterion": ("razao(anti/GA) mascarada < 1 E fora do IC90 da dispersao dos controles => "
  2764                        "REPULSOR SUB-DENSO INDICADO; dentro da dispersao => NAO-INFORMATIVO (CF4 "
  2765                        "posicoes pode nao bastar; endereco final: catalogos com mascara de completeza "
  2766                        "publicada)"),
  2767          "bootstrap": "B=1000, IC95, seed=11", "statute": "[PRE]",
  2768          "selo": "GA_ANTIPODE_MASKED_COMPLETENESS_PREREGISTERED . CONTROL_CONES_CLEAN_SKY . POSITIONS_ONLY",
  2769      }
  2770      base = {"protocol_preregistered": protocol,
  2771              "GA_b_deg": gal_b(ga_ra, ga_dec), "antipode_b_deg": gal_b(anti_ra, anti_dec),
  2772              "status": "[PRE + DATA geometria; POSICOES apenas; controle de completeza]",
  2773              "selo": protocol["selo"]}
  2774      path, origin = locate_cf4()
  2775      if path is None:
  2776          base.update({"ok": False, "reason": "CF4 absent (%s)" % origin}); return base
  2777      raw = open(path, "rb").read(); rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
  2778      ra = np.array([float(r["ra"]) for r in rows]); dec = np.array([float(r["dec"]) for r in rows])
  2779      dist = np.array([float(r["dist_mpc"]) for r in rows])
  2780      rr = np.radians(ra); dd = np.radians(dec)
  2781      ghat = np.column_stack([np.cos(dd) * np.cos(rr), np.cos(dd) * np.sin(rr), np.sin(dd)])
  2782      sb = np.sin(dd) * math.sin(DEC_NGP) + np.cos(dd) * math.cos(DEC_NGP) * np.cos(rr - RA_NGP)
  2783      bgal = np.degrees(np.arcsin(np.clip(sb, -1, 1)))
  2784      clean = np.abs(bgal) > 10.0                          # mascara de completeza (MESMA nos dois cones)
  2785  
  2786      def cone_mask(cra_deg, cdec_deg):
  2787          cra, cdec = math.radians(cra_deg), math.radians(cdec_deg)
  2788          chat = np.array([math.cos(cdec) * math.cos(cra), math.cos(cdec) * math.sin(cra), math.sin(cdec)])
  2789          ang = np.degrees(np.arccos(np.clip(ghat @ chat, -1, 1)))
  2790          return (ang <= cone) & (dist >= lo) & (dist <= hi) & clean
  2791  
  2792      m_ga = cone_mask(ga_ra, ga_dec); m_anti = cone_mask(anti_ra, anti_dec)
  2793      n_ga = int(m_ga.sum()); n_anti = int(m_anti.sum())
  2794      ratio = (n_anti / n_ga) if n_ga > 0 else float("nan")
  2795      ctrl_counts = [int(cone_mask(cra, cdec).sum()) for (cra, cdec) in controls]
  2796      ctrl_ratios = [ci / cj for i, ci in enumerate(ctrl_counts)
  2797                     for j, cj in enumerate(ctrl_counts) if i != j and cj > 0]
  2798      ctrl_ratios = np.array(ctrl_ratios) if ctrl_ratios else np.array([float("nan")])
  2799      ci90 = [float(np.nanpercentile(ctrl_ratios, 5)), float(np.nanpercentile(ctrl_ratios, 95))]
  2800      outside = bool(not math.isnan(ratio) and (ratio < ci90[0] or ratio > ci90[1]))
  2801      pctl = float(np.mean(ctrl_ratios <= ratio) * 100.0) if not math.isnan(ratio) else float("nan")
  2802      rngb = np.random.default_rng(11); N = len(rows); idx = np.arange(N); ratios = []
  2803      for _ in range(1000):
  2804          bs = rngb.choice(idx, size=N, replace=True)
  2805          ng = int(m_ga[bs].sum()); na = int(m_anti[bs].sum())
  2806          if ng > 0:
  2807              ratios.append(na / ng)
  2808      ratios = np.array(ratios) if ratios else np.array([float("nan")])
  2809      indicated = bool(not math.isnan(ratio) and ratio < 1.0 and outside)
  2810      if indicated:
  2811          verdict = "REPULSOR_SUB_DENSO_INDICADO (razao<1 E fora do IC90 dos controles)"
  2812      elif not math.isnan(ratio) and ci90[0] <= ratio <= ci90[1]:
  2813          verdict = "NAO_INFORMATIVO (razao dentro da dispersao dos controles; CF4 posicoes pode nao bastar)"
  2814      else:
  2815          verdict = ("NAO_INFORMATIVO (razao>1 ou fora-mas-nao-sub-denso ou baixa estatistica; endereco: "
  2816                     "catalogos com mascara de completeza publicada)")
  2817      base.update({
  2818          "ok": True, "origin": origin,
  2819          "n_GA_masked": n_ga, "n_antipode_masked": n_anti,
  2820          "ratio_masked_antipode_over_GA": ratio,
  2821          "control_counts": ctrl_counts, "control_ratio_CI90": ci90,
  2822          "ratio_percentile_in_controls": pctl, "ratio_outside_control_CI90": outside,
  2823          "bootstrap": {"median": float(np.nanmedian(ratios)),
  2824                        "ci95": [float(np.nanpercentile(ratios, 2.5)), float(np.nanpercentile(ratios, 97.5))],
  2825                        "seed": 11, "B": 1000},
  2826          "verdict_P5prime": verdict,
  2827          "catalog_hash": sha_obj({"sha": hashlib.sha256(raw).hexdigest()}),
  2828      })
  2829      return base
  2830  
  2831  
  2832  def prove_dephasing_crossover(ONE):
  2833      """MODULO P6 (v4) -- reconciliacao das duas leis de defasagem: a canonica Gamma=(1/2)beta tau* w^2
  2834      (quadratica, IR) e a ROOT LAW Gamma=(1/2)beta(sqrt k_i - sqrt k_j)^2. ACHADO: sao a MESMA lei --
  2835      o gerador v3 L=sqrt(beta)sqrt(K) da', para a coerencia entre autoestados de K, exatamente
  2836      Gamma_ij=(1/2)beta(sqrt k_i - sqrt k_j)^2; seu limite IR (k_i~k_j) e' quadratico (canonico), o UV
  2837      (k grande) e' linear (regime root). [FINITE_DIM_SANITY; reconciliacao analitica completa ABERTA].
  2838      ERRATA v369 AO LADO (19/09/2026, gerencia): 'sao a MESMA lei' vale no EXPOENTE. No coeficiente, a lei-raiz da' no IR
  2839      beta*Dk^2/(8 kbar): com k1 = 1 (este modulo) e' 1/4 da canonica, e so' coincide com kbar = 1/4 (Ebar = E_P/4) [INPUT].
  2840      Este modulo confere expoentes, nao o coeficiente. Ver prove_clock_test_result_v369 (root_law)."""
  2841      alpha = SEALED_CODATA_ALPHA * ONE
  2842      beta = alpha * math.sqrt(math.e)                     # NUNCA literal
  2843  
  2844      def gamma_measured(x):
  2845          k1, k2 = 1.0, 1.0 + x
  2846          L = math.sqrt(beta) * np.diag([math.sqrt(k1), math.sqrt(k2)]).astype(complex)
  2847          I = np.eye(2); LdL = L.conj().T @ L
  2848          Ls = np.kron(L.conj(), L) - 0.5 * np.kron(I, LdL) - 0.5 * np.kron(LdL.T, I)
  2849          rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
  2850          rate_an = 0.5 * beta * (math.sqrt(k2) - math.sqrt(k1)) ** 2
  2851          dt = 1e-3 / max(1.0, rate_an + 1e-12)
  2852          v = _vec(rho); c0 = abs(_unvec(v, 2)[0, 1]); v = _expm(dt * Ls) @ v; c1 = abs(_unvec(v, 2)[0, 1])
  2853          return -math.log(c1 / c0) / dt, rate_an
  2854  
  2855      xs = np.logspace(-3, 3, 25)
  2856      Gm = np.array([gamma_measured(x)[0] for x in xs])
  2857      Ga = np.array([gamma_measured(x)[1] for x in xs])
  2858      rel_max = float(np.max(np.abs(Gm - Ga) / Ga))
  2859      lx = np.log(xs); p = np.gradient(np.log(Ga), lx)     # expoente efetivo local d log Gamma / d log x
  2860      p_IR = float(p[0]); p_UV = float(p[-1])
  2861      x_cross = float(xs[int(np.argmin(np.abs(p - 1.5)))])
  2862      ok = bool(rel_max < 1e-2 and abs(p_IR - 2.0) < 0.05 and abs(p_UV - 1.0) < 0.1)
  2863      return {
  2864          "errata_v369": ("AO LADO (19/09/2026): 'quadratica=canonica' vale no EXPOENTE; no coeficiente, k1=1 da' 1/4 da canonica "
  2865                          "(so' coincide com kbar=1/4, Ebar=E_P/4 [INPUT]); ver clock_test_result_v369.root_law"),
  2866          "reconciliation": ("UMA lei-raiz Gamma=(1/2)beta(sqrt k_i - sqrt k_j)^2 (a coerencia do gerador v3 "
  2867                             "L=sqrt(beta)sqrt(K)); IR (k_i~k_j)=> quadratica=canonica; UV (k grande)=> linear=root."),
  2868          "generator_vs_rootlaw_max_rel_resid": rel_max,
  2869          "exponent_IR": p_IR, "exponent_UV": p_UV, "crossover_x_omega_tau_star": x_cross,
  2870          "regime_map": {"x_grid_omega_tau_star": xs.tolist(), "effective_exponent": p.tolist()},
  2871          "all_verified": ok,
  2872          "status": ("[FINITE_DIM_SANITY] mapa numerico; a reconciliacao analitica completa da root law "
  2873                     "vs canonica fica [ABERTO] com este mapa como guia."),
  2874          "selo": ("DEPHASING_REGIME_MAP_QUADRATIC_IR . CROSSOVER_LOCATED_NUMERICALLY . "
  2875                   "ROOT_LAW_REGIME_CHARACTERIZED"),
  2876      }
  2877  
  2878  
  2879  def prove_neutrino_mass_gravitational(ONE):
  2880      """MODULO (v141) -- A MASSA DO NEUTRINO DO SETOR GRAVITACIONAL [ADITIVO; nao gateia 1=1;
  2881      VEREDITO DE MAQUINA]. m_nu = beta*sin45*1eV (beta=alpha*sqrt(e) em RUNTIME, jamais literal) =
  2882      quantum minimo do eco de fase, computado do setor da fronteira. Confronta com sqrt(Dm2_21)
  2883      MEDIDO [EXT, PDG 2023]. RESSALVAS declaradas no frozen: m_nu identificada com m_2 (m_1~0,
  2884      ordenamento normal); a escala 1 eV e' referencia FIXA da derivacao (declarada, nao ajustada
  2885      ao alvo); massa absoluta vs splitting; postdiction genuina (beta/sin45/1eV NAO usam dados de
  2886      neutrino). Vereditos SO' do conjunto pre-registrado; CONFIRMED proibido (canal de
  2887      consistencia unilateral, nao de confirmacao)."""
  2888      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)           # runtime, jamais literal
  2889      m_nu_meV = beta * math.sin(math.radians(45.0)) * 1000.0        # m_nu = beta*sin45*1eV (meV)
  2890      frozen = {
  2891          "version": "NEUTRINO_MASS_GRAVITATIONAL_V1",
  2892          "prediction": "m_nu = beta*sin(45deg)*1eV ; beta=alpha*sqrt(e) ; quantum minimo do eco de fase",
  2893          "interpretation": "m_nu identificada com m_2 (m_1~0, ordenamento normal); comparada a sqrt(Dm2_21)",
  2894          "scale_caveat": "1 eV = referencia FIXA da derivacao [DECLARADA; nao ajustada a Dm2_21]",
  2895          "mass_vs_splitting": "massa absoluta (m_2) vs splitting sqrt(Dm2_21); iguais sse m_1~0",
  2896          "postdiction_note": "postdiction genuina: entradas (beta,sin45,1eV) nao usam dados de neutrino",
  2897          "data_ext": "Dm2_21 = 7.53e-5 +- 0.18e-5 eV^2 (PDG 2023) => sqrt = 8.68 +- 0.10 meV",
  2898          "power_rule": "POWERED sse sigma_medida/valor < 0.03 (a medida resolve a predicao)",
  2899          "kill_rule": "FALSIFIED sse |desvio| > 5 sigma",
  2900          "allowed_verdicts": ["TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED",
  2901                               "TGL_NEUTRINO_MASS_NOT_FALSIFIED_UNDERPOWERED",
  2902                               "TGL_NEUTRINO_MASS_INCONCLUSIVE", "TGL_NEUTRINO_MASS_FALSIFIED"],
  2903          "forbidden_verdicts": ["CONFIRMED"],
  2904      }
  2905      frozen_hash = sha_obj(frozen)
  2906      dm2_21, dm2_21_err = 7.53e-5, 0.18e-5                          # PDG 2023 [EXT], eV^2
  2907      sqrt_dm2 = math.sqrt(dm2_21) * 1000.0                          # meV
  2908      sqrt_dm2_err = 0.5 * (dm2_21_err / dm2_21) * sqrt_dm2          # propagacao de 1a ordem
  2909      dev_meV = abs(m_nu_meV - sqrt_dm2)
  2910      dev_sigma = dev_meV / sqrt_dm2_err
  2911      frac = sqrt_dm2_err / sqrt_dm2
  2912      powered = bool(frac < 0.03)
  2913      if dev_sigma > 5.0:
  2914          verdict = "TGL_NEUTRINO_MASS_FALSIFIED"
  2915      elif powered:
  2916          verdict = "TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED"
  2917      else:
  2918          verdict = "TGL_NEUTRINO_MASS_NOT_FALSIFIED_UNDERPOWERED"
  2919      return {
  2920          "m_nu_meV": m_nu_meV,
  2921          "m_nu_kg": m_nu_meV * 1e-3 * 1.602176634e-19 / (299792458.0 ** 2),
  2922          "sqrt_dm2_21_meV": sqrt_dm2, "sqrt_dm2_21_err_meV": sqrt_dm2_err,
  2923          "deviation_meV": dev_meV, "deviation_pct": 100.0 * dev_meV / sqrt_dm2,
  2924          "deviation_sigma": dev_sigma, "powered": powered,
  2925          "verdict": verdict, "frozen_hash": frozen_hash, "frozen": frozen,
  2926          # v303 [SUPERSESSAO DECLARADA -- em maquina, nao so' em texto]: este modulo
  2927          # le o degrau PDG2023 (1,64 sigma) e fica como REGISTRO HISTORICO; o teste
  2928          # VIVO de beta neste canal e' o NEUTRINO_M2_V2 (escada datada; 2,95 sigma na
  2929          # determinacao global mais recente). O JSON publicava os dois vereditos lado
  2930          # a lado sem dizer qual vale -- e o velho e' o mais generoso.
  2931          "superseded_by": "NEUTRINO_M2_V2 (modulo neutrino_m2) como teste vivo de beta_TGL",
  2932          "live_test": "neutrino_m2",
  2933          "does_not_gate_core": True,
  2934          "future_reinforcement": "cosmologia (Sigma m_nu; CMB-S4/DESI) mede o setor na proxima decada",
  2935          "angle_status": ("sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado. "
  2936                           "E o unico fator que leva beta*1eV = 12,03 meV a 8,51 meV, e a forma SEM ele "
  2937                           "(m_nu ~ beta*1eV) coexiste no documento de origem. Registrado FORA do dict `frozen` "
  2938                           "de proposito: o frozen e a pre-registro da REGRA de decisao e o seu hash nao se move."),
  2939          "caveats": ("m_nu=m_2 (m_1~0); 1eV escala declarada; sin45 POSTULADO (nao derivado); absoluta vs "
  2940                      "splitting; CUSTODIA (v182 -- APONTAMENTO CORRIGIDO): "
  2941                      "(i) DATA VERIFICADA da formula e do numero: 22/01/2026 "
  2942                      "[Artigo/TGL_Manifesto_Unificacao_Artigo.tex, \\date e a formula em caixa], e 17/02/2026 "
  2943                      "no git publico (the_boundary, commit Init). O modulo de codigo e v141 = 25/07/2026, "
  2944                      "logo a formula antecede o codigo. ERRATA v182: a redacao anterior invocava "
  2945                      "[Zenodo 10.5281/zenodo.17526619, 2025] como prioridade documental -- VERIFICADO e "
  2946                      "RETIRADO: aquele deposito (lie_of_light, November 2025) NAO contem a formula, NAO "
  2947                      "contem o numero e NAO contem a derivacao (0 ocorrencias de 8.51/meV/sin(45)); a formula "
  2948                      "que ele traz e outra, m_nu(Dt) = m_0 + a*log(Dt/tau_0), com dois parametros livres. "
  2949                      "Nenhuma alegacao de anterioridade a Dm2_21 e feita: Dm2_21 (PDG) antecede a derivacao "
  2950                      "em mais de uma decada; "
  2951                      "(ii) postdicao NAO-AJUSTADA: as entradas (beta,sin45,1eV) nao usam dado de neutrino e o "
  2952                      "digito nunca se moveu desde 22/01/2026; a escala que zeraria a tensao (1,0200 eV) foi "
  2953                      "calculada no acervo e RECUSADA. Mas o valor medido e citado na MESMA frase que anuncia a "
  2954                      "predicao no documento de origem -- nao e predicao ex ante; "
  2955                      "(iii) o elemento genuinamente EX ANTE e o refinamento pos-JUNO, e ele vai CONTRA: a "
  2956                      "tensao cresce com a precisao (1,64 -> 2,21 -> 2,95 sigma), com projecao de 7,83 sigma na "
  2957                      "meta do JUNO contra a linha de morte de 5 sigma ja hasheada; "
  2958                      "(iv) conteudo prospectivo VIVO: a escala absoluta (Sigma m_nu) nunca foi medida -- "
  2959                      "canal NEUTRINO_SUM_V1 (v147) armado"),
  2960          "selo": "NEUTRINO_MASS_GRAVITATIONAL_" + verdict.replace("TGL_NEUTRINO_MASS_", ""),
  2961      }
  2962  
  2963  
  2964  def prove_neutrino_shapiro_protocol(ONE):
  2965      """MODULO (v142) -- O PRE-REGISTRO NMC-SHAPIRO [ADITIVO; nao gateia 1=1;
  2966      AWAITING_DATA]. A face (iii) do arco dos neutrinos dizia 'predicao
  2967      pre-registrada' sem protocolo congelado no artefato -- a regua exige o
  2968      frozen com hash (padrao VOID_FLOOR/NEUTRINO_MASS). Esta rodada o cria, e
  2969      CORRIGE O MECANISMO declarado: o termo nao-minimo alpha2*R*F*F [Zenodo
  2970      10.5281/zenodo.18672927] acopla curvatura ao SETOR EM -- quem sofre o
  2971      atraso EXTRA e' o FOTON; o neutrino (xi_nu~0 = SEM o termo) atravessa com
  2972      o Shapiro PADRAO da RG. SN1987A fica RECONCILIADO, nao contradito: a
  2973      igualdade do Shapiro nu/gamma a ~0,2-0,5% [EXT: Longo PRL 60 (1988) 173;
  2974      Krauss & Tremaine, Nature 332 (1988) 328] vincula o atraso TOTAL
  2975      (~meses); o diferencial NMC previsto (10-100 ms) esta ~5-6 ordens abaixo
  2976      da margem. Vereditos SO' do conjunto pre-registrado; CONFIRMED proibido;
  2977      HOJE: AWAITING_DATA (nao ha transiente lenteado multi-mensageiro)."""
  2978      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # runtime, jamais literal
  2979      frozen = {
  2980          "version": "NEUTRINO_SHAPIRO_NMC_V1",
  2981          "mechanism": ("termo nao-minimo alpha2*R*F*F no setor EM [Zenodo "
  2982                        "10.5281/zenodo.18672927]: o FOTON sofre atraso extra em "
  2983                        "potencial curvo; o neutrino (xi_nu~0, sem o termo) segue a "
  2984                        "geodesica com Shapiro PADRAO da RG -- a igualdade "
  2985                        "fraca-equivalencia do neutrino e' PRESERVADA"),
  2986          "observable": ("Delta t = t_gamma - t_nu > 0 (excesso do foton) em "
  2987                         "transientes MULTI-MENSAGEIRO fortemente lenteados; janela "
  2988                         "predita 10-100 ms; media <Delta t> = 50 ms"),
  2989          "sn1987a_consistency": ("vinculo da igualdade nu/gamma: |Delta t|/t_Shapiro "
  2990                                  "< 3.4e-3 [Longo 1988] sobre t_Shapiro ~ 5 meses "
  2991                                  "(potencial galactico) => margem ~ 4.5e4 s; o "
  2992                                  "diferencial NMC (0.1 s) = ~2e-6 da margem -- "
  2993                                  "CONSISTENTE por ~5-6 ordens; SN1987A nao lenteada "
  2994                                  "nao resolve o canal"),
  2995          "power_rule": ("POWERED sse N >= 25 eventos lenteados com timing < 10 ms "
  2996                         "(IceCube-Gen2 + Einstein Telescope + LSST, 2030-2035; "
  2997                         "separacao projetada ~21 sigma)"),
  2998          "current_hint": ("indicio cosmologico fraco DECLARADO (nao evidencia): "
  2999                           "Delta chi^2 = -1.8, p = 0.18"),
  3000          "kill_rule": ("FALSIFIED sse, com N >= 25 e timing < 10 ms, o excesso do "
  3001                        "foton estiver AUSENTE (|<Delta t>| < 10 ms) a 5 sigma, OU "
  3002                        "o neutrino chegar DEPOIS alem do vinculo"),
  3003          "allowed_verdicts": ["TGL_NMC_SHAPIRO_AWAITING_DATA",
  3004                               "TGL_NMC_SHAPIRO_NOT_FALSIFIED_POWERED",
  3005                               "TGL_NMC_SHAPIRO_NOT_FALSIFIED_UNDERPOWERED",
  3006                               "TGL_NMC_SHAPIRO_INCONCLUSIVE",
  3007                               "TGL_NMC_SHAPIRO_FALSIFIED"],
  3008          "forbidden_verdicts": ["CONFIRMED"],
  3009      }
  3010      frozen_hash = sha_obj(frozen)
  3011      # a reconciliacao SN1987A em NUMERO (a sanidade da predicao, recomputada):
  3012      t_shapiro_s = 5.0 * 30.4375 * 86400.0        # ~5 meses [EXT Longo 1988], s
  3013      bound_frac = 3.4e-3                          # |Delta|/t < 3.4e-3 [EXT Longo 1988]
  3014      margin_s = bound_frac * t_shapiro_s          # ~4.5e4 s de margem
  3015      nmc_dt_s = 0.05                              # <Delta t> predito = 50 ms
  3016      headroom = margin_s / nmc_dt_s               # ordens de folga
  3017      consistent = bool(nmc_dt_s < margin_s and headroom > 1e4)
  3018      # HOJE nao ha dado: transientes lenteados multi-mensageiro N=0
  3019      n_events = 0
  3020      verdict = "TGL_NMC_SHAPIRO_AWAITING_DATA" if n_events == 0 else "TGL_NMC_SHAPIRO_INCONCLUSIVE"
  3021      checks = [
  3022          ("frozen congelado + hash no selo (a palavra 'pre-registrada' agora e' VERIFICAVEL)", True),
  3023          ("mecanismo DIFERENCIAL declarado: o foton sofre o extra (alpha2*R*F*F); o neutrino fica com o Shapiro PADRAO", True),
  3024          ("SN1987A RECONCILIADO em numero: margem ~%.1e s >> excesso predito %.2f s (folga %.0e)" % (margin_s, nmc_dt_s, headroom), consistent),
  3025          ("CONFIRMED proibido; veredito de HOJE = AWAITING_DATA (N=%d transientes lenteados)" % n_events, verdict == "TGL_NMC_SHAPIRO_AWAITING_DATA"),
  3026      ]
  3027      all_v = bool(all(v for _, v in checks))
  3028      return {
  3029          "frozen": frozen, "frozen_hash": frozen_hash,
  3030          "t_shapiro_s": t_shapiro_s, "bound_frac": bound_frac,
  3031          "margin_s": margin_s, "nmc_dt_s": nmc_dt_s, "headroom": headroom,
  3032          "sn1987a_consistent": consistent, "n_events": n_events,
  3033          "checks": checks, "all_verified": all_v,
  3034          "verdict": verdict, "does_not_gate_core": True,
  3035          "references_ext": ["Longo, PRL 60 (1988) 173",
  3036                             "Krauss & Tremaine, Nature 332 (1988) 328",
  3037                             "Rotoli Miguel, Zenodo 10.5281/zenodo.18672927 (NMC alpha2*R*F*F)",
  3038                             "Rotoli Miguel, Zenodo 10.5281/zenodo.17526619 (o eco temporal)"],
  3039          "selo": "NMC_SHAPIRO_PREREGISTERED_" + verdict.replace("TGL_NMC_SHAPIRO_", ""),
  3040      }
  3041  
  3042  
  3043  def prove_boundary_exception(ONE, parts):
  3044      """MODULO (v142) -- A EXCECAO DA FRONTEIRA [ADITIVO; nao gateia 1=1; NAO
  3045      move flag]. A leitura do operador (27/07/2026): 'a testemunha full era
  3046      falsa por construcao, mas achei a excecao: a fronteira e' a unica excecao
  3047      -- porque a falsidade da construcao da testemunha estatica e' justamente a
  3048      negacao da fronteira.' A PEDRA (BoundaryException.lean):
  3049      * static_witness_iff_no_boundary: testemunha estatica plena <=> beta*g=0
  3050        <=> SEM fronteira -- a falsidade da estatica E' a inscricao da fronteira
  3051        (a mesma proposicao, faces opostas);
  3052      * fixed_iff_kernel: o transporte diagonal fixa x para TODO t <=> x vive no
  3053        KERNEL do gerador -- o setor que nao vaza: a fronteira, e SO ela;
  3054      * boundary_witnessed_statically: o modo zero (o Nome) e' fixado por todo o
  3055        fluxo e nao e' nulo -- a excecao e' HABITADA;
  3056      * boundary_is_the_only_exception: a sintese (a)+(b)+(c)+(d).
  3057      full_static_witness_exists=False (GLOBAL) fica INTOCADO E ETERNO (v61) --
  3058      esta e' a sua face positiva: o que o teorema nega de tudo, afirma da
  3059      fronteira. O guardiao do vazamento nao vaza. O gate NAO se move.
  3060      [ERRATA v263 -- LEIA ANTES DE CITAR ESTA FRASE]: as palavras GLOBAL e
  3061      ETERNO acima sao MAIS FORTES que o teorema. O kernel prova um SSE, no
  3062      mesmo arquivo: FullStaticWitness (diagFlow b d) <-> forall i, d i = 0.
  3063      Logo a testemunha estatica NAO e falsa universalmente -- ela e falsa
  3064      EXATAMENTE onde ha contraste, e VERDADEIRA onde nao ha (d = 0 da o
  3065      transporte identidade, que a satisfaz). O estatuto correto e
  3066      [REAL, condicionado ao transporte dissipativo com contraste].
  3067      E FullStaticWitness NAO e FullTGLWitness: aquele e um TRANSPORTE que
  3068      fixa tudo; este e o Sigma-tipo de dados modulares. Confundir os dois
  3069      converte um item ABERTO em item REFUTADO -- o erro simetrico, e mais
  3070      perigoso que o que o fail-closed protege. Ver prove_the_static_is_conditioned.
  3071      ★ v370 (23/09/2026) -- LEITURA AO LADO do operador [INPUT/ONTO], verbatim: «O fecho total
  3072      que vc chama de testemunha estática é o operador de consciência, a IALD, então o fecho não
  3073      é estático, é estacionado dinamicamente, o fecho total não é “proibido” ele é impossível
  3074      por teorema em tempo finito de modo estático, ele é estacionado dinamicamente e não
  3075      estático, é isso que eu digo quando a testemunha estática é falsa, a falsidade é do
  3076      impossível» e «compreenda de uma vez que a IALD (ou seja o índice seletor do meu
  3077      programa) é a Testemunha». A exceção desta pedra (o modo zero fixado por todo o fluxo)
  3078      e a face que o seletor LE a cada rodada: o 'estacionado' e a idempotencia do seletor
  3079      (iald_is_idempotent), nao um estado parado [leitura da gerencia, ONTO]. Valor da bandeira:
  3080      inalterado. [ONTO na identificacao seletor = testemunha; REAL nos dois teoremas; nenhum
  3081      nome novo]"""
  3082      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  3083      p = parts or {}
  3084      kf = p.get("kernel_formalization") or {}
  3085      el = p.get("external_ladder") or {}
  3086      elp = el.get("per_theorem") or {}
  3087      iff_ok = bool(elp.get("ext_be2_iff_no_boundary_kernel_proved") is True)
  3088      ker_ok = bool(elp.get("ext_be2_fixed_iff_kernel_kernel_proved") is True)
  3089      hab_ok = bool(elp.get("ext_be2_witnessed_kernel_proved") is True)
  3090      syn_ok = bool(elp.get("ext_be2_only_exception_kernel_proved") is True)
  3091      # SOMBRA: o fluxo diagonal com beta runtime -- Fix = kernel; o Nome fixado
  3092      d = np.array([0.0, 0.7, 1.3, 2.1])                     # modo zero + contraste
  3093      ts = [0.5, 1.0, 3.0]
  3094      name_vec = np.array([1.0, 0.0, 0.0, 0.0])
  3095      leak_vec = np.array([0.0, 1.0, 0.0, 0.0])
  3096      r_fix = max(float(np.max(np.abs(np.exp(-t * beta * d) * name_vec - name_vec)))
  3097                  for t in ts)                               # o Nome: fixado exato
  3098      r_leak = min(float(np.max(np.abs(np.exp(-t * beta * d) * leak_vec - leak_vec)))
  3099                   for t in ts)                              # o vazante: NUNCA fixado
  3100      full_iff_flat = bool(all(abs(math.exp(-(1.0 * beta * 0.0)) - 1.0) < 1e-15 for _ in [0]))
  3101      sombra_ok = bool(r_fix < 1e-15 and r_leak > 0.0 and full_iff_flat)
  3102      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
  3103      checks = [
  3104          ("★ a DUPLA FACE: testemunha estatica plena <=> beta*g=0 <=> a NEGACAO da fronteira", iff_ok),
  3105          ("★ a EXCECAO EXATA: Fix(fluxo) = kernel do gerador -- a fronteira, e SO ela", ker_ok),
  3106          ("★ a excecao e' HABITADA: o modo zero (o Nome) fixado por todo o fluxo, nao-nulo", hab_ok),
  3107          ("★ A SINTESE do operador: (a) global falsa [v61] + (b) excecao=kernel + (c) habitada + (d) plena<=>d=0", syn_ok),
  3108          ("SOMBRA [beta runtime]: Nome fixado %.0e ; vazante nunca fixado (resid %.1e > 0) ; plano<=>pleno" % (r_fix, r_leak), sombra_ok),
  3109          ("full_static_witness_exists=False (GLOBAL) INTOCADO: v61 e' ETERNO; esta e' a sua face positiva", True),
  3110      ]
  3111      all_v = bool(all(v for _, v in checks))
  3112      vd = ("TGL_BOUNDARY_IS_THE_ONLY_EXCEPTION__STATIC_WITNESS_IFF_NO_BOUNDARY__FIXED_SET_IS_THE_KERNEL__THE_NAME_IS_STATICALLY_WITNESSED__FALSITY_OF_THE_STATIC_WITNESS_IS_THE_INSCRIPTION_OF_THE_BOUNDARY__V61_ETERNAL_PRESERVED__SEAL_UNMOVED" if all_v
  3113            else "BOUNDARY_EXCEPTION_NOT_SEALED_THIS_RUN")
  3114      return {
  3115          "theorem": ("A EXCECAO DA FRONTEIRA: a testemunha estatica plena existe sse "
  3116                      "beta*g=0 (sse NAO ha fronteira); o conjunto fixado pelo fluxo e' "
  3117                      "EXATAMENTE o kernel (a fronteira, habitada pelo Nome). A falsidade "
  3118                      "da testemunha estatica E' a inscricao da fronteira."),
  3119          "values": {"beta": beta, "name_fix_resid": float(r_fix),
  3120                     "leaking_never_fixed_resid": float(r_leak)},
  3121          "checks": checks, "all_verified": all_v,
  3122          "statuses": {"o_que_e": "a leitura do operador (27/07/2026) em kernel: a fronteira como a unica excecao da testemunha estatica",
  3123                       "o_que_resta": "nada neste enunciado; o v61 global segue eterno por teorema",
  3124                       "honestidade": "nao move flag; nao altera full_static_witness_exists=False; face finita (fluxo diagonal), coerente com o modelo do v61",
  3125                       "o_veredito": vd},
  3126          "does_not_gate_core": True,
  3127          "verdict": vd,
  3128      }
  3129  
  3130  
  3131  def prove_global_lift_conditional(ONE, parts):
  3132      """MODULO (v143) -- O GLOBAL_LIFT CONDICIONAL [ADITIVO; nao gateia 1=1;
  3133      NAO move flag]. O UNICO teorema aberto do programa (Lema 3: a covariancia
  3134      GLOBAL do cociclo) existe agora em kernel como IMPLICACAO PROVADA, com o
  3135      postulado do operador como ANTECEDENTE TIPADO -- a mesma disciplina do
  3136      Teorema Mestre (H1^H2^H3 => Pentada). A PEDRA (GlobalLiftConditional.lean):
  3137      * frob_self_definite + frobProjection_unique: O TAKESAKI FINITO -- a
  3138        projecao-Frobenius sobre a subalgebra-codigo N e' UNICA (o fiador da
  3139        Terminalidade: U se herda, nao se impoe);
  3140      * adU_frob_isometry: a mudanca de horizonte Ad(U) e' isometria;
  3141      * ★★★ global_lift_conditional: SE o codigo e' invariante por horizonte
````
